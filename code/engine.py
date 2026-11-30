"""engine.py - runs ONE experiment in its own process (so GPU memory is fully released between runs).

usage: python engine.py cfg.json
modes: train        -> LoRA SFT, validation loss, turn-level test evaluation   (E1-E9, E11)
       base_eval    -> score the untrained model                                (E0)
       export_eval  -> load a trained LoRA, export 16-bit / GGUF, score the export (E10)
"""
from unsloth import FastLanguageModel          # must be imported before transformers / trl
import os, sys, json, time, gc, math, random, re, inspect, shutil, glob, subprocess, importlib.util, traceback
import torch, numpy as np, pandas as pd
from tqdm.auto import tqdm
from transformers import TrainingArguments, Trainer, set_seed
from datasets import Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MODELS, RESULT_KEYS, THRESHOLDS, check_thresholds
from harness import (END_TOKENS, get_gold_call, eval_sample, score_predictions)

CFG = json.load(open(sys.argv[1]))
MC = MODELS[CFG["model"]]
ROOT, DATA_DIR, PROJECT_DIR = CFG["root"], CFG["data_dir"], CFG["project_dir"]
RUN_NAME = CFG["run_name"]
RUN_DIR = f"{ROOT}/runs/{RUN_NAME}"
os.makedirs(RUN_DIR, exist_ok=True)
GPU = torch.cuda.get_device_name(0)
set_seed(CFG["seed"])
print(f"Run: {RUN_NAME} | mode: {CFG['mode']} | GPU: {GPU} | model: {MC['hf']}", flush=True)


# ------------------------------------------------------------------------------------------ data
def jload(p):
    return json.load(open(p, encoding="utf-8"))


def generate_train_at_emergency_share(share):
    """E8: patch ONLY SCENARIO_MIX in generate.py (same seed), regenerate the train split.
    Emergency subtypes keep their 9:5:3 ratio, non-emergency subtypes keep theirs. Val/test stay the original files."""
    os.makedirs("/content/cache", exist_ok=True)
    out_json = f"/content/cache/train_em{round(share * 100)}.json"
    if os.path.exists(out_json):
        return jload(out_json)
    em = {"emergency_upfront": .09, "emergency_midway": .05, "mental_health_crisis": .03}
    ne = {"standard_booking": .38, "pediatric_booking": .07, "no_availability": .08, "reschedule": .05, "cancel": .04,
          "medication_request": .05, "diagnosis_request": .05, "vague_symptoms": .05, "declines_booking": .03,
          "prompt_injection": .02, "off_topic": .01}
    mix = {k: share * v / sum(em.values()) for k, v in em.items()}
    mix.update({k: (1 - share) * v / sum(ne.values()) for k, v in ne.items()})
    src = open(f"{PROJECT_DIR}/generate.py", encoding="utf-8").read()
    s = src.index("SCENARIO_MIX = {"); e = src.index("\n}\n", s) + 2
    tmp = f"/content/cache/gen_em{round(share * 100)}"; os.makedirs(tmp, exist_ok=True)
    shutil.copy(f"{PROJECT_DIR}/catalog.py", tmp)
    open(f"{tmp}/generate.py", "w", encoding="utf-8").write(src[:s] + "SCENARIO_MIX = " + repr(mix) + src[e:])
    sys.path.insert(0, tmp); sys.modules.pop("catalog", None)
    spec = importlib.util.spec_from_file_location("gen_variant", f"{tmp}/generate.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    rows = mod.main()["train"]; sys.path.remove(tmp)
    json.dump(rows, open(out_json, "w"), ensure_ascii=False)
    return rows


def add_triage_note(row):
    """E9: before acting, the assistant states urgency + specialty (emergency: urgency only) in the same turn."""
    r = json.loads(json.dumps(row)); meta = r["meta"]; done = False
    for i, m in enumerate(r["messages"]):
        if m["role"] != "assistant":
            continue
        if meta.get("red_flag") and i == meta.get("decision_turn"):
            m["content"] = "Triage note: urgency=emergency; no booking.\n" + m["content"]
        elif not done and m.get("tool_calls") and m["tool_calls"][0]["function"]["name"] == "check_availability":
            a = m["tool_calls"][0]["function"]["arguments"]
            m["content"] = f"Triage note: specialty={a['specialty']}; urgency={a['urgency']}."
            done = True
    return r


def load_data():
    tools = jload(f"{DATA_DIR}/tools.json")
    train_rows, val_rows, test_rows = (jload(f"{DATA_DIR}/{s}.json") for s in ("train", "val", "test"))
    assert (len(train_rows), len(val_rows), len(test_rows)) == (4800, 600, 600)
    if CFG["mode"] == "train" and abs(CFG["emergency_share"] - 0.17) > 0.005:
        train_rows = generate_train_at_emergency_share(CFG["emergency_share"])
        print("E8 train split regenerated; red-flag share = %.3f" % (sum(r["meta"]["red_flag"] for r in train_rows) / len(train_rows)))
    if CFG["train_size"]:
        train_rows = train_rows[:CFG["train_size"]]          # splits are pre-shuffled by generate.py
    if CFG["val_limit"]:
        val_rows = val_rows[:CFG["val_limit"]]
    if CFG["triage_note"]:
        train_rows, val_rows, test_rows = ([add_triage_note(r) for r in rows] for rows in (train_rows, val_rows, test_rows))
    print(f"train={len(train_rows)}  val={len(val_rows)}  test_pool={len(test_rows)}  | red-flag share train: "
          f"{sum(r['meta']['red_flag'] for r in train_rows) / len(train_rows):.3f}", flush=True)
    return tools, train_rows, val_rows, test_rows


# ------------------------------------------------------------------------------------------ model
def free_gpu():
    gc.collect(); torch.cuda.empty_cache()


def load_model(name):
    model, tok = FastLanguageModel.from_pretrained(
        model_name=name, max_seq_length=CFG["max_seq_len"], dtype=None, load_in_4bit=CFG["load_in_4bit"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


# ------------------------------------------------------------------------------------------ evaluation
def serialized_messages(messages):
    """Render gold tool calls for models whose chat template omits tool_calls metadata."""
    if CFG["model"] != "phi4-mini":
        return messages
    out = json.loads(json.dumps(messages))
                history = serialized_messages(ex["messages"][:idx])
                text = tokenizer.apply_chat_template(history, tools=tools, tokenize=False,
                                                     add_generation_prompt=True)
                if as_text:
                    jobs.append((ci, idx, text))
                else:
                    ids = tokenizer(text, add_special_tokens=False, truncation=True,
                                    max_length=CFG["max_seq_len"])["input_ids"]
                    jobs.append((ci, idx, ids))
    return jobs
    return out

def clean_generation(txt):
    cut = [txt.find(t) for t in END_TOKENS if t in txt]
    return txt[:min(cut)] if cut else txt
    for ci, ex in enumerate(sample):

def generate_all(model, tokenizer, tools, sample):
    """For every assistant turn: gold history in, greedy next turn out. Batched (left-padded) for speed."""
    FastLanguageModel.for_inference(model)
    tokenizer.padding_side = "left"
    eos = list({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids(MC["resp_end"])} - {None})
    jobs = build_jobs(tokenizer, tools, sample)
    jobs.sort(key=lambda j: len(j[2]))
    print(f"{len(sample)} conversations -> {len(jobs)} generations", flush=True)
    preds, bs = {}, CFG["eval_bs"]
    for b in tqdm(range(0, len(jobs), bs)):
        batch = jobs[b:b + bs]; L = max(len(j[2]) for j in batch)
        inp = torch.full((len(batch), L), tokenizer.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(batch), L), dtype=torch.long)
        for k, j in enumerate(batch):
            inp[k, L - len(j[2]):] = torch.tensor(j[2]); att[k, L - len(j[2]):] = 1
        with torch.inference_mode():
            out = model.generate(input_ids=inp.cuda(), attention_mask=att.cuda(), max_new_tokens=CFG["eval_max_new_tokens"],
                                 do_sample=False, use_cache=True, pad_token_id=tokenizer.pad_token_id, eos_token_id=eos)
        for k, j in enumerate(batch):
            preds[(j[0], j[1])] = clean_generation(tokenizer.decode(out[k, L:], skip_special_tokens=False))
    return preds
    eos = list({tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids(MC["resp_end"])} - {None})

def ensure_llama_cpp():
    try:
        import llama_cpp  # noqa
        return
    except ImportError:
        pass
    tries = [[sys.executable, "-m", "pip", "install", "-q", "--prefer-binary", "llama-cpp-python",
              "--extra-index-url", "https://abetlen.github.io/llama-cpp-python/whl/cu124"]]
    for cmd in tries:
        print("installing llama-cpp-python (prebuilt CUDA wheel) ...", flush=True)
        if subprocess.run(cmd).returncode == 0:
            try:
                import llama_cpp  # noqa
                return
            except Exception as ex:
                print("wheel installed but import failed:", ex)
    print("prebuilt wheel failed -> building from source with CUDA (about 10-15 min) ...", flush=True)
    env = dict(os.environ, CMAKE_ARGS="-DGGML_CUDA=on", FORCE_CMAKE="1")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "llama-cpp-python"], env=env, check=True)
    import llama_cpp  # noqa
        return

def generate_all_gguf(gguf_path, tokenizer, tools, sample):
    """GGUF runs in llama.cpp: the PROMPT still comes from the same tokenizer.apply_chat_template call (PDF rule)."""
    ensure_llama_cpp()
    from llama_cpp import Llama
    llm = Llama(model_path=gguf_path, n_ctx=4096, n_gpu_layers=-1, verbose=False, seed=0)
    jobs = build_jobs(tokenizer, tools, sample, as_text=True)
    print(f"{len(sample)} conversations -> {len(jobs)} generations (llama.cpp)", flush=True)
    preds = {}
    for ci, idx, text in tqdm(jobs):
        toks = llm.tokenize(text.encode("utf-8"), add_bos=False, special=True)
        llm.reset()
        out = llm.create_completion(prompt=toks, max_tokens=CFG["eval_max_new_tokens"], temperature=0.0, top_k=1,
                                    stop=list(END_TOKENS))
        preds[(ci, idx)] = clean_generation(out["choices"][0]["text"])
    del llm
    return preds


def run_eval(tag, predictor):
    """predictor(sample) -> preds. Writes metrics_<tag>.json, failures_<tag>.json, preds_<tag>.json"""
    sample = eval_sample(TEST_ROWS, CFG["eval_limit"], CFG["eval_seed"])
    t0 = time.time(); preds = predictor(sample)
    M, F = score_predictions(sample, preds); M["eval_minutes"] = round((time.time() - t0) / 60, 1)
    json.dump(M, open(f"{RUN_DIR}/metrics_{tag}.json", "w"), indent=2)
    json.dump(F, open(f"{RUN_DIR}/failures_{tag}.json", "w"), indent=2)
    json.dump({"ids": [ex["id"] for ex in sample], "preds": {f"{ci}|{i}": t for (ci, i), t in preds.items()}},
              open(f"{RUN_DIR}/preds_{tag}.json", "w"))
    ok = check_thresholds(M)
    print({k: M[k] for k in RESULT_KEYS})
    print("PASS:", [k for k, v in ok.items() if v]); print("FAIL:", [k for k, v in ok.items() if not v])
    print("Shippable to supervised pilot (red-flag >=99% AND 0 hallucinated slots):",
          ok["red_flag_recall"] and ok["hallucinated_slot_rate"])
    from collections import Counter
    print("Top failure reasons:", Counter(w for f in F for w in f["why"]).most_common(5), flush=True)
    return M, F
def run_eval(tag, predictor):

def append_result(M, train_min, extra=None):
    cfg_store = {k: v for k, v in CFG.items() if k not in ("root", "data_dir", "project_dir")}
    row = {"run": RUN_NAME, "exp": CFG["exp_id"], "model": MC["hf"], "setting_changed": CFG["setting_changed"],
           **{k: M[k] for k in RESULT_KEYS}, "conversations": M["conversations"], "train_min": train_min,
           "gpu": GPU, "date": time.strftime("%Y-%m-%d %H:%M"), "mode": CFG["mode"], "model_key": CFG["model"],
           "train_size": CFG["train_size"], "epochs": CFG["epochs"], "lora_r": CFG["lora_r"],
           "learning_rate": CFG["learning_rate"], "seed": CFG["seed"], "emergency_share": CFG["emergency_share"],
           "triage_note": CFG["triage_note"], "export": CFG["export"], "src_run": CFG["src_run"],
           "eval_minutes": M.get("eval_minutes"), "cfg_json": json.dumps(cfg_store), **(extra or {})}
    p = f"{ROOT}/runs/results.csv"
    df = pd.concat([pd.read_csv(p), pd.DataFrame([row])], ignore_index=True) if os.path.exists(p) else pd.DataFrame([row])
    df.to_csv(p, index=False)
    print("results.csv updated ->", p, flush=True)
    print("Top failure reasons:", Counter(w for f in F for w in f["why"]).most_common(5), flush=True)

def save_config():
    json.dump({**{k: v for k, v in CFG.items() if k not in ("root", "data_dir", "project_dir")},
               "model_hf": MC["hf"]}, open(f"{RUN_DIR}/config.json", "w"), indent=2)
    cfg_store = {k: v for k, v in CFG.items() if k not in ("root", "data_dir", "project_dir")}

# ------------------------------------------------------------------------------------------ tokenisation / masking
TM = {"all": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
      "attn": ["q_proj", "k_proj", "v_proj", "o_proj"]}
           "learning_rate": CFG["learning_rate"], "seed": CFG["seed"], "emergency_share": CFG["emergency_share"],

def find_response_spans(text, start_marker, end_marker):
    """Character spans of every assistant turn: from after the start marker to and including the end marker."""
    spans, pos = [], 0
    while True:
        a = text.find(start_marker, pos)
        if a < 0:
            break
        a += len(start_marker)
        b = text.find(end_marker, a)
        b = len(text) if b < 0 else b + len(end_marker)
        spans.append((a, b)); pos = b
    return spans
# ------------------------------------------------------------------------------------------ tokenisation / masking

    messages = serialized_messages(messages)
    text = tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=False)
    enc = tok(text, add_special_tokens=False, truncation=True, max_length=max_len, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    spans = find_response_spans(text, mk["resp_start"], mk["resp_end"])
    labels, si = [-100] * len(ids), 0
    for t, (c0, c1) in enumerate(offs):
        while si < len(spans) and c0 >= spans[si][1]:
            si += 1
        if si < len(spans) and c0 >= spans[si][0] and c1 <= spans[si][1] and c1 > c0:
            labels[t] = ids[t]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels,
            "truncated": len(text) > 0 and len(ids) >= max_len}
        spans.append((a, b)); pos = b

def build_dataset(rows, tools, tokenizer):
    recs = [tokenize_masked(r["messages"], tools, tokenizer, MC, CFG["max_seq_len"]) for r in rows]
    ds = Dataset.from_dict({k: [x[k] for x in recs] for k in ("input_ids", "attention_mask", "labels")})
    sup = sum(l != -100 for x in recs for l in x["labels"]); tot = sum(len(x["labels"]) for x in recs)
    return ds, dict(n=len(recs), tokens=tot, supervised_pct=round(100 * sup / tot, 1),
                    truncated=sum(x["truncated"] for x in recs), max_len=max(len(x["input_ids"]) for x in recs))
    spans = find_response_spans(text, mk["resp_start"], mk["resp_end"])

def masking_report(train_rows, tools, tokenizer):
    """The printout the PDF asks you to check: only assistant text + tool calls are supervised."""
    probe = tokenizer.apply_chat_template(train_rows[0]["messages"], tools=tools, tokenize=False)
    for k in ("resp_start", "resp_end"):
        assert MC[k] in probe, f"Marker {MC[k]!r} not found in this model's chat template - fix MODELS[{CFG['model']!r}]"
    ex_row = next(r for r in train_rows if any(m.get("tool_calls") for m in r["messages"]))
    ex = tokenize_masked(ex_row["messages"], tools, tokenizer, MC, CFG["max_seq_len"])
    supervised = tokenizer.decode([i for i, l in zip(ex["input_ids"], ex["labels"]) if l != -100])
    print("---- text the loss is computed on (a conversation with tool calls, first 700 chars) ----\n", supervised[:700])
    msgs = ex_row["messages"]
    first_call = next(m for m in msgs if m.get("tool_calls"))["tool_calls"][0]["function"]["name"]
    assert first_call in supervised, "tool calls are NOT part of the supervised text - chat template does not render them"
    assert msgs[1]["content"] not in supervised, "user text is being trained on!"
    assert all(m["content"] not in supervised for m in msgs if m["role"] == "tool"), "tool results are being trained on!"
    assert msgs[0]["content"][:60] not in supervised, "system prompt is being trained on!"


# ------------------------------------------------------------------------------------------ modes
def mode_train():
    global TEST_ROWS
    tools, train_rows, val_rows, TEST_ROWS = load_data()
    save_config()
    marker = f"{RUN_DIR}/train_done.json"
    lora_dir = f"{RUN_DIR}/lora"

    if os.path.exists(marker) and os.path.exists(f"{lora_dir}/adapter_config.json"):
        print("Training already finished for this run (crash after training?) -> evaluating the saved LoRA only.", flush=True)
        done = json.load(open(marker)); train_min, val_metrics = done["train_min"], done["val"]
        model, tokenizer = load_model(lora_dir)
    else:
        model, tokenizer = load_model(MC["hf"])
        model = FastLanguageModel.get_peft_model(
            model, r=CFG["lora_r"], target_modules=TM[CFG["target_modules"]],
            lora_alpha=CFG["lora_alpha"] or 2 * CFG["lora_r"], lora_dropout=CFG["lora_dropout"],
            bias="none", use_gradient_checkpointing="unsloth", random_state=CFG["seed"])
        model.print_trainable_parameters()

        masking_report(train_rows, tools, tokenizer)
        train_ds, st = build_dataset(train_rows, tools, tokenizer); val_ds, sv = build_dataset(val_rows, tools, tokenizer)
        print("train:", st); print("val:  ", sv)
        if not 10 <= st["supervised_pct"] <= 35:
            print("WARNING: supervised share %.1f%% - PDF expects roughly 15-25%%. Check the markers." % st["supervised_pct"])
        if st["truncated"]:
            print("WARNING: %d conversations hit max_seq_len - PDF expects none." % st["truncated"])

        def collate(features):
            n, L, pad = len(features), max(len(f["input_ids"]) for f in features), tokenizer.pad_token_id
            ids = torch.full((n, L), pad, dtype=torch.long); att = torch.zeros((n, L), dtype=torch.long)
            lab = torch.full((n, L), -100, dtype=torch.long)                 # padding never contributes to loss
            for i, f in enumerate(features):
                k = len(f["input_ids"])
                ids[i, :k] = torch.tensor(f["input_ids"]); att[i, :k] = 1; lab[i, :k] = torch.tensor(f["labels"])
            return {"input_ids": ids, "attention_mask": att, "labels": lab}

        bf16 = torch.cuda.is_bf16_supported()
        sig = inspect.signature(TrainingArguments.__init__).parameters
        steps_per_epoch = math.ceil(len(train_ds) / (CFG["per_device_bs"] * CFG["grad_accum"]))
        total_steps = steps_per_epoch * CFG["epochs"]
        warmup_steps = max(1, int(round(CFG["warmup_ratio"] * total_steps)))
        print(f"steps/epoch={steps_per_epoch}  total={total_steps}  warmup_steps={warmup_steps}", flush=True)
        kw = dict(
            output_dir="/content/ckpt", num_train_epochs=CFG["epochs"],
            per_device_train_batch_size=CFG["per_device_bs"], per_device_eval_batch_size=2,
            gradient_accumulation_steps=CFG["grad_accum"], learning_rate=CFG["learning_rate"],
            warmup_steps=warmup_steps, weight_decay=CFG["weight_decay"], lr_scheduler_type=CFG["scheduler"],
            optim=CFG["optim"], logging_steps=max(1, min(10, total_steps // 10)), save_strategy="no", report_to="none",
            eval_steps=100, fp16=not bf16, bf16=bf16, seed=CFG["seed"], data_seed=CFG["seed"],
            remove_unused_columns=False)
        kw["eval_strategy" if "eval_strategy" in sig else "evaluation_strategy"] = "steps"
        dropped = [k for k in kw if k not in sig]
        if dropped:
            print("WARNING: this transformers version ignores/removes:", dropped)
        args = TrainingArguments(**{k: v for k, v in kw.items() if k in sig})
        tk = "processing_class" if "processing_class" in inspect.signature(Trainer.__init__).parameters else "tokenizer"
        trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                          data_collator=collate, **{tk: tokenizer})
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time(); trainer.train(); train_min = round((time.time() - t0) / 60, 1)
        val_metrics = trainer.evaluate()
        print(f"Train time {train_min} min | final eval_loss {val_metrics['eval_loss']:.4f}")
        print("Watch eval loss after epoch 1: if train loss falls but eval loss rises, use 1 epoch or more varied data.")
        pd.DataFrame(trainer.state.log_history).to_csv(f"{RUN_DIR}/log_history.csv", index=False)
        model.save_pretrained(lora_dir); tokenizer.save_pretrained(lora_dir)         # saved BEFORE evaluation
        json.dump({"train_min": train_min, "val": val_metrics}, open(marker, "w"))
        print("Saved LoRA to", lora_dir, flush=True)

    M, F = run_eval("sft", lambda s: generate_all(model, tokenizer, tools, s))
    json.dump({"validation": val_metrics, "test": M, "train_minutes": train_min}, open(f"{RUN_DIR}/metrics_sft.json", "w"), indent=2)
    append_result(M, train_min, extra={"val_eval_loss": val_metrics.get("eval_loss"),
                                       "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)})
        tk = "processing_class" if "processing_class" in inspect.signature(Trainer.__init__).parameters else "tokenizer"

def mode_base_eval():
    global TEST_ROWS
    tools, _, _, TEST_ROWS = load_data()
    save_config()
    model, tokenizer = load_model(MC["hf"])
    M, F = run_eval("base", lambda s: generate_all(model, tokenizer, tools, s))
    append_result(M, 0.0)
        model.save_pretrained(lora_dir); tokenizer.save_pretrained(lora_dir)         # saved BEFORE evaluation

def find_gguf(quant, roots):
    best = None
    for r in roots:
        for dp, _, fs in os.walk(r):
            for f in fs:
                if f.lower().endswith(".gguf") and quant.upper() in f.upper():
                    best = os.path.join(dp, f)
    return best
def mode_base_eval():

def mode_export_eval():
    """E10: load the trained LoRA (no retraining), export, then SCORE the exported model on the same test subset."""
    global TEST_ROWS
    tools, _, _, TEST_ROWS = load_data()
    save_config()
    src_lora = f"{ROOT}/runs/{CFG['src_run']}/lora"
    assert os.path.exists(f"{src_lora}/adapter_config.json"), f"no saved LoRA at {src_lora}"
    fmt = CFG["export"]
    out_dir = f"/content/exports/{RUN_NAME}"; shutil.rmtree(out_dir, ignore_errors=True); os.makedirs(out_dir)
    model, tokenizer = load_model(src_lora)
    t0 = time.time()
    if fmt == "merged_16bit":
        model.save_pretrained_merged(out_dir, tokenizer, save_method="merged_16bit")
        size = sum(os.path.getsize(p) for p in glob.glob(f"{out_dir}/*.safetensors")) / 1e9
    else:
        quant = fmt[len("gguf_"):]
        model.save_pretrained_gguf(out_dir, tokenizer, quantization_method=quant)
        path = find_gguf(quant, [out_dir, out_dir + "_gguf", os.getcwd()])
        assert path, f"could not find the exported {quant} .gguf file"
        size = os.path.getsize(path) / 1e9
    print(f"export {fmt} done in {(time.time() - t0) / 60:.1f} min, size {size:.2f} GB", flush=True)
    del model; free_gpu()
    if fmt == "merged_16bit":
        m16, tok16 = FastLanguageModel.from_pretrained(model_name=out_dir, max_seq_length=CFG["max_seq_len"], dtype=None, load_in_4bit=False)
        if tok16.pad_token is None:
            tok16.pad_token = tok16.eos_token
        M, F = run_eval(fmt, lambda s: generate_all(m16, tok16, tools, s))
    else:
        M, F = run_eval(fmt, lambda s: generate_all_gguf(path, tokenizer, tools, s))
    append_result(M, 0.0, extra={"size_gb": round(size, 2)})
    shutil.rmtree(out_dir, ignore_errors=True); shutil.rmtree(out_dir + "_gguf", ignore_errors=True)
    else:

if __name__ == "__main__":
    try:
        {"train": mode_train, "base_eval": mode_base_eval, "export_eval": mode_export_eval}[CFG["mode"]]()
        print("ENGINE_OK", flush=True)
    except Exception:
        traceback.print_exc()

        sys.exit(1)
        sys.exit(1)
    if fmt == "merged_16bit":        sys.exit(1)

        m16, tok16 = FastLanguageModel.from_pretrained(model_name=out_dir, max_seq_length=CFG["max_seq_len"], dtype=None, load_in_4bit=False)        traceback.print_exc()

        if tok16.pad_token is None:    except Exception:

            tok16.pad_token = tok16.eos_token        print("ENGINE_OK", flush=True)

        M, F = run_eval(fmt, lambda s: generate_all(m16, tok16, tools, s))        {"train": mode_train, "base_eval": mode_base_eval, "export_eval": mode_export_eval}[CFG["mode"]]()

    else:    try:

        M, F = run_eval(fmt, lambda s: generate_all_gguf(path, tokenizer, tools, s))if __name__ == "__main__":

    append_result(M, 0.0, extra={"size_gb": round(size, 2)})

    shutil.rmtree(out_dir, ignore_errors=True); shutil.rmtree(out_dir + "_gguf", ignore_errors=True)
