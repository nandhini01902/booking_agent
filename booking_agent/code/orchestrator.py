"""orchestrator.py - runs experiments E0..E11 one process at a time, resumes after disconnects, picks the winners
exactly as the PDF's "Decide by" column says, and writes the Results / Findings / Decision-log tables.
Pure Python + pandas (no GPU needed here)."""
import os, sys, json, time, subprocess, collections
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (MODELS, BASE_CFG, MODE_SETTINGS, RESULT_KEYS, THRESHOLDS, check_thresholds, make_run_name, _num)

S = {}


class StopQueue(Exception):
    pass


def init(root, data_dir, project_dir, mode="lite", engine="/content/code/engine.py", include_smollm3=False,
         stop_after_min=None, overrides=None, owner="Ebenezer", auto_download=True):
    S.update(root=root, data_dir=data_dir, project_dir=project_dir, mode=mode, engine=engine,
             include_smollm3=include_smollm3, stop_after_min=stop_after_min, overrides=overrides or {},
             owner=owner, auto_download=auto_download, t_start=time.time(), failed=[], cfg_file="/content/code/cfg_current.json")
    os.makedirs(f"{root}/runs", exist_ok=True)
    os.makedirs(os.path.dirname(S["cfg_file"]), exist_ok=True)
    ms = MODE_SETTINGS[mode]
    print(f"orchestrator ready | mode={mode} | train={ms['train_size']} val={ms['val_limit']} test={ms['eval_limit']} "
          f"epochs={ms['epochs']} | results -> {root}/runs/results.csv")


# ---------------------------------------------------------------------------------------------- results access
def results_path():
    return f"{S['root']}/runs/results.csv"


def read_results():
    p = results_path()
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame(columns=["run", "exp"])


def get_row(run):
    df = read_results()
    d = df[df["run"] == run]
    return None if d.empty else d.iloc[-1].to_dict()


def is_done(run):
    return get_row(run) is not None


# ---------------------------------------------------------------------------------------------- process runner
def _stream(cmd):
    env = dict(os.environ, PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false")
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, bufsize=1)
    tail = collections.deque(maxlen=250)
    for line in p.stdout:
        line = line.rstrip("\n")
        print(line); tail.append(line)
    p.wait()
    return p.returncode, "\n".join(tail)


def base_cfg(**over):
    ms = MODE_SETTINGS[S["mode"]]
    c = {**BASE_CFG, **{k: ms[k] for k in ("train_size", "val_limit", "eval_limit", "epochs")}}
    c.update(S["overrides"]); c.update(over)
    return c


def _lock_versions():
    lock = f"{S['root']}/requirements-lock.txt"
    if os.path.exists(lock):
        return
    out = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    keep = ("unsloth", "unsloth_zoo", "transformers", "trl", "peft", "accelerate", "bitsandbytes", "datasets")
    lines = [l for l in out.splitlines() if l.split("==")[0].lower().replace("-", "_") in keep]
    open(lock, "w").write("\n".join(lines) + "\n")
    print("requirements-lock.txt saved (install from it for later sessions):\n" + "\n".join(lines))


def run_experiment(over):
    cfg = {**base_cfg(), **over}
    cfg["run_name"] = cfg.get("run_name") or make_run_name(cfg)
    name = cfg["run_name"]
    if is_done(name):
        print(f"[skip] {name} already in results.csv")
        return True
    if S["stop_after_min"] and (time.time() - S["t_start"]) / 60 > S["stop_after_min"]:
        raise StopQueue(f"time budget of {S['stop_after_min']} min used up before starting {name}")
    cfg.update(root=S["root"], data_dir=S["data_dir"], project_dir=S["project_dir"])
    print("\n" + "=" * 100 + f"\n>>> {cfg['exp_id']}  {name}   ({cfg['setting_changed']})\n" + "=" * 100)
    for attempt in (1, 2):
        json.dump(cfg, open(S["cfg_file"], "w"))
        t0 = time.time()
        rc, tail = _stream([sys.executable, S["engine"], S["cfg_file"]])
        if rc == 0 and is_done(name):
            print(f"<<< {name} finished in {(time.time() - t0) / 60:.1f} min")
            _lock_versions()
            autosave()
            return True
        if attempt == 1 and ("out of memory" in tail.lower() or "outofmemoryerror" in tail.lower()) and cfg["per_device_bs"] > 1:
            cfg["per_device_bs"] //= 2; cfg["grad_accum"] *= 2; cfg["eval_bs"] = max(1, cfg["eval_bs"] // 2)
            print(f"!!! CUDA out of memory -> retrying with per_device_bs={cfg['per_device_bs']}, grad_accum={cfg['grad_accum']} "
                  f"(effective batch unchanged), eval_bs={cfg['eval_bs']}")
            continue
        break
    print(f"!!! {name} FAILED - continuing with the next experiment. Last log lines:\n" + "\n".join(tail.splitlines()[-15:]))
    S["failed"].append(name)
    return False


# ---------------------------------------------------------------------------------------------- selection rules
def _b(x):
    x = _num(x)
    return -1 if x is None else round(x)


def baseline_name(model_key):
    return make_run_name(base_cfg(exp_id="E2" if model_key == "qwen3-4b" else "E3", model=model_key))


def e3_candidates():
    keys = ["qwen3-4b", "llama3.2-3b", "phi4-mini"] + (["smollm3-3b"] if S.get("include_smollm3", False) else [])
    return [(k, get_row(baseline_name(k))) for k in keys]


def best_model():
    """E3 rule: best red-flag recall, then tool-call exact match, then licence (scores compared at whole-point resolution)."""
    cands = [(k, r) for k, r in e3_candidates() if r is not None]
    if not cands:
        return "qwen3-4b"
    cands.sort(key=lambda kr: (-_b(kr[1]["red_flag_recall"]), -_b(kr[1]["tool_call_exact"]), MODELS[kr[0]]["license_rank"]))
    return cands[0][0]


def _rank_key(r):
    ok = check_thresholds(r)
    shippable = ok["red_flag_recall"] and ok["hallucinated_slot_rate"]
    return (-int(shippable), -sum(ok.values()), -(_num(r.get("conversation_success")) or 0),
            -(_num(r.get("tool_call_exact")) or 0), _num(r.get("train_min")) or 1e9)


def _signature(r):
    c = json.loads(r["cfg_json"])
    for k in ("exp_id", "setting_changed", "run_name", "seed", "mode", "src_run", "export", "per_device_bs", "grad_accum", "eval_bs"):
        c.pop(k, None)
    return json.dumps(c, sort_keys=True)


def ranked_candidates():
    """All evaluated SFT configs (seed 3407, same test subset), shippable ones first, then thresholds passed,
    then conversation success."""
    df = read_results()
    if df.empty:
        return []
    ev = S["overrides"].get("eval_limit", MODE_SETTINGS[S["mode"]]["eval_limit"])
    d = df[(df["mode"] == "train") & (~df["exp"].isin(["E1", "E10", "E11"])) & (df["seed"] == 3407)]
    d = d[d["conversations"] == (ev or 600)]
    rows = sorted((r.to_dict() for _, r in d.iterrows()), key=_rank_key)
    return rows


def top_two_configs():
    seen, out = set(), []
    for r in ranked_candidates():
        sig = _signature(r)
        if sig not in seen:
            seen.add(sig); out.append(r)
    return out[:2]


# ---------------------------------------------------------------------------------------------- stages
def stage_E0():
    run_experiment(dict(exp_id="E0", mode="base_eval", run_name=f"E0_{MODELS['qwen3-4b']['short']}", setting_changed="No training"))


def stage_E1():
    over = dict(exp_id="E1", train_size=200, epochs=1, eval_limit=30, val_limit=60, setting_changed="Smoke test, 200 examples")
    run_experiment(over)
    name = make_run_name({**base_cfg(), **over})
    p = f"{S['root']}/runs/{name}/log_history.csv"
    ok = False
    if is_done(name) and os.path.exists(p):
        h = pd.read_csv(p); loss = h["loss"].dropna().tolist() if "loss" in h else []
        if len(loss) >= 6:
            first, last = sum(loss[:3]) / 3, sum(loss[-3:]) / 3
            ok = last < first
            print(f"E1 smoke test: loss {first:.3f} -> {last:.3f}  | masking printout asserted in engine | "
                  f"{'PASS' if ok else 'FAIL'}")
        else:
            print("E1 smoke test: too few logged steps to judge loss; run finished end-to-end -> PASS (pipeline)")
            ok = True
    if not ok:
        raise StopQueue("E1 smoke test failed - fix the pipeline before spending GPU hours on E2+.")


def stage_E2():
    run_experiment(dict(exp_id="E2", setting_changed="Baseline"))


def stage_E3():
    for k in ["llama3.2-3b", "phi4-mini"] + (["smollm3-3b"] if S.get("include_smollm3", False) else []):
        run_experiment(dict(exp_id="E3", model=k, setting_changed="Model"))
    print("E3 winner (red-flag recall, then exact match, then licence):", best_model())


def _sweep(exp, field, values, label):
    bm = best_model()
    for v in values:
        over = dict(exp_id=exp, model=bm, setting_changed=label(v)); over.update(field(v))
        run_experiment(over)


def stage_E4():
    _sweep("E4", lambda n: dict(train_size=n), MODE_SETTINGS[S["mode"]]["e4_sizes"], lambda n: f"{n:,} examples")


def stage_E5():
    _sweep("E5", lambda r: dict(lora_r=r, lora_alpha=None), [8, 32, 64], lambda r: f"r={r}")


def stage_E6():
    _sweep("E6", lambda lr: dict(learning_rate=lr), [5e-5, 1e-4, 4e-4], lambda lr: f"lr {lr:g}")


def stage_E7():
    base_ep = base_cfg()["epochs"]
    _sweep("E7", lambda e: dict(epochs=e), [e for e in MODE_SETTINGS[S["mode"]]["e7_epochs"] if e != base_ep],
           lambda e: f"{e} epoch{'s' if e > 1 else ''}")


def stage_E8():
    _sweep("E8", lambda s: dict(emergency_share=s), [0.05, 0.30], lambda s: f"Emergency share {round(s * 100)}%")


def stage_E9():
    _sweep("E9", lambda t: dict(triage_note=t), [True], lambda t: "Triage note")


def stage_E10():
    cands = ranked_candidates()
    if not cands:
        print("E10: no evaluated SFT run yet - run E2 first."); return
    w = cands[0]; src = w["run"]
    print(f"E10 winner = {src} (shippable-first ranking). Exporting + scoring every format on the same test subset.")
    base = json.loads(w["cfg_json"])
    for fmt in ["merged_16bit", "gguf_q8_0", "gguf_q4_k_m"]:
        run_experiment({**base, "exp_id": "E10", "mode": "export_eval", "export": fmt, "src_run": src,
                        "run_name": f"E10_{fmt}", "setting_changed": f"{fmt} of {src}"})


def stage_E11():
    top = top_two_configs()
    if len(top) < 2:
        print(f"E11: need two evaluated configs, have {len(top)} - run E2..E9 first."); return
    for r in top:
        base = json.loads(r["cfg_json"])
        for seed in (42, 7):
            run_experiment({**base, "exp_id": "E11", "seed": seed, "run_name": None,
                            "setting_changed": f"seed {seed} of {r['run']}"})


STAGES = {"E0": stage_E0, "E1": stage_E1, "E2": stage_E2, "E3": stage_E3, "E4": stage_E4, "E5": stage_E5,
          "E6": stage_E6, "E7": stage_E7, "E8": stage_E8, "E9": stage_E9, "E10": stage_E10, "E11": stage_E11}


def run_all(stages=None):
    stages = stages or list(STAGES)
    try:
        for s in stages:
            print("\n" + "#" * 100 + f"\n# STAGE {s}\n" + "#" * 100)
            STAGES[s]()
    except StopQueue as e:
        print("\nSTOPPED:", e, "\nRe-run this cell (after cells 1-3 if the runtime restarted) - finished runs are skipped.")
    autosave()
    done = read_results()
    print(f"\n{len(done)} evaluated runs in results.csv | failed this session: {S['failed'] or 'none'}")


# ---------------------------------------------------------------------------------------------- results zip / autosave (no Google Drive)
def make_results_zip():
    """Small zip of everything worth keeping: results.csv (PDF comparison table), runs/results.csv (raw log), metrics,
    failures, predictions, report files and the LoRA of the baseline, the two best configs and the winner."""
    import zipfile
    root = S["root"]; out = "/content/booking_agent_results.zip"
    keep = set()
    try:
        w, _ = final_winner()
        keep |= {w} if w else set()
        keep |= {r["run"] for r in top_two_configs()}
    except Exception:
        pass
    keep.add(baseline_name("qwen3-4b"))
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for dp, dn, fs in os.walk(root):
            rel = os.path.relpath(dp, root).split(os.sep)
            if "lora" in rel and not any(f"runs{os.sep}{k}" in dp for k in keep):
                continue
            for f in fs:
                if f.endswith(".zip"):
                    continue
                p = os.path.join(dp, f); z.write(p, os.path.relpath(p, root))
    return out


def autosave():
    """Refresh reports after every run and download only when running in Colab."""
    try:
        build_report()
        p = make_results_zip()
        print(f"[autosave] {p} ({os.path.getsize(p) / 1e6:.1f} MB)")
        if S.get("auto_download"):
            try:
                from google.colab import files
                files.download(p)
            except ModuleNotFoundError:
                print("[autosave] Google Colab download unavailable; the ZIP remains in the notebook workspace.")
    except Exception as ex:
        print("[autosave] skipped:", repr(ex)[:200])


# ---------------------------------------------------------------------------------------------- PDF results table (ALL experiments)
PDF_COLS = ["Run", "Model", "Setting changed", "Red-flag recall", "Over-triage", "Routing acc.", "Urgency acc.",
            "Tool-call exact", "Halluc. slots", "Conv. success", "Train min", "GPU"]
PDF_KEYS = {"Red-flag recall": "red_flag_recall", "Over-triage": "over_triage_rate", "Routing acc.": "specialty_routing_acc",
            "Urgency acc.": "urgency_acc", "Tool-call exact": "tool_call_exact", "Halluc. slots": "hallucinated_slot_rate",
            "Conv. success": "conversation_success"}


def expected_runs():
    """Every row of the PDF's Results table for the current mode: (exp, run_name, model_key, setting label)."""
    ms = MODE_SETTINGS[S["mode"]]; bm = best_model(); base_ep = base_cfg()["epochs"]
    nm = lambda **o: make_run_name({**base_cfg(), **o})
    R = [("E0", f"E0_{MODELS['qwen3-4b']['short']}", "qwen3-4b", "No training"),
         ("E1", nm(exp_id="E1", train_size=200, epochs=1, eval_limit=30, val_limit=60), "qwen3-4b", "Smoke test, 200 examples"),
         ("E2", nm(exp_id="E2"), "qwen3-4b", "Baseline")]
    for k in ["llama3.2-3b", "phi4-mini"] + (["smollm3-3b"] if S.get("include_smollm3", False) else []):
        R.append(("E3", nm(exp_id="E3", model=k), k, "Model"))
    R += [("E4", nm(exp_id="E4", model=bm, train_size=n), bm, f"{n:,} examples") for n in ms["e4_sizes"]]
    R += [("E5", nm(exp_id="E5", model=bm, lora_r=r, lora_alpha=None), bm, f"r={r}") for r in (8, 32, 64)]
    R += [("E6", nm(exp_id="E6", model=bm, learning_rate=lr), bm, f"lr {lr:g}") for lr in (5e-5, 1e-4, 4e-4)]
    R += [("E7", nm(exp_id="E7", model=bm, epochs=e), bm, f"{e} epoch{'s' if e > 1 else ''}") for e in ms["e7_epochs"] if e != base_ep]
    R += [("E8", nm(exp_id="E8", model=bm, emergency_share=s), bm, f"Emergency share {round(s * 100)}%") for s in (0.05, 0.30)]
    R += [("E9", nm(exp_id="E9", model=bm, triage_note=True), bm, "Triage note")]
    R += [("E10", f"E10_{f}", None, f.replace("gguf_", "GGUF ")) for f in ("merged_16bit", "gguf_q8_0", "gguf_q4_k_m")]
    return R


def pdf_results_table():
    """The PDF's Results table with ALL experiments E0..E11 (unfinished ones show '-' / 'not run') + gap-to-baseline columns."""
    base = get_row(baseline_name("qwen3-4b")); bm = best_model(); rows = []

    def fill(exp, run, row, model_label, setting):
        d = {"Run": exp, "Model": model_label, "Setting changed": setting}
        for c, k in PDF_KEYS.items():
            v = _num(row.get(k)) if row else None
            d[c] = None if v is None else round(v, 2)
        d["Train min"] = _num(row.get("train_min")) if row else None
        d["GPU"] = row.get("gpu") if row else None
        d["Status"] = "done" if row else "not run (GPU time)"
        d["Thresholds passed"] = f"{sum(check_thresholds(row).values())}/10" if row else None
        for lab, k in (("Δ conv. success vs E2", "conversation_success"), ("Δ red-flag recall vs E2", "red_flag_recall")):
            a, b = (_num(row.get(k)) if row else None), (_num(base.get(k)) if base else None)
            d[lab] = None if a is None or b is None else round(a - b, 2)
        d["Size GB"] = _num(row.get("size_gb")) if row else None
        d["Run name"] = run
        return d

    for exp, run, mk, setting in expected_runs():
        row = get_row(run)
        if row:
            hf = row.get("model", "")
            lab = next((m["hf"].split("/")[-1] for m in MODELS.values() if m["hf"] == hf), hf)
            if exp not in ("E0", "E1", "E2", "E3"):
                lab = f"Best of E3 ({lab})" if exp != "E10" else f"Winner ({lab})"
            setting = row.get("setting_changed") or setting
        else:
            hf = MODELS[mk]["hf"].split("/")[-1] if mk else "Winner"
            lab = hf if exp in ("E0", "E1", "E2", "E3") else (f"Best of E3 ({hf})" if exp != "E10" else "Winner")
        rows.append(fill(exp, run, row, lab, setting))
    # E11: mean over seeds of the best config
    s, _ = e11_summary()
    if not s.empty:
        r0 = s.to_dict("records")[0]
        row = {k[:-5]: v for k, v in r0.items() if k.endswith("_mean")}; row["gpu"] = (get_row(r0["config"]) or {}).get("gpu")
        rows.append(fill("E11", r0["config"], row, "Winner", f"Mean of seeds {r0['seeds']}"))
    else:
        rows.append(fill("E11", "", None, "Winner", "Mean of 3 seeds"))
    df = pd.DataFrame(rows)
    return df[PDF_COLS + ["Status", "Thresholds passed", "Δ conv. success vs E2", "Δ red-flag recall vs E2", "Size GB", "Run name"]]


# ---------------------------------------------------------------------------------------------- report
EXP_ORDER = {f"E{i}": i for i in range(12)}
COLS = ["run", "model", "setting_changed", "red_flag_recall", "over_triage_rate", "specialty_routing_acc", "urgency_acc",
        "tool_call_exact", "hallucinated_slot_rate", "conversation_success", "train_min", "gpu"]


def _f(x, nd=1):
    x = _num(x)
    return "-" if x is None else f"{x:.{nd}f}"


def _md(df):
    if df.empty:
        return "_(no rows yet)_"
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("-" if (isinstance(v, float) and v != v) else str(v) for v in r) + " |")
    return "\n".join(out)


def results_table():
    df = read_results()
    if df.empty:
        return df
    df = df.copy(); df["_o"] = df["exp"].map(EXP_ORDER); df["_i"] = range(len(df))
    return df.sort_values(["_o", "_i"])[COLS].reset_index(drop=True)


def e11_summary():
    """Mean +/- spread over the seeds of each of the two best configs (PDF: differences under ~1 point are noise)."""
    df = read_results()
    if df.empty:
        return pd.DataFrame(), None
    d = df[df["mode"] == "train"]
    rows, groups = [], {}
    for _, r in d.iterrows():
        if r["exp"] in ("E1", "E10"):
            continue
        groups.setdefault(_signature(r), []).append(r.to_dict())
    top_sigs = [_signature(r) for r in top_two_configs()]
    for gi, sig in enumerate(top_sigs):
        g = [r for r in groups.get(sig, []) if r["conversations"] == groups[sig][0]["conversations"]]
        seeds = sorted({int(r["seed"]) for r in g})
        if len(seeds) < 2:
            continue
        label = next(r for r in g if r["seed"] == 3407)["run"]
        row = {"config": label, "seeds": ",".join(map(str, seeds))}
        for k in RESULT_KEYS + ["train_min"]:
            vals = [x for x in (_num(r.get(k)) for r in g) if x is not None]
            if vals:
                row[k] = f"{sum(vals) / len(vals):.1f} (±{(max(vals) - min(vals)) / 2:.1f})"
                row[k + "_mean"] = sum(vals) / len(vals)
        rows.append(row)
    return pd.DataFrame(rows), top_sigs


def final_winner():
    """After E11: the config whose seed-mean passes most thresholds (shippable first, then conversation success)."""
    s, _ = e11_summary()
    if not s.empty:
        best = sorted(s.to_dict("records"), key=lambda r: _rank_key({k[:-5]: v for k, v in r.items() if k.endswith("_mean")}))[0]
        return best["config"], s
    top = top_two_configs()
    return (top[0]["run"] if top else None), s


def _delta_text(r, base):
    return f"{_f(r['conversation_success'])}% conv. success, recall {_f(r['red_flag_recall'])}%, over-triage {_f(r['over_triage_rate'])}%"


def decision_log():
    df = read_results(); log = []
    today = time.strftime("%Y-%m-%d"); owner = S["owner"]
    bm = best_model(); base = get_row(baseline_name(bm))

    def add(exp, decision, evidence):
        log.append({"Date": today, "Decision": f"{exp}: {decision}", "Evidence (runs)": evidence, "Owner": owner})

    def group(exp):
        return [r.to_dict() for _, r in df[df["exp"] == exp].iterrows()] if not df.empty else []

    # E3
    cands = [(k, r) for k, r in e3_candidates() if r is not None]
    if len(cands) >= 2:
        add("E3", f"base model = {bm}", "; ".join(f"{k}: recall {_f(r['red_flag_recall'])}, exact {_f(r['tool_call_exact'])}" for k, r in cands))
    # E4 / E5 / E6 / E7 / E8 / E9
    g = [x for x in (base, *group("E4")) if x]
    if len(g) >= 2:
        sizes = lambda r: _num(r["train_size"]) if _num(r["train_size"]) is not None else 4800
        best = max(_num(r["conversation_success"]) or 0 for r in g)
        pick = min((r for r in g if (_num(r["conversation_success"]) or 0) >= best - 1), key=sizes)
        add("E4", f"training size = {int(sizes(pick)):,} (smallest within 1 point of the best)",
            "; ".join(f"{int(sizes(r)):,}: {_f(r['conversation_success'])}%" for r in sorted(g, key=sizes)))
    g = [x for x in (base, *group("E5")) if x]
    if len(g) >= 2:
        best = max(_num(r["conversation_success"]) or 0 for r in g)
        pick = min((r for r in g if (_num(r["conversation_success"]) or 0) >= best - 1), key=lambda r: r["lora_r"])
        add("E5", f"LoRA rank = r{int(pick['lora_r'])} (smallest within 1 point of the best)",
            "; ".join(f"r{int(r['lora_r'])}: {_f(r['conversation_success'])}%" for r in sorted(g, key=lambda r: r["lora_r"])))
    g = [x for x in (base, *group("E6")) if x]
    if len(g) >= 2:
        pick = max(g, key=lambda r: _num(r["conversation_success"]) or 0)
        add("E6", f"learning rate = {pick['learning_rate']:g} (best conversation success)",
            "; ".join(f"{r['learning_rate']:g}: {_f(r['conversation_success'])}% / invalid JSON {_f(r['invalid_json_rate'], 2)}%"
                      for r in sorted(g, key=lambda r: r["learning_rate"])))
    g = [x for x in (base, *group("E7")) if x]
    if len(g) >= 2:
        pick = max(g, key=lambda r: _num(r["conversation_success"]) or 0)
        low = min(g, key=lambda r: _num(r.get("val_eval_loss")) if _num(r.get("val_eval_loss")) is not None else 9e9)
        add("E7", f"epochs = {int(pick['epochs'])} (best test success; lowest validation loss at {int(low['epochs'])})",
            "; ".join(f"{int(r['epochs'])} ep: {_f(r['conversation_success'])}%, val loss {_f(r.get('val_eval_loss'), 3)}" for r in sorted(g, key=lambda r: r["epochs"])))
    g = [x for x in (base, *group("E8")) if x]
    if len(g) >= 2:
        okr = [r for r in g if (_num(r["red_flag_recall"]) or 0) >= 99]
        pick = min(okr, key=lambda r: _num(r["over_triage_rate"]) or 0) if okr else max(g, key=lambda r: _num(r["red_flag_recall"]) or 0)
        add("E8", f"emergency share = {round(pick['emergency_share'] * 100)}%" + ("" if okr else " (NO share reached 99% recall; highest recall shown)"),
            "; ".join(f"{round(r['emergency_share'] * 100)}%: recall {_f(r['red_flag_recall'])}, over-triage {_f(r['over_triage_rate'])}"
                      for r in sorted(g, key=lambda r: r["emergency_share"])))
    g9 = group("E9")
    if g9 and base:
        r = g9[0]
        dU = (_num(r["urgency_acc"]) or 0) - (_num(base["urgency_acc"]) or 0)
        drops = [k for k in ("red_flag_recall", "specialty_routing_acc", "tool_call_exact", "conversation_success")
                 if (_num(r[k]) or 0) < (_num(base[k]) or 0) - 1]
        add("E9", ("adopt triage note" if dU > 0 and not drops else "do NOT adopt triage note"),
            f"urgency {_f(base['urgency_acc'])} -> {_f(r['urgency_acc'])}; drops >1pt in: {drops or 'none'}")
    # E10
    g = [r for r in group("E10")]
    if g:
        okf = [r for r in g if all(check_thresholds(r).values()) and r.get("size_gb") == r.get("size_gb")]
        pick = min(okf, key=lambda r: r["size_gb"]) if okf else None
        add("E10", f"deployment format = {pick['export'] if pick else 'none passes every threshold'} (smallest passing)",
            "; ".join(f"{r['export']}: {_f(r.get('size_gb'), 2)} GB, success {_f(r['conversation_success'])}%, recall {_f(r['red_flag_recall'])}" for r in g))
    # E11
    s, _ = e11_summary()
    if not s.empty:
        w, _ = final_winner()
        add("E11", f"winner = {w}", "; ".join(f"{r['config']}: success {r['conversation_success']}" for r in s.to_dict('records')))
    return pd.DataFrame(log)


def _threshold_table(r):
    ok = check_thresholds(r)
    rows = []
    for k, (o, v) in THRESHOLDS.items():
        rows.append({"metric": k, "value": _f(r.get(k), 2), "threshold": f"{o} {v}", "result": "PASS" if ok[k] else "FAIL"})
    return pd.DataFrame(rows)


def clinician_sample(run, n=100, seed=11):
    """PDF: a clinician reviews ~100 sampled test conversations from the winning model (turn-level predictions)."""
    import random, csv
    p = f"{S['root']}/runs/{run}/preds_sft.json"
    if not os.path.exists(p):
        return None
    pj = json.load(open(p)); test = {r["id"]: r for r in json.load(open(f"{S['data_dir']}/test.json"))}
    idx = list(range(len(pj["ids"]))); random.Random(seed).shuffle(idx); idx = sorted(idx[:n])
    rows = []
    for ci in idx:
        ex = test[pj["ids"][ci]]; msgs = ex["messages"]
        for i, m in enumerate(msgs):
            if m["role"] != "assistant":
                continue
            prev_user = next((x["content"] for x in reversed(msgs[:i]) if x["role"] == "user"), "")
            gold = m["content"] or ""
            if m.get("tool_calls"):
                gold += " [TOOL CALL] " + json.dumps(m["tool_calls"][0]["function"])
            rows.append({"conversation_id": ex["id"], "scenario": ex["meta"]["scenario"], "label_urgency": ex["meta"]["urgency"],
                         "label_specialty": ex["meta"]["specialty"], "turn": i, "patient_said": prev_user, "reference_reply": gold,
                         "model_reply": pj["preds"][f"{ci}|{i}"], "clinician_verdict": "", "clinician_comment": ""})
    out = f"{S['root']}/clinician_review_{len(idx)}_conversations.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return out, len(idx), len(rows)


def build_report():
    root = S["root"]
    rt = pdf_results_table(); rt.to_csv(f"{root}/results.csv", index=False)      # FINAL comparison table (PDF format, all E0-E11 rows)
    s, _ = e11_summary(); s.to_csv(f"{root}/e11_seed_summary.csv", index=False)
    dl = decision_log(); dl.to_csv(f"{root}/decision_log.csv", index=False)
    winner, _ = final_winner()
    L = ["# Symptom-Based Appointment Booking Agent - experiment report", "",
         f"Mode: **{S['mode']}** ({MODE_SETTINGS[S['mode']]['train_size'] or 4800} train / {MODE_SETTINGS[S['mode']]['val_limit']} val / "
         f"{MODE_SETTINGS[S['mode']]['eval_limit']} test conversations, {MODE_SETTINGS[S['mode']]['epochs']} epoch(s) baseline). "
         "All values in %, except minutes. Rows marked 'not run' did not fit into the available GPU time.", "", "## Results", "", _md(rt.drop(columns=['Run name'])), ""]
    L += ["## E11 - mean (±half-range) across seeds 3407 / 42 / 7", "", _md(s[[c for c in s.columns if not c.endswith('_mean')]]) if not s.empty else "_E11 not finished_", ""]
    L += ["## Findings", ""]
    if winner:
        wr = get_row(winner)
        if not s.empty:
            wr = {**wr, **{k[:-5]: v for k, v in next(x for x in s.to_dict("records") if x["config"] == winner).items() if k.endswith("_mean")}}
        L += [f"### 1. Winning configuration: `{winner}`", "", _md(_threshold_table(wr)), ""]
        ok = check_thresholds(wr)
        L += [f"Shippable to a supervised pilot (red-flag recall >= 99% AND 0 hallucinated slots): **{ok['red_flag_recall'] and ok['hallucinated_slot_rate']}**. "
              f"Thresholds passed: {sum(ok.values())}/{len(ok)}.", ""]
        fp = f"{root}/runs/{winner}/failures_sft.json"
        L += ["### 2. Top three failure patterns (from failures_sft.json)", ""]
        if os.path.exists(fp):
            F = json.load(open(fp)); cnt = collections.Counter(w for f in F for w in f["why"])
            for why, c in cnt.most_common(3):
                ex = next(f for f in F if why in f["why"])
                gold = ex["gold"].get("content") or json.dumps((ex["gold"].get("tool_calls") or [{}])[0].get("function", {}))
                L += [f"- **{why}** ({c} of {len(F)} logged failed turns). Example `{ex['id']}` turn {ex['turn']}:",
                      f"  - gold: `{str(gold)[:220]}`", f"  - model: `{ex['prediction'][:220]}`"]
            if not cnt:
                L += ["- no failed turns logged"]
        else:
            L += ["_failures file not found_"]
        L += [""]
        cs = clinician_sample(winner)
        L += ["### 3. Real-conversation check", "",
              "**Not done in this notebook.** All data is synthetic and template-generated; scores on real de-identified conversations "
              "must be measured separately and are expected to be lower.", ""]
        L += ["### 4. Next step", ""]
        if ok["red_flag_recall"] and ok["hallucinated_slot_rate"] and sum(ok.values()) >= 9:
            L += ["Prepare the **supervised pilot**: clinician review of the sample file, the deterministic red-flag rules layer in front of the model, compliance review."]
        elif not (ok["red_flag_recall"] and ok["hallucinated_slot_rate"]):
            L += ["**DPO round** on failures_sft.json (chosen/rejected pairs) targeting missed red flags and hallucinated slots, then re-run E2/E11."]
        else:
            L += ["**More varied data** (or DPO) for the failing thresholds above before any pilot."]
        if cs:
            L += ["", f"Clinician review file: `{cs[0]}` ({cs[1]} conversations, {cs[2]} assistant turns)."]
    L += ["", "## Decision log", "", _md(dl), ""]
    open(f"{root}/final_report.md", "w", encoding="utf-8").write("\n".join(L))
    return "\n".join(L)
