"""app_llm.py - load the winning LoRA (same call as Cell 8 / engine.py) and expose generate(messages, tools) -> raw text."""
import os, json, glob, sys
sys.path.insert(0, "/home/booking_agent/code")
sys.path.insert(0, "/content/code")


def pick_run(root, override=None):
    """Winning run name. Order: explicit override -> orchestrator's final_winner() -> best conversation_success in runs/results.csv
    among runs whose LoRA folder exists (works after RESTORE_PREVIOUS in a fresh session)."""
    if override:
        assert os.path.exists(f"{root}/runs/{override}/lora/adapter_config.json"), f"no LoRA for run '{override}'"
        return override
    try:
        import orchestrator as O
        w, _ = O.final_winner()
        if w and os.path.exists(f"{root}/runs/{w}/lora/adapter_config.json"):
            return w
    except Exception:
        pass
    import pandas as pd
    p = f"{root}/runs/results.csv"
    if os.path.exists(p):
        df = pd.read_csv(p)
        df = df[(df["mode"] == "train") & (df["exp"] != "E1")].sort_values("conversation_success", ascending=False)
        for r in df["run"]:
            if os.path.exists(f"{root}/runs/{r}/lora/adapter_config.json"):
                return r
    found = glob.glob(f"{root}/runs/*/lora/adapter_config.json")
    assert found, "No saved LoRA found under runs/. Run E2 first (cell 5) or restore the results zip (RESTORE_PREVIOUS=True in cell 2)."
    return os.path.basename(os.path.dirname(os.path.dirname(found[0])))


class LocalLLM:
    def __init__(self, root, run=None, max_new_tokens=256, max_seq_length=2048):
        from unsloth import FastLanguageModel
        import torch
        self.torch, self.max_new = torch, max_new_tokens
        self.run = pick_run(root, run)
        print("Loading LoRA of run:", self.run)
        self.model, self.tok = FastLanguageModel.from_pretrained(f"{root}/runs/{self.run}/lora", max_seq_length=max_seq_length, load_in_4bit=True)
        FastLanguageModel.for_inference(self.model)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        from harness import END_TOKENS
        self.end_tokens = END_TOKENS
        eos = {self.tok.eos_token_id}
        for t in END_TOKENS:
            i = self.tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i >= 0 and i != self.tok.unk_token_id:
                eos.add(i)
        self.eos = [i for i in eos if i is not None]

    def generate(self, messages, tools):
        text = self.tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)
        enc = self.tok(text, add_special_tokens=False, return_tensors="pt").to("cuda")
        with self.torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=self.max_new, do_sample=False, use_cache=True,
                                      pad_token_id=self.tok.pad_token_id, eos_token_id=self.eos)
        txt = self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=False)
        cut = [txt.find(t) for t in self.end_tokens if t in txt]
        return txt[:min(cut)] if cut else txt
