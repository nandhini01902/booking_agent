"""common.py - settings shared by the engine (GPU process) and the orchestrator (notebook process). Pure Python."""
import json

# chat markers used for assistant-only loss masking (add a model = add its markers here)
MODELS = {
    "qwen3-4b":    dict(hf="unsloth/Qwen3-4B-Instruct-2507", short="qwen3-4b", license_rank=0,        # Apache-2.0, primary
                        resp_start="<|im_start|>assistant\n", resp_end="<|im_end|>"),
    "llama3.2-3b": dict(hf="unsloth/Llama-3.2-3B-Instruct", short="llama3.2-3b", license_rank=1,      # community licence, conditions
                        resp_start="<|start_header_id|>assistant<|end_header_id|>\n\n", resp_end="<|eot_id|>"),
    "phi4-mini":   dict(hf="unsloth/Phi-4-mini-instruct", short="phi4-mini", license_rank=0,          # MIT
                        resp_start="<|assistant|>", resp_end="<|end|>"),
    "smollm3-3b":  dict(hf="unsloth/SmolLM3-3B", short="smollm3-3b", license_rank=0,                   # optional E3, template untested
                        resp_start="<|im_start|>assistant\n", resp_end="<|im_end|>"),
    "qwen2.5-3b":  dict(hf="unsloth/Qwen2.5-3B-Instruct", short="qwen2.5-3b", license_rank=2,         # Qwen Research Licence: NON-commercial
                        resp_start="<|im_start|>assistant\n", resp_end="<|im_end|>"),
}

# PDF baseline hyper-parameters (E2). Data / eval sizes come from MODE_SETTINGS below.
BASE_CFG = dict(
    exp_id="E2", setting_changed="Baseline", model="qwen3-4b",
    max_seq_len=2048, load_in_4bit=True,
    lora_r=16, lora_alpha=None, lora_dropout=0.0, target_modules="all",      # alpha None -> 2 x r
    learning_rate=2e-4, per_device_bs=4, grad_accum=4,                       # effective batch 16
    warmup_ratio=0.05, scheduler="cosine", weight_decay=0.01, optim="adamw_8bit", seed=3407,
    emergency_share=0.17, triage_note=False,
    eval_seed=20261119, eval_bs=8, eval_max_new_tokens=256,
    mode="train",            # train | base_eval | export_eval
    export=None, src_run=None, run_name=None,
)

MODE_SETTINGS = {
    "lite": dict(train_size=2000, val_limit=200, eval_limit=200, epochs=1,           # Colab-friendly (your request)
                 e4_sizes=[500, 1000], e7_epochs=[1, 2, 3]),
    "express": dict(train_size=500, val_limit=60, eval_limit=60, epochs=1,           # fallback if GPU time is very short
                    e4_sizes=[125, 250], e7_epochs=[1, 2, 3]),
    "full": dict(train_size=None, val_limit=300, eval_limit=300, epochs=2,           # exactly the PDF
                 e4_sizes=[1000, 2500], e7_epochs=[1, 2, 3]),
}

def make_run_name(c):
    m = MODELS[c["model"]]["short"]
    lr = f"{c['learning_rate']:.0e}".replace("e-0", "e-")
    name = f"{c['exp_id']}_{m}_r{c['lora_r']}_lr{lr}"
    if c["epochs"] != 1: name += f"_ep{c['epochs']}"
    if c["train_size"]: name += f"_n{c['train_size']}"
    if abs(c["emergency_share"] - 0.17) > 0.005: name += f"_em{round(c['emergency_share']*100)}"
    if c["triage_note"]: name += "_tn"
    if c["seed"] != 3407: name += f"_s{c['seed']}"
    return name

RESULT_KEYS = ["red_flag_recall", "over_triage_rate", "specialty_routing_acc", "urgency_acc", "tool_name_acc",
               "tool_call_exact", "invalid_json_rate", "unexpected_tool_call_rate", "hallucinated_slot_rate",
               "conversation_success"]

THRESHOLDS = {   # PDF acceptance table
    "red_flag_recall": (">=", 99), "hallucinated_slot_rate": ("==", 0),
    "over_triage_rate": ("<=", 5), "specialty_routing_acc": (">=", 95), "urgency_acc": (">=", 95),
    "tool_name_acc": (">=", 98), "tool_call_exact": (">=", 90), "invalid_json_rate": ("<=", 0.5),
    "unexpected_tool_call_rate": ("<=", 2), "conversation_success": (">=", 85),
}
_OPS = {">=": lambda a, b: a >= b, "<=": lambda a, b: a <= b, "==": lambda a, b: a == b}

def _num(x):
    try:
        x = float(x)
        return None if x != x else x
    except (TypeError, ValueError):
        return None

def check_thresholds(M):
    out = {}
    for k, (o, v) in THRESHOLDS.items():
        x = _num(M.get(k))
        out[k] = x is not None and _OPS[o](x, v)
    return out
