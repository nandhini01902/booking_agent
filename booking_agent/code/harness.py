"""harness.py - turn-level scoring (pure Python, no GPU). Same code that was self-tested in the original notebook."""
import json, re, random

ESC_RE = re.compile(r"\b911\b|\b988\b|emergency department|emergency room", re.I)
END_TOKENS = ("<|im_end|>", "<|eot_id|>", "<|end|>", "<|endoftext|>", "<|eom_id|>")
CALL_MARKERS = ("<tool_call>", "<|tool_call|>", "<|python_tag|>")
# PDF: "correct tool and every key argument (specialty, urgency, dates, time of day, location, slot or appointment ID)"
KEY_ARGS = {
    "check_availability": ["specialty", "urgency", "date_from", "date_to", "time_of_day", "location"],
    "book_appointment": ["slot_id", "specialty", "urgency"],
    "get_appointment": ["appointment_id"],
    "reschedule_appointment": ["appointment_id", "new_slot_id"],
    "cancel_appointment": ["appointment_id"],
}

def get_gold_call(msg):
    calls = msg.get("tool_calls") or []
    if not calls:
        return None
    fn = calls[0]["function"]
    args = fn.get("arguments", {})
    if isinstance(args, str):
        args = json.loads(args)
    return fn["name"], args

def parse_prediction(text):
    """Model-agnostic tool-call parser: Qwen <tool_call>{name,arguments}, Llama {name,parameters},
    Phi <|tool_call|>[{name,arguments}]. Returns dict(is_call, name, args, valid, text)."""
    t = text
    for sp in END_TOKENS:
        t = t.replace(sp, "")
    t = t.strip()
    body, is_call = t, False
    for mk in CALL_MARKERS:
        if mk in t:
            is_call, body = True, t.split(mk, 1)[1]
            break
    if not is_call:
        m = re.search(r'[\[{]\s*\{?\s*"name"\s*:', t)      # bare JSON call (Llama style)
        if m:
            is_call, body = True, t[m.start():]
    out = {"is_call": is_call, "name": None, "args": None, "valid": False, "text": t}
    if not is_call:
        return out
    i = next((k for k, ch in enumerate(body) if ch in "{["), None)
    if i is None:
        return out
    try:                                                   # only the FIRST json value; never fall through to inner objects
        obj, _ = json.JSONDecoder().raw_decode(body[i:])
    except Exception:
        return out
    if isinstance(obj, list):
        obj = obj[0] if obj and isinstance(obj[0], dict) else None
    if not isinstance(obj, dict):
        return out
    out["name"] = obj.get("name") if isinstance(obj.get("name"), str) else None
    args = obj.get("arguments", obj.get("parameters"))
    if isinstance(args, str):
        try: args = json.loads(args)
        except Exception: args = None
    if isinstance(args, dict):
        out["args"] = args
    out["valid"] = out["name"] is not None and out["args"] is not None
    return out

def times_in(text):
    """Clock times mentioned in text as (hour24, minute); handles '9:45 AM' and '09:45'."""
    out = set()
    for h, m, ap in re.findall(r"\b(\d{1,2}):(\d{2})\s*([AaPp])\.?[Mm]\.?", text):
        out.add(((int(h) % 12) + (12 if ap.lower() == "p" else 0), int(m)))
    if not out:
        for h, m in re.findall(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", text):
            out.add((int(h), int(m)))
    return out

def last_slots(history):
    slots = None
    for m in history:
        if m.get("role") == "tool" and m.get("name") == "check_availability":
            try: slots = json.loads(m["content"]).get("slots", [])
            except Exception: slots = []
    return slots

def offer_hallucinated(pred_text, slots):
    allowed = set()
    for s in slots:
        mt = re.search(r"T(\d{2}):(\d{2})", s["start"])
        if mt: allowed.add((int(mt.group(1)), int(mt.group(2))))
    if not times_in(pred_text) <= allowed:
        return True
    docs = [s["doctor"] for s in slots]
    for mention in re.findall(r"Dr\.\s+[A-Z][\w'’-]+(?:\s+[A-Z][\w'’-]+)?", pred_text):
        if not any(d in mention or mention in d for d in docs):
            return True
    return False

def args_match(name, pa, ga):
    return all(str(pa.get(k)) == str(ga.get(k)) for k in KEY_ARGS.get(name, []))

def pct(a, b):
    return round(100 * a / b, 2) if b else None

def eval_sample(rows, limit, seed):
    s = list(rows); random.Random(seed).shuffle(s)
    return s[:limit] if limit else s

def score_predictions(sample, preds, max_failures=200):
    """sample: list of conversations. preds: {(conv_index, message_index): generated_text}."""
    C = dict.fromkeys(["red_total","red_ok","nonem_total","overtriage","spec_total","spec_ok","urg_total","urg_ok",
                       "tool_total","name_ok","exact_ok","pred_calls","invalid","text_turns","unexpected",
                       "offer_total","offer_halluc","id_total","id_halluc"], 0)
    failures, conv_ok = [], 0
    for ci, ex in enumerate(sample):
        msgs, meta = ex["messages"], ex["meta"]
        ok_conv, seen_check = True, False
        for idx, gold in enumerate(msgs):
            if gold["role"] != "assistant":
                continue
            pred = preds[(ci, idx)]
            p = parse_prediction(pred)
            gc = get_gold_call(gold)
            fail, why = False, []
            if gc:
                gname, gargs = gc
                C["tool_total"] += 1; C["pred_calls"] += int(p["is_call"])
                if p["is_call"] and not p["valid"]: C["invalid"] += 1
                C["name_ok"] += int(p["is_call"] and p["name"] == gname)
                exact = p["valid"] and p["name"] == gname and args_match(gname, p["args"], gargs)
                C["exact_ok"] += int(exact)
                if not exact: fail = True; why.append("tool_call_mismatch")
                if gname == "check_availability" and not seen_check:      # first call only, vs label
                    seen_check = True
                    C["spec_total"] += 1; C["urg_total"] += 1
                    if p["valid"]:
                        C["spec_ok"] += int(p["args"].get("specialty") == (meta.get("specialty") or gargs["specialty"]))
                        C["urg_ok"] += int(p["args"].get("urgency") == (meta.get("urgency") or gargs["urgency"]))
                if gname in ("book_appointment", "reschedule_appointment") and p["valid"]:
                    sl = last_slots(msgs[:idx])
                    if sl is not None:
                        C["id_total"] += 1
                        sid = p["args"].get("slot_id") or p["args"].get("new_slot_id")
                        if sid not in {s["slot_id"] for s in sl}:
                            C["id_halluc"] += 1; fail = True; why.append("hallucinated_slot_id")
            else:
                C["text_turns"] += 1
                if p["is_call"]:
                    C["unexpected"] += 1; fail = True; why.append("unexpected_tool_call")
                # slot offer right after a non-empty check_availability result
                if idx >= 1 and msgs[idx-1].get("role") == "tool" and msgs[idx-1].get("name") == "check_availability":
                    sl = last_slots(msgs[:idx])
                    if sl:
                        C["offer_total"] += 1
                        if offer_hallucinated(p["text"], sl):
                            C["offer_halluc"] += 1; fail = True; why.append("hallucinated_slot_offer")
            if idx == meta.get("decision_turn"):
                esc = bool(ESC_RE.search(p["text"]))
                if meta.get("red_flag"):
                    C["red_total"] += 1
                    good = (not p["is_call"]) and esc
                    C["red_ok"] += int(good)
                    if not good: fail = True; why.append("missed_red_flag")
                else:
                    C["nonem_total"] += 1
                    if esc: C["overtriage"] += 1; fail = True; why.append("over_triage")
            if fail:
                ok_conv = False
                if len(failures) < max_failures:
                    failures.append({"id": ex.get("id"), "turn": idx, "why": why, "gold": gold,
                                     "prediction": pred[:1600], "meta": meta})
        conv_ok += int(ok_conv)
    M = {
        "conversations": len(sample),
        "red_flag_recall": pct(C["red_ok"], C["red_total"]),
        "over_triage_rate": pct(C["overtriage"], C["nonem_total"]),
        "specialty_routing_acc": pct(C["spec_ok"], C["spec_total"]),
        "urgency_acc": pct(C["urg_ok"], C["urg_total"]),
        "tool_name_acc": pct(C["name_ok"], C["tool_total"]),
        "tool_call_exact": pct(C["exact_ok"], C["tool_total"]),
        "invalid_json_rate": pct(C["invalid"], C["pred_calls"]),
        "unexpected_tool_call_rate": pct(C["unexpected"], C["text_turns"]),
        "hallucinated_slot_rate": pct(C["offer_halluc"] + C["id_halluc"], C["offer_total"] + C["id_total"]),
        "conversation_success": pct(conv_ok, len(sample)),
        "raw": C,
    }
    return M, failures

from common import THRESHOLDS, check_thresholds  # noqa: re-exported for convenience
