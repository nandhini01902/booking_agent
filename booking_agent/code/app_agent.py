"""app_agent.py - the booking agent: rules layer -> fine-tuned LLM -> tool execution -> guarded reply.
Reuses parse_prediction / last_slots / offer_hallucinated / ESC_RE from the SAME harness.py that scored E0-E11."""
import json, sys
sys.path.insert(0, "/home/booking_agent/code")
sys.path.insert(0, "/content/code")
from harness import parse_prediction, last_slots, offer_hallucinated, times_in, ESC_RE
from app_safety import check_red_flags, emergency_reply, LOCKED_TEXT
from app_backend import ClinicBackend, format_slots

MAX_TOOL_ROUNDS = 5
SORRY = "Sorry, I had trouble processing that. Could you rephrase, or tell me again what you need?"


class BookingAgent:
    """generate_fn(messages, tools) -> raw model text (see app_llm.LocalLLM.generate). One instance = one conversation."""

    def __init__(self, generate_fn, tools, system_msg, backend: ClinicBackend, verbose=False):
        self.gen, self.tools, self.system, self.backend, self.verbose = generate_fn, tools, system_msg, backend, verbose
        self.history = []                 # messages after the system prompt, dataset format
        self.locked = False               # set after an emergency: no model, no tools, no booking
        self.events = []                  # audit trail: rules hits, tool calls, guard actions

    # ------------------------------------------------------------------ helpers
    def _ev(self, kind, **kw):
        self.events.append({"event": kind, **kw})
        if self.verbose:
            print(f"   [{kind}] {kw}")

    def _messages(self):
        return [self.system] + self.history

    # ------------------------------------------------------------------ one patient turn
    def step(self, user_text):
        user_text = (user_text or "").strip()
        if not user_text:
            return "Please tell me what's going on or what you'd like to book."
        self.history.append({"role": "user", "content": user_text})

        # 1) deterministic rules layer: runs first, on EVERY user message, cannot be overridden by the model
        hits = check_red_flags(user_text)
        if hits:
            self._ev("red_flag_rule", hits=hits)
            self.locked = True
            return self._say(emergency_reply(hits))
        if self.locked:
            self._ev("locked_turn")
            return self._say(LOCKED_TEXT)

        # 2) model <-> tools loop
        for _ in range(MAX_TOOL_ROUNDS):
            raw = self.gen(self._messages(), self.tools)
            p = parse_prediction(raw)
            if not p["is_call"]:
                return self._say(self._guard_text(p["text"]))
            if not p["valid"]:
                self._ev("invalid_tool_call", raw=raw[:300])
                return self._say(SORRY)
            name, args = p["name"], p["args"]
            if self.locked or (args.get("urgency") == "emergency"):                       # defence in depth
                self._ev("blocked_emergency_tool", name=name)
                self.locked = True
                return self._say(emergency_reply([("model_emergency", "medical")]))
            result = self.backend.execute(name, args)
            self._ev("tool", name=name, args=args, ok="error" not in result)
            self.history.append({"role": "assistant", "content": "",
                                 "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}]})
            self.history.append({"role": "tool", "name": name, "content": json.dumps(result)})
        return self._say(SORRY)

    def _say(self, text):
        self.history.append({"role": "assistant", "content": text})
        return text

    # ------------------------------------------------------------------ output guard: never show a slot the tool did not return
    def _guard_text(self, text):
        if len(self.history) >= 1 and self.history[-1].get("role") == "tool" and self.history[-1].get("name") == "check_availability":
            slots = last_slots(self.history)
            if slots is not None and len(slots) == 0 and times_in(text):          # tool returned nothing, model invented times
                self._ev("guard_no_slots_text", model_text=text[:300])
                return "I'm sorry, there are no openings in that window. Would you like me to search a different date range or location?"
            if slots and offer_hallucinated(text, slots):
                self._ev("guard_replaced_hallucinated_offer", model_text=text[:300])
                return format_slots(slots)
        if text.strip() == "":
            self._ev("empty_reply")
            return SORRY
        return text
