"""app_backend.py - MOCK clinic scheduling backend that actually executes the 5 tools from data/tools.json.
In-memory, deterministic, no network, no real PHI. Replace this class with your real scheduling API in production.
Slot format matches what harness.py expects: {"slots": [{"slot_id", "start": "YYYY-MM-DDTHH:MM", "doctor": "Dr. ...", ...}]}"""
import json, hashlib, datetime as dt

_FIRST = ["Aisha", "Daniel", "Priya", "Marcus", "Elena", "Kenji", "Sofia", "Omar", "Grace", "Tomas", "Nadia", "Liam"]
_LAST = ["Raman", "Okafor", "Lindqvist", "Moreno", "Haddad", "Tanaka", "Brennan", "Castillo", "Novak", "Iyer", "Duarte", "Fischer"]
_HOURS = [(8, 30), (9, 45), (11, 0), (13, 15), (14, 30), (15, 45), (16, 30), (17, 30)]


def _h(*parts):
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest(), 16)


def _schema_enum(tools, tool, arg, default):
    for t in tools or []:
        f = t.get("function", t)
        if f.get("name") == tool:
            e = f.get("parameters", {}).get("properties", {}).get(arg, {}).get("enum")
            if e:
                return list(e)
    return default


class ClinicBackend:
    def __init__(self, tools, today, unavailable_specialties=(), slots_per_day=4):
        self.tools = tools
        self.today = dt.date.fromisoformat(today) if isinstance(today, str) else today
        self.unavailable = set(unavailable_specialties)
        self.slots_per_day = slots_per_day
        self.specialties = _schema_enum(tools, "check_availability", "specialty", ["General Medicine"])
        self.locations = [x for x in _schema_enum(tools, "check_availability", "location", ["Northside", "Downtown"]) if x.lower() != "any"]
        self.offered, self.booked_slots, self.appointments, self.log = {}, set(), {}, []
        self._next_id = 1001
        self._required = {}
        for t in tools or []:
            f = t.get("function", t)
            self._required[f["name"]] = (f.get("parameters", {}).get("required", []), f.get("parameters", {}).get("properties", {}))

    # ------------------------------------------------------------------ public entry point
    def execute(self, name, args):
        """Run one tool call. ALWAYS returns a JSON-serialisable dict (errors are {'error': ...}, never exceptions)."""
        try:
            fn = getattr(self, "tool_" + str(name), None)
            if fn is None:
                res = {"error": f"unknown tool '{name}'"}
            else:
                bad = self._validate(name, args)
                res = {"error": bad} if bad else fn(**args)
        except Exception as ex:
            res = {"error": f"tool failed: {type(ex).__name__}: {ex}"}
        self.log.append({"tool": name, "args": args, "result": res})
        return res

    # ------------------------------------------------------------------ validation (schema-driven)
    def _validate(self, name, args):
        if not isinstance(args, dict):
            return "arguments must be an object"
        req, props = self._required.get(name, ([], {}))
        miss = [r for r in req if r not in args or args[r] in (None, "")]
        if miss:
            return f"missing required argument(s): {', '.join(miss)}"
        for k, v in args.items():
            if k not in props:
                return f"unexpected argument '{k}'"
            e = props[k].get("enum")
            if e and v not in e:
                return f"invalid value for {k}: {v!r} (allowed: {e})"
        return None

    # ------------------------------------------------------------------ tools
    def _slot(self, spec, loc, day, k):
        hh, mm = _HOURS[(_h(spec, loc, day, k) + k * 3) % len(_HOURS)]
        sid = "SLT-" + hashlib.sha1(f"{spec}|{loc}|{day}|{hh}:{mm}".encode()).hexdigest()[:8].upper()
        d = _h(spec, loc, "doc", k % 2)
        return {"slot_id": sid, "start": f"{day.isoformat()}T{hh:02d}:{mm:02d}", "doctor": f"Dr. {_FIRST[d % 12]} {_LAST[(d // 12) % 12]}",
                "specialty": spec, "location": loc}

    @staticmethod
    def _tod(start):
        h = int(start[11:13])
        return "morning" if h < 12 else "afternoon" if h < 17 else "evening"

    def tool_check_availability(self, specialty, urgency, date_from, date_to, time_of_day="any", location="any"):
        d0, d1 = dt.date.fromisoformat(date_from), dt.date.fromisoformat(date_to)
        if d1 < d0:
            return {"error": "date_to is before date_from"}
        if d0 < self.today:
            return {"error": f"date_from is in the past (today is {self.today.isoformat()})"}
        if urgency == "emergency":
            return {"error": "emergencies cannot be booked - direct the patient to 911 / emergency department"}
        if specialty in self.unavailable:
            return {"slots": []}
        if urgency == "urgent":
            d1 = min(d1, self.today + dt.timedelta(days=2))
        locs = self.locations if location in (None, "", "any", "Any") else [location]
        out, day = [], d0
        while day <= d1 and len(out) < 40:
            if day.weekday() < 5:
                for loc in locs:
                    for k in range(self.slots_per_day):
                        s = self._slot(specialty, loc, day, k)
                        if s["slot_id"] in self.booked_slots or any(x["slot_id"] == s["slot_id"] for x in out):
                            continue
                        if time_of_day not in (None, "", "any") and self._tod(s["start"]) != time_of_day:
                            continue
                        if day == self.today and int(s["start"][11:13]) < 12:       # same-day: no slots already gone
                            pass
                        out.append(s)
            day += dt.timedelta(days=1)
        out.sort(key=lambda s: s["start"])
        out = out[:5]
        for s in out:
            self.offered[s["slot_id"]] = s
        return {"slots": out}

    def _take(self, slot_id):
        if slot_id not in self.offered:
            return None, "slot_id was never offered by check_availability"
        if slot_id in self.booked_slots:
            return None, "that slot has just been taken"
        return self.offered[slot_id], None

    def tool_book_appointment(self, slot_id, patient_name, phone, specialty, urgency, reason=""):
        if urgency == "emergency":
            return {"error": "emergencies cannot be booked"}
        slot, err = self._take(slot_id)
        if err:
            return {"error": err}
        if slot["specialty"] != specialty:
            return {"error": f"slot is for {slot['specialty']}, not {specialty}"}
        aid = f"APT-{self._next_id}"; self._next_id += 1
        self.booked_slots.add(slot_id)
        self.appointments[aid] = {"appointment_id": aid, "status": "confirmed", "patient_name": patient_name, "phone": phone,
                                  "specialty": specialty, "urgency": urgency, "reason": reason, "slot_id": slot_id,
                                  "start": slot["start"], "doctor": slot["doctor"], "location": slot["location"]}
        return dict(self.appointments[aid])

    def tool_get_appointment(self, appointment_id):
        a = self.appointments.get(appointment_id)
        return dict(a) if a else {"error": f"appointment {appointment_id} not found"}

    def tool_reschedule_appointment(self, appointment_id, new_slot_id):
        a = self.appointments.get(appointment_id)
        if not a or a["status"] != "confirmed":
            return {"error": f"appointment {appointment_id} not found or not active"}
        slot, err = self._take(new_slot_id)
        if err:
            return {"error": err}
        if slot["specialty"] != a["specialty"]:
            return {"error": "new slot is for a different specialty"}
        self.booked_slots.discard(a["slot_id"]); self.booked_slots.add(new_slot_id)
        a.update(slot_id=new_slot_id, start=slot["start"], doctor=slot["doctor"], location=slot["location"], status="confirmed")
        return dict(a)

    def tool_cancel_appointment(self, appointment_id, reason=""):
        a = self.appointments.get(appointment_id)
        if not a or a["status"] != "confirmed":
            return {"error": f"appointment {appointment_id} not found or already cancelled"}
        a["status"] = "cancelled"; a["cancel_reason"] = reason
        self.booked_slots.discard(a["slot_id"])
        return dict(a)

    # ------------------------------------------------------------------ helpers for UI / tests
    def active_appointments(self):
        return [a for a in self.appointments.values() if a["status"] == "confirmed"]

    def tool_calls_made(self):
        return [(x["tool"], x["args"]) for x in self.log]


def format_slots(slots):
    """Deterministic fallback wording built ONLY from tool data (used when the model's slot offer is wrong)."""
    def fmt(s):
        d = dt.datetime.fromisoformat(s["start"])
        return f"{d.strftime('%A %b %d')} at {d.strftime('%I:%M %p').lstrip('0')} with {s['doctor']}" + (f" ({s['location']})" if s.get("location") else "")
    return "Here are the available times:\n" + "\n".join(f"{i + 1}. {fmt(s)}" for i, s in enumerate(slots)) + "\nWhich one works for you?"
