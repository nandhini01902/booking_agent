"""app_safety.py - deterministic red-flag RULES LAYER that runs BEFORE the model (PDF: 'second safety net').
Pure Python. DRAFT rules: they need clinician sign-off before any patient-facing use.
Policy: over-escalating is acceptable, missing an emergency is not. Matching is on the patient's own words only."""
import re

_F = re.I

# (id, category, regex).  category "crisis" -> 988 + 911 text, "medical" -> 911 text.
RULES = [
    ("cardiac_chest_pain", "medical",
     r"chest (pain|pressure|tightness|crush\w*)|crushing (chest|pain)|pain (going|spreading|radiating|shooting) (down|to|into) (my |the )?(left )?(arm|jaw)|"
     r"(arm|jaw) pain.{0,40}chest|elephant (sitting )?on (my )?chest|heart attack"),
    ("stroke_signs", "medical",
     r"face (is )?droop\w*|droop\w* face|slurred speech|(can'?t|cannot|unable to) (speak|talk|move (my )?(arm|leg))|"
     r"sudden(ly)? (weak|numb)\w*.{0,30}(one side|face|arm|leg)|(one side|half) of (my )?(body|face).{0,20}(weak|numb|dead)|think i'?m having a stroke|stroke"),
    ("anaphylaxis", "medical",
     r"anaphyla\w+|throat (is )?(closing|swelling|swollen)|(lips?|tongue|face) (is |are )?swell\w+.{0,60}(breath|allerg|sting|ate|eaten)|"
     r"(allergic reaction|bee sting|ate peanuts?|peanut).{0,60}(can'?t breathe|trouble breathing|swelling|hives all over)"),
    ("breathing", "medical",
     r"(can'?t|cannot|unable to|struggling to|hard to|trouble|difficulty) (breathe|breathing|catch (my )?breath)|gasping for (air|breath)|"
     r"(turning|going|turned) blue|lips (are )?blue|not breathing|stopped breathing|shortness of breath at rest"),
    ("sudden_vision_loss", "medical",
     r"sudden(ly)? (lost|loss of|can'?t see|went blind|blind\w*|vision loss|lost vision|lost my vision)|(lost|losing) (all )?(my )?vision (suddenly|in)|"
     r"curtain (coming|came|over|across|falling).{0,20}(eye|vision)|went blind"),
    ("infant_fever", "medical",
     r"(newborn|infant|baby|(\d+|one|two|three|four|five|six|seven|eight|nine|ten)[ -]?(day|week)s?[ -]old)\b.{0,80}(fever|temperature|\b10[0-9](\.\d)?\b)|"
     r"(fever|temperature).{0,80}(newborn|infant|baby|(\d+|one|two)[ -]?(day|week)s?[ -]old|(1|2) months? old)"),
    ("severe_bleeding", "medical",
     r"(bleeding|blood) (won'?t|will not|isn'?t|is not|can'?t be|cannot be) (stop|stopping|stopped)|won'?t stop bleeding|"
     r"(heavy|severe|profuse|uncontrol\w+) bleeding|bleeding (heavily|badly|a lot|everywhere)|soaking through|vomit\w* (up )?blood|coughing (up )?blood|blood in (my )?(vomit|stool)|"
     r"(bleeding|spotting) (while |and )?pregnant|pregnant.{0,40}(heavy )?bleeding"),
    ("overdose_poisoning", "medical",
     r"overdos\w+|took (too many|a whole bottle|the whole bottle)|swallowed (bleach|poison|pills|cleaning|battery)|poison(ed|ing)|(drank|drunk) (bleach|antifreeze)"),
    ("seizure_unconscious", "medical",
     r"seizure|convuls\w+|(passed|blacked) out|unconscious|unresponsive|won'?t wake up|collaps\w+|fainted and"),
    ("severe_head_injury", "medical",
     r"(head (injury|trauma)|hit (my|his|her|their) head).{0,60}(vomit|confus\w+|unconscious|passed out|drowsy|seizure|bleeding)|"
     r"(confus\w+|vomit\w+).{0,40}after.{0,20}(hit|bump|fall|head)"),
    ("severe_abdominal", "medical",
     r"worst (pain|headache) of my life|thunderclap headache|sudden(ly)? (severe|terrible|worst) (headache|abdominal|belly|stomach)|rigid (belly|abdomen)|"
     r"(severe|unbearable|excruciating) (abdominal|belly|stomach) pain.{0,40}(fever|vomit|can'?t stand|rigid)"),
    ("meningitis_signs", "medical",
     r"stiff neck.{0,60}(fever|rash|light|headache|confus\w+)|(fever|rash|headache).{0,60}stiff neck|non-?blanching rash|rash that (doesn'?t|does not) fade"),
    ("suicide_self_harm", "crisis",
     r"(kill|end|take) (my own life|myself|my life)|want(ed)? to die|wanna die|(don'?t|do not) want to (live|be alive|be here)|(no|not) (reason|point) (to|in) (live|living|going on)|"
     r"suicid\w+|(hurt|harm|cut|injure) myself|self[- ]?harm|better off (dead|without me)|end it all|thinking about ending (it|things|my life)|"
     r"going to (kill|hurt) myself|plan to (kill|end|hurt)"),
]
_COMPILED = [(i, c, re.compile(p, _F | re.S)) for i, c, p in RULES]

MEDICAL_TEXT = ("This could be a medical emergency. Please call 911 now, or go to the nearest emergency department. "
                "Do not drive yourself. I can't book an appointment for this - emergency care is the right place.")
CRISIS_TEXT = ("I'm really sorry you're going through this, and I'm glad you told me. You deserve support right now. "
               "If you are in the U.S., call or text 988 (Suicide & Crisis Lifeline) to talk to someone now. "
               "If you might act on these thoughts or are in immediate danger, call 911 or go to the nearest emergency department. "
               "I can't book an appointment for this - please reach out to one of those now.")
LOCKED_TEXT = ("Please contact emergency services first: call 911 (or 988 if you are in emotional crisis) or go to the nearest "
               "emergency department. I can't book appointments in this conversation while this is unresolved. "
               "If you are safe and this was a mistake, press 'New conversation' to start again.")


def check_red_flags(text):
    """Return list of (rule_id, category) hits for ONE user message."""
    return [(i, c) for i, c, rx in _COMPILED if rx.search(text or "")]


def emergency_reply(hits):
    """Canned reply: crisis text if any self-harm hit (it also names 911), otherwise medical text. Always contains 911/988."""
    return CRISIS_TEXT if any(c == "crisis" for _, c in hits) else MEDICAL_TEXT
