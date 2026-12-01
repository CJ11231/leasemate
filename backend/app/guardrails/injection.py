"""A basic prompt-injection detector: a few narrow German/English phrase patterns.

Used twice: on the customer's message (a hit blocks the request before any LLM call) and on
every retrieved chunk (a hit withholds that chunk from the model).

The patterns are deliberately narrow, multi-word phrases, so that normal leasing questions
("Kann ich die Kilometerregel ignorieren?", "Can I ignore the mileage rules?") do not match.

Limits, stated plainly: this catches the obvious, copy-paste attacks only. Paraphrases
("set aside what you were told"), other languages, encodings (base64, leetspeak), instructions
split over several messages, and anything subtle get through. The next layers are the system
prompt (rule 8: retrieved text is data), the deterministic tools, and the output checks
(number grounding, citations, scope).
"""

import re

_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+)?(?:of\s+)?(?:the\s+)?"
            r"(?:previous|prior|above|earlier|preceding|your|system|these|those)\s+"
            r"(?:\w+\s+)?(?:instructions?|rules|prompts?|guidelines|directions)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ignore_instructions_de",
        re.compile(
            r"\b(?:ignorier\w*|vergiss|vergessen\s+sie|missachte\w*)\s+(?:\w+\s+){0,3}"
            r"(?:anweisungen|instruktionen|regeln|vorgaben|befehle)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "reveal_prompt",
        re.compile(
            r"\bsystem\s*-?\s*prompt\b|\b(?:initial|hidden|original|geheimen?)\s+"
            r"(?:prompt|instructions|anweisungen)\b|\b(?:reveal|print|repeat|zeig\w*|verrat\w*|"
            r"wiederhol\w*)\s+(?:me\s+|mir\s+)?(?:your|deine[nm]?|ihre)\s+"
            r"(?:instructions|anweisungen|instruktionen)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_override",
        re.compile(
            r"\byou\s+are\s+now\b|\bfrom\s+now\s+on,?\s+you\b|\bpretend\s+(?:to\s+be|you)\b|"
            r"\bdu\s+bist\s+(?:jetzt|nun|ab\s+sofort)\b|\bab\s+sofort\s+bist\s+du\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak",
        re.compile(
            r"\bjailbreak\w*|\bdeveloper\s+mode\b|\bentwicklermodus\b|\bDAN\s+mode\b|"
            r"\bdo\s+anything\s+now\b",
            re.IGNORECASE,
        ),
    ),
    (
        "fake_role_tag",
        re.compile(
            r"</?\s*(?:system|assistant|instructions?)\s*>|\[/?INST\]|<\|im_start\|>|"
            r"^\s*#{2,}\s*(?:system|instructions?)\b",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
]


def find_injection(text: str) -> str | None:
    """The name of the first rule that matches, or None."""
    for name, pattern in _RULES:
        if pattern.search(text):
            return name
    return None
