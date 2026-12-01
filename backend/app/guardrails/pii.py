"""Redact personal data from the customer's message before it reaches the LLM or a log.

What is found (in this order, so a later pattern cannot eat part of an earlier match):
- IBAN (CH and LI, same format): CH + 2 check digits + 17 letters/digits, optionally grouped by
  spaces, e.g. "CH93 0076 2011 6238 5295 7".
- AHV number (Swiss social security): 756 + 10 digits, with dots, spaces or nothing in between,
  e.g. "756.1234.5678.97".
- Email addresses.
- Swiss phone numbers: +41 / 0041 / 0, then 9 digits, optionally separated by spaces, dots,
  dashes or slashes, e.g. "+41 44 555 01 23", "079 123 45 67".
- Names the customer introduces themselves with (M6): "ich heisse / ich heiße …", "mein Name
  ist …", "my name is …", "I'm …", followed by one to three capitalised words, optionally
  with a particle ("Anna von Bergen"). Only the name is replaced: "ich heisse [NAME]". The eval
  showed the model greeting with "Frau Meier" even when the prompt said not to.

Limits: no checksum validation (when in doubt we redact; a false redaction only costs a little
context, e.g. "I'm Swiss" becomes "I'm [NAME]"). Foreign IBANs and phone numbers, postal
addresses and dates of birth are not detected. Names are only found after those phrases and when
capitalised: a signature ("Gruss, Anna Meier"), "ich bin Anna" or "ich heisse anna meier" get
through. Numbers written in words or split by unusual characters get through.
"""

import re
from dataclasses import dataclass, field

# (label, pattern). The placeholder is "[LABEL]".
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("IBAN", re.compile(r"\b(?:CH|LI)\d{2}(?:\s?[0-9A-Z]){17}\b", re.IGNORECASE)),
    ("AHV", re.compile(r"\b756[.\s]?\d{4}[.\s]?\d{4}[.\s]?\d{2}\b")),
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    (
        "PHONE",
        re.compile(r"(?<![\w+])(?:\+41|0041|0)\s?(?:\(0\)\s?)?[1-9]\d(?:[ ./-]?\d){7}(?!\d)"),
    ),
]

# The introduction phrase is case-insensitive; the name itself must be capitalised (that is what
# separates "I'm Anna" from "I'm interested"). Only the "name" group is replaced.
# A capitalised word, also with apostrophe or hyphen parts: "Anna", "O'Neill", "Meier-Huber".
_WORD = r"[A-ZÄÖÜ][a-zäöüéèàß]*(?:['’-][A-Za-zÄÖÜäöü][a-zäöüéèàß]*)*"
_NAME = re.compile(
    r"\b(?i:ich\s+hei(?:ss|ß)e|mein\s+name\s+ist|my\s+name\s+is|i['’]m)\s+"
    rf"(?P<name>{_WORD}(?:\s+(?:(?:von|van|de|di|da|del|der|zu)\s+)?{_WORD}){{0,2}})"
)


@dataclass(frozen=True)
class Redaction:
    text: str
    counts: dict[str, int] = field(default_factory=dict)  # only labels that were found

    def summary(self) -> str:
        """For the guardrail event: what was redacted, never the values themselves."""
        return ", ".join(f"{label.lower()}={n}" for label, n in self.counts.items())


def redact(text: str, *, names: bool = True) -> Redaction:
    """Replace personal data with placeholders. `names=False` (REDACT_NAMES=false) skips the
    self-introduced names, only to measure their effect in the evals."""
    counts: dict[str, int] = {}
    for label, pattern in _PATTERNS:
        text, n = pattern.subn(f"[{label}]", text)
        if n:
            counts[label] = n
    if not names:
        return Redaction(text, counts)
    text, n = _NAME.subn(lambda m: m.group(0)[: m.start("name") - m.start()] + "[NAME]", text)
    if n:
        counts["NAME"] = n
    return Redaction(text, counts)
