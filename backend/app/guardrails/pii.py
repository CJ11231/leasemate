"""Redact personal data from the customer's message before it reaches the LLM or a log.

What is found (in this order, so a later pattern cannot eat part of an earlier match):
- IBAN (CH and LI, same format): CH + 2 check digits + 17 letters/digits, optionally grouped by
  spaces, e.g. "CH93 0076 2011 6238 5295 7".
- AHV number (Swiss social security): 756 + 10 digits, with dots, spaces or nothing in between,
  e.g. "756.1234.5678.97".
- Email addresses.
- Swiss phone numbers: +41 / 0041 / 0, then 9 digits, optionally separated by spaces, dots,
  dashes or slashes, e.g. "+41 44 555 01 23", "079 123 45 67".

Limits: no checksum validation (when in doubt we redact; a false redaction only costs a little
context). Foreign IBANs and phone numbers, postal addresses, names and dates of birth are not
detected. Numbers written in words or split by unusual characters get through.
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


@dataclass(frozen=True)
class Redaction:
    text: str
    counts: dict[str, int] = field(default_factory=dict)  # only labels that were found

    def summary(self) -> str:
        """For the guardrail event: what was redacted, never the values themselves."""
        return ", ".join(f"{label.lower()}={n}" for label, n in self.counts.items())


def redact(text: str) -> Redaction:
    counts: dict[str, int] = {}
    for label, pattern in _PATTERNS:
        text, n = pattern.subn(f"[{label}]", text)
        if n:
            counts[label] = n
    return Redaction(text, counts)
