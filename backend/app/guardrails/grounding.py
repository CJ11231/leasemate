"""Number grounding: every CHF amount and percentage in an answer must come from a trusted source.

Trusted sources (assembled by the agent loop): retrieved chunks shown to the model, tool results,
the tool descriptions/schemas, and the customer's own (redacted) message. A figure the model
derived itself, e.g. "CHF 12'000" as 30 % of CHF 40'000, appears in none of them and is flagged.

Numbers are compared as values, not strings. One normalisation is used for answers and sources:
- apostrophes ' and ’ and spaces (also no-break) between digit groups are thousands separators;
- "," or "." followed by exactly three digits, inside a number that does not start with 0, is a
  thousands separator; a final "," or "." followed by other digits is the decimal point.
So 4'752.96, 4752.96, 4,752.96 and 4’752.96 are the same number, and CHF 500 equals CHF 500.00.

Limits: this checks that a figure is *present* in a source, not that it came from there; a
coincidental match passes. In a range like "2–5 %" only the number next to the unit is checked.
"CHF 1.250" is read as 1250 (thousands), "0.125" as a decimal. Amounts written in words and
numbers without CHF/% (km, months) are not checked.
"""

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Literal

# A digit group separator: apostrophes, plain, no-break and narrow no-break spaces, "," and ".".
_SEP = "'’   ,."
_NUMBER = (
    rf"(?:[1-9]\d{{0,2}}(?:[{_SEP}]\d{{3}})+(?:[.,]\d{{1,2}})?"  # grouped: 4'752.96, 4,752.96
    r"|\d+(?:[.,]\d+)?)"  # plain: 4752.96, 3,9, 0.125
    r"(?!\d)"
)
_NUM_RE = re.compile(rf"(?<![\d.,'’]){_NUMBER}")

_CHF_BEFORE = re.compile(rf"\b(?:CHF|SFr\.?|Fr\.|Franken)\s*(?P<num>{_NUMBER})", re.IGNORECASE)
_CHF_AFTER = re.compile(rf"(?<![\d.,'’])(?P<num>{_NUMBER})\s*(?:CHF|Franken)\b", re.IGNORECASE)
_PERCENT = re.compile(
    rf"(?<![\d.,'’])(?P<num>{_NUMBER})\s*(?:%|Prozent\b|percent\b|per\s+cent\b)", re.IGNORECASE
)


def to_decimal(number: str) -> Decimal | None:
    """Parse one matched number with the rules in the module docstring."""
    digits = re.sub(r"['’   ]", "", number)
    # The last "," or "." is the decimal point unless exactly three digits follow it (then it is
    # a thousands separator, as are all the others). A leading "0" means a decimal: "0.125".
    last = max(digits.rfind(","), digits.rfind("."))
    if last == -1:
        whole, frac = digits, ""
    elif len(digits) - last - 1 == 3 and not digits.startswith("0"):
        whole, frac = digits, ""
    else:
        whole, frac = digits[:last], digits[last + 1 :]
    whole = whole.replace(",", "").replace(".", "")
    try:
        return Decimal(f"{whole}.{frac}" if frac else whole)
    except InvalidOperation:
        return None


Kind = Literal["chf", "percent"]
_FIGURES: list[tuple[re.Pattern[str], Kind]] = [
    (_CHF_BEFORE, "chf"),
    (_CHF_AFTER, "chf"),
    (_PERCENT, "percent"),
]


@dataclass(frozen=True)
class Figure:
    text: str  # as written in the answer, e.g. "CHF 12'000"
    value: Decimal
    kind: Kind


def extract_figures(answer: str) -> list[Figure]:
    """All CHF amounts and percentages in the answer, in order of appearance."""
    found: dict[int, Figure] = {}  # by the number's offset, so "CHF 5 CHF" counts once
    for pattern, kind in _FIGURES:
        for m in pattern.finditer(answer):
            value = to_decimal(m.group("num"))
            if value is not None:
                found.setdefault(m.start("num"), Figure(m.group(0).strip(), value, kind))
    return [found[k] for k in sorted(found)]


def numbers_in(text: str) -> set[Decimal]:
    """Every number in a source text, with or without a unit."""
    values = (to_decimal(m.group(0)) for m in _NUM_RE.finditer(text))
    return {v for v in values if v is not None}


def ungrounded(answer: str, sources: list[str]) -> list[Figure]:
    """The CHF amounts and percentages in the answer that appear in none of the sources."""
    known: set[Decimal] = set()
    for source in sources:
        known |= numbers_in(source)
    return [f for f in extract_figures(answer) if f.value not in known]
