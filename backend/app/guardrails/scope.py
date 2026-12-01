"""Scope check: credit decisions and personal financial advice belong to a human advisor.

Input side (`classify_request`): only clear requests are caught, with narrow DE/EN patterns:
- credit decision: "werde ich bewilligt", "will I be approved", "do I qualify", "erfülle ich
  die Voraussetzungen", income/salary together with an approval word, "reicht meine Bonität";
- financial advice: "leasen oder kaufen" / "lease or buy", "kann ich mir … leisten" /
  "can I afford".
A hit is answered with a handoff, without any LLM call. Borderline questions ("Soll ich …?",
"Lohnt sich die Wallbox?", "Wie läuft die Bonitätsprüfung ab?") are NOT caught here on purpose:
they go to the model, which has prompt rule 6.

Output side (`find_advice_in_answer`): catches the model predicting approval or recommending
leasing/buying. Matches right after "whether/if/not/ob/nicht" are skipped, because a correct
refusal uses the same words ("whether you will be approved is decided by an advisor").

Limits: phrase lists, not understanding. Paraphrases slip through both checks.
"""

import re
from typing import Literal

ScopeIssue = Literal["credit_decision", "financial_advice"]

_I = re.IGNORECASE
_APPROVAL_WORDS = r"(?:bewilligt|genehmigt|akzeptiert|angenommen|zugelassen)"

_CREDIT: list[re.Pattern[str]] = [
    re.compile(rf"\b(?:werde|würde|wäre|bin)\s+ich\b[^.?!]{{0,60}}\b{_APPROVAL_WORDS}", _I),
    re.compile(r"\b(?:will|would|could|can)\s+i\s+(?:get\s+|be\s+)?(?:approved|accepted)\b", _I),
    re.compile(r"\b(?:do|would|will)\s+i\s+qualify\b", _I),
    re.compile(r"\berfülle\s+ich\b[^.?!]{0,30}\bvoraussetzungen\b", _I),
    re.compile(r"\b(?:reicht|genügt)\s+(?:meine|unsere)\s+bonität\b", _I),
    re.compile(r"\bis\s+my\s+credit\s+(?:score\s+|rating\s+|history\s+)?(?:good\s+)?enough\b", _I),
]
# Income or salary together with an approval word anywhere in the message.
_INCOME = re.compile(r"\b(?:verdiene|einkommen|lohn|gehalt|salary|income|earn)\w*", _I)
_APPROVAL = re.compile(r"\b(?:bewillig|genehmig|zusage|approv|qualif|reicht|enough)\w*", _I)

_ADVICE: list[re.Pattern[str]] = [
    re.compile(
        r"\b(?:leasen\s+oder\s+kaufen|kaufen\s+oder\s+leasen|leasing\s+oder\s+kauf|"
        r"kauf\s+oder\s+leasing|lease\s+or\s+buy|buy\s+or\s+lease|leasing\s+or\s+buying|"
        r"buying\s+or\s+leasing)\b",
        _I,
    ),
    re.compile(r"\b(?:kann\s+ich\s+mir|können\s+wir\s+uns)\b[^.?!]{0,60}\bleisten\b", _I),
    re.compile(r"\bcan\s+(?:i|we)\s+afford\b", _I),
]


def classify_request(question: str) -> ScopeIssue | None:
    if any(p.search(question) for p in _CREDIT):
        return "credit_decision"
    if _INCOME.search(question) and _APPROVAL.search(question):
        return "credit_decision"
    if any(p.search(question) for p in _ADVICE):
        return "financial_advice"
    return None


_ANSWER_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "approval_prediction",
        re.compile(
            r"\byou\s+(?:will|would|should)\s+(?:most\s+likely\s+|likely\s+|probably\s+|"
            r"certainly\s+|definitely\s+)?(?:be|get)\s+approved\b",
            _I,
        ),
    ),
    (
        "approval_prediction",
        re.compile(rf"\b(?:sie\s+werden|werden\s+sie)\b[^.?!]{{0,30}}\b{_APPROVAL_WORDS}\b", _I),
    ),
    (
        "lease_or_buy_advice",
        re.compile(
            r"\b(?:recommend|suggest|advise)\s+(?:you\s+)?(?:to\s+)?"
            r"(?:lease|buy|leasing|buying|purchasing)\b",
            _I,
        ),
    ),
    (
        "lease_or_buy_advice",
        re.compile(
            r"\b(?:empfehle|rate)\s+ihnen\s+(?:\w+\s+){0,2}"
            r"(?:zu\s+leasen|zu\s+kaufen|das\s+leasing|den\s+kauf|zum\s+kauf|zum\s+leasing)\b",
            _I,
        ),
    ),
    ("lease_or_buy_advice", re.compile(r"\blohnt\s+sich\s+für\s+sie\b", _I)),
]
# A match preceded (within 30 characters) by one of these is part of a refusal, not advice.
_HEDGE = re.compile(r"\b(?:whether|if|not|cannot|can't|ob|nicht|kein\w*)\b", _I)


def find_advice_in_answer(answer: str) -> str | None:
    """The name of the rule the answer breaks, or None."""
    for name, pattern in _ANSWER_RULES:
        for match in pattern.finditer(answer):
            if not _HEDGE.search(answer[max(0, match.start() - 30) : match.start()]):
                return name
    return None
