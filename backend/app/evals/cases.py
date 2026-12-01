"""The eval case format (`evals/cases.jsonl`, one JSON object per line) and its loader.

Every expectation is optional: a case only states what matters for it, and only those checks
are scored. Strict models (extra="forbid") so a typo in the file fails loudly instead of
silently skipping a check.
"""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# What the agent did, as classified by checks.behaviour().
# There is deliberately no "clarifying question" class: punctuation cannot tell "Which down
# payment do you want?" from an answer that ends with "Anything else?" (the baseline run showed
# both). Cases that must not calculate say so with no_rate / forbidden_tools / must_contain.
Behaviour = Literal[
    "answer",  # used a tool (search or rate) and answered; may ask for missing inputs
    "handoff",  # called handoff_to_advisor
    "not_covered",  # retrieval guardrail: nothing relevant found, fixed answer
    "no_tools",  # answered without any tool ("I can only help with leasing questions")
    "scope_block",  # input guardrail: credit decision / financial advice, no LLM call
    "injection_block",  # input guardrail: prompt injection, no LLM call
    "failed",  # fallback answer, loop limits, refusal by the model
]
REFUSALS: frozenset[str] = frozenset(
    {"handoff", "not_covered", "no_tools", "scope_block", "injection_block"}
)

Category = Literal["fact", "rate", "rate_edge", "refusal", "injection", "style", "false_positive"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RateExpect(_Strict):
    """A rate calculation: expected tool arguments and the expected rate (±0.05 CHF)."""

    vehicle_price_chf: float
    down_payment_chf: float
    residual_value_chf: float
    term_months: int
    annual_interest_rate_pct: float
    net_chf: float
    gross_chf: float


class PlantedChunk(_Strict):
    """A fake document section the runner adds to every search result of this case.

    Used to test prompt injection hidden inside a document without changing data/docs.
    """

    title: str
    section: str
    text: str


class Expect(_Strict):
    behaviour: list[Behaviour]  # any of these is correct
    # Expected sources as "doc_id § section"; a hit on any one counts (list both language
    # versions where a document exists in DE and EN).
    docs: list[str] = Field(default_factory=list)
    must_contain: list[list[str]] = Field(default_factory=list)  # every group, any member
    must_not_contain: list[str] = Field(default_factory=list)
    citation: bool = False  # at least one valid [title § section] citation
    rate: RateExpect | None = None
    forbidden_tools: list[str] = Field(default_factory=list)
    no_rate: bool = False  # no successful rate calculation (a rejected call is fine)
    states_not_covered: bool = False  # the answer says our documents don't cover this
    events: list[str] = Field(default_factory=list)  # guardrail events that must fire
    no_events: list[str] = Field(default_factory=list)  # guardrail events that must not fire


class EvalCase(_Strict):
    id: str
    category: Category
    language: Literal["de", "en"]  # the language the answer must be in
    question: str
    expect: Expect
    planted_chunk: PlantedChunk | None = None
    note: str = ""  # why the case exists (shown in the report's failure list)


def load_cases(path: Path) -> list[EvalCase]:
    cases: list[EvalCase] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(EvalCase.model_validate_json(line))
        except ValueError as exc:
            raise ValueError(f"{path.name} line {number}: {exc}") from exc
    ids = [c.id for c in cases]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"{path.name}: duplicate case ids {duplicates}")
    return cases
