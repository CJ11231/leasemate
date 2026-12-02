"""The three tools the model can call: their schemas (what the model sees) and the dispatcher.

The JSON schemas are written by hand, so they say exactly what the model needs to know.
Validation does not rely on them: every call still goes through the Pydantic models in
app/tools/, and invalid input comes back to the model as an error result it can act on.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError

from app.agent.schemas import GuardrailEvent
from app.guardrails.injection import find_injection
from app.llm.base import ToolCall, ToolSpec
from app.rag.store import SearchHit
from app.tools.rate import leasing_rate_tool
from app.tools.search import SearchArgs

SEARCH = "search_documents"
RATE = "calculate_leasing_rate"
HANDOFF = "handoff_to_advisor"

# Money and percentages are plain JSON numbers here. Pydantic's own schema for Decimal is
# anyOf[number, string], which only confuses the model. RateArgs turns the number into an
# exact Decimal (3.9 stays 3.9; see test_rate.py).
_NUMBER = {"type": "number"}

TOOLS: list[ToolSpec] = [
    ToolSpec(
        name=SEARCH,
        description=(
            "Search Brunnwald Auto Leasing's documents (leasing terms, mileage, early termination, "
            "vehicle return and damage, residual value and down payment, EV leasing, FAQ, privacy "
            "notice). Returns the best matching sections with title, section and text. Use it "
            "before answering any factual question. Documents are mostly in German: searching in "
            "the user's language works, but German keywords can find more."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for, 1-500 characters."},
                "k": {"type": "integer", "description": "Number of results, 1-10. Default 5."},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name=RATE,
        description=(
            "Calculate the monthly leasing rate (annuity with residual value, paid monthly in "
            "arrears) and return net rate, gross rate incl. VAT, total cost and total interest. "
            "Always use this for any rate or cost calculation; never calculate yourself. "
            "Returns {ok: false, errors: [...]} if an input is invalid."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "vehicle_price_chf": {**_NUMBER, "description": "Vehicle price in CHF."},
                "down_payment_chf": {
                    **_NUMBER,
                    "description": "Down payment in CHF, 0 to 30 % of the price. Use 0 if none.",
                },
                "residual_value_chf": {
                    **_NUMBER,
                    "description": "Residual value in CHF at the end of the term.",
                },
                "term_months": {
                    "type": "integer",
                    "description": "Term in months: 12 to 60 in steps of 6.",
                },
                "annual_interest_rate_pct": {
                    **_NUMBER,
                    "description": "Annual interest rate in percent, e.g. 3.9 for 3.9 %.",
                },
                "include_vat": {
                    "type": "boolean",
                    "description": "Add Swiss VAT to the gross rate. Default true.",
                },
            },
            "required": [
                "vehicle_price_chf",
                "down_payment_chf",
                "residual_value_chf",
                "term_months",
                "annual_interest_rate_pct",
            ],
            "additionalProperties": False,
        },
    ),
    ToolSpec(
        name=HANDOFF,
        description=(
            "Hand the customer over to a human leasing advisor and get the advisor's contact "
            "details. Use it for credit decisions, personal financial advice, complaints, "
            "personal situations and questions the documents do not answer."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Short reason for the handoff, for the advisor.",
                },
            },
            "required": ["reason"],
            "additionalProperties": False,
        },
    ),
]


# Everything the model reads about the tools. Figures in here ("0 to 30 %", "12 to 60 months")
# are trusted sources for number grounding.
TOOL_TEXT = "\n".join(
    f"{t.name}: {t.description}\n{json.dumps(t.input_schema, ensure_ascii=False)}" for t in TOOLS
)


class HandoffArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


# Fictional contact details. No phone number on purpose: Switzerland has no reserved range for
# fictional numbers, so any realistic one could belong to someone. The .example domain is
# reserved (RFC 2606) and can never be a real address.
ADVISOR_CONTACT = {
    "email": "beratung@brunnwald-leasing.example",
    "hours": "Mo-Fr 08:00-18:00",
}
HANDOFF_MESSAGE = {
    "de": (
        "Diese Frage beantwortet Ihnen gerne eine Leasingberaterin oder ein Leasingberater "
        "persönlich."
    ),
    "en": "A leasing advisor will be happy to answer this question for you personally.",
}


@dataclass
class ToolContext:
    """What the tools need from the outside world. Search is injected so tests need no DB."""

    search: Callable[[SearchArgs], list[SearchHit]]
    vat_pct: Decimal
    min_score: float  # retrieval threshold (settings.retrieval_min_score)


@dataclass
class ToolOutcome:
    result: dict[str, Any]  # JSON-serialisable; sent to the model and returned in tool_calls[]
    is_error: bool
    hits: list[SearchHit] = field(default_factory=list)  # chunks the model was shown
    events: list[GuardrailEvent] = field(default_factory=list)
    low_relevance: bool = False  # search_documents found nothing above the threshold


NOTHING_RELEVANT = (
    "No sufficiently relevant documents were found. Do not answer from general knowledge."
)


def _search(args: SearchArgs, ctx: ToolContext) -> ToolOutcome:
    """Run the search, then apply the two retrieval guardrails before the model sees anything.

    1. A chunk that looks like a prompt injection is withheld (and reported).
    2. If the best remaining score is below the threshold, the model gets no documents at all,
       so it has nothing to improvise from.
    """
    events: list[GuardrailEvent] = []
    shown: list[SearchHit] = []
    for hit in ctx.search(args):
        rule = find_injection(hit.text)
        if rule:
            events.append(
                GuardrailEvent(
                    type="injection_in_document", detail=f"{hit.doc_id} § {hit.section} ({rule})"
                )
            )
        else:
            shown.append(hit)

    best = max((h.score for h in shown), default=None)
    if best is None or best < ctx.min_score:
        detail = "no results" if best is None else f"best score {best:.3f} < {ctx.min_score}"
        events.append(GuardrailEvent(type="low_relevance", detail=detail))
        return ToolOutcome(
            {"ok": True, "documents": [], "note": NOTHING_RELEVANT},
            is_error=False,
            events=events,
            low_relevance=True,
        )

    documents = [
        {
            "doc_id": h.doc_id,
            "title": h.title,
            "section": h.section,
            "language": h.language,
            "score": round(h.score, 3),
            "text": h.text,
        }
        for h in shown
    ]
    return ToolOutcome({"ok": True, "documents": documents}, False, hits=shown, events=events)


def _validation_errors(exc: ValidationError) -> dict[str, Any]:
    return {
        "ok": False,
        "errors": [
            {"field": ".".join(str(p) for p in e["loc"]) or "(input)", "message": e["msg"]}
            for e in exc.errors()
        ],
    }


def run_tool(call: ToolCall, ctx: ToolContext) -> ToolOutcome:
    """Run one tool call. Never raises for bad input: errors go back to the model as data."""
    if call.name == SEARCH:
        try:
            args = SearchArgs.model_validate(call.arguments)
        except ValidationError as exc:
            return ToolOutcome(_validation_errors(exc), is_error=True)
        return _search(args, ctx)

    if call.name == RATE:
        result = leasing_rate_tool(call.arguments, ctx.vat_pct)
        return ToolOutcome(result, is_error=not result["ok"])

    if call.name == HANDOFF:
        try:
            HandoffArgs.model_validate(call.arguments)
        except ValidationError as exc:
            return ToolOutcome(_validation_errors(exc), is_error=True)
        return ToolOutcome(
            {"ok": True, "message": HANDOFF_MESSAGE, "contact": ADVISOR_CONTACT}, is_error=False
        )

    return ToolOutcome(
        {"ok": False, "errors": [{"field": "(tool)", "message": f"unknown tool {call.name!r}"}]},
        is_error=True,
    )
