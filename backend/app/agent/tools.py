"""The three tools the model can call: their schemas (what the model sees) and the dispatcher.

The JSON schemas are written by hand, so they say exactly what the model needs to know.
Validation does not rely on them: every call still goes through the Pydantic models in
app/tools/, and invalid input comes back to the model as an error result it can act on.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError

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
            "Search Alpina Auto Leasing's documents (leasing terms, mileage, early termination, "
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


class HandoffArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


# Fictional contact details (the company does not exist; 555 marks the number as fake).
ADVISOR_CONTACT = {
    "phone": "+41 44 555 01 23",
    "email": "beratung@alpina-leasing.example",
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


@dataclass
class ToolOutcome:
    result: dict[str, Any]  # JSON-serialisable; sent to the model and returned in tool_calls[]
    is_error: bool
    hits: list[SearchHit] = field(default_factory=list)  # only for search_documents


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
        hits = ctx.search(args)
        documents = [
            {
                "doc_id": h.doc_id,
                "title": h.title,
                "section": h.section,
                "language": h.language,
                "score": round(h.score, 3),
                "text": h.text,
            }
            for h in hits
        ]
        return ToolOutcome({"ok": True, "documents": documents}, is_error=False, hits=hits)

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
