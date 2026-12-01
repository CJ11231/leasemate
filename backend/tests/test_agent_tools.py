from decimal import Decimal as D
from typing import Any

import pytest

from app.agent.tools import (
    ADVISOR_CONTACT,
    HANDOFF,
    RATE,
    SEARCH,
    TOOLS,
    HandoffArgs,
    ToolContext,
    run_tool,
)
from app.llm.base import ToolCall
from app.rag.store import SearchHit
from app.tools.rate import RateArgs
from app.tools.search import SearchArgs

SCHEMAS = {t.name: t.input_schema for t in TOOLS}
HIT = SearchHit(
    doc_id="kilometerregelung",
    title="Kilometerregelung",
    section="Mehrkilometer",
    language="de",
    text="## Mehrkilometer\nCHF 0.12 pro km.",
    score=0.87654,
)


def ctx(hits: list[SearchHit] | None = None) -> tuple[ToolContext, list[SearchArgs]]:
    queries: list[SearchArgs] = []

    def search(args: SearchArgs) -> list[SearchHit]:
        queries.append(args)
        return hits or []

    return ToolContext(search=search, vat_pct=D("8.1"), min_score=0.77), queries


def call(name: str, args: dict[str, Any]) -> ToolCall:
    return ToolCall(id="c1", name=name, arguments=args)


# --- schemas: what the model sees must match what we validate ---


def test_exactly_the_three_spec_tools() -> None:
    assert list(SCHEMAS) == [SEARCH, RATE, HANDOFF]


@pytest.mark.parametrize(
    ("name", "model"), [(SEARCH, SearchArgs), (RATE, RateArgs), (HANDOFF, HandoffArgs)]
)
def test_schema_fields_match_the_pydantic_model(name: str, model: type) -> None:
    schema = SCHEMAS[name]
    pydantic_schema = model.model_json_schema()  # type: ignore[attr-defined]
    assert set(schema["properties"]) == set(pydantic_schema["properties"])
    assert set(schema["required"]) == set(pydantic_schema.get("required", []))
    assert schema["additionalProperties"] is False


def test_decimal_fields_are_plain_numbers() -> None:
    props = SCHEMAS[RATE]["properties"]
    for field in [
        "vehicle_price_chf",
        "down_payment_chf",
        "residual_value_chf",
        "annual_interest_rate_pct",
    ]:
        assert props[field]["type"] == "number"
        assert "anyOf" not in props[field]
    assert props["term_months"]["type"] == "integer"


# --- calculate_leasing_rate ---

DOC_EXAMPLE = {  # restwert-anzahlung.de.md § Rechenbeispiel, as JSON numbers from the model
    "vehicle_price_chf": 50000,
    "down_payment_chf": 10000,
    "residual_value_chf": 20000,
    "term_months": 48,
    "annual_interest_rate_pct": 3.9,
}


def test_rate_from_json_numbers_matches_the_document() -> None:
    out = run_tool(call(RATE, DOC_EXAMPLE), ctx()[0])
    assert not out.is_error
    assert out.result["monthly_rate_net_chf"] == "515.69"
    assert out.result["monthly_rate_gross_chf"] == "557.46"


def test_invalid_rate_args_are_an_error_result_not_an_exception() -> None:
    out = run_tool(call(RATE, {**DOC_EXAMPLE, "term_months": 7}), ctx()[0])
    assert out.is_error
    assert out.result["ok"] is False
    assert out.result["errors"][0]["field"] == "term_months"


# --- search_documents ---


def test_search_returns_documents_and_hits() -> None:
    context, queries = ctx([HIT])
    out = run_tool(call(SEARCH, {"query": " Mehrkilometer ", "k": 3}), context)
    assert queries == [SearchArgs(query="Mehrkilometer", k=3)]
    assert not out.is_error
    assert out.hits == [HIT]
    assert out.result["documents"] == [
        {
            "doc_id": "kilometerregelung",
            "title": "Kilometerregelung",
            "section": "Mehrkilometer",
            "language": "de",
            "score": 0.877,
            "text": HIT.text,
        }
    ]


@pytest.mark.parametrize("args", [{}, {"query": ""}, {"query": "x", "k": 50}])
def test_invalid_search_args_never_reach_the_database(args: dict[str, Any]) -> None:
    context, queries = ctx([HIT])
    out = run_tool(call(SEARCH, args), context)
    assert out.is_error
    assert queries == []


# --- handoff_to_advisor ---


def test_handoff_returns_contact_details() -> None:
    out = run_tool(call(HANDOFF, {"reason": "Kreditentscheid"}), ctx()[0])
    assert not out.is_error
    assert out.result["contact"] == ADVISOR_CONTACT
    assert set(out.result["message"]) == {"de", "en"}


def test_handoff_needs_a_reason() -> None:
    assert run_tool(call(HANDOFF, {}), ctx()[0]).is_error


def test_unknown_tool_is_an_error_result() -> None:
    out = run_tool(call("delete_database", {}), ctx()[0])
    assert out.is_error
    assert "unknown tool" in out.result["errors"][0]["message"]
