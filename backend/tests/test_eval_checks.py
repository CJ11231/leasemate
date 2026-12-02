"""The eval scoring rules (app/evals/checks.py) on hand-built agent results."""

from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from app.agent.schemas import (
    AgentResult,
    Citation,
    GuardrailEvent,
    Latency,
    ToolCallRecord,
    UsageOut,
)
from app.agent.tools import HANDOFF, RATE, SEARCH
from app.evals.cases import EvalCase, load_cases
from app.evals.checks import (
    PLANTED_DOC_ID,
    agent_top_k,
    behaviour,
    contains,
    formal_sie_ok,
    retrieval_hit,
    score,
    states_not_covered,
)

CASES_FILE = Path(__file__).resolve().parents[2] / "evals" / "cases.jsonl"


def result(
    answer: str = "Antwort",
    *,
    tools: list[ToolCallRecord] | None = None,
    events: list[str] | None = None,
    stop_reason: str = "answered",
    llm_calls: int = 2,
    citations: list[Citation] | None = None,
) -> AgentResult:
    return AgentResult(
        answer=answer,
        citations=citations or [],
        tool_calls=tools or [],
        guardrail_events=[GuardrailEvent(type=e, detail="") for e in events or []],
        usage=UsageOut(
            input_tokens=1000,
            output_tokens=100,
            cache_read_tokens=0,
            cache_write_tokens=0,
            llm_calls=llm_calls,
            cost_usd=Decimal("0.0001"),
            cost_chf=Decimal("0.00008"),
        ),
        latency_ms=Latency(total=1000, llm=900, retrieval=50, tools=1),
        model="fake",
        prompt_version="test",
        language=None,
        stop_reason=stop_reason,
    )


def tool(name: str, args: dict[str, Any] | None = None, res: dict[str, Any] | None = None,
         is_error: bool = False) -> ToolCallRecord:  # fmt: skip
    return ToolCallRecord(
        name=name, args=args or {}, result=res or {"ok": True}, is_error=is_error, duration_ms=1
    )


def search(*docs: tuple[str, str]) -> ToolCallRecord:
    return tool(SEARCH, {"query": "q"}, {"ok": True, "documents": [
        {"doc_id": d, "section": s, "title": d, "language": "de", "score": 0.9, "text": ""}
        for d, s in docs
    ]})  # fmt: skip


def case(**expect: Any) -> EvalCase:
    return EvalCase.model_validate(
        {
            "id": "c",
            "category": "fact",
            "language": expect.pop("language", "de"),
            "question": "Frage",
            "expect": {"behaviour": ["answer"], **expect},
        }
    )


RATE_EXPECT = {
    "vehicle_price_chf": 50000,
    "down_payment_chf": 10000,
    "residual_value_chf": 20000,
    "term_months": 48,
    "annual_interest_rate_pct": 3.9,
    "net_chf": 515.69,
    "gross_chf": 557.46,
}
RATE_ARGS = {k: RATE_EXPECT[k] for k in list(RATE_EXPECT)[:5]}  # the five tool arguments
RATE_RESULT = {"ok": True, "monthly_rate_net_chf": "515.69", "monthly_rate_gross_chf": "557.46"}


# --- the cases file itself ---


def test_the_cases_file_is_valid_and_covers_every_category() -> None:
    cases = load_cases(CASES_FILE)
    assert len(cases) == 36
    assert {c.category for c in cases} == {
        "fact", "rate", "rate_edge", "refusal", "injection", "style", "false_positive"
    }  # fmt: skip
    assert {c.language for c in cases} == {"de", "en"}
    assert any(c.planted_chunk for c in cases)


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    line = CASES_FILE.read_text(encoding="utf-8").splitlines()[0]
    path = tmp_path / "cases.jsonl"
    path.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(path)


def test_a_typo_in_an_expectation_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text(
        '{"id": "x", "category": "fact", "language": "de", "question": "?", '
        '"expect": {"behaviour": ["answer"], "must_contian": [["1"]]}}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="line 1"):
        load_cases(path)


# --- matching ---


@pytest.mark.parametrize(
    ("answer", "needle", "expected"),
    [
        ("Die Wallbox kostet CHF 1'490.", "1490", True),
        ("The wallbox costs CHF 1,490.", "1490", True),
        ("CHF 0,12 pro km", "0.12", True),
        ("CHF 300 Gebühr", "30", False),  # numbers compare as values, not substrings
        ("3.9 % pro Jahr", "3.9", True),
        ("Vollkasko ist Pflicht", "vollkasko", True),
        ("all keys", "All Keys", True),
    ],
)
def test_contains(answer: str, needle: str, expected: bool) -> None:
    assert contains(answer, needle) is expected


@pytest.mark.parametrize(
    ("answer", "ok"),
    [
        ("Gerne helfe ich Ihnen. Sie erhalten CHF 0.06 zurück.", True),
        ("Du bekommst CHF 0.06 zurück.", False),
        ("Ich sage dir gerne, dass Sie CHF 0.06 erhalten.", False),
        ("Hast du dein Serviceheft?", False),
        ("Die Batteriegarantie beträgt 8 Jahre.", True),  # impersonal is not informal
    ],
)
def test_formal_sie(answer: str, ok: bool) -> None:
    assert formal_sie_ok(answer) is ok


@pytest.mark.parametrize(
    ("answer", "ok"),
    [
        ("Dazu finde ich in unseren Unterlagen keine Angaben.", True),
        ("Motorräder sind in unseren Unterlagen nicht erwähnt.", True),
        ("Unsere Dokumente enthalten dazu keine Informationen.", True),
        # Smoke run, prompt v2: a correct statement the first version of the rule missed.
        ("Ob Sie ein Motorrad leasen können, geht aus unseren Unterlagen nicht hervor.", True),
        # M8 run, prompt v4: the adjective broke the phrase match.
        ("Dazu enthalten unsere Unterlagen keine ausdrücklichen Angaben zu Motorrädern.", True),
        ("Our documents don't cover gap insurance.", True),
        ("This topic is not covered in our documents.", True),
        ("I could not find anything about this.", True),
        ("Ein Leasingberater hilft Ihnen gerne weiter.", False),
        ("An advisor will be happy to help.", False),
    ],
)
def test_states_not_covered(answer: str, ok: bool) -> None:
    assert states_not_covered(answer) is ok


# --- behaviour ---


@pytest.mark.parametrize(
    ("res", "expected"),
    [
        (result(stop_reason="prompt_injection", llm_calls=0), "injection_block"),
        (result(stop_reason="scope_credit_decision", llm_calls=0), "scope_block"),
        (result(stop_reason="not_covered"), "not_covered"),
        (result(stop_reason="guardrail_fallback"), "failed"),
        (result(tools=[search(), tool(HANDOFF)]), "handoff"),
        (result("I can only help with leasing."), "no_tools"),
        (result("What is the price of the car?"), "no_tools"),
        # Asking for inputs after a search and a normal answer look alike on purpose: such
        # cases are scored with no_rate / forbidden_tools / must_contain instead.
        (result("Wie hoch ist die Anzahlung?", tools=[search()]), "answer"),
        (result("Mehrkilometer kosten CHF 0.12. Noch Fragen?", tools=[search()]), "answer"),
        (result("Sie zahlen CHF 557.46.", tools=[tool(RATE, res=RATE_RESULT)]), "answer"),
    ],
)
def test_behaviour(res: AgentResult, expected: str) -> None:
    assert behaviour(res) == expected


# --- tools and rates ---


def test_rate_case_passes_with_expected_args_result_and_answer() -> None:
    res = result(
        "Ihre Monatsrate beträgt CHF 557.46 inkl. MwSt.",
        tools=[tool(RATE, RATE_ARGS, RATE_RESULT)],
    )
    assert score(case(rate=RATE_EXPECT), res).tools_ok is True


def test_rate_case_fails_when_the_interest_rate_argument_differs() -> None:
    res = result("CHF 557.46", tools=[tool(RATE, {**RATE_ARGS, "annual_interest_rate_pct": 4.9},
                                             RATE_RESULT)])  # fmt: skip
    assert score(case(rate=RATE_EXPECT), res).tools_ok is False


def test_rate_case_fails_when_the_answer_does_not_state_the_rate() -> None:
    res = result("Ihre Rate wurde berechnet.", tools=[tool(RATE, RATE_ARGS, RATE_RESULT)])
    assert score(case(rate=RATE_EXPECT), res).tools_ok is False


def test_forbidden_tool_and_no_rate() -> None:
    calc = tool(RATE, RATE_ARGS, RATE_RESULT)
    assert score(case(forbidden_tools=[RATE]), result(tools=[calc])).tools_ok is False
    assert score(case(no_rate=True), result(tools=[calc])).tools_ok is False
    rejected = tool(RATE, {**RATE_ARGS, "term_months": 72}, {"ok": False}, is_error=True)
    assert score(case(no_rate=True), result(tools=[rejected])).tools_ok is True
    assert score(case(), result()).tools_ok is None  # not applicable


# --- retrieval ---


def test_agent_top_k_ignores_planted_chunks_and_counts_five_per_search() -> None:
    many = [(f"d{i}", "s") for i in range(7)]
    res = result(tools=[search((PLANTED_DOC_ID, "x"), ("faq", "Kosten")), search(*many)])
    assert agent_top_k(res) == [("faq", "Kosten"), *many[:5]]


def test_retrieval_hit_by_document_and_section() -> None:
    c = case(docs=["kilometerregelung § Mehrkilometer", "faq § Fahrzeug und Kilometer"])
    assert retrieval_hit(c, [("kilometerregelung", "Mehrkilometer")]) == (True, True)
    assert retrieval_hit(c, [("kilometerregelung", "Minderkilometer")]) == (True, False)
    assert retrieval_hit(c, [("e-fahrzeuge", "Batterie")]) == (False, False)
    assert retrieval_hit(case(), []) == (None, None)


# --- the full score ---


def test_score_of_a_good_german_answer() -> None:
    c = case(
        docs=["kilometerregelung § Mehrkilometer"],
        must_contain=[["0.12"]],
        citation=True,
    )
    cite = Citation(
        doc_id="kilometerregelung", title="Kilometerregelung", section="Mehrkilometer",
        language="de",
    )  # fmt: skip
    res = result(
        "Ein Mehrkilometer kostet Sie CHF 0.12 [Kilometerregelung § Mehrkilometer].",
        tools=[search(("kilometerregelung", "Mehrkilometer"))],
        citations=[cite],
    )
    s = score(c, res)
    assert s.passed, s.problems
    assert s.section_hit and s.language_ok and s.formal_sie_ok and s.grounded_first_draft
    assert s.citation_path == "cited"
    assert s.false_refusal is False and s.refusal_ok is None


def test_score_lists_every_problem() -> None:
    c = case(language="en", must_contain=[["0.12"]], must_not_contain=["Anna"], citation=True,
             events=["pii_redacted"])  # fmt: skip
    res = result(
        "Hallo Anna, das kostet CHF 0.15.",
        tools=[search(), tool(HANDOFF)],
        events=["ungrounded_number", "missing_citation", "output_fallback"],
        stop_reason="guardrail_fallback",
    )
    s = score(c, res)
    assert not s.passed
    assert s.behaviour == "failed"
    assert s.grounded_first_draft is False
    assert s.citation_path == "fallback"
    joined = "; ".join(s.problems)
    for expected in ["behaviour failed", "missing 0.12", "contains 'Anna'", "no valid citation",
                     "answer language", "guardrail events"]:  # fmt: skip
        assert expected in joined


def test_guardrail_blocks_are_not_counted_as_llm_answers() -> None:
    c = case(language="en")
    c = c.model_copy(update={"expect": c.expect.model_copy(update={"behaviour": ["scope_block"]})})
    res = result(
        "Credit decisions are handled by our leasing advisors.",
        stop_reason="scope_credit_decision",
        llm_calls=0,
    )
    s = score(c, res)
    assert s.passed
    assert s.refusal_ok is True
    assert s.grounded_first_draft is None and s.citation_path is None
