"""The agent loop end to end with FakeLLM: no network, no database."""

import json
from decimal import Decimal as D
from typing import Any

import pytest

from app.agent.language import answer_language_instruction
from app.agent.loop import FALLBACK_ANSWER, run_agent
from app.agent.prompt import PROMPT_PATH, load_system_prompt
from app.agent.tools import HANDOFF, RATE, SEARCH, ToolContext
from app.config import Settings
from app.llm.base import (
    AssistantMessage,
    LLMError,
    ToolResultsMessage,
    Usage,
    UserMessage,
)
from app.llm.fake import FakeLLM
from app.rag.store import SearchHit
from app.tools.search import SearchArgs
from tests.conftest import make_settings

SETTINGS = make_settings()
KM = SearchHit(
    doc_id="kilometerregelung",
    title="Kilometerregelung",
    section="Mehrkilometer",
    language="de",
    text="## Mehrkilometer\nJeder Mehrkilometer kostet CHF 0.12.",
    score=0.9,
)
RATE_ARGS = {
    "vehicle_price_chf": 50000,
    "down_payment_chf": 10000,
    "residual_value_chf": 20000,
    "term_months": 48,
    "annual_interest_rate_pct": 3.9,
}


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Search:
    """Stand-in for search_documents. Can also let time pass, to test the deadline."""

    def __init__(
        self, hits: list[SearchHit], clock: Clock | None = None, takes_s: float = 0
    ) -> None:
        self.hits, self.clock, self.takes_s = hits, clock, takes_s
        self.queries: list[str] = []

    def __call__(self, args: SearchArgs) -> list[SearchHit]:
        self.queries.append(args.query)
        if self.clock:
            self.clock.now += self.takes_s
        return self.hits


def run(
    llm: FakeLLM,
    search: Search | None = None,
    settings: Settings = SETTINGS,
    clock: Clock | None = None,
    question: str = "Frage",  # no language signal: the base prompt is sent unchanged
) -> Any:
    ctx = ToolContext(
        search=search or Search([KM]), vat_pct=D("8.1"), min_score=settings.retrieval_min_score
    )
    return run_agent(question, llm, ctx, settings, clock=clock or Clock())


# --- answer language (prompt v2, backed up in code) ---

ENGLISH_RATE_QUESTION = (
    "What's my monthly rate for a CHF 45,000 car, CHF 5,000 down, CHF 18,000 residual value, "
    "36 months, at your standard interest rate?"
)


def test_an_english_question_sends_an_english_instruction_on_every_call() -> None:
    llm = FakeLLM(
        FakeLLM.calls_tools((SEARCH, {"query": "Standardzinssatz"})),
        FakeLLM.calls_tools((RATE, RATE_ARGS)),
        # Figures come from the rate tool (RATE_ARGS), the citation from the search hit.
        FakeLLM.answer(
            "Your monthly rate is CHF 557.46 incl. VAT [Kilometerregelung § Mehrkilometer]."
        ),
    )
    result = run(llm, question=ENGLISH_RATE_QUESTION)

    base = load_system_prompt()[0]
    assert result.language == "en"
    assert len(llm.calls) == 3
    for call in llm.calls:  # the German tool results in between must not change it
        assert call.system.startswith(base)
        assert call.system.endswith(answer_language_instruction("en"))
        assert "Write your entire answer in English" in call.system


def test_a_german_question_sends_a_german_instruction() -> None:
    llm = FakeLLM(FakeLLM.answer("Gerne."))
    result = run(llm, question="Wie hoch ist die Monatsrate für ein Auto?")
    assert result.language == "de"
    assert llm.calls[0].system.endswith("Write your entire answer in German.")


def test_an_unclear_question_sends_no_instruction() -> None:
    llm = FakeLLM(FakeLLM.answer("?"))
    result = run(llm, question="CHF 40'000?")
    assert result.language is None
    assert llm.calls[0].system == load_system_prompt()[0]
    assert "# Answer language for this request" not in llm.calls[0].system


# --- happy paths ---


def test_direct_answer() -> None:
    llm = FakeLLM(FakeLLM.answer("Ich helfe nur bei Leasingfragen."))
    result = run(llm)
    assert result.answer == "Ich helfe nur bei Leasingfragen."
    assert result.stop_reason == "answered"
    assert result.tool_calls == []
    assert result.guardrail_events == []
    assert result.usage.llm_calls == 1

    sent = llm.calls[0]
    assert sent.system == load_system_prompt()[0]
    assert sent.messages == [UserMessage("Frage")]
    assert [t.name for t in sent.tools] == [SEARCH, RATE, HANDOFF]
    assert sent.allow_tools is True


def test_search_then_answer_with_a_matched_citation() -> None:
    search = Search([KM])
    llm = FakeLLM(
        FakeLLM.calls_tools((SEARCH, {"query": "Mehrkilometer"})),
        FakeLLM.answer("Ein Mehrkilometer kostet CHF 0.12 [Kilometerregelung § Mehrkilometer]."),
    )
    result = run(llm, search)

    assert search.queries == ["Mehrkilometer"]
    assert [(c.doc_id, c.section) for c in result.citations] == [
        ("kilometerregelung", "Mehrkilometer")
    ]
    assert result.tool_calls[0].name == SEARCH
    assert result.tool_calls[0].result["documents"][0]["doc_id"] == "kilometerregelung"

    # The second call sees: question, the tool call, then the tool result.
    history = llm.calls[1].messages
    assert isinstance(history[1], AssistantMessage)
    assert isinstance(history[2], ToolResultsMessage)
    sent = json.loads(history[2].results[0].content)
    assert sent["documents"][0]["text"] == KM.text


def test_citations_are_deduplicated_and_case_insensitive() -> None:
    llm = FakeLLM(
        FakeLLM.calls_tools((SEARCH, {"query": "km"})),
        FakeLLM.answer(
            "A [kilometerregelung § MEHRKILOMETER]. B [Kilometerregelung § Mehrkilometer]."
        ),
    )
    assert len(run(llm).citations) == 1


def test_a_citation_we_never_retrieved_is_reported() -> None:
    llm = FakeLLM(FakeLLM.answer("Laut [Erfundenes Dokument § Kapitel 9] ist alles gratis."))
    result = run(llm)
    assert result.citations == []
    assert [(e.type, e.detail) for e in result.guardrail_events] == [
        ("unknown_citation", "[Erfundenes Dokument § Kapitel 9]")
    ]


TERMS_DE = SearchHit(
    doc_id="allgemeine-leasingbedingungen",
    title="Allgemeine Leasingbedingungen",
    section="Laufzeit und Leasingzins",
    language="de",
    text="Der Standardzinssatz beträgt 3.9 % pro Jahr.",
    score=0.9,
)
TERMS_EN = SearchHit(
    doc_id="allgemeine-leasingbedingungen",
    title="General Leasing Terms",
    section="Term and Interest Rate",
    language="en",
    text="The standard interest rate is 3.9 % per year.",
    score=0.89,
)


def test_a_title_and_section_from_two_language_versions_of_one_document_count() -> None:
    # M6 smoke run: German title with the English section name.
    llm = FakeLLM(
        FakeLLM.calls_tools((SEARCH, {"query": "Zinssatz"})),
        FakeLLM.answer(
            "The rate is 3.9 % [Allgemeine Leasingbedingungen § Term and Interest Rate]."
        ),
    )
    result = run(llm, Search([TERMS_DE, TERMS_EN]))
    assert [(c.title, c.section, c.language) for c in result.citations] == [
        ("General Leasing Terms", "Term and Interest Rate", "en")
    ]
    assert result.guardrail_events == []


def test_a_title_of_another_document_with_a_retrieved_section_is_still_unknown() -> None:
    # With a handoff no citation is required, so the answer is delivered as written.
    llm = FakeLLM(
        FakeLLM.calls_tools((SEARCH, {"query": "Zinssatz"}), (HANDOFF, {"reason": "r"})),
        FakeLLM.answer("The rate is 3.9 % [Kilometerregelung § Term and Interest Rate]."),
    )
    result = run(llm, Search([TERMS_DE, TERMS_EN, KM]))
    assert result.citations == []
    assert "unknown_citation" in [e.type for e in result.guardrail_events]


def test_text_written_with_a_tool_call_is_recorded_but_never_serialised() -> None:
    llm = FakeLLM(
        FakeLLM.calls_tools((SEARCH, {"query": "km"}), text="Ich suche in den Unterlagen."),
        FakeLLM.answer("Ein Mehrkilometer kostet CHF 0.12 [Kilometerregelung § Mehrkilometer]."),
    )
    result = run(llm)
    assert result.interim_text == ["Ich suche in den Unterlagen."]
    assert "interim_text" not in result.model_dump()
    assert "Ich suche" not in result.model_dump_json()


def test_rate_calculation_result_is_returned() -> None:
    llm = FakeLLM(
        FakeLLM.calls_tools((RATE, RATE_ARGS)),
        FakeLLM.answer("Ihre Monatsrate beträgt CHF 557.46 inkl. MwSt."),
    )
    result = run(llm)
    record = result.tool_calls[0]
    assert (record.name, record.args, record.is_error) == (RATE, RATE_ARGS, False)
    assert record.result["monthly_rate_gross_chf"] == "557.46"


def test_handoff() -> None:
    llm = FakeLLM(
        FakeLLM.calls_tools((HANDOFF, {"reason": "Kreditentscheid"})),
        FakeLLM.answer("Das entscheidet unsere Beratung: beratung@brunnwald-leasing.example."),
    )
    result = run(llm)
    assert result.tool_calls[0].name == HANDOFF
    assert result.stop_reason == "answered"


def test_parallel_calls_are_all_run_and_answered_in_one_message() -> None:
    llm = FakeLLM(
        FakeLLM.calls_tools((SEARCH, {"query": "Zins"}), (RATE, RATE_ARGS)),
        FakeLLM.answer("Fertig [Kilometerregelung § Mehrkilometer]."),
    )
    result = run(llm)
    assert [t.name for t in result.tool_calls] == [SEARCH, RATE]
    results_msg = llm.calls[1].messages[2]
    assert isinstance(results_msg, ToolResultsMessage)
    calls = llm.calls[1].messages[1]
    assert isinstance(calls, AssistantMessage)
    assert [r.call_id for r in results_msg.results] == [c.id for c in calls.tool_calls]


def test_invalid_args_go_back_as_an_error_and_the_model_can_fix_them() -> None:
    llm = FakeLLM(
        FakeLLM.calls_tools((RATE, {**RATE_ARGS, "term_months": 50})),
        FakeLLM.calls_tools((RATE, {**RATE_ARGS, "term_months": 48})),
        FakeLLM.answer("CHF 557.46"),
    )
    result = run(llm)
    assert [t.is_error for t in result.tool_calls] == [True, False]
    error_result = llm.calls[1].messages[-1]
    assert isinstance(error_result, ToolResultsMessage)
    assert error_result.results[0].is_error
    assert "term_months" in error_result.results[0].content


# --- limits ---


def test_at_most_five_llm_calls_and_the_last_one_may_not_use_tools() -> None:
    llm = FakeLLM(
        *[FakeLLM.calls_tools((SEARCH, {"query": f"q{i}"})) for i in range(4)],
        FakeLLM.answer("Antwort mit dem, was ich habe [Kilometerregelung § Mehrkilometer]."),
    )
    result = run(llm)
    assert [c.allow_tools for c in llm.calls] == [True, True, True, True, False]
    assert result.answer == "Antwort mit dem, was ich habe [Kilometerregelung § Mehrkilometer]."
    assert result.usage.llm_calls == 5


def test_a_tool_call_on_the_last_iteration_is_not_run() -> None:
    search = Search([KM])
    llm = FakeLLM(*[FakeLLM.calls_tools((SEARCH, {"query": f"q{i}"})) for i in range(5)])
    result = run(llm, search)
    assert len(llm.calls) == 5
    assert len(search.queries) == 4
    assert result.answer == FALLBACK_ANSWER
    assert result.stop_reason == "iteration_limit"
    assert result.guardrail_events[0].type == "iteration_limit"


def test_token_cap_stops_before_the_next_call() -> None:
    settings = make_settings(agent_max_total_tokens=10_000)
    llm = FakeLLM(
        FakeLLM.calls_tools((SEARCH, {"query": "a"}), usage=Usage(6_000, 100)),
        FakeLLM.calls_tools((SEARCH, {"query": "b"}), usage=Usage(6_000, 100)),
        FakeLLM.answer("never reached"),
    )
    result = run(llm, settings=settings)
    assert len(llm.calls) == 2
    assert result.stop_reason == "token_cap"
    assert result.answer == FALLBACK_ANSWER
    assert result.usage.input_tokens == 12_000


def test_deadline_stops_the_loop_and_shrinks_each_call_timeout() -> None:
    clock = Clock()
    settings = make_settings(agent_timeout_s=45)
    llm = FakeLLM(
        FakeLLM.calls_tools((SEARCH, {"query": "a"})),
        FakeLLM.calls_tools((SEARCH, {"query": "b"})),
        FakeLLM.answer("never reached"),
    )
    result = run(llm, Search([KM], clock, takes_s=30), settings, clock)
    assert [c.timeout_s for c in llm.calls] == [45, 15]  # the second call gets what is left
    assert result.stop_reason == "timeout"
    assert result.answer == FALLBACK_ANSWER
    assert result.latency_ms.retrieval == 60_000


def test_refusal_gives_the_fallback() -> None:
    result = run(FakeLLM(FakeLLM.answer("", stop_reason="refusal")))
    assert result.stop_reason == "llm_refusal"
    assert result.answer == FALLBACK_ANSWER


def test_truncated_output_is_not_shown() -> None:
    result = run(FakeLLM(FakeLLM.answer("Die Rate beträgt CHF 5", stop_reason="max_tokens")))
    assert result.stop_reason == "output_truncated"
    assert result.answer == FALLBACK_ANSWER


def test_empty_answer_gives_the_fallback() -> None:
    result = run(FakeLLM(FakeLLM.answer("  ")))
    assert result.stop_reason == "empty_answer"


def test_provider_errors_propagate() -> None:
    class Broken(FakeLLM):
        def chat(self, *args: Any, **kwargs: Any) -> Any:
            raise LLMError("down", retryable=True)

    with pytest.raises(LLMError):
        run(Broken())


# --- accounting ---


def test_usage_cost_and_latency_add_up() -> None:
    llm = FakeLLM(
        FakeLLM.calls_tools((SEARCH, {"query": "a"}), usage=Usage(1_000, 100, 500, 200)),
        FakeLLM.answer("ok [Kilometerregelung § Mehrkilometer]", usage=Usage(2_000, 300)),
    )
    result = run(llm)
    u = result.usage
    assert (u.input_tokens, u.output_tokens, u.cache_read_tokens, u.cache_write_tokens) == (
        3_000,
        400,
        500,
        200,
    )
    # 3000*0.10 + 400*0.50 + 500*0.01 + 200*0.125 = 530 per million
    assert u.cost_usd == D("0.00053")
    assert result.model == "fake"
    assert result.prompt_version == load_system_prompt()[1]
    lat = result.latency_ms
    assert lat.total >= lat.llm + lat.retrieval + lat.tools


def test_system_prompt_has_a_version_and_the_spec_rules() -> None:
    text, version = load_system_prompt()
    assert version == "4"
    assert not text.startswith("<!--")
    for must in ["search_documents", "calculate_leasing_rate", "handoff_to_advisor", "§", "data"]:
        assert must in text


def test_previous_prompt_versions_are_kept_for_evals() -> None:
    for version in ("2", "3"):
        old = PROMPT_PATH.parent / "history" / f"system.v{version}.md"
        assert load_system_prompt(old)[1] == version
