"""Answer cache: normalization, key, TTL, eviction and what may be cached."""

from decimal import Decimal as D

import pytest

from app.agent.schemas import AgentResult, GuardrailEvent, Latency, UsageOut
from app.ops.cache import TTLCache, cache_key, is_cacheable, normalize


def make_result(stop_reason: str = "answered", *events: str) -> AgentResult:
    return AgentResult(
        answer="Mehrkilometer kosten CHF 0.12 [Kilometerregelung § Mehrkilometer].",
        citations=[],
        tool_calls=[],
        guardrail_events=[GuardrailEvent(type=e, detail="x") for e in events],
        usage=UsageOut(
            input_tokens=100,
            output_tokens=20,
            cache_read_tokens=0,
            cache_write_tokens=0,
            llm_calls=1,
            cost_usd=D("0.00002"),
            cost_chf=D("0.000016"),
        ),
        latency_ms=Latency(total=900, llm=800, retrieval=50, tools=0),
        model="fake",
        prompt_version="v2",
        language="de",
        stop_reason=stop_reason,
    )


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


# --- normalization and key ---


@pytest.mark.parametrize(
    "variant",
    [
        "Was kostet ein Mehrkilometer?",
        "was kostet ein mehrkilometer",
        "  WAS  kostet\tein Mehrkilometer ?? ",
        "Was kostet ein Mehrkilometer!",
        "Was kostet ein Mehrkilometer.",
    ],
)
def test_trivial_differences_normalize_to_the_same_question(variant: str) -> None:
    assert normalize(variant) == "was kostet ein mehrkilometer"


def test_different_figures_stay_different() -> None:
    assert normalize("Rate für CHF 40'000?") != normalize("Rate für CHF 45'000?")


def test_compatibility_characters_are_folded() -> None:
    # A non-breaking space and full-width letters, as pasted from some apps.
    assert normalize("Was kostet ＥＶ") == normalize("was kostet ev")


def test_key_changes_with_prompt_version_and_model() -> None:
    base = cache_key("Was kostet ein Mehrkilometer?", "v2", "claude-haiku-5-5")
    assert base == cache_key("was kostet ein mehrkilometer", "v2", "claude-haiku-5-5")
    assert base != cache_key("Was kostet ein Mehrkilometer?", "v3", "claude-haiku-5-5")
    assert base != cache_key("Was kostet ein Mehrkilometer?", "v2", "claude-sonnet-5-5")


def test_redacted_questions_share_a_key_whatever_the_personal_data_was() -> None:
    # Both customers' emails became [EMAIL] before the key (and the model) saw them.
    assert cache_key("Ich bin [EMAIL]. Was kostet X?", "v2", "m") == cache_key(
        "ich bin [email]. was kostet x", "v2", "m"
    )


# --- what may be cached ---


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (make_result("answered"), True),
        (make_result("answered", "pii_redacted"), True),
        (make_result("answered", "citation_exempt_clarification"), True),
        # Regenerated after a blocked first draft: the final answer passed, but we stay safe.
        (make_result("answered", "ungrounded_number"), False),
        (make_result("answered", "missing_citation"), False),
        (make_result("answered", "scope_output"), False),
        (make_result("answered", "unknown_citation"), False),
        (make_result("answered", "low_relevance"), False),
        (make_result("answered", "injection_in_document"), False),
        (make_result("guardrail_fallback", "ungrounded_number", "output_fallback"), False),
        (make_result("not_covered", "low_relevance"), False),
        (make_result("prompt_injection", "prompt_injection"), False),
        (make_result("scope_credit_decision", "scope_credit_decision"), False),
        (make_result("input_too_long", "input_too_long"), False),
        (make_result("iteration_limit", "iteration_limit"), False),
        (make_result("timeout", "timeout"), False),
    ],
)
def test_only_clean_answers_are_cacheable(result: AgentResult, expected: bool) -> None:
    assert is_cacheable(result) is expected


# --- TTL and size ---


def test_entries_expire_after_the_ttl() -> None:
    clock = Clock()
    cache = TTLCache(ttl_s=60, max_entries=10, clock=clock)
    cache.put("k", make_result())
    clock.now = 59.9
    assert cache.get("k") is not None
    clock.now = 60
    assert cache.get("k") is None
    assert len(cache) == 0


def test_least_recently_used_entry_is_evicted() -> None:
    cache = TTLCache(ttl_s=60, max_entries=2, clock=Clock())
    cache.put("a", make_result())
    cache.put("b", make_result())
    cache.get("a")  # "a" is now more recent than "b"
    cache.put("c", make_result())
    assert cache.get("b") is None
    assert cache.get("a") is not None and cache.get("c") is not None
