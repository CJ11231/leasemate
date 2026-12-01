"""POST /chat. The integration test runs the whole loop: FakeLLM + FakeEmbedder + real Postgres."""

from collections.abc import Iterator
from decimal import Decimal as D
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient

from app.agent.tools import RATE, SEARCH, ToolContext
from app.api.chat import MAX_MESSAGE_CHARS, get_llm, get_tool_context
from app.ingest import ingest
from app.llm.base import LLMError
from app.llm.fake import FakeLLM
from app.main import app
from app.rag.embedder import FakeEmbedder
from app.rag.store import SearchHit
from app.tools.search import SearchArgs, search_documents
from tests.conftest import DIM, DOCS_DIR, make_settings

client = TestClient(app)


@pytest.fixture(autouse=True)
def clear_overrides() -> Iterator[None]:
    yield
    app.dependency_overrides.clear()


def use_llm(llm: Any) -> None:
    app.dependency_overrides[get_llm] = lambda: llm


def use_no_tools() -> None:
    def no_search(args: SearchArgs) -> list[SearchHit]:
        raise AssertionError("not expected")

    app.dependency_overrides[get_tool_context] = lambda: ToolContext(no_search, D("8.1"), 0.77)


# --- full loop against Postgres ---


def test_chat_runs_the_full_agent_loop(conn: psycopg.Connection) -> None:
    embedder = FakeEmbedder(DIM)
    ingest(conn, DOCS_DIR, embedder, None, dim=DIM, max_tokens=512)

    def real_search(args: SearchArgs) -> list[SearchHit]:
        return search_documents(args, embedder, conn)

    # FakeEmbedder scores say nothing about relevance, so the threshold is off in this test.
    app.dependency_overrides[get_tool_context] = lambda: ToolContext(real_search, D("8.1"), 0.0)
    llm = FakeLLM(
        FakeLLM.calls_tools((SEARCH, {"query": "Mehrkilometer CHF pro km"})),
        FakeLLM.calls_tools(
            (
                RATE,
                {
                    "vehicle_price_chf": 50000,
                    "down_payment_chf": 10000,
                    "residual_value_chf": 20000,
                    "term_months": 48,
                    "annual_interest_rate_pct": 3.9,
                },
            )
        ),
        FakeLLM.answer(
            "Mehrkilometer kosten CHF 0.12 [Kilometerregelung § Mehrkilometer]. "
            "Die Rate beträgt CHF 557.46 inkl. MwSt."
        ),
    )
    use_llm(llm)

    response = client.post("/chat", json={"message": "Was kostet ein Mehrkilometer?"})

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "answer",
        "citations",
        "tool_calls",
        "guardrail_events",
        "usage",
        "latency_ms",
        "model",
        "prompt_version",
        "language",
        "stop_reason",
    }
    assert body["language"] == "de"
    assert body["stop_reason"] == "answered"
    assert [t["name"] for t in body["tool_calls"]] == [SEARCH, RATE]
    retrieved = {(d["doc_id"], d["section"]) for d in body["tool_calls"][0]["result"]["documents"]}
    assert ("kilometerregelung", "Mehrkilometer") in retrieved
    assert body["citations"] == [
        {
            "doc_id": "kilometerregelung",
            "title": "Kilometerregelung",
            "section": "Mehrkilometer",
            "language": "de",
        }
    ]
    assert body["tool_calls"][1]["result"]["monthly_rate_gross_chf"] == "557.46"
    assert body["usage"]["llm_calls"] == 3
    assert set(body["latency_ms"]) == {"total", "llm", "retrieval", "tools"}
    assert llm.calls[0].messages[0].text == "Was kostet ein Mehrkilometer?"  # type: ignore[union-attr]


# --- input validation ---


@pytest.mark.parametrize("message", ["", "   ", "x" * (MAX_MESSAGE_CHARS + 1)])
def test_empty_or_huge_messages_are_rejected(message: str) -> None:
    use_llm(FakeLLM())
    use_no_tools()
    assert client.post("/chat", json={"message": message}).status_code == 422


def test_a_too_long_message_is_a_guardrail_answer_not_an_error() -> None:
    llm = FakeLLM()  # no script: any LLM call would fail the test
    use_llm(llm)
    use_no_tools()
    response = client.post("/chat", json={"message": "x" * 2001})
    assert response.status_code == 200
    body = response.json()
    assert [e["type"] for e in body["guardrail_events"]] == ["input_too_long"]
    assert body["usage"]["llm_calls"] == 0
    assert llm.calls == []


# --- failures are polite, never a stack trace ---


def test_provider_failure_is_a_friendly_502() -> None:
    class Down(FakeLLM):
        def chat(self, *args: Any, **kwargs: Any) -> Any:
            raise LLMError("Anthropic API returned 529 (overloaded_error)", retryable=True)

    use_llm(Down())
    use_no_tools()
    response = client.post("/chat", json={"message": "Hallo"})
    assert response.status_code == 502
    assert response.json() == {
        "detail": "The assistant is temporarily unavailable. Please try again shortly."
    }


@pytest.mark.allow_llm_factory  # safe: there is no key, so no client is built
def test_missing_api_key_is_a_503(monkeypatch: pytest.MonkeyPatch) -> None:
    no_key = make_settings(anthropic_api_key=None)
    monkeypatch.setattr("app.api.chat.get_settings", lambda: no_key)
    use_no_tools()
    response = client.post("/chat", json={"message": "Hallo"})
    assert response.status_code == 503
    assert response.json() == {"detail": "The assistant is not configured."}


def test_database_down_is_a_503(monkeypatch: pytest.MonkeyPatch) -> None:
    unreachable = make_settings(database_url="postgresql://x:y@127.0.0.1:1/none")
    monkeypatch.setattr("app.api.chat.get_settings", lambda: unreachable)
    use_llm(FakeLLM())
    response = client.post("/chat", json={"message": "Hallo"})
    assert response.status_code == 503
    assert "Traceback" not in response.text


def test_the_real_llm_is_never_built_in_tests() -> None:
    use_no_tools()  # get_llm is NOT overridden: the guard must stop it
    with pytest.raises(AssertionError, match="FakeLLM"):
        client.post("/chat", json={"message": "Hallo"})
