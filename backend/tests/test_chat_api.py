"""POST /chat. The integration test runs the whole loop: FakeLLM + FakeEmbedder + real Postgres."""

from collections.abc import Iterator
from decimal import Decimal as D
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient

from app.agent.tools import RATE, SEARCH, ToolContext
from app.api.chat import MAX_MESSAGE_CHARS, get_llm, get_request_store, get_tool_context
from app.ingest import ingest
from app.llm.base import LLMError
from app.llm.fake import FakeLLM
from app.main import app
from app.ops.requests_log import RequestRecord, RequestStore
from app.rag.embedder import FakeEmbedder
from app.rag.store import SearchHit
from app.tools.search import SearchArgs, search_documents
from tests.conftest import DIM, DOCS_DIR, make_settings

client = TestClient(app)


class MemoryStore:
    """Stands in for RequestStore when a test needs no database."""

    def __init__(self) -> None:
        self.rows: list[RequestRecord] = []
        self.spent = D(0)

    def insert(self, record: RequestRecord) -> None:
        self.rows.append(record)

    def spent_today_chf(self, timezone: str) -> D:
        return self.spent


@pytest.fixture(autouse=True)
def store() -> Iterator[MemoryStore]:
    memory = MemoryStore()
    app.dependency_overrides[get_request_store] = lambda: memory
    yield memory
    app.dependency_overrides.clear()


def use_settings(monkeypatch: pytest.MonkeyPatch, **overrides: Any) -> None:
    settings = make_settings(**overrides)
    monkeypatch.setattr("app.api.chat.get_settings", lambda: settings)


def use_llm(llm: Any) -> None:
    app.dependency_overrides[get_llm] = lambda: llm


def use_no_tools() -> None:
    def no_search(args: SearchArgs) -> list[SearchHit]:
        raise AssertionError("not expected")

    app.dependency_overrides[get_tool_context] = lambda: ToolContext(no_search, D("8.1"), 0.77)


# --- full loop against Postgres ---


def test_chat_runs_the_full_agent_loop(
    conn: psycopg.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_settings(monkeypatch)  # default prices and exchange rate, whatever .env says
    embedder = FakeEmbedder(DIM)
    ingest(conn, DOCS_DIR, embedder, None, dim=DIM, max_tokens=512)

    def real_search(args: SearchArgs) -> list[SearchHit]:
        return search_documents(args, embedder, conn)

    # FakeEmbedder scores say nothing about relevance, so the threshold is off in this test.
    app.dependency_overrides[get_tool_context] = lambda: ToolContext(real_search, D("8.1"), 0.0)
    app.dependency_overrides[get_request_store] = lambda: RequestStore(conn)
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
        "cached",
    }
    assert body["cached"] is False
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
    # FakeLLM: 3 calls x (100 in, 20 out) at USD 0.10 / 0.50 per Mtok = USD 0.00006, x 0.85 CHF.
    assert D(body["usage"]["cost_usd"]) == D("0.00006")
    assert D(body["usage"]["cost_chf"]) == D("0.000051")
    assert set(body["latency_ms"]) == {"total", "llm", "retrieval", "tools"}
    assert llm.calls[0].messages[0].text == "Was kostet ein Mehrkilometer?"  # type: ignore[union-attr]

    # ... and one row in the requests table, with the same request id as the response header.
    row = conn.execute(
        "SELECT request_id, stop_reason, cache_hit, llm_calls, cost_chf, tool_calls FROM requests"
    ).fetchone()
    assert row is not None
    assert row[0] == response.headers["X-Request-ID"]
    assert row[1:5] == ("answered", False, 3, D("0.000051"))
    assert [t["name"] for t in row[5]] == [SEARCH, RATE]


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


def test_provider_failure_is_a_friendly_502_and_a_logged_row(store: MemoryStore) -> None:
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
    assert [(r.stop_reason, r.answer, r.cost_chf) for r in store.rows] == [
        ("llm_error", None, D(0))
    ]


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


# --- M5: answer cache ---

# No search, no figures: a clean answer that passes every output check.
CLEAN = "Gerne helfe ich Ihnen bei Fragen zum Leasing."


def test_the_same_question_is_answered_once_then_served_from_the_cache(
    store: MemoryStore,
) -> None:
    llm = FakeLLM(FakeLLM.answer(CLEAN))  # one scripted answer: a second LLM call would fail
    use_llm(llm)
    use_no_tools()

    first = client.post("/chat", json={"message": "Was kostet ein Mehrkilometer?"}).json()
    second = client.post("/chat", json={"message": "  was KOSTET ein  Mehrkilometer "}).json()

    assert len(llm.calls) == 1
    assert first["cached"] is False and first["usage"]["llm_calls"] == 1
    assert second["cached"] is True
    assert second["answer"] == first["answer"]
    assert second["usage"]["llm_calls"] == 0 and D(second["usage"]["cost_chf"]) == 0
    assert second["latency_ms"]["llm"] == 0
    assert [r.cache_hit for r in store.rows] == [False, True]


def test_fallback_answers_are_never_cached() -> None:
    invented = FakeLLM.answer("Das kostet CHF 999.")  # ungrounded: blocked, retried, fallback
    llm = FakeLLM(invented, invented, invented, invented)
    use_llm(llm)
    use_no_tools()

    for _ in range(2):
        body = client.post("/chat", json={"message": "Was kostet das?"}).json()
        assert body["stop_reason"] == "guardrail_fallback"
        assert body["cached"] is False
    assert len(llm.calls) == 4  # the second request ran the model again


def test_guardrail_refusals_are_not_cached(store: MemoryStore) -> None:
    use_llm(FakeLLM())
    use_no_tools()
    for _ in range(2):
        body = client.post("/chat", json={"message": "x" * 2001}).json()
        assert body["cached"] is False
    assert [r.cache_hit for r in store.rows] == [False, False]


# --- M5: daily budget ---


def test_over_budget_is_a_polite_503_without_an_llm_call(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_settings(monkeypatch, daily_budget_chf=D("0.50"))
    store.spent = D("0.50")
    llm = FakeLLM()
    use_llm(llm)
    use_no_tools()

    response = client.post("/chat", json={"message": "Was kostet ein Mehrkilometer?"})

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Demo budget used up for today. Please try again tomorrow.",
        "code": "budget_exhausted",
    }
    assert llm.calls == []
    assert store.rows == []


def test_cached_answers_are_still_served_when_the_budget_is_used_up(
    store: MemoryStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_settings(monkeypatch, daily_budget_chf=D("0.50"))
    use_llm(FakeLLM(FakeLLM.answer(CLEAN)))
    use_no_tools()
    assert client.post("/chat", json={"message": "Hallo?"}).status_code == 200

    store.spent = D("1.00")
    response = client.post("/chat", json={"message": "hallo"})
    assert response.status_code == 200
    assert response.json()["cached"] is True
    # A new question is refused.
    assert client.post("/chat", json={"message": "Neue Frage"}).status_code == 503


# --- M5: rate limiting ---

TOO_LONG = "x" * 2001  # answered by a guardrail without any LLM call: cheap to send many


def test_the_eleventh_request_in_a_minute_is_rate_limited() -> None:
    use_llm(FakeLLM())
    use_no_tools()
    for _ in range(10):
        assert client.post("/chat", json={"message": TOO_LONG}).status_code == 200

    response = client.post("/chat", json={"message": TOO_LONG})

    assert response.status_code == 429
    assert response.json()["code"] == "rate_limited"
    assert 1 <= int(response.headers["Retry-After"]) <= 60


def test_spoofing_x_forwarded_for_does_not_escape_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Behind one proxy, which appends the real client address (203.0.113.7) to the header.
    use_settings(monkeypatch, trusted_proxy_hops=1, rate_limit_requests=2)
    use_llm(FakeLLM())
    use_no_tools()

    def post(xff: str) -> int:
        response = client.post(
            "/chat", json={"message": TOO_LONG}, headers={"X-Forwarded-For": xff}
        )
        return response.status_code

    # The client writes a different fake address each time; the proxy appends the real one.
    assert post("1.1.1.1, 203.0.113.7") == 200
    assert post("2.2.2.2, 203.0.113.7") == 200
    assert post("3.3.3.3, 203.0.113.7") == 429
    # Another real client has its own budget.
    assert post("198.51.100.4") == 200


def test_without_trusted_proxies_x_forwarded_for_is_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    use_settings(monkeypatch, trusted_proxy_hops=0, rate_limit_requests=1)
    use_llm(FakeLLM())
    use_no_tools()
    ok = client.post("/chat", json={"message": TOO_LONG}, headers={"X-Forwarded-For": "1.1.1.1"})
    limited = client.post(
        "/chat", json={"message": TOO_LONG}, headers={"X-Forwarded-For": "2.2.2.2"}
    )
    assert (ok.status_code, limited.status_code) == (200, 429)


# --- M5: privacy of the request log ---


def test_the_request_row_never_holds_raw_personal_data(conn: psycopg.Connection) -> None:
    app.dependency_overrides[get_request_store] = lambda: RequestStore(conn)
    llm = FakeLLM(FakeLLM.answer(CLEAN))
    use_llm(llm)
    use_no_tools()
    secrets = ["anna.muster@example.ch", "CH93 0076 2011 6238 5295 7", "079 123 45 67"]
    message = (
        f"Ich bin {secrets[0]}, IBAN {secrets[1]}, Tel. {secrets[2]}. "
        "Wie funktioniert die Kilometerabrechnung?"
    )

    assert client.post("/chat", json={"message": message}).status_code == 200

    row = conn.execute("SELECT row_to_json(r)::text, question_redacted FROM requests r").fetchone()
    assert row is not None
    dump, question = row
    for secret in secrets:
        assert secret not in dump
    assert "[EMAIL]" in question and "[IBAN]" in question and "[PHONE]" in question
    # ... and the model saw the same redacted text.
    assert llm.calls[0].messages[0].text == question  # type: ignore[union-attr]
