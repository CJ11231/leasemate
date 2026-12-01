"""GET /ops/summary: token check, and the aggregates against real Postgres."""

from collections.abc import Iterator
from decimal import Decimal as D
from typing import Any

import psycopg
import pytest
from fastapi.testclient import TestClient

from app.agent.schemas import ToolCallRecord
from app.api.chat import get_request_store
from app.main import app
from app.ops.requests_log import RequestRecord, RequestStore
from tests.conftest import make_settings
from tests.test_cache import make_result

client = TestClient(app)
TOKEN = "test-ops-token"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture(autouse=True)
def clear_overrides() -> Iterator[None]:
    yield
    app.dependency_overrides.clear()


def use_settings(monkeypatch: pytest.MonkeyPatch, **overrides: Any) -> None:
    settings = make_settings(**overrides)
    monkeypatch.setattr("app.api.ops.get_settings", lambda: settings)


def no_database() -> RequestStore:
    raise AssertionError("the token check must run before the database is touched")


def use_store(conn: psycopg.Connection) -> RequestStore:
    store = RequestStore(conn)
    app.dependency_overrides[get_request_store] = lambda: store
    return store


def row(
    latency_ms: float = 1000,
    cost_chf: str = "0.001",
    events: tuple[str, ...] = (),
    *,
    cached: bool = False,
    llm_calls: int = 1,
    question: str = "Was kostet ein Mehrkilometer?",
) -> RequestRecord:
    result = make_result("answered", *events)
    result.latency_ms.total = latency_ms
    result.usage.cost_chf = D(cost_chf)
    result.usage.llm_calls = llm_calls
    result.cached = cached
    result.tool_calls = [
        ToolCallRecord(name="search_documents", args={}, result={}, is_error=False, duration_ms=1)
    ]
    return RequestRecord.from_result("req", question, result, D("0.8"))


# --- token -------------------------------------------------------------------------------------


def test_without_a_configured_token_the_endpoint_does_not_exist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app.dependency_overrides[get_request_store] = no_database
    for token in (None, ""):
        use_settings(monkeypatch, ops_token=token)
        response = client.get("/ops/summary", headers=AUTH)
        assert response.status_code == 404
        assert response.json()["code"] == "ops_disabled"


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer wrong"}, {"Authorization": TOKEN}, {"Authorization": "Bearer"}],
)
def test_a_missing_or_wrong_token_is_rejected(
    monkeypatch: pytest.MonkeyPatch, headers: dict[str, str]
) -> None:
    use_settings(monkeypatch, ops_token=TOKEN)
    app.dependency_overrides[get_request_store] = no_database
    response = client.get("/ops/summary", headers=headers)
    assert response.status_code == 401
    assert response.json()["code"] == "unauthorized"
    assert response.headers["WWW-Authenticate"] == "Bearer"


# --- aggregates --------------------------------------------------------------------------------


def test_an_empty_day(monkeypatch: pytest.MonkeyPatch, conn: psycopg.Connection) -> None:
    use_settings(monkeypatch, ops_token=TOKEN, daily_budget_chf=D("0.50"))
    use_store(conn)
    body = client.get("/ops/summary", headers=AUTH).json()
    assert body["today"]["requests"] == 0
    assert body["today"]["latency_p50_ms"] is None
    assert body["today"]["avg_cost_chf"] is None
    assert D(body["today"]["spent_chf"]) == 0
    assert D(body["today"]["budget_chf"]) == D("0.50")
    assert body["guardrail_events"] == []
    assert body["recent"] == []


def test_todays_stats(monkeypatch: pytest.MonkeyPatch, conn: psycopg.Connection) -> None:
    use_settings(monkeypatch, ops_token=TOKEN, budget_timezone="Europe/Zurich")
    store = use_store(conn)
    for ms in (1000, 2000, 3000, 4000):  # four LLM answers
        store.insert(row(ms, "0.002", ("pii_redacted",)))
    # A cache hit (zero usage, like _from_cache): left out of the latency and cost stats.
    store.insert(row(1, "0", cached=True, llm_calls=0))
    store.insert(row(5, "0", ("prompt_injection",), llm_calls=0))  # a guardrail block
    store.insert(
        RequestRecord.llm_error(
            "req",
            "q",
            model="m",
            prompt_version="3",
            usd_chf_rate=D("0.8"),
            latency_total_ms=9000,
        )
    )
    # Yesterday (local Zurich time): counted nowhere in "today".
    store.insert(row(99_000, "0.30", ("ungrounded_number",)))
    conn.execute(
        "UPDATE requests SET created_at = date_trunc('day', now(), 'Europe/Zurich')"
        " - interval '1 second' WHERE latency_total_ms = 99000"
    )

    body = client.get("/ops/summary", headers=AUTH).json()
    today = body["today"]
    assert today["timezone"] == "Europe/Zurich"
    assert (today["requests"], today["cache_hits"], today["blocked"], today["llm_errors"]) == (
        7,
        1,
        1,
        1,
    )
    assert today["llm_requests"] == 4
    # Nearest rank over the four LLM answers only.
    assert (today["latency_p50_ms"], today["latency_p95_ms"]) == (2000, 4000)
    assert D(today["avg_cost_chf"]) == D("0.002")
    assert D(today["spent_chf"]) == D("0.008")
    assert body["guardrail_events"] == [
        {"type": "pii_redacted", "count": 4},
        {"type": "prompt_injection", "count": 1},
    ]


def test_recent_is_newest_first_capped_at_20_and_has_no_answers(
    monkeypatch: pytest.MonkeyPatch, conn: psycopg.Connection
) -> None:
    use_settings(monkeypatch, ops_token=TOKEN)
    store = use_store(conn)
    for i in range(25):
        store.insert(row(question=f"Frage {i}", events=("pii_redacted",)))

    recent = client.get("/ops/summary", headers=AUTH).json()["recent"]
    assert len(recent) == 20
    assert [r["question_redacted"] for r in recent[:2]] == ["Frage 24", "Frage 23"]
    first = recent[0]
    assert first["guardrail_events"] == ["pii_redacted"]
    assert first["tools"] == ["search_documents"]
    assert "answer" not in first
