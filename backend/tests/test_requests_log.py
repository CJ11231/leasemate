"""The `requests` table against real Postgres: round trip, CHF cost and today's spend."""

from decimal import Decimal as D

import psycopg

from app.agent.schemas import Citation, ToolCallRecord
from app.llm.pricing import to_chf
from app.ops.requests_log import RequestRecord, RequestStore, ensure_schema
from tests.test_cache import make_result


def record(cost_chf: str = "0.01") -> RequestRecord:
    result = make_result("answered", "pii_redacted")
    result.usage.cost_chf = D(cost_chf)
    result.citations = [
        Citation(doc_id="kilometerregelung", title="K", section="Mehrkilometer", language="de")
    ]
    result.tool_calls = [
        ToolCallRecord(
            name="search_documents",
            args={"query": "Mehrkilometer"},
            result={"documents": [{"text": "long chunk text"}]},
            is_error=False,
            duration_ms=12.5,
        )
    ]
    return RequestRecord.from_result("req-1", "Ich bin [EMAIL]. Mehrkilometer?", result, D("0.8"))


def test_schema_is_idempotent(conn: psycopg.Connection) -> None:
    ensure_schema(conn)
    ensure_schema(conn)


def test_a_row_round_trips_with_metadata_but_no_tool_results(conn: psycopg.Connection) -> None:
    RequestStore(conn).insert(record())
    row = conn.execute(
        "SELECT request_id, question_redacted, stop_reason, cache_hit, input_tokens,"
        " cost_usd, cost_chf, usd_chf_rate, latency_llm_ms, guardrail_events, tool_calls,"
        " citations FROM requests"
    ).fetchone()
    assert row is not None
    assert row[:5] == ("req-1", "Ich bin [EMAIL]. Mehrkilometer?", "answered", False, 100)
    assert row[5:8] == (D("0.00002000"), D("0.01000000"), D("0.800000"))
    assert row[8] == 800
    assert row[9] == [{"type": "pii_redacted", "detail": "x"}]
    # Tool calls are stored without their results: no document text in the log.
    assert row[10] == [
        {
            "name": "search_documents",
            "args": {"query": "Mehrkilometer"},
            "is_error": False,
            "duration_ms": 12.5,
        }
    ]
    assert row[11][0]["doc_id"] == "kilometerregelung"


def test_a_long_caller_request_id_is_truncated() -> None:
    result = make_result()
    rec = RequestRecord.from_result("x" * 500, "q", result, D("0.8"))
    assert len(rec.request_id) == 64


def test_chf_is_usd_times_the_configured_rate() -> None:
    assert to_chf(D("0.00053"), D("0.80")) == D("0.000424")


def test_spent_today_sums_only_rows_since_local_midnight(conn: psycopg.Connection) -> None:
    store = RequestStore(conn)
    assert store.spent_today_chf("Europe/Zurich") == 0
    store.insert(record("0.10"))
    store.insert(record("0.05"))
    store.insert(record("0.40"))
    # Move one row to yesterday (local Zurich time): it no longer counts.
    conn.execute(
        "UPDATE requests SET created_at = date_trunc('day', now(), 'Europe/Zurich')"
        " - interval '1 second' WHERE cost_chf = 0.40"
    )
    assert store.spent_today_chf("Europe/Zurich") == D("0.15")


def test_an_llm_error_row_has_no_answer_and_zero_cost(conn: psycopg.Connection) -> None:
    store = RequestStore(conn)
    store.insert(
        RequestRecord.llm_error(
            "req-2",
            "Hallo",
            model="claude-haiku-5-5",
            prompt_version="v2",
            usd_chf_rate=D("0.8"),
            latency_total_ms=1234.0,
        )
    )
    row = conn.execute("SELECT stop_reason, answer, cost_chf FROM requests").fetchone()
    assert row == ("llm_error", None, D(0))
