"""The `requests` table: one row per answered /chat request, for cost tracking and the ops page.

Privacy: a row holds the *redacted* question, the answer (generated from redacted input only) and
metadata. Never the raw customer text and never the client's IP address. Guardrail event details
are PII-free by construction (see GuardrailEvent). Tool calls are stored without their results, so
no document text is copied here.

Plain SQL, like rag/store.py. The table is created by the app itself on first use (not by
db/init.sql, which only runs on a fresh local volume and never on a hosted database).
"""

import threading
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import psycopg
from psycopg.types.json import Jsonb

from app.agent.schemas import AgentResult

_SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    request_id TEXT NOT NULL,
    question_redacted TEXT NOT NULL,
    answer TEXT,
    language TEXT,
    stop_reason TEXT NOT NULL,
    cache_hit BOOLEAN NOT NULL,
    model TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    llm_calls INT NOT NULL,
    input_tokens INT NOT NULL,
    output_tokens INT NOT NULL,
    cache_read_tokens INT NOT NULL,
    cache_write_tokens INT NOT NULL,
    cost_usd NUMERIC(14, 8) NOT NULL,
    cost_chf NUMERIC(14, 8) NOT NULL,
    usd_chf_rate NUMERIC(10, 6) NOT NULL,
    latency_total_ms REAL NOT NULL,
    latency_llm_ms REAL NOT NULL,
    latency_retrieval_ms REAL NOT NULL,
    latency_tools_ms REAL NOT NULL,
    guardrail_events JSONB NOT NULL,
    tool_calls JSONB NOT NULL,
    citations JSONB NOT NULL
)
"""

_COLUMNS = (
    "request_id",
    "question_redacted",
    "answer",
    "language",
    "stop_reason",
    "cache_hit",
    "model",
    "prompt_version",
    "llm_calls",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "cost_usd",
    "cost_chf",
    "usd_chf_rate",
    "latency_total_ms",
    "latency_llm_ms",
    "latency_retrieval_ms",
    "latency_tools_ms",
    "guardrail_events",
    "tool_calls",
    "citations",
)

# The X-Request-ID may come from the caller; keep stored ids short.
_MAX_REQUEST_ID = 64


@dataclass(frozen=True)
class RequestRecord:
    request_id: str
    question_redacted: str
    answer: str | None
    language: str | None
    stop_reason: str
    cache_hit: bool
    model: str
    prompt_version: str
    llm_calls: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    cost_usd: Decimal
    cost_chf: Decimal
    usd_chf_rate: Decimal
    latency_total_ms: float
    latency_llm_ms: float
    latency_retrieval_ms: float
    latency_tools_ms: float
    guardrail_events: list[dict[str, Any]]
    tool_calls: list[dict[str, Any]]
    citations: list[dict[str, Any]]

    @classmethod
    def from_result(
        cls, request_id: str, question_redacted: str, result: AgentResult, usd_chf_rate: Decimal
    ) -> "RequestRecord":
        u, lat = result.usage, result.latency_ms
        return cls(
            request_id=request_id[:_MAX_REQUEST_ID],
            question_redacted=question_redacted,
            answer=result.answer,
            language=result.language,
            stop_reason=result.stop_reason,
            cache_hit=result.cached,
            model=result.model,
            prompt_version=result.prompt_version,
            llm_calls=u.llm_calls,
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            cache_read_tokens=u.cache_read_tokens,
            cache_write_tokens=u.cache_write_tokens,
            cost_usd=u.cost_usd,
            cost_chf=u.cost_chf,
            usd_chf_rate=usd_chf_rate,
            latency_total_ms=lat.total,
            latency_llm_ms=lat.llm,
            latency_retrieval_ms=lat.retrieval,
            latency_tools_ms=lat.tools,
            guardrail_events=[e.model_dump() for e in result.guardrail_events],
            tool_calls=[
                t.model_dump(include={"name", "args", "is_error", "duration_ms"})
                for t in result.tool_calls
            ],
            citations=[c.model_dump() for c in result.citations],
        )

    @classmethod
    def llm_error(
        cls,
        request_id: str,
        question_redacted: str,
        *,
        model: str,
        prompt_version: str,
        usd_chf_rate: Decimal,
        latency_total_ms: float,
    ) -> "RequestRecord":
        """The provider failed: no answer. Tokens of earlier calls in the request are unknown."""
        return cls(
            request_id=request_id[:_MAX_REQUEST_ID],
            question_redacted=question_redacted,
            answer=None,
            language=None,
            stop_reason="llm_error",
            cache_hit=False,
            model=model,
            prompt_version=prompt_version,
            llm_calls=0,
            input_tokens=0,
            output_tokens=0,
            cache_read_tokens=0,
            cache_write_tokens=0,
            cost_usd=Decimal(0),
            cost_chf=Decimal(0),
            usd_chf_rate=usd_chf_rate,
            latency_total_ms=latency_total_ms,
            latency_llm_ms=0.0,
            latency_retrieval_ms=0.0,
            latency_tools_ms=0.0,
            guardrail_events=[],
            tool_calls=[],
            citations=[],
        )

    def values(self) -> tuple[Any, ...]:
        row = []
        for column in _COLUMNS:
            value = getattr(self, column)
            row.append(Jsonb(value) if isinstance(value, list) else value)
        return tuple(row)


def ensure_schema(conn: psycopg.Connection) -> None:
    """Create the table and its index if needed. Safe to run any number of times."""
    conn.execute(_SCHEMA)
    # The budget check and the ops page both filter on "today".
    conn.execute("CREATE INDEX IF NOT EXISTS requests_created_at_idx ON requests (created_at)")


_schema_lock = threading.Lock()
_schema_ready = False


class RequestStore:
    """Reads and writes `requests` over one (autocommit) connection."""

    def __init__(self, conn: psycopg.Connection) -> None:
        global _schema_ready
        self.conn = conn
        with _schema_lock:  # once per process, on first use
            if not _schema_ready:
                ensure_schema(conn)
                _schema_ready = True

    def insert(self, record: RequestRecord) -> None:
        columns = ", ".join(_COLUMNS)
        placeholders = ", ".join(["%s"] * len(_COLUMNS))
        self.conn.execute(
            f"INSERT INTO requests ({columns}) VALUES ({placeholders})", record.values()
        )

    def spent_today_chf(self, timezone: str) -> Decimal:
        """CHF spent since local midnight in `timezone`. Postgres knows the time zones and DST."""
        row = self.conn.execute(
            "SELECT COALESCE(SUM(cost_chf), 0) FROM requests"
            " WHERE created_at >= date_trunc('day', now(), %s)",
            (timezone,),
        ).fetchone()
        assert row is not None
        return Decimal(row[0])

    # --- reads for the ops page (M7) -------------------------------------------------------------

    def stats_today(self, timezone: str) -> dict[str, Any]:
        """Counts, latency percentiles and cost since local midnight.

        Latency and average cost are over requests that called the LLM: cache hits (about 1 ms,
        cost 0) and guardrail blocks would otherwise pull both down. percentile_disc is the
        nearest-rank percentile, the same definition as the eval report.
        """
        cur = self.conn.execute(
            """
            SELECT
                count(*) AS requests,
                count(*) FILTER (WHERE cache_hit) AS cache_hits,
                count(*) FILTER (WHERE stop_reason = 'llm_error') AS llm_errors,
                count(*) FILTER (
                    WHERE NOT cache_hit AND llm_calls = 0 AND stop_reason <> 'llm_error'
                ) AS blocked,
                count(*) FILTER (WHERE llm_calls > 0) AS llm_requests,
                percentile_disc(0.5) WITHIN GROUP (ORDER BY latency_total_ms)
                    FILTER (WHERE llm_calls > 0) AS latency_p50_ms,
                percentile_disc(0.95) WITHIN GROUP (ORDER BY latency_total_ms)
                    FILTER (WHERE llm_calls > 0) AS latency_p95_ms,
                (avg(cost_chf) FILTER (WHERE llm_calls > 0))::NUMERIC(14, 8) AS avg_cost_chf,
                COALESCE(sum(cost_chf), 0) AS spent_chf
            FROM requests
            WHERE created_at >= date_trunc('day', now(), %s)
            """,
            (timezone,),
        )
        row = cur.fetchone()
        assert row is not None and cur.description is not None
        return dict(zip((c.name for c in cur.description), row, strict=True))

    def guardrail_counts_today(self, timezone: str) -> list[tuple[str, int]]:
        """How often each guardrail event type fired since local midnight, most frequent first."""
        rows = self.conn.execute(
            """
            SELECT e->>'type' AS type, count(*) AS n
            FROM requests, jsonb_array_elements(guardrail_events) AS e
            WHERE created_at >= date_trunc('day', now(), %s)
            GROUP BY 1
            ORDER BY n DESC, type
            """,
            (timezone,),
        ).fetchall()
        return [(str(t), int(n)) for t, n in rows]

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        """The newest rows, without the answer text. Event and tool lists are reduced to names."""
        cur = self.conn.execute(
            """
            SELECT
                created_at, question_redacted, language, stop_reason, cache_hit, llm_calls,
                latency_total_ms, cost_chf,
                ARRAY(SELECT e->>'type' FROM jsonb_array_elements(guardrail_events) AS e)
                    AS guardrail_events,
                ARRAY(SELECT t->>'name' FROM jsonb_array_elements(tool_calls) AS t)
                    AS tools
            FROM requests
            ORDER BY id DESC
            LIMIT %s
            """,
            (limit,),
        )
        assert cur.description is not None
        names = [c.name for c in cur.description]
        return [dict(zip(names, row, strict=True)) for row in cur.fetchall()]
