"""GET /ops/summary: today's numbers and the latest requests for the ops page (M7).

Read-only: SELECTs on `requests`, nothing else. The rows hold redacted questions, which are still
customer text, so the endpoint needs a bearer token (OPS_TOKEN). The token goes in a header, not
the URL, so it stays out of access logs. Without a configured token the endpoint does not exist
(404): forgetting the variable switches it off instead of opening it.
"""

import hmac
from datetime import datetime
from decimal import Decimal
from typing import Annotated

from fastapi import APIRouter, Depends, Header
from pydantic import BaseModel

from app.api.chat import get_request_store
from app.api.errors import ApiError
from app.config import get_settings
from app.ops.requests_log import RequestStore

router = APIRouter()

RECENT_LIMIT = 20


class TodayStats(BaseModel):
    timezone: str
    requests: int
    cache_hits: int
    llm_errors: int
    blocked: int  # answered by a guardrail without an LLM call
    llm_requests: int
    # Over requests that called the LLM; None when there were none today.
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    avg_cost_chf: Decimal | None
    spent_chf: Decimal
    budget_chf: Decimal


class EventCount(BaseModel):
    type: str
    count: int


class RecentRequest(BaseModel):
    created_at: datetime
    question_redacted: str
    language: str | None
    stop_reason: str
    cache_hit: bool
    llm_calls: int
    latency_total_ms: float
    cost_chf: Decimal
    guardrail_events: list[str]
    tools: list[str]


class OpsSummary(BaseModel):
    today: TodayStats
    guardrail_events: list[EventCount]
    recent: list[RecentRequest]


def require_ops_token(authorization: Annotated[str | None, Header()] = None) -> None:
    configured = get_settings().ops_token
    if configured is None or not configured.get_secret_value():
        raise ApiError(404, "ops_disabled", "Not found.")
    scheme, _, given = (authorization or "").partition(" ")
    # compare_digest takes the same time wherever the strings differ: no timing hints.
    if scheme.lower() != "bearer" or not hmac.compare_digest(
        given.strip().encode(), configured.get_secret_value().encode()
    ):
        raise ApiError(
            401, "unauthorized", "Missing or wrong ops token.", {"WWW-Authenticate": "Bearer"}
        )


# The token is checked before the store dependency opens a database connection.
@router.get("/ops/summary", dependencies=[Depends(require_ops_token)])
def ops_summary(store: Annotated[RequestStore, Depends(get_request_store)]) -> OpsSummary:
    settings = get_settings()
    tz = settings.budget_timezone  # "today" means the same day as the budget cap
    return OpsSummary(
        today=TodayStats(
            timezone=tz, budget_chf=settings.daily_budget_chf, **store.stats_today(tz)
        ),
        guardrail_events=[EventCount(type=t, count=n) for t, n in store.guardrail_counts_today(tz)],
        recent=[RecentRequest(**row) for row in store.recent(RECENT_LIMIT)],
    )
