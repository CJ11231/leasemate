"""POST /chat: one question in, the agent's structured answer out.

Order of checks (cheapest first, M5):
1. rate limit per client (before any DB or LLM work)          -> 429 rate_limited
2. answer cache on the redacted, normalized question          -> cached answer, cost 0
3. daily budget (cache hits are free, so they skip this)      -> 503 budget_exhausted
4. the agent; then one row in `requests` and, if clean, into the cache
"""

import hashlib
import logging
import math
import threading
import time
from collections.abc import Iterator
from decimal import Decimal
from functools import lru_cache
from typing import Annotated

import psycopg
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, StringConstraints

from app.agent.loop import run_agent
from app.agent.prompt import load_system_prompt
from app.agent.schemas import AgentResult, Latency, UsageOut
from app.agent.tools import ToolContext
from app.api.errors import ApiError
from app.config import get_settings
from app.guardrails.pii import redact
from app.llm.base import LLMClient, LLMError, LLMNotConfigured
from app.llm.factory import make_llm
from app.logging_setup import request_id_var
from app.ops.cache import TTLCache, cache_key, is_cacheable
from app.ops.client_ip import client_key
from app.ops.rate_limit import SlidingWindowLimiter
from app.ops.requests_log import RequestRecord, RequestStore
from app.rag.embedder import Embedder, make_embedder
from app.rag.store import SearchHit
from app.tools.search import SearchArgs, search_documents

log = logging.getLogger("leasemate")
router = APIRouter()

# A hard backstop against huge request bodies. The real limit (settings.max_input_chars) is a
# guardrail inside the agent, so it is logged as an event and answered politely.
MAX_MESSAGE_CHARS = 8000

UNAVAILABLE = "The assistant is temporarily unavailable. Please try again shortly."
BUDGET_EXHAUSTED = "Demo budget used up for today. Please try again tomorrow."
RATE_LIMITED = "Too many questions in a short time. Please wait a moment and try again."


class ChatRequest(BaseModel):
    message: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_MESSAGE_CHARS)
    ]


@lru_cache
def _llm() -> LLMClient:
    # One client for the whole process: it holds the HTTP connection pool.
    return make_llm(get_settings())


_EMBEDDER_LOCK = threading.Lock()


def _embedder() -> Embedder:
    """The process's one embedder. Loaded on first use, not at import time (it takes seconds).

    The lock matters with preloading: a question that arrives while the startup thread is still
    loading waits for that load instead of starting a second one (twice the memory on 512 MB).
    """
    with _EMBEDDER_LOCK:
        return _load_embedder()


@lru_cache
def _load_embedder() -> Embedder:
    return make_embedder(get_settings())


def preload_embedder() -> None:
    """Startup thread (EMBEDDING_PRELOAD): warm the model so the first visitor doesn't wait."""
    started = time.perf_counter()
    try:
        _embedder()
    except Exception:  # never crash the server; the first question will retry and log it
        log.exception("embedder preload failed")
        return
    log.info("embedder preloaded in %.1f s", time.perf_counter() - started)


# One limiter and one cache per process. Tests reset them with cache_clear().
@lru_cache
def get_rate_limiter() -> SlidingWindowLimiter:
    s = get_settings()
    return SlidingWindowLimiter(s.rate_limit_requests, s.rate_limit_window_s)


@lru_cache
def get_answer_cache() -> TTLCache:
    s = get_settings()
    return TTLCache(s.cache_ttl_s, s.cache_max_entries)


def get_llm() -> LLMClient:
    try:
        return _llm()
    except LLMNotConfigured as exc:
        log.error("LLM not configured: %s", exc)
        raise HTTPException(503, detail="The assistant is not configured.") from exc


def get_conn() -> Iterator[psycopg.Connection]:
    """One database connection per request, shared by search and the request log.

    Autocommit: the request row is written even when the request then fails with a 502.
    """
    try:
        conn = psycopg.connect(get_settings().database_url, connect_timeout=3, autocommit=True)
    except psycopg.OperationalError as exc:
        log.error("database unavailable: %s", exc)
        raise HTTPException(503, detail=UNAVAILABLE) from exc
    with conn:
        yield conn


def get_tool_context(conn: Annotated[psycopg.Connection, Depends(get_conn)]) -> ToolContext:
    settings = get_settings()
    embedder = _embedder()

    def search(args: SearchArgs) -> list[SearchHit]:
        return search_documents(args, embedder, conn)

    return ToolContext(
        search=search, vat_pct=settings.vat_pct, min_score=settings.retrieval_min_score
    )


def get_request_store(conn: Annotated[psycopg.Connection, Depends(get_conn)]) -> RequestStore:
    try:
        return RequestStore(conn)
    except psycopg.Error as exc:
        log.error("request log unavailable: %s", exc)
        raise HTTPException(503, detail=UNAVAILABLE) from exc


def _client_tag(key: str) -> str:
    """A short, non-reversible tag for logs: lets us spot one noisy client without its IP."""
    return hashlib.sha256(key.encode()).hexdigest()[:10]


def enforce_rate_limit(
    request: Request, limiter: Annotated[SlidingWindowLimiter, Depends(get_rate_limiter)]
) -> None:
    peer = request.client.host if request.client else "unknown"
    key = client_key(
        peer, request.headers.getlist("x-forwarded-for"), get_settings().trusted_proxy_hops
    )
    retry_after = limiter.check(key)
    if retry_after is not None:
        log.warning("rate limited: client %s, retry in %.0f s", _client_tag(key), retry_after)
        raise ApiError(
            429,
            "rate_limited",
            RATE_LIMITED,
            headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
        )


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 1)


def _from_cache(hit: AgentResult, lookup_s: float) -> AgentResult:
    """The stored answer, marked as cached: this request used no tokens and cost nothing."""
    return hit.model_copy(
        update={
            "cached": True,
            "usage": UsageOut(
                input_tokens=0,
                output_tokens=0,
                cache_read_tokens=0,
                cache_write_tokens=0,
                llm_calls=0,
                cost_usd=Decimal(0),
                cost_chf=Decimal(0),
            ),
            "latency_ms": Latency(total=_ms(lookup_s), llm=0, retrieval=0, tools=0),
        }
    )


def _save(store: RequestStore, record: RequestRecord) -> None:
    """Log the request. A failure here must not cost the customer their answer."""
    try:
        store.insert(record)
    except psycopg.Error as exc:
        # Known limit: this request's cost is then missing from today's budget total.
        log.error("could not write request row: %s", exc)


@router.post("/chat", dependencies=[Depends(enforce_rate_limit)])
def chat(
    request: ChatRequest,
    llm: Annotated[LLMClient, Depends(get_llm)],
    ctx: Annotated[ToolContext, Depends(get_tool_context)],
    store: Annotated[RequestStore, Depends(get_request_store)],
    cache: Annotated[TTLCache, Depends(get_answer_cache)],
) -> AgentResult:
    # A plain `def`: FastAPI runs it in a worker thread, so the blocking LLM, embedding and
    # database calls do not stall the event loop.
    settings = get_settings()
    start = time.monotonic()
    request_id = request_id_var.get()
    # Only the redacted text is used for the cache key and the log. The agent gets the original
    # message and redacts it itself (same function, same result), so its pii_redacted event fires.
    redacted = redact(request.message, names=settings.redact_names).text
    _, prompt_version = load_system_prompt()
    key = cache_key(redacted, prompt_version, settings.llm_model)

    hit = cache.get(key)
    if hit is not None:
        result = _from_cache(hit, time.monotonic() - start)
        log.info("answer served from cache")
        _save(store, RequestRecord.from_result(request_id, redacted, result, settings.usd_chf_rate))
        return result

    try:
        spent = store.spent_today_chf(settings.budget_timezone)
    except psycopg.Error as exc:
        # Fail closed: without knowing the spend we do not call the paid API.
        log.error("could not read today's spend: %s", exc)
        raise HTTPException(503, detail=UNAVAILABLE) from exc
    if spent >= settings.daily_budget_chf:
        log.warning("daily budget used up: CHF %s of CHF %s", spent, settings.daily_budget_chf)
        raise ApiError(503, "budget_exhausted", BUDGET_EXHAUSTED)

    try:
        result = run_agent(request.message, llm, ctx, settings)
    except LLMError as exc:
        log.warning(
            "LLM call failed: %s (retryable=%s, request_id=%s)",
            exc,
            exc.retryable,
            exc.request_id,
        )
        _save(
            store,
            RequestRecord.llm_error(
                request_id,
                redacted,
                model=settings.llm_model,
                prompt_version=prompt_version,
                usd_chf_rate=settings.usd_chf_rate,
                latency_total_ms=_ms(time.monotonic() - start),
            ),
        )
        raise HTTPException(502, detail=UNAVAILABLE) from exc

    _save(store, RequestRecord.from_result(request_id, redacted, result, settings.usd_chf_rate))
    if is_cacheable(result):
        cache.put(key, result)
    return result
