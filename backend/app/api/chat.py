"""POST /chat: one question in, the agent's structured answer out."""

import logging
from collections.abc import Iterator
from functools import lru_cache
from typing import Annotated

import psycopg
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, StringConstraints

from app.agent.loop import run_agent
from app.agent.schemas import AgentResult
from app.agent.tools import ToolContext
from app.config import get_settings
from app.llm.base import LLMClient, LLMError, LLMNotConfigured
from app.llm.factory import make_llm
from app.rag.embedder import Embedder, make_e5_embedder
from app.rag.store import SearchHit
from app.tools.search import SearchArgs, search_documents

log = logging.getLogger("leasemate")
router = APIRouter()

# A hard backstop against huge request bodies. The real limit (settings.max_input_chars) is a
# guardrail inside the agent, so it is logged as an event and answered politely.
MAX_MESSAGE_CHARS = 8000


class ChatRequest(BaseModel):
    message: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_MESSAGE_CHARS)
    ]


@lru_cache
def _llm() -> LLMClient:
    # One client for the whole process: it holds the HTTP connection pool.
    return make_llm(get_settings())


@lru_cache
def _embedder() -> Embedder:
    # Loaded on the first chat request, not at import time: it takes a few seconds.
    return make_e5_embedder(get_settings().embedding_model)


def get_llm() -> LLMClient:
    try:
        return _llm()
    except LLMNotConfigured as exc:
        log.error("LLM not configured: %s", exc)
        raise HTTPException(503, detail="The assistant is not configured.") from exc


def get_tool_context() -> Iterator[ToolContext]:
    settings = get_settings()
    try:
        conn = psycopg.connect(settings.database_url, connect_timeout=3)
    except psycopg.OperationalError as exc:
        log.error("database unavailable: %s", exc)
        raise HTTPException(503, detail="The assistant is temporarily unavailable.") from exc
    embedder = _embedder()
    with conn:

        def search(args: SearchArgs) -> list[SearchHit]:
            return search_documents(args, embedder, conn)

        yield ToolContext(
            search=search, vat_pct=settings.vat_pct, min_score=settings.retrieval_min_score
        )


@router.post("/chat")
def chat(
    request: ChatRequest,
    llm: Annotated[LLMClient, Depends(get_llm)],
    ctx: Annotated[ToolContext, Depends(get_tool_context)],
) -> AgentResult:
    # A plain `def`: FastAPI runs it in a worker thread, so the blocking LLM, embedding and
    # database calls do not stall the event loop.
    try:
        return run_agent(request.message, llm, ctx, get_settings())
    except LLMError as exc:
        log.warning(
            "LLM call failed: %s (retryable=%s, request_id=%s)",
            exc,
            exc.retryable,
            exc.request_id,
        )
        raise HTTPException(
            502, detail="The assistant is temporarily unavailable. Please try again shortly."
        ) from exc
