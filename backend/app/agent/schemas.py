"""The structured output of one /chat request (SPEC §5)."""

from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    doc_id: str
    title: str
    section: str
    language: str


class ToolCallRecord(BaseModel):
    name: str
    args: dict[str, Any]
    result: dict[str, Any]
    is_error: bool
    duration_ms: float


class GuardrailEvent(BaseModel):
    """One guardrail trigger. `detail` never holds raw customer text or personal data.

    Types:
    - input: input_too_long, pii_redacted, prompt_injection, scope_credit_decision,
      scope_financial_advice
    - retrieval: low_relevance, injection_in_document
    - output: ungrounded_number, missing_citation, citation_exempt_clarification,
      unknown_citation, scope_output, output_fallback
    - loop limits: iteration_limit, token_cap, timeout, llm_refusal, output_truncated,
      empty_answer
    """

    type: str
    detail: str


class UsageOut(BaseModel):
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    llm_calls: int
    cost_usd: Decimal  # as billed by the provider (tokens x configured prices)
    cost_chf: Decimal  # cost_usd x the configured USD_CHF_RATE


class Latency(BaseModel):
    total: float  # milliseconds
    llm: float
    retrieval: float  # search_documents (embedding + vector search)
    tools: float  # all other tools


class AgentResult(BaseModel):
    answer: str
    citations: list[Citation]
    tool_calls: list[ToolCallRecord]
    guardrail_events: list[GuardrailEvent]
    usage: UsageOut
    latency_ms: Latency
    model: str
    prompt_version: str
    language: Literal["de", "en"] | None  # detected from the question; None if unclear
    stop_reason: str  # "answered" or the event type that ended the loop early
    # True when served from the answer cache (M5): then usage is zero and latency is the lookup.
    cached: bool = False
    # Text the model wrote in the same turn as a tool call, in order (M6 diagnostics). Excluded
    # from serialisation, so it never reaches the API response or a log: it has not passed the
    # output guardrails. The eval runner reads the attribute directly.
    interim_text: list[str] = Field(default_factory=list, exclude=True)
