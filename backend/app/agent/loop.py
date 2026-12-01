"""The agent loop: call the LLM, run the tools it asks for, feed the results back, repeat.

Written by hand on top of the provider's native tool calling (no framework), so every step is
visible: at most `agent_max_iterations` LLM calls, a token cap over all calls, and a deadline.
"""

import json
import logging
import re
import time
from collections.abc import Callable

from app.agent.language import answer_language_instruction, detect_language
from app.agent.prompt import load_system_prompt
from app.agent.schemas import (
    AgentResult,
    Citation,
    GuardrailEvent,
    Latency,
    ToolCallRecord,
    UsageOut,
)
from app.agent.tools import ADVISOR_CONTACT, SEARCH, TOOLS, ToolContext, run_tool
from app.config import Settings
from app.llm.base import (
    LLMClient,
    Message,
    ToolResult,
    ToolResultsMessage,
    Usage,
    UserMessage,
)
from app.llm.pricing import cost_usd, prices_from
from app.rag.store import SearchHit

log = logging.getLogger("leasemate")

# Matches citations like "[Kilometerregelung § Mehrkilometer]".
_CITATION = re.compile(r"\[([^\[\]§]+?)\s*§\s*([^\[\]]+?)\]")

_CONTACT = f"{ADVISOR_CONTACT['phone']}, {ADVISOR_CONTACT['email']} ({ADVISOR_CONTACT['hours']})"
# Used whenever the loop cannot finish normally. We don't know the language reliably here (that
# is the model's job), so it is bilingual.
FALLBACK_ANSWER = (
    "Entschuldigung, ich konnte Ihre Frage nicht vollständig beantworten. "
    f"Bitte wenden Sie sich an unsere Leasingberatung: {_CONTACT}.\n\n"
    "Sorry, I could not fully answer your question. "
    f"Please contact our leasing advisors: {_CONTACT}."
)


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 1)


def _extract_citations(
    answer: str, hits: list[SearchHit]
) -> tuple[list[Citation], list[GuardrailEvent]]:
    """Map `[title § section]` markers to the chunks retrieved in this request.

    A marker that matches nothing we retrieved is reported, not trusted: the model may have
    invented or misremembered the source.
    """
    by_key = {(h.title.casefold(), h.section.casefold()): h for h in hits}
    citations: dict[tuple[str, str, str], Citation] = {}
    events: list[GuardrailEvent] = []
    for title, section in _CITATION.findall(answer):
        hit = by_key.get((title.strip().casefold(), section.strip().casefold()))
        if hit is None:
            events.append(GuardrailEvent(type="unknown_citation", detail=f"[{title} § {section}]"))
            continue
        key = (hit.doc_id, hit.language, hit.section)
        citations.setdefault(
            key,
            Citation(
                doc_id=hit.doc_id, title=hit.title, section=hit.section, language=hit.language
            ),
        )
    return list(citations.values()), events


def run_agent(
    question: str,
    llm: LLMClient,
    ctx: ToolContext,
    settings: Settings,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> AgentResult:
    """Answer one question. Raises LLMError if the provider fails; everything else is handled."""
    base_prompt, prompt_version = load_system_prompt()
    # Backs up prompt rule 1 in code: the answer language comes from the question only.
    language = detect_language(question)
    system = base_prompt + answer_language_instruction(language)
    start = clock()
    deadline = start + settings.agent_timeout_s

    messages: list[Message] = [UserMessage(question)]
    usage = Usage()
    llm_calls = 0
    llm_s = retrieval_s = tools_s = 0.0
    tool_calls: list[ToolCallRecord] = []
    hits: list[SearchHit] = []
    events: list[GuardrailEvent] = []
    model = settings.llm_model
    answer: str | None = None
    stop_reason = "answered"

    for iteration in range(1, settings.agent_max_iterations + 1):
        remaining = deadline - clock()
        if remaining <= 0:
            stop_reason = "timeout"
            events.append(
                GuardrailEvent(type="timeout", detail=f"over {settings.agent_timeout_s} s")
            )
            break
        if usage.total_tokens >= settings.agent_max_total_tokens:
            stop_reason = "token_cap"
            events.append(
                GuardrailEvent(
                    type="token_cap",
                    detail=f"{usage.total_tokens} >= {settings.agent_max_total_tokens} tokens",
                )
            )
            break

        # On the last allowed call the model may not call tools: it must answer with what it
        # has instead of being cut off in the middle of a plan.
        last = iteration == settings.agent_max_iterations
        t0 = clock()
        response = llm.chat(system, messages, TOOLS, allow_tools=not last, timeout_s=remaining)
        llm_s += clock() - t0
        llm_calls += 1
        usage += response.usage
        model = response.model
        messages.append(response.message)

        if response.stop_reason == "tool_use" and response.tool_calls:
            if last:  # it called a tool anyway; we do not run it
                stop_reason = "iteration_limit"
                events.append(
                    GuardrailEvent(
                        type="iteration_limit",
                        detail=f"still calling tools after {iteration} LLM calls",
                    )
                )
                break
            results: list[ToolResult] = []
            for call in response.tool_calls:
                t0 = clock()
                outcome = run_tool(call, ctx)
                elapsed = clock() - t0
                if call.name == SEARCH:
                    retrieval_s += elapsed
                else:
                    tools_s += elapsed
                hits += outcome.hits
                tool_calls.append(
                    ToolCallRecord(
                        name=call.name,
                        args=call.arguments,
                        result=outcome.result,
                        is_error=outcome.is_error,
                        duration_ms=_ms(elapsed),
                    )
                )
                results.append(
                    ToolResult(
                        call.id, json.dumps(outcome.result, ensure_ascii=False), outcome.is_error
                    )
                )
            # All results of this turn go back together, in one message.
            messages.append(ToolResultsMessage(results))
            continue

        if response.stop_reason == "refusal":
            stop_reason = "llm_refusal"
            events.append(GuardrailEvent(type="llm_refusal", detail="model declined to answer"))
        elif response.stop_reason == "max_tokens":
            stop_reason = "output_truncated"
            events.append(
                GuardrailEvent(
                    type="output_truncated",
                    detail=f"hit max_tokens ({settings.llm_max_output_tokens})",
                )
            )
        elif not response.text.strip():
            stop_reason = "empty_answer"
            events.append(GuardrailEvent(type="empty_answer", detail="model returned no text"))
        else:
            answer = response.text.strip()
        break

    if answer is None:
        answer = FALLBACK_ANSWER
        if stop_reason == "answered":  # the loop ran out without a final answer
            stop_reason = "iteration_limit"
            events.append(GuardrailEvent(type="iteration_limit", detail="no final answer"))

    citations, citation_events = _extract_citations(answer, hits)
    events += citation_events
    cost = cost_usd(usage, prices_from(settings))
    total_s = clock() - start

    # Metadata only: the question and answer may contain personal data (redaction comes in M4).
    log.info(
        "agent finished: %s, %d LLM calls, tools=%s, %d tokens, USD %s, %.0f ms",
        stop_reason,
        llm_calls,
        [t.name for t in tool_calls],
        usage.total_tokens,
        cost,
        total_s * 1000,
    )
    return AgentResult(
        answer=answer,
        citations=citations,
        tool_calls=tool_calls,
        guardrail_events=events,
        usage=UsageOut(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            llm_calls=llm_calls,
            cost_usd=cost,
        ),
        latency_ms=Latency(
            total=_ms(total_s), llm=_ms(llm_s), retrieval=_ms(retrieval_s), tools=_ms(tools_s)
        ),
        model=model,
        prompt_version=prompt_version,
        language=language,
        stop_reason=stop_reason,
    )
