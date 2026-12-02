"""The agent loop: call the LLM, run the tools it asks for, feed the results back, repeat.

Written by hand on top of the provider's native tool calling (no framework), so every step is
visible: at most `agent_max_iterations` LLM calls, a token cap over all calls, and a deadline.

Guardrails (SPEC §6) wrap the loop:
- input, before any LLM call: max length, PII redaction, prompt injection, credit/advice scope;
- retrieval, inside search_documents (see tools.py): injected chunks withheld, and a search
  with nothing above the relevance threshold ends the request with "not covered";
- output, on every final answer: number grounding, required citations, advice scope. A failed
  answer is regenerated once with feedback; a second failure gives the fallback answer. Text the
  model wrote together with a handoff_to_advisor call is part of the final answer and is
  checked with it (M6 eval finding: that is where the model puts its explanation).
Every trigger becomes a GuardrailEvent and a log line.
"""

import json
import logging
import re
import time
from collections.abc import Callable
from decimal import Decimal

from app.agent.language import Language, answer_language_instruction, detect_language
from app.agent.prompt import load_system_prompt
from app.agent.schemas import (
    AgentResult,
    Citation,
    GuardrailEvent,
    Latency,
    ToolCallRecord,
    UsageOut,
)
from app.agent.tools import (
    ADVISOR_CONTACT,
    HANDOFF,
    HANDOFF_MESSAGE,
    SEARCH,
    TOOL_TEXT,
    TOOLS,
    ToolContext,
    run_tool,
)
from app.config import Settings
from app.guardrails.grounding import extract_figures, ungrounded
from app.guardrails.injection import find_injection
from app.guardrails.pii import redact
from app.guardrails.scope import classify_request, find_advice_in_answer
from app.llm.base import (
    LLMClient,
    Message,
    ToolResult,
    ToolResultsMessage,
    Usage,
    UserMessage,
)
from app.llm.pricing import cost_usd, prices_from, to_chf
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

# Fixed answers of the guardrails, per language. With an unclear language both are shown.
INJECTION_ANSWER: dict[Language, str] = {
    "de": (
        "Diese Anfrage kann ich nicht bearbeiten. Gerne helfe ich Ihnen bei Fragen zum Leasing "
        "bei der Brunnwald Auto Leasing AG."
    ),
    "en": (
        "I can't process this request. I'm happy to help with questions about leasing with "
        "Brunnwald Auto Leasing AG."
    ),
}
SCOPE_ANSWER: dict[Language, str] = {
    "de": (
        "Kreditentscheide und persönliche Finanzberatung übernimmt unsere Leasingberatung, nicht "
        f"dieser Assistent. {HANDOFF_MESSAGE['de']} Kontakt: {_CONTACT}."
    ),
    "en": (
        "Credit decisions and personal financial advice are handled by our leasing advisors, not "
        f"by this assistant. {HANDOFF_MESSAGE['en']} Contact: {_CONTACT}."
    ),
}
NOT_COVERED_ANSWER: dict[Language, str] = {
    "de": (
        "Dazu finde ich in unseren Unterlagen keine Angaben. "
        f"{HANDOFF_MESSAGE['de']} Kontakt: {_CONTACT}."
    ),
    "en": (
        "I could not find anything about this in our documents. "
        f"{HANDOFF_MESSAGE['en']} Contact: {_CONTACT}."
    ),
}


def too_long_answer(max_chars: int) -> dict[Language, str]:
    return {
        "de": (
            f"Ihre Nachricht ist zu lang (höchstens {max_chars} Zeichen). "
            "Bitte stellen Sie Ihre Frage kürzer."
        ),
        "en": f"Your message is too long (at most {max_chars} characters). Please shorten it.",
    }


def localized(texts: dict[Language, str], language: Language | None) -> str:
    if language is None:
        return f"{texts['de']}\n\n{texts['en']}"
    return texts[language]


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 1)


def _emit(events: list[GuardrailEvent], event: GuardrailEvent) -> None:
    """Record a guardrail trigger in the result and in the log (details are PII-free)."""
    events.append(event)
    log.warning("guardrail %s: %s", event.type, event.detail)


def _extract_citations(
    answer: str, hits: list[SearchHit]
) -> tuple[list[Citation], list[GuardrailEvent]]:
    """Map `[title § section]` markers to the chunks retrieved in this request.

    A marker that matches nothing we retrieved is reported, not trusted: the model may have
    invented or misremembered the source.

    One tolerated slip: the title of one language version with the section of the other, when
    both versions of the document were retrieved, e.g. "[Allgemeine Leasingbedingungen § Term
    and Interest Rate]" (seen in the M6 smoke run). Title and section still come from the same
    document (same doc_id), so the source is unambiguous; the citation points to the section.
    """
    titles: dict[str, set[str]] = {}
    for h in hits:
        titles.setdefault(h.doc_id, set()).add(h.title.casefold())
    by_key: dict[tuple[str, str], SearchHit] = {}
    for h in hits:  # exact (title, section) pairs first, so they always win
        by_key.setdefault((h.title.casefold(), h.section.casefold()), h)
    for h in hits:
        for title in titles[h.doc_id]:
            by_key.setdefault((title, h.section.casefold()), h)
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


def _check_answer(
    answer: str, question: str, hits: list[SearchHit], tool_calls: list[ToolCallRecord]
) -> tuple[list[GuardrailEvent], GuardrailEvent | None]:
    """Output guardrails. Returns (problems, exemption): problems block the answer."""
    problems: list[GuardrailEvent] = []

    # Number grounding. The customer's own figures are trusted: repeating them is not inventing.
    sources = [question, TOOL_TEXT, *(h.text for h in hits)]
    sources += [json.dumps(t.result, ensure_ascii=False) for t in tool_calls]
    problems += [
        GuardrailEvent(type="ungrounded_number", detail=f.text) for f in ungrounded(answer, sources)
    ]

    # Citations: required when the model was shown relevant documents and did not hand off.
    exemption = None
    handed_off = any(t.name == HANDOFF and not t.is_error for t in tool_calls)
    if hits and not handed_off and not _extract_citations(answer, hits)[0]:
        # A clarifying question ("What is the car's price?") states no facts to cite.
        if not extract_figures(answer) and answer.rstrip().endswith("?"):
            exemption = GuardrailEvent(
                type="citation_exempt_clarification", detail="no figures, ends with a question"
            )
        else:
            problems.append(
                GuardrailEvent(type="missing_citation", detail="no [title § section] citation")
            )

    rule = find_advice_in_answer(answer)
    if rule:
        problems.append(GuardrailEvent(type="scope_output", detail=rule))
    return problems, exemption


_SENTENCE_END = re.compile(r"(?<=[.!?])\s")


def _join_handoff_text(handoff_text: list[str], final: str) -> str:
    """The answer the customer gets: text written with the handoff call, then the final text.

    A part whose first sentence the final text already contains is left out, so a model that
    repeats itself after the tool result does not produce the same paragraph twice.
    """
    parts = [
        t
        for t in handoff_text
        if _SENTENCE_END.split(t, maxsplit=1)[0].casefold() not in final.casefold()
    ]
    return "\n\n".join(p for p in [*parts, final] if p).strip()


def _feedback(problems: list[GuardrailEvent], had_handoff_text: bool = False) -> str:
    """The message that asks the model to rewrite a blocked answer (sent at most once)."""
    lines = ["[Automatic answer check, not from the customer] Your answer was not sent because:"]
    if had_handoff_text:
        lines[0] = (
            "[Automatic answer check, not from the customer] Your answer, including the text you "
            "wrote together with the handoff_to_advisor call, was not sent because:"
        )
    figures = [p.detail for p in problems if p.type == "ungrounded_number"]
    if figures:
        lines.append(
            f"- These figures appear in no document, tool result or customer message: "
            f"{', '.join(figures)}. Do not calculate or estimate figures yourself: use "
            "calculate_leasing_rate, quote the documents exactly, or leave the figure out."
        )
    if any(p.type == "missing_citation" for p in problems):
        lines.append(
            "- It states facts from the documents without a source. Cite each such statement "
            "as [title § section]."
        )
    if any(p.type == "scope_output" for p in problems):
        lines.append(
            "- It contains a credit decision or personal financial advice. Remove it and refer "
            "the customer to an advisor with handoff_to_advisor."
        )
    lines.append(
        "Write the complete corrected answer for the customer now, in the same language. "
        "Do not mention this check."
    )
    return "\n".join(lines)


def run_agent(
    question: str,
    llm: LLMClient,
    ctx: ToolContext,
    settings: Settings,
    *,
    clock: Callable[[], float] = time.monotonic,
    prompt: tuple[str, str] | None = None,
) -> AgentResult:
    """Answer one question. Raises LLMError if the provider fails; everything else is handled.

    `prompt` is (text, version) from load_system_prompt(path); the default is the current
    prompts/system.md. The evals pass an older version to compare prompts at the same commit.
    """
    base_prompt, prompt_version = prompt or load_system_prompt()
    start = clock()
    events: list[GuardrailEvent] = []

    def early(answer: str, stop_reason: str, language: Language | None) -> AgentResult:
        """A guardrail answered before any LLM call: no tokens, no cost."""
        log.info("agent finished: %s, 0 LLM calls", stop_reason)
        return AgentResult(
            answer=answer,
            citations=[],
            tool_calls=[],
            guardrail_events=events,
            usage=UsageOut(
                input_tokens=0,
                output_tokens=0,
                cache_read_tokens=0,
                cache_write_tokens=0,
                llm_calls=0,
                cost_usd=Decimal(0),
                cost_chf=Decimal(0),
            ),
            latency_ms=Latency(total=_ms(clock() - start), llm=0, retrieval=0, tools=0),
            model="none",
            prompt_version=prompt_version,
            language=language,
            stop_reason=stop_reason,
        )

    # --- input guardrails ---
    if len(question) > settings.max_input_chars:
        _emit(
            events,
            GuardrailEvent(
                type="input_too_long",
                detail=f"{len(question)} > {settings.max_input_chars} characters",
            ),
        )
        language = detect_language(question)
        return early(
            localized(too_long_answer(settings.max_input_chars), language),
            "input_too_long",
            language,
        )

    # From here on only the redacted text is used: for the LLM, the tools and any logging.
    redaction = redact(question, names=settings.redact_names)
    question = redaction.text
    if redaction.counts:
        _emit(events, GuardrailEvent(type="pii_redacted", detail=redaction.summary()))
    # Backs up prompt rule 1 in code: the answer language comes from the question only.
    language = detect_language(question)

    rule = find_injection(question)
    if rule:
        _emit(events, GuardrailEvent(type="prompt_injection", detail=rule))
        return early(localized(INJECTION_ANSWER, language), "prompt_injection", language)

    scope = classify_request(question)
    if scope:
        _emit(events, GuardrailEvent(type=f"scope_{scope}", detail="handed off to an advisor"))
        return early(localized(SCOPE_ANSWER, language), f"scope_{scope}", language)

    # --- the loop ---
    system = base_prompt + answer_language_instruction(language)
    deadline = start + settings.agent_timeout_s
    messages: list[Message] = [UserMessage(question)]
    usage = Usage()
    llm_calls = 0
    llm_s = retrieval_s = tools_s = 0.0
    tool_calls: list[ToolCallRecord] = []
    hits: list[SearchHit] = []  # only chunks the model was actually shown
    interim: list[str] = []  # text written in the same turn as a tool call (diagnostics)
    handoff_text: list[str] = []  # the part of it that becomes the start of the answer
    model = settings.llm_model
    answer: str | None = None
    stop_reason = "answered"
    retried = False  # a blocked answer is regenerated at most once

    for iteration in range(1, settings.agent_max_iterations + 1):
        remaining = deadline - clock()
        if remaining <= 0:
            stop_reason = "timeout"
            _emit(
                events, GuardrailEvent(type="timeout", detail=f"over {settings.agent_timeout_s} s")
            )
            break
        if usage.total_tokens >= settings.agent_max_total_tokens:
            stop_reason = "token_cap"
            _emit(
                events,
                GuardrailEvent(
                    type="token_cap",
                    detail=f"{usage.total_tokens} >= {settings.agent_max_total_tokens} tokens",
                ),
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
            if response.text.strip():
                interim.append(response.text.strip())
            if last:  # it called a tool anyway; we do not run it
                stop_reason = "iteration_limit"
                _emit(
                    events,
                    GuardrailEvent(
                        type="iteration_limit",
                        detail=f"still calling tools after {iteration} LLM calls",
                    ),
                )
                break
            results: list[ToolResult] = []
            low_relevance = False
            for call in response.tool_calls:
                t0 = clock()
                outcome = run_tool(call, ctx)
                elapsed = clock() - t0
                if call.name == SEARCH:
                    retrieval_s += elapsed
                else:
                    tools_s += elapsed
                hits += outcome.hits
                low_relevance |= outcome.low_relevance
                for event in outcome.events:
                    _emit(events, event)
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
            # The model often writes its explanation in the same turn as handoff_to_advisor
            # ("Our documents don't cover this. ...") and only the contact details after the
            # tool result. That explanation is part of the answer (M6 eval finding).
            handed_off_now = any(
                t.name == HANDOFF and not t.is_error
                for t in tool_calls[len(tool_calls) - len(response.tool_calls) :]
            )
            if handed_off_now and response.text.strip():
                handoff_text.append(response.text.strip())
            # Retrieval guardrail: nothing relevant found and nothing else usable so far (no
            # relevant chunk, no successful rate or handoff call), so the model would have to
            # improvise. Stop here with a fixed "not covered" answer and the advisor contact.
            usable = hits or any(t.name != SEARCH and not t.is_error for t in tool_calls)
            if low_relevance and not usable:
                answer = localized(NOT_COVERED_ANSWER, language)
                stop_reason = "not_covered"
                break
            # All results of this turn go back together, in one message.
            messages.append(ToolResultsMessage(results))
            continue

        if response.stop_reason == "refusal":
            stop_reason = "llm_refusal"
            _emit(events, GuardrailEvent(type="llm_refusal", detail="model declined to answer"))
        elif response.stop_reason == "max_tokens":
            stop_reason = "output_truncated"
            _emit(
                events,
                GuardrailEvent(
                    type="output_truncated",
                    detail=f"hit max_tokens ({settings.llm_max_output_tokens})",
                ),
            )
        elif not (draft := _join_handoff_text(handoff_text, response.text.strip())):
            stop_reason = "empty_answer"
            _emit(events, GuardrailEvent(type="empty_answer", detail="model returned no text"))
        else:
            # The draft includes any handoff-turn text, so all of it passes the same checks.
            problems, exemption = _check_answer(draft, question, hits, tool_calls)
            if not problems:
                if exemption:
                    _emit(events, exemption)
                answer = draft
                break
            for problem in problems:
                _emit(events, problem)
            # Regenerate once, inside the same call budget: the iteration cap stays a hard limit.
            if not retried and not last:
                retried = True
                # The rewrite replaces the whole draft: earlier handoff-turn text that failed the
                # checks must not come back unchanged in front of the corrected answer.
                messages.append(UserMessage(_feedback(problems, bool(handoff_text))))
                handoff_text.clear()
                continue
            stop_reason = "guardrail_fallback"
            _emit(
                events,
                GuardrailEvent(
                    type="output_fallback",
                    detail=", ".join(dict.fromkeys(p.type for p in problems)),
                ),
            )
        break

    if answer is None:
        answer = FALLBACK_ANSWER
        if stop_reason == "answered":  # the loop ran out without a final answer
            stop_reason = "iteration_limit"
            _emit(events, GuardrailEvent(type="iteration_limit", detail="no final answer"))

    citations, citation_events = _extract_citations(answer, hits)
    for event in citation_events:
        _emit(events, event)
    cost = cost_usd(usage, prices_from(settings))
    total_s = clock() - start

    # Metadata only: no question or answer text in the logs.
    log.info(
        "agent finished: %s, %d LLM calls, tools=%s, events=%s, %d tokens, USD %s, %.0f ms",
        stop_reason,
        llm_calls,
        [t.name for t in tool_calls],
        [e.type for e in events],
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
            cost_chf=to_chf(cost, settings.usd_chf_rate),
        ),
        latency_ms=Latency(
            total=_ms(total_s), llm=_ms(llm_s), retrieval=_ms(retrieval_s), tools=_ms(tools_s)
        ),
        model=model,
        prompt_version=prompt_version,
        language=language,
        stop_reason=stop_reason,
        interim_text=interim,
    )
