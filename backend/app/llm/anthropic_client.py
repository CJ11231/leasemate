"""The Anthropic provider: translates the neutral types in base.py to the Messages API and back."""

from typing import TYPE_CHECKING, Any, Literal, cast

import anthropic
from anthropic.types import Message as AnthropicMessage
from anthropic.types import MessageParam, ToolParam, ToolResultBlockParam

from app.llm.base import (
    AssistantMessage,
    LLMError,
    LLMNotConfigured,
    LLMResponse,
    Message,
    StopReason,
    ToolCall,
    ToolResultsMessage,
    ToolSpec,
    Usage,
    UserMessage,
)

if TYPE_CHECKING:
    from app.config import Settings

Effort = Literal["low", "medium", "high", "xhigh", "max"]

_STOP_REASONS: dict[str, StopReason] = {
    "end_turn": "end",
    "stop_sequence": "end",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "model_context_window_exceeded": "max_tokens",
    "refusal": "refusal",
}


class AnthropicLLM:
    def __init__(
        self, client: anthropic.Anthropic, model: str, max_output_tokens: int, effort: Effort
    ) -> None:
        self._client = client
        self._model = model
        self._max_output_tokens = max_output_tokens
        self._effort: Effort = effort

    @classmethod
    def from_settings(cls, settings: "Settings") -> "AnthropicLLM":
        if settings.anthropic_api_key is None or not settings.anthropic_api_key.get_secret_value():
            raise LLMNotConfigured("ANTHROPIC_API_KEY is not set")
        client = anthropic.Anthropic(
            # Passed explicitly, so the SDK never falls back to other credential sources.
            api_key=settings.anthropic_api_key.get_secret_value(),
            # The SDK retries connection errors, 408, 409, 429 and 5xx with exponential backoff.
            max_retries=settings.llm_max_retries,
        )
        return cls(client, settings.llm_model, settings.llm_max_output_tokens, settings.llm_effort)

    def chat(
        self,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec],
        *,
        allow_tools: bool = True,
        timeout_s: float,
    ) -> LLMResponse:
        try:
            response = self._client.with_options(timeout=timeout_s).messages.create(
                model=self._model,
                max_tokens=self._max_output_tokens,
                system=system,
                messages=[_to_param(m) for m in messages],
                tools=[_tool_param(t) for t in tools],
                # "none": the model still sees the tools (and the tool calls in the history) but
                # has to answer in text. The agent uses this on its last iteration.
                tool_choice={"type": "auto"} if allow_tools else {"type": "none"},
                # Thinking is left unset: Haiku 5.5 then thinks adaptively, as effort allows.
                output_config={"effort": self._effort},
            )
        except anthropic.APIStatusError as exc:
            # 429 and 5xx are worth retrying later; 4xx (bad request, auth) are not.
            retryable = exc.status_code == 429 or exc.status_code >= 500
            raise LLMError(
                f"Anthropic API returned {exc.status_code} ({exc.type or 'error'})",
                retryable=retryable,
                request_id=exc.request_id,
            ) from exc
        except anthropic.APITimeoutError as exc:  # before APIConnectionError: it is a subclass
            raise LLMError("Anthropic API timed out", retryable=True) from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("Could not reach the Anthropic API", retryable=True) from exc
        return _from_response(response)


def _tool_param(tool: ToolSpec) -> ToolParam:
    return {"name": tool.name, "description": tool.description, "input_schema": tool.input_schema}


def _to_param(message: Message) -> MessageParam:
    match message:
        case UserMessage(text=text):
            return {"role": "user", "content": text}
        case AssistantMessage(provider_state=list() as blocks):
            # Our own earlier reply: replay the raw blocks unchanged (incl. thinking + signature).
            return {"role": "assistant", "content": blocks}
        case AssistantMessage(text=text, tool_calls=calls):
            # Built by hand (tests, or history from another provider): rebuild from text + calls.
            content: list[Any] = [{"type": "text", "text": text}] if text else []
            content += [
                {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                for c in calls
            ]
            return {"role": "assistant", "content": content}
        case ToolResultsMessage(results=results):
            # Every result of one turn goes into one user message; splitting them up teaches the
            # model to stop making parallel calls.
            result_blocks: list[ToolResultBlockParam] = [
                {
                    "type": "tool_result",
                    "tool_use_id": r.call_id,
                    "content": r.content,
                    "is_error": r.is_error,
                }
                for r in results
            ]
            return {"role": "user", "content": result_blocks}
    raise TypeError(f"unknown message type: {type(message).__name__}")


def _from_response(response: AnthropicMessage) -> LLMResponse:
    # Read blocks by type, never by position: a reply can start with one or more thinking blocks.
    text = "".join(b.text for b in response.content if b.type == "text")
    calls = [
        ToolCall(id=b.id, name=b.name, arguments=cast(dict[str, Any], b.input))
        for b in response.content
        if b.type == "tool_use"
    ]
    u = response.usage
    usage = Usage(
        input_tokens=u.input_tokens,
        output_tokens=u.output_tokens,
        cache_read_tokens=u.cache_read_input_tokens or 0,
        cache_write_tokens=u.cache_creation_input_tokens or 0,
    )
    return LLMResponse(
        text=text,
        tool_calls=calls,
        stop_reason=_STOP_REASONS.get(response.stop_reason or "", "other"),
        usage=usage,
        model=response.model,
        message=AssistantMessage(
            text=text, tool_calls=calls, provider_state=list(response.content)
        ),
    )
