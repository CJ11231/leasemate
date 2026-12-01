"""A scripted stand-in for a real LLM. Used by every test and by CI: no network, no cost."""

import itertools
from dataclasses import dataclass
from typing import Any

from app.llm.base import (
    AssistantMessage,
    LLMResponse,
    Message,
    StopReason,
    ToolCall,
    ToolSpec,
    Usage,
)

_ids = itertools.count(1)
DEFAULT_USAGE = Usage(100, 20)  # frozen, so sharing one instance is safe


@dataclass(frozen=True)
class RecordedCall:
    """What the agent sent on one call, so tests can assert on it."""

    system: str
    messages: list[Message]
    tools: list[ToolSpec]
    allow_tools: bool
    timeout_s: float


class FakeLLM:
    """Returns the scripted responses in order and records every call it receives."""

    def __init__(self, *script: LLMResponse) -> None:
        self._script = list(script)
        self.calls: list[RecordedCall] = []

    def chat(
        self,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec],
        *,
        allow_tools: bool = True,
        timeout_s: float,
    ) -> LLMResponse:
        # Copy the list: the agent keeps appending to it after this call.
        self.calls.append(RecordedCall(system, list(messages), tools, allow_tools, timeout_s))
        if len(self.calls) > len(self._script):
            raise AssertionError(f"FakeLLM script exhausted after {len(self._script)} responses")
        return self._script[len(self.calls) - 1]

    # --- builders for scripted responses ---

    @staticmethod
    def answer(
        text: str,
        usage: Usage = DEFAULT_USAGE,
        stop_reason: StopReason = "end",
    ) -> LLMResponse:
        return LLMResponse(
            text=text,
            tool_calls=[],
            stop_reason=stop_reason,
            usage=usage,
            model="fake",
            message=AssistantMessage(text=text),
        )

    @staticmethod
    def calls_tools(
        *calls: tuple[str, dict[str, Any]], usage: Usage = DEFAULT_USAGE, text: str = ""
    ) -> LLMResponse:
        """A tool-calling turn. `text` is what a real model often writes before the calls."""
        tool_calls = [ToolCall(id=f"call_{next(_ids)}", name=n, arguments=a) for n, a in calls]
        return LLMResponse(
            text=text,
            tool_calls=tool_calls,
            stop_reason="tool_use",
            usage=usage,
            model="fake",
            message=AssistantMessage(text=text, tool_calls=tool_calls),
        )
