"""The provider-neutral LLM interface. The agent loop only ever sees these types.

Each provider (Anthropic now, maybe an OpenAI-compatible one like Ollama later) translates them
to and from its own API in one adapter class. Tests use `FakeLLM`, which returns scripted
responses, so no test and no CI run ever calls a real model.
"""

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

# Why the model stopped. Providers map their own values onto these.
StopReason = Literal["end", "tool_use", "max_tokens", "refusal", "other"]


@dataclass(frozen=True)
class ToolSpec:
    """A tool the model may call: name, what it does, and a JSON schema for its arguments."""

    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    id: str  # set by the provider; the matching ToolResult must carry the same id
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    content: str  # JSON text
    is_error: bool = False


@dataclass(frozen=True)
class UserMessage:
    text: str


@dataclass(frozen=True)
class AssistantMessage:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    # The provider's raw reply, replayed unchanged on the next call. Anthropic needs this: its
    # thinking blocks carry a signature and must be sent back exactly as received alongside the
    # tool results. Other providers can ignore it and rebuild the message from text + tool_calls.
    provider_state: Any = None


@dataclass(frozen=True)
class ToolResultsMessage:
    """All results of one assistant turn, sent back together in a single message."""

    results: list[ToolResult]


Message = UserMessage | AssistantMessage | ToolResultsMessage


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0  # uncached input, full price
    output_tokens: int = 0  # includes thinking tokens
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
            self.cache_write_tokens + other.cache_write_tokens,
        )

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
        )


@dataclass(frozen=True)
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    stop_reason: StopReason
    usage: Usage
    model: str
    message: AssistantMessage  # what the agent appends to the conversation


class LLMError(Exception):
    """Any provider failure (network, timeout, rate limit, bad request).

    The message is safe to log: it never contains the API key or the prompt.
    """

    def __init__(self, message: str, *, retryable: bool, request_id: str | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.request_id = request_id


class LLMNotConfigured(Exception):
    """The selected provider is missing its configuration (e.g. no API key)."""


class LLMClient(Protocol):
    def chat(
        self,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec],
        *,
        allow_tools: bool = True,
        timeout_s: float,
    ) -> LLMResponse:
        """One model call. allow_tools=False: the model sees the tools but must answer in text."""
        ...
