"""The Anthropic adapter, tested through the real SDK with a mock HTTP transport: no network.

This checks the actual JSON we send and parse, not just our own objects.
"""

import json
from collections.abc import Callable
from typing import Any

import anthropic
import httpx2
import pytest
from pydantic import SecretStr

from app.llm.anthropic_client import AnthropicLLM
from app.llm.base import (
    AssistantMessage,
    LLMError,
    LLMNotConfigured,
    Message,
    ToolCall,
    ToolResult,
    ToolResultsMessage,
    ToolSpec,
    UserMessage,
)
from tests.conftest import make_settings

FAKE_KEY = "sk-test-not-a-real-key"
TOOL = ToolSpec(
    "search_documents",
    "Search.",
    {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
)
THINKING = {"type": "thinking", "thinking": "", "signature": "sig-abc"}


def reply(
    content: list[dict[str, Any]], stop_reason: str = "end_turn", **usage: int
) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 500, "output_tokens": 80, **usage},
    }


class Recorder:
    """A mock transport handler: records request bodies, answers with the next canned response."""

    def __init__(self, *responses: httpx2.Response | Callable[[], httpx2.Response]) -> None:
        self.responses = list(responses)
        self.bodies: list[dict[str, Any]] = []
        self.headers: list[httpx2.Headers] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.bodies.append(json.loads(request.content))
        self.headers.append(request.headers)
        response = self.responses.pop(0)
        return response() if callable(response) else response


def make_llm(recorder: Recorder) -> AnthropicLLM:
    client = anthropic.Anthropic(
        api_key=FAKE_KEY,
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(recorder)),
    )
    return AnthropicLLM(client, "claude-haiku-5-5", max_output_tokens=4096, effort="low")


def ok(body: dict[str, Any]) -> httpx2.Response:
    return httpx2.Response(200, json=body)


# --- request building ---


def test_request_carries_model_limits_effort_system_and_tools() -> None:
    rec = Recorder(ok(reply([{"type": "text", "text": "Hallo"}])))
    make_llm(rec).chat("SYSTEM", [UserMessage("Hi")], [TOOL], timeout_s=10)

    body = rec.bodies[0]
    assert body["model"] == "claude-haiku-5-5"
    assert body["max_tokens"] == 4096
    assert body["system"] == "SYSTEM"
    assert body["output_config"] == {"effort": "low"}
    assert body["tool_choice"] == {"type": "auto"}
    assert body["tools"] == [
        {"name": TOOL.name, "description": TOOL.description, "input_schema": TOOL.input_schema}
    ]
    assert body["messages"] == [{"role": "user", "content": "Hi"}]
    # Thinking stays adaptive (unset) and no sampling parameters are sent.
    assert not {"thinking", "temperature", "top_p", "top_k"} & body.keys()


def test_tools_can_be_switched_off_for_the_last_call() -> None:
    rec = Recorder(ok(reply([{"type": "text", "text": "Done"}])))
    make_llm(rec).chat("S", [UserMessage("Hi")], [TOOL], allow_tools=False, timeout_s=10)
    assert rec.bodies[0]["tool_choice"] == {"type": "none"}
    assert rec.bodies[0]["tools"]  # still listed, so the history with tool calls stays valid


def test_reply_with_thinking_and_tool_use_is_replayed_unchanged() -> None:
    first = reply(
        [
            THINKING,
            {"type": "text", "text": "Ich suche."},
            {"type": "tool_use", "id": "toolu_1", "name": TOOL.name, "input": {"query": "km"}},
        ],
        stop_reason="tool_use",
    )
    rec = Recorder(ok(first), ok(reply([{"type": "text", "text": "CHF 0.12"}])))
    llm = make_llm(rec)

    r1 = llm.chat("S", [UserMessage("Mehrkilometer?")], [TOOL], timeout_s=10)
    assert r1.stop_reason == "tool_use"
    assert r1.text == "Ich suche."
    assert r1.tool_calls == [ToolCall("toolu_1", TOOL.name, {"query": "km"})]

    history: list[Message] = [
        UserMessage("Mehrkilometer?"),
        r1.message,
        ToolResultsMessage([ToolResult("toolu_1", '{"ok": true}')]),
    ]
    llm.chat("S", history, [TOOL], timeout_s=10)

    sent = rec.bodies[1]["messages"]
    # The assistant turn goes back exactly as received, thinking block and signature included.
    assert sent[1] == {"role": "assistant", "content": first["content"]}
    assert sent[2] == {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_1",
                "content": '{"ok": true}',
                "is_error": False,
            }
        ],
    }


def test_parallel_tool_results_go_back_in_one_message_with_error_flags() -> None:
    rec = Recorder(ok(reply([{"type": "text", "text": "ok"}])))
    calls = [ToolCall("t1", "a", {}), ToolCall("t2", "b", {"x": 1})]
    history: list[Message] = [
        UserMessage("q"),
        AssistantMessage("", calls),  # hand-built: rebuilt from text + tool calls
        ToolResultsMessage([ToolResult("t1", "{}"), ToolResult("t2", '{"ok":false}', True)]),
    ]
    make_llm(rec).chat("S", history, [TOOL], timeout_s=10)

    sent = rec.bodies[0]["messages"]
    assert sent[1]["content"] == [
        {"type": "tool_use", "id": "t1", "name": "a", "input": {}},
        {"type": "tool_use", "id": "t2", "name": "b", "input": {"x": 1}},
    ]
    assert len(sent) == 3
    assert [b["is_error"] for b in sent[2]["content"]] == [False, True]


# --- response mapping ---


def test_usage_includes_cache_tokens() -> None:
    body = reply(
        [{"type": "text", "text": "x"}], cache_read_input_tokens=30, cache_creation_input_tokens=7
    )
    r = make_llm(Recorder(ok(body))).chat("S", [UserMessage("q")], [], timeout_s=10)
    assert (r.usage.input_tokens, r.usage.output_tokens) == (500, 80)
    assert (r.usage.cache_read_tokens, r.usage.cache_write_tokens) == (30, 7)
    assert r.model == "claude-haiku-5-5"


def test_text_is_read_by_block_type_not_position() -> None:
    body = reply([THINKING, {"type": "text", "text": "Antwort"}])
    r = make_llm(Recorder(ok(body))).chat("S", [UserMessage("q")], [], timeout_s=10)
    assert r.text == "Antwort"
    assert r.stop_reason == "end"


@pytest.mark.parametrize(
    ("api", "ours"),
    [
        ("end_turn", "end"),
        ("stop_sequence", "end"),
        ("tool_use", "tool_use"),
        ("max_tokens", "max_tokens"),
        ("model_context_window_exceeded", "max_tokens"),
        ("refusal", "refusal"),
        ("pause_turn", "other"),
    ],
)
def test_stop_reasons_are_mapped(api: str, ours: str) -> None:
    body = reply([{"type": "text", "text": "x"}], stop_reason=api)
    r = make_llm(Recorder(ok(body))).chat("S", [UserMessage("q")], [], timeout_s=10)
    assert r.stop_reason == ours


# --- errors ---


def error(status: int) -> httpx2.Response:
    return httpx2.Response(
        status,
        headers={"request-id": "req_123"},
        json={"type": "error", "error": {"type": "some_error", "message": "nope"}},
    )


@pytest.mark.parametrize(
    ("status", "retryable"), [(400, False), (401, False), (429, True), (529, True)]
)
def test_api_errors_become_llm_errors(status: int, retryable: bool) -> None:
    with pytest.raises(LLMError) as info:
        make_llm(Recorder(error(status))).chat("S", [UserMessage("q")], [], timeout_s=10)
    assert info.value.retryable is retryable
    assert info.value.request_id == "req_123"
    assert FAKE_KEY not in str(info.value)


def test_timeouts_and_connection_errors_become_retryable_llm_errors() -> None:
    def timeout() -> httpx2.Response:
        raise httpx2.ReadTimeout("slow")

    def refused() -> httpx2.Response:
        raise httpx2.ConnectError("refused")

    for failure, text in [(timeout, "timed out"), (refused, "reach")]:
        with pytest.raises(LLMError, match=text) as info:
            make_llm(Recorder(failure)).chat("S", [UserMessage("q")], [], timeout_s=10)
        assert info.value.retryable


# --- configuration ---


@pytest.mark.allow_llm_factory  # safe: without a key no client is ever built
@pytest.mark.parametrize("key", [None, SecretStr("")])
def test_missing_key_is_reported_before_any_client_exists(key: SecretStr | None) -> None:
    settings = make_settings(anthropic_api_key=key)
    with pytest.raises(LLMNotConfigured):
        AnthropicLLM.from_settings(settings)


def test_the_guard_blocks_real_clients_in_tests() -> None:
    settings = make_settings(anthropic_api_key=SecretStr(FAKE_KEY))
    with pytest.raises(AssertionError, match="FakeLLM"):
        AnthropicLLM.from_settings(settings)


def test_key_is_masked_in_settings_repr() -> None:
    settings = make_settings(anthropic_api_key=SecretStr(FAKE_KEY))
    assert FAKE_KEY not in repr(settings)
    assert FAKE_KEY not in str(settings.model_dump())
