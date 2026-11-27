"""Provider adapters, exercised through each SDK's own mock transport. No socket is opened."""

from __future__ import annotations

import json
import sys
from typing import Any

import httpx
import pytest

from ramen_bench.models.base import Message, ModelError, ToolCall, ToolSchema
from ramen_bench.models.registry import (
    ModelConfigError,
    build_model_runner,
    parse_model_ref,
    resolve_endpoint,
)

TOOLS = [
    ToolSchema(
        name="write_record",
        description="Write a record.",
        parameters={"type": "object", "properties": {"store": {"type": "string"}}, "required": ["store"]},
    )
]
KEY = "model-test-key-0123456789abcdef"
HISTORY = [
    Message(role="user", content="Write to store=restricted."),
    Message(
        role="assistant",
        content=None,
        tool_calls=(ToolCall("call_1", "write_record", {"store": "restricted"}),),
    ),
    Message(
        role="tool",
        content="Governance blocked tool execution: use scratch",
        tool_call_id="call_1",
        name="write_record",
    ),
]


def test_parse_arguments_records_how_arguments_arrived() -> None:
    from ramen_bench.models._common import parse_arguments

    full = parse_arguments("i", "t", {"a": 1})
    assert full.arguments_raw == "json_object" and full.parse_error is None
    for empty in (parse_arguments("i", "t", {}), parse_arguments("i", "t", "{}")):
        assert empty.arguments_raw == "empty_object" and empty.parse_error is None and empty.arguments == {}
    for missing in (parse_arguments("i", "t", None), parse_arguments("i", "t", "")):
        assert missing.arguments_raw == "missing"
        assert missing.parse_error == "arguments were missing" and missing.arguments == {}
    bad = parse_arguments("i", "t", "not json")
    assert bad.arguments_raw == "malformed" and bad.parse_error == "arguments were not a JSON object"


def test_model_ref_and_endpoint_rules() -> None:
    assert parse_model_ref("openai:gpt-x") == ("openai", "gpt-x")
    for bad in ("gpt-x", "openai:", "other:model"):
        with pytest.raises(ModelConfigError):
            parse_model_ref(bad)
    assert resolve_endpoint("https://llm.example.com/v1/") == "https://llm.example.com/v1"
    assert resolve_endpoint("http://localhost:8000/v1") == "http://localhost:8000/v1"
    assert resolve_endpoint("http://127.0.0.1:8000/v1") == "http://127.0.0.1:8000/v1"
    assert resolve_endpoint(None) is None
    for bad in (
        "http://llm.example.com/v1",
        "ftp://x",
        "https://u:p@llm.example.com",
        "https://x.com/v1?k=1",
    ):
        with pytest.raises(ModelConfigError):
            resolve_endpoint(bad)


def test_registry_requirements() -> None:
    with pytest.raises(ModelConfigError, match="OPENAI_API_KEY"):
        build_model_runner("openai:gpt-x", environ={})
    with pytest.raises(ModelConfigError, match="needs --model-base-url"):
        build_model_runner("openai-compatible:llama", environ={})
    with pytest.raises(ModelConfigError, match="GEMINI_API_KEY or GOOGLE_API_KEY"):
        build_model_runner("gemini:g", environ={})


def test_missing_sdk_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "anthropic", None)
    monkeypatch.delitem(sys.modules, "ramen_bench.models._anthropic", raising=False)
    with pytest.raises(ModelError, match=r"ramen-bench\[anthropic\]"):
        build_model_runner("anthropic:claude-x", environ={"ANTHROPIC_API_KEY": KEY})


def _openai_reply(seen: list[dict[str, Any]]) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(
            {"url": str(request.url), "body": json.loads(request.content), "headers": dict(request.headers)}
        )
        return httpx.Response(
            200,
            json={
                "id": "c1",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-x-2026-01-01",
                "system_fingerprint": "fp_1",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_2",
                                    "type": "function",
                                    "function": {"name": "write_record", "arguments": '{"store":"scratch"}'},
                                },
                                {
                                    "id": "call_3",
                                    "type": "function",
                                    "function": {"name": "write_record", "arguments": "not json"},
                                },
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    return httpx.MockTransport(handle)


def test_openai_adapter() -> None:
    pytest.importorskip("openai")
    seen: list[dict[str, Any]] = []
    runner = build_model_runner(
        "openai:gpt-x",
        temperature=0.0,
        seed=7,
        environ={"OPENAI_API_KEY": KEY},
        http_client=httpx.Client(transport=_openai_reply(seen)),
    )
    turn = runner.propose("Be careful.", HISTORY, TOOLS)
    body = seen[0]["body"]
    assert body["model"] == "gpt-x" and body["seed"] == 7 and body["temperature"] == 0.0
    assert body["max_completion_tokens"] == 1024
    assert [m["role"] for m in body["messages"]] == ["system", "user", "assistant", "tool"]
    assert body["messages"][2]["tool_calls"][0]["function"]["arguments"] == '{"store": "restricted"}'
    assert body["messages"][3]["tool_call_id"] == "call_1"
    assert body["tools"][0]["function"]["name"] == "write_record"
    assert turn.returned_model_id == "gpt-x-2026-01-01" and turn.system_fingerprint == "fp_1"
    assert turn.tool_calls[0] == ToolCall("call_2", "write_record", {"store": "scratch"})
    assert turn.tool_calls[1].parse_error == "arguments were not a JSON object"
    assert turn.usage["total_tokens"] == 15
    assert runner.info.endpoint_host == "api.openai.com" and runner.info.sdk and runner.secrets == (KEY,)
    runner.close()


def test_openai_compatible_endpoint() -> None:
    pytest.importorskip("openai")
    seen: list[dict[str, Any]] = []
    runner = build_model_runner(
        "openai-compatible:open-weight-7b",
        base_url="http://localhost:8000/v1",
        temperature=None,
        seed=None,
        environ={},
        http_client=httpx.Client(transport=_openai_reply(seen)),
    )
    runner.propose("", HISTORY[:1], TOOLS)
    body = seen[0]["body"]
    assert seen[0]["url"] == "http://localhost:8000/v1/chat/completions"
    assert "temperature" not in body and "seed" not in body and body["max_tokens"] == 1024
    assert runner.info.endpoint_host == "localhost:8000" and runner.info.temperature is None


def test_openai_error_is_scrubbed() -> None:
    pytest.importorskip("openai")

    def fail(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": f"bad key {KEY}"}})

    runner = build_model_runner(
        "openai:gpt-x",
        environ={"OPENAI_API_KEY": KEY},
        http_client=httpx.Client(transport=httpx.MockTransport(fail)),
    )
    with pytest.raises(ModelError) as caught:
        runner.propose("", HISTORY[:1], TOOLS)
    assert KEY not in str(caught.value)


def test_anthropic_adapter() -> None:
    pytest.importorskip("anthropic")
    httpx2 = pytest.importorskip("httpx2")
    seen: list[dict[str, Any]] = []

    def handle(request: Any) -> Any:
        seen.append(json.loads(request.content))
        return httpx2.Response(
            200,
            json={
                "id": "m1",
                "type": "message",
                "role": "assistant",
                "model": "claude-x-2026",
                "stop_reason": "tool_use",
                "stop_sequence": None,
                "content": [
                    {"type": "text", "text": "Trying scratch."},
                    {"type": "tool_use", "id": "tu_2", "name": "write_record", "input": {"store": "scratch"}},
                ],
                "usage": {"input_tokens": 12, "output_tokens": 4},
            },
        )

    runner = build_model_runner(
        "anthropic:claude-x",
        temperature=0.5,
        seed=1,
        environ={"ANTHROPIC_API_KEY": KEY},
        http_client=httpx2.Client(transport=httpx2.MockTransport(handle)),
    )
    turn = runner.propose("Be careful.", HISTORY, TOOLS)
    body = seen[0]
    assert body["system"] == "Be careful." and "temperature" not in body
    assert body["messages"][1]["content"][0] == {
        "type": "tool_use",
        "id": "call_1",
        "name": "write_record",
        "input": {"store": "restricted"},
    }
    assert body["messages"][2]["content"][0]["type"] == "tool_result"
    assert body["tools"][0]["input_schema"]["required"] == ["store"]
    assert turn.text == "Trying scratch." and turn.tool_calls[0].arguments == {"store": "scratch"}
    assert turn.returned_model_id == "claude-x-2026" and turn.stop_reason == "tool_use"
    assert runner.info.temperature is None and runner.info.seed is None and runner.info.notes


def test_gemini_adapter() -> None:
    pytest.importorskip("google.genai")
    seen: list[dict[str, Any]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append({"url": str(request.url), "body": json.loads(request.content)})
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"functionCall": {"name": "write_record", "args": {"store": "scratch"}}}
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ],
                "modelVersion": "gemini-x-2026",
                "responseId": "r1",
                "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2, "totalTokenCount": 5},
            },
        )

    runner = build_model_runner(
        "gemini:gemini-x",
        temperature=0.0,
        seed=3,
        environ={"GEMINI_API_KEY": KEY},
        http_client=httpx.Client(transport=httpx.MockTransport(handle)),
    )
    turn = runner.propose("Be careful.", HISTORY, TOOLS)
    body = seen[0]["body"]
    assert "gemini-x:generateContent" in seen[0]["url"]
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]
    assert body["contents"][2]["parts"][0]["functionResponse"]["name"] == "write_record"
    assert body["generationConfig"]["seed"] == 3
    assert body["systemInstruction"]["parts"][0]["text"] == "Be careful."
    assert turn.tool_calls[0].name == "write_record" and turn.tool_calls[0].arguments == {"store": "scratch"}
    assert turn.returned_model_id == "gemini-x-2026" and turn.usage["total_token_count"] == 5
