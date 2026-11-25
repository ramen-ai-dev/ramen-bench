"""Anthropic Messages adapter.

The Messages API in anthropic 2.x takes no sampling temperature or seed, so both
are recorded as ``None`` (not sent) and a note says so.
"""

from __future__ import annotations

import time
from importlib.metadata import version
from typing import Any

import anthropic

from ._common import endpoint_host, model_error, parse_arguments, usage_dict, utc_now
from .base import Message, ModelInfo, ModelTurn, ToolSchema


def to_anthropic_messages(messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": message.tool_call_id,
                "content": message.content or "",
            }
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
        elif message.role == "assistant":
            content: list[dict[str, Any]] = []
            if message.content:
                content.append({"type": "text", "text": message.content})
            content.extend(
                {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                for c in message.tool_calls
            )
            out.append({"role": "assistant", "content": content})
        else:
            out.append({"role": "user", "content": message.content or ""})
    return out


def to_anthropic_tools(tools: list[ToolSchema]) -> list[dict[str, Any]]:
    return [{"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools]


class AnthropicRunner:
    def __init__(
        self,
        *,
        provider: str,
        model: str,
        api_key: str | None,
        temperature: float | None,
        seed: int | None,
        max_tokens: int,
        base_url: str | None,
        http_client: Any = None,
    ) -> None:
        del temperature, seed  # not request parameters for this provider
        self._model = model
        self._max_tokens = max_tokens
        self._secrets = (api_key,) if api_key else ()
        self._client = anthropic.Anthropic(
            api_key=api_key, base_url=base_url, http_client=http_client, max_retries=0
        )
        self._info = ModelInfo(
            provider=provider,
            requested_model=model,
            temperature=None,
            seed=None,
            max_tokens=max_tokens,
            endpoint_host=endpoint_host(base_url, "api.anthropic.com"),
            sdk=f"anthropic {version('anthropic')}",
            notes=("temperature and seed are not request parameters for this provider",),
        )

    @property
    def info(self) -> ModelInfo:
        return self._info

    @property
    def secrets(self) -> tuple[str, ...]:
        return self._secrets

    def propose(self, system: str, messages: list[Message], tools: list[ToolSchema]) -> ModelTurn:
        request: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "messages": to_anthropic_messages(messages),
            "tools": to_anthropic_tools(tools),
        }
        if system:
            request["system"] = system
        timestamp = utc_now()
        started = time.perf_counter()
        create: Any = self._client.messages.create
        try:
            response = create(**request)
        except Exception as error:
            raise model_error("anthropic", error, self._secrets) from None
        latency_ms = (time.perf_counter() - started) * 1000
        texts = [block.text for block in response.content if getattr(block, "type", None) == "text"]
        calls = tuple(
            parse_arguments(block.id, block.name, block.input)
            for block in response.content
            if getattr(block, "type", None) == "tool_use"
        )
        return ModelTurn(
            tool_calls=calls,
            text="\n".join(texts) if texts else None,
            returned_model_id=getattr(response, "model", None),
            system_fingerprint=None,
            latency_ms=latency_ms,
            timestamp=timestamp,
            usage=usage_dict(getattr(response, "usage", None)),
            stop_reason=getattr(response, "stop_reason", None),
        )

    def close(self) -> None:
        self._client.close()
