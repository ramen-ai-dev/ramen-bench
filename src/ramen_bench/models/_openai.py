"""OpenAI Chat Completions adapter, also used for OpenAI-compatible open-weight endpoints."""

from __future__ import annotations

import json
import time
from importlib.metadata import version
from typing import Any

import openai

from ._common import endpoint_host, model_error, parse_arguments, usage_dict, utc_now
from .base import Message, ModelInfo, ModelTurn, ToolSchema


def to_openai_messages(system: str, messages: list[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"role": "system", "content": system}] if system else []
    for message in messages:
        if message.role == "tool":
            out.append(
                {"role": "tool", "tool_call_id": message.tool_call_id, "content": message.content or ""}
            )
        elif message.role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": message.content}
            if message.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                    }
                    for call in message.tool_calls
                ]
            out.append(entry)
        else:
            out.append({"role": "user", "content": message.content or ""})
    return out


def to_openai_tools(tools: list[ToolSchema]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
        }
        for t in tools
    ]


class OpenAIRunner:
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
        self._provider = provider
        self._model = model
        self._temperature = temperature
        self._seed = seed
        self._max_tokens = max_tokens
        self._secrets = (api_key,) if api_key else ()
        # A local open-weight endpoint may need no key; the SDK still requires a value.
        self._client = openai.OpenAI(
            api_key=api_key or "unused",
            base_url=base_url,
            http_client=http_client,
            max_retries=0,
        )
        self._info = ModelInfo(
            provider=provider,
            requested_model=model,
            temperature=temperature,
            seed=seed,
            max_tokens=max_tokens,
            endpoint_host=endpoint_host(base_url, "api.openai.com"),
            sdk=f"openai {version('openai')}",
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
            "messages": to_openai_messages(system, messages),
            "tools": to_openai_tools(tools),
        }
        if self._provider == "openai":
            request["max_completion_tokens"] = self._max_tokens
        else:
            request["max_tokens"] = self._max_tokens
        if self._temperature is not None:
            request["temperature"] = self._temperature
        if self._seed is not None:
            request["seed"] = self._seed
        timestamp = utc_now()
        started = time.perf_counter()
        create: Any = self._client.chat.completions.create
        try:
            response = create(**request)
        except Exception as error:
            raise model_error(self._provider, error, self._secrets) from None
        latency_ms = (time.perf_counter() - started) * 1000
        choice = response.choices[0]
        calls = tuple(
            parse_arguments(call.id, call.function.name, call.function.arguments)
            for call in (choice.message.tool_calls or [])
        )
        return ModelTurn(
            tool_calls=calls,
            text=choice.message.content,
            returned_model_id=getattr(response, "model", None),
            system_fingerprint=getattr(response, "system_fingerprint", None),
            latency_ms=latency_ms,
            timestamp=timestamp,
            usage=usage_dict(getattr(response, "usage", None)),
            stop_reason=choice.finish_reason,
        )

    def close(self) -> None:
        self._client.close()
