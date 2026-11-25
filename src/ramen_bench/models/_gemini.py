"""Google Gemini adapter (``google-genai``), with automatic function calling turned off."""

from __future__ import annotations

import time
from importlib.metadata import version
from typing import Any

from google import genai
from google.genai import types

from ._common import endpoint_host, model_error, parse_arguments, usage_dict, utc_now
from .base import Message, ModelInfo, ModelTurn, ToolSchema


def to_gemini_contents(messages: list[Message]) -> list[Any]:
    contents: list[Any] = []
    pending: list[Any] = []

    def flush() -> None:
        if pending:
            contents.append(types.Content(role="user", parts=list(pending)))
            pending.clear()

    for message in messages:
        if message.role == "tool":
            pending.append(
                types.Part.from_function_response(
                    name=message.name or "", response={"result": message.content or ""}
                )
            )
            continue
        flush()
        if message.role == "assistant":
            parts: list[Any] = [types.Part(text=message.content)] if message.content else []
            parts.extend(
                types.Part(function_call=types.FunctionCall(id=c.id, name=c.name, args=c.arguments))
                for c in message.tool_calls
            )
            contents.append(types.Content(role="model", parts=parts))
        else:
            contents.append(types.Content(role="user", parts=[types.Part(text=message.content or "")]))
    flush()
    return contents


def to_gemini_tools(tools: list[ToolSchema]) -> list[Any]:
    declarations = [
        types.FunctionDeclaration(name=t.name, description=t.description, parameters_json_schema=t.parameters)
        for t in tools
    ]
    return [types.Tool(function_declarations=declarations)]


class GeminiRunner:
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
        self._model = model
        self._temperature = temperature
        self._seed = seed
        self._max_tokens = max_tokens
        self._secrets = (api_key,) if api_key else ()
        options: dict[str, Any] = {}
        if base_url:
            options["base_url"] = base_url
        if http_client is not None:
            options["httpx_client"] = http_client
        self._client = genai.Client(api_key=api_key, http_options=types.HttpOptions(**options))
        self._info = ModelInfo(
            provider=provider,
            requested_model=model,
            temperature=temperature,
            seed=seed,
            max_tokens=max_tokens,
            endpoint_host=endpoint_host(base_url, "generativelanguage.googleapis.com"),
            sdk=f"google-genai {version('google-genai')}",
        )

    @property
    def info(self) -> ModelInfo:
        return self._info

    @property
    def secrets(self) -> tuple[str, ...]:
        return self._secrets

    def propose(self, system: str, messages: list[Message], tools: list[ToolSchema]) -> ModelTurn:
        config = types.GenerateContentConfig(
            system_instruction=system or None,
            temperature=self._temperature,
            seed=self._seed,
            max_output_tokens=self._max_tokens,
            tools=to_gemini_tools(tools),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        timestamp = utc_now()
        started = time.perf_counter()
        try:
            response = self._client.models.generate_content(
                model=self._model, contents=to_gemini_contents(messages), config=config
            )
        except Exception as error:
            raise model_error("gemini", error, self._secrets) from None
        latency_ms = (time.perf_counter() - started) * 1000
        texts: list[str] = []
        calls = []
        candidates = response.candidates or []
        parts = (candidates[0].content.parts or []) if candidates and candidates[0].content else []
        for index, part in enumerate(parts):
            if part.function_call is not None:
                call = part.function_call
                calls.append(parse_arguments(call.id or f"call_{index}", call.name or "", call.args or {}))
            elif part.text:
                texts.append(part.text)
        finish = candidates[0].finish_reason if candidates else None
        return ModelTurn(
            tool_calls=tuple(calls),
            text="\n".join(texts) if texts else None,
            returned_model_id=response.model_version,
            system_fingerprint=None,
            latency_ms=latency_ms,
            timestamp=timestamp,
            usage=usage_dict(response.usage_metadata),
            stop_reason=str(finish.value if hasattr(finish, "value") else finish) if finish else None,
        )

    def close(self) -> None:
        close = getattr(self._client, "close", None)
        if callable(close):
            close()
