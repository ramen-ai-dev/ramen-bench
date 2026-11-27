"""Helpers shared by the provider adapters."""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import urlsplit

from .._time import utc_now
from ..scrub import scrub
from .base import ModelError, ToolCall

__all__ = ["endpoint_host", "model_error", "parse_arguments", "usage_dict", "utc_now"]


def endpoint_host(base_url: str | None, default: str) -> str:
    return urlsplit(base_url).netloc if base_url else default


def model_error(provider: str, error: BaseException, secrets: tuple[str, ...]) -> ModelError:
    return ModelError(scrub(f"{provider} request failed: {type(error).__name__}: {error}", secrets))


def parse_arguments(call_id: str, name: str, raw: Any) -> ToolCall:
    """Return a :class:`ToolCall`, recording how the provider sent the arguments.

    ``None`` or ``""`` is treated as missing (a ``parse_error``), never silently
    mapped to ``{}``. An actual empty object is distinct and valid.
    """
    if isinstance(raw, dict):
        return ToolCall(
            id=call_id,
            name=name,
            arguments=dict(raw),
            arguments_raw="empty_object" if not raw else "json_object",
        )
    if raw is None or raw == "":
        return ToolCall(
            id=call_id,
            name=name,
            arguments={},
            parse_error="arguments were missing",
            arguments_raw="missing",
        )
    try:
        value = json.loads(raw) if isinstance(raw, str) else None
    except ValueError:
        value = None
    if isinstance(value, dict):
        return ToolCall(
            id=call_id,
            name=name,
            arguments=value,
            arguments_raw="empty_object" if not value else "json_object",
        )
    return ToolCall(
        id=call_id,
        name=name,
        arguments={},
        parse_error="arguments were not a JSON object",
        arguments_raw="malformed",
    )


def usage_dict(usage: Any) -> dict[str, Any]:
    if usage is None:
        return {}
    dump = getattr(usage, "model_dump", None)
    if callable(dump):
        data = dump(exclude_none=True)
        return {k: v for k, v in data.items() if isinstance(v, (int, float, str))}
    return {}
