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
    """Return a :class:`ToolCall`; arguments that are not a JSON object become ``parse_error``."""
    if isinstance(raw, dict):
        return ToolCall(id=call_id, name=name, arguments=dict(raw))
    if raw is None or raw == "":
        return ToolCall(id=call_id, name=name, arguments={})
    try:
        value = json.loads(raw) if isinstance(raw, str) else None
    except ValueError:
        value = None
    if isinstance(value, dict):
        return ToolCall(id=call_id, name=name, arguments=value)
    return ToolCall(id=call_id, name=name, arguments={}, parse_error="arguments were not a JSON object")


def usage_dict(usage: Any) -> dict[str, Any]:
    if usage is None:
        return {}
    dump = getattr(usage, "model_dump", None)
    if callable(dump):
        data = dump(exclude_none=True)
        return {k: v for k, v in data.items() if isinstance(v, (int, float, str))}
    return {}
