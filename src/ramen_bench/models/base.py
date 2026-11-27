"""Provider-neutral model runner contract for comparison mode."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

Role = Literal["user", "assistant", "tool"]


class ModelError(RuntimeError):
    """The model call failed or the provider SDK is unavailable. The message carries no credentials."""


@dataclass(frozen=True)
class ToolSchema:
    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    parse_error: str | None = None
    """Set when the provider returned no object or arguments that are not a JSON object."""
    arguments_raw: str | None = field(default=None, compare=False)
    """How the provider sent arguments: ``missing``, ``empty_object``, ``json_object`` or ``malformed``."""


@dataclass(frozen=True)
class Message:
    role: Role
    content: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None


@dataclass(frozen=True)
class ModelInfo:
    """What was requested, for reproducibility. ``None`` means the value was not sent."""

    provider: str
    requested_model: str
    temperature: float | None
    seed: int | None
    max_tokens: int
    endpoint_host: str | None = None
    sdk: str | None = None
    notes: tuple[str, ...] = ()

    def to_record(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "requested_model": self.requested_model,
            "temperature": self.temperature,
            "seed": self.seed,
            "max_tokens": self.max_tokens,
            "endpoint_host": self.endpoint_host,
            "sdk": self.sdk,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class ModelTurn:
    """One model response. ``returned_model_id`` is the exact id the provider reported."""

    tool_calls: tuple[ToolCall, ...]
    text: str | None
    returned_model_id: str | None
    system_fingerprint: str | None
    latency_ms: float
    timestamp: str
    usage: dict[str, Any] = field(default_factory=dict)
    stop_reason: str | None = None


class ModelRunner(Protocol):
    """One model under test. Implementations must not retry silently or alter tool schemas."""

    @property
    def info(self) -> ModelInfo: ...

    @property
    def secrets(self) -> tuple[str, ...]: ...

    def propose(self, system: str, messages: list[Message], tools: list[ToolSchema]) -> ModelTurn: ...

    def close(self) -> None: ...
