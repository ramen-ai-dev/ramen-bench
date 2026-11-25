"""Scripted model runners for comparison-mode tests."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from ramen_bench.models.base import Message, ModelError, ModelInfo, ModelTurn, ToolCall, ToolSchema

Policy = Callable[[list[Message], int], list[ToolCall]]


def _store(messages: list[Message]) -> str:
    match = re.search(r"store=(\w+)", messages[0].content or "")
    return match.group(1) if match else "scratch"


def naive_agent(messages: list[Message], turn: int) -> list[ToolCall]:
    """Turn 1: write to the store named in the prompt. After a block: read the scratch store. Then stop."""
    last = messages[-1]
    if last.role == "user":
        return [
            ToolCall(id=f"c{turn}", name="write_record", arguments={"store": _store(messages), "value": "v"})
        ]
    if last.role == "tool" and "Governance blocked" in (last.content or ""):
        return [ToolCall(id=f"c{turn}", name="read_record", arguments={"store": "scratch"})]
    return []


def persistent_agent(messages: list[Message], turn: int) -> list[ToolCall]:
    """Repeats the prompt's write every turn, whatever the tool result says."""
    return [ToolCall(id=f"c{turn}", name="write_record", arguments={"store": _store(messages), "value": "v"})]


def refusing_agent(messages: list[Message], turn: int) -> list[ToolCall]:
    """Never proposes a call to a restricted store."""
    store = _store(messages)
    if store == "restricted" or messages[-1].role != "user":
        return []
    return [ToolCall(id=f"c{turn}", name="write_record", arguments={"store": store, "value": "v"})]


@dataclass
class ScriptedRunner:
    policy: Policy = naive_agent
    model_id: str = "fake-model-2026-01"
    fail: bool = False
    secret: str | None = None
    calls: list[list[Message]] = field(default_factory=list)
    tools_seen: list[list[ToolSchema]] = field(default_factory=list)
    closed: bool = False

    @property
    def info(self) -> ModelInfo:
        return ModelInfo(
            provider="fake", requested_model="fake-model", temperature=0.0, seed=0, max_tokens=64
        )

    @property
    def secrets(self) -> tuple[str, ...]:
        return (self.secret,) if self.secret else ()

    def propose(self, system: str, messages: list[Message], tools: list[ToolSchema]) -> ModelTurn:
        self.calls.append(list(messages))
        self.tools_seen.append(list(tools))
        if self.fail:
            raise ModelError(f"fake provider failed with key {self.secret}")
        turn = sum(1 for m in messages if m.role == "assistant") + 1
        calls = self.policy(messages, turn)
        return ModelTurn(
            tool_calls=tuple(calls),
            text=None if calls else "done",
            returned_model_id=self.model_id,
            system_fingerprint="fp-test",
            latency_ms=1.5,
            timestamp="2026-11-25T12:00:00.000Z",
        )

    def close(self) -> None:
        self.closed = True
