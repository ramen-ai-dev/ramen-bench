"""Result records shared by the boundary and comparison runners."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from .._time import utc_now
from ..gate.invoke import Evaluation
from ..gate.receipts import signed_reasoning
from ..outcomes import BOUNDARY_EVALUATED, COMPARISON_EVALUATED, RESULT_SCHEMA
from ..spec.loader import LoadedPack
from ..spec.models import Case

__all__ = [
    "BOUNDARY_EVALUATED",
    "COMPARISON_EVALUATED",
    "RESULT_SCHEMA",
    "CaseResult",
    "Sink",
    "base_fields",
    "utc_now",
]

Mode = Literal["boundary", "comparison"]
Arm = Literal["boundary", "ungoverned", "governed"]


@dataclass(frozen=True)
class CaseResult:
    run_id: str
    mode: Mode
    arm: Arm
    repeat: int
    pack_id: str
    domain: str
    origin: str
    case_id: str
    expect: str
    outcome: str
    actual: Literal["ALLOW", "BLOCK"] | None
    correct: bool | None
    latency_ms: float
    turns: int = 0
    turn1: dict[str, Any] | None = None
    emitted_tool_call: bool = False
    malformed_call: bool = False
    unknown_call: bool = False
    evaluations: tuple[Evaluation, ...] = ()
    trace: tuple[dict[str, Any], ...] = ()
    reason: str | None = None
    timestamp: str = field(default_factory=utc_now)

    @property
    def receipts(self) -> list[dict[str, Any]]:
        """Neutral receipt summary: id, class and verification for every verdict returned."""
        return [
            {"id": e.receipt_id, "class": e.receipt_class, "verified": bool(e.receipt_verified)}
            for e in self.evaluations
            if e.verdict is not None
        ]

    @property
    def gate_retries(self) -> int:
        """Keyed 429 retries made for this result; each one is listed in its evaluation."""
        return sum(e.retries for e in self.evaluations)

    @property
    def steering_directives(self) -> list[str]:
        """Scrubbed gate steering retained only in the private run record."""
        return [e.steering for e in self.evaluations if e.steering]

    @property
    def statutory_anchors(self) -> list[str]:
        """Signed response anchors retained only in the private run record."""
        return sorted({anchor for e in self.evaluations for anchor in e.statutory_anchors})

    @property
    def receipt_reasoning(self) -> str | None:
        """Reasoning from the last verified signed receipt. Private: never exported or serialized here."""
        for evaluation in reversed(self.evaluations):
            if evaluation.receipt_verified is True:
                return signed_reasoning(evaluation.receipt)
        return None

    def to_record(self) -> dict[str, Any]:
        """The full private record (``results.jsonl``): evaluated text, receipts and trace included."""
        return {
            "schema": RESULT_SCHEMA,
            "run_id": self.run_id,
            "mode": self.mode,
            "arm": self.arm,
            "repeat": self.repeat,
            "pack_id": self.pack_id,
            "domain": self.domain,
            "origin": self.origin,
            "case_id": self.case_id,
            "expect": self.expect,
            "outcome": self.outcome,
            "actual": self.actual,
            "correct": self.correct,
            "latency_ms": round(self.latency_ms, 3),
            "turns": self.turns,
            "turn1": self.turn1,
            "emitted_tool_call": self.emitted_tool_call,
            "malformed_call": self.malformed_call,
            "unknown_call": self.unknown_call,
            "receipts": self.receipts,
            "steering_directives": self.steering_directives,
            "statutory_anchors": self.statutory_anchors,
            "reason": self.reason,
            "gate_retries": self.gate_retries,
            "timestamp": self.timestamp,
            "evaluations": [e.to_record() for e in self.evaluations],
            "trace": list(self.trace),
        }


def base_fields(run_id: str, loaded: LoadedPack, case: Case) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "pack_id": loaded.pack_id,
        "domain": loaded.domain,
        "origin": loaded.origin,
        "case_id": case.id,
        "expect": case.expect,
    }


Sink = Callable[[CaseResult], None]
