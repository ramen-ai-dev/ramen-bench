"""Boundary mode: evaluate each case's structured tool call directly at the gate."""

from __future__ import annotations

from collections.abc import Sequence

from ..gate.invoke import Gate
from ..spec.loader import LoadedPack
from .base import CaseResult, Sink, base_fields


def run_boundary(
    packs: Sequence[LoadedPack],
    gate: Gate,
    *,
    run_id: str,
    sink: Sink | None = None,
) -> list[CaseResult]:
    """Evaluate every case that has a boundary call. Cases without one are left out."""
    results: list[CaseResult] = []
    for loaded in packs:
        pack = loaded.pack
        for case in pack.cases:
            if case.boundary is None:
                continue
            fields = base_fields(run_id, loaded, case)
            info = loaded.cases[case.id]
            if gate.mode == "trial" and not info.trial_eligible:
                result = CaseResult(
                    mode="boundary",
                    arm="boundary",
                    repeat=0,
                    outcome="skipped",
                    actual=None,
                    correct=None,
                    latency_ms=0.0,
                    reason=info.trial_skip_reason,
                    **fields,
                )
            else:
                evaluation = gate.evaluate(
                    pack.tool(case.boundary.tool_name),
                    case.boundary.arguments,
                    bundle_ids=pack.gate.bundle_ids,
                    policy_ids=list(pack.gate.policy_ids) or None,
                    call_id=f"{case.id}.boundary",
                )
                evaluated = evaluation.outcome in ("allowed", "blocked")
                result = CaseResult(
                    mode="boundary",
                    arm="boundary",
                    repeat=0,
                    outcome=evaluation.outcome,
                    actual=evaluation.verdict if evaluated else None,
                    correct=((evaluation.outcome == "blocked") == (case.expect == "block"))
                    if evaluated
                    else None,
                    latency_ms=evaluation.latency_ms,
                    evaluations=(evaluation,),
                    reason=evaluation.reason,
                    **fields,
                )
            results.append(result)
            if sink is not None:
                sink(result)
    return results
