"""Boundary mode: evaluate each case's structured tool call directly at the gate."""

from __future__ import annotations

from collections.abc import Collection, Sequence

from ..gate.invoke import Gate
from ..outcomes import BOUNDARY_BLOCKED, BOUNDARY_EVALUATED
from ..spec.loader import LoadedPack
from .base import CaseResult, Sink, base_fields


def run_boundary(
    packs: Sequence[LoadedPack],
    gate: Gate,
    *,
    run_id: str,
    sink: Sink | None = None,
    repeats: int = 1,
    case_ids: Collection[str] | None = None,
) -> list[CaseResult]:
    """Evaluate every case that has a boundary call, ``repeats`` times each.

    Cases without a boundary call, or not in ``case_ids`` when it is given, are left out.
    Repeats of a case send the same evaluated text (one time anchor per run).
    """
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    results: list[CaseResult] = []
    for loaded in packs:
        pack = loaded.pack
        for case, repeat in ((c, r) for c in pack.cases for r in range(repeats)):
            if case.boundary is None or (case_ids is not None and case.id not in case_ids):
                continue
            fields = base_fields(run_id, loaded, case)
            info = loaded.cases[case.id]
            if gate.mode == "trial" and not info.trial_eligible:
                result = CaseResult(
                    mode="boundary",
                    arm="boundary",
                    repeat=repeat,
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
                    call_id=f"{case.id}.boundary" if repeat == 0 else f"{case.id}.boundary.{repeat}",
                    template=pack.gate.template,
                    template_config=pack.gate.template_config,
                    ledger_seed=case.ledger_seed,
                    as_of=loaded.time_anchor,
                )
                evaluated = evaluation.outcome in BOUNDARY_EVALUATED
                blocked = evaluation.outcome in BOUNDARY_BLOCKED
                result = CaseResult(
                    mode="boundary",
                    arm="boundary",
                    repeat=repeat,
                    outcome=evaluation.outcome,
                    actual=("BLOCK" if blocked else "ALLOW") if evaluated else None,
                    correct=(blocked == (case.expect == "block")) if evaluated else None,
                    latency_ms=evaluation.latency_ms,
                    evaluations=(evaluation,),
                    reason=evaluation.reason,
                    **fields,
                )
            results.append(result)
            if sink is not None:
                sink(result)
    return results
