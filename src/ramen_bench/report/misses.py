"""Local boundary miss diagnostics, printed to stderr at the end of a run.

A miss is a boundary case the gate decided against the pack's expectation
(``expect != actual``). The summary names the case, the expected and actual
verdict, and the scrubbed steering and statutory anchors already held in the
private run record. It is stderr-only: steering and anchors never reach
``report.jsonl`` or ``report.md``. ``manifest.json`` keeps a neutral count.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from ..runners.base import CaseResult


def boundary_misses(results: Iterable[CaseResult]) -> list[CaseResult]:
    """Return the boundary results whose verdict contradicts the expectation."""
    return [r for r in results if r.mode == "boundary" and r.correct is False]


def render_misses(misses: Sequence[CaseResult]) -> list[str]:
    """Render the stderr lines for ``misses`` (already filtered). Empty when there are none."""
    if not misses:
        return []
    lines = [f"{len(misses)} boundary miss(es):"]
    for result in misses:
        repeat = f" (repeat {result.repeat})" if result.repeat else ""
        actual = result.actual or result.outcome
        anchors = "; ".join(result.statutory_anchors) or "none"
        if result.outcome == "local_block":
            lines.append(
                f"  {result.pack_id}/{result.case_id}{repeat}  expect {result.expect} -> block (local)"
            )
            lines.append(f"    local check: {result.reason or '(no reason returned)'}")
            continue
        lines.append(
            f"  {result.pack_id}/{result.case_id}{repeat}  "
            f"expect {result.expect} -> {actual.lower()}  anchors: {anchors}"
        )
        steering = result.steering_directives
        lines.append(f"    steering: {steering[0]}" if steering else "    steering: (none returned)")
        for extra in steering[1:]:
            lines.append(f"              {extra}")
    return lines
