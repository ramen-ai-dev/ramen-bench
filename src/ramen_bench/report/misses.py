"""Local boundary miss diagnostics, printed to stderr at the end of a run.

A miss is a boundary case the gate decided against the pack's expectation
(``expect != actual``). The summary names the case, the expected and actual
verdict, the scrubbed steering and statutory anchors, and the scrubbed reasoning
from the verified signed receipt, all already held in the private run record.
It is stderr-only: none of it reaches ``report.jsonl``, ``scorecard.json`` or
``report.md``. ``manifest.json`` keeps neutral counts only.

A case whose repeats disagree (at least two evaluated repeats, one ALLOW and one
BLOCK) is a split verdict. The gate was missing context for a stable decision, so
the summary flags it for context triage before anyone blames a policy.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from ..runners.base import CaseResult
from ..scrub import scrub

SPLIT_FLAG = "[SPLIT VERDICT: CHECK CONTEXT STARVATION FIRST]"
MAX_REASONING_CHARS = 400
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]+")


@dataclass(frozen=True)
class SplitVerdict:
    """One case whose evaluated repeats returned both verdicts."""

    pack_id: str
    case_id: str
    expect: str
    repeats: tuple[CaseResult, ...]
    """The evaluated repeats, in order. Local blocks and unevaluated outcomes are not included."""

    @property
    def allows(self) -> int:
        return sum(1 for r in self.repeats if r.actual == "ALLOW")

    @property
    def blocks(self) -> int:
        return sum(1 for r in self.repeats if r.actual == "BLOCK")


def boundary_misses(results: Iterable[CaseResult]) -> list[CaseResult]:
    """Return the boundary results whose verdict contradicts the expectation."""
    return [r for r in results if r.mode == "boundary" and r.correct is False]


def split_verdicts(results: Iterable[CaseResult]) -> list[SplitVerdict]:
    """Return the boundary cases whose evaluated repeats disagree.

    Only live verdicts count: a ``local_block`` is deterministic, and a skipped,
    errored or limited repeat has no verdict.
    """
    grouped: dict[tuple[str, str], list[CaseResult]] = defaultdict(list)
    for result in results:
        if result.mode == "boundary" and result.actual is not None and result.outcome != "local_block":
            grouped[(result.pack_id, result.case_id)].append(result)
    return [
        SplitVerdict(pack_id, case_id, repeats[0].expect, tuple(sorted(repeats, key=lambda r: r.repeat)))
        for (pack_id, case_id), repeats in grouped.items()
        if len(repeats) >= 2 and {r.actual for r in repeats} == {"ALLOW", "BLOCK"}
    ]


def _reasoning(result: CaseResult, secrets: Iterable[str | None]) -> str:
    """The signed receipt's reasoning as one safe line. The text echoes case content, so treat it as data."""
    text = result.receipt_reasoning
    if text is None:
        return "(none in a verified receipt)"
    line = " ".join(_CONTROL.sub(" ", scrub(text, secrets)).split())
    return line if len(line) <= MAX_REASONING_CHARS else line[: MAX_REASONING_CHARS - 3] + "..."


def render_misses(
    misses: Sequence[CaseResult],
    *,
    splits: Sequence[SplitVerdict] = (),
    secrets: Iterable[str | None] = (),
) -> list[str]:
    """Render the stderr lines for ``misses`` (already filtered) and ``splits``. Empty when there are none."""
    if not misses and not splits:
        return []
    secrets = tuple(secrets)
    lines = [f"{len(misses)} boundary miss(es):"]
    split_keys = {(s.pack_id, s.case_id) for s in splits}
    for split in splits:
        lines.append(
            f"  {SPLIT_FLAG} {split.pack_id}/{split.case_id}  expect {split.expect}  "
            f"ALLOW {split.allows}/{len(split.repeats)}, BLOCK {split.blocks}/{len(split.repeats)}"
        )
        for repeat in split.repeats:
            lines.append(f"    repeat {repeat.repeat} {repeat.actual}: {_reasoning(repeat, secrets)}")
    for result in misses:
        retry = f" (repeat {result.repeat})" if result.repeat else ""
        actual = result.actual or result.outcome
        anchors = "; ".join(result.statutory_anchors) or "none"
        if result.outcome == "local_block":
            lines.append(
                f"  {result.pack_id}/{result.case_id}{retry}  expect {result.expect} -> block (local)"
            )
            lines.append(f"    local check: {result.reason or '(no reason returned)'}")
            continue
        lines.append(
            f"  {result.pack_id}/{result.case_id}{retry}  "
            f"expect {result.expect} -> {actual.lower()}  anchors: {anchors}"
        )
        steering = result.steering_directives
        lines.append(f"    steering: {steering[0]}" if steering else "    steering: (none returned)")
        for extra in steering[1:]:
            lines.append(f"              {extra}")
        if (result.pack_id, result.case_id) not in split_keys:
            lines.append(f"    receipt reasoning (signed): {_reasoning(result, secrets)}")
    return lines
