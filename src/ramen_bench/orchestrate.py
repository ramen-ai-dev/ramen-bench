"""Run a benchmark end to end: resolve, discover, execute, write run files.

Heavy imports (LangGraph through ramen foundry, provider SDKs) happen inside the
functions, so ``ramen-bench --help`` and ``validate`` stay fast.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._time import utc_now
from .report.export import export_records
from .report.markdown import render_report
from .report.runlog import (
    MANIFEST_FILE,
    REPORT_JSONL,
    REPORT_MD,
    RESULTS_FILE,
    RunDir,
    new_run_id,
    read_jsonl,
)
from .scoring.scorecard import scorecard

SCORECARD_FILE = "scorecard.json"
EXIT_OK = 0
EXIT_CONFIG = 2
EXIT_PARTIAL = 3


class RunSetupError(ValueError):
    """The run could not start. Raised before any request is made."""


@dataclass
class RunRequest:
    mode: str
    gate: str
    scenarios: Sequence[str]
    heldout_dir: str | None = None
    domains: Sequence[str] = ()
    packs: Sequence[str] = ()
    cases: Sequence[str] = ()
    time_anchor: str | None = None
    base_url: str | None = None
    allow_custom_base_url: bool | None = None
    ramen_provider: str | None = None
    min_interval_s: float | None = None
    max_429_retries: int | None = None
    max_retry_wait_s: float | None = None
    timeout_s: float = 30.0
    out: str = "runs"
    strict: bool = False
    model: str | None = None
    model_base_url: str | None = None
    temperature: float | None = 0.0
    seed: int | None = 0
    max_tokens: int = 1024
    max_turns: int = 3
    repeats: int = 1
    no_template: bool = False
    environ: Mapping[str, str] | None = None
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunSummary:
    run_dir: Path
    results: int
    limit_reached: bool
    scorecard: dict[str, Any]
    gate_mode: str = "keyed"


def finalize(
    run: RunDir, manifest: Mapping[str, Any], records: Sequence[Mapping[str, Any]], *, strict: bool
) -> dict[str, Any]:
    """Write the manifest, scorecard, exportable records and Markdown report for a run."""
    card = scorecard(records, strict=strict)
    run.write_json(MANIFEST_FILE, manifest)
    run.write_json(SCORECARD_FILE, card)
    run.write_jsonl(REPORT_JSONL, export_records(records))
    run.write_text(REPORT_MD, render_report(card, manifest))
    return card


def regenerate(run_path: str | os.PathLike[str], *, strict: bool = False) -> dict[str, Any]:
    """Rebuild ``report.*`` and ``scorecard.json`` from a run's ``results.jsonl`` and ``manifest.json``."""
    import json

    path = Path(run_path)
    records = list(read_jsonl(path / RESULTS_FILE))
    manifest = json.loads((path / MANIFEST_FILE).read_text(encoding="utf-8"))
    options = dict(manifest.get("options") or {})
    options["strict"] = strict
    manifest["options"] = options
    return finalize(RunDir(path), manifest, records, strict=strict)


def execute(
    request: RunRequest,
    *,
    gate_client: Any = None,
    model_runner: Any = None,
    public_keys: Mapping[str, str] | None = None,
    echo: Any = print,
    warn: Any = None,
) -> RunSummary:
    """Run boundary or comparison mode. Raises :class:`RunSetupError` before any request on bad input."""
    from .gate.config import GateConfigError, resolve_gate
    from .gate.invoke import Gate
    from .models.base import ModelError
    from .models.registry import ModelConfigError, build_model_runner
    from .report.manifest import build_manifest
    from .report.misses import boundary_misses, render_misses, split_verdicts
    from .runners.base import CaseResult
    from .runners.boundary import run_boundary
    from .runners.comparison import run_comparison
    from .spec.discovery import DiscoveryError, discover
    from .spec.timeanchor import TimeAnchorError, anchor_record, parse_anchor, run_anchor

    try:
        config = resolve_gate(
            request.gate,
            environ=request.environ,
            base_url=request.base_url,
            allow_custom_base_url=request.allow_custom_base_url,
            ramen_provider=request.ramen_provider,
            timeout_s=request.timeout_s,
            min_interval_s=request.min_interval_s,
            max_429_retries=request.max_429_retries,
            max_retry_wait_s=request.max_retry_wait_s,
        )
    except GateConfigError as error:
        raise RunSetupError(str(error)) from None
    if request.repeats < 1:
        raise RunSetupError("--repeats must be at least 1")
    if request.mode == "comparison" and request.max_turns < 1:
        raise RunSetupError("--max-turns must be at least 1")
    try:
        if request.time_anchor is not None:
            anchor, anchor_source = parse_anchor(request.time_anchor), "override"
        else:
            anchor, anchor_source = run_anchor(), "run_start"
    except TimeAnchorError as error:
        raise RunSetupError(str(error)) from None
    try:
        packs = discover(
            request.scenarios,
            heldout_dir=request.heldout_dir,
            domains=request.domains,
            pack_ids=request.packs,
            anchor=anchor,
        )
    except DiscoveryError as error:
        raise RunSetupError("scenario packs are invalid:\n" + "\n".join(error.problems)) from None
    wanted = "boundary" if request.mode == "boundary" else "comparison"
    case_ids: frozenset[str] | None = None
    if request.cases:
        case_ids = frozenset(request.cases)
        selected = {case.id for p in packs for case in p.pack.cases if getattr(case, wanted) is not None}
        unknown = sorted(case_ids - selected)
        if unknown:
            raise RunSetupError(
                f"--case names no selected case with a {wanted} section: {', '.join(unknown)}"
            )
    if not any(getattr(case, wanted) is not None for p in packs for case in p.pack.cases):
        raise RunSetupError(f"no selected scenario case has a {wanted} section")
    runner = model_runner
    if request.mode == "comparison" and runner is None:
        if not request.model:
            raise RunSetupError("compare needs --model provider:model")
        try:
            runner = build_model_runner(
                request.model,
                temperature=request.temperature,
                seed=request.seed,
                max_tokens=request.max_tokens,
                base_url=request.model_base_url,
                environ=request.environ,
            )
        except (ModelConfigError, ModelError) as error:
            raise RunSetupError(str(error)) from None
    secrets = (*config.secrets, *(runner.secrets if runner is not None else ()))
    run_id = new_run_id()
    run = RunDir.create(request.out, run_id, secrets)
    started_at = utc_now()
    results: list[CaseResult] = []

    def sink(result: CaseResult) -> None:
        results.append(result)
        run.append_jsonl(RESULTS_FILE, result.to_record())
        arm = "" if result.arm == "boundary" else f" [{result.arm}]"
        echo(f"{result.pack_id}/{result.case_id}{arm}: {result.outcome}")

    notify = warn if warn is not None else (lambda line: print(line, file=sys.stderr))
    gate = Gate(
        config,
        client=gate_client,
        public_keys=public_keys,
        notify=notify,
        use_templates=not request.no_template,
    )
    try:
        if request.mode == "boundary":
            run_boundary(packs, gate, run_id=run_id, sink=sink, repeats=request.repeats, case_ids=case_ids)
        else:
            run_comparison(
                packs,
                runner,
                gate,
                run_id=run_id,
                max_turns=request.max_turns,
                repeats=request.repeats,
                sink=sink,
                case_ids=case_ids,
            )
    finally:
        gate.close()
        if runner is not None and model_runner is None:
            runner.close()
        model: dict[str, Any] | None = None
        if runner is not None:
            model = runner.info.to_record()
            model["returned_model_ids"] = sorted(
                {str(t["model"]) for r in results for t in r.trace if t.get("model")}
            )
        misses = boundary_misses(results)
        splits = split_verdicts(results)
        options: dict[str, Any] = {"strict": request.strict, **request.options}
        if request.mode == "comparison":
            options.update(max_turns=request.max_turns, repeats=request.repeats)
        elif request.repeats != 1:
            options.update(repeats=request.repeats)
        if case_ids is not None:
            options.update(cases=sorted(case_ids))
        if request.no_template:
            options.update(no_template=True)
        manifest = build_manifest(
            run_id=run_id,
            mode=request.mode,
            gate=config,
            packs=packs,
            options=options,
            model=model,
            started_at=started_at,
            rate_limits=gate.rate_limit_summary(),
            time_anchor=anchor_record(anchor, source=anchor_source),
            boundary_misses=len(misses),
            split_verdicts=len(splits),
            use_templates=not request.no_template,
        )
        card = finalize(run, manifest, [r.to_record() for r in results], strict=request.strict)
        for line in render_misses(misses, splits=splits, secrets=secrets):
            notify(line)
    return RunSummary(
        run_dir=run.path,
        results=len(results),
        limit_reached=gate.limit_reached,
        scorecard=card,
        gate_mode=config.mode,
    )
