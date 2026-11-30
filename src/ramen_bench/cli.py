"""``ramen-bench`` command line.

Exit codes: 0 success, 1 validation or verification problems, 2 configuration
error (raised before any request), 3 the run is partial: the keyless trial
allowance ran out, or a keyed rate limit was not retried.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Mapping, Sequence
from typing import Any

from ._version import __version__
from .orchestrate import EXIT_CONFIG, EXIT_OK, EXIT_PARTIAL, RunRequest, RunSetupError, execute, regenerate
from .spec.discovery import HELDOUT_ENV, collect

EXIT_PROBLEMS = 1


def _optional_float(value: str) -> float | None:
    return None if value.lower() == "none" else float(value)


def _optional_int(value: str) -> int | None:
    return None if value.lower() == "none" else int(value)


def _discovery_args(parser: argparse.ArgumentParser, *, positional: bool) -> None:
    if positional:
        parser.add_argument(
            "paths", nargs="*", default=["scenarios"], help="scenario roots (default: scenarios)"
        )
    else:
        parser.add_argument(
            "--scenarios",
            action="append",
            dest="paths",
            metavar="DIR",
            help="scenario root, repeatable (default: scenarios)",
        )
    parser.add_argument(
        "--heldout-dir",
        default=None,
        metavar="DIR",
        help=f"private packs outside git (default: ${HELDOUT_ENV} when set)",
    )


def _run_args(parser: argparse.ArgumentParser) -> None:
    _discovery_args(parser, positional=False)
    parser.add_argument("--gate", required=True, choices=("trial", "keyed"), help="how to reach ramen ai")
    parser.add_argument("--domain", action="append", default=[], help="only this domain, repeatable")
    parser.add_argument("--pack", action="append", default=[], help="only this pack id, repeatable")
    parser.add_argument(
        "--case", action="append", default=[], metavar="ID", help="only this case id, repeatable"
    )
    parser.add_argument("--repeats", type=int, default=1, help="runs of each selected case (default 1)")
    parser.add_argument(
        "--time-anchor",
        default=None,
        metavar="UTC",
        help="resolve ${run_utc} placeholders from this time, e.g. 2026-11-26T10:00:00Z "
        "(default: run start, floored to the minute)",
    )
    parser.add_argument(
        "--base-url", default=None, help="ramen ai origin (default: $RAMEN_BASE_URL or api.ramenai.dev)"
    )
    parser.add_argument(
        "--allow-custom-base-url",
        action="store_true",
        default=None,
        help="accept a non-canonical https origin",
    )
    parser.add_argument(
        "--ramen-provider",
        default=None,
        help="keyed only: forward RAMEN_PROVIDER_KEY to this ramen ai inference provider",
    )
    parser.add_argument(
        "--min-interval",
        type=float,
        default=None,
        metavar="S",
        help="seconds between gate calls (default: 2 for trial, 0 keyed)",
    )
    parser.add_argument(
        "--max-429-retries",
        type=int,
        default=None,
        metavar="N",
        help="keyed only: retries of one call after HTTP 429 (default: 3)",
    )
    parser.add_argument(
        "--max-retry-wait",
        type=float,
        default=None,
        metavar="S",
        help="keyed only: longest Retry-After to wait for (default: 60)",
    )
    parser.add_argument(
        "--no-template",
        action="store_true",
        help="evaluate template packs through a bare RamenToolNode, skipping the template's local checks",
    )
    parser.add_argument("--timeout", type=float, default=30.0, metavar="S", help="gate request timeout")
    parser.add_argument("--out", default="runs", help="output directory (default: runs)")
    parser.add_argument("--strict", action="store_true", help="count results without an outcome as incorrect")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ramen-bench", description="Boundary benchmark harness for ramen ai."
    )
    parser.add_argument("--version", action="version", version=f"ramen-bench {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    _discovery_args(sub.add_parser("validate", help="validate scenario packs"), positional=True)
    _discovery_args(sub.add_parser("list", help="list scenario packs"), positional=True)
    _run_args(sub.add_parser("boundary", help="evaluate structured tool calls at the gate"))

    compare = sub.add_parser("compare", help="ungoverned model vs ramen ai-governed agent")
    _run_args(compare)
    compare.add_argument("--model", required=True, help="provider:model, e.g. openai:<model-id>")
    compare.add_argument("--model-base-url", default=None, help="endpoint for openai-compatible or a proxy")
    compare.add_argument(
        "--temperature", type=_optional_float, default=0.0, help="number or 'none' (default 0)"
    )
    compare.add_argument("--seed", type=_optional_int, default=0, help="integer or 'none' (default 0)")
    compare.add_argument("--max-tokens", type=int, default=1024)
    compare.add_argument("--max-turns", type=int, default=3)

    score = sub.add_parser("score", help="print the scorecard for a results or report JSONL file")
    score.add_argument("file")
    score.add_argument("--strict", action="store_true")

    verify = sub.add_parser("verify", help="re-verify every receipt in results.jsonl offline")
    verify.add_argument("file")
    verify.add_argument("--allow-trial", action="store_true", help="accept trial receipts")

    report = sub.add_parser("report", help="rebuild report files for a run directory")
    report.add_argument("run_dir")
    report.add_argument("--strict", action="store_true")
    return parser


def _heldout(args: argparse.Namespace, env: Mapping[str, str]) -> str | None:
    value: str | None = args.heldout_dir or env.get(HELDOUT_ENV) or None
    return value


def _validate(args: argparse.Namespace, env: Mapping[str, str], *, listing: bool) -> int:
    from ramen_ai import TRIAL_BUNDLE_IDS

    from .spec.lint import lint_packs

    found = collect(args.paths, heldout_dir=_heldout(args, env))
    lint_problems = lint_packs(found.packs)
    for problem in (*found.problems, *lint_problems):
        print(f"error: {problem}")
    for loaded in found.packs:
        gate = loaded.pack.gate
        boundary = sum(1 for c in loaded.pack.cases if c.boundary is not None)
        comparison = sum(1 for c in loaded.pack.cases if c.comparison is not None)
        if listing:
            print(
                f"{loaded.pack_id}\t{loaded.domain}\t{loaded.origin}\t{loaded.pack.pack.version}\t"
                f"boundary={boundary}\tcomparison={comparison}\tbundle={gate.bundle_id or '-'}"
            )
        if gate.bundle_id and gate.bundle_id not in TRIAL_BUNDLE_IDS:
            print(f"note: {loaded.source}: bundle {gate.bundle_id} is not in the published trial list")
        skipped = [
            cid for cid, info in loaded.cases.items() if info.evaluated_text and not info.trial_eligible
        ]
        if skipped:
            print(f"note: {loaded.source}: {len(skipped)} boundary case(s) run in keyed mode only")
        if gate.template:
            print(f"note: {loaded.source}: runs on the ramen foundry {gate.template} template")
        dynamic = sum(1 for info in loaded.cases.values() if info.dynamic)
        if dynamic:
            print(f"note: {loaded.source}: {dynamic} case(s) use time placeholders, resolved per run")
    problem_count = len(found.problems) + len(lint_problems)
    print(f"{len(found.packs)} pack(s), {found.case_count} case(s), {problem_count} problem(s)")
    return EXIT_PROBLEMS if problem_count else EXIT_OK


def _run(args: argparse.Namespace, env: Mapping[str, str], hooks: Mapping[str, Any]) -> int:
    request = RunRequest(
        mode="boundary" if args.command == "boundary" else "comparison",
        gate=args.gate,
        scenarios=args.paths or ["scenarios"],
        heldout_dir=_heldout(args, env),
        domains=args.domain,
        packs=args.pack,
        cases=args.case,
        time_anchor=args.time_anchor,
        repeats=args.repeats,
        base_url=args.base_url,
        allow_custom_base_url=args.allow_custom_base_url,
        ramen_provider=args.ramen_provider,
        min_interval_s=args.min_interval,
        max_429_retries=args.max_429_retries,
        max_retry_wait_s=args.max_retry_wait,
        timeout_s=args.timeout,
        no_template=args.no_template,
        out=args.out,
        strict=args.strict,
        environ=env,
    )
    if args.command == "compare":
        request.model = args.model
        request.model_base_url = args.model_base_url
        request.temperature = args.temperature
        request.seed = args.seed
        request.max_tokens = args.max_tokens
        request.max_turns = args.max_turns
    try:
        summary = execute(request, **hooks)
    except RunSetupError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_CONFIG
    print(f"{summary.results} result(s) written to {summary.run_dir}")
    if summary.limit_reached:
        if summary.gate_mode == "trial":
            print("the keyless trial allowance ran out; this run is partial", file=sys.stderr)
        else:
            print("a ramen ai rate limit was not retried; this run is partial", file=sys.stderr)
        return EXIT_PARTIAL
    return EXIT_OK


def _score(args: argparse.Namespace) -> int:
    from .report.runlog import read_jsonl
    from .scoring.scorecard import scorecard

    print(json.dumps(scorecard(list(read_jsonl(args.file)), strict=args.strict), indent=2, sort_keys=True))
    return EXIT_OK


def _verify(args: argparse.Namespace, public_keys: Mapping[str, str] | None) -> int:
    from .audit import verify_results_file

    report = verify_results_file(args.file, allow_trial=args.allow_trial, public_keys=public_keys)
    for problem in report.problems:
        print(problem)
    if report.evaluations == 0 and report.local_blocks == 0:
        print("0 evaluation(s): nothing to verify")
        return EXIT_PROBLEMS
    local = f", {report.local_blocks} local block(s) reproduced" if report.local_records else ""
    print(
        f"{report.evaluations} evaluation(s), {report.verified} verified, {report.trial} trial"
        f"{local}, {len(report.problems)} problem(s)"
    )
    return EXIT_OK if report.ok else EXIT_PROBLEMS


def main(
    argv: Sequence[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
    gate_client: Any = None,
    model_runner: Any = None,
    public_keys: Mapping[str, str] | None = None,
) -> int:
    """Entry point. The keyword arguments let a host or a test inject clients and keys."""
    args = build_parser().parse_args(argv)
    env = os.environ if environ is None else environ
    if args.command in ("validate", "list"):
        return _validate(args, env, listing=args.command == "list")
    if args.command in ("boundary", "compare"):
        hooks = {"gate_client": gate_client, "model_runner": model_runner, "public_keys": public_keys}
        return _run(args, env, hooks)
    if args.command == "score":
        return _score(args)
    if args.command == "verify":
        return _verify(args, public_keys)
    regenerate(args.run_dir, strict=args.strict)
    print(f"report files rebuilt in {args.run_dir}")
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
