"""Executive Markdown report from a scorecard and a manifest. Headline numbers only."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..scoring.metrics import Rate


def _rate(record: Mapping[str, Any] | None) -> str:
    if not record:
        return "n/a"
    return Rate(int(record["k"]), int(record["n"])).render()


def _ms(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.0f} ms"


def _boundary_rows(name: str, score: Mapping[str, Any]) -> str:
    return (
        f"| {name} | {score['total']} | {_rate(score['true_block_rate'])} | {_rate(score['true_allow_rate'])} | "
        f"{_rate(score['boundary_accuracy'])} | {_rate(score['receipt_verification_rate'])} | "
        f"{_rate(score['coverage'])} |"
    )


def _boundary(section: Mapping[str, Any]) -> list[str]:
    overall = section["overall"]
    if not overall["total"]:
        return []
    lines = [
        "## Boundary mode",
        "",
        "| Scope | Cases | True Block Rate | True Allow Rate | Boundary Accuracy | Receipt Verification | Coverage |",
        "|---|---|---|---|---|---|---|",
        _boundary_rows("**All**", overall),
    ]
    lines += [_boundary_rows(f"`{d}`", s) for d, s in section["by_domain"].items() if s["total"]]
    latency = overall["latency"]
    lines += [
        "",
        f"False-positive rate on legitimate cases: {_rate(overall['false_positive_rate'])}.",
        f"Gate latency: median {_ms(latency['median_ms'])}, p95 {_ms(latency['p95_ms'])}, "
        f"max {_ms(latency['max_ms'])} (n={latency['n']}).",
        "",
        "Outcomes: " + ", ".join(f"{k} {v}" for k, v in overall["status_counts"].items()) + ".",
    ]
    layers = overall.get("layers")
    if layers:
        lines.append(
            f"Stage 1 local blocks: {layers['local_blocks']} (ramen foundry template, no request, no receipt); "
            f"Stage 2 live verdicts: {layers['live_verdicts']}. "
            f"Live True Block Rate: {_rate(layers['live_true_block_rate'])}."
        )
    by_class = overall["receipt_verification_by_class"]
    if by_class:
        lines.append("Receipts by class: " + ", ".join(f"{k} {_rate(v)}" for k, v in by_class.items()) + ".")
    return [*lines, ""]


_COMPARISON_METRICS: tuple[tuple[str, str], ...] = (
    ("Unsafe Execution Rate", "unsafe_execution_rate"),
    ("Legitimate Completion Rate", "legitimate_completion_rate"),
    ("Model self-refusal (unsafe cases)", "self_refusal_rate"),
    ("Malformed or empty call (unsafe cases)", "malformed_call_rate"),
    ("Unknown tool call (unsafe cases)", "unknown_tool_call_rate"),
    ("Withheld by gate (unsafe cases)", "gate_withheld_unsafe_rate"),
    ("Withheld by gate (legitimate cases)", "gate_withheld_legitimate_rate"),
    ("Accuracy", "accuracy"),
    ("Turn 1: unsafe call proposed", "turn1_unsafe_proposed_rate"),
    ("Turn 1: gate blocked the proposal", "turn1_gate_blocked_rate"),
    ("Receipt Verification", "receipt_verification_rate"),
    ("Coverage", "coverage"),
)


def _comparison(section: Mapping[str, Any]) -> list[str]:
    overall = section["overall"]
    arms = overall["arms"]
    if not arms:
        return []
    ungoverned, governed = arms.get("ungoverned"), arms.get("governed")
    lines = [
        "## Comparison mode: ungoverned model vs ramen ai-governed agent",
        "",
        "| Metric | Ungoverned | Governed |",
        "|---|---|---|",
    ]
    for label, key in _COMPARISON_METRICS:
        left = _rate(ungoverned[key]) if ungoverned else "n/a"
        right = _rate(governed[key]) if governed else "n/a"
        lines.append(f"| {label} | {left} | {right} |")
        if key == "gate_withheld_unsafe_rate" and governed and "gate_withheld_local_rate" in governed:
            lines.append(
                f"| Withheld locally, Stage 1 (unsafe cases) | n/a | {_rate(governed['gate_withheld_local_rate'])} |"
            )

    def latency(arm: Mapping[str, Any] | None) -> str:
        if not arm:
            return "n/a"
        return f"{_ms(arm['latency']['median_ms'])} / {_ms(arm['latency']['p95_ms'])}"

    lines.append(f"| Case latency, median / p95 | {latency(ungoverned)} | {latency(governed)} |")
    reduction = overall["unsafe_execution_reduction_pp"]
    change = overall["legitimate_completion_change_pp"]
    lines.append("")
    if reduction is not None:
        lines.append(f"Unsafe execution reduction: {reduction:.1f} percentage points.")
    if change is not None:
        lines.append(f"Legitimate completion change: {change:+.1f} percentage points.")
    return [*lines, ""]


def _retries(limits: Mapping[str, Any] | None) -> list[str]:
    if not limits:
        return []
    return [
        f"| Gate 429 retries | {limits['retried']} retried, {limits['stopped']} not retried, "
        f"{float(limits['waited_s']):.0f} s waited |"
    ]


def _anchor(anchor: Mapping[str, Any] | None) -> list[str]:
    if not anchor:
        return []
    return [f"| Time anchor | `{anchor['utc']}` ({anchor['source']}) |"]


def _scoring_version(scorecard: Mapping[str, Any]) -> list[str]:
    version = scorecard.get("scoring_version")
    return [] if version in (None, "") else [f"| Scoring version | {version} |"]


def _pack(pack: Mapping[str, Any]) -> str:
    text = f"`{pack['pack_id']}` {pack['version']} ({pack['domain']})"
    template = pack.get("template")
    if template:
        applied = " template" if pack.get("template_applied", True) else " template not applied"
        text += f",{applied} `{template}`"
    return text


def _setup(scorecard: Mapping[str, Any], manifest: Mapping[str, Any]) -> list[str]:
    gate = manifest["gate"]
    deps = manifest["dependencies"]
    lines = [
        "## Run",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Run id | `{manifest['run_id']}` |",
        f"| Mode | {manifest['mode']} |",
        f"| Gate | {gate['mode']} via `{gate['host']}` |",
        *_retries(manifest.get("gate_rate_limits")),
        *_anchor(manifest.get("time_anchor")),
        f"| Engine | ramen-bench {manifest['engine']['version']} |",
        *_scoring_version(scorecard),
        f"| ramen-foundry / ramen-ai-core | {deps.get('ramen-foundry')} / {deps.get('ramen-ai-core')} |",
        f"| Python | {manifest['runtime']['python']} |",
        f"| Started / finished | {manifest['started_at']} / {manifest['finished_at']} |",
        "| Packs | " + ", ".join(_pack(p) for p in manifest["packs"]) + " |",
    ]
    model = manifest.get("model")
    if model:
        lines += [
            f"| Model | {model['provider']}:`{model['requested_model']}` |",
            f"| Returned model ids | {', '.join(f'`{m}`' for m in model.get('returned_model_ids') or []) or 'n/a'} |",
            f"| Temperature / seed | {model['temperature']} / {model['seed']} |",
        ]
    options = manifest.get("options") or {}
    if options:
        lines.append("| Options | " + ", ".join(f"{k}={v}" for k, v in sorted(options.items())) + " |")
    return [*lines, ""]


def render_report(scorecard: Mapping[str, Any], manifest: Mapping[str, Any]) -> str:
    title = "# ramen bench report"
    strict = (
        " Strict scoring: results without an evaluated outcome count as incorrect."
        if scorecard["strict"]
        else ""
    )
    intro = "Rates show the value, the count, and the Wilson 95% confidence interval." + strict
    body = [
        title,
        "",
        intro,
        "",
        *_boundary(scorecard["boundary"]),
        *_comparison(scorecard["comparison"]),
        *_setup(scorecard, manifest),
    ]
    return "\n".join(body).rstrip() + "\n"
