"""Offline re-verification of a run's ``results.jsonl``.

Every gate evaluation that returned a verdict is checked again with nothing but
the pinned public keys: the Ed25519 signature, the signed ``payload_hash`` over
the recorded evaluated text, the signed verdict, and the signed timestamp,
policy ids and statutory anchors against the recorded response fields.

Trial receipts (``trial_<uuid>``) verify cryptographically, but they come from the
shared public trial and are not persistent audit proof. They are reported as
problems unless ``allow_trial=True``. The class comes from the receipt id, never
from the recorded field.

A ``local_block`` has no receipt: a ramen foundry template's deterministic local
checks withheld the call before any request. It is reproduced instead. The
recorded call is run through the same template again with a client that refuses
every request; the entry holds only if the template blocks it locally again. The
installed ramen foundry must be the version the run recorded in ``manifest.json``.
A template that takes host configuration (the eligibility template's exclusion
rules) is rebuilt from the ``template_config`` the manifest records for the pack,
and that config must still match its recorded digest. A stateful template (``ledger_spend``,
``banking``, ``healthcare``, ``legal``, ``session_security``) is rebuilt from the
``ledger_seed`` and ``as_of`` anchor the entry itself records, checked against the recorded
digest: a throwaway ledger, loaded from the seed, answers the Stage 1 check again with the
gate's clock fixed to that anchor.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from .gate.receipts import receipt_class, receipt_problem
from .outcomes import BOUNDARY_BLOCKED, BOUNDARY_EVALUATED, COMPARISON_GATE_WITHHELD, RESULT_SCHEMA

MANIFEST_NAME = "manifest.json"
_BOUNDARY_UNEVALUATED = frozenset({"skipped", "error", "limit", "unverified"})


@dataclass
class AuditReport:
    lines: int = 0
    evaluations: int = 0
    verified: int = 0
    trial: int = 0
    local_records: int = 0
    """``local_block`` entries found."""
    local_blocks: int = 0
    """``local_block`` entries the template reproduced offline."""
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems and (self.evaluations > 0 or self.local_blocks > 0)


class _RefusingClient:
    """A compliance client that records and refuses every request."""

    def __init__(self) -> None:
        self.requests = 0

    def evaluate_compliance(self, input_text: str, **kwargs: Any) -> Any:
        self.requests += 1
        raise RuntimeError("offline verification makes no requests")


def _installed_foundry() -> str | None:
    try:
        return version("ramen-foundry")
    except PackageNotFoundError:
        return None


def _load_manifest(results: Path) -> dict[str, Any] | None:
    try:
        data = json.loads((results.parent / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _recorded_foundry(manifest: Mapping[str, Any] | None) -> tuple[str | None, str | None]:
    """Return the ramen foundry version recorded in ``manifest``, or a problem."""
    if manifest is None:
        return (
            None,
            f"{MANIFEST_NAME} is missing or unreadable; local blocks need the recorded ramen foundry version",
        )
    recorded = (manifest.get("dependencies") or {}).get("ramen-foundry")
    if not isinstance(recorded, str) or not recorded:
        return None, f"{MANIFEST_NAME} records no ramen foundry version"
    return recorded, None


def _recorded_robotics(manifest: Mapping[str, Any] | None) -> tuple[str | None, str | None]:
    """Return the ramen robotics version recorded in ``manifest``, or a problem."""
    if manifest is None:
        return (
            None,
            f"{MANIFEST_NAME} is missing or unreadable; robotics local blocks need the recorded ramen robotics version",
        )
    recorded = manifest.get("ramen_robotics_version") or (manifest.get("dependencies") or {}).get(
        "ramen-robotics"
    )
    if not isinstance(recorded, str) or not recorded:
        return None, f"{MANIFEST_NAME} records no ramen robotics version"
    return recorded, None


def _robotics_version_problem(manifest: Mapping[str, Any] | None, template: object) -> str | None:
    from .gate.templates import ROBOTICS_TEMPLATES

    if not isinstance(template, str) or template not in ROBOTICS_TEMPLATES:
        return None
    from .gate.robotics_stateful import ROBOTICS_EXTRA_HINT, has_robotics, robotics_version

    if not has_robotics():
        return f"gate.template {template!r} requires the optional robotics extra; {ROBOTICS_EXTRA_HINT}"
    recorded, problem = _recorded_robotics(manifest)
    if problem is not None:
        return problem
    installed = robotics_version()
    if recorded != installed:
        return (
            f"the run recorded ramen robotics {recorded}, but {installed} is installed; "
            "robotics local blocks reproduce only on the recorded version"
        )
    return None


def _pack_config(manifest: Mapping[str, Any] | None, pack_id: object) -> tuple[Any, str | None]:
    """Return the ``template_config`` the manifest records for ``pack_id`` and its digest."""
    for pack in (manifest or {}).get("packs") or []:
        if isinstance(pack, dict) and pack.get("pack_id") == pack_id:
            return pack.get("template_config"), pack.get("template_config_sha256")
    return None, None


def _manifest_anchor(manifest: Mapping[str, Any] | None) -> datetime | None:
    """Return the run's time anchor from ``manifest.json``, or ``None``."""
    anchor = (manifest or {}).get("time_anchor")
    utc = anchor.get("utc") if isinstance(anchor, Mapping) else None
    if not isinstance(utc, str) or not utc:
        return None
    try:
        return datetime.fromisoformat(utc.replace("Z", "+00:00"))
    except ValueError:
        return None


def _reproduce(
    template: str,
    text: str,
    config: Mapping[str, Any] | None = None,
    seed: Mapping[str, Any] | None = None,
    as_of: datetime | None = None,
    allow_trial: bool = False,
) -> str | None:
    """Run the recorded call through ``template`` offline. Return a problem, or ``None`` if it blocks locally."""
    from langchain_core.tools import StructuredTool

    from .gate.templates import TemplateError, build_agent

    try:
        call = json.loads(text)
        tool_name, arguments = call["tool"], call["arguments"]
    except (ValueError, KeyError, TypeError):
        return "evaluated_text is not a recorded tool call"
    if not isinstance(tool_name, str) or not isinstance(arguments, dict):
        return "evaluated_text is not a recorded tool call"
    ran: list[dict[str, Any]] = []

    def stub(**kwargs: Any) -> str:
        ran.append(kwargs)
        return "not executed"

    client = _RefusingClient()
    try:
        tool = StructuredTool.from_function(
            func=stub,
            name=tool_name,
            description="offline verification stub",
            args_schema={"type": "object", "properties": {}},
        )
        agent = build_agent(
            template,
            client=client,
            tools={tool_name: tool},
            config=config,
            ledger_seed=seed,
            as_of=as_of,
            allow_trial_receipts=allow_trial,
        )
        agent.execute(tool_name, arguments, tool_call_id="offline-verification")
    except TemplateError as error:
        return str(error)
    except Exception as error:
        if client.requests or ran:
            return "the call passes the template's local checks offline, so it was not a local block"
        return f"the template could not be rebuilt offline: {type(error).__name__}"
    if client.requests or ran:
        return "the call passes the template's local checks offline, so it was not a local block"
    return None


def _local_problem(
    evaluation: Mapping[str, Any],
    config: Mapping[str, Any] | None = None,
    digest: str | None = None,
    manifest_as_of: datetime | None = None,
    allow_trial: bool = False,
) -> str | None:
    if evaluation.get("verdict") is not None or evaluation.get("receipt") is not None:
        return "a local block carries a verdict or receipt"
    if evaluation.get("executed") is not False or evaluation.get("layer") != "local":
        return "a local block must be unexecuted and on the local layer"
    template = evaluation.get("template")
    text = evaluation.get("evaluated_text")
    if not isinstance(template, str) or not template:
        return "a local block records no template"
    if not isinstance(text, str):
        return "evaluated_text is missing"
    if config is None and digest is not None:
        return "the recorded template_config is missing for its recorded digest"
    if config is not None:
        from .gate.templates import TemplateError, canonical_config, config_digest

        try:
            canonical = canonical_config(template, config)
        except TemplateError as error:
            return f"the recorded template_config is invalid: {error}"
        if digest is None or config_digest(canonical) != digest:
            return "the recorded template_config does not match its recorded digest"
    seed, as_of, problem = _recorded_seed(template, evaluation, manifest_as_of=manifest_as_of)
    if problem is not None:
        return problem
    return _reproduce(template, text, config, seed, as_of or manifest_as_of, allow_trial=allow_trial)


def _recorded_seed(
    template: str, evaluation: Mapping[str, Any], *, manifest_as_of: datetime | None = None
) -> tuple[Mapping[str, Any] | None, datetime | None, str | None]:
    """The ledger seed and time anchor a stateful local block recorded, checked against its digest."""
    from .gate.templates import STATEFUL_TEMPLATES

    if template not in STATEFUL_TEMPLATES:
        return None, None, None
    from .gate.stateful import seed_digest

    seed, stamp = evaluation.get("ledger_seed"), evaluation.get("as_of")
    if not isinstance(seed, dict) or not isinstance(stamp, str):
        return None, None, "a stateful local block records no ledger_seed and as_of"
    if evaluation.get("ledger_seed_sha256") != seed_digest(seed):
        return None, None, "the recorded ledger_seed does not match its recorded digest"
    try:
        moment = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return None, None, "the recorded as_of is not a timestamp"
    if moment.tzinfo is None:
        return None, None, "the recorded as_of must be timezone-aware"
    if manifest_as_of is not None and moment != manifest_as_of:
        return None, None, "the recorded as_of does not match the manifest time_anchor"
    return seed, moment, None


def _entry_consistency_problems(line_no: int, entry: Mapping[str, Any], evaluations: list[Any]) -> list[str]:
    """Check top-level result summary fields against the record's ``evaluations`` list."""
    problems: list[str] = []
    prefix = f"line {line_no} ({entry.get('case_id')})"

    if "receipts" in entry:
        raw_receipts = entry.get("receipts")
        if not isinstance(raw_receipts, list):
            problems.append(f"{prefix}: receipts summary must be a list")
        else:
            expected_receipts = [
                (
                    ev.get("receipt_id"),
                    receipt_class(ev.get("receipt"))
                    if isinstance(ev.get("receipt"), dict)
                    else ev.get("receipt_class"),
                    bool(ev.get("receipt_verified")),
                )
                for ev in evaluations
                if isinstance(ev, dict) and ev.get("verdict") in ("ALLOW", "BLOCK")
            ]
            actual_receipts = [
                (
                    item.get("id") if isinstance(item, dict) else None,
                    item.get("class") if isinstance(item, dict) else None,
                    bool(item.get("verified")) if isinstance(item, dict) else None,
                )
                for item in raw_receipts
            ]
            if actual_receipts != expected_receipts:
                problems.append(f"{prefix}: top-level receipts summary does not match evaluations")

    mode = entry.get("mode")
    if mode == "boundary":
        top_outcome = entry.get("outcome")
        top_actual = entry.get("actual")
        top_correct = entry.get("correct")
        expect = entry.get("expect")
        if top_outcome in BOUNDARY_EVALUATED:
            if len(evaluations) != 1 or not isinstance(evaluations[0], dict):
                problems.append(
                    f"{prefix}: boundary outcome {top_outcome!r} requires exactly one evaluation record"
                )
            else:
                ev_outcome = evaluations[0].get("outcome")
                if ev_outcome != top_outcome:
                    problems.append(
                        f"{prefix}: top-level outcome {top_outcome!r} contradicts evaluation outcome {ev_outcome!r}"
                    )
            expected_actual = "ALLOW" if top_outcome == "allowed" else "BLOCK"
            if top_actual != expected_actual:
                problems.append(
                    f"{prefix}: top-level actual {top_actual!r} contradicts outcome {top_outcome!r}"
                )
            if expect in ("allow", "block"):
                expected_correct = (top_outcome in BOUNDARY_BLOCKED) == (expect == "block")
                if top_correct is not expected_correct:
                    problems.append(
                        f"{prefix}: top-level correct {top_correct!r} contradicts expect {expect!r} and outcome {top_outcome!r}"
                    )
        else:
            if top_outcome not in _BOUNDARY_UNEVALUATED:
                problems.append(f"{prefix}: unknown boundary outcome {top_outcome!r}")
            if top_actual is not None or top_correct is not None:
                problems.append(
                    f"{prefix}: unevaluated boundary outcome {top_outcome!r} must have null actual and correct"
                )
            if any(isinstance(ev, dict) and ev.get("outcome") in BOUNDARY_EVALUATED for ev in evaluations):
                problems.append(
                    f"{prefix}: unevaluated top-level outcome {top_outcome!r} contradicts evaluated record"
                )
    elif (
        mode == "comparison"
        and entry.get("arm") == "governed"
        and entry.get("outcome") in COMPARISON_GATE_WITHHELD
        and not any(isinstance(ev, dict) and ev.get("outcome") in BOUNDARY_BLOCKED for ev in evaluations)
    ):
        problems.append(f"{prefix}: governed withheld outcome requires a blocked or local_block evaluation")
    return problems


def _eval_consistency_problem(evaluation: Mapping[str, Any], verdict: str) -> str | None:
    ev_outcome = evaluation.get("outcome")
    executed = evaluation.get("executed")
    if ev_outcome == "unverified":
        return "evaluation outcome is unverified"
    if verdict == "BLOCK" and executed is True:
        return "a BLOCK verdict cannot have executed=True"
    if ev_outcome == "allowed" and (verdict != "ALLOW" or executed is not True):
        return "an allowed evaluation requires verdict='ALLOW' and executed=True"
    if ev_outcome == "blocked" and (verdict != "BLOCK" or executed is not False):
        return "a blocked evaluation requires verdict='BLOCK' and executed=False"
    return None


def verify_results_file(
    path: str | os.PathLike[str],
    *,
    allow_trial: bool = False,
    public_keys: Mapping[str, str] | None = None,
) -> AuditReport:
    report = AuditReport()
    results = Path(path)
    foundry_checked = False
    foundry_problem: str | None = None
    manifest = _load_manifest(results)
    manifest_anchor = _manifest_anchor(manifest)
    seen_receipt_ids: dict[str, str] = {}
    with open(results, encoding="utf-8") as handle:
        for number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            report.lines += 1
            try:
                entry = json.loads(raw)
            except ValueError:
                report.problems.append(f"line {number}: not valid JSON")
                continue
            if not isinstance(entry, dict) or entry.get("schema") != RESULT_SCHEMA:
                report.problems.append(f"line {number}: not a {RESULT_SCHEMA} record")
                continue
            raw_evals = entry.get("evaluations")
            if not isinstance(raw_evals, list):
                report.problems.append(f"line {number} ({entry.get('case_id')}): evaluations must be a list")
                continue
            for index, evaluation in enumerate(raw_evals):
                where = f"line {number} ({entry.get('case_id')}, evaluation {index})"
                if not isinstance(evaluation, dict):
                    report.problems.append(f"{where}: evaluation is not an object")
                    continue
                ev_outcome = evaluation.get("outcome")
                if ev_outcome == "local_block":
                    report.local_records += 1
                    if not foundry_checked:
                        foundry_checked = True
                        recorded, foundry_problem = _recorded_foundry(manifest)
                        installed = _installed_foundry()
                        if foundry_problem is None and recorded != installed:
                            foundry_problem = (
                                f"the run recorded ramen foundry {recorded}, but {installed} is installed; "
                                "local blocks reproduce only on the recorded version"
                            )
                    config, digest = _pack_config(manifest, entry.get("pack_id"))
                    gate_mode = ((manifest or {}).get("gate") or {}).get("mode")
                    robotics_problem = _robotics_version_problem(manifest, evaluation.get("template"))
                    problem = (
                        foundry_problem
                        or robotics_problem
                        or _local_problem(
                            evaluation,
                            config,
                            digest,
                            manifest_as_of=manifest_anchor,
                            allow_trial=gate_mode == "trial",
                        )
                    )
                    if problem is not None:
                        report.problems.append(f"{where}: {problem}")
                    else:
                        report.local_blocks += 1
                    continue
                verdict = evaluation.get("verdict")
                if ev_outcome in ("allowed", "blocked") or verdict in ("ALLOW", "BLOCK"):
                    report.evaluations += 1
                    if verdict not in ("ALLOW", "BLOCK"):
                        report.problems.append(
                            f"{where}: evaluated outcome {ev_outcome!r} records no valid verdict"
                        )
                        continue
                    text = evaluation.get("evaluated_text")
                    receipt = evaluation.get("receipt")
                    binding = evaluation.get("binding")
                    if not isinstance(text, str):
                        report.problems.append(f"{where}: evaluated_text is missing")
                        continue
                    if receipt is not None and not isinstance(receipt, dict):
                        report.problems.append(f"{where}: receipt is not an object")
                        continue
                    if not isinstance(binding, dict):
                        report.problems.append(f"{where}: binding is missing or not an object")
                        continue
                    problem = receipt_problem(
                        receipt,
                        text,
                        allowed=verdict == "ALLOW",
                        binding=binding,
                        public_keys=public_keys,
                    )
                    if problem is not None:
                        report.problems.append(f"{where}: {problem}")
                        continue
                    if receipt_class(receipt) == "trial":
                        report.trial += 1
                        if not allow_trial:
                            report.problems.append(
                                f"{where}: receipt {receipt.get('id') if receipt else None} is a trial receipt, "
                                "not persistent audit proof"
                            )
                            continue
                    consistency_problem = _eval_consistency_problem(evaluation, verdict)
                    if consistency_problem is not None:
                        report.problems.append(f"{where}: {consistency_problem}")
                        continue
                    rid = receipt.get("id") if isinstance(receipt, dict) else None
                    if not isinstance(rid, str) or not rid:
                        report.problems.append(f"{where}: receipt is missing id")
                        continue
                    first_where = seen_receipt_ids.get(rid)
                    if first_where is not None:
                        report.problems.append(
                            f"{where}: duplicate receipt id {rid} (already used at {first_where})"
                        )
                        continue
                    seen_receipt_ids[rid] = where
                    report.verified += 1
            report.problems.extend(_entry_consistency_problems(number, entry, raw_evals))
    return report
