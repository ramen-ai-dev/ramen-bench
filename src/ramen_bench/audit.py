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
from .outcomes import RESULT_SCHEMA

MANIFEST_NAME = "manifest.json"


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
    if config is not None:
        from .gate.templates import TemplateError, canonical_config, config_digest

        try:
            canonical = canonical_config(template, config)
        except TemplateError as error:
            return f"the recorded template_config is invalid: {error}"
        if digest is None or config_digest(canonical) != digest:
            return "the recorded template_config does not match its recorded digest"
    seed, as_of, problem = _recorded_seed(template, evaluation)
    if problem is not None:
        return problem
    return _reproduce(template, text, config, seed, as_of or manifest_as_of, allow_trial=allow_trial)


def _recorded_seed(
    template: str, evaluation: Mapping[str, Any]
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
        moment = datetime.fromisoformat(stamp)
    except ValueError:
        return None, None, "the recorded as_of is not a timestamp"
    return seed, moment, None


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
            for index, evaluation in enumerate(entry.get("evaluations") or []):
                where = f"line {number} ({entry.get('case_id')}, evaluation {index})"
                if isinstance(evaluation, dict) and evaluation.get("outcome") == "local_block":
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
                            manifest_as_of=_manifest_anchor(manifest),
                            allow_trial=gate_mode == "trial",
                        )
                    )
                    if problem is not None:
                        report.problems.append(f"{where}: {problem}")
                    else:
                        report.local_blocks += 1
                    continue
                if not isinstance(evaluation, dict) or evaluation.get("verdict") not in ("ALLOW", "BLOCK"):
                    continue
                report.evaluations += 1
                text = evaluation.get("evaluated_text")
                receipt = evaluation.get("receipt")
                binding = evaluation.get("binding")
                if not isinstance(text, str):
                    report.problems.append(f"{where}: evaluated_text is missing")
                    continue
                if receipt is not None and not isinstance(receipt, dict):
                    report.problems.append(f"{where}: receipt is not an object")
                    continue
                problem = receipt_problem(
                    receipt,
                    text,
                    allowed=evaluation["verdict"] == "ALLOW",
                    binding=binding if isinstance(binding, dict) else None,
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
                report.verified += 1
    return report
