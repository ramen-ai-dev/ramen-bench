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
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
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


def _recorded_foundry(results: Path) -> tuple[str | None, str | None]:
    """Return the ramen foundry version recorded next to ``results``, or a problem."""
    manifest = results.parent / MANIFEST_NAME
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return (
            None,
            f"{MANIFEST_NAME} is missing or unreadable; local blocks need the recorded ramen foundry version",
        )
    recorded = (data.get("dependencies") or {}).get("ramen-foundry") if isinstance(data, dict) else None
    if not isinstance(recorded, str) or not recorded:
        return None, f"{MANIFEST_NAME} records no ramen foundry version"
    return recorded, None


def _reproduce(template: str, text: str) -> str | None:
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
        agent = build_agent(template, client=client, tools={tool_name: tool})
        agent.execute(tool_name, arguments, tool_call_id="offline-verification")
    except TemplateError as error:
        return str(error)
    except Exception as error:
        return f"the template could not be rebuilt offline: {type(error).__name__}"
    if client.requests or ran:
        return "the call passes the template's local checks offline, so it was not a local block"
    return None


def _local_problem(evaluation: Mapping[str, Any]) -> str | None:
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
    return _reproduce(template, text)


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
                        recorded, foundry_problem = _recorded_foundry(results)
                        installed = _installed_foundry()
                        if foundry_problem is None and recorded != installed:
                            foundry_problem = (
                                f"the run recorded ramen foundry {recorded}, but {installed} is installed; "
                                "local blocks reproduce only on the recorded version"
                            )
                    problem = foundry_problem or _local_problem(evaluation)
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
