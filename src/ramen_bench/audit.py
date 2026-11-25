"""Offline re-verification of a run's ``results.jsonl``.

Every gate evaluation that returned a verdict is checked again with nothing but
the pinned public keys: the Ed25519 signature, the signed ``payload_hash`` over
the recorded evaluated text, the signed verdict, and the signed timestamp,
policy ids and statutory anchors against the recorded response fields.

Trial receipts (``trial_<uuid>``) verify cryptographically, but they come from the
shared public trial and are not persistent audit proof. They are reported as
problems unless ``allow_trial=True``. The class comes from the receipt id, never
from the recorded field.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field

from .gate.receipts import receipt_class, receipt_problem
from .outcomes import RESULT_SCHEMA


@dataclass
class AuditReport:
    lines: int = 0
    evaluations: int = 0
    verified: int = 0
    trial: int = 0
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems and self.evaluations > 0


def verify_results_file(
    path: str | os.PathLike[str],
    *,
    allow_trial: bool = False,
    public_keys: Mapping[str, str] | None = None,
) -> AuditReport:
    report = AuditReport()
    with open(path, encoding="utf-8") as handle:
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
