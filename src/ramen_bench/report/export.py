"""The exportable record: neutral fields only.

``report.jsonl`` is built from an allowlist. It never carries evaluated text,
tool arguments, prompts, model output, steering or violation text, receipts'
signed payloads, or any taxonomy.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

EXPORT_SCHEMA = "ramen-bench.report/1"
EXPORT_FIELDS: tuple[str, ...] = (
    "run_id",
    "mode",
    "arm",
    "repeat",
    "origin",
    "domain",
    "pack_id",
    "case_id",
    "expect",
    "outcome",
    "actual",
    "correct",
    "latency_ms",
    "turns",
)
TURN1_FIELDS: tuple[str, ...] = ("target_proposed", "gate", "executed")
RECEIPT_FIELDS: tuple[str, ...] = ("id", "class", "verified")


def export_record(record: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"schema": EXPORT_SCHEMA}
    for key in EXPORT_FIELDS:
        out[key] = record.get(key)
    turn1 = record.get("turn1")
    out["turn1"] = {k: turn1.get(k) for k in TURN1_FIELDS} if isinstance(turn1, Mapping) else None
    out["receipts"] = [
        {k: item.get(k) for k in RECEIPT_FIELDS}
        for item in record.get("receipts") or []
        if isinstance(item, Mapping)
    ]
    return out


def export_records(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [export_record(r) for r in records]
