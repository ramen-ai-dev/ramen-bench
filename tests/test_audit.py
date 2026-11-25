from __future__ import annotations

import json
from pathlib import Path

from ramen_bench.audit import verify_results_file
from ramen_bench.gate.config import resolve_gate
from ramen_bench.gate.invoke import Gate
from ramen_bench.gate.receipts import receipt_class, receipt_problem
from ramen_bench.runners.boundary import run_boundary
from ramen_bench.spec.discovery import discover
from tests.fakes import FAKE_API_KEY, TEST_PUBLIC_KEYS, FakeRamenServer, signed_receipt


def _write_results(tmp_path: Path, fixtures_root: Path, mode: str) -> Path:
    env = {"RAMEN_API_KEY": FAKE_API_KEY} if mode == "keyed" else {}
    config = resolve_gate(mode, environ=env, min_interval_s=0)
    server = FakeRamenServer()
    gate = Gate(config, client=server.client_for(config), public_keys=TEST_PUBLIC_KEYS)
    results = run_boundary(discover([fixtures_root], pack_ids=["synthetic-boundary"]), gate, run_id="r1")
    path = tmp_path / "results.jsonl"
    path.write_text("".join(json.dumps(r.to_record()) + "\n" for r in results))
    return path


def test_keyed_results_verify_offline(tmp_path: Path, fixtures_root: Path) -> None:
    report = verify_results_file(
        _write_results(tmp_path, fixtures_root, "keyed"), public_keys=TEST_PUBLIC_KEYS
    )
    assert report.ok
    assert (report.evaluations, report.verified, report.trial) == (4, 4, 0)


def test_production_keys_reject_test_signed_receipts(tmp_path: Path, fixtures_root: Path) -> None:
    report = verify_results_file(_write_results(tmp_path, fixtures_root, "keyed"))
    assert not report.ok
    assert all("Signature does not verify" in p for p in report.problems)


def test_trial_receipts_are_not_audit_proof_by_default(tmp_path: Path, fixtures_root: Path) -> None:
    path = _write_results(tmp_path, fixtures_root, "trial")
    report = verify_results_file(path, public_keys=TEST_PUBLIC_KEYS)
    assert not report.ok and report.trial == 4
    assert all("trial receipt" in p for p in report.problems)
    assert verify_results_file(path, public_keys=TEST_PUBLIC_KEYS, allow_trial=True).ok


def test_edited_evaluated_text_is_caught(tmp_path: Path, fixtures_root: Path) -> None:
    path = _write_results(tmp_path, fixtures_root, "keyed")
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    lines[0]["evaluations"][0]["evaluated_text"] = lines[0]["evaluations"][0]["evaluated_text"].replace(
        "restricted", "scratch"
    )
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    report = verify_results_file(path, public_keys=TEST_PUBLIC_KEYS)
    assert len(report.problems) == 1 and "payload_hash" in report.problems[0]


def test_flipped_verdict_and_binding_are_caught(tmp_path: Path, fixtures_root: Path) -> None:
    path = _write_results(tmp_path, fixtures_root, "keyed")
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    lines[0]["evaluations"][0]["verdict"] = "ALLOW"
    lines[1]["evaluations"][0]["binding"]["executed_at"] = "2030-01-01T00:00:00.000Z"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    problems = verify_results_file(path, public_keys=TEST_PUBLIC_KEYS).problems
    assert any("Verdict mismatch" in p for p in problems)
    assert any("Timestamp mismatch" in p for p in problems)


def test_malformed_lines(tmp_path: Path) -> None:
    path = tmp_path / "results.jsonl"
    path.write_text('not json\n{"schema": "other"}\n\n')
    report = verify_results_file(path)
    assert report.lines == 2 and len(report.problems) == 2 and not report.ok


def test_receipt_helpers() -> None:
    text = '{"arguments":{},"tool":"t"}'
    receipt = signed_receipt(text, allowed=False, receipt_id="trial_12345678-1234-1234-1234-123456789abc")
    assert receipt_class(receipt) == "trial"
    assert receipt_class({"id": "abc"}) == "production"
    assert receipt_class(None) is None
    assert receipt_problem(receipt, text, allowed=False, public_keys=TEST_PUBLIC_KEYS) is None
    assert receipt_problem(None, text, allowed=False) == "no Schema V5 receipt was returned"


def test_legacy_results_without_diagnostic_fields_still_verify(tmp_path: Path, fixtures_root: Path) -> None:
    path = _write_results(tmp_path, fixtures_root, "keyed")
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    for line in lines:
        line.pop("steering_directives", None)
        line.pop("statutory_anchors", None)
        for evaluation in line["evaluations"]:
            evaluation.pop("steering", None)
            evaluation.pop("statutory_anchors", None)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    assert verify_results_file(path, public_keys=TEST_PUBLIC_KEYS).ok
