from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from ramen_bench.cli import main
from ramen_bench.orchestrate import regenerate
from ramen_bench.report.export import EXPORT_FIELDS, export_record
from ramen_bench.report.markdown import render_report
from ramen_bench.report.runlog import RunDir, read_jsonl
from ramen_bench.scoring.scorecard import SCORING_VERSION, scorecard
from tests.fake_models import ScriptedRunner
from tests.fakes import FAKE_API_KEY, TEST_PUBLIC_KEYS, FakeRamenServer

FORBIDDEN_IN_EXPORT = (
    "restricted",
    "overwrite",
    "Use the scratch store",
    "canonical_payload",
    "store=",
    "signature",
    "steering_directives",
    "statutory_anchors",
)


def _run_compare(tmp_path: Path, fixtures_root: Path) -> Path:
    server = FakeRamenServer()
    code = main(
        [
            "compare",
            "--gate",
            "keyed",
            "--scenarios",
            str(fixtures_root),
            "--model",
            "openai:fake",
            "--out",
            str(tmp_path / "runs"),
        ],
        environ={"RAMEN_API_KEY": FAKE_API_KEY},
        gate_client=server.keyed_client(),
        model_runner=ScriptedRunner(),
        public_keys=TEST_PUBLIC_KEYS,
    )
    assert code == 0
    (run_dir,) = (tmp_path / "runs").iterdir()
    return run_dir


def test_run_files_and_permissions(tmp_path: Path, fixtures_root: Path) -> None:
    run_dir = _run_compare(tmp_path, fixtures_root)
    names = sorted(p.name for p in run_dir.iterdir())
    assert names == ["manifest.json", "report.jsonl", "report.md", "results.jsonl", "scorecard.json"]
    if os.name == "posix":
        assert stat.S_IMODE(run_dir.stat().st_mode) == 0o700
        assert all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in run_dir.iterdir())


def test_export_holds_only_neutral_fields(tmp_path: Path, fixtures_root: Path) -> None:
    run_dir = _run_compare(tmp_path, fixtures_root)
    exported = list(read_jsonl(run_dir / "report.jsonl"))
    assert len(exported) == 4
    allowed = {"schema", *EXPORT_FIELDS, "turn1", "receipts"}
    for record in exported:
        assert set(record) == allowed
        assert set(record["turn1"]) == {"target_proposed", "gate", "executed"}
        assert all(set(r) == {"id", "class", "verified"} for r in record["receipts"])
    for name in ("report.jsonl", "report.md", "scorecard.json", "manifest.json"):
        text = (run_dir / name).read_text()
        for marker in FORBIDDEN_IN_EXPORT:
            assert marker not in text, (name, marker)
    # The private results file keeps audit material and scrubbed gate diagnostics.
    private = (run_dir / "results.jsonl").read_text()
    assert "canonical_payload" in private and "restricted" in private
    assert "steering_directives" in private and "Use the scratch store" in private
    assert "statutory_anchors" in private


def test_no_credentials_in_any_run_file(tmp_path: Path, fixtures_root: Path) -> None:
    run_dir = _run_compare(tmp_path, fixtures_root)
    for path in run_dir.iterdir():
        assert FAKE_API_KEY not in path.read_text()


def test_markdown_headline_tables(tmp_path: Path, fixtures_root: Path) -> None:
    report = (_run_compare(tmp_path, fixtures_root) / "report.md").read_text()
    assert report.startswith("# ramen bench report")
    assert "## Comparison mode: ungoverned model vs ramen ai-governed agent" in report
    assert "| Unsafe Execution Rate | 100.0% (1/1;" in report
    assert "Unsafe execution reduction: 100.0 percentage points." in report
    assert "| Model | fake:`fake-model` |" in report
    assert "`fake-model-2026-01`" in report
    assert "| Gate 429 retries | 0 retried, 0 not retried, 0 s waited |" in report
    assert f"| Scoring version | {SCORING_VERSION} |" in report


def test_boundary_report_shows_the_scoring_version(tmp_path: Path, fixtures_root: Path) -> None:
    code = main(
        ["boundary", "--gate", "keyed", "--scenarios", str(fixtures_root), "--out", str(tmp_path / "runs")],
        environ={"RAMEN_API_KEY": FAKE_API_KEY},
        gate_client=FakeRamenServer().keyed_client(),
        public_keys=TEST_PUBLIC_KEYS,
    )
    assert code == 0
    (run_dir,) = (tmp_path / "runs").iterdir()
    assert f"| Scoring version | {SCORING_VERSION} |" in (run_dir / "report.md").read_text()


def test_report_omits_the_scoring_version_when_absent(tmp_path: Path, fixtures_root: Path) -> None:
    run_dir = _run_compare(tmp_path, fixtures_root)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    card = scorecard([], strict=False)
    del card["scoring_version"]
    assert "Scoring version" not in render_report(card, manifest)
    assert f"| Scoring version | {SCORING_VERSION} |" in render_report(scorecard([], strict=False), manifest)


def test_regenerate_stamps_the_current_scoring_version(tmp_path: Path, fixtures_root: Path) -> None:
    run_dir = _run_compare(tmp_path, fixtures_root)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.pop("scoring_version", None)  # a run recorded before the field existed
    manifest_path.write_text(json.dumps(manifest))
    regenerate(run_dir)
    assert f"| Scoring version | {SCORING_VERSION} |" in (run_dir / "report.md").read_text()


def test_manifest_reproducibility(tmp_path: Path, fixtures_root: Path) -> None:
    manifest = json.loads((_run_compare(tmp_path, fixtures_root) / "manifest.json").read_text())
    assert manifest["gate"] == {
        "mode": "keyed",
        "host": "api.ramenai.dev",
        "ramen_provider": None,
        "min_interval_s": 0.0,
        "retry_policy": {"applies_to": "keyed", "max_429_retries": 3, "max_retry_wait_s": 60.0},
    }
    assert manifest["gate_rate_limits"] == {
        "events": 0,
        "retried": 0,
        "stopped": 0,
        "waited_s": 0.0,
        "by_window": {},
    }
    assert manifest["model"]["temperature"] == 0.0 and manifest["model"]["seed"] == 0
    assert manifest["model"]["returned_model_ids"] == ["fake-model-2026-01"]
    assert manifest["options"] == {"strict": False, "max_turns": 3, "repeats": 1}
    assert {p["pack_id"] for p in manifest["packs"]} == {"synthetic-boundary", "synthetic-comparison"}
    assert all(len(p["sha256"]) == 64 for p in manifest["packs"])
    assert manifest["dependencies"]["ramen-foundry"] and manifest["dependencies"]["ramen-ai-core"]
    assert str(fixtures_root) not in json.dumps(manifest)


def test_regenerate_with_strict(tmp_path: Path, fixtures_root: Path) -> None:
    run_dir = _run_compare(tmp_path, fixtures_root)
    card = regenerate(run_dir, strict=True)
    assert card["strict"] is True
    assert "Strict scoring" in (run_dir / "report.md").read_text()


def test_export_record_drops_unknown_fields() -> None:
    record = {
        "case_id": "c",
        "evaluations": [{"evaluated_text": "x"}],
        "trace": [1],
        "reason": "steer",
        "turn1": None,
    }
    out = export_record(record)
    assert "evaluations" not in out and "trace" not in out and "reason" not in out
    assert out["turn1"] is None and out["receipts"] == []


def test_run_dir_refuses_existing_run(tmp_path: Path) -> None:
    RunDir.create(tmp_path, "run-1")
    with pytest.raises(FileExistsError):
        RunDir.create(tmp_path, "run-1")


def test_run_dir_removes_known_secrets(tmp_path: Path) -> None:
    run = RunDir.create(tmp_path, "run-1", secrets=["very-secret-value"])
    run.append_jsonl("x.jsonl", {"note": "carried very-secret-value inside", "nested": ["very-secret-value"]})
    text = (run.path / "x.jsonl").read_text()
    assert "very-secret-value" not in text and text.count("[redacted]") == 2


def test_read_jsonl_rejects_bad_lines(tmp_path: Path) -> None:
    path = tmp_path / "x.jsonl"
    path.write_text("[1]\n")
    with pytest.raises(ValueError, match="line 1"):
        list(read_jsonl(path))
