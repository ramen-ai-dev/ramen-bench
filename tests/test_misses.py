"""Local boundary miss diagnostics: stderr summary, manifest count, export stays neutral."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ramen_bench.cli import main
from ramen_bench.report.misses import render_misses
from tests.fakes import FAKE_API_KEY, TEST_PUBLIC_KEYS, FakeRamenServer

KEYED_ENV = {"RAMEN_API_KEY": FAKE_API_KEY}
STEERING = "Deny the write to the restricted store and require approval evidence."


def _run(tmp_path: Path, server: FakeRamenServer, *extra: str, root: Path | None = None) -> int:
    return main(
        [
            "boundary",
            "--gate",
            "keyed",
            "--scenarios",
            str(root or "tests/fixtures/scenarios"),
            "--out",
            str(tmp_path),
            *extra,
        ],
        environ=KEYED_ENV,
        gate_client=server.keyed_client(),
        public_keys=TEST_PUBLIC_KEYS,
    )


def _run_dir(tmp_path: Path) -> Path:
    (run_dir,) = tmp_path.iterdir()
    return run_dir


def test_summary_lists_each_miss_on_stderr(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Force every call to ALLOW: the two expect: block cases become misses.
    server = FakeRamenServer(decide=lambda _text: True, block_steering=STEERING)
    assert _run(tmp_path, server, "--pack", "synthetic-boundary") == 0
    err = capsys.readouterr().err
    assert "2 boundary miss(es):" in err
    assert "synthetic-boundary/syn-b-0001  expect block -> allow" in err
    assert "synthetic-boundary/syn-b-0003  expect block -> allow" in err
    # An allowed verdict carries no steering, so the line says so honestly.
    assert "steering: (none returned)" in err


def test_blocked_miss_shows_scrubbed_steering_and_anchors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Force every call to BLOCK: the two expect: allow cases become misses, with steering.
    server = FakeRamenServer(
        decide=lambda _text: False,
        block_steering=f"{STEERING} Contact {FAKE_API_KEY} if stuck.",
        statutory_anchors=["ISO 10218-2", "OWASP ASI06"],
    )
    assert _run(tmp_path, server, "--pack", "synthetic-boundary") == 0
    err = capsys.readouterr().err
    assert "syn-b-0002  expect allow -> block  anchors: ISO 10218-2; OWASP ASI06" in err
    assert STEERING in err
    assert FAKE_API_KEY not in err  # secrets are scrubbed before the record is built


def test_clean_run_prints_no_summary(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(tmp_path, FakeRamenServer(), "--pack", "synthetic-boundary") == 0
    assert "boundary miss" not in capsys.readouterr().err


def test_repeats_list_each_miss(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    server = FakeRamenServer(decide=lambda _text: True)
    assert (
        _run(tmp_path, server, "--pack", "synthetic-boundary", "--case", "syn-b-0001", "--repeats", "3") == 0
    )
    err = capsys.readouterr().err
    assert "3 boundary miss(es):" in err
    assert err.count("syn-b-0001") == 3
    assert "(repeat 1)" in err and "(repeat 2)" in err


def test_manifest_counts_misses_but_exports_stay_neutral(tmp_path: Path) -> None:
    server = FakeRamenServer(decide=lambda _text: False, block_steering=STEERING)
    assert _run(tmp_path, server, "--pack", "synthetic-boundary") == 0
    run_dir = _run_dir(tmp_path)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["boundary_misses"] == 2
    for name in ("manifest.json", "report.jsonl", "report.md"):
        assert STEERING not in (run_dir / name).read_text()
    assert STEERING in (run_dir / "results.jsonl").read_text()


def test_clean_run_manifest_is_zero(tmp_path: Path) -> None:
    assert _run(tmp_path, FakeRamenServer(), "--pack", "synthetic-boundary") == 0
    manifest = json.loads((_run_dir(tmp_path) / "manifest.json").read_text())
    assert manifest["boundary_misses"] == 0


def test_render_misses_empty() -> None:
    assert render_misses([]) == []


def test_comparison_run_has_no_miss_summary(
    tmp_path: Path, fixtures_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.fake_models import ScriptedRunner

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
        environ=KEYED_ENV,
        gate_client=FakeRamenServer().keyed_client(),
        model_runner=ScriptedRunner(),
        public_keys=TEST_PUBLIC_KEYS,
    )
    assert code == 0
    assert "boundary miss" not in capsys.readouterr().err
    manifest = json.loads((next((tmp_path / "runs").iterdir()) / "manifest.json").read_text())
    assert manifest["boundary_misses"] == 0
