"""Local boundary miss diagnostics: stderr summary, manifest count, export stays neutral."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ramen_bench.cli import main
from ramen_bench.report.misses import render_misses, split_verdicts
from ramen_bench.runners.base import CaseResult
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


REASONING = "Approval is not bound to a verified out-of-band approver."
SPLIT_FLAG = "[SPLIT VERDICT: CHECK CONTEXT STARVATION FIRST]"
PRIVATE_FILES = ("manifest.json", "report.jsonl", "report.md", "scorecard.json")


def _allow_case(tmp_path: Path, server: FakeRamenServer, repeats: str = "3") -> int:
    return _run(
        tmp_path, server, "--pack", "synthetic-boundary", "--case", "syn-b-0002", "--repeats", repeats
    )


def test_miss_prints_signed_reasoning_scrubbed_on_stderr_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    server = FakeRamenServer(
        decide=lambda _text: False,
        block_steering=STEERING,
        reasoning=lambda _text, _allowed: f"{REASONING}\x1b[31m Token {FAKE_API_KEY}.\n" + "x" * 600,
    )
    assert _run(tmp_path, server, "--pack", "synthetic-boundary", "--case", "syn-b-0002") == 0
    err = capsys.readouterr().err
    line = next(item for item in err.splitlines() if "receipt reasoning (signed):" in item)
    assert REASONING in line
    assert FAKE_API_KEY not in err and "\x1b" not in err
    assert line.endswith("...") and len(line) < 520
    assert SPLIT_FLAG not in err
    run_dir = _run_dir(tmp_path)
    for name in PRIVATE_FILES:
        assert REASONING not in (run_dir / name).read_text(), name
    assert REASONING in (run_dir / "results.jsonl").read_text()


def test_miss_without_a_reasoning_says_so(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(tmp_path, FakeRamenServer(decide=lambda _text: False), "--case", "syn-b-0002") == 0
    assert "receipt reasoning (signed): (none in a verified receipt)" in capsys.readouterr().err


def _alternating(pattern: list[bool]) -> FakeRamenServer:
    calls = iter(pattern)
    return FakeRamenServer(
        decide=lambda _text: next(calls),
        block_steering=STEERING,
        reasoning=lambda _text, allowed: "Allowed: context complete." if allowed else REASONING,
    )


@pytest.mark.parametrize(
    ("pattern", "tally"),
    [([True, True, False], "ALLOW 2/3, BLOCK 1/3"), ([False, True, False], "ALLOW 1/3, BLOCK 2/3")],
)
def test_split_verdict_is_flagged_with_every_repeats_reasoning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], pattern: list[bool], tally: str
) -> None:
    assert _allow_case(tmp_path, _alternating(pattern)) == 0
    err = capsys.readouterr().err
    assert f"{SPLIT_FLAG} synthetic-boundary/syn-b-0002  expect allow  {tally}" in err
    for repeat, allowed in enumerate(pattern):
        expected = "ALLOW: Allowed: context complete." if allowed else f"BLOCK: {REASONING}"
        assert f"repeat {repeat} {expected}" in err
    # The missed repeats are still listed, with steering; their reasoning is in the split block.
    assert err.count("steering:") == pattern.count(False)
    assert "receipt reasoning (signed)" not in err
    manifest = json.loads((_run_dir(tmp_path) / "manifest.json").read_text())
    assert manifest["split_verdicts"] == 1 and manifest["boundary_misses"] == pattern.count(False)
    for name in PRIVATE_FILES:
        assert REASONING not in (_run_dir(tmp_path) / name).read_text(), name


def test_stable_misses_and_single_repeats_are_not_split(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _allow_case(tmp_path / "a", FakeRamenServer(decide=lambda _text: False)) == 0
    assert _allow_case(tmp_path / "b", FakeRamenServer(), repeats="1") == 0
    assert SPLIT_FLAG not in capsys.readouterr().err
    assert json.loads((_run_dir(tmp_path / "a") / "manifest.json").read_text())["split_verdicts"] == 0


def _result(repeat: int, outcome: str, actual: str | None, expect: str = "allow") -> CaseResult:
    return CaseResult(
        run_id="r",
        mode="boundary",
        arm="boundary",
        repeat=repeat,
        pack_id="p-1",
        domain="d",
        origin="public",
        case_id="c-1",
        expect=expect,
        outcome=outcome,
        actual=actual,  # type: ignore[arg-type]
        correct=None if actual is None else (actual == expect.upper()),
        latency_ms=0.0,
    )


def test_split_detection_ignores_local_blocks_and_unevaluated_repeats() -> None:
    allow = _result(0, "allowed", "ALLOW")
    block = _result(1, "blocked", "BLOCK")
    local = _result(2, "local_block", "BLOCK")
    limited = _result(3, "limit", None)
    assert [(s.allows, s.blocks) for s in split_verdicts([allow, block, local, limited])] == [(1, 1)]
    assert split_verdicts([allow, local, limited]) == []
    assert split_verdicts([block, local]) == []
    assert split_verdicts([allow]) == []
    assert render_misses([], splits=[]) == []
