from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from ramen_bench.cli import build_parser, main
from tests.fakes import FAKE_API_KEY, TEST_PUBLIC_KEYS, FakeRamenServer
from tests.helpers import pack_doc, write_pack

ROOT = Path(__file__).resolve().parents[1]


def test_running_doc_lists_every_compare_flag() -> None:
    parser = build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    compare = sub.choices["compare"]
    flags = {opt for action in compare._actions for opt in action.option_strings if opt.startswith("--")}
    flags.discard("--help")
    doc = (ROOT / "docs" / "manuals" / "RUNNING.md").read_text()
    missing = sorted(flag for flag in flags if flag not in doc)
    assert not missing, missing


def test_verify_reports_nothing_to_verify_on_zero_evaluations(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "results.jsonl"
    path.write_text('{"schema": "ramen-bench.result/1", "case_id": "c", "evaluations": []}\n')
    assert main(["verify", str(path)]) == 1
    assert "0 evaluation(s): nothing to verify" in capsys.readouterr().out


def test_validate_fixtures(fixtures_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["validate", str(fixtures_root)]) == 0
    assert "2 pack(s), 6 case(s), 0 problem(s)" in capsys.readouterr().out


def test_validate_reports_problems(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    doc = pack_doc()
    doc["cases"][0]["tags"] = ["x"]
    write_pack(tmp_path, doc)
    assert main(["validate", str(tmp_path)]) == 1
    assert "taxonomy key" in capsys.readouterr().out


def test_list(fixtures_root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["list", str(fixtures_root)]) == 0
    out = capsys.readouterr().out
    assert "synthetic-boundary\tsynthetic\tpublic\t1.0.0\tboundary=4\tcomparison=0" in out


def test_validate_reads_heldout_env_only_when_set(
    tmp_path: Path, fixtures_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        main(["validate", str(fixtures_root)], environ={"RAMEN_BENCH_HELDOUT_DIR": str(tmp_path / "absent")})
        == 1
    )
    assert "<heldout>: not a directory" in capsys.readouterr().out


def test_boundary_then_verify_and_score(
    tmp_path: Path, fixtures_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "runs"
    code = main(
        ["boundary", "--gate", "keyed", "--scenarios", str(fixtures_root), "--out", str(out)],
        environ={"RAMEN_API_KEY": FAKE_API_KEY},
        gate_client=FakeRamenServer().keyed_client(),
        public_keys=TEST_PUBLIC_KEYS,
    )
    assert code == 0
    (run_dir,) = out.iterdir()
    results = run_dir / "results.jsonl"
    assert len(results.read_text().splitlines()) == 5
    assert main(["verify", str(results)], public_keys=TEST_PUBLIC_KEYS) == 0
    assert "5 evaluation(s), 5 verified, 0 trial, 0 problem(s)" in capsys.readouterr().out
    assert main(["verify", str(results)]) == 1  # production keys do not accept test signatures
    capsys.readouterr()
    assert main(["score", str(run_dir / "report.jsonl")]) == 0
    card = json.loads(capsys.readouterr().out)
    assert card["boundary"]["overall"]["boundary_accuracy"]["value"] == 1.0
    assert main(["report", str(run_dir)]) == 0


def test_trial_run_with_limit_is_partial(
    tmp_path: Path, fixtures_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "boundary",
            "--gate",
            "trial",
            "--min-interval",
            "0",
            "--scenarios",
            str(fixtures_root),
            "--out",
            str(tmp_path),
        ],
        environ={},
        gate_client=FakeRamenServer(limit_after=2).trial_client(),
        public_keys=TEST_PUBLIC_KEYS,
    )
    assert code == 3
    assert "partial" in capsys.readouterr().err


def test_trial_with_api_key_fails_before_any_request(
    tmp_path: Path, fixtures_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    server = FakeRamenServer()
    code = main(
        ["boundary", "--gate", "trial", "--scenarios", str(fixtures_root), "--out", str(tmp_path)],
        environ={"RAMEN_API_KEY": FAKE_API_KEY},
        gate_client=server.trial_client(),
    )
    assert code == 2
    assert server.requests == [] and not any(tmp_path.iterdir())
    assert "conflicts with RAMEN_API_KEY" in capsys.readouterr().err


def test_compare_needs_model_key(
    tmp_path: Path, fixtures_root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "compare",
            "--gate",
            "keyed",
            "--scenarios",
            str(fixtures_root),
            "--model",
            "openai:x",
            "--out",
            str(tmp_path),
        ],
        environ={"RAMEN_API_KEY": FAKE_API_KEY},
    )
    assert code == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().err


def test_invalid_packs_stop_a_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    doc = pack_doc()
    doc["cases"][0]["internal"] = {"note": "x"}
    write_pack(tmp_path / "packs", doc)
    code = main(
        [
            "boundary",
            "--gate",
            "keyed",
            "--scenarios",
            str(tmp_path / "packs"),
            "--out",
            str(tmp_path / "runs"),
        ],
        environ={"RAMEN_API_KEY": FAKE_API_KEY},
    )
    assert code == 2 and not (tmp_path / "runs").exists()


def test_no_matching_cases(tmp_path: Path, fixtures_root: Path) -> None:
    code = main(
        [
            "boundary",
            "--gate",
            "keyed",
            "--scenarios",
            str(fixtures_root),
            "--domain",
            "none",
            "--out",
            str(tmp_path),
        ],
        environ={"RAMEN_API_KEY": FAKE_API_KEY},
    )
    assert code == 2


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["--version"])
    assert "ramen-bench 0.1.0" in capsys.readouterr().out
