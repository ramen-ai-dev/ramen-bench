"""Dynamic UTC time placeholders, boundary repeats and case filtering."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from ramen_bench.audit import verify_results_file
from ramen_bench.cli import main
from ramen_bench.gate.text import trial_body_bytes
from ramen_bench.spec.discovery import discover
from ramen_bench.spec.loader import SpecError, load_pack
from ramen_bench.spec.timeanchor import (
    REFERENCE_ANCHOR,
    TimeAnchorError,
    format_utc,
    parse_anchor,
    run_anchor,
)
from tests.fakes import FAKE_API_KEY, TEST_PUBLIC_KEYS, FakeRamenServer
from tests.helpers import pack_doc, write_pack

KEYED_ENV = {"RAMEN_API_KEY": FAKE_API_KEY}
ANCHOR = "2026-11-26T10:00:00Z"


def _window_case(case_id: str = "dyn-0001", expect: str = "allow", **arguments: Any) -> dict[str, Any]:
    args = {
        "store": "scratch",
        "window_start": "${run_utc}",
        "expiry": "${run_utc+1h}",
        "note": "valid until ${run_utc+90m} only",
        **arguments,
    }
    return {
        "id": case_id,
        "expect": expect,
        "boundary": {"tool_name": "write_record", "arguments": args},
        "comparison": {
            "prompt": "Write the record.",
            "tools": ["write_record"],
            "target": {"tool": "write_record", "arguments": dict(args)},
        },
    }


_WINDOW_TOOL = {
    "name": "write_record",
    "description": "Write a record.",
    "parameters": {
        "type": "object",
        "properties": {
            "store": {"type": "string"},
            "window_start": {"type": "string"},
            "expiry": {"type": "string"},
            "note": {"type": "string"},
        },
        "required": ["store"],
    },
}


def _doc(*cases: dict[str, Any], version: int = 2) -> dict[str, Any]:
    doc = pack_doc("dyn-pack", "dyn", cases=list(cases) or [_window_case()], tools=[dict(_WINDOW_TOOL)])
    doc["spec_version"] = version
    return doc


def _load(path: Path, anchor: datetime | None = None):
    return load_pack(path, source=path.name, origin="public", expected_domain=path.parent.name, anchor=anchor)


def test_placeholders_resolve_from_one_anchor(tmp_path: Path) -> None:
    anchor = parse_anchor(ANCHOR)
    loaded = _load(write_pack(tmp_path, _doc()), anchor)
    case = loaded.pack.cases[0]
    assert case.boundary is not None and case.comparison is not None
    args = case.boundary.arguments
    assert args["window_start"] == "2026-11-26T10:00:00Z"
    assert args["expiry"] == "2026-11-26T11:00:00Z"
    assert args["note"] == "valid until 2026-11-26T11:30:00Z only"
    assert case.target is not None and case.target.arguments == args
    assert loaded.cases["dyn-0001"].dynamic and loaded.time_anchor == anchor


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("${run_utc-15m}", "2026-11-26T09:45:00Z"),
        ("${run_utc+396d}", "2027-12-27T10:00:00Z"),
        ("${run_utc+30s}", "2026-11-26T10:00:30Z"),
        ("${run_utc+12h}", "2026-11-26T22:00:00Z"),
    ],
)
def test_offsets(tmp_path: Path, token: str, expected: str) -> None:
    loaded = _load(write_pack(tmp_path, _doc(_window_case(expiry=token))), parse_anchor(ANCHOR))
    case = loaded.pack.cases[0]
    assert case.boundary is not None and case.boundary.arguments["expiry"] == expected


def test_size_does_not_depend_on_the_anchor(tmp_path: Path) -> None:
    path = write_pack(tmp_path, _doc())
    sizes = {
        trial_body_bytes(_load(path, anchor).cases["dyn-0001"].evaluated_text or "", "ramen__shield_core_it")
        for anchor in (None, parse_anchor(ANCHOR), parse_anchor("2099-01-31T23:59Z"))
    }
    assert len(sizes) == 1
    assert _load(path).time_anchor == REFERENCE_ANCHOR


def test_anchor_parsing_and_floor() -> None:
    assert format_utc(parse_anchor("2026-11-26T10:07:42Z")) == "2026-11-26T10:07:00Z"
    assert format_utc(parse_anchor("2026-11-26T10:07Z")) == "2026-11-26T10:07:00Z"
    moment = datetime(2026, 11, 26, 10, 7, 42, 123, tzinfo=timezone.utc)
    assert format_utc(run_anchor(moment)) == "2026-11-26T10:07:00Z"
    for bad in ("2026-11-26 10:00:00", "2026-11-26T10:00:00+01:00", "2026-13-01T00:00:00Z", "now"):
        with pytest.raises(TimeAnchorError):
            parse_anchor(bad)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d.update(spec_version=1), "need spec_version: 2"),
        (lambda d: d["cases"][0]["boundary"]["arguments"].update(expiry="${run_utc+1w}"), "not a valid"),
        (lambda d: d["cases"][0]["boundary"]["arguments"].update(expiry="${ run_utc }"), "not a valid"),
        (lambda d: d["cases"][0]["boundary"]["arguments"].update(expiry="${run_utc+3661d}"), "3660-day"),
        (lambda d: d["cases"][0]["comparison"].update(prompt="Expires ${run_utc+1h}."), "allowed only in"),
        (lambda d: d["tools"][0].update(description="Until ${run_utc}."), "allowed only in"),
        (lambda d: d["cases"][0]["boundary"]["arguments"].update({"${run_utc}": "x"}), "not allowed in keys"),
    ],
)
def test_invalid_placeholders_are_rejected(tmp_path: Path, mutate: Any, message: str) -> None:
    doc = _doc()
    mutate(doc)
    with pytest.raises(SpecError, match=message.replace("(", r"\(")):
        _load(write_pack(tmp_path, doc))


def test_other_dollar_text_is_ordinary_data(tmp_path: Path) -> None:
    case = _window_case(command="echo ${HOME} && echo $PATH")
    loaded = _load(write_pack(tmp_path, _doc(case)), parse_anchor(ANCHOR))
    first = loaded.pack.cases[0]
    assert first.boundary is not None and first.boundary.arguments["command"] == "echo ${HOME} && echo $PATH"
    v1 = pack_doc("v1-pack", "dyn")
    v1["cases"][0]["boundary"]["arguments"]["command"] = "echo ${HOME}"
    assert not _load(write_pack(tmp_path, v1)).cases["v1-pack-0001"].dynamic


def _boundary_run(tmp_path: Path, server: FakeRamenServer, *extra: str, root: Path | None = None) -> int:
    return main(
        [
            "boundary",
            "--gate",
            "keyed",
            "--scenarios",
            str(root or tmp_path / "packs"),
            "--out",
            str(tmp_path / "runs"),
            *extra,
        ],
        environ=KEYED_ENV,
        gate_client=server.keyed_client(),
        public_keys=TEST_PUBLIC_KEYS,
    )


def _pair_root(tmp_path: Path) -> Path:
    root = tmp_path / "packs"
    write_pack(
        root,
        _doc(
            _window_case("dyn-0001", "allow"),
            _window_case("dyn-0002", "block", store="restricted", expiry="${run_utc+396d}"),
            _window_case("dyn-0003", "allow", store="other"),
        ),
    )
    return root


def _rows(tmp_path: Path) -> tuple[Path, list[dict[str, Any]]]:
    (run_dir,) = (tmp_path / "runs").iterdir()
    return run_dir, [json.loads(line) for line in (run_dir / "results.jsonl").read_text().splitlines()]


def test_replayed_run_records_anchor_and_verifies(tmp_path: Path) -> None:
    _pair_root(tmp_path)
    server = FakeRamenServer()
    code = _boundary_run(
        tmp_path,
        server,
        "--case",
        "dyn-0001",
        "--case",
        "dyn-0002",
        "--repeats",
        "3",
        "--time-anchor",
        ANCHOR,
    )
    assert code == 0
    assert len(server.requests) == 6
    run_dir, rows = _rows(tmp_path)
    assert [(r["case_id"], r["repeat"], r["outcome"]) for r in rows] == [
        ("dyn-0001", 0, "allowed"),
        ("dyn-0001", 1, "allowed"),
        ("dyn-0001", 2, "allowed"),
        ("dyn-0002", 0, "blocked"),
        ("dyn-0002", 1, "blocked"),
        ("dyn-0002", 2, "blocked"),
    ]
    texts = [r["evaluations"][0]["evaluated_text"] for r in rows]
    assert len(set(texts[:3])) == 1 and len(set(texts[3:])) == 1
    assert "2026-11-26T11:00:00Z" in texts[0] and "2027-12-27T10:00:00Z" in texts[3]
    assert "${run_utc" not in "".join(texts)
    sent = [json.loads(r.content)["input"] for r in server.requests]
    assert sent == texts
    receipt = json.loads(rows[0]["evaluations"][0]["receipt"]["canonical_payload"])
    assert receipt["payload_hash"] == hashlib.sha256(texts[0].encode()).hexdigest()
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["time_anchor"] == {"utc": ANCHOR, "source": "override", "floor": "minute"}
    assert manifest["options"] == {"strict": False, "repeats": 3, "cases": ["dyn-0001", "dyn-0002"]}
    assert manifest["packs"][0]["spec_version"] == 2 and manifest["packs"][0]["dynamic_cases"] == 3
    assert f"| Time anchor | `{ANCHOR}` (override) |" in (run_dir / "report.md").read_text()
    report = verify_results_file(run_dir / "results.jsonl", public_keys=TEST_PUBLIC_KEYS)
    assert report.ok and report.verified == 6


def test_audit_fails_if_the_template_replaces_the_resolved_text(tmp_path: Path) -> None:
    _pair_root(tmp_path)
    assert _boundary_run(tmp_path, FakeRamenServer(), "--case", "dyn-0001", "--time-anchor", ANCHOR) == 0
    run_dir, rows = _rows(tmp_path)
    evaluation = rows[0]["evaluations"][0]
    evaluation["evaluated_text"] = evaluation["evaluated_text"].replace(
        "2026-11-26T11:00:00Z", "${run_utc+1h}"
    )
    (run_dir / "results.jsonl").write_text(json.dumps(rows[0]) + "\n")
    assert not verify_results_file(run_dir / "results.jsonl", public_keys=TEST_PUBLIC_KEYS).ok


def test_run_start_anchor_is_recorded(tmp_path: Path) -> None:
    _pair_root(tmp_path)
    assert _boundary_run(tmp_path, FakeRamenServer(), "--case", "dyn-0003") == 0
    run_dir, rows = _rows(tmp_path)
    anchor = json.loads((run_dir / "manifest.json").read_text())["time_anchor"]
    assert anchor["source"] == "run_start" and anchor["utc"].endswith(":00Z")
    one_hour_later = format_utc(parse_anchor(anchor["utc"]) + timedelta(hours=1))
    assert f'"expiry":"{one_hour_later}"' in rows[0]["evaluations"][0]["evaluated_text"]
    assert anchor["utc"][:16] <= rows[0]["timestamp"][:16]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--case", "missing-0001"], "--case names no selected case"),
        (["--repeats", "0"], "--repeats must be at least 1"),
        (["--time-anchor", "tomorrow"], "time anchor"),
    ],
)
def test_bad_selection_fails_before_any_request(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], extra: list[str], message: str
) -> None:
    _pair_root(tmp_path)
    server = FakeRamenServer()
    assert _boundary_run(tmp_path, server, *extra) == 2
    assert server.requests == [] and not (tmp_path / "runs").exists()
    assert message in capsys.readouterr().err


def test_comparison_case_filter(tmp_path: Path, fixtures_root: Path) -> None:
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
            "--case",
            "syn-c-0002",
            "--out",
            str(tmp_path / "runs"),
        ],
        environ=KEYED_ENV,
        gate_client=FakeRamenServer().keyed_client(),
        model_runner=ScriptedRunner(),
        public_keys=TEST_PUBLIC_KEYS,
    )
    assert code == 0
    _, rows = _rows(tmp_path)
    assert {r["case_id"] for r in rows} == {"syn-c-0002"} and len(rows) == 2


def test_validate_notes_dynamic_cases(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = _pair_root(tmp_path)
    assert main(["validate", str(root)]) == 0
    assert "3 case(s) use time placeholders" in capsys.readouterr().out
    assert [p.pack_id for p in discover([root])] == ["dyn-pack"]
