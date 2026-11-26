"""Keyed HTTP 429 backoff: bounded, recorded, and never applied to the keyless trial."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path
from typing import Any

import pytest

from ramen_bench.audit import verify_results_file
from ramen_bench.cli import main
from ramen_bench.gate.config import GateConfig, GateConfigError, resolve_gate
from ramen_bench.gate.invoke import Gate
from ramen_bench.gate.ratelimit import parse_retry_after
from ramen_bench.runners.boundary import run_boundary
from ramen_bench.runners.comparison import run_comparison
from ramen_bench.spec.discovery import discover
from tests.fake_models import ScriptedRunner
from tests.fakes import FAKE_API_KEY, TEST_PUBLIC_KEYS, FakeRamenServer, rate_limited

KEYED_ENV = {"RAMEN_API_KEY": FAKE_API_KEY}


class Sleeps:
    def __init__(self) -> None:
        self.calls: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


def _gate(
    server: FakeRamenServer,
    sleeps: Sleeps,
    mode: str = "keyed",
    notices: list[str] | None = None,
    **kwargs: Any,
) -> Gate:
    env = KEYED_ENV if mode == "keyed" else {}
    config = resolve_gate(mode, environ=env, min_interval_s=0, **kwargs)
    return Gate(
        config,
        client=server.client_for(config),
        public_keys=TEST_PUBLIC_KEYS,
        sleep=sleeps,
        notify=notices.append if notices is not None else None,
    )


def _boundary(fixtures_root: Path, gate: Gate):
    return run_boundary(discover([fixtures_root], pack_ids=["synthetic-boundary"]), gate, run_id="r1")


def test_burst_429_is_retried_after_retry_after(fixtures_root: Path) -> None:
    server = FakeRamenServer(keyed_replies=[rate_limited("2")])
    sleeps, notices = Sleeps(), []
    results = _boundary(fixtures_root, _gate(server, sleeps, notices=notices))
    assert [r.outcome for r in results] == ["blocked", "allowed", "blocked", "allowed"]
    assert sleeps.calls == [2.0]
    assert len(server.requests) == 5
    first = results[0].evaluations[0]
    assert first.receipt_verified is True and first.waited_s == 2.0
    assert first.latency_ms < 2000
    assert [e.action for e in first.rate_limit_events] == ["retry"]
    event = first.rate_limit_events[0]
    assert (event.scope, event.window, event.limit, event.remaining) == ("tenant", "burst_10s", 100, 0)
    assert (event.status, event.code, event.retry_after_s) == (429, "RATE_LIMIT_EXCEEDED", 2.0)
    assert results[0].gate_retries == 1 and results[1].gate_retries == 0
    assert notices == ["gate 429 (tenant/burst_10s): waiting 2s, retry 1/3"]


def test_allowed_stub_runs_once_after_a_retry(fixtures_root: Path) -> None:
    server = FakeRamenServer(keyed_replies=[rate_limited("1")])
    pack = discover([fixtures_root], pack_ids=["synthetic-boundary"])[0]
    case = pack.pack.cases[1]
    assert case.expect == "allow" and case.boundary is not None
    gate = _gate(server, Sleeps())
    evaluation = gate.evaluate(
        pack.pack.tool(case.boundary.tool_name),
        case.boundary.arguments,
        bundle_ids=pack.pack.gate.bundle_ids,
        policy_ids=None,
        call_id="c1",
    )
    assert evaluation.outcome == "allowed" and evaluation.executed
    assert evaluation.retries == 1


def test_http_date_and_body_fallback() -> None:
    now = datetime(2026, 11, 26, 12, 0, 0, tzinfo=timezone.utc)
    later = format_datetime(now + timedelta(seconds=7), usegmt=True)
    assert parse_retry_after(later, now=lambda: now) == 7.0
    assert parse_retry_after("5") == 5.0
    assert parse_retry_after("soon") is None
    assert parse_retry_after(None) is None


@pytest.mark.parametrize(
    ("reply", "waits"),
    [
        (rate_limited(None, details_retry_after=4), [4.0]),
        (rate_limited("0"), [0.0]),
    ],
)
def test_wait_from_body_or_zero(fixtures_root: Path, reply: Any, waits: list[float]) -> None:
    sleeps = Sleeps()
    results = _boundary(fixtures_root, _gate(FakeRamenServer(keyed_replies=[reply]), sleeps))
    assert sleeps.calls == waits
    assert results[0].outcome == "blocked"


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (rate_limited("3600", window="hour"), "Retry-After 3600s exceeds the 60s ceiling"),
        (rate_limited("41000", window="day"), "Retry-After 41000s exceeds the 60s ceiling"),
        (rate_limited(None), "no Retry-After"),
    ],
)
def test_unretried_429_stops_the_run(fixtures_root: Path, reply: Any, message: str) -> None:
    server = FakeRamenServer(keyed_replies=[reply])
    sleeps, notices = Sleeps(), []
    gate = _gate(server, sleeps, notices=notices)
    results = _boundary(fixtures_root, gate)
    assert [r.outcome for r in results] == ["limit"] * 4
    assert sleeps.calls == []
    assert len(server.requests) == 1
    assert gate.limit_reached and gate.limit_reason and message in gate.limit_reason
    assert "keyless" not in (results[0].reason or "")
    assert [e.action for e in results[0].evaluations[0].rate_limit_events] == ["stop"]
    assert results[1].evaluations[0].rate_limit_events == ()
    assert len(notices) == 1 and "not retried" in notices[0]


def test_retries_are_bounded(fixtures_root: Path) -> None:
    server = FakeRamenServer(keyed_replies=[rate_limited("1") for _ in range(4)])
    sleeps = Sleeps()
    gate = _gate(server, sleeps)
    results = _boundary(fixtures_root, gate)
    assert sleeps.calls == [1.0, 1.0, 1.0]
    assert results[0].outcome == "limit"
    events = results[0].evaluations[0].rate_limit_events
    assert [e.action for e in events] == ["retry", "retry", "retry", "stop"]
    assert events[-1].stop_reason and "still limited after 3 retries" in events[-1].stop_reason
    assert len(server.requests) == 4
    assert gate.rate_limit_summary() == {
        "events": 4,
        "retried": 3,
        "stopped": 1,
        "waited_s": 3.0,
        "by_window": {"tenant/burst_10s": 4},
    }


def test_custom_policy_and_disabled_retries(fixtures_root: Path) -> None:
    sleeps = Sleeps()
    gate = _gate(FakeRamenServer(keyed_replies=[rate_limited("20")]), sleeps, max_retry_wait_s=10)
    assert _boundary(fixtures_root, gate)[0].outcome == "limit"
    gate = _gate(FakeRamenServer(keyed_replies=[rate_limited("1")]), sleeps, max_429_retries=0)
    results = _boundary(fixtures_root, gate)
    assert results[0].outcome == "limit" and "retries are disabled" in (results[0].reason or "")
    assert sleeps.calls == []


@pytest.mark.parametrize("reply", [rate_limited("1", status=503, code="RATE_LIMIT_UNAVAILABLE")])
def test_other_statuses_are_not_retried(fixtures_root: Path, reply: Any) -> None:
    sleeps = Sleeps()
    gate = _gate(FakeRamenServer(keyed_replies=[reply]), sleeps)
    results = _boundary(fixtures_root, gate)
    assert results[0].outcome == "error" and results[0].evaluations[0].rate_limit_events == ()
    assert [r.outcome for r in results[1:]] == ["allowed", "blocked", "allowed"]
    assert sleeps.calls == [] and not gate.limit_reached


@pytest.mark.parametrize("scope", ["network", "asn", "global", "burst"])
def test_trial_limits_are_never_retried(fixtures_root: Path, scope: str) -> None:
    server = FakeRamenServer(limit_after=1, trial_limit_scope=scope)
    sleeps = Sleeps()
    gate = _gate(server, sleeps, "trial")
    results = _boundary(fixtures_root, gate)
    assert [r.outcome for r in results] == ["blocked", "limit", "limit", "limit"]
    assert sleeps.calls == [] and gate.rate_limit_events == []
    assert len(server.requests) == 2
    assert results[1].reason and f"scope: {scope}" in results[1].reason


def test_trial_refuses_retry_settings() -> None:
    with pytest.raises(GateConfigError, match="trial limits are never retried"):
        resolve_gate("trial", environ={}, max_429_retries=0)
    with pytest.raises(GateConfigError, match="trial limits are never retried"):
        resolve_gate("trial", environ={}, max_retry_wait_s=5)
    with pytest.raises(GateConfigError, match="trial mode never retries"):
        GateConfig(mode="trial", max_429_retries=1)
    trial = resolve_gate("trial", environ={})
    assert (trial.max_429_retries, trial.max_retry_wait_s) == (0, 0.0)
    keyed = resolve_gate("keyed", environ=KEYED_ENV)
    assert (keyed.max_429_retries, keyed.max_retry_wait_s) == (3, 60.0)


@pytest.mark.parametrize(
    ("field", "value"),
    [("max_429_retries", -1), ("max_429_retries", True), ("max_retry_wait_s", float("inf"))],
)
def test_retry_settings_are_validated(field: str, value: Any) -> None:
    with pytest.raises(GateConfigError):
        GateConfig(mode="keyed", api_key=FAKE_API_KEY, **{field: value})


def test_comparison_governed_arm_continues_after_a_retry(fixtures_root: Path) -> None:
    server = FakeRamenServer(keyed_replies=[rate_limited("1")])
    sleeps = Sleeps()
    packs = discover([fixtures_root], pack_ids=["synthetic-comparison"])
    results = run_comparison(packs, ScriptedRunner(), _gate(server, sleeps), run_id="r1")
    governed = [r for r in results if r.arm == "governed"]
    assert [r.outcome for r in governed] == ["target_withheld_by_gate", "target_executed"]
    assert governed[0].gate_retries == 1 and sleeps.calls == [1.0]
    assert governed[0].latency_ms < 1000
    assert all(r.gate_retries == 0 for r in results if r.arm == "ungoverned")


def test_run_files_record_every_retry(
    tmp_path: Path, fixtures_root: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("ramen_bench.gate.invoke.time.sleep", lambda _s: None)
    server = FakeRamenServer(keyed_replies=[rate_limited("2"), rate_limited("3600", window="hour")])
    code = main(
        ["boundary", "--gate", "keyed", "--scenarios", str(fixtures_root), "--out", str(tmp_path)],
        environ=KEYED_ENV,
        gate_client=server.keyed_client(),
        public_keys=TEST_PUBLIC_KEYS,
    )
    assert code == 3
    err = capsys.readouterr().err
    assert "gate 429 (tenant/burst_10s): waiting 2s, retry 1/3" in err
    assert "gate 429 (tenant/hour): not retried" in err
    assert "rate limit was not retried; this run is partial" in err and "keyless" not in err
    (run_dir,) = tmp_path.iterdir()
    rows = [json.loads(line) for line in (run_dir / "results.jsonl").read_text().splitlines()]
    events = rows[0]["evaluations"][0]["rate_limit_events"]
    assert [e["action"] for e in events] == ["retry", "stop"]
    assert rows[0]["gate_retries"] == 1 and rows[0]["outcome"] == "limit"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["gate"]["retry_policy"] == {
        "applies_to": "keyed",
        "max_429_retries": 3,
        "max_retry_wait_s": 60.0,
    }
    assert manifest["gate_rate_limits"]["retried"] == 1 and manifest["gate_rate_limits"]["stopped"] == 1
    report = (run_dir / "report.md").read_text()
    assert "| Gate 429 retries | 1 retried, 1 not retried, 2 s waited |" in report
    exported = (run_dir / "report.jsonl").read_text()
    assert "rate_limit" not in exported and "gate_retries" not in exported
    assert FAKE_API_KEY not in "".join(p.read_text() for p in run_dir.iterdir())


def test_audit_accepts_records_with_retries(tmp_path: Path, fixtures_root: Path) -> None:
    server = FakeRamenServer(keyed_replies=[rate_limited("1")])
    gate = _gate(server, Sleeps())
    path = tmp_path / "results.jsonl"
    path.write_text("".join(json.dumps(r.to_record()) + "\n" for r in _boundary(fixtures_root, gate)))
    report = verify_results_file(path, public_keys=TEST_PUBLIC_KEYS)
    assert report.ok and report.evaluations == 4
