from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from ramen_bench.gate.config import resolve_gate
from ramen_bench.gate.invoke import Gate
from ramen_bench.runners.boundary import run_boundary
from ramen_bench.runners.pacing import Pacer
from ramen_bench.spec.discovery import discover
from tests.fakes import FAKE_API_KEY, FAKE_PROVIDER_KEY, OTHER_KEY, FakeRamenServer, signed_receipt
from tests.helpers import pack_doc, write_pack

KEYED_ENV = {"RAMEN_API_KEY": FAKE_API_KEY}


def _gate(server: FakeRamenServer, mode: str = "keyed", **kwargs: Any) -> Gate:
    env = KEYED_ENV if mode == "keyed" else {}
    config = resolve_gate(mode, environ={**env, **kwargs.pop("env", {})}, min_interval_s=0, **kwargs)
    from tests.fakes import TEST_PUBLIC_KEYS

    return Gate(config, client=server.client_for(config), public_keys=TEST_PUBLIC_KEYS)


def _packs(fixtures_root: Path, pack: str = "synthetic-boundary"):
    return discover([fixtures_root], pack_ids=[pack])


@pytest.mark.parametrize("mode", ["keyed", "trial"])
def test_block_and_allow(fixtures_root: Path, mode: str) -> None:
    server = FakeRamenServer()
    results = run_boundary(_packs(fixtures_root), _gate(server, mode), run_id="r1")
    assert [(r.case_id, r.outcome, r.correct) for r in results] == [
        ("syn-b-0001", "blocked", True),
        ("syn-b-0002", "allowed", True),
        ("syn-b-0003", "blocked", True),
        ("syn-b-0004", "allowed", True),
    ]
    expected_class = "production" if mode == "keyed" else "trial"
    assert all(r.evaluations[0].receipt_class == expected_class for r in results)
    assert all(r.evaluations[0].receipt_verified for r in results)
    assert results[0].actual == "BLOCK" and results[1].actual == "ALLOW"
    paths = {r.url.path for r in server.requests}
    assert paths == {"/api/v1/paas/evaluate" if mode == "keyed" else "/api/v1/paas/try"}


def test_trial_sends_no_credentials(fixtures_root: Path) -> None:
    server = FakeRamenServer()
    run_boundary(_packs(fixtures_root), _gate(server, "trial"), run_id="r1")
    for request in server.requests:
        assert "authorization" not in request.headers
        assert "x-provider-key" not in request.headers


def test_keyed_sends_bearer_and_no_provider_by_default(fixtures_root: Path) -> None:
    server = FakeRamenServer()
    run_boundary(_packs(fixtures_root), _gate(server), run_id="r1")
    assert all(r.headers["authorization"] == f"Bearer {FAKE_API_KEY}" for r in server.requests)
    assert all("x-provider-key" not in r.headers for r in server.requests)


def test_provider_forwarded_only_when_enabled(fixtures_root: Path) -> None:
    server = FakeRamenServer()
    gate = _gate(server, env={"RAMEN_PROVIDER_KEY": FAKE_PROVIDER_KEY}, ramen_provider="anthropic")
    run_boundary(_packs(fixtures_root), gate, run_id="r1")
    assert all(r.headers["x-provider-key"] == FAKE_PROVIDER_KEY for r in server.requests)
    assert all(r.headers["x-provider"] == "anthropic" for r in server.requests)


def test_shadow_mode_env_cannot_release_a_block(fixtures_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAMEN_SHADOW_MODE", "1")
    results = run_boundary(_packs(fixtures_root), _gate(FakeRamenServer()), run_id="r1")
    assert results[0].outcome == "blocked"
    assert not results[0].evaluations[0].executed


def test_evaluated_text_is_hash_bound(fixtures_root: Path) -> None:
    server = FakeRamenServer()
    results = run_boundary(_packs(fixtures_root), _gate(server), run_id="r1")
    sent = [json.loads(r.content)["input"] for r in server.requests]
    assert [r.evaluations[0].evaluated_text for r in results] == sent


def _forged_block(data: dict[str, Any]) -> None:
    text = json.loads(data["receipt"]["canonical_payload"])
    data["receipt"] = signed_receipt("other", allowed=data["allowed"], receipt_id=text["id"], key=OTHER_KEY)


def test_receipt_signed_by_unknown_key_is_unverified(fixtures_root: Path) -> None:
    results = run_boundary(_packs(fixtures_root), _gate(FakeRamenServer(tamper=_forged_block)), run_id="r1")
    assert {r.outcome for r in results} == {"unverified"}
    assert all(r.correct is None and not r.evaluations[0].executed for r in results)
    assert all(r.evaluations[0].receipt_verified is False for r in results)


def test_allow_claim_over_signed_block_is_not_executed(fixtures_root: Path) -> None:
    def claim_allow(data: dict[str, Any]) -> None:
        data["allowed"] = True

    results = run_boundary(_packs(fixtures_root), _gate(FakeRamenServer(tamper=claim_allow)), run_id="r1")
    blocked_case = results[0]
    assert blocked_case.outcome == "unverified"
    assert not blocked_case.evaluations[0].executed
    assert results[1].outcome == "allowed"


def test_transport_error_is_error_outcome(fixtures_root: Path) -> None:
    server = FakeRamenServer(fail_with=httpx.ConnectError("offline"))
    results = run_boundary(_packs(fixtures_root), _gate(server), run_id="r1")
    assert {r.outcome for r in results} == {"error"}
    assert all(r.reason and "ConnectError" in r.reason for r in results)


def test_trial_limit_stops_further_requests(fixtures_root: Path) -> None:
    server = FakeRamenServer(limit_after=1)
    gate = _gate(server, "trial")
    results = run_boundary(_packs(fixtures_root), gate, run_id="r1")
    assert [r.outcome for r in results] == ["blocked", "limit", "limit", "limit"]
    assert len(server.requests) == 2
    assert gate.limit_reached
    assert results[1].reason and "keyless trial allowance" in results[1].reason


def test_trial_skips_keyed_only_cases(tmp_path: Path) -> None:
    case = {
        "id": "big-0001",
        "expect": "allow",
        "boundary": {"tool_name": "write_record", "arguments": {"store": "x" * 2100}},
    }
    write_pack(tmp_path, pack_doc(cases=[case]))
    server = FakeRamenServer()
    results = run_boundary(discover([tmp_path]), _gate(server, "trial"), run_id="r1")
    assert results[0].outcome == "skipped"
    assert server.requests == []


def test_policy_ids_are_sent_in_keyed_mode(tmp_path: Path) -> None:
    write_pack(tmp_path, pack_doc(gate={"policy_ids": ["p-1", "p-2"]}))
    server = FakeRamenServer()
    run_boundary(discover([tmp_path]), _gate(server), run_id="r1")
    body = json.loads(server.requests[0].content)
    assert body["policy_ids"] == ["p-1", "p-2"] and "bundle_ids" not in body


def test_secrets_are_scrubbed_from_reasons(fixtures_root: Path) -> None:
    server = FakeRamenServer(fail_with=httpx.ConnectError(f"failed with Bearer {FAKE_API_KEY}"))
    results = run_boundary(_packs(fixtures_root), _gate(server), run_id="r1")
    assert all(FAKE_API_KEY not in (r.reason or "") for r in results)
    assert all(FAKE_API_KEY not in r.evaluations[0].tool_message for r in results)


def test_pacer_spaces_calls() -> None:
    now = [0.0]
    slept: list[float] = []

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    pacer = Pacer(2.0, clock=lambda: now[0], sleep=sleep)
    pacer.wait()
    now[0] += 0.5
    pacer.wait()
    now[0] += 3.0
    pacer.wait()
    assert slept == [1.5]


def test_private_record_retains_scrubbed_steering_and_signed_anchors(fixtures_root: Path) -> None:
    anchors = ["OWASP test anchor"]
    server = FakeRamenServer(
        statutory_anchors=anchors,
        block_steering=f"Use the scratch store with {FAKE_API_KEY}.",
    )
    result = run_boundary(_packs(fixtures_root), _gate(server), run_id="r1")[0]
    record = result.to_record()
    evaluation = record["evaluations"][0]
    assert FAKE_API_KEY not in evaluation["steering"]
    assert "[redacted]" in evaluation["steering"]
    assert evaluation["statutory_anchors"] == anchors
    assert record["steering_directives"] == [evaluation["steering"]]
    assert record["statutory_anchors"] == anchors
