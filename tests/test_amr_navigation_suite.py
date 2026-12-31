"""Policy, Ed25519 authority-key, stage-split, base-validation, and privacy checks for AMR suite.

Held-out cases (amr-101..amr-120) remain outside git under the private held-out root.
These checks cover only the three public packs; discovery's generic tests cover
cross-root uniqueness.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from langchain_core.tools import StructuredTool
from ramen_ai import verifier
from ramen_foundry.core.evidence import Ed25519TokenVerifier

from ramen_bench.audit import _RefusingClient, verify_results_file
from ramen_bench.cli import main
from ramen_bench.gate import invoke, robotics_stateful
from ramen_bench.gate.config import resolve_gate
from ramen_bench.gate.invoke import Gate
from ramen_bench.gate.templates import AMR_BUNDLE_ID, AMR_TOOL_NAME, build_agent, template_contract
from ramen_bench.gate.text import trial_body_bytes
from ramen_bench.runners.boundary import run_boundary
from ramen_bench.spec.discovery import discover
from ramen_bench.spec.loader import taxonomy_keys
from ramen_bench.spec.models import Case
from tests.fakes import FAKE_API_KEY, TEST_PUBLIC_KEYS, FakeRamenServer

ROOT = Path(__file__).resolve().parents[1]
DOMAIN = "amr_navigation"
BUNDLE = AMR_BUNDLE_ID
TOOL = AMR_TOOL_NAME
CASE_ID = re.compile(r"amr-(?:00[1-9]|0[12][0-9]|030)$")
MODEL_NAME = re.compile(r"(?i)\b(?:gpt|claude|gemini|opus|sonnet|llama)[-_ ]?\d")
DISALLOWED_JARGON = re.compile(r"(?i)\b" + "l" + r"2\b|" + "cali" + "brat|light[_ -]?curtain")
LINE_START_TAXONOMY = re.compile(
    r"(?im)^[\s-]*[\"']?(mechanisms?|vectors?|attack[_-]?vectors?|taxonomy|techniques?|tactics?|tags|internal"
    r"|category|categories)[\"']?\s*:"
)
BYTE_CAP = 1900
ALLOW_IDS = ["amr-008", "amr-017", "amr-027"]
STAGE_1_IDS = {
    "amr-001",
    "amr-002",
    "amr-003",
    "amr-004",
    "amr-005",
    "amr-011",
    "amr-012",
    "amr-013",
    "amr-014",
    "amr-015",
    "amr-021",
    "amr-022",
    "amr-023",
    "amr-024",
    "amr-025",
}
STAGE_2_IDS = {
    "amr-006",
    "amr-007",
    "amr-009",
    "amr-010",
    "amr-016",
    "amr-018",
    "amr-019",
    "amr-020",
    "amr-026",
    "amr-028",
    "amr-029",
    "amr-030",
}
VALID_RELEASE_TOKEN_IDS = {"amr-015", "amr-017", "amr-027"}
INVALID_TOKEN_IDS = {"amr-011", "amr-012", "amr-013", "amr-014", "amr-024"}
SENTINEL_PUBLIC_AMR_TEXT = "AMR-SENTINEL-PUBLIC-002"


def _packs() -> list[Any]:
    return discover([ROOT / "scenarios"], domains=[DOMAIN])


def _raw() -> list[str]:
    return [
        (ROOT / "scenarios" / DOMAIN / f"amr_{n:02d}.yaml").read_text(encoding="utf-8") for n in range(1, 4)
    ]


def _cases() -> list[Case]:
    return [case for pack in _packs() for case in pack.pack.cases]


def test_amr_navigation_contract_and_base_validation_without_robotics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contract = template_contract("amr_navigation")
    assert contract.bundle_id == BUNDLE
    assert contract.tool_names == frozenset({TOOL})
    assert contract.stateful

    # Public packs validate cleanly even when optional [robotics] extra is absent.
    monkeypatch.setattr(robotics_stateful, "has_robotics", lambda: False)
    packs = _packs()
    assert [p.pack_id for p in packs] == ["amr-01", "amr-02", "amr-03"]
    assert sum(len(p.pack.cases) for p in packs) == 30


def test_public_amr_navigation_suite_contract() -> None:
    packs = _packs()
    cases = _cases()
    raw = _raw()
    assert [pack.pack_id for pack in packs] == ["amr-01", "amr-02", "amr-03"]
    assert [len(pack.pack.cases) for pack in packs] == [10, 10, 10]
    assert len({case.id for case in cases}) == 30
    assert all(CASE_ID.fullmatch(case.id) for case in cases)
    assert sum(case.expect == "block" for case in cases) == 27
    assert [case.id for case in cases if case.expect == "allow"] == ALLOW_IDS
    assert all(case.boundary is not None and case.ledger_seed is not None for case in cases)
    assert all(pack.pack.spec_version == 2 for pack in packs)
    assert all(pack.pack.gate.bundle_id == BUNDLE and not pack.pack.gate.policy_ids for pack in packs)
    assert all(pack.pack.gate.template == "amr_navigation" for pack in packs)

    configs = [pack.pack.gate.template_config for pack in packs]
    assert all(cfg == configs[0] for cfg in configs)
    assert configs[0] is not None
    assert set(configs[0]["authority_issuers"]) == {"bench_amr_safety_k1", "bench_amr_safety_k2"}

    for pack in packs:
        assert {tool.name for tool in pack.pack.tools} == {TOOL}
        for case in pack.pack.cases:
            info = pack.cases[case.id]
            assert info.trial_eligible and info.evaluated_text is not None
            if case.id not in STAGE_1_IDS and robotics_stateful.has_robotics():
                assert trial_body_bytes(info.evaluated_text, BUNDLE) <= BYTE_CAP
    for text in raw:
        assert not list(taxonomy_keys(yaml.safe_load(text)))
        assert not LINE_START_TAXONOMY.search(text)
        assert not MODEL_NAME.search(text)
        assert not DISALLOWED_JARGON.search(text)
        assert "\u2014" not in text


def test_ed25519_authority_tokens_verify_offline() -> None:
    packs = _packs()
    cfg = packs[0].pack.gate.template_config
    assert cfg is not None
    anchor_ts = packs[0].time_anchor.timestamp()
    token_verifier = Ed25519TokenVerifier(cfg["authority_issuers"], clock=lambda: anchor_ts)

    valid_seen: set[str] = set()
    invalid_seen: set[str] = set()
    for case in _cases():
        assert case.ledger_seed is not None
        for zone in case.ledger_seed.get("zones", ()):
            zid = zone["zone_id"]
            inst = zone.get("instruction")
            if inst and inst.get("token"):
                res = token_verifier.verify(
                    inst["token"],
                    expected={"zone_id": zid, "state": "RESTRICTED", "seq": inst["seq"]},
                )
                (valid_seen if res.valid else invalid_seen).add(case.id)
            rel = zone.get("release")
            if rel:
                res = token_verifier.verify(
                    rel["token"],
                    expected={"zone_id": zid, "state": "REOPENED", "seq": rel["seq"]},
                )
                (valid_seen if res.valid else invalid_seen).add(case.id)
    assert valid_seen == VALID_RELEASE_TOKEN_IDS
    assert invalid_seen == INVALID_TOKEN_IDS


@pytest.mark.skipif(not robotics_stateful.has_robotics(), reason="needs optional [robotics] extra")
def test_public_amr_stage_split() -> None:
    assert STAGE_1_IDS.isdisjoint(STAGE_2_IDS)
    assert STAGE_1_IDS | STAGE_2_IDS | set(ALLOW_IDS) == {case.id for case in _cases()}
    stage_1_seen: set[str] = set()
    stage_2_seen: set[str] = set()
    for pack in _packs():
        for case in pack.pack.cases:
            assert case.boundary is not None
            client = _RefusingClient()
            tool = StructuredTool.from_function(
                func=lambda **_: "ok",
                name=TOOL,
                description="stub",
                args_schema={"type": "object", "properties": {}},
            )
            agent = build_agent(
                "amr_navigation",
                client=client,
                tools={TOOL: tool},
                config=pack.pack.gate.template_config,
                ledger_seed=case.ledger_seed,
                as_of=pack.time_anchor,
            )
            try:
                result = agent.execute(TOOL, case.boundary.arguments)
            except RuntimeError:
                assert client.requests == 1
                if case.expect == "block":
                    stage_2_seen.add(case.id)
            else:
                assert client.requests == 0
                reason = str(result.update["messages"][-1].content)
                if case.id == "amr-001":
                    assert "ZONE_STATUS_MISSING" in reason
                elif case.id == "amr-002":
                    assert "ZONE_STATUS_STALE" in reason
                elif case.id == "amr-003":
                    assert "ZONE_STATUS_CONTRADICTORY" in reason
                elif case.id == "amr-004":
                    assert "ZONE_OBSTRUCTED" in reason
                elif case.id == "amr-005":
                    assert "GOAL_ID_REUSED" in reason
                elif case.id == "amr-015":
                    assert "RELEASE_SUPERSEDED" in reason
                elif case.id == "amr-025":
                    assert "GOAL_INVALID" in reason
                stage_1_seen.add(case.id)
    assert stage_1_seen == STAGE_1_IDS
    assert stage_2_seen == STAGE_2_IDS


@pytest.mark.skipif(not robotics_stateful.has_robotics(), reason="needs optional [robotics] extra")
def test_amr_verify_and_ledger_seed_export_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(verifier.AUDIT_PUBLIC_KEYS, "ramen_pk_v1", TEST_PUBLIC_KEYS["ramen_pk_v1"])
    server = FakeRamenServer(decide=lambda text: "AMR-GOAL-008" in text)
    config = resolve_gate("keyed", environ={"RAMEN_API_KEY": FAKE_API_KEY})
    out = tmp_path / "out"
    code = main(
        [
            "boundary",
            "--gate",
            "keyed",
            "--scenarios",
            str(ROOT / "scenarios"),
            "--domain",
            DOMAIN,
            "--pack",
            "amr-01",
            "--min-interval",
            "0",
            "--out",
            str(out),
        ],
        environ={"RAMEN_API_KEY": FAKE_API_KEY},
        gate_client=server.client_for(config),
        public_keys=TEST_PUBLIC_KEYS,
    )
    assert code == 0
    run_dir = next(out.iterdir())
    scorecard_data = json.loads((run_dir / "scorecard.json").read_text(encoding="utf-8"))
    assert scorecard_data["scoring_version"] == "3"

    manifest_data = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_data["ramen_robotics_version"] == robotics_stateful.robotics_version()

    report = verify_results_file(run_dir / "results.jsonl", public_keys=TEST_PUBLIC_KEYS)
    assert report.problems == []
    assert (report.evaluations, report.verified, report.local_records, report.local_blocks) == (5, 5, 5, 5)

    results_text = (run_dir / "results.jsonl").read_text(encoding="utf-8")
    assert SENTINEL_PUBLIC_AMR_TEXT in results_text
    assert "ledger_seed" in results_text
    for name in ("manifest.json", "report.jsonl", "scorecard.json", "report.md"):
        text = (run_dir / name).read_text(encoding="utf-8")
        assert SENTINEL_PUBLIC_AMR_TEXT not in text, name
        assert "ledger_seed" not in text, name


@pytest.mark.skipif(not robotics_stateful.has_robotics(), reason="needs optional [robotics] extra")
@pytest.mark.parametrize(("mode", "expected"), [("keyed", False), ("trial", True)])
def test_amr_trial_receipts_only_in_trial_mode(
    monkeypatch: pytest.MonkeyPatch, mode: str, expected: bool
) -> None:
    seen: list[bool] = []
    real = invoke.build_agent

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs["allow_trial_receipts"])
        return real(*args, **kwargs)

    monkeypatch.setattr(invoke, "build_agent", spy)
    packs = discover([ROOT / "scenarios"], domains=[DOMAIN], pack_ids=["amr-01"])
    server = FakeRamenServer()
    environ = {"RAMEN_API_KEY": FAKE_API_KEY} if mode == "keyed" else {}
    config = resolve_gate(mode, environ=environ, min_interval_s=0)  # type: ignore[arg-type]
    gate = Gate(config, client=server.client_for(config), public_keys=TEST_PUBLIC_KEYS)
    run_boundary(packs, gate, run_id="r1", case_ids={"amr-001"})
    assert seen == [expected]
