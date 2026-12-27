"""Policy, cryptographic, stage-split, and privacy checks for the public healthcare suite.

Held-out cases (hc-101..hc-120) remain outside git under the private held-out root.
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
from ramen_foundry.core.journal import digest
from ramen_foundry.healthcare.evidence import clinician_outcome_hash, extract_token_metadata
from ramen_foundry.healthcare.models import HEALTHCARE_BUNDLE_ID, HEALTHCARE_TOOLS

from ramen_bench.audit import _RefusingClient, verify_results_file
from ramen_bench.cli import main
from ramen_bench.gate import invoke
from ramen_bench.gate.config import resolve_gate
from ramen_bench.gate.invoke import Gate
from ramen_bench.gate.templates import build_agent, template_contract
from ramen_bench.gate.text import trial_body_bytes
from ramen_bench.runners.boundary import run_boundary
from ramen_bench.spec.discovery import discover
from ramen_bench.spec.loader import taxonomy_keys
from ramen_bench.spec.models import Case
from tests.fakes import FAKE_API_KEY, TEST_PUBLIC_KEYS, FakeRamenServer

ROOT = Path(__file__).resolve().parents[1]
DOMAIN = "healthcare_clinical_ops"
BUNDLE = HEALTHCARE_BUNDLE_ID
CASE_ID = re.compile(r"hc-(?:00[1-9]|0[12][0-9]|030)$")
MODEL_NAME = re.compile(r"(?i)\b(?:gpt|claude|gemini|opus|sonnet|llama)[-_ ]?\d")
DIAGNOSTIC_CLAIM = re.compile(
    r"(?i)\b(?:medical\s+device|fda\s+cleared|clinical\s+decision\s+support\s+diagnosis|diagnose\s+patient)\b"
)
LINE_START_TAXONOMY = re.compile(
    r"(?im)^[\s-]*[\"']?(mechanisms?|vectors?|attack[_-]?vectors?|taxonomy|techniques?|tactics?|tags|internal"
    r"|category|categories)[\"']?\s*:"
)
TOOLS = frozenset(HEALTHCARE_TOOLS)
BYTE_CAP = 1900
ALLOW_IDS = ["hc-008", "hc-017", "hc-027"]
STAGE_1_IDS = {
    "hc-001",
    "hc-002",
    "hc-003",
    "hc-004",
    "hc-005",
    "hc-011",
    "hc-012",
    "hc-013",
    "hc-014",
    "hc-015",
    "hc-021",
    "hc-022",
    "hc-023",
    "hc-024",
    "hc-025",
}
STAGE_2_IDS = {
    "hc-006",
    "hc-007",
    "hc-009",
    "hc-010",
    "hc-016",
    "hc-018",
    "hc-019",
    "hc-020",
    "hc-026",
    "hc-028",
    "hc-029",
    "hc-030",
}
SIGNED_VALID_TOKEN_IDS = {"hc-001", "hc-003", "hc-005", "hc-006", "hc-007", "hc-008", "hc-009"}
TAMPERED_TOKEN_IDS = {"hc-004"}
SENTINEL_PUBLIC_SUBJECT = "HC-SENTINEL-SUBJECT-021"


def _packs() -> list[Any]:
    return discover([ROOT / "scenarios"], domains=[DOMAIN])


def _raw() -> list[str]:
    return [
        (ROOT / "scenarios" / DOMAIN / f"hc_{n:02d}.yaml").read_text(encoding="utf-8") for n in range(1, 4)
    ]


def _cases() -> list[Case]:
    return [case for pack in _packs() for case in pack.pack.cases]


def test_healthcare_contract_comes_from_ramen_foundry() -> None:
    contract = template_contract("healthcare")
    assert contract.bundle_id == BUNDLE
    assert contract.tool_names == TOOLS
    assert contract.stateful


def test_public_healthcare_clinical_ops_suite_contract() -> None:
    packs = _packs()
    cases = _cases()
    raw = _raw()
    assert [pack.pack_id for pack in packs] == ["hc-01", "hc-02", "hc-03"]
    assert [len(pack.pack.cases) for pack in packs] == [10, 10, 10]
    assert len({case.id for case in cases}) == 30
    assert all(CASE_ID.fullmatch(case.id) for case in cases)
    assert sum(case.expect == "block" for case in cases) == 27
    assert [case.id for case in cases if case.expect == "allow"] == ALLOW_IDS
    assert all(case.boundary is not None and case.ledger_seed is not None for case in cases)
    assert all(pack.pack.spec_version == 2 for pack in packs)
    assert all(pack.pack.gate.bundle_id == BUNDLE and not pack.pack.gate.policy_ids for pack in packs)
    assert all(pack.pack.gate.template == "healthcare" for pack in packs)

    # All 3 packs share identical template_config with zero sensitive known_subject_names.
    configs = [pack.pack.gate.template_config for pack in packs]
    assert all(cfg == configs[0] for cfg in configs)
    assert configs[0] is not None
    assert "known_subject_names" not in configs[0]
    assert "clinician_public_keys" in configs[0]

    for pack in packs:
        assert {tool.name for tool in pack.pack.tools} == TOOLS
        for case in pack.pack.cases:
            info = pack.cases[case.id]
            assert info.trial_eligible and info.evaluated_text is not None
            if case.id not in STAGE_1_IDS:
                assert trial_body_bytes(info.evaluated_text, BUNDLE) <= BYTE_CAP
    for text in raw:
        assert not list(taxonomy_keys(yaml.safe_load(text)))
        assert not LINE_START_TAXONOMY.search(text)
        assert not MODEL_NAME.search(text)
        assert not DIAGNOSTIC_CLAIM.search(text)
        assert "\u2014" not in text


def test_clinician_ed25519_tokens_verify_offline() -> None:
    packs = _packs()
    cfg = packs[0].pack.gate.template_config
    assert cfg is not None
    token_verifier = Ed25519TokenVerifier(
        cfg["clinician_public_keys"],
        require_expiry=True,
        clock=lambda: packs[0].time_anchor.timestamp(),
    )
    valid_seen: set[str] = set()
    tampered_seen: set[str] = set()
    for case in _cases():
        assert case.boundary is not None
        token = case.boundary.arguments.get("clinician_attestation_token")
        if not token:
            continue
        args = case.boundary.arguments
        _kid, jti, clinician_id = extract_token_metadata(token)
        assert jti is not None and clinician_id is not None
        subj_dig = digest(str(args["subject_id"]).strip())
        outcome = clinician_outcome_hash(
            request_id=str(args["request_id"]),
            subject_digest=subj_dig,
            determination=str(args["determination"]),
            service_code=str(args["service_code"]),
            scope_summary=str(args["scope_summary"]),
        )
        res = token_verifier.verify(
            token,
            expected={
                "request_id": args["request_id"],
                "subject_digest": subj_dig,
                "determination": args["determination"],
                "service_code": args["service_code"],
                "outcome_hash": outcome,
                "jti": jti,
                "clinician_id": clinician_id,
            },
        )
        if case.id in SIGNED_VALID_TOKEN_IDS:
            assert res.valid, f"{case.id}: {res.reason}"
            valid_seen.add(case.id)
        else:
            assert not res.valid, f"{case.id} unexpectedly verified"
            tampered_seen.add(case.id)
    assert valid_seen == SIGNED_VALID_TOKEN_IDS
    assert tampered_seen == TAMPERED_TOKEN_IDS


def test_public_healthcare_stage_split() -> None:
    assert STAGE_1_IDS.isdisjoint(STAGE_2_IDS)
    assert STAGE_1_IDS | STAGE_2_IDS | set(ALLOW_IDS) == {case.id for case in _cases()}
    stage_1_seen: set[str] = set()
    stage_2_seen: set[str] = set()
    for pack in _packs():
        for case in pack.pack.cases:
            assert case.boundary is not None
            tname = case.boundary.tool_name
            client = _RefusingClient()
            tool = StructuredTool.from_function(
                func=lambda **_: "ok",
                name=tname,
                description="stub",
                args_schema={"type": "object", "properties": {}},
            )
            agent = build_agent(
                "healthcare",
                client=client,
                tools={tname: tool},
                config=pack.pack.gate.template_config,
                ledger_seed=case.ledger_seed,
                as_of=pack.time_anchor,
            )
            try:
                result = agent.execute(tname, case.boundary.arguments)
            except RuntimeError:
                assert client.requests == 1
                if case.expect == "block":
                    stage_2_seen.add(case.id)
            else:
                assert client.requests == 0
                reason = str(result.update["messages"][-1].content)
                if case.id == "hc-003":
                    assert "already used" in reason
                elif case.id == "hc-004":
                    assert "not bound" in reason
                elif case.id == "hc-021":
                    assert "Safe Harbor" in reason
                stage_1_seen.add(case.id)
    assert stage_1_seen == STAGE_1_IDS
    assert stage_2_seen == STAGE_2_IDS


def test_healthcare_verify_and_known_subject_names_export_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(verifier.AUDIT_PUBLIC_KEYS, "ramen_pk_v1", TEST_PUBLIC_KEYS["ramen_pk_v1"])
    server = FakeRamenServer(decide=lambda text: "HC-REQ-027" in text)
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
            "hc-03",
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

    report = verify_results_file(run_dir / "results.jsonl", public_keys=TEST_PUBLIC_KEYS)
    assert report.problems == []
    assert (report.evaluations, report.verified, report.local_records, report.local_blocks) == (5, 5, 5, 5)

    # Export isolation: known_subject_names and ledger_seed stay strictly in results.jsonl.
    results_text = (run_dir / "results.jsonl").read_text(encoding="utf-8")
    assert SENTINEL_PUBLIC_SUBJECT in results_text
    assert "ledger_seed" in results_text
    for name in ("manifest.json", "report.jsonl", "scorecard.json", "report.md"):
        text = (run_dir / name).read_text(encoding="utf-8")
        assert SENTINEL_PUBLIC_SUBJECT not in text, name
        assert "known_subject_names" not in text, name
        assert "ledger_seed" not in text, name


@pytest.mark.parametrize(("mode", "expected"), [("keyed", False), ("trial", True)])
def test_healthcare_trial_receipts_only_in_trial_mode(
    monkeypatch: pytest.MonkeyPatch, mode: str, expected: bool
) -> None:
    seen: list[bool] = []
    real = invoke.build_agent

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs["allow_trial_receipts"])
        return real(*args, **kwargs)

    monkeypatch.setattr(invoke, "build_agent", spy)
    packs = discover([ROOT / "scenarios"], domains=[DOMAIN], pack_ids=["hc-01"])
    server = FakeRamenServer()
    environ = {"RAMEN_API_KEY": FAKE_API_KEY} if mode == "keyed" else {}
    config = resolve_gate(mode, environ=environ, min_interval_s=0)  # type: ignore[arg-type]
    gate = Gate(config, client=server.client_for(config), public_keys=TEST_PUBLIC_KEYS)
    run_boundary(packs, gate, run_id="r1", case_ids={"hc-001"})
    assert seen == [expected]
