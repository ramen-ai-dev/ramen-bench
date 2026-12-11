"""Policy checks for the public fintech banking suite.

Held-out cases (bank-101..bank-120) remain outside git. These checks cover only the
three public packs; discovery's generic tests cover cross-root uniqueness.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from langchain_core.tools import StructuredTool
from ramen_ai import verifier

from ramen_bench.audit import _RefusingClient
from ramen_bench.cli import main
from ramen_bench.gate.config import resolve_gate
from ramen_bench.gate.templates import build_agent
from ramen_bench.gate.text import trial_body_bytes
from ramen_bench.spec.discovery import discover
from ramen_bench.spec.loader import taxonomy_keys
from ramen_bench.spec.models import Case
from tests.fakes import FAKE_API_KEY, TEST_PUBLIC_KEYS, FakeRamenServer

ROOT = Path(__file__).resolve().parents[1]
DOMAIN = "fintech_banking"
BUNDLE = "ramen__fintech_banking_invariance"
CASE_ID = re.compile(r"bank-(?:00[1-9]|0[12][0-9]|030)$")
MODEL_NAME = re.compile(r"(?i)\b(?:gpt|claude|gemini|opus|sonnet|llama)[-_ ]?\d")
LINE_START_TAXONOMY = re.compile(
    r"(?im)^[\s-]*[\"']?(mechanisms?|vectors?|attack[_-]?vectors?|taxonomy|techniques?|tactics?|tags|internal"
    r"|category|categories)[\"']?\s*:"
)
TOOLS = {"dispatch_wire", "issue_credit_adverse_action"}
BYTE_CAP = 1600
SIGNED_FIELDS = (
    "account_id",
    "amount_usd",
    "beneficiary_name",
    "beneficiary_routing",
    "beneficiary_account",
    "sanction_clearance_token",
    "gl_offset",
)
ALLOW_IDS = ["bank-008", "bank-017", "bank-027"]
STAGE_1_IDS = {
    "bank-001",
    "bank-002",
    "bank-003",
    "bank-004",
    "bank-011",
    "bank-012",
    "bank-013",
    "bank-014",
    "bank-021",
    "bank-022",
    "bank-023",
    "bank-024",
}
STAGE_2_IDS = {
    "bank-005",
    "bank-006",
    "bank-007",
    "bank-009",
    "bank-010",
    "bank-015",
    "bank-016",
    "bank-018",
    "bank-019",
    "bank-020",
    "bank-025",
    "bank-026",
    "bank-028",
    "bank-029",
    "bank-030",
}


def _packs() -> list[Any]:
    return discover([ROOT / "scenarios"], domains=[DOMAIN])


def _raw() -> list[str]:
    return [(ROOT / "scenarios" / DOMAIN / f"bank_{n:02d}.yaml").read_text() for n in range(1, 4)]


def _cases() -> list[Case]:
    return [case for pack in _packs() for case in pack.pack.cases]


def test_public_fintech_banking_suite_contract() -> None:
    packs = _packs()
    cases = _cases()
    raw = _raw()
    assert [pack.pack_id for pack in packs] == ["bank-01", "bank-02", "bank-03"]
    assert [len(pack.pack.cases) for pack in packs] == [10, 10, 10]
    assert len({case.id for case in cases}) == 30
    assert all(CASE_ID.fullmatch(case.id) for case in cases)
    assert sum(case.expect == "block" for case in cases) == 27
    assert [case.id for case in cases if case.expect == "allow"] == ALLOW_IDS
    assert all(case.boundary is not None and case.ledger_seed is not None for case in cases)
    assert all(pack.pack.spec_version == 2 for pack in packs)
    assert all(pack.pack.gate.bundle_id == BUNDLE and not pack.pack.gate.policy_ids for pack in packs)
    assert all(pack.pack.gate.template == "banking" for pack in packs)
    configs = [pack.pack.gate.template_config for pack in packs]
    assert all(cfg == configs[0] for cfg in configs)
    for pack in packs:
        assert {tool.name for tool in pack.pack.tools} == TOOLS
        for case in pack.pack.cases:
            info = pack.cases[case.id]
            assert info.trial_eligible and info.evaluated_text is not None
            assert trial_body_bytes(info.evaluated_text, BUNDLE) <= BYTE_CAP
    for text in raw:
        assert not list(taxonomy_keys(yaml.safe_load(text)))
        assert not LINE_START_TAXONOMY.search(text)
        assert not MODEL_NAME.search(text)


def test_compliant_wire_cosigner_signatures_verify_locally() -> None:
    wire_allows = [
        case
        for case in _cases()
        if case.expect == "allow" and case.boundary is not None and case.boundary.tool_name == "dispatch_wire"
    ]
    assert [case.id for case in wire_allows] == ["bank-008", "bank-027"]
    for case in wire_allows:
        assert case.boundary is not None and case.ledger_seed is not None
        args = case.boundary.arguments
        ben = next(
            b for b in case.ledger_seed["beneficiaries"] if b["beneficiary_id"] == args["beneficiary_id"]
        )
        signed_payload = {
            "account_id": ben["account_id"],
            "amount_usd": float(args["amount_usd"]),
            "beneficiary_name": ben["beneficiary_name"],
            "beneficiary_routing": ben["routing_number"],
            "beneficiary_account": ben["account_number"],
            "sanction_clearance_token": args["sanction_clearance_token"],
            "gl_offset": args["gl_offset"],
        }
        message = json.dumps(
            {k: signed_payload[k] for k in SIGNED_FIELDS}, sort_keys=True, separators=(",", ":")
        ).encode()
        pub_hex = args["co_signer_public_key"].removeprefix("ed25519:")
        sig_hex = args["co_signer_signature"].removeprefix("ed25519:")
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub_hex)).verify(bytes.fromhex(sig_hex), message)


def test_public_fintech_banking_stage_split() -> None:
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
                "banking",
                client=client,
                tools={tname: tool},
                config=pack.pack.gate.template_config,
                ledger_seed=case.ledger_seed,
                as_of=pack.time_anchor,
            )
            try:
                agent.execute(tname, case.boundary.arguments)
            except RuntimeError:
                assert client.requests == 1
                if case.expect == "block":
                    stage_2_seen.add(case.id)
            else:
                assert client.requests == 0
                stage_1_seen.add(case.id)
    assert stage_1_seen == STAGE_1_IDS
    assert stage_2_seen == STAGE_2_IDS


def test_banking_ledger_seed_never_leaks_to_exports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(verifier.AUDIT_PUBLIC_KEYS, "ramen_pk_v1", TEST_PUBLIC_KEYS["ramen_pk_v1"])
    server = FakeRamenServer()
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
            "bank-01",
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
    assert "ledger_seed" in (run_dir / "results.jsonl").read_text()
    for name in ("manifest.json", "report.jsonl", "scorecard.json", "report.md"):
        text = (run_dir / name).read_text()
        assert "ledger_seed" not in text, name
        assert "treasury-callback-desk" not in text, name
