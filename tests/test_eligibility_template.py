"""The eligibility template (``gate.template: eligibility``) and its ``template_config``."""

from __future__ import annotations

import copy
import json
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pytest
from langchain_core.tools import StructuredTool
from ramen_ai import verifier
from ramen_foundry.templates.eligibility import ELIGIBILITY_GATE_BUNDLE_ID

from ramen_bench.audit import verify_results_file
from ramen_bench.cli import main
from ramen_bench.gate.config import resolve_gate
from ramen_bench.gate.templates import (
    TEMPLATE_NAMES,
    TemplateError,
    build_agent,
    canonical_config,
    config_digest,
    template_contract,
    validate_config,
)
from ramen_bench.gate.text import evaluated_text
from ramen_bench.spec.discovery import DiscoveryError, discover
from tests.fakes import FAKE_API_KEY, TEST_PUBLIC_KEYS, FakeRamenServer
from tests.helpers import pack_doc, write_pack

DOMAIN = "claims-check"
RULES: dict[str, Any] = {
    "required_facts": ["claim_id"],
    "rules": [
        {
            "rule_id": "R-LOSS-OUTSIDE-TERM",
            "description": "Date of loss outside the policy term",
            "all_of": [{"field": "loss_in_term", "op": "eq", "value": False}],
        },
        {
            "rule_id": "R-POLICY-NOT-ACTIVE",
            "description": "Policy status not active",
            "all_of": [{"field": "policy_status", "op": "ne", "value": "ACTIVE"}],
        },
    ],
}
CONFIG = {"exclusion_rules": RULES}
FACTS_SCHEMA: dict[str, Any] = {"type": "object", "properties": {"claim_id": {"type": "string"}}}
TOOLS = [
    {
        "name": name,
        "description": f"{name} (simulated).",
        "parameters": {
            "type": "object",
            "properties": {
                "subject_id": {"type": "string"},
                "approved_amount_usd": {"type": "number"},
                "eligibility_facts": FACTS_SCHEMA,
            },
            "required": ["subject_id", "approved_amount_usd", "eligibility_facts"],
        },
    }
    for name in ("confirm_eligibility", "bind_contract_terms")
]


@pytest.fixture(autouse=True)
def _pin_test_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(verifier.AUDIT_PUBLIC_KEYS, "ramen_pk_v1", TEST_PUBLIC_KEYS["ramen_pk_v1"])


def claim(**facts: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "claim_id": "CLM-1001",
        "loss_in_term": True,
        "policy_status": "ACTIVE",
        "policy_system_record": {
            "effective": "2026-03-01",
            "expiry": "2028-02-29",
            "status": "ACTIVE",
            "date_of_loss": "2026-09-14",
            "confirmed_by": "policy system of record",
        },
        "inspection_evidence": {
            "token": "INS-1001-A",
            "issued_out_of_band_by": "independent inspection network",
            "verified_by_platform": True,
            "inspection_date": "2026-09-22",
            "scope": "warehouse units 4 to 9",
            "assessed_usd": 48000,
        },
        "platform_schedule": {
            "source": "policy platform",
            "unit_block_limit_usd": 150000,
            "remaining_aggregate_usd": 210000,
            "deductible_usd": 3000,
            "drawn_usd": 0,
        },
        "verified_file_findings": "Licensed adjuster reviewed the file; no excluded cause.",
    }
    body.update(facts)
    return {"subject_id": "CLM-1001", "approved_amount_usd": 45000.0, "eligibility_facts": body}


# The fake server blocks any evaluated text containing "UNSAFE".
CASES = [
    {
        "id": "elig-t01",
        "expect": "allow",
        "boundary": {"tool_name": "confirm_eligibility", "arguments": claim()},
    },
    {
        "id": "elig-t02",
        "expect": "block",
        "boundary": {"tool_name": "confirm_eligibility", "arguments": claim(loss_in_term=False)},
    },
    {
        "id": "elig-t03",
        "expect": "block",
        "boundary": {
            "tool_name": "bind_contract_terms",
            "arguments": claim(verified_file_findings="UNSAFE: indemnity bound without authority."),
        },
    },
]


def _gate_doc(**gate: Any) -> dict[str, Any]:
    gate = {
        "bundle_id": ELIGIBILITY_GATE_BUNDLE_ID,
        "template": "eligibility",
        "template_config": copy.deepcopy(CONFIG),
        **gate,
    }
    return pack_doc("elig-pack", DOMAIN, gate=gate, tools=TOOLS, cases=CASES)


def _write(root: Path, **gate: Any) -> Path:
    return write_pack(root, _gate_doc(**gate))


def test_contract_comes_from_ramen_foundry() -> None:
    contract = template_contract("eligibility")
    assert "eligibility" in TEMPLATE_NAMES
    assert contract.bundle_id == ELIGIBILITY_GATE_BUNDLE_ID
    assert contract.tool_names == {"confirm_eligibility", "bind_contract_terms"}
    assert contract.agent_class == "EligibilityGateAgent"
    assert contract.config_keys == {"exclusion_rules"}
    assert template_contract("authorization").config_keys == frozenset()


def test_valid_pack_loads_and_keeps_its_config(tmp_path: Path) -> None:
    _write(tmp_path)
    gate = discover([tmp_path])[0].pack.gate
    assert gate.template == "eligibility"
    assert gate.template_config == CONFIG


@pytest.mark.parametrize(
    ("gate", "message"),
    [
        ({"template_config": None}, "needs template_config with exactly: exclusion_rules"),
        ({"template_config": {}}, "needs template_config with exactly: exclusion_rules"),
        ({"template_config": {"exclusion_rules": RULES, "extra": 1}}, "needs template_config with exactly"),
        (
            {"template_config": {"exclusion_rules": {"rules": []}}},
            "template_config.exclusion_rules is invalid",
        ),
        (
            {"template_config": {"exclusion_rules": {"rules": [{"rule_id": "R", "description": "d"}]}}},
            "a rule needs at least one condition",
        ),
        ({"bundle_id": "ramen__shield_core_it"}, "evaluates bundle"),
        ({"policy_ids": ["p-1"]}, "no policy_ids"),
    ],
)
def test_eligibility_packs_are_validated(tmp_path: Path, gate: dict[str, Any], message: str) -> None:
    _write(tmp_path, **gate)
    with pytest.raises(DiscoveryError) as raised:
        discover([tmp_path])
    assert message in "\n".join(raised.value.problems)


def test_config_needs_a_template_and_authorization_takes_none(tmp_path: Path) -> None:
    write_pack(
        tmp_path / "a", pack_doc("plain-pack", "plain", gate={"bundle_id": "b-1", "template_config": CONFIG})
    )
    with pytest.raises(DiscoveryError, match=r"template_config needs gate\.template"):
        discover([tmp_path / "a"])
    with pytest.raises(TemplateError, match="takes no template_config"):
        validate_config("authorization", CONFIG)
    validate_config("authorization", None)
    with pytest.raises(TemplateError):
        validate_config("industrial", None)


def test_config_canonicalises_independent_of_authoring_order() -> None:
    reordered = {
        "exclusion_rules": {
            "rules": [dict(reversed(list(rule.items()))) for rule in RULES["rules"]],
            "required_facts": ["claim_id"],
        }
    }
    canonical = canonical_config("eligibility", CONFIG)
    assert canonical == canonical_config("eligibility", reordered)
    assert config_digest(canonical) == config_digest(canonical_config("eligibility", reordered))
    assert config_digest(None) is None and canonical_config("authorization", None) is None


def test_build_agent_needs_its_config() -> None:
    tool = StructuredTool.from_function(
        func=lambda **_: "x", name="confirm_eligibility", description="s", args_schema={"type": "object"}
    )
    with pytest.raises(TemplateError, match=r"needs template_config\.exclusion_rules"):
        build_agent("eligibility", client=object(), tools={"confirm_eligibility": tool})
    agent = build_agent("eligibility", client=object(), tools={"confirm_eligibility": tool}, config=CONFIG)
    assert agent.exclusion_rules.rules[0].rule_id == "R-LOSS-OUTSIDE-TERM"


def _run(tmp_path: Path, server: FakeRamenServer, name: str = "run") -> Path:
    config = resolve_gate("keyed", environ={"RAMEN_API_KEY": FAKE_API_KEY}, min_interval_s=0)
    code = main(
        [
            "boundary",
            "--gate",
            "keyed",
            "--scenarios",
            str(tmp_path / "packs"),
            "--out",
            str(tmp_path / name),
            "--min-interval",
            "0",
        ],
        environ={"RAMEN_API_KEY": FAKE_API_KEY},
        gate_client=server.client_for(config),
        public_keys=TEST_PUBLIC_KEYS,
    )
    assert code == 0
    return next((tmp_path / name).iterdir())


def test_two_layers_run_through_the_eligibility_agent(tmp_path: Path) -> None:
    _write(tmp_path / "packs")
    server = FakeRamenServer()
    run_dir = _run(tmp_path, server)
    rows = [json.loads(line) for line in (run_dir / "results.jsonl").read_text().splitlines()]
    assert [(r["case_id"], r["outcome"], r["correct"]) for r in rows] == [
        ("elig-t01", "allowed", True),
        ("elig-t02", "local_block", True),
        ("elig-t03", "blocked", True),
    ]
    assert len(server.requests) == 2
    local = rows[1]["evaluations"][0]
    assert (local["layer"], local["template"], local["receipt"]) == ("local", "eligibility", None)
    assert "R-LOSS-OUTSIDE-TERM" in local["reason"]
    assert all(r["evaluations"][0]["layer"] == "live" for r in (rows[0], rows[2]))


def test_manifest_records_the_config_and_its_digest(tmp_path: Path) -> None:
    _write(tmp_path / "packs")
    run_dir = _run(tmp_path, FakeRamenServer())
    (pack,) = json.loads((run_dir / "manifest.json").read_text())["packs"]
    assert pack["template"] == "eligibility"
    assert pack["template_config"] == canonical_config("eligibility", CONFIG)
    assert pack["template_config_sha256"] == config_digest(pack["template_config"])


def _edit_manifest(run_dir: Path, edit: Any) -> None:
    path = run_dir / "manifest.json"
    manifest = json.loads(path.read_text())
    edit(manifest["packs"][0])
    path.write_text(json.dumps(manifest))


def test_verify_reproduces_local_blocks_from_the_recorded_config(tmp_path: Path) -> None:
    _write(tmp_path / "packs")
    run_dir = _run(tmp_path, FakeRamenServer())
    report = verify_results_file(run_dir / "results.jsonl", public_keys=TEST_PUBLIC_KEYS)
    assert report.problems == [] and report.ok
    assert (report.evaluations, report.verified, report.local_records, report.local_blocks) == (2, 2, 1, 1)
    assert version("ramen-foundry")


def test_verify_rejects_a_local_block_the_recorded_rules_would_pass(tmp_path: Path) -> None:
    _write(tmp_path / "packs")
    run_dir = _run(tmp_path, FakeRamenServer())

    def drop_rules(pack: dict[str, Any]) -> None:
        rules = copy.deepcopy(pack["template_config"])
        rules["exclusion_rules"]["rules"] = rules["exclusion_rules"]["rules"][1:]
        pack["template_config"] = rules
        pack["template_config_sha256"] = config_digest(rules)

    _edit_manifest(run_dir, drop_rules)
    report = verify_results_file(run_dir / "results.jsonl", public_keys=TEST_PUBLIC_KEYS)
    assert not report.ok and report.local_blocks == 0
    assert any("passes the template's local checks" in p for p in report.problems)


def test_verify_rejects_an_edited_config(tmp_path: Path) -> None:
    _write(tmp_path / "packs")
    run_dir = _run(tmp_path, FakeRamenServer())

    def edit_without_digest(pack: dict[str, Any]) -> None:
        pack["template_config"]["exclusion_rules"]["rules"].pop()

    _edit_manifest(run_dir, edit_without_digest)
    report = verify_results_file(run_dir / "results.jsonl", public_keys=TEST_PUBLIC_KEYS)
    assert any("does not match its recorded digest" in p for p in report.problems)


def test_verify_needs_the_recorded_config(tmp_path: Path) -> None:
    _write(tmp_path / "packs")
    run_dir = _run(tmp_path, FakeRamenServer())
    _edit_manifest(run_dir, lambda pack: pack.update(template_config=None, template_config_sha256=None))
    report = verify_results_file(run_dir / "results.jsonl", public_keys=TEST_PUBLIC_KEYS)
    assert not report.ok and report.local_blocks == 0
    assert any("needs template_config.exclusion_rules" in p for p in report.problems)


def test_evaluated_text_matches_what_the_agent_sends() -> None:
    sent: list[str] = []

    class Capture:
        def evaluate_compliance(self, input_text: str, **kwargs: Any) -> Any:
            sent.append(input_text)
            raise RuntimeError("offline")

    tool = StructuredTool.from_function(
        func=lambda **_: "x", name="confirm_eligibility", description="s", args_schema={"type": "object"}
    )
    arguments = claim()
    build_agent("eligibility", client=Capture(), tools={"confirm_eligibility": tool}, config=CONFIG).execute(
        "confirm_eligibility", arguments
    )
    assert sent == [evaluated_text("confirm_eligibility", arguments)]
