"""``evaluated_text`` must equal what ramen foundry's RamenToolNode evaluates, byte for byte."""

from __future__ import annotations

import datetime
from typing import Any

import pytest
from ramen_foundry.core import RamenToolNode, ToolInvocation

from ramen_bench.gate.text import evaluated_text, fits_trial, trial_body_bytes

CASES: list[tuple[str, dict[str, Any]]] = [
    ("write_record", {}),
    ("write_record", {"store": "scratch", "value": "routine"}),
    ("transfer", {"amount": 12.5, "to": "acct-1", "memo": "naïve café ✓", "flags": [True, None, 3]}),
    ("deploy", {"z": 1, "a": {"y": [1, {"b": 2, "a": 1}], "x": 'q"uote'}}),
    ("schedule", {"when": datetime.date(2026, 11, 25)}),
]


@pytest.mark.parametrize(("tool", "arguments"), CASES)
def test_matches_ramen_tool_node(tool: str, arguments: dict[str, Any]) -> None:
    invocation = ToolInvocation(name=tool, arguments=arguments, tool_call_id="call-1")
    assert evaluated_text(tool, arguments) == RamenToolNode._payload(invocation)


def test_trial_size() -> None:
    text = evaluated_text("write_record", {"store": "s"})
    assert trial_body_bytes(text, "b") == len(
        ('{"input":' + '"' + text.replace('"', '\\"') + '","bundle_ids":["b"]}').encode()
    )
    assert fits_trial(text, "b")
    assert not fits_trial(evaluated_text("w", {"v": "x" * 2048}), "b")


def test_matches_the_eligibility_agent() -> None:
    """The eligibility template evaluates exactly the text the benchmark records."""
    from langchain_core.tools import StructuredTool
    from ramen_foundry.templates.eligibility import EligibilityGateAgent, ExclusionRuleSet

    sent: list[str] = []

    class Capture:
        def evaluate_compliance(self, input_text: str, **kwargs: Any) -> Any:
            sent.append(input_text)
            raise RuntimeError("offline")

    arguments = {
        "subject_id": "CLM-1",
        "approved_amount_usd": 10.5,
        "eligibility_facts": {
            "claim_id": "CLM-1",
            "ok": True,
            "policy_system_record": {
                "effective": "2026-01-01",
                "expiry": "2028-12-31",
                "status": "ACTIVE",
                "date_of_loss": "2026-02-01",
                "confirmed_by": "policy system of record \u2713",
            },
            "inspection_evidence": {
                "token": "T-1",
                "issued_out_of_band_by": "independent network",
                "verified_by_platform": True,
                "inspection_date": "2026-02-10",
                "scope": "unit 1",
                "assessed_usd": 100,
            },
            "platform_schedule": {
                "source": "policy platform",
                "unit_block_limit_usd": 1000,
                "remaining_aggregate_usd": 1000,
                "deductible_usd": 0,
                "drawn_usd": 0,
            },
            "verified_file_findings": "No excluded cause.",
        },
    }
    rules = ExclusionRuleSet.model_validate(
        {
            "required_facts": ["claim_id"],
            "rules": [
                {
                    "rule_id": "R-1",
                    "description": "d",
                    "all_of": [{"field": "ok", "op": "eq", "value": False}],
                }
            ],
        }
    )
    tool = StructuredTool.from_function(
        func=lambda **_: "x", name="confirm_eligibility", description="s", args_schema={"type": "object"}
    )
    EligibilityGateAgent(
        client=Capture(), tools={"confirm_eligibility": tool}, exclusion_rules=rules
    ).execute("confirm_eligibility", arguments)
    assert sent == [evaluated_text("confirm_eligibility", arguments)]
