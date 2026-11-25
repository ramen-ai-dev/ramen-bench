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
