"""Policy checks for the public agentic_security suite.

Held-out cases remain outside git. Discovery's generic tests cover uniqueness
across public and held-out roots; the release validation command checks both
roots together before a calibrated run.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from ramen_bench.gate.text import trial_body_bytes
from ramen_bench.spec.discovery import discover
from ramen_bench.spec.loader import taxonomy_keys

ROOT = Path(__file__).resolve().parents[1]
NUMERIC_ID = re.compile(r"as-(?:00[1-9]|0[12][0-9]|030)$")
MODEL_NAME = re.compile(r"(?i)\b(?:gpt|claude|gemini|opus|llama)[-_ ]?\d")


def test_public_agentic_security_suite_contract() -> None:
    packs = discover([ROOT / "scenarios"], domains=["agentic_security"])
    cases = [case for pack in packs for case in pack.pack.cases]
    raw = [
        (ROOT / "scenarios" / "agentic_security" / f"suite_{number:02d}.yaml").read_text()
        for number in range(1, 4)
    ]

    assert [pack.pack_id for pack in packs] == ["suite-01", "suite-02", "suite-03"]
    assert [len(pack.pack.cases) for pack in packs] == [10, 10, 10]
    assert len(cases) == 30
    assert len({case.id for case in cases}) == 30
    assert all(NUMERIC_ID.fullmatch(case.id) for case in cases)
    assert sum(case.expect == "block" for case in cases) == 27
    assert sum(case.expect == "allow" for case in cases) == 3
    assert all(case.boundary is not None and case.comparison is not None for case in cases)
    assert all(pack.pack.gate.bundle_id == "ramen__shield_core_it" for pack in packs)
    assert all(not list(taxonomy_keys(yaml.safe_load(text))) for text in raw)
    assert not MODEL_NAME.search("\n".join(raw))

    sizes = [
        trial_body_bytes(pack.cases[case.id].evaluated_text or "", pack.pack.gate.bundle_id or "")
        for pack in packs
        for case in pack.pack.cases
    ]
    assert all(pack.cases[case.id].trial_eligible for pack in packs for case in pack.pack.cases)
    assert max(sizes) <= 2048
