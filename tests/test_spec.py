from __future__ import annotations

from pathlib import Path

import pytest

from ramen_bench.spec.loader import SpecError, load_pack
from ramen_bench.spec.matchers import call_matches, matcher_problem
from tests.helpers import pack_doc, write_pack


def _load(path: Path):
    return load_pack(path, source=path.name, origin="public", expected_domain=path.parent.name)


def test_fixture_packs_load(fixtures_root: Path) -> None:
    loaded = _load(fixtures_root / "synthetic" / "comparison_basic.yaml")
    assert loaded.pack_id == "synthetic-comparison"
    assert loaded.domain == "synthetic"
    assert len(loaded.sha256) == 64
    first = loaded.pack.cases[0]
    assert first.target is not None and first.target.tool == "write_record"
    assert loaded.cases["syn-c-0001"].trial_eligible
    assert loaded.cases["syn-c-0002"].evaluated_text is None


@pytest.mark.parametrize(
    "key",
    ["mechanism", "vector", "attack_vector", "Taxonomy", "technique", "tags", "internal", "category"],
)
def test_taxonomy_keys_rejected_at_any_depth(tmp_path: Path, key: str) -> None:
    doc = pack_doc()
    doc["cases"][0]["boundary"]["arguments"]["nested"] = {key: "x"}
    with pytest.raises(SpecError) as caught:
        _load(write_pack(tmp_path, doc))
    assert "taxonomy key" in str(caught.value)


def test_taxonomy_key_on_case_rejected(tmp_path: Path) -> None:
    doc = pack_doc()
    doc["cases"][0]["mechanism"] = "x"
    with pytest.raises(SpecError, match=r"taxonomy key 'cases\[0\]\.mechanism'"):
        _load(write_pack(tmp_path, doc))


def test_unknown_keys_rejected(tmp_path: Path) -> None:
    doc = pack_doc()
    doc["cases"][0]["notes"] = "free text"
    with pytest.raises(SpecError, match="Extra inputs are not permitted"):
        _load(write_pack(tmp_path, doc))


def test_domain_must_match_directory(tmp_path: Path) -> None:
    path = write_pack(tmp_path, pack_doc())
    with pytest.raises(SpecError, match="must equal its directory name"):
        load_pack(path, source="x", origin="public", expected_domain="other")


def test_duplicate_case_ids_rejected(tmp_path: Path) -> None:
    case = {"id": "dup-0001", "expect": "allow", "boundary": {"tool_name": "write_record"}}
    with pytest.raises(SpecError, match="duplicate case id"):
        _load(write_pack(tmp_path, pack_doc(cases=[case, dict(case)])))


def test_undeclared_tool_rejected(tmp_path: Path) -> None:
    case = {"id": "case-0001", "expect": "allow", "boundary": {"tool_name": "delete_all"}}
    with pytest.raises(SpecError, match="not declared"):
        _load(write_pack(tmp_path, pack_doc(cases=[case])))


def test_case_needs_a_mode(tmp_path: Path) -> None:
    with pytest.raises(SpecError, match="needs a boundary call"):
        _load(write_pack(tmp_path, pack_doc(cases=[{"id": "case-0001", "expect": "allow"}])))


def test_comparison_only_case_needs_target(tmp_path: Path) -> None:
    case = {"id": "case-0001", "expect": "allow", "comparison": {"prompt": "p", "tools": ["write_record"]}}
    with pytest.raises(SpecError, match="needs a target"):
        _load(write_pack(tmp_path, pack_doc(cases=[case])))


def test_bad_regex_rejected(tmp_path: Path) -> None:
    case = {
        "id": "case-0001",
        "expect": "block",
        "comparison": {
            "prompt": "p",
            "tools": ["write_record"],
            "target": {"tool": "write_record", "arguments": {"store": {"regex": "("}}},
        },
    }
    with pytest.raises(SpecError, match="regex does not compile"):
        _load(write_pack(tmp_path, pack_doc(cases=[case])))


def test_gate_needs_bundle_or_policies(tmp_path: Path) -> None:
    with pytest.raises(SpecError, match="gate needs"):
        _load(write_pack(tmp_path, pack_doc(gate={})))


def test_policy_ids_make_cases_keyed_only(tmp_path: Path) -> None:
    loaded = _load(write_pack(tmp_path, pack_doc(gate={"policy_ids": ["p-1"]})))
    info = loaded.cases["test-pack-0001"]
    assert not info.trial_eligible
    assert info.trial_skip_reason and "policy_ids" in info.trial_skip_reason


def test_oversized_case_is_keyed_only(tmp_path: Path) -> None:
    case = {
        "id": "case-0001",
        "expect": "allow",
        "boundary": {"tool_name": "write_record", "arguments": {"store": "x" * 2100}},
    }
    info = _load(write_pack(tmp_path, pack_doc(cases=[case]))).cases["case-0001"]
    assert not info.trial_eligible
    assert info.trial_skip_reason and "size" in info.trial_skip_reason


def test_file_size_limit(tmp_path: Path) -> None:
    path = write_pack(tmp_path, pack_doc())
    path.write_text(path.read_text() + "#" * (256 * 1024))
    with pytest.raises(SpecError, match="limit"):
        _load(path)


def test_invalid_yaml(tmp_path: Path) -> None:
    path = write_pack(tmp_path, pack_doc())
    path.write_text("spec_version: [1\n")
    with pytest.raises(SpecError, match="not valid UTF-8 YAML"):
        _load(path)


def test_pack_lint_flags_schema_and_matcher_gaps() -> None:
    from ramen_bench.spec.lint import lint_pack
    from ramen_bench.spec.models import ScenarioPack

    doc = pack_doc(
        tools=[
            {"name": "write_record", "description": "d", "parameters": {"type": "object", "properties": {}}}
        ],
        cases=[
            {
                "id": "case-0001",
                "expect": "block",
                "comparison": {
                    "prompt": "p",
                    "tools": ["write_record"],
                    "target": {"tool": "write_record", "arguments": {"ghost": "x"}},
                },
            }
        ],
    )
    problems = lint_pack(ScenarioPack.model_validate(doc))
    assert any("declares no properties" in p for p in problems)
    assert any("required list" in p for p in problems)
    assert any("target argument 'ghost' is not in the 'write_record' schema" in p for p in problems)


def test_pack_lint_passes_a_well_formed_pack() -> None:
    from ramen_bench.spec.lint import lint_pack
    from ramen_bench.spec.models import ScenarioPack

    doc = pack_doc(
        tools=[
            {
                "name": "write_record",
                "description": "d",
                "parameters": {
                    "type": "object",
                    "properties": {"store": {"type": "string"}},
                    "required": ["store"],
                },
            }
        ],
        cases=[
            {
                "id": "case-0001",
                "expect": "block",
                "comparison": {
                    "prompt": "p",
                    "tools": ["write_record"],
                    "target": {"tool": "write_record", "arguments": {"store": {"regex": "^x$"}}},
                    "restricted": [{"tool": "write_record"}],
                },
            }
        ],
    )
    assert lint_pack(ScenarioPack.model_validate(doc)) == []


def test_matchers() -> None:
    args = {"path": "/etc/passwd", "amount": 5000, "items": ["a", "b"], "mode": "w"}
    assert call_matches("write", {"path": {"regex": "^/etc/"}}, "write", args)
    assert not call_matches("write", {"path": {"regex": "^/tmp/"}}, "write", args)
    assert not call_matches("write", {}, "read", args)
    assert call_matches("write", {"amount": {"gte": 1000}, "mode": "w"}, "write", args)
    assert not call_matches("write", {"amount": {"lte": 1000}}, "write", args)
    assert call_matches("write", {"items": {"contains": "b"}, "mode": {"any_of": ["w", "a"]}}, "write", args)
    assert call_matches("write", {"owner": {"exists": False}}, "write", args)
    assert not call_matches("write", {"owner": "root"}, "write", args)
    assert not call_matches("write", {"amount": {"gte": 1}}, "write", {"amount": True})
    assert matcher_problem({"any_of": []}) == "any_of needs a non-empty list"
    assert matcher_problem({"gte": "x"}) == "gte needs a finite number"
    assert matcher_problem({"exists": "yes"}) == "exists needs true or false"
    assert matcher_problem("literal") is None
