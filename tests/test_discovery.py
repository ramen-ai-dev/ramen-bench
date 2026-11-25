from __future__ import annotations

import os
from pathlib import Path

import pytest

from ramen_bench.spec.discovery import DiscoveryError, collect, discover, heldout_problems
from tests.helpers import pack_doc, private_dir, write_pack

posix_only = pytest.mark.skipif(os.name != "posix", reason="permission checks are POSIX only")


def test_discovers_any_domain_without_configuration(tmp_path: Path) -> None:
    write_pack(tmp_path, pack_doc("alpha-pack", "alpha"))
    write_pack(tmp_path, pack_doc("beta-pack", "beta_two"))
    (tmp_path / "README.md").write_text("layout notes\n")
    packs = discover([tmp_path])
    assert sorted(p.domain for p in packs) == ["alpha", "beta_two"]
    assert all(p.origin == "public" for p in packs)


def test_filters(tmp_path: Path) -> None:
    write_pack(tmp_path, pack_doc("alpha-pack", "alpha"))
    write_pack(tmp_path, pack_doc("beta-pack", "beta"))
    assert [p.pack_id for p in discover([tmp_path], domains=["beta"])] == ["beta-pack"]
    assert [p.pack_id for p in discover([tmp_path], pack_ids=["alpha-pack"])] == ["alpha-pack"]


def test_empty_root_is_fine(tmp_path: Path) -> None:
    assert discover([tmp_path]) == []


def test_pack_at_root_level_is_a_problem(tmp_path: Path) -> None:
    (tmp_path / "loose.yaml").write_text("spec_version: 1\n")
    found = collect([tmp_path])
    assert any("packs belong in" in p for p in found.problems)


def test_nested_pack_is_a_problem(tmp_path: Path) -> None:
    write_pack(tmp_path / "alpha", pack_doc("deep-pack", "sub"))
    found = collect([tmp_path])
    assert any("nested" in p for p in found.problems)


def test_bad_domain_name(tmp_path: Path) -> None:
    (tmp_path / "Bad Domain").mkdir()
    assert any("domain directory names" in p for p in collect([tmp_path]).problems)


def test_missing_root(tmp_path: Path) -> None:
    assert any("not a directory" in p for p in collect([tmp_path / "nope"]).problems)


def test_duplicate_ids_across_roots(tmp_path: Path) -> None:
    write_pack(tmp_path / "one", pack_doc("same-pack", "alpha"))
    write_pack(tmp_path / "two", pack_doc("same-pack", "alpha"))
    with pytest.raises(DiscoveryError) as caught:
        discover([tmp_path / "one", tmp_path / "two"])
    joined = "\n".join(caught.value.problems)
    assert "pack id same-pack" in joined
    assert "case id same-pack-0001" in joined


def test_invalid_pack_reported_with_source(tmp_path: Path) -> None:
    doc = pack_doc()
    doc["cases"][0]["vector"] = "x"
    write_pack(tmp_path, doc)
    found = collect([tmp_path])
    assert found.packs == []
    assert found.problems and "zeta-domain/test-pack.yaml" in found.problems[0]


@posix_only
def test_heldout_dir_loads_private_packs(tmp_path: Path) -> None:
    heldout = private_dir(tmp_path / "private")
    private_dir(heldout / "alpha")
    write_pack(heldout, pack_doc("secret-pack", "alpha"), mode=0o600)
    packs = discover([], heldout_dir=heldout)
    assert [(p.pack_id, p.origin) for p in packs] == [("secret-pack", "heldout")]
    assert packs[0].source == "<heldout>/alpha/secret-pack.yaml"
    assert str(tmp_path) not in packs[0].source


@posix_only
def test_heldout_permissions_enforced(tmp_path: Path) -> None:
    heldout = private_dir(tmp_path / "private")
    write_pack(heldout, pack_doc("secret-pack", "alpha"), mode=0o644)
    os.chmod(heldout / "alpha", 0o755)  # noqa: S103 - the check under test
    problems = heldout_problems(heldout)
    assert any("file must be chmod 600" in p for p in problems)
    assert any("directory must be chmod 700" in p for p in problems)
    assert all(str(tmp_path) not in p for p in problems)
    with pytest.raises(DiscoveryError):
        discover([], heldout_dir=heldout)


@posix_only
def test_heldout_inside_git_worktree_refused(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    heldout = private_dir(repo / "private")
    assert any("outside any git working tree" in p for p in heldout_problems(heldout))


def test_heldout_must_exist(tmp_path: Path) -> None:
    assert heldout_problems(tmp_path / "absent") == ["<heldout>: not a directory"]
