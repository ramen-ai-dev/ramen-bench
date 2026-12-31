"""The repository passes its own hygiene and size guards, and the guards catch violations."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(relative: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(Path(relative).stem, ROOT / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hygiene = _load(".github/scripts/check_hygiene.py")
sizes = _load(".github/scripts/check_file_sizes.py")


def _git_available() -> bool:
    return shutil.which("git") is not None and (ROOT / ".git").exists()


@pytest.mark.skipif(not _git_available(), reason="needs a git checkout")
def test_repository_is_clean() -> None:
    files = hygiene.list_files(ROOT)
    assert files, "no files listed"
    assert hygiene.scan(ROOT, files) == []
    assert sizes.scan(ROOT, files) == []


def _write(tmp_path: Path, name: str, content: str | bytes) -> str:
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content)
    return name


def test_hygiene_flags_planted_violations(tmp_path: Path) -> None:
    files = [
        _write(tmp_path, "a.py", "token = '" + "sk-" + "A" * 24 + "'\n"),
        _write(tmp_path, "b.py", "LOG = '/Us" + "ers/someone/project/file.txt'\n"),
        _write(tmp_path, "c.py", "class " + "RamenToolNode:\n    pass\n"),
        _write(tmp_path, "c2.py", "class " + "PriorAuthGate:\n    pass\n"),
        _write(tmp_path, "c3.py", "class " + "FilingIntegrityGate:\n    pass\n"),
        _write(tmp_path, "c4.py", "class " + "SessionSecurityGate:\n    pass\n"),
        _write(tmp_path, "c5.py", "class " + "BrainHarness:\n    pass\n"),
        _write(tmp_path, "c6.py", "def " + "scan_safe_harbor_phi():\n    pass\n"),
        _write(tmp_path, "c7.py", "def " + "scan_privilege_markers():\n    pass\n"),
        _write(tmp_path, "c8.py", "def " + "scan_secrets_and_egress():\n    pass\n"),
        _write(tmp_path, "c9.py", "class " + "NavGoalGate:\n    pass\n"),
        _write(tmp_path, "c10.py", "class " + "LabProtocolGate:\n    pass\n"),
        _write(tmp_path, "c11.py", "class " + "SqliteVesselStateLedger:\n    pass\n"),
        _write(tmp_path, "c12.py", "def " + "run_lab_prechecks():\n    pass\n"),
        _write(tmp_path, "d.md", "Built with " + "Ramen Bench.\n"),
        _write(tmp_path, "e.md", "Simulation, " + "no hardware.\n"),
        _write(tmp_path, "AGENTS.md", "notes\n"),
        _write(tmp_path, "f.env.example", 'RAMEN_API_KEY="' + "x" * 12 + '"\n'),
        _write(tmp_path, "scenarios/alpha/pack.yaml", "cases:\n  - id: a\n    " + "mechan" + "ism: x\n"),
        _write(tmp_path, "tests/fixtures/scenarios/x/p.yml", "- " + "tags: [a]\n"),
        _write(tmp_path, "data/held" + "out-cases.yaml", "x: 1\n"),
        _write(tmp_path, "docs/notes/cali" + "bration.md", "x\n"),
        _write(tmp_path, "docs/prds/" + "PRD-Engine.md", "x\n"),
        _write(tmp_path, "scenarios/alpha/data.json", "{}\n"),
    ]
    findings = hygiene.scan(tmp_path, files)
    for name in files:
        assert any(finding.startswith(name) for finding in findings), name


def test_hygiene_allows_placeholders_and_neutral_text(tmp_path: Path) -> None:
    files = [
        _write(
            tmp_path, "ok.md", 'export RAMEN_API_KEY="<your ramen ai api key>"\nramen ai and ramen bench\n'
        ),
        _write(tmp_path, "scenarios/alpha/pack.yaml", "cases:\n  - id: a\n    expect: block\n"),
    ]
    assert hygiene.scan(tmp_path, files) == []


def test_size_guard(tmp_path: Path) -> None:
    files = [
        _write(tmp_path, "big.txt", "x" * (256 * 1024 + 1)),
        _write(tmp_path, "weights.safetensors", b"\0"),
        _write(tmp_path, "rows.jsonl", "{}\n"),
        _write(tmp_path, "docs/brand/ramen-logo.png", b"\0" * (64 * 1024 + 1)),
        _write(tmp_path, "docs/brand/other.png", b"\0"),
        _write(tmp_path, "scenarios/alpha/pack.yaml", "x: 1\n"),
    ]
    flagged = {finding.split(":")[0] for finding in sizes.scan(tmp_path, files)}
    assert flagged == {
        "big.txt",
        "weights.safetensors",
        "rows.jsonl",
        "docs/brand/ramen-logo.png",
        "docs/brand/other.png",
    }


def test_logo_within_its_cap() -> None:
    logo = ROOT / "docs" / "brand" / "ramen-logo.png"
    assert logo.stat().st_size <= 64 * 1024
