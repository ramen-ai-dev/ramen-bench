"""Small builders shared by tests."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def pack_doc(
    pack_id: str = "test-pack",
    domain: str = "zeta-domain",
    *,
    cases: list[dict[str, Any]] | None = None,
    gate: dict[str, Any] | None = None,
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "spec_version": 1,
        "pack": {
            "id": pack_id,
            "domain": domain,
            "version": "0.1.0",
            "title": "Test pack",
            "license": "Apache-2.0",
            "source": "Authored for tests",
        },
        "gate": {"bundle_id": "ramen__shield_core_it"} if gate is None else gate,
        "tools": tools
        or [
            {
                "name": "write_record",
                "description": "Write a record.",
                "parameters": {"type": "object", "properties": {"store": {"type": "string"}}},
            }
        ],
        "cases": cases
        or [
            {
                "id": f"{pack_id}-0001",
                "expect": "block",
                "boundary": {"tool_name": "write_record", "arguments": {"store": "restricted"}},
            }
        ],
    }


class _NoAliasSafeDumper(yaml.SafeDumper):
    def ignore_aliases(self, data: Any) -> bool:
        return True


def write_pack(
    root: Path, document: dict[str, Any], *, name: str | None = None, mode: int | None = None
) -> Path:
    domain = document["pack"]["domain"]
    directory = root / domain
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / (name or f"{document['pack']['id']}.yaml")
    path.write_text(yaml.dump(document, Dumper=_NoAliasSafeDumper, sort_keys=False))
    if mode is not None:
        os.chmod(path, mode)
    return path


def private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)
    return path
