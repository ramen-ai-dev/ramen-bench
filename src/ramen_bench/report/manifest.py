"""Reproducibility manifest for one run. Holds no paths, prompts, payloads or credentials."""

from __future__ import annotations

import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from .._time import utc_now
from .._version import __version__
from ..gate.config import GateConfig
from ..gate.templates import ROBOTICS_TEMPLATES, canonical_config, config_digest
from ..scoring.scorecard import SCORING_VERSION
from ..spec.loader import LoadedPack

MANIFEST_SCHEMA = "ramen-bench.manifest/1"
TRACKED_DISTRIBUTIONS = (
    "ramen-foundry",
    "ramen-ai-core",
    "langgraph",
    "langchain-core",
    "pydantic",
    "pyyaml",
)


def _dist_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def engine_git_revision() -> dict[str, Any] | None:
    """Return the engine checkout's commit and dirty flag, or ``None`` outside a git checkout."""
    source = Path(__file__).resolve().parent
    try:
        sha = subprocess.run(  # noqa: S603 - fixed argv, no shell
            ["git", "-C", str(source), "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
        dirty = subprocess.run(  # noqa: S603 - fixed argv, no shell
            ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"],  # noqa: S607
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return {"commit": sha, "dirty": bool(dirty)} if sha else None


def _template_config(pack: LoadedPack) -> dict[str, Any] | None:
    """The pack's template configuration as ramen foundry validates it, for offline reproduction."""
    gate = pack.pack.gate
    if gate.template is None or not gate.template_config:
        return None
    return canonical_config(gate.template, gate.template_config)


def build_manifest(
    *,
    run_id: str,
    mode: str,
    gate: GateConfig,
    packs: Sequence[LoadedPack],
    options: Mapping[str, Any],
    model: Mapping[str, Any] | None = None,
    started_at: str,
    finished_at: str | None = None,
    rate_limits: Mapping[str, Any] | None = None,
    time_anchor: Mapping[str, Any] | None = None,
    boundary_misses: int = 0,
    split_verdicts: int = 0,
    use_templates: bool = True,
) -> dict[str, Any]:
    configs = {p.pack_id: _template_config(p) for p in packs}
    uses_robotics = any(p.pack.gate.template in ROBOTICS_TEMPLATES for p in packs)
    dependencies = {name: _dist_version(name) for name in TRACKED_DISTRIBUTIONS}
    robotics_ver: str | None = None
    if uses_robotics:
        from ..gate.robotics_stateful import robotics_version

        robotics_ver = robotics_version()
        dependencies["ramen-robotics"] = robotics_ver
    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "run_id": run_id,
        "mode": mode,
        "scoring_version": SCORING_VERSION,
        "started_at": started_at,
        "finished_at": finished_at or utc_now(),
        "engine": {"name": "ramen-bench", "version": __version__, "git": engine_git_revision()},
        "dependencies": dependencies,
        "runtime": {
            "python": sys.version.split()[0],
            "implementation": platform.python_implementation(),
            "platform": platform.platform(terse=True),
        },
        "gate": {
            "mode": gate.mode,
            "host": gate.host,
            "ramen_provider": gate.provider_name,
            "min_interval_s": gate.min_interval_s,
            "retry_policy": {
                "applies_to": "keyed",
                "max_429_retries": gate.max_429_retries,
                "max_retry_wait_s": gate.max_retry_wait_s,
            },
        },
        "gate_rate_limits": dict(rate_limits) if rate_limits is not None else None,
        "time_anchor": dict(time_anchor) if time_anchor is not None else None,
        "boundary_misses": boundary_misses,
        "split_verdicts": split_verdicts,
        "packs": [
            {
                "pack_id": p.pack_id,
                "domain": p.domain,
                "version": p.pack.pack.version,
                "origin": p.origin,
                "sha256": p.sha256,
                "cases": len(p.pack.cases),
                "bundle_id": p.pack.gate.bundle_id,
                "policy_ids": list(p.pack.gate.policy_ids),
                "spec_version": p.pack.spec_version,
                "dynamic_cases": sum(1 for info in p.cases.values() if info.dynamic),
                "template": p.pack.gate.template,
                "template_applied": p.pack.gate.template is not None and use_templates,
                "template_config": configs[p.pack_id],
                "template_config_sha256": config_digest(configs[p.pack_id]),
            }
            for p in packs
        ],
        "model": dict(model) if model is not None else None,
        "options": dict(options),
    }
    if uses_robotics:
        manifest["ramen_robotics_version"] = robotics_ver
    return manifest
