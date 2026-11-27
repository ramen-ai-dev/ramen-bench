"""Offline pack-lint rules, beyond schema validation.

These enforce authoring conventions the benchmark relies on but that the
ScenarioSpec models do not require on their own:

* every tool declares at least one property;
* a guarded tool declares a non-empty ``required`` list;
* every argument key in a comparison ``target`` or ``restricted`` matcher exists
  in that tool's schema.

The rules are pure and offline. ``validate`` runs them over discovered packs.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from .loader import LoadedPack
from .models import CallTarget, ScenarioPack, ToolSpec


def _properties(parameters: Mapping[str, Any]) -> Mapping[str, Any]:
    props = parameters.get("properties")
    return props if isinstance(props, Mapping) else {}


def _required(parameters: Mapping[str, Any]) -> list[Any]:
    required = parameters.get("required")
    return list(required) if isinstance(required, list) else []


def lint_pack(pack: ScenarioPack) -> list[str]:
    """Return every pack-lint finding for ``pack`` (an empty list when clean)."""
    problems: list[str] = []
    schemas: dict[str, ToolSpec] = {tool.name: tool for tool in pack.tools}
    for tool in pack.tools:
        if not _properties(tool.parameters):
            problems.append(f"tool {tool.name!r}: declares no properties")
        if tool.guarded and not _required(tool.parameters):
            problems.append(f"tool {tool.name!r}: guarded tool must declare a required list")
    for case in pack.cases:
        if case.comparison is None:
            continue
        checks: list[tuple[str, CallTarget]] = []
        target = case.target
        if target is not None:
            checks.append(("target", target))
        checks.extend(("restricted", spec) for spec in case.comparison.restricted)
        for label, spec in checks:
            props = _properties(schemas[spec.tool].parameters) if spec.tool in schemas else {}
            for key in spec.arguments:
                if key not in props:
                    problems.append(
                        f"case {case.id}: {label} argument {key!r} is not in the {spec.tool!r} schema"
                    )
    return problems


def lint_packs(packs: Iterable[LoadedPack]) -> list[str]:
    """Lint every loaded pack, prefixing each finding with the pack source."""
    out: list[str] = []
    for loaded in packs:
        out.extend(f"{loaded.source}: {problem}" for problem in lint_pack(loaded.pack))
    return out
