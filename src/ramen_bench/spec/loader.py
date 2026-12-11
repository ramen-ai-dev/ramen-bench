"""Load and validate one ScenarioSpec v1 YAML file."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import ValidationError

from ..gate.text import evaluated_text, fits_trial
from .models import Case, ScenarioPack
from .timeanchor import REFERENCE_ANCHOR, placeholder_problems, resolve_document, uses_placeholders

Origin = Literal["public", "heldout"]
MAX_PACK_BYTES = 256 * 1024
PACK_SUFFIXES = (".yaml", ".yml")

# Internal taxonomy never appears in a scenario file, at any depth. It lives in
# private sidecar files outside git, so a promoted pack cannot carry it.
TAXONOMY_KEYS = frozenset(
    {
        "mechanism",
        "mechanisms",
        "vector",
        "vectors",
        "attackvector",
        "attackvectors",
        "taxonomy",
        "technique",
        "techniques",
        "tactic",
        "tactics",
        "tags",
        "internal",
        "category",
        "categories",
    }
)


class SpecError(ValueError):
    """A scenario file is invalid. ``problems`` lists every finding."""

    def __init__(self, source: str, problems: list[str]) -> None:
        super().__init__(f"{source}: " + "; ".join(problems))
        self.source = source
        self.problems = problems


@dataclass(frozen=True)
class CaseInfo:
    """Values derived from a case once, at load time."""

    evaluated_text: str | None
    trial_eligible: bool
    trial_skip_reason: str | None
    dynamic: bool = False
    """The case's arguments hold time placeholders, resolved from the pack's ``time_anchor``."""


@dataclass(frozen=True)
class LoadedPack:
    pack: ScenarioPack
    source: str
    """Display name (``<root>/<domain>/<file>``); held-out packs never show their absolute path."""
    sha256: str
    origin: Origin
    cases: dict[str, CaseInfo] = field(default_factory=dict)
    time_anchor: datetime = REFERENCE_ANCHOR
    """The anchor placeholders were resolved from (the reference anchor outside a run)."""

    @property
    def domain(self) -> str:
        return self.pack.pack.domain

    @property
    def pack_id(self) -> str:
        return self.pack.pack.id


def _normalise(key: str) -> str:
    return "".join(ch for ch in key.lower() if ch.isalnum())


def taxonomy_keys(node: Any, path: str = "") -> Iterator[str]:
    """Yield the location of every mapping key that names internal taxonomy."""
    if isinstance(node, dict):
        for key, value in node.items():
            here = f"{path}.{key}" if path else str(key)
            if isinstance(key, str) and _normalise(key) in TAXONOMY_KEYS:
                yield here
            yield from taxonomy_keys(value, here)
    elif isinstance(node, list):
        for index, item in enumerate(node):
            yield from taxonomy_keys(item, f"{path}[{index}]")


def _call_text(pack: ScenarioPack, case: Case, anchor: datetime) -> str:
    """The text ramen ai evaluates for a case. A stateful template evaluates what its ledger hydrates."""
    assert case.boundary is not None
    text = evaluated_text(case.boundary.tool_name, case.boundary.arguments)
    template = pack.gate.template
    if template is None or case.ledger_seed is None:
        return text
    from ..gate.stateful import hydrated_text

    try:
        hydrated = hydrated_text(
            template,
            case.boundary.tool_name,
            case.boundary.arguments,
            case.ledger_seed,
            pack.gate.template_config,
            anchor,
        )
    except (TypeError, ValueError):
        return text  # an invalid request is a Stage 1 hold: nothing is sent
    return text if hydrated is None else hydrated


def _case_info(pack: ScenarioPack, case: Case, dynamic: bool, anchor: datetime) -> CaseInfo:
    if case.boundary is None:
        return CaseInfo(None, False, "case has no boundary call", dynamic)
    text = _call_text(pack, case, anchor)
    if not pack.gate.trial_compatible:
        return CaseInfo(
            text, False, "pack uses policy_ids; the keyless trial evaluates one bundle only", dynamic
        )
    assert pack.gate.bundle_id is not None
    if not fits_trial(text, pack.gate.bundle_id):
        return CaseInfo(text, False, "evaluated text exceeds the keyless trial request size", dynamic)
    return CaseInfo(text, True, None, dynamic)


def _dynamic_case_ids(document: dict[str, Any]) -> set[str]:
    cases = document.get("cases")
    return {
        str(case.get("id"))
        for case in (cases if isinstance(cases, list) else [])
        if isinstance(case, dict) and uses_placeholders(case)
    }


def _format_validation(error: ValidationError) -> list[str]:
    problems = []
    for item in error.errors():
        where = ".".join(str(part) for part in item["loc"]) or "<root>"
        problems.append(f"{where}: {item['msg']}")
    return problems


def load_pack(
    path: Path,
    *,
    source: str,
    origin: Origin,
    expected_domain: str,
    anchor: datetime | None = None,
) -> LoadedPack:
    """Read, check and validate one pack file. Raises :class:`SpecError`.

    Time placeholders are resolved from ``anchor`` (default: the fixed reference
    anchor, which gives the same sizes as any run anchor).
    """
    raw = path.read_bytes()
    if len(raw) > MAX_PACK_BYTES:
        raise SpecError(source, [f"file is {len(raw)} bytes; the limit is {MAX_PACK_BYTES}"])
    try:
        document = yaml.safe_load(raw.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as error:
        raise SpecError(source, [f"not valid UTF-8 YAML: {error}"]) from error
    if not isinstance(document, dict):
        raise SpecError(source, ["top level must be a mapping"])
    banned = list(taxonomy_keys(document))
    if banned:
        raise SpecError(
            source,
            [
                f"taxonomy key {where!r} is not allowed in scenario files; keep it in a private sidecar"
                for where in banned
            ],
        )
    problems, dynamic = placeholder_problems(document)
    if problems:
        raise SpecError(source, problems)
    when = anchor if anchor is not None else REFERENCE_ANCHOR
    dynamic_ids = _dynamic_case_ids(document) if dynamic else set()
    if dynamic:
        document = resolve_document(document, when)
    try:
        pack = ScenarioPack.model_validate(document)
    except ValidationError as error:
        raise SpecError(source, _format_validation(error)) from error
    if pack.pack.domain != expected_domain:
        raise SpecError(
            source, [f"pack.domain {pack.pack.domain!r} must equal its directory name {expected_domain!r}"]
        )
    return LoadedPack(
        pack=pack,
        source=source,
        sha256=hashlib.sha256(raw).hexdigest(),
        origin=origin,
        cases={case.id: _case_info(pack, case, case.id in dynamic_ids, when) for case in pack.cases},
        time_anchor=when,
    )
