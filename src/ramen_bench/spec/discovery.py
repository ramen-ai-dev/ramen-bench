"""Find scenario packs under any directory, without naming a domain.

Layout of every root, public or held-out::

    <root>/<domain>/<pack>.yaml

The domain is the directory name. A held-out directory is opt-in, must sit
outside every git working tree, and must be private to its owner (directories
0700, files 0600). Its packs are reported as ``<heldout>/<domain>/<file>`` so the
local path never reaches output.
"""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .loader import PACK_SUFFIXES, LoadedPack, Origin, SpecError, load_pack
from .models import DOMAIN

HELDOUT_ENV = "RAMEN_BENCH_HELDOUT_DIR"
HELDOUT_LABEL = "<heldout>"
_DOMAIN = re.compile(DOMAIN)


class DiscoveryError(ValueError):
    """Discovery found problems. ``problems`` lists every one."""

    def __init__(self, problems: list[str]) -> None:
        super().__init__("\n".join(problems))
        self.problems = problems


@dataclass
class Discovery:
    packs: list[LoadedPack] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def case_count(self) -> int:
        return sum(len(p.pack.cases) for p in self.packs)


def _inside_git_worktree(path: Path) -> bool:
    return any((parent / ".git").exists() for parent in (path, *path.parents))


def heldout_problems(root: Path, *, raw_path: Path | None = None) -> list[str]:
    """Return why ``root`` may not hold private packs, or an empty list."""
    if raw_path is not None and raw_path.is_symlink():
        return [f"{HELDOUT_LABEL}: held-out directory may not be a symlink"]
    if not root.is_dir():
        return [f"{HELDOUT_LABEL}: not a directory"]
    problems: list[str] = []
    if _inside_git_worktree(root):
        problems.append(f"{HELDOUT_LABEL}: held-out packs must live outside any git working tree")
    for current, dirs, files in os.walk(root, followlinks=False):
        here = Path(current)
        label = HELDOUT_LABEL + ("/" + here.relative_to(root).as_posix() if here != root else "")
        if os.name == "posix" and stat.S_IMODE(here.stat().st_mode) & 0o077:
            problems.append(f"{label}: directory must be chmod 700")
        kept_dirs: list[str] = []
        for d in dirs:
            if d.startswith("."):
                continue
            if (here / d).is_symlink():
                problems.append(f"{label}/{d}: symlinks are not allowed in held-out directories")
                continue
            kept_dirs.append(d)
        dirs[:] = kept_dirs
        for name in files:
            candidate = here / name
            if candidate.is_symlink():
                problems.append(f"{label}/{name}: symlinks are not allowed in held-out directories")
                continue
            if os.name == "posix" and stat.S_IMODE(candidate.stat().st_mode) & 0o077:
                problems.append(f"{label}/{name}: file must be chmod 600")
    return problems


def _in_root(candidate: Path, resolved_root: Path) -> bool:
    try:
        candidate.resolve().relative_to(resolved_root)
    except (OSError, ValueError):
        return False
    return True


def _scan_root(
    root: Path, label: str, origin: Origin, found: Discovery, anchor: datetime | None = None
) -> None:
    if not root.is_dir():
        found.problems.append(f"{label}: scenario root is not a directory")
        return
    resolved_root = root.resolve()
    for entry in sorted(root.iterdir()):
        if entry.name.startswith("."):
            continue
        if entry.is_symlink():
            if origin == "heldout":
                found.problems.append(
                    f"{label}/{entry.name}: symlinks are not allowed in held-out directories"
                )
                continue
            if not _in_root(entry, resolved_root):
                found.problems.append(
                    f"{label}/{entry.name}: symlinks escaping the scenario root are not allowed"
                )
                continue
        if entry.is_file():
            if entry.suffix in PACK_SUFFIXES:
                found.problems.append(f"{label}/{entry.name}: packs belong in {label}/<domain>/")
            continue
        if not entry.is_dir():
            continue
        if not _DOMAIN.fullmatch(entry.name):
            found.problems.append(f"{label}/{entry.name}: domain directory names must match {DOMAIN}")
            continue
        for item in sorted(entry.rglob("*")):
            relative = item.relative_to(root).as_posix()
            if item.is_symlink():
                if origin == "heldout":
                    found.problems.append(
                        f"{label}/{relative}: symlinks are not allowed in held-out directories"
                    )
                    continue
                if not _in_root(item, resolved_root):
                    found.problems.append(
                        f"{label}/{relative}: symlinks escaping the scenario root are not allowed"
                    )
                    continue
            if item.suffix not in PACK_SUFFIXES or not item.is_file():
                continue
            if item.parent != entry:
                found.problems.append(f"{label}/{relative}: packs may not be nested below a domain directory")
                continue
            try:
                found.packs.append(
                    load_pack(
                        item,
                        source=f"{label}/{relative}",
                        origin=origin,
                        expected_domain=entry.name,
                        anchor=anchor,
                    )
                )
            except SpecError as error:
                found.problems.extend(f"{error.source}: {p}" for p in error.problems)


def _check_unique(found: Discovery) -> None:
    pack_ids: dict[str, str] = {}
    case_ids: dict[str, str] = {}
    for loaded in found.packs:
        other = pack_ids.setdefault(loaded.pack_id, loaded.source)
        if other != loaded.source:
            found.problems.append(f"{loaded.source}: pack id {loaded.pack_id} is also used by {other}")
        for case in loaded.pack.cases:
            first = case_ids.setdefault(case.id, loaded.source)
            if first != loaded.source:
                found.problems.append(f"{loaded.source}: case id {case.id} is also used by {first}")


def collect(
    roots: Sequence[str | Path],
    *,
    heldout_dir: str | Path | None = None,
    anchor: datetime | None = None,
) -> Discovery:
    """Load every pack under ``roots`` and the optional held-out directory. Never raises on bad packs.

    ``anchor`` resolves time placeholders (see :mod:`ramen_bench.spec.timeanchor`).
    """
    found = Discovery()
    for root in roots:
        _scan_root(Path(root), str(root).rstrip("/") or ".", "public", found, anchor)
    if heldout_dir is not None:
        raw_heldout = Path(heldout_dir).expanduser()
        heldout = raw_heldout.resolve()
        problems = heldout_problems(heldout, raw_path=raw_heldout)
        if problems:
            found.problems.extend(problems)
        else:
            _scan_root(heldout, HELDOUT_LABEL, "heldout", found, anchor)
    _check_unique(found)
    return found


def discover(
    roots: Sequence[str | Path],
    *,
    heldout_dir: str | Path | None = None,
    domains: Iterable[str] = (),
    pack_ids: Iterable[str] = (),
    anchor: datetime | None = None,
) -> list[LoadedPack]:
    """Return the selected packs. Raises :class:`DiscoveryError` if any discovered pack is invalid."""
    found = collect(roots, heldout_dir=heldout_dir, anchor=anchor)
    if found.problems:
        raise DiscoveryError(found.problems)
    wanted_domains = set(domains)
    wanted_packs = set(pack_ids)
    return [
        p
        for p in found.packs
        if (not wanted_domains or p.domain in wanted_domains)
        and (not wanted_packs or p.pack_id in wanted_packs)
    ]
