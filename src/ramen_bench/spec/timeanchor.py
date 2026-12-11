"""Relative UTC time placeholders, resolved once per run from a single anchor.

A placeholder is ``${run_utc}``, ``${run_utc+N<unit>}`` or ``${run_utc-N<unit>}``
with ``<unit>`` one of ``s``, ``m``, ``h``, ``d`` and an offset of at most
:data:`MAX_OFFSET_DAYS` days. It may be a whole value or part of a longer string
and always resolves to the 20-byte form ``YYYY-MM-DDTHH:MM:SSZ``, so a payload's
size never depends on the anchor.

Rules (enforced by :func:`placeholder_problems`):

* Only packs with ``spec_version: 2`` may use placeholders.
* Placeholders are allowed only in string values under
  ``cases[].boundary.arguments``, ``cases[].comparison.target.arguments`` and
  ``cases[].ledger_seed`` (timestamps a stateful template's ledger holds).
* Any ``${run_utc...}`` that is not a valid placeholder is an error. Other ``${...}``
  text (a shell variable in a command, for example) is ordinary data.

The anchor is the run start floored to the minute, or an explicit replay value.
Every case and repeat in a run shares it, and the manifest records it.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Any

PLACEHOLDER_SPEC_VERSION = 2
MAX_OFFSET_DAYS = 3660
UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
# A fixed anchor for validation and size checks; resolved values are always 20 bytes.
REFERENCE_ANCHOR = datetime(2000, 1, 1, tzinfo=timezone.utc)

_RESERVED = re.compile(r"\$\{\s*run_utc[^}]*\}")
_TOKEN = re.compile(r"^\$\{run_utc(?:([+-])([0-9]{1,7})([smhd]))?\}$")
_ANCHOR = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}(?::[0-9]{2})?Z$")
_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400}
_ALLOWED = (("boundary", "arguments"), ("comparison", "target", "arguments"), ("ledger_seed",))

Path = tuple[str | int, ...]


class TimeAnchorError(ValueError):
    """A time anchor or placeholder is invalid."""


def floor_minute(moment: datetime) -> datetime:
    """Return ``moment`` in UTC with seconds and microseconds removed."""
    if moment.tzinfo is None:
        raise TimeAnchorError("the time anchor must be timezone-aware")
    return moment.astimezone(timezone.utc).replace(second=0, microsecond=0)


def run_anchor(now: datetime | None = None) -> datetime:
    """The anchor for a run starting at ``now`` (default: the current time)."""
    return floor_minute(now if now is not None else datetime.now(timezone.utc))


def parse_anchor(text: str) -> datetime:
    """Parse ``YYYY-MM-DDTHH:MM[:SS]Z`` and floor it to the minute."""
    value = text.strip()
    if not _ANCHOR.fullmatch(value):
        raise TimeAnchorError(f"time anchor {text!r} must look like 2026-11-26T10:00:00Z")
    try:
        moment = datetime.strptime(value if value.count(":") == 2 else value[:-1] + ":00Z", UTC_FORMAT)
    except ValueError as error:
        raise TimeAnchorError(f"time anchor {text!r} is not a valid UTC time") from error
    return floor_minute(moment.replace(tzinfo=timezone.utc))


def format_utc(moment: datetime) -> str:
    text = moment.astimezone(timezone.utc).strftime(UTC_FORMAT)
    if len(text) != 20:
        raise TimeAnchorError(f"resolved time {text} is outside the four-digit year range")
    return text


def token_problem(token: str) -> str | None:
    """Return why ``token`` (a reserved ``${run_utc...}`` match) is not a valid placeholder."""
    match = _TOKEN.fullmatch(token)
    if match is None:
        return f"{token} is not a valid time placeholder; use ${{run_utc}} or ${{run_utc+N[smhd]}}"
    _sign, amount, unit = match.groups()
    if amount is not None and int(amount) * _UNIT_SECONDS[unit] > MAX_OFFSET_DAYS * 86400:
        return f"{token} exceeds the {MAX_OFFSET_DAYS}-day offset limit"
    return None


def _offset(token: str) -> timedelta:
    match = _TOKEN.fullmatch(token)
    assert match is not None
    sign, amount, unit = match.groups()
    if amount is None:
        return timedelta(0)
    seconds = int(amount) * _UNIT_SECONDS[unit]
    return timedelta(seconds=-seconds if sign == "-" else seconds)


def _strings(node: Any, path: Path = ()) -> Iterator[tuple[Path, str, bool]]:
    """Yield ``(path, text, is_key)`` for every string key and value in ``node``."""
    if isinstance(node, dict):
        for key, value in node.items():
            here = (*path, key)
            if isinstance(key, str):
                yield here, key, True
            yield from _strings(value, here)
    elif isinstance(node, list):
        for index, item in enumerate(node):
            yield from _strings(item, (*path, index))
    elif isinstance(node, str):
        yield path, node, False


def _allowed(path: Path) -> bool:
    if len(path) < 3 or path[0] != "cases" or not isinstance(path[1], int):
        return False
    return any(
        tuple(path[2 : 2 + len(prefix)]) == prefix and len(path) > 2 + len(prefix) for prefix in _ALLOWED
    )


def _where(path: Path) -> str:
    out = ""
    for part in path:
        out += f"[{part}]" if isinstance(part, int) else (f".{part}" if out else str(part))
    return out


def placeholder_problems(document: dict[str, Any]) -> tuple[list[str], bool]:
    """Return ``(problems, uses_placeholders)`` for a parsed pack document."""
    problems: list[str] = []
    found = False
    for path, text, is_key in _strings(document):
        tokens = _RESERVED.findall(text)
        if not tokens:
            continue
        where = _where(path)
        if is_key:
            problems.append(f"{where}: time placeholders are not allowed in keys")
            continue
        if not _allowed(path):
            problems.append(
                f"{where}: time placeholders are allowed only in boundary or comparison target arguments"
            )
            continue
        for token in tokens:
            problem = token_problem(token)
            if problem:
                problems.append(f"{where}: {problem}")
            else:
                found = True
    if found and document.get("spec_version") != PLACEHOLDER_SPEC_VERSION:
        problems.append(f"time placeholders need spec_version: {PLACEHOLDER_SPEC_VERSION}")
    return problems, found


def uses_placeholders(node: Any) -> bool:
    """Return whether any string value in ``node`` holds a reserved ``${run_utc...}`` token."""
    return any(not is_key and _RESERVED.search(text) for _path, text, is_key in _strings(node))


def resolve(node: Any, anchor: datetime) -> Any:
    """Return a copy of ``node`` with every valid placeholder in string values resolved."""
    if isinstance(node, dict):
        return {key: resolve(value, anchor) for key, value in node.items()}
    if isinstance(node, list):
        return [resolve(item, anchor) for item in node]
    if isinstance(node, str) and "${" in node:
        return _RESERVED.sub(lambda m: format_utc(anchor + _offset(m.group(0))), node)
    return node


def resolve_document(document: dict[str, Any], anchor: datetime) -> dict[str, Any]:
    """Resolve placeholders in the allowed paths only; everything else is returned unchanged."""
    out = dict(document)
    cases = document.get("cases")
    if not isinstance(cases, list):
        return out
    resolved = []
    for case in cases:
        if not isinstance(case, dict):
            resolved.append(case)
            continue
        case = dict(case)
        boundary = case.get("boundary")
        if isinstance(boundary, dict) and "arguments" in boundary:
            case["boundary"] = {**boundary, "arguments": resolve(boundary["arguments"], anchor)}
        comparison = case.get("comparison")
        if "ledger_seed" in case:
            case["ledger_seed"] = resolve(case["ledger_seed"], anchor)
        target = comparison.get("target") if isinstance(comparison, dict) else None
        if isinstance(comparison, dict) and isinstance(target, dict) and "arguments" in target:
            case["comparison"] = {
                **comparison,
                "target": {**target, "arguments": resolve(target["arguments"], anchor)},
            }
        resolved.append(case)
    out["cases"] = resolved
    return out


def anchor_record(anchor: datetime, *, source: str) -> dict[str, str]:
    """The manifest entry for a run's anchor."""
    return {"utc": format_utc(anchor), "source": source, "floor": "minute"}
