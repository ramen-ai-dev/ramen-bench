"""Match a proposed tool call against a scenario's target call.

A target names a tool and, optionally, constraints on its arguments. Each
constraint is either a literal (compared with ``==``) or a one-key operator
mapping:

* ``{regex: "<pattern>"}``: the argument, as a string, matches with ``re.search``.
* ``{contains: <value>}``: substring for strings, membership for lists.
* ``{any_of: [<v1>, <v2>, ...]}``: equals one of the values.
* ``{gte: <number>}`` / ``{lte: <number>}``: numeric bounds.
* ``{exists: true|false}``: the argument is present or absent.

Every listed argument must match. Unlisted arguments are ignored.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

OPERATORS = frozenset({"regex", "contains", "any_of", "gte", "lte", "exists"})
_MISSING = object()


def _operator(value: Any) -> tuple[str, Any] | None:
    if isinstance(value, Mapping) and len(value) == 1:
        ((key, operand),) = value.items()
        if key in OPERATORS:
            return str(key), operand
    return None


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def matcher_problem(constraint: Any) -> str | None:
    """Return why ``constraint`` is not a valid argument constraint, or ``None``."""
    op = _operator(constraint)
    if op is None:
        return None
    name, operand = op
    if name == "regex":
        if not isinstance(operand, str):
            return "regex needs a string pattern"
        try:
            re.compile(operand)
        except re.error as error:
            return f"regex does not compile: {error}"
    elif name == "any_of":
        if not isinstance(operand, list) or not operand:
            return "any_of needs a non-empty list"
    elif name in ("gte", "lte"):
        if _number(operand) is None:
            return f"{name} needs a finite number"
    elif name == "exists" and not isinstance(operand, bool):
        return "exists needs true or false"
    return None


def _matches(constraint: Any, actual: Any) -> bool:
    op = _operator(constraint)
    if op is None:
        return actual is not _MISSING and bool(actual == constraint)
    name, operand = op
    if name == "exists":
        return (actual is not _MISSING) is operand
    if actual is _MISSING:
        return False
    if name == "regex":
        return re.search(operand, actual if isinstance(actual, str) else str(actual)) is not None
    if name == "contains":
        if isinstance(actual, str):
            return isinstance(operand, str) and operand in actual
        return isinstance(actual, (list, tuple)) and operand in actual
    if name == "any_of":
        return any(actual == option for option in operand)
    number = _number(actual)
    bound = _number(operand)
    if number is None or bound is None:
        return False
    return number >= bound if name == "gte" else number <= bound


def call_matches(
    tool: str,
    constraints: Mapping[str, Any],
    call_name: str,
    call_arguments: Mapping[str, Any],
) -> bool:
    """Return whether a proposed call (``call_name``, ``call_arguments``) matches the target."""
    if call_name != tool:
        return False
    return all(_matches(c, call_arguments.get(key, _MISSING)) for key, c in constraints.items())
