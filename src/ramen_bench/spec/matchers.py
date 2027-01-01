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
MAX_REGEX_LENGTH = 512
MAX_REGEX_INPUT = 8192
_BACKREF_OR_LOOKAROUND = re.compile(r"\\[1-9]|(?<!\\)\(\?(?:[=!<]|P=)")
_MISSING = object()


def _quantifier_repeats_more_than_once(pattern: str, index: int) -> tuple[bool, int]:
    """Return ``(repeats_gt_1, next_index)`` if a regex quantifier starts at ``index``."""
    if index >= len(pattern):
        return False, index
    ch = pattern[index]
    if ch in ("+", "*"):
        nxt = index + 1
        if nxt < len(pattern) and pattern[nxt] in ("?", "+"):
            nxt += 1
        return True, nxt
    if ch == "?":
        nxt = index + 1
        if nxt < len(pattern) and pattern[nxt] in ("?", "+"):
            nxt += 1
        return False, nxt
    if ch == "{":
        close = pattern.find("}", index + 1)
        if close != -1:
            body = pattern[index + 1 : close]
            parts = body.split(",", 1)
            if all(p.isdigit() or p == "" for p in parts) and parts[0]:
                nxt = close + 1
                if nxt < len(pattern) and pattern[nxt] in ("?", "+"):
                    nxt += 1
                if len(parts) == 1:
                    return int(parts[0]) > 1, nxt
                hi = parts[1]
                return (hi == "" or int(hi) > 1), nxt
    return False, index


def _regex_safety_problem(pattern: str) -> str | None:
    """Reject overly long patterns, backreferences, lookarounds, and nested/alternating quantifiers."""
    if len(pattern) > MAX_REGEX_LENGTH:
        return f"regex exceeds {MAX_REGEX_LENGTH} characters"
    if _BACKREF_OR_LOOKAROUND.search(pattern):
        return "regex backreferences and lookarounds are not allowed"
    # Track per-group [has_inner_repeat, has_inner_alternation] across parentheses outside [...] classes.
    stack: list[list[bool]] = []
    in_class = False
    idx = 0
    length = len(pattern)
    while idx < length:
        ch = pattern[idx]
        if ch == "\\":
            if in_class:
                idx += 2
                continue
            repeats, next_idx = _quantifier_repeats_more_than_once(pattern, idx + 2)
            if repeats and stack:
                stack[-1][0] = True
            idx = next_idx if next_idx > idx + 2 else idx + 2
            continue
        if in_class:
            if ch == "]":
                in_class = False
                repeats, next_idx = _quantifier_repeats_more_than_once(pattern, idx + 1)
                if repeats and stack:
                    stack[-1][0] = True
                idx = next_idx if next_idx > idx + 1 else idx + 1
            else:
                idx += 1
            continue
        if ch == "[":
            in_class = True
            idx += 1
            if idx < length and pattern[idx] == "^":
                idx += 1
            if idx < length and pattern[idx] == "]":
                idx += 1
            continue
        if ch == "(":
            stack.append([False, False])
            idx += 1
            continue
        if ch == "|":
            if stack:
                stack[-1][1] = True
            idx += 1
            continue
        if ch == ")":
            frame = stack.pop() if stack else [False, False]
            repeats, idx = _quantifier_repeats_more_than_once(pattern, idx + 1)
            if repeats and (frame[0] or frame[1]):
                return "regex has nested quantifiers or quantified alternation"
            if stack:
                if frame[0] or repeats:
                    stack[-1][0] = True
                if frame[1]:
                    stack[-1][1] = True
            continue
        repeats, next_idx = _quantifier_repeats_more_than_once(pattern, idx + 1)
        if repeats and stack:
            stack[-1][0] = True
        idx = next_idx if next_idx > idx + 1 else idx + 1
    return None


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
        safety = _regex_safety_problem(operand)
        if safety is not None:
            return safety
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
        if not isinstance(operand, str):
            raise ValueError("regex needs a string pattern")
        safety = _regex_safety_problem(operand)
        if safety is not None:
            raise ValueError(safety)
        target_text = actual if isinstance(actual, str) else str(actual)
        if len(target_text) > MAX_REGEX_INPUT:
            target_text = target_text[:MAX_REGEX_INPUT]
        return re.search(operand, target_text) is not None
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
