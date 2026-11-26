"""Explicit, recorded backoff for keyed HTTP 429 responses.

Only a keyed :class:`ramen_ai.RamenApiError` with status 429 is ever retried. A
keyless trial error (:class:`ramen_ai.RamenTrialError`, including every
``TrialLimitError`` scope) is never retried. A retry happens only when the
response names a wait (``Retry-After``, or the body's ``retry_after_seconds``)
within ``max_retry_wait_s``, fewer than ``max_429_retries`` retries have been
made for the call, and the stub tool has not run. Every 429, retried or not,
becomes a :class:`RateLimitEvent` in the private run record and the manifest.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Literal

from ramen_ai import RamenApiError, RamenTrialError

from .._time import utc_now

_DIGITS = re.compile(r"[0-9]+")

Action = Literal["retry", "stop"]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _non_negative_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) and number >= 0 else None


def _header_int(headers: Mapping[str, str], name: str) -> int | None:
    value = headers.get(name)
    text = value.strip() if isinstance(value, str) else ""
    return int(text) if _DIGITS.fullmatch(text) else None


def parse_retry_after(value: str | None, *, now: Callable[[], datetime] = _utc_now) -> float | None:
    """Return the ``Retry-After`` wait in seconds (delta seconds or HTTP date), or ``None``."""
    if value is None:
        return None
    text = value.strip()
    if _DIGITS.fullmatch(text):
        return float(int(text))
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return float(max(0, math.ceil((when - now()).total_seconds())))


def keyed_rate_limit(error: BaseException | None) -> RamenApiError | None:
    """Return ``error`` when it is a keyed HTTP 429; trial errors never qualify."""
    if isinstance(error, RamenApiError) and not isinstance(error, RamenTrialError) and error.status == 429:
        return error
    return None


@dataclass(frozen=True)
class RateLimitEvent:
    """One keyed 429 and what the gate did about it."""

    attempt: int
    status: int
    code: str
    scope: str | None
    window: str | None
    limit: int | None
    remaining: int | None
    reset_epoch_seconds: int | None
    retry_after_s: float | None
    action: Action
    waited_s: float
    stop_reason: str | None
    timestamp: str

    @property
    def label(self) -> str:
        return f"{self.scope or 'unknown'}/{self.window or 'unknown'}"

    def to_record(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt,
            "status": self.status,
            "code": self.code,
            "scope": self.scope,
            "window": self.window,
            "limit": self.limit,
            "remaining": self.remaining,
            "reset_epoch_seconds": self.reset_epoch_seconds,
            "retry_after_s": self.retry_after_s,
            "action": self.action,
            "waited_s": self.waited_s,
            "stop_reason": self.stop_reason,
            "timestamp": self.timestamp,
        }

    def notice(self, max_retries: int) -> str:
        """One console line, so a wait or a stop is never silent."""
        if self.action == "retry":
            return f"gate 429 ({self.label}): waiting {self.waited_s:g}s, retry {self.attempt}/{max_retries}"
        return f"gate 429 ({self.label}): not retried; {self.stop_reason}"


def decide(
    error: RamenApiError,
    *,
    attempt: int,
    max_retries: int,
    max_wait_s: float,
    executed: bool,
    now: Callable[[], datetime] = _utc_now,
) -> RateLimitEvent:
    """Classify the ``attempt``-th 429 of one call as a retry or a stop."""
    headers = error.response.headers
    details = error.details if isinstance(error.details, Mapping) else {}
    scope_header = headers.get("X-RateLimit-Scope")
    scope = scope_header.strip() if scope_header else details.get("scope")
    window = details.get("window")
    wait = parse_retry_after(headers.get("Retry-After"), now=now)
    if wait is None:
        wait = _non_negative_number(details.get("retry_after_seconds"))
    limit = _header_int(headers, "RateLimit-Limit")
    if limit is None and isinstance(details.get("limit"), int) and not isinstance(details.get("limit"), bool):
        limit = int(details["limit"])
    label = f"{scope or 'unknown'}/{window or 'unknown'}"
    stop_reason: str | None = None
    if executed:
        stop_reason = "the tool already ran, so the call is not repeated"
    elif wait is None:
        stop_reason = "the response carried no Retry-After"
    elif wait > max_wait_s:
        stop_reason = f"Retry-After {wait:g}s exceeds the {max_wait_s:g}s ceiling"
    elif max_retries == 0:
        stop_reason = "keyed 429 retries are disabled"
    elif attempt > max_retries:
        done = attempt - 1
        stop_reason = f"still limited after {done} retr{'y' if done == 1 else 'ies'}"
    if stop_reason is not None:
        stop_reason = f"ramen ai rate limit reached ({label}); {stop_reason}"
    return RateLimitEvent(
        attempt=attempt,
        status=error.status,
        code=str(error.code),
        scope=str(scope) if scope else None,
        window=str(window) if window else None,
        limit=limit,
        remaining=_header_int(headers, "RateLimit-Remaining"),
        reset_epoch_seconds=_header_int(headers, "RateLimit-Reset"),
        retry_after_s=wait,
        action="stop" if stop_reason is not None else "retry",
        waited_s=0.0 if stop_reason is not None or wait is None else wait,
        stop_reason=stop_reason,
        timestamp=utc_now(),
    )


def summarize(events: Iterable[RateLimitEvent]) -> dict[str, Any]:
    """Neutral run totals for the manifest and the Markdown report."""
    items = list(events)
    windows: dict[str, int] = {}
    for event in items:
        windows[event.label] = windows.get(event.label, 0) + 1
    return {
        "events": len(items),
        "retried": sum(1 for e in items if e.action == "retry"),
        "stopped": sum(1 for e in items if e.action == "stop"),
        "waited_s": round(sum(e.waited_s for e in items), 3),
        "by_window": dict(sorted(windows.items())),
    }
