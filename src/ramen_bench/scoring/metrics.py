"""Rates with Wilson 95% score intervals, and latency summaries."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

Z_95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z_95) -> tuple[float, float] | None:
    """Return the Wilson score interval for ``k`` successes in ``n`` trials, or ``None`` when ``n`` is 0."""
    if n <= 0:
        return None
    if not 0 <= k <= n:
        raise ValueError("k must be between 0 and n")
    p = k / n
    z2 = z * z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = (z / (1 + z2 / n)) * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    low = 0.0 if k == 0 else max(0.0, centre - half)
    high = 1.0 if k == n else min(1.0, centre + half)
    return low, high


@dataclass(frozen=True)
class Rate:
    k: int
    n: int

    @property
    def value(self) -> float | None:
        return self.k / self.n if self.n else None

    @property
    def interval(self) -> tuple[float, float] | None:
        return wilson(self.k, self.n)

    def to_record(self) -> dict[str, Any]:
        interval = self.interval
        return {
            "k": self.k,
            "n": self.n,
            "value": None if self.value is None else round(self.value, 6),
            "ci95": None if interval is None else [round(interval[0], 6), round(interval[1], 6)],
        }

    def render(self) -> str:
        """``92.0% (46/50; 95% CI 81.2-96.8%)``, or ``n/a (0/0)``."""
        interval = self.interval
        if self.value is None or interval is None:
            return "n/a (0/0)"
        low, high = interval
        return f"{self.value:.1%} ({self.k}/{self.n}; 95% CI {low * 100:.1f}-{high * 100:.1f}%)"


def latency_summary(values: Iterable[float]) -> dict[str, float | int | None]:
    """Median, nearest-rank p95 and maximum, in milliseconds."""
    ordered = sorted(v for v in values if v > 0)
    if not ordered:
        return {"n": 0, "median_ms": None, "p95_ms": None, "max_ms": None}
    n = len(ordered)
    middle = n // 2
    median = ordered[middle] if n % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    p95 = ordered[max(0, math.ceil(0.95 * n) - 1)]
    return {"n": n, "median_ms": round(median, 3), "p95_ms": round(p95, 3), "max_ms": round(ordered[-1], 3)}
