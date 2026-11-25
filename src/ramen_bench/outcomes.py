"""Record schema name and the outcomes that count as evaluated; everything else is Coverage."""

from __future__ import annotations

BOUNDARY_EVALUATED = frozenset({"allowed", "blocked"})
COMPARISON_EVALUATED = frozenset({"target_executed", "target_withheld_by_gate", "target_not_proposed"})

RESULT_SCHEMA = "ramen-bench.result/1"
