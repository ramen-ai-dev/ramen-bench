"""Importing ramen bench and running its CLI help never loads a model provider SDK."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PROVIDER_MODULES = ("openai", "anthropic", "google.genai")

PROBE = f"""
import sys, contextlib, io
import ramen_bench, ramen_bench.cli, ramen_bench.orchestrate, ramen_bench.audit
import ramen_bench.runners.boundary, ramen_bench.runners.comparison, ramen_bench.models.registry
with contextlib.redirect_stdout(io.StringIO()):
    try:
        ramen_bench.cli.main(["--help"])
    except SystemExit:
        pass
    ramen_bench.cli.main(["validate", "tests/fixtures/scenarios"])
loaded = [m for m in {PROVIDER_MODULES!r} if m in sys.modules]
print(",".join(loaded))
"""


def test_no_provider_sdk_is_imported_eagerly() -> None:
    result = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [sys.executable, "-c", PROBE], capture_output=True, text=True, check=True, cwd=ROOT
    )
    assert result.stdout.strip() == ""
