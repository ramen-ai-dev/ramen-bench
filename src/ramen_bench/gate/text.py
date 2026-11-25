"""The exact text ramen ai evaluates for one tool call.

This matches ``ramen_foundry.core.RamenToolNode`` byte for byte (pinned by
``tests/test_parity.py``). The receipt's signed ``payload_hash`` is the SHA-256
of this string, so offline verification needs it unchanged.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from ramen_ai import TRIAL_MAX_BODY_BYTES


def evaluated_text(tool_name: str, arguments: Mapping[str, Any]) -> str:
    """Return the string evaluated for ``tool_name`` called with ``arguments``."""
    return json.dumps(
        {"tool": tool_name, "arguments": dict(arguments)},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def trial_body_bytes(text: str, bundle_id: str) -> int:
    """Return the size of the keyless trial request body for ``text`` and one bundle."""
    body = json.dumps({"input": text, "bundle_ids": [bundle_id]}, separators=(",", ":"), ensure_ascii=False)
    return len(body.encode("utf-8"))


def fits_trial(text: str, bundle_id: str) -> bool:
    """Return whether the trial would accept ``text`` for ``bundle_id`` without a 413."""
    return trial_body_bytes(text, bundle_id) <= TRIAL_MAX_BODY_BYTES
