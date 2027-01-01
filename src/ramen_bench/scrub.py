"""Remove credentials before text reaches logs, errors or run files.

Two layers:

* :func:`scrub` removes known secret values and credential-shaped patterns from
  free text (reasons, steering, model output).
* :func:`remove_secrets` removes only known secret values, recursively, from a
  whole record. Evaluated text and receipts keep their exact bytes, so they can
  be re-verified later.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

REDACTED = "[redacted]"
_MIN_SECRET_LENGTH = 4

# (pattern, replacement); group 1 keeps the field label so the redaction stays readable.
_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)\b(authorization\s*[:=]\s*)(?:bearer\s+|basic\s+)?[^\s,;'\"]+"), rf"\g<1>{REDACTED}"),
    (re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{8,}"), REDACTED),
    (
        re.compile(
            r"(?i)\b((?:x-)?api[_-]?key|x-goog-api-key|provider[_-]?key|ramen_api_key|ramen_provider_key)"
            r"(\s*[:=]\s*)['\"]?[^\s,;'\"]+"
        ),
        rf"\g<1>\g<2>{REDACTED}",
    ),
    (re.compile(r"\bramen_ak_[A-Za-z0-9_-]{8,}"), REDACTED),
    (re.compile(r"\brmn_[A-Za-z0-9_-]{8,}"), REDACTED),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"), REDACTED),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{30,}"), REDACTED),
)


def _known(secrets: Iterable[str | None]) -> list[str]:
    return sorted({s for s in secrets if s and len(s) >= _MIN_SECRET_LENGTH}, key=len, reverse=True)


def scrub(text: object, secrets: Iterable[str | None] = ()) -> str:
    """Return ``text`` as a string with known secrets and credential patterns redacted."""
    result = str(text)
    for secret in _known(secrets):
        result = result.replace(secret, REDACTED)
    for pattern, replacement in _RULES:
        result = pattern.sub(replacement, result)
    return result


def remove_secrets(value: Any, secrets: Iterable[str | None]) -> Any:
    """Return a copy of ``value`` with every known secret value replaced in every string."""
    known = _known(secrets)
    if not known:
        return value

    def walk(node: Any) -> Any:
        if isinstance(node, str):
            for secret in known:
                node = node.replace(secret, REDACTED)
            return node
        if isinstance(node, dict):
            return {walk(k) if isinstance(k, str) else k: walk(v) for k, v in node.items()}
        if isinstance(node, (list, tuple)):
            return [walk(item) for item in node]
        return node

    return walk(value)
