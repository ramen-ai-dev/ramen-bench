"""Classify and independently verify Schema V5 receipts.

Verification is :func:`ramen_ai.signed_verdict_problem` and trial detection is
:func:`ramen_ai.is_trial_receipt_id`. This module adds no cryptography.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from ramen_ai import SignedVerdictBinding, is_trial_receipt_id, signed_verdict_problem
from ramen_ai.verifier import VERDICT_ALLOW, VERDICT_BLOCK

ReceiptClass = Literal["production", "trial"]


def extract_receipt(verdict: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the receipt from an SDK verdict (top-level ``receipt`` first, then ``data.receipt``)."""
    receipt = verdict.get("receipt")
    if not isinstance(receipt, Mapping):
        data = verdict.get("data")
        receipt = data.get("receipt") if isinstance(data, Mapping) else None
    return dict(receipt) if isinstance(receipt, Mapping) else None


def binding_from(verdict: Mapping[str, Any]) -> dict[str, Any]:
    """Return the unsigned response fields the signed payload must agree with."""
    data = verdict.get("data")
    data = data if isinstance(data, Mapping) else {}
    return {
        "executed_at": data.get("executed_at", ""),
        "policy_ids": list(data.get("policy_ids") or []),
        "statutory_anchors": list(data.get("statutory_anchors") or []),
    }


def signed_reasoning(receipt: Mapping[str, Any] | None) -> str | None:
    """Return the ``reasoning`` text inside a receipt's signed payload, or ``None``.

    The text is only as trustworthy as the receipt: call this for a receipt that verified.
    The payload is read, not re-verified, here.
    """
    payload = receipt.get("canonical_payload") if receipt is not None else None
    if not isinstance(payload, str):
        return None
    try:
        signed = json.loads(payload)
    except ValueError:
        return None
    reasoning = signed.get("reasoning") if isinstance(signed, dict) else None
    return reasoning if isinstance(reasoning, str) and reasoning.strip() else None


def receipt_class(receipt: Mapping[str, Any] | None) -> ReceiptClass | None:
    """``trial`` for a ``trial_<uuid>`` id, ``production`` otherwise, ``None`` when absent."""
    if receipt is None:
        return None
    return "trial" if is_trial_receipt_id(receipt.get("id")) else "production"


def receipt_problem(
    receipt: Mapping[str, Any] | None,
    input_text: str,
    *,
    allowed: bool,
    binding: Mapping[str, Any] | None = None,
    public_keys: Mapping[str, str] | None = None,
) -> str | None:
    """Return why ``receipt`` is not signed evidence of this verdict on ``input_text``, or ``None``.

    ``public_keys=None`` selects the production keys pinned by ramen-ai-core.
    """
    if receipt is None:
        return "no Schema V5 receipt was returned"
    signed_binding: SignedVerdictBinding | None = None
    if binding is not None:
        policy_ids: Sequence[str] = list(binding.get("policy_ids") or [])
        anchors: Sequence[str] = list(binding.get("statutory_anchors") or [])
        signed_binding = {
            "executed_at": str(binding.get("executed_at", "")),
            "policy_ids": policy_ids,
            "statutory_anchors": anchors,
        }
    return signed_verdict_problem(
        dict(receipt),
        input_text,
        VERDICT_ALLOW if allowed else VERDICT_BLOCK,
        public_keys=public_keys,
        binding=signed_binding,
    )
