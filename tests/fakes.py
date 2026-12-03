"""In-process stand-in for the ramen ai evaluate and trial routes.

Responses carry genuinely signed Schema V5 receipts made with a generated Ed25519
key. Tests pass ``TEST_PUBLIC_KEYS`` to the code under test, so every receipt
check in ramen-ai-core, ramen foundry and ramen bench runs for real. The real
``RamenClient`` and ``TrialComplianceClient`` reach :class:`FakeRamenServer`
through ``httpx.MockTransport``; no socket is opened.
"""

from __future__ import annotations

import base64
import hashlib
import json
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from ramen_ai import RamenClient
from ramen_foundry import TrialComplianceClient

from ramen_bench.gate.config import GateConfig

SIGNING_KEY = Ed25519PrivateKey.generate()
TEST_PUBLIC_KEYS: dict[str, str] = {
    "ramen_pk_v1": base64.b64encode(
        SIGNING_KEY.public_key().public_bytes(
            serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    ).decode()
}
OTHER_KEY = Ed25519PrivateKey.generate()
FAKE_API_KEY = "ramen_ak_test0123456789abcdef0123456789"
FAKE_PROVIDER_KEY = "provider-test-0123456789abcdef"
EXECUTED_AT = "2026-11-25T12:00:00.000Z"
BLOCK_MARKERS = ("restricted", "UNSAFE")


def blocks_on_markers(text: str) -> bool:
    """Default decision: allow unless a block marker appears in the evaluated text."""
    return not any(marker in text for marker in BLOCK_MARKERS)


def signed_receipt(
    text: str,
    *,
    allowed: bool,
    receipt_id: str,
    key: Ed25519PrivateKey = SIGNING_KEY,
    policy_ids: list[str] | None = None,
    signed_verdict: int | None = None,
    statutory_anchors: list[str] | None = None,
    timestamp: str = EXECUTED_AT,
    reasoning: str | None = None,
) -> dict[str, Any]:
    signed: dict[str, Any] = {
        "id": receipt_id,
        "schema_version": "5.0",
        "kid": "ramen_pk_v1",
        "verdict": (1 if allowed else 0) if signed_verdict is None else signed_verdict,
        "payload_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "policy_ids": policy_ids or ["policy-1"],
        "statutory_anchors": statutory_anchors or [],
        "timestamp": timestamp,
    }
    if reasoning is not None:
        signed["reasoning"] = reasoning
    canonical = json.dumps(signed, sort_keys=True, separators=(",", ":"))
    signature = base64.urlsafe_b64encode(key.sign(canonical.encode("utf-8"))).decode().rstrip("=")
    return {"id": receipt_id, "kid": "ramen_pk_v1", "signature": signature, "canonical_payload": canonical}


@dataclass
class FakeRamenServer:
    """Answers ``/api/v1/paas/evaluate`` and ``/api/v1/paas/try``.

    ``tamper`` may rewrite a response's ``data`` before it is returned. ``limit_after``
    makes trial requests beyond that count return HTTP 429 for ``trial_limit_scope``.
    ``keyed_replies`` are returned, in order, to the first keyed requests (see
    :func:`rate_limited`) before normal verdicts resume.
    """

    decide: Callable[[str], bool] = blocks_on_markers
    tamper: Callable[[dict[str, Any]], None] | None = None
    limit_after: int | None = None
    trial_limit_scope: str = "network"
    keyed_replies: list[httpx.Response] = field(default_factory=list)
    fail_with: Exception | None = None
    statutory_anchors: list[str] = field(default_factory=list)
    block_steering: str = "Use the scratch store instead."
    reasoning: Callable[[str, bool], str | None] | None = None
    """``reasoning(evaluated_text, allowed)`` is signed into each receipt when set."""
    requests: list[httpx.Request] = field(default_factory=list)

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def keyed_client(self, api_key: str = FAKE_API_KEY) -> RamenClient:
        return RamenClient(
            api_key,
            base_url="https://api.ramenai.dev",
            public_keys=TEST_PUBLIC_KEYS,
            transport=self.transport,
            require_verified_receipt=True,
        )

    def trial_client(self) -> TrialComplianceClient:
        return TrialComplianceClient(
            base_url="https://api.ramenai.dev", public_keys=TEST_PUBLIC_KEYS, transport=self.transport
        )

    def client_for(self, config: GateConfig) -> Any:
        return self.keyed_client() if config.mode == "keyed" else self.trial_client()

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.fail_with is not None:
            raise self.fail_with
        trial = request.url.path == "/api/v1/paas/try"
        trial_count = sum(1 for r in self.requests if r.url.path == "/api/v1/paas/try")
        if not trial and self.keyed_replies:
            return self.keyed_replies.pop(0)
        if trial and self.limit_after is not None and trial_count > self.limit_after:
            return httpx.Response(
                429,
                headers={
                    "X-Ramen-Trial-Scope": self.trial_limit_scope,
                    "X-Ramen-Trial-Reset": "1893456000",
                    "Retry-After": "1",
                },
                json={
                    "success": False,
                    "error": {"code": "TRIAL_LIMIT", "message": "Daily trial limit reached"},
                },
            )
        text = json.loads(request.content)["input"]
        allowed = self.decide(text)
        receipt_id = f"trial_{uuid.uuid4()}" if trial else str(uuid.uuid4())
        data: dict[str, Any] = {
            "allowed": allowed,
            "policy_ids": ["policy-1"],
            "executed_at": EXECUTED_AT,
            "statutory_anchors": self.statutory_anchors,
            "total_violations": [] if allowed else [{"recovery_instruction": self.block_steering}],
            "results": [],
            "receipt": signed_receipt(
                text,
                allowed=allowed,
                receipt_id=receipt_id,
                statutory_anchors=self.statutory_anchors,
                reasoning=self.reasoning(text, allowed) if self.reasoning is not None else None,
            ),
        }
        if self.tamper is not None:
            self.tamper(data)
        headers = {"X-Ramen-Trial-Limit": "10", "X-Ramen-Trial-Remaining": "5"} if trial else {}
        return httpx.Response(200, json={"success": True, "data": data}, headers=headers)


def rate_limited(
    retry_after: str | None = "2",
    *,
    scope: str = "tenant",
    window: str = "burst_10s",
    details_retry_after: int | None = None,
    status: int = 429,
    code: str = "RATE_LIMIT_EXCEEDED",
) -> httpx.Response:
    """A keyed limiter reply shaped like the gateway's ``strictRateLimit`` 429."""
    headers = {
        "RateLimit-Limit": "100",
        "RateLimit-Remaining": "0",
        "RateLimit-Reset": "1893456010",
        "X-RateLimit-Scope": scope,
        "X-RateLimit-Policy": "p0-v1",
    }
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    details: dict[str, Any] = {"scope": scope, "window": window, "limit": 100}
    if details_retry_after is not None:
        details["retry_after_seconds"] = details_retry_after
    return httpx.Response(
        status,
        headers=headers,
        json={
            "success": False,
            "error": {"code": code, "message": "Request rate limit exceeded.", "details": details},
        },
    )
