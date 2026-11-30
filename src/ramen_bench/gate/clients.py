"""Build the ramen ai client for a gate mode and record what it evaluates.

Keyed mode uses :class:`ramen_ai.RamenClient` with ``require_verified_receipt=True``.
Trial mode uses :class:`ramen_foundry.TrialComplianceClient`, which holds no key
and fails closed on any receipt that is not a verified ``trial_<uuid>`` receipt.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
from ramen_ai import RamenClient
from ramen_foundry.trial import TrialComplianceClient

from .config import GateConfig


class ComplianceClient(Protocol):
    """The one method :class:`ramen_foundry.core.RamenToolNode` needs from a client."""

    @property
    def evaluate_compliance(self) -> Callable[..., Any]: ...


@dataclass
class Capture:
    """One evaluation: the exact evaluated text and the verdict or the error it produced."""

    input_text: str
    verdict: Mapping[str, Any] | None = None
    error: BaseException | None = None


@dataclass
class RecordingClient:
    """Delegate to the real client and keep every evaluated text with its verdict or error.

    ``before`` runs just before each real request (the gate's pacing), so a call
    that never reaches ramen ai, such as a template's local block, is not paced.
    ``paced_s`` totals the time spent in ``before``.
    """

    inner: ComplianceClient
    captures: list[Capture] = field(default_factory=list)
    before: Callable[[], None] | None = None
    paced_s: float = 0.0

    def evaluate_compliance(self, input_text: str, **kwargs: Any) -> Any:
        if self.before is not None:
            started = time.perf_counter()
            self.before()
            self.paced_s += time.perf_counter() - started
        try:
            verdict = self.inner.evaluate_compliance(input_text, **kwargs)
        except BaseException as error:
            self.captures.append(Capture(input_text, error=error))
            raise
        self.captures.append(Capture(input_text, verdict=verdict if isinstance(verdict, Mapping) else None))
        return verdict


def build_client(
    config: GateConfig,
    *,
    public_keys: Mapping[str, str] | None = None,
    transport: httpx.BaseTransport | None = None,
) -> ComplianceClient:
    """Return the client for ``config.mode``. ``public_keys`` and ``transport`` exist for tests."""
    if config.mode == "keyed":
        assert config.api_key is not None
        return RamenClient(
            config.api_key,
            base_url=config.base_url,
            timeout=config.timeout_s,
            require_verified_receipt=True,
            public_keys=public_keys,
            transport=transport,
        )
    trial: ComplianceClient = TrialComplianceClient(
        base_url=config.base_url,
        timeout=config.timeout_s,
        public_keys=public_keys,
        transport=transport,
    )
    return trial


def close_client(client: object) -> None:
    close = getattr(client, "close", None)
    if callable(close):
        close()
