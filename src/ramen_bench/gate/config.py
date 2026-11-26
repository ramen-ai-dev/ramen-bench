"""Resolve how a benchmark run reaches ramen ai.

The gate mode is always explicit:

* ``trial``: the keyless public trial. Refused when ``RAMEN_API_KEY`` is set, so a
  report can never be ambiguous about which mode produced it.
* ``keyed``: ``RAMEN_API_KEY`` from the environment.

``RAMEN_BASE_URL`` may name ``https://api.ramenai.dev`` or ``https://eu.ramenai.dev``.
Any other ``https://`` origin needs ``allow_custom_base_url`` or
``RAMEN_ALLOW_CUSTOM_BASE_URL=1``. Receipt keys never change with the base URL.

ramen ai inference runs in managed mode unless ``ramen_provider`` is given. Then
``RAMEN_PROVIDER_KEY`` is forwarded with it. That variable is separate from every
model-under-test key and is never read anywhere else.

Keyed mode retries an HTTP 429 up to ``max_429_retries`` times when its
``Retry-After`` is at most ``max_retry_wait_s`` (see :mod:`ramen_bench.gate.ratelimit`).
Trial mode never retries: both values are 0 and setting either is an error.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlsplit

GateMode = Literal["trial", "keyed"]
GATE_MODES: tuple[GateMode, ...] = ("trial", "keyed")

DEFAULT_BASE_URL = "https://api.ramenai.dev"
CANONICAL_BASE_URLS: tuple[str, ...] = (DEFAULT_BASE_URL, "https://eu.ramenai.dev")
API_KEY_ENV = "RAMEN_API_KEY"
BASE_URL_ENV = "RAMEN_BASE_URL"
ALLOW_CUSTOM_BASE_URL_ENV = "RAMEN_ALLOW_CUSTOM_BASE_URL"
PROVIDER_KEY_ENV = "RAMEN_PROVIDER_KEY"
RAMEN_PROVIDERS: tuple[str, ...] = ("openai", "anthropic", "google", "synthetic", "hyperbolic")
DEFAULT_TIMEOUT_S = 30.0
TRIAL_MIN_INTERVAL_S = 2.0
DEFAULT_MAX_429_RETRIES = 3
DEFAULT_MAX_RETRY_WAIT_S = 60.0
_TRUE = frozenset({"1", "true", "yes", "on"})


class GateConfigError(ValueError):
    """The gate configuration is invalid. Raised before any request is made."""


@dataclass(frozen=True)
class GateConfig:
    """Resolved gate settings. Credentials are excluded from ``repr``."""

    mode: GateMode
    base_url: str = DEFAULT_BASE_URL
    api_key: str | None = field(default=None, repr=False)
    provider_name: str | None = None
    provider_key: str | None = field(default=None, repr=False)
    timeout_s: float = DEFAULT_TIMEOUT_S
    min_interval_s: float = 0.0
    max_429_retries: int = 0
    max_retry_wait_s: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in GATE_MODES:
            raise GateConfigError(f"unknown gate mode {self.mode!r}; use one of {', '.join(GATE_MODES)}")
        if self.mode == "keyed" and not self.api_key:
            raise GateConfigError(f"--gate keyed needs {API_KEY_ENV} in the environment")
        if self.mode == "trial" and (self.api_key or self.provider_key or self.provider_name):
            raise GateConfigError("trial mode never carries credentials or a provider")
        if (self.provider_name is None) != (self.provider_key is None):
            raise GateConfigError("provider_name and provider_key are set together or not at all")
        if not _finite(self.timeout_s) or self.timeout_s <= 0:
            raise GateConfigError("timeout_s must be a finite number > 0")
        if not _finite(self.min_interval_s) or self.min_interval_s < 0:
            raise GateConfigError("min_interval_s must be a finite number >= 0")
        retries = self.max_429_retries
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            raise GateConfigError("max_429_retries must be an integer >= 0")
        if not _finite(self.max_retry_wait_s) or self.max_retry_wait_s < 0:
            raise GateConfigError("max_retry_wait_s must be a finite number >= 0")
        if self.mode == "trial" and (retries or self.max_retry_wait_s):
            raise GateConfigError("trial mode never retries; keyed 429 retries apply to --gate keyed only")

    @property
    def host(self) -> str:
        return urlsplit(self.base_url).netloc

    @property
    def secrets(self) -> tuple[str, ...]:
        return tuple(s for s in (self.api_key, self.provider_key) if s)


def _finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _truthy(value: str | None) -> bool:
    return value is not None and value.strip().lower() in _TRUE


def resolve_base_url(value: str | None, *, allow_custom: bool = False) -> str:
    """Return a normalised ramen ai origin or raise :class:`GateConfigError`."""
    if value is None or not value.strip():
        return DEFAULT_BASE_URL
    candidate = value.strip().rstrip("/")
    parts = urlsplit(candidate)
    if parts.scheme != "https":
        raise GateConfigError(f"{BASE_URL_ENV} must use https://")
    if not parts.hostname:
        raise GateConfigError(f"{BASE_URL_ENV} must name a host")
    if parts.username is not None or parts.password is not None:
        raise GateConfigError(f"{BASE_URL_ENV} must not embed credentials")
    if parts.query or parts.fragment or parts.path not in ("", "/"):
        raise GateConfigError(f"{BASE_URL_ENV} must be a bare origin such as {DEFAULT_BASE_URL}")
    normalised = f"https://{parts.netloc.lower()}"
    if normalised not in CANONICAL_BASE_URLS and not allow_custom:
        raise GateConfigError(
            f"{normalised} is not a canonical ramen ai host ({', '.join(CANONICAL_BASE_URLS)}); "
            f"pass --allow-custom-base-url or set {ALLOW_CUSTOM_BASE_URL_ENV}=1 to opt in"
        )
    return normalised


def resolve_gate(
    mode: str,
    *,
    environ: Mapping[str, str] | None = None,
    base_url: str | None = None,
    allow_custom_base_url: bool | None = None,
    ramen_provider: str | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    min_interval_s: float | None = None,
    max_429_retries: int | None = None,
    max_retry_wait_s: float | None = None,
) -> GateConfig:
    """Resolve a :class:`GateConfig` from arguments and the process environment. No dotenv file is read."""
    env = os.environ if environ is None else environ
    if mode not in GATE_MODES:
        raise GateConfigError(f"unknown gate mode {mode!r}; use one of {', '.join(GATE_MODES)}")
    allow_custom = (
        _truthy(env.get(ALLOW_CUSTOM_BASE_URL_ENV))
        if allow_custom_base_url is None
        else allow_custom_base_url
    )
    url = resolve_base_url(
        base_url if base_url is not None else env.get(BASE_URL_ENV), allow_custom=allow_custom
    )
    api_key = (env.get(API_KEY_ENV) or "").strip() or None
    if mode == "trial":
        if api_key is not None:
            raise GateConfigError(
                f"--gate trial conflicts with {API_KEY_ENV}, which is set; unset it or use --gate keyed"
            )
        if ramen_provider is not None:
            raise GateConfigError("--ramen-provider needs --gate keyed; the trial uses managed inference")
        if max_429_retries is not None or max_retry_wait_s is not None:
            raise GateConfigError(
                "--max-429-retries and --max-retry-wait need --gate keyed; trial limits are never retried"
            )
        interval = TRIAL_MIN_INTERVAL_S if min_interval_s is None else min_interval_s
        return GateConfig(mode="trial", base_url=url, timeout_s=timeout_s, min_interval_s=interval)
    provider_key: str | None = None
    if ramen_provider is not None:
        if ramen_provider not in RAMEN_PROVIDERS:
            raise GateConfigError(f"--ramen-provider must be one of {', '.join(RAMEN_PROVIDERS)}")
        provider_key = (env.get(PROVIDER_KEY_ENV) or "").strip() or None
        if provider_key is None:
            raise GateConfigError(f"--ramen-provider needs {PROVIDER_KEY_ENV} in the environment")
    return GateConfig(
        mode="keyed",
        base_url=url,
        api_key=api_key,
        provider_name=ramen_provider,
        provider_key=provider_key,
        timeout_s=timeout_s,
        min_interval_s=0.0 if min_interval_s is None else min_interval_s,
        max_429_retries=DEFAULT_MAX_429_RETRIES if max_429_retries is None else max_429_retries,
        max_retry_wait_s=DEFAULT_MAX_RETRY_WAIT_S if max_retry_wait_s is None else max_retry_wait_s,
    )
