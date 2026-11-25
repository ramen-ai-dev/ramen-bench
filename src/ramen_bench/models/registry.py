"""Build a model runner from ``provider:model``. Provider SDKs load only here, on demand.

| Provider            | Extra        | Key variable                              |
|---------------------|--------------|-------------------------------------------|
| ``openai``          | ``openai``   | ``OPENAI_API_KEY``                        |
| ``openai-compatible`` | ``openai`` | ``OPENAI_COMPATIBLE_API_KEY`` (optional)  |
| ``anthropic``       | ``anthropic``| ``ANTHROPIC_API_KEY``                     |
| ``gemini``          | ``gemini``   | ``GEMINI_API_KEY`` or ``GOOGLE_API_KEY``  |

Endpoints accept any ``https://`` origin, and ``http://`` only for ``localhost``
and ``127.0.0.1``. ``openai-compatible`` needs an endpoint.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

from .base import ModelError, ModelRunner

PROVIDERS: dict[str, tuple[str, str, str]] = {
    # provider: (module, class, extra)
    "openai": ("ramen_bench.models._openai", "OpenAIRunner", "openai"),
    "openai-compatible": ("ramen_bench.models._openai", "OpenAIRunner", "openai"),
    "anthropic": ("ramen_bench.models._anthropic", "AnthropicRunner", "anthropic"),
    "gemini": ("ramen_bench.models._gemini", "GeminiRunner", "gemini"),
}
KEY_ENVS: dict[str, tuple[str, ...]] = {
    "openai": ("OPENAI_API_KEY",),
    "openai-compatible": ("OPENAI_COMPATIBLE_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
}
LOCAL_HTTP_HOSTS = frozenset({"localhost", "127.0.0.1"})
DEFAULT_MAX_TOKENS = 1024


class ModelConfigError(ValueError):
    """The model configuration is invalid. Raised before any request is made."""


def parse_model_ref(ref: str) -> tuple[str, str]:
    provider, sep, model = ref.partition(":")
    if not sep or not provider or not model.strip():
        raise ModelConfigError(f"--model must look like provider:model, one of {', '.join(PROVIDERS)}")
    if provider not in PROVIDERS:
        raise ModelConfigError(f"unknown model provider {provider!r}; use one of {', '.join(PROVIDERS)}")
    return provider, model.strip()


def resolve_endpoint(url: str | None) -> str | None:
    """Return a normalised endpoint, or ``None`` for the provider default."""
    if url is None or not url.strip():
        return None
    parts = urlsplit(url.strip())
    if parts.scheme not in ("https", "http") or not parts.hostname:
        raise ModelConfigError("--model-base-url must be an http(s) URL with a host")
    if parts.scheme == "http" and parts.hostname not in LOCAL_HTTP_HOSTS:
        raise ModelConfigError("--model-base-url may use http:// only for localhost or 127.0.0.1")
    if parts.username is not None or parts.password is not None:
        raise ModelConfigError("--model-base-url must not embed credentials")
    if parts.query or parts.fragment:
        raise ModelConfigError("--model-base-url must not carry a query or fragment")
    return url.strip().rstrip("/")


def _api_key(provider: str, env: Mapping[str, str]) -> str | None:
    for name in KEY_ENVS[provider]:
        value = (env.get(name) or "").strip()
        if value:
            return value
    return None


def build_model_runner(
    ref: str,
    *,
    temperature: float | None = 0.0,
    seed: int | None = 0,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    base_url: str | None = None,
    environ: Mapping[str, str] | None = None,
    http_client: Any = None,
) -> ModelRunner:
    """Return a runner for ``ref``. ``http_client`` injects a transport-level client for tests."""
    provider, model = parse_model_ref(ref)
    env = os.environ if environ is None else environ
    endpoint = resolve_endpoint(base_url)
    if provider == "openai-compatible" and endpoint is None:
        raise ModelConfigError("openai-compatible needs --model-base-url")
    if max_tokens < 1:
        raise ModelConfigError("--max-tokens must be at least 1")
    api_key = _api_key(provider, env)
    if api_key is None and provider != "openai-compatible":
        raise ModelConfigError(f"{provider} needs {' or '.join(KEY_ENVS[provider])} in the environment")
    module_name, class_name, extra = PROVIDERS[provider]
    try:
        module = importlib.import_module(module_name)
    except ImportError as error:
        raise ModelError(
            f"the {provider} adapter needs its SDK; install it with: pip install 'ramen-bench[{extra}]'"
        ) from error
    runner_class = getattr(module, class_name)
    runner: ModelRunner = runner_class(
        provider=provider,
        model=model,
        api_key=api_key,
        temperature=temperature,
        seed=seed,
        max_tokens=max_tokens,
        base_url=endpoint,
        http_client=http_client,
    )
    return runner
