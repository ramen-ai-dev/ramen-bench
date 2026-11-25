"""Shared pytest configuration: offline by default, isolated from local credentials."""

from __future__ import annotations

import socket
from pathlib import Path

import pytest

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "scenarios"

_ISOLATED_ENV = (
    "RAMEN_API_KEY",
    "RAMEN_BASE_URL",
    "RAMEN_ALLOW_CUSTOM_BASE_URL",
    "RAMEN_PROVIDER_KEY",
    "RAMEN_SHADOW_MODE",
    "RAMEN_BENCH_HELDOUT_DIR",
    "OPENAI_API_KEY",
    "OPENAI_COMPATIBLE_API_KEY",
    "OPENAI_BASE_URL",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_BASE_URL",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
)


@pytest.fixture(autouse=True)
def _no_network_outside_live_tests(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse every socket connection in offline tests.

    No default test may reach api.ramenai.dev, including the keyless trial route,
    or any model provider. ``live`` tests opt out.
    """
    if request.node.get_closest_marker("live"):
        return

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("an offline test attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep a developer's credentials, endpoints and held-out directory out of every test."""
    for name in _ISOLATED_ENV:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def fixtures_root() -> Path:
    return FIXTURES
