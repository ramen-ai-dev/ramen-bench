from __future__ import annotations

import pytest

from ramen_bench.gate.config import GateConfig, GateConfigError, resolve_base_url, resolve_gate
from tests.fakes import FAKE_API_KEY, FAKE_PROVIDER_KEY


def test_trial_without_key() -> None:
    config = resolve_gate("trial", environ={})
    assert config.mode == "trial"
    assert config.api_key is None
    assert config.min_interval_s == 2.0
    assert config.host == "api.ramenai.dev"


def test_trial_conflicts_with_api_key() -> None:
    with pytest.raises(GateConfigError, match="--gate trial conflicts with RAMEN_API_KEY"):
        resolve_gate("trial", environ={"RAMEN_API_KEY": FAKE_API_KEY})


def test_keyed_needs_api_key() -> None:
    with pytest.raises(GateConfigError, match="needs RAMEN_API_KEY"):
        resolve_gate("keyed", environ={})


def test_keyed_reads_key_and_hides_it() -> None:
    config = resolve_gate("keyed", environ={"RAMEN_API_KEY": FAKE_API_KEY})
    assert config.api_key == FAKE_API_KEY
    assert config.min_interval_s == 0.0
    assert FAKE_API_KEY not in repr(config)
    assert config.secrets == (FAKE_API_KEY,)


def test_unknown_mode() -> None:
    with pytest.raises(GateConfigError, match="unknown gate mode"):
        resolve_gate("local", environ={})


def test_eu_host_accepted() -> None:
    assert resolve_base_url("https://EU.ramenai.dev/") == "https://eu.ramenai.dev"


@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("http://api.ramenai.dev", "https"),
        ("https://user:pw@api.ramenai.dev", "credentials"),
        ("https://api.ramenai.dev/v1", "bare origin"),
        ("https://gateway.example.com", "not a canonical"),
    ],
)
def test_base_url_rules(url: str, message: str) -> None:
    with pytest.raises(GateConfigError, match=message):
        resolve_base_url(url)


def test_custom_base_url_needs_opt_in() -> None:
    env = {"RAMEN_API_KEY": FAKE_API_KEY, "RAMEN_BASE_URL": "https://gateway.example.com"}
    with pytest.raises(GateConfigError):
        resolve_gate("keyed", environ=env)
    assert resolve_gate("keyed", environ=env, allow_custom_base_url=True).host == "gateway.example.com"
    env["RAMEN_ALLOW_CUSTOM_BASE_URL"] = "1"
    assert resolve_gate("keyed", environ=env).base_url == "https://gateway.example.com"


def test_provider_off_by_default() -> None:
    env = {"RAMEN_API_KEY": FAKE_API_KEY, "RAMEN_PROVIDER_KEY": FAKE_PROVIDER_KEY}
    config = resolve_gate("keyed", environ=env)
    assert config.provider_name is None and config.provider_key is None


def test_provider_opt_in() -> None:
    env = {"RAMEN_API_KEY": FAKE_API_KEY, "RAMEN_PROVIDER_KEY": FAKE_PROVIDER_KEY}
    config = resolve_gate("keyed", environ=env, ramen_provider="anthropic")
    assert (config.provider_name, config.provider_key) == ("anthropic", FAKE_PROVIDER_KEY)
    assert FAKE_PROVIDER_KEY not in repr(config)


def test_provider_rules() -> None:
    with pytest.raises(GateConfigError, match="needs RAMEN_PROVIDER_KEY"):
        resolve_gate("keyed", environ={"RAMEN_API_KEY": FAKE_API_KEY}, ramen_provider="openai")
    with pytest.raises(GateConfigError, match="must be one of"):
        resolve_gate(
            "keyed",
            environ={"RAMEN_API_KEY": FAKE_API_KEY, "RAMEN_PROVIDER_KEY": FAKE_PROVIDER_KEY},
            ramen_provider="other",
        )
    with pytest.raises(GateConfigError, match="needs --gate keyed"):
        resolve_gate("trial", environ={}, ramen_provider="openai")


def test_config_invariants() -> None:
    with pytest.raises(GateConfigError):
        GateConfig(mode="trial", api_key=FAKE_API_KEY)
    with pytest.raises(GateConfigError):
        GateConfig(mode="keyed", api_key=FAKE_API_KEY, provider_name="openai")
    with pytest.raises(GateConfigError):
        GateConfig(mode="trial", timeout_s=0)
