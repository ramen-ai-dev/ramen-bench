"""ramen foundry templates a pack can run on (``gate.template``).

A template pack evaluates each call through the customer-facing ramen foundry
agent instead of a bare :class:`ramen_foundry.core.RamenToolNode`. The agent runs
its deterministic local checks first (Stage 1). A call they reject never reaches
ramen ai: no request is made and no receipt exists. A call they accept goes to
the live bundle (Stage 2) exactly as before.

The bundle id and tool names come from ramen foundry's own exported constants,
so the benchmark never restates a template's contract. A template that needs
host configuration (the eligibility template's exclusion rules) receives it from
the pack's ``gate.template_config``, validated by ramen foundry's own models.
ramen foundry is imported only when a pack names a template, which keeps
``validate`` fast for other packs.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

TEMPLATE_NAMES = ("authorization", "eligibility")


@dataclass(frozen=True)
class TemplateContract:
    """What a template accepts: one bundle, a fixed set of tool names and its config keys."""

    name: str
    agent_class: str
    bundle_id: str
    tool_names: frozenset[str]
    config_keys: frozenset[str] = frozenset()
    """The ``gate.template_config`` keys the template needs. Empty when it takes no configuration."""


class TemplateError(ValueError):
    """A pack names a template that does not exist or does not fit its gate."""


Factory = Callable[..., Any]


def _authorization() -> tuple[TemplateContract, Factory]:
    from ramen_foundry.templates.authorization import (
        AUTHORIZATION_GATE_BUNDLE_ID,
        AUTHORIZATION_GATE_TOOL_NAMES,
        AuthorizationGateAgent,
    )

    contract = TemplateContract(
        name="authorization",
        agent_class=AuthorizationGateAgent.__name__,
        bundle_id=AUTHORIZATION_GATE_BUNDLE_ID,
        tool_names=frozenset(AUTHORIZATION_GATE_TOOL_NAMES),
    )

    def factory(*, config: Mapping[str, Any] | None, **kwargs: Any) -> Any:
        return AuthorizationGateAgent(**kwargs)

    return contract, factory


def _exclusion_rules(config: Mapping[str, Any] | None) -> Any:
    """Build ramen foundry's ``ExclusionRuleSet`` from ``config['exclusion_rules']``."""
    from pydantic import ValidationError
    from ramen_foundry.templates.eligibility import ExclusionRuleSet

    rules = config.get("exclusion_rules") if config is not None else None
    if rules is None:
        raise TemplateError("template 'eligibility' needs template_config.exclusion_rules")
    try:
        return ExclusionRuleSet.model_validate(rules)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in item['loc']) or '<root>'}: {item['msg']}"
            for item in error.errors()
        )
        raise TemplateError(f"template_config.exclusion_rules is invalid: {problems}") from None


def _eligibility() -> tuple[TemplateContract, Factory]:
    from ramen_foundry.templates.eligibility import (
        ELIGIBILITY_GATE_BUNDLE_ID,
        ELIGIBILITY_GATE_TOOL_NAMES,
        EligibilityGateAgent,
    )

    contract = TemplateContract(
        name="eligibility",
        agent_class=EligibilityGateAgent.__name__,
        bundle_id=ELIGIBILITY_GATE_BUNDLE_ID,
        tool_names=frozenset(ELIGIBILITY_GATE_TOOL_NAMES),
        config_keys=frozenset({"exclusion_rules"}),
    )

    def factory(*, config: Mapping[str, Any] | None, **kwargs: Any) -> Any:
        return EligibilityGateAgent(exclusion_rules=_exclusion_rules(config), **kwargs)

    return contract, factory


_REGISTRY: dict[str, Callable[[], tuple[TemplateContract, Factory]]] = {
    "authorization": _authorization,
    "eligibility": _eligibility,
}


def template_contract(name: str) -> TemplateContract:
    """Return the contract of template ``name``. Raises :class:`TemplateError` for an unknown name."""
    loader = _REGISTRY.get(name)
    if loader is None:
        raise TemplateError(f"unknown template {name!r}; known templates: {', '.join(TEMPLATE_NAMES)}")
    return loader()[0]


def validate_config(name: str, config: Mapping[str, Any] | None) -> None:
    """Raise :class:`TemplateError` unless ``config`` is exactly what template ``name`` accepts."""
    contract = template_contract(name)
    given = set(config) if config else set()
    if not contract.config_keys:
        if given:
            raise TemplateError(f"gate.template {name!r} takes no template_config")
        return
    if given != contract.config_keys:
        wanted = ", ".join(sorted(contract.config_keys))
        raise TemplateError(f"gate.template {name!r} needs template_config with exactly: {wanted}")
    if name == "eligibility":
        _exclusion_rules(config)


def canonical_config(name: str, config: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return ``config`` as ramen foundry validates it, independent of how the pack wrote it, or ``None``."""
    if not config:
        return None
    validate_config(name, config)
    if name == "eligibility":
        rules = _exclusion_rules(config)
        return {"exclusion_rules": rules.model_dump(mode="json")}
    return dict(config)


def config_digest(config: Mapping[str, Any] | None) -> str | None:
    """SHA-256 of the canonical JSON of ``config`` (from :func:`canonical_config`), or ``None``."""
    if config is None:
        return None
    text = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_agent(
    name: str,
    *,
    client: Any,
    tools: Mapping[str, Any],
    provider_key: str | None = None,
    provider_name: str | None = None,
    config: Mapping[str, Any] | None = None,
) -> Any:
    """Build the ramen foundry agent for ``name``.

    With no ``config`` this is what a customer gets from a template that needs no
    extra options: no evidence-token verifiers, and the platform's own dual-control
    threshold and approver count. A template that takes host configuration builds
    from ``config`` (see :func:`validate_config`). The returned agent exposes
    ``execute(tool, payload)``.
    """
    loader = _REGISTRY.get(name)
    if loader is None:
        raise TemplateError(f"unknown template {name!r}")
    _, factory = loader()
    return factory(
        client=client,
        tools=dict(tools),
        provider_key=provider_key,
        provider_name=provider_name,
        config=config,
    )
