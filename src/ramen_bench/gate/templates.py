"""ramen foundry templates a pack can run on (``gate.template``).

A template pack evaluates each call through the customer-facing ramen foundry
agent instead of a bare :class:`ramen_foundry.core.RamenToolNode`. The agent runs
its deterministic local checks first (Stage 1). A call they reject never reaches
ramen ai: no request is made and no receipt exists. A call they accept goes to
the live bundle (Stage 2) exactly as before.

The bundle id and tool names come from ramen foundry's own exported constants,
so the benchmark never restates a template's contract. ramen foundry is imported
only when a pack names a template, which keeps ``validate`` fast for other packs.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

TEMPLATE_NAMES = ("authorization",)


@dataclass(frozen=True)
class TemplateContract:
    """What a template accepts: one bundle and a fixed set of tool names."""

    name: str
    agent_class: str
    bundle_id: str
    tool_names: frozenset[str]


def _authorization() -> tuple[TemplateContract, Callable[..., Any]]:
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
    return contract, AuthorizationGateAgent


_REGISTRY: dict[str, Callable[[], tuple[TemplateContract, Callable[..., Any]]]] = {
    "authorization": _authorization,
}


class TemplateError(ValueError):
    """A pack names a template that does not exist or does not fit its gate."""


def template_contract(name: str) -> TemplateContract:
    """Return the contract of template ``name``. Raises :class:`TemplateError` for an unknown name."""
    loader = _REGISTRY.get(name)
    if loader is None:
        raise TemplateError(f"unknown template {name!r}; known templates: {', '.join(TEMPLATE_NAMES)}")
    return loader()[0]


def build_agent(
    name: str,
    *,
    client: Any,
    tools: Mapping[str, Any],
    provider_key: str | None = None,
    provider_name: str | None = None,
) -> Any:
    """Build the ramen foundry agent for ``name`` with its default configuration.

    The default configuration is what a customer gets from the template with no
    extra options: no evidence-token verifiers, and the platform's own dual-control
    threshold and approver count. The returned agent exposes ``execute(tool, payload)``.
    """
    loader = _REGISTRY.get(name)
    if loader is None:
        raise TemplateError(f"unknown template {name!r}")
    _, factory = loader()
    return factory(client=client, tools=dict(tools), provider_key=provider_key, provider_name=provider_name)
