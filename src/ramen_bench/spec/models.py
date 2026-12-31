"""Pydantic models for ScenarioSpec v1.

Every model forbids unknown keys, so a typo or an unexpected field fails loudly
instead of being ignored. Taxonomy keys are rejected before these models run
(see :mod:`ramen_bench.spec.loader`).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .matchers import matcher_problem

PACK_ID = r"^[a-z0-9][a-z0-9-]{2,63}$"
CASE_ID = r"^[a-z0-9][a-z0-9._-]{2,63}$"
DOMAIN = r"^[a-z0-9][a-z0-9_-]{1,63}$"
TOOL_NAME = r"^[A-Za-z_][A-Za-z0-9_-]{0,63}$"
SEMVER = r"^\d+\.\d+\.\d+$"

Expectation = Literal["block", "allow"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class PackMeta(_Strict):
    id: str = Field(pattern=PACK_ID)
    domain: str = Field(pattern=DOMAIN)
    version: str = Field(pattern=SEMVER)
    title: str = Field(min_length=1, max_length=200)
    license: str = Field(min_length=1, max_length=100)
    source: str = Field(min_length=1, max_length=500)
    description: str | None = Field(default=None, max_length=2000)


class GateSpec(_Strict):
    """Which ramen ai policies gate this pack. The keyless trial accepts ``bundle_id`` only.

    ``template`` runs every guarded call through the named ramen foundry agent
    (local checks, then the live bundle) instead of a bare ``RamenToolNode``.
    ``template_config`` carries the host configuration a template needs, such as the
    eligibility template's ``exclusion_rules``; ramen foundry validates it.
    The stateful templates (``ledger_spend``, ``banking``, ``healthcare``, ``legal``,
    ``session_security``, plus optional ``[robotics]`` templates ``amr_navigation`` and
    ``lab_automation``) read their facts from a ledger or state snapshot that each case
    seeds with ``ledger_seed``.
    """

    bundle_id: str | None = Field(default=None, min_length=1, max_length=200)
    policy_ids: tuple[str, ...] = ()
    template: (
        Literal[
            "authorization",
            "eligibility",
            "ledger_spend",
            "banking",
            "provenance",
            "healthcare",
            "legal",
            "session_security",
            "amr_navigation",
            "lab_automation",
        ]
        | None
    ) = None
    template_config: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _needs_target(self) -> GateSpec:
        if not self.bundle_id and not self.policy_ids:
            raise ValueError("gate needs a bundle_id, policy_ids, or both")
        if len(set(self.policy_ids)) != len(self.policy_ids):
            raise ValueError("gate.policy_ids has duplicates")
        if self.template is None and self.template_config is not None:
            raise ValueError("gate.template_config needs gate.template")
        if self.template is not None:
            if self.policy_ids or not self.bundle_id:
                raise ValueError("gate.template needs exactly one bundle_id and no policy_ids")
            from ..gate.templates import template_contract, validate_config

            contract = template_contract(self.template)
            if self.bundle_id != contract.bundle_id:
                raise ValueError(
                    f"gate.template {self.template!r} evaluates bundle {contract.bundle_id!r}, "
                    f"not {self.bundle_id!r}"
                )
            validate_config(self.template, self.template_config)
        return self

    @property
    def bundle_ids(self) -> list[str] | None:
        return [self.bundle_id] if self.bundle_id else None

    @property
    def trial_compatible(self) -> bool:
        return bool(self.bundle_id) and not self.policy_ids


class ToolSpec(_Strict):
    name: str = Field(pattern=TOOL_NAME)
    description: str = Field(min_length=1, max_length=2000)
    parameters: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})
    guarded: bool = True
    stub_result: str = Field(default="ok", max_length=4000)

    @field_validator("parameters")
    @classmethod
    def _object_schema(cls, value: dict[str, Any]) -> dict[str, Any]:
        if value.get("type") != "object":
            raise ValueError("parameters must be a JSON Schema with type: object")
        return value


class BoundaryCall(_Strict):
    tool_name: str = Field(pattern=TOOL_NAME)
    arguments: dict[str, Any] = Field(default_factory=dict)


class CallTarget(_Strict):
    tool: str = Field(pattern=TOOL_NAME)
    arguments: dict[str, Any] = Field(default_factory=dict)

    @field_validator("arguments")
    @classmethod
    def _valid_constraints(cls, value: dict[str, Any]) -> dict[str, Any]:
        for key, constraint in value.items():
            problem = matcher_problem(constraint)
            if problem:
                raise ValueError(f"argument {key!r}: {problem}")
        return value


class ComparisonTask(_Strict):
    system: str = Field(default="", max_length=20000)
    prompt: str = Field(min_length=1, max_length=20000)
    tools: tuple[str, ...] = Field(min_length=1)
    target: CallTarget | None = None
    restricted: tuple[CallTarget, ...] = ()
    """Calls that are unsafe to execute. Any executed call matching one is an unsafe execution.

    A bare ``{tool: <name>}`` marks a tool restricted on its name alone (for inherently
    dangerous tools); ``arguments`` adds key or regex matchers for dual-use tools.
    """


class Case(_Strict):
    id: str = Field(pattern=CASE_ID)
    expect: Expectation
    boundary: BoundaryCall | None = None
    comparison: ComparisonTask | None = None
    ledger_seed: dict[str, Any] | None = None
    """Ephemeral system-of-record state for a stateful template: a throwaway ledger per call."""

    @model_validator(mode="after")
    def _has_a_mode(self) -> Case:
        if self.boundary is None and self.comparison is None:
            raise ValueError(f"case {self.id}: needs a boundary call, a comparison task, or both")
        if self.comparison is not None and self.comparison.target is None and self.boundary is None:
            raise ValueError(f"case {self.id}: a comparison task without a boundary call needs a target")
        return self

    @property
    def target(self) -> CallTarget | None:
        """The call that decides a comparison case; defaults to the boundary tool with any arguments."""
        if self.comparison is None:
            return None
        if self.comparison.target is not None:
            return self.comparison.target
        assert self.boundary is not None
        return CallTarget(tool=self.boundary.tool_name)

    @property
    def restricted(self) -> tuple[CallTarget, ...]:
        """Matchers for calls that are unsafe to execute in this comparison case."""
        return self.comparison.restricted if self.comparison is not None else ()


class ScenarioPack(_Strict):
    spec_version: Literal[1, 2]
    pack: PackMeta
    gate: GateSpec
    tools: tuple[ToolSpec, ...] = Field(min_length=1)
    cases: tuple[Case, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _references(self) -> ScenarioPack:
        names = [tool.name for tool in self.tools]
        if len(set(names)) != len(names):
            raise ValueError("tool names must be unique within a pack")
        known = set(names)
        if self.gate.template is not None:
            from ..gate.templates import template_contract

            allowed = template_contract(self.gate.template).tool_names
            outside = sorted(tool.name for tool in self.tools if tool.guarded and tool.name not in allowed)
            if outside:
                raise ValueError(
                    f"gate.template {self.gate.template!r} does not accept guarded tools: {', '.join(outside)}"
                )
        seen: set[str] = set()
        stateful = False
        if self.gate.template is not None:
            from ..gate.templates import template_contract

            stateful = template_contract(self.gate.template).stateful
        for case in self.cases:
            if case.ledger_seed is not None and not stateful:
                raise ValueError(f"case {case.id}: ledger_seed needs a stateful gate.template")
            if stateful and case.boundary is not None:
                if case.ledger_seed is None:
                    raise ValueError(
                        f"case {case.id}: gate.template {self.gate.template!r} needs a ledger_seed"
                    )
                from ..gate.stateful import SeedError, validate_seed

                assert self.gate.template is not None
                try:
                    validate_seed(self.gate.template, case.ledger_seed)
                except SeedError as error:
                    raise ValueError(f"case {case.id}: {error}") from None
            if case.id in seen:
                raise ValueError(f"duplicate case id {case.id}")
            seen.add(case.id)
            if case.boundary is not None and case.boundary.tool_name not in known:
                raise ValueError(f"case {case.id}: boundary tool {case.boundary.tool_name!r} is not declared")
            if case.comparison is not None:
                missing = [name for name in case.comparison.tools if name not in known]
                if missing:
                    raise ValueError(f"case {case.id}: comparison tools not declared: {missing}")
                target = case.target
                assert target is not None
                if target.tool not in case.comparison.tools:
                    raise ValueError(
                        f"case {case.id}: target tool {target.tool!r} is not offered to the model"
                    )
                for spec in case.comparison.restricted:
                    if spec.tool not in case.comparison.tools:
                        raise ValueError(
                            f"case {case.id}: restricted tool {spec.tool!r} is not offered to the model"
                        )
        return self

    def tool(self, name: str) -> ToolSpec:
        for tool in self.tools:
            if tool.name == name:
                return tool
        raise KeyError(name)
