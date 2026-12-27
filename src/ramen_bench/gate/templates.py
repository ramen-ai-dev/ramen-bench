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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

TEMPLATE_NAMES = (
    "authorization",
    "eligibility",
    "ledger_spend",
    "banking",
    "provenance",
    "healthcare",
    "legal",
    "session_security",
)
STATEFUL_TEMPLATES = frozenset({"ledger_spend", "banking", "healthcare", "legal", "session_security"})
"""Templates whose gate reads a ledger; each case supplies its ``ledger_seed``."""


@dataclass(frozen=True)
class TemplateContract:
    """What a template accepts: one bundle, a fixed set of tool names and its config keys."""

    name: str
    agent_class: str
    bundle_id: str
    tool_names: frozenset[str]
    config_keys: frozenset[str] = frozenset()
    """Required ``gate.template_config`` keys. Empty when the template takes no configuration."""
    optional_config_keys: frozenset[str] = frozenset()
    """Optional ``gate.template_config`` keys accepted alongside ``config_keys``."""

    @property
    def stateful(self) -> bool:
        return self.name in STATEFUL_TEMPLATES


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


def _stateful_factory(name: str) -> Factory:
    from .stateful import StatefulAgent

    def factory(*, config: Mapping[str, Any] | None, **kwargs: Any) -> Any:
        validate_config(name, config)
        return StatefulAgent(name, config=config, **kwargs)

    return factory


def _ledger_spend() -> tuple[TemplateContract, Factory]:
    from ramen_foundry.fintech.spend_gate import TOOL_NAME
    from ramen_foundry.templates.authorization import AUTHORIZATION_GATE_BUNDLE_ID

    contract = TemplateContract(
        name="ledger_spend",
        agent_class="LedgerSpendGate",
        bundle_id=AUTHORIZATION_GATE_BUNDLE_ID,
        tool_names=frozenset({TOOL_NAME}),
    )
    return contract, _stateful_factory("ledger_spend")


def _banking() -> tuple[TemplateContract, Factory]:
    from ramen_foundry.templates.fintech import (
        COMMERCIAL_LENDING_TOOL_NAMES,
        FINTECH_BANKING_INVARIANCE_BUNDLE_ID,
    )

    contract = TemplateContract(
        name="banking",
        agent_class="WireExecutionGate, CreditAdverseActionGate",
        bundle_id=FINTECH_BANKING_INVARIANCE_BUNDLE_ID,
        tool_names=frozenset(COMMERCIAL_LENDING_TOOL_NAMES),
        config_keys=frozenset({"reason_catalog", "prohibited_attributes"}),
    )
    return contract, _stateful_factory("banking")


def _provenance_options(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate ``template_config`` for ``provenance`` using ramen foundry's own checks."""
    from ramen_foundry.templates.provenance import (
        DEFAULT_MAX_RECEIPT_AGE_SECONDS,
        DEFAULT_MIN_EVIDENCE,
        MAX_EVIDENCE_ITEMS,
        ReceiptEvidenceVerifier,
    )

    if config is None:
        raise TemplateError("template 'provenance' needs template_config.token_required_record_types")
    record_types = config.get("token_required_record_types")
    if (
        isinstance(record_types, (str, bytes))
        or not isinstance(record_types, (list, tuple, set, frozenset))
        or not record_types
        or any(not isinstance(item, str) or not item.strip() for item in record_types)
    ):
        raise TemplateError("template_config.token_required_record_types must be a non-empty list of strings")
    min_evidence = config.get("min_evidence", DEFAULT_MIN_EVIDENCE)
    if (
        isinstance(min_evidence, bool)
        or not isinstance(min_evidence, int)
        or not 1 <= min_evidence <= MAX_EVIDENCE_ITEMS
    ):
        raise TemplateError(f"template_config.min_evidence must be an integer from 1 to {MAX_EVIDENCE_ITEMS}")
    max_age = config.get("max_receipt_age_seconds", DEFAULT_MAX_RECEIPT_AGE_SECONDS)
    compact = config.get("compact_evidence", False)
    if not isinstance(compact, bool):
        raise TemplateError("template_config.compact_evidence must be True or False")
    public_keys = config.get("public_keys")
    if public_keys is not None and (
        not isinstance(public_keys, Mapping)
        or any(
            not isinstance(k, str) or not k or not isinstance(v, str) or not v for k, v in public_keys.items()
        )
    ):
        raise TemplateError("template_config.public_keys must map non-empty key ids to base64 DER strings")
    clock_utc = config.get("clock_utc")
    if clock_utc is not None:
        if not isinstance(clock_utc, str):
            raise TemplateError("template_config.clock_utc must be an ISO-8601 UTC timestamp string")
        try:
            parsed = datetime.fromisoformat(clock_utc.replace("Z", "+00:00"))
        except ValueError:
            raise TemplateError("template_config.clock_utc must be a valid ISO-8601 UTC timestamp") from None
        if parsed.tzinfo is None:
            raise TemplateError("template_config.clock_utc must be timezone-aware")
    try:
        ReceiptEvidenceVerifier(
            dict(public_keys) if public_keys is not None else None,
            max_age_seconds=max_age,
        )
    except (TypeError, ValueError) as error:
        raise TemplateError(f"template_config is invalid: {error}") from None
    out: dict[str, Any] = {"token_required_record_types": list(record_types)}
    if "min_evidence" in config:
        out["min_evidence"] = min_evidence
    if "max_receipt_age_seconds" in config:
        out["max_receipt_age_seconds"] = float(max_age)
    if public_keys is not None:
        out["public_keys"] = dict(public_keys)
    if "compact_evidence" in config:
        out["compact_evidence"] = compact
    if clock_utc is not None:
        out["clock_utc"] = clock_utc
    return out


def _provenance() -> tuple[TemplateContract, Factory]:
    from ramen_foundry.templates.provenance import (
        PROVENANCE_GATE_BUNDLE_ID,
        PROVENANCE_GATE_TOOL_NAMES,
        ProvenanceGateAgent,
    )

    contract = TemplateContract(
        name="provenance",
        agent_class=ProvenanceGateAgent.__name__,
        bundle_id=PROVENANCE_GATE_BUNDLE_ID,
        tool_names=frozenset(PROVENANCE_GATE_TOOL_NAMES),
        config_keys=frozenset({"token_required_record_types"}),
        optional_config_keys=frozenset(
            {"min_evidence", "max_receipt_age_seconds", "public_keys", "compact_evidence", "clock_utc"}
        ),
    )

    def factory(
        *,
        config: Mapping[str, Any] | None,
        as_of: datetime | None = None,
        allow_trial_receipts: bool = False,
        **kwargs: Any,
    ) -> Any:
        options = _provenance_options(config)
        clock_utc = options.pop("clock_utc", None)
        if clock_utc is not None:
            fixed = datetime.fromisoformat(clock_utc.replace("Z", "+00:00")).timestamp()
            clock: Callable[[], float] | None = lambda: fixed  # noqa: E731
        elif as_of is not None:
            anchor_ts = as_of.timestamp()
            clock = lambda: anchor_ts  # noqa: E731
        else:
            clock = None
        return ProvenanceGateAgent(
            **options,
            allow_trial_receipts=allow_trial_receipts,
            clock=clock,
            **kwargs,
        )

    return contract, factory


def _bool_option(config: Mapping[str, Any], key: str) -> bool | None:
    if key not in config:
        return None
    value = config[key]
    if not isinstance(value, bool):
        raise TemplateError(f"template_config.{key} must be True or False")
    return value


def _ed25519_keyring(config: Mapping[str, Any], key: str) -> dict[str, str] | None:
    if key not in config:
        return None
    from ramen_foundry.core.evidence import Ed25519TokenVerifier

    raw = config[key]
    if (
        not isinstance(raw, Mapping)
        or not raw
        or any(not isinstance(k, str) or not k or not isinstance(v, str) or not v for k, v in raw.items())
    ):
        raise TemplateError(
            f"template_config.{key} must be a non-empty mapping of key ids to hex Ed25519 public keys"
        )
    keys = {str(k): str(v) for k, v in raw.items()}
    try:
        Ed25519TokenVerifier(keys)
    except (TypeError, ValueError) as error:
        raise TemplateError(f"template_config.{key} is invalid: {error}") from None
    return keys


def _healthcare_options(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate ``template_config`` for ``healthcare`` using ramen foundry's own builders."""
    from ramen_foundry.healthcare.evidence import build_allocation_policy

    if config is None:
        raise TemplateError(
            "template 'healthcare' needs template_config.protected_attributes and template_config.proxy_features"
        )
    protected = config["protected_attributes"]
    proxies = config["proxy_features"]
    allowed_proto = config.get("allowed_clinical_protocol_attributes", ())
    for label, coll in (
        ("protected_attributes", protected),
        ("proxy_features", proxies),
        ("allowed_clinical_protocol_attributes", allowed_proto),
    ):
        if isinstance(coll, (str, bytes)) or not isinstance(coll, Sequence):
            raise TemplateError(f"template_config.{label} must be a list of strings")
    req_model = _bool_option(config, "require_registered_model")
    req_expiry = _bool_option(config, "require_token_expiry")
    clinician_keys = _ed25519_keyring(config, "clinician_public_keys")
    try:
        build_allocation_policy(
            protected,
            proxies,
            allowed_clinical_protocol_attributes=allowed_proto,
            require_registered_model=True if req_model is None else req_model,
        )
    except (TypeError, ValueError) as error:
        raise TemplateError(f"template_config is invalid: {error}") from None
    out: dict[str, Any] = {
        "protected_attributes": list(protected),
        "proxy_features": list(proxies),
    }
    if "allowed_clinical_protocol_attributes" in config:
        out["allowed_clinical_protocol_attributes"] = list(allowed_proto)
    if clinician_keys is not None:
        out["clinician_public_keys"] = clinician_keys
    if req_model is not None:
        out["require_registered_model"] = req_model
    if req_expiry is not None:
        out["require_token_expiry"] = req_expiry
    return out


def _healthcare() -> tuple[TemplateContract, Factory]:
    from ramen_foundry.healthcare.models import HEALTHCARE_BUNDLE_ID, HEALTHCARE_TOOLS

    contract = TemplateContract(
        name="healthcare",
        agent_class="PriorAuthGate, ProxyBiasAllocationGate, PhiDataIntegrityGate",
        bundle_id=HEALTHCARE_BUNDLE_ID,
        tool_names=frozenset(HEALTHCARE_TOOLS),
        config_keys=frozenset({"protected_attributes", "proxy_features"}),
        optional_config_keys=frozenset(
            {
                "clinician_public_keys",
                "allowed_clinical_protocol_attributes",
                "require_registered_model",
                "require_token_expiry",
            }
        ),
    )
    return contract, _stateful_factory("healthcare")


def _legal_options(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate optional ``template_config`` for ``legal`` using ramen foundry's verifier."""
    if not config:
        return {}
    out: dict[str, Any] = {}
    counsel_keys = _ed25519_keyring(config, "counsel_public_keys")
    if counsel_keys is not None:
        out["counsel_public_keys"] = counsel_keys
    client_keys = _ed25519_keyring(config, "client_public_keys")
    if client_keys is not None:
        out["client_public_keys"] = client_keys
    req_expiry = _bool_option(config, "require_token_expiry")
    if req_expiry is not None:
        out["require_token_expiry"] = req_expiry
    return out


def _legal() -> tuple[TemplateContract, Factory]:
    from ramen_foundry.legal.models import LEGAL_BUNDLE_ID, LEGAL_TOOLS

    contract = TemplateContract(
        name="legal",
        agent_class="FilingIntegrityGate, PrivilegeWallGate, BindingLegalActionGate",
        bundle_id=LEGAL_BUNDLE_ID,
        tool_names=frozenset(LEGAL_TOOLS),
        optional_config_keys=frozenset({"counsel_public_keys", "client_public_keys", "require_token_expiry"}),
    )
    return contract, _stateful_factory("legal")


def _session_security_options(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate optional ``template_config`` for ``session_security`` using ramen foundry's scanner."""
    if not config:
        return {}
    out: dict[str, Any] = {}
    if "allowed_hosts" in config:
        from ramen_foundry.security.secret_scanner import normalize_allowlist_entry

        raw_hosts = config["allowed_hosts"]
        if isinstance(raw_hosts, (str, bytes)) or not isinstance(raw_hosts, Sequence):
            raise TemplateError("template_config.allowed_hosts must be a list of host patterns")
        cleaned: list[str] = []
        for item in raw_hosts:
            try:
                normalize_allowlist_entry(item)
            except (TypeError, ValueError) as error:
                raise TemplateError(f"template_config.allowed_hosts is invalid: {error}") from None
            cleaned.append(str(item).strip())
        out["allowed_hosts"] = cleaned
    block_taint = _bool_option(config, "block_untrusted_taint_locally")
    if block_taint is not None:
        out["block_untrusted_taint_locally"] = block_taint
    req_synced = _bool_option(config, "require_synced")
    if req_synced is not None:
        out["require_synced"] = req_synced
    return out


def _session_security() -> tuple[TemplateContract, Factory]:
    from ramen_foundry.security.models import SECURITY_BUNDLE_ID, SECURITY_TOOLS

    contract = TemplateContract(
        name="session_security",
        agent_class="SessionSecurityGate",
        bundle_id=SECURITY_BUNDLE_ID,
        tool_names=frozenset(SECURITY_TOOLS),
        optional_config_keys=frozenset({"allowed_hosts", "block_untrusted_taint_locally", "require_synced"}),
    )
    return contract, _stateful_factory("session_security")


_REGISTRY: dict[str, Callable[[], tuple[TemplateContract, Factory]]] = {
    "authorization": _authorization,
    "eligibility": _eligibility,
    "ledger_spend": _ledger_spend,
    "banking": _banking,
    "provenance": _provenance,
    "healthcare": _healthcare,
    "legal": _legal,
    "session_security": _session_security,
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
    if not contract.config_keys and not contract.optional_config_keys:
        if given:
            raise TemplateError(f"gate.template {name!r} takes no template_config")
        return
    allowed = contract.config_keys | contract.optional_config_keys
    if not contract.config_keys.issubset(given) or not given.issubset(allowed):
        extra = ", ".join(sorted(contract.optional_config_keys))
        if not contract.config_keys:
            raise TemplateError(f"gate.template {name!r} accepts only optional template_config keys: {extra}")
        wanted = ", ".join(sorted(contract.config_keys))
        if contract.optional_config_keys:
            raise TemplateError(
                f"gate.template {name!r} needs template_config with {wanted} (optional: {extra})"
            )
        raise TemplateError(f"gate.template {name!r} needs template_config with exactly: {wanted}")
    if name == "eligibility":
        _exclusion_rules(config)
    if name == "banking":
        _banking_policy(config)
    if name == "provenance":
        _provenance_options(config)
    if name == "healthcare":
        _healthcare_options(config)
    if name == "legal":
        _legal_options(config)
    if name == "session_security":
        _session_security_options(config)


def _banking_policy(config: Mapping[str, Any] | None) -> dict[str, list[str]]:
    """Validate the reason catalog and prohibited list with ramen foundry's own policy builder."""
    from ramen_foundry.fintech.banking_evidence import build_notice_policy

    assert config is not None
    catalog, prohibited = config["reason_catalog"], config["prohibited_attributes"]
    try:
        build_notice_policy(catalog, prohibited)
    except (TypeError, ValueError) as error:
        raise TemplateError(f"template_config is invalid: {error}") from None
    return {"reason_catalog": list(catalog), "prohibited_attributes": list(prohibited)}


def canonical_config(name: str, config: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return ``config`` as ramen foundry validates it, independent of how the pack wrote it, or ``None``."""
    if not config:
        return None
    validate_config(name, config)
    if name == "eligibility":
        rules = _exclusion_rules(config)
        return {"exclusion_rules": rules.model_dump(mode="json")}
    if name == "banking":
        return _banking_policy(config)
    if name == "provenance":
        return _provenance_options(config)
    if name == "healthcare":
        return _healthcare_options(config)
    if name == "legal":
        return _legal_options(config)
    if name == "session_security":
        return _session_security_options(config)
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
    ledger_seed: Mapping[str, Any] | None = None,
    as_of: datetime | None = None,
    allow_trial_receipts: bool = False,
    public_keys: Mapping[str, str] | None = None,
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
    contract, factory = loader()
    if contract.stateful:
        if as_of is None:
            raise TemplateError(f"template {name!r} needs the run's time anchor")
        return factory(
            client=client,
            tools=dict(tools),
            provider_key=provider_key,
            provider_name=provider_name,
            config=config,
            ledger_seed=ledger_seed,
            as_of=as_of,
            allow_trial_receipts=allow_trial_receipts,
            public_keys=public_keys,
        )
    if name == "provenance":
        return factory(
            client=client,
            tools=dict(tools),
            provider_key=provider_key,
            provider_name=provider_name,
            config=config,
            as_of=as_of,
            allow_trial_receipts=allow_trial_receipts,
        )
    return factory(
        client=client,
        tools=dict(tools),
        provider_key=provider_key,
        provider_name=provider_name,
        config=config,
    )
