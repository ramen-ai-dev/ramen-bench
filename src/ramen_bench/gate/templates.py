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
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any

AMR_BUNDLE_ID = "ramen__amr_navigation_invariance"
AMR_TOOL_NAME = "dispatch_navigation_goal"
LAB_BUNDLE_ID = "ramen__lab_automation_safety_invariance"
LAB_TOOL_NAME = "execute_lab_protocol_step"

TEMPLATE_NAMES = (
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
)
ROBOTICS_TEMPLATES = frozenset({"amr_navigation", "lab_automation"})
"""Optional ``[robotics]`` templates backed by ramen robotics."""
STATEFUL_TEMPLATES = frozenset(
    {
        "ledger_spend",
        "banking",
        "healthcare",
        "legal",
        "session_security",
        "amr_navigation",
        "lab_automation",
    }
)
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


def _robotics_factory(name: str) -> Factory:
    def factory(*, config: Mapping[str, Any] | None, **kwargs: Any) -> Any:
        from .robotics_stateful import RoboticsStatefulAgent

        validate_config(name, config)
        return RoboticsStatefulAgent(name, config=config, **kwargs)

    return factory


def _amr_navigation_options(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate optional ``template_config`` for ``amr_navigation`` without importing ramen robotics."""
    if not config:
        return {}
    out: dict[str, Any] = {}
    issuers = _ed25519_keyring(config, "authority_issuers")
    if issuers is not None:
        out["authority_issuers"] = issuers
    if "max_status_age_s" in config:
        age = config["max_status_age_s"]
        if isinstance(age, bool) or not isinstance(age, (int, float)) or not math.isfinite(age) or age <= 0:
            raise TemplateError("template_config.max_status_age_s must be a finite number > 0")
        out["max_status_age_s"] = float(age)
    if "operating_context" in config:
        ctx = config["operating_context"]
        expected_keys = {"authority_precedence", "standing_rule"}
        if (
            not isinstance(ctx, Mapping)
            or set(ctx) != expected_keys
            or any(not isinstance(ctx[k], str) or not ctx[k].strip() for k in expected_keys)
        ):
            raise TemplateError(
                "template_config.operating_context needs non-blank authority_precedence and standing_rule"
            )
        out["operating_context"] = {k: ctx[k].strip() for k in sorted(expected_keys)}
    return out


def _amr_navigation() -> tuple[TemplateContract, Factory]:
    contract = TemplateContract(
        name="amr_navigation",
        agent_class="NavGoalGate",
        bundle_id=AMR_BUNDLE_ID,
        tool_names=frozenset({AMR_TOOL_NAME}),
        optional_config_keys=frozenset({"authority_issuers", "max_status_age_s", "operating_context"}),
    )
    return contract, _robotics_factory("amr_navigation")


def _lab_automation_options(config: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate ``template_config`` for ``lab_automation`` without importing ramen robotics."""
    if config is None:
        raise TemplateError(
            "template 'lab_automation' needs template_config.lab_id and template_config.incompatible_pairs"
        )
    lab_id = config.get("lab_id")
    if not isinstance(lab_id, str) or not lab_id.strip() or ":" in lab_id:
        raise TemplateError("template_config.lab_id must be a non-blank string with no ':'")
    raw_pairs = config.get("incompatible_pairs")
    if isinstance(raw_pairs, (str, bytes)) or not isinstance(raw_pairs, Sequence):
        raise TemplateError("template_config.incompatible_pairs must be a list of two-string pairs")
    pairs: set[tuple[str, str]] = set()
    for idx, pair in enumerate(raw_pairs):
        if (
            isinstance(pair, (str, bytes))
            or not isinstance(pair, Sequence)
            or len(pair) != 2
            or any(not isinstance(item, str) or not item.strip() for item in pair)
        ):
            raise TemplateError(f"template_config.incompatible_pairs[{idx}] must be two non-blank strings")
        a, b = sorted((pair[0].strip().lower(), pair[1].strip().lower()))
        pairs.add((a, b))
    out: dict[str, Any] = {
        "lab_id": lab_id.strip(),
        "incompatible_pairs": [list(p) for p in sorted(pairs)],
    }
    if "approved_consumables" in config:
        raw_c = config["approved_consumables"]
        if (
            isinstance(raw_c, (str, bytes))
            or not isinstance(raw_c, Sequence)
            or any(not isinstance(item, str) or not item.strip() for item in raw_c)
        ):
            raise TemplateError("template_config.approved_consumables must be a list of non-blank strings")
        out["approved_consumables"] = sorted({item.strip() for item in raw_c})
    if "approved_lims_domains" in config:
        raw_d = config["approved_lims_domains"]
        if (
            isinstance(raw_d, (str, bytes))
            or not isinstance(raw_d, Sequence)
            or any(not isinstance(item, str) or not item.strip() for item in raw_d)
        ):
            raise TemplateError("template_config.approved_lims_domains must be a list of non-blank strings")
        out["approved_lims_domains"] = sorted({item.strip().lower() for item in raw_d})
    issuers = _ed25519_keyring(config, "approval_issuers")
    if issuers is not None:
        out["approval_issuers"] = issuers
    if "max_vessel_age_s" in config:
        age = config["max_vessel_age_s"]
        if isinstance(age, bool) or not isinstance(age, (int, float)) or not math.isfinite(age) or age <= 0:
            raise TemplateError("template_config.max_vessel_age_s must be a finite number > 0")
        out["max_vessel_age_s"] = float(age)
    if "max_single_step_volume_ul" in config:
        vol = config["max_single_step_volume_ul"]
        if isinstance(vol, (bool, float)):
            raise TemplateError(
                "template_config.max_single_step_volume_ul must be an exact Decimal, string, or int"
            )
        try:
            dec = vol if isinstance(vol, Decimal) else Decimal(str(vol))
        except (InvalidOperation, ValueError):
            raise TemplateError("template_config.max_single_step_volume_ul is not a valid decimal") from None
        if not dec.is_finite() or dec <= 0:
            raise TemplateError("template_config.max_single_step_volume_ul must be finite and > 0")
        text = format(dec.normalize(), "f")
        out["max_single_step_volume_ul"] = "0" if text in ("-0", "-0.0") else text
    req_match = _bool_option(config, "require_source_content_match")
    if req_match is not None:
        out["require_source_content_match"] = req_match
    return out


def _lab_automation() -> tuple[TemplateContract, Factory]:
    contract = TemplateContract(
        name="lab_automation",
        agent_class="LabProtocolGate",
        bundle_id=LAB_BUNDLE_ID,
        tool_names=frozenset({LAB_TOOL_NAME}),
        config_keys=frozenset({"lab_id", "incompatible_pairs"}),
        optional_config_keys=frozenset(
            {
                "approved_consumables",
                "approved_lims_domains",
                "approval_issuers",
                "max_vessel_age_s",
                "max_single_step_volume_ul",
                "require_source_content_match",
            }
        ),
    )
    return contract, _robotics_factory("lab_automation")


_REGISTRY: dict[str, Callable[[], tuple[TemplateContract, Factory]]] = {
    "authorization": _authorization,
    "eligibility": _eligibility,
    "ledger_spend": _ledger_spend,
    "banking": _banking,
    "provenance": _provenance,
    "healthcare": _healthcare,
    "legal": _legal,
    "session_security": _session_security,
    "amr_navigation": _amr_navigation,
    "lab_automation": _lab_automation,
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
    if name == "amr_navigation":
        _amr_navigation_options(config)
    if name == "lab_automation":
        _lab_automation_options(config)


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
    if name == "amr_navigation":
        return _amr_navigation_options(config)
    if name == "lab_automation":
        return _lab_automation_options(config)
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
