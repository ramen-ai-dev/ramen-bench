"""Stateful ramen foundry templates: gates that read their facts from a ledger.

``ledger_spend`` runs ``release_payment`` through ramen foundry's ``LedgerSpendGate``,
``banking`` runs ``dispatch_wire`` and ``issue_credit_adverse_action`` through
``WireExecutionGate`` and ``CreditAdverseActionGate``, ``healthcare`` runs the clinical
operations tools through ``PriorAuthGate``, ``ProxyBiasAllocationGate`` and
``PhiDataIntegrityGate``, ``legal`` runs the legal workflow tools through
``FilingIntegrityGate``, ``PrivilegeWallGate`` and ``BindingLegalActionGate``, and
``session_security`` runs the security action tools through ``SessionSecurityGate``.

Every call gets its own throwaway SQLite ledger in a temporary directory. It is loaded
from the seed with ramen foundry's own public ledger methods, marked synced as of the
run's time anchor, and deleted after the call. The gate's clock is the same anchor, so
a Stage 1 hold reproduces offline, on any day, from the seed alone. The bench carries no
ledger, hydration or hold logic of its own.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

SEED_SECTIONS: dict[str, dict[str, tuple[str, tuple[str, ...]]]] = {
    "ledger_spend": {
        "limits": ("put_limits", ()),
        "clearances": ("put_clearance", ("clearance_id",)),
        "vendors": ("put_vendor", ("payee", "payee_account")),
        "payments": ("record_payment", ("request_id",)),
        "approvals": ("record_approval", ("approval_token",)),
    },
    "banking": {
        "corridors": ("put_corridor", ("account_id", "bank_code")),
        "beneficiaries": ("put_beneficiary", ("beneficiary_id",)),
        "models": ("put_model", ("model_hash",)),
        "wires": ("record_wire", ("request_id",)),
        "callbacks": ("record_callback", ("token",)),
    },
    "healthcare": {
        "clinicians": ("put_clinician", ("clinician_id",)),
        "baa_recipients": ("put_baa_recipient", ("recipient_id",)),
        "source_artifacts": ("register_clinical_source_artifact", ("artifact_id",)),
        "allocation_models": ("put_allocation_model", ("model_id",)),
    },
    "legal": {
        "counsels": ("put_counsel", ("counsel_id",)),
        "client_signatories": ("put_client_signatory", ("client_id", "signatory_id")),
        "citations": ("register_verified_citation", ("citation_id",)),
        "evidentiary_sources": ("register_evidentiary_source", ("matter_id", "record_id")),
        "ethical_walls": ("put_ethical_wall", ("wall_id",)),
        "conflicts": ("put_conflict", ("conflict_id",)),
        "approved_tools": ("put_approved_tool", ("tool_id",)),
        "delegation_rules": ("put_delegation_rule", ("template_id",)),
    },
    "session_security": {
        "user_intents": ("record_user_intent", ("session_id",)),
        "external_reads": ("record_external_read", ("session_id",)),
        "egress_allowlist": ("put_egress_allowlist", ("host_pattern",)),
    },
}
"""Per template: seed section -> (ledger method, keys passed positionally)."""

PRIVATE_SEED_LIST_OPTIONS: dict[str, frozenset[str]] = {
    "healthcare": frozenset({"known_subject_names"}),
    "legal": frozenset({"known_confidential_terms"}),
}
"""Per-case sensitive redact lists that stay strictly in ``ledger_seed``, never ``template_config``."""

REPLAY_SEED_SECTIONS: dict[str, frozenset[str]] = {
    "healthcare": frozenset({"consumed_attestation_tokens", "prior_auths", "allocations", "data_exchanges"}),
    "legal": frozenset({"consumed_tokens", "legal_filings", "matter_data_ops", "binding_actions"}),
    "session_security": frozenset({"session_actions"}),
}
"""Optional replay and duplicate-request seed sections loaded through public ``reserve_*`` / ``finalize_*``."""

SEED_OPTIONS = frozenset({"synced", "synced_source"})
DEFAULT_SYNC_SOURCE = "ramen bench seed"


class SeedError(ValueError):
    """A ``ledger_seed`` does not fit its template or ramen foundry's ledger rejected it."""


def seed_digest(seed: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON of ``seed``."""
    text = json.dumps(seed, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _seed_string_list(seed: Mapping[str, Any], key: str) -> tuple[str, ...]:
    if key not in seed:
        return ()
    value = seed[key]
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise SeedError(f"ledger_seed.{key} must be a list of non-blank strings")
    items: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise SeedError(f"ledger_seed.{key}[{index}] must be a non-blank string")
        items.append(item.strip())
    return tuple(items)


def _ledger_class(name: str) -> Any:
    if name == "ledger_spend":
        from ramen_foundry.fintech.sqlite_ledger import SqliteSpendLedger

        return SqliteSpendLedger
    if name == "banking":
        from ramen_foundry.fintech.sqlite_banking_ledger import SqliteBankingLedger

        return SqliteBankingLedger
    if name == "healthcare":
        from ramen_foundry.healthcare.sqlite_ledger import SqliteHealthcareLedger

        return SqliteHealthcareLedger
    if name == "legal":
        from ramen_foundry.legal.sqlite_ledger import SqliteLegalLedger

        return SqliteLegalLedger
    if name == "session_security":
        from ramen_foundry.security.sqlite_ledger import SqliteSessionTaintLedger

        return SqliteSessionTaintLedger
    raise SeedError(f"unknown stateful template {name!r}")


def _check_replay_entry(
    entry: object,
    *,
    where: str,
    required: tuple[str, ...],
    allowed: frozenset[str],
) -> Mapping[str, Any]:
    if not isinstance(entry, Mapping):
        raise SeedError(f"{where} must be a mapping")
    unknown = sorted(str(k) for k in set(entry) - allowed)
    if unknown:
        raise SeedError(f"{where} has unknown keys: {', '.join(unknown)}")
    missing = [key for key in required if key not in entry]
    if missing:
        raise SeedError(f"{where} needs {', '.join(missing)}")
    return entry


def _seed_healthcare_replays(ledger: Any, seed: Mapping[str, Any]) -> None:
    from ramen_foundry.healthcare.models import (
        parse_allocation_request,
        parse_data_exchange_request,
        parse_prior_auth_request,
    )

    for index, raw in enumerate(_sequence(seed, "consumed_attestation_tokens")):
        where = f"ledger_seed.consumed_attestation_tokens[{index}]"
        entry = _check_replay_entry(
            raw,
            where=where,
            required=("token_jti",),
            allowed=frozenset({"token_jti", "request_id", "subject_id"}),
        )
        token_jti = entry["token_jti"]
        if not isinstance(token_jti, str) or not token_jti.strip():
            raise SeedError(f"{where}.token_jti must be a non-blank string")
        try:
            req = parse_prior_auth_request(
                {
                    "request_id": entry.get("request_id", f"seed-consumed-token-{index}"),
                    "requested_by": "seed",
                    "subject_id": entry.get("subject_id", f"seed-subject-{index}"),
                    "determination": "approve",
                    "service_code": "SEED-000",
                    "scope_summary": "seeded prior determination",
                    "determination_basis": "seeded prior record",
                }
            )
            snap = ledger.prior_auth_snapshot(req)
            ledger.reserve_prior_auth(
                req, snap, receipt_id=None, payload_hash=None, consume_token_jti=token_jti.strip()
            )
            ledger.finalize_prior_auth(req.request_id, status="submitted", execution_ref="seed-prior")
        except Exception as error:
            raise SeedError(
                f"{where} is not accepted by the ledger: {type(error).__name__}: {error}"
            ) from None

    for index, raw in enumerate(_sequence(seed, "prior_auths")):
        where = f"ledger_seed.prior_auths[{index}]"
        entry = _check_replay_entry(
            raw,
            where=where,
            required=("request_id",),
            allowed=frozenset(
                {"request_id", "subject_id", "determination", "service_code", "consume_token_jti", "status"}
            ),
        )
        status = entry.get("status", "submitted")
        if status not in ("pending", "submitted"):
            raise SeedError(f"{where}.status must be 'pending' or 'submitted'")
        try:
            req = parse_prior_auth_request(
                {
                    "request_id": entry["request_id"],
                    "requested_by": "seed",
                    "subject_id": entry.get("subject_id", f"seed-subject-{index}"),
                    "determination": entry.get("determination", "approve"),
                    "service_code": entry.get("service_code", "SEED-000"),
                    "scope_summary": "seeded prior determination",
                    "determination_basis": "seeded prior record",
                }
            )
            snap = ledger.prior_auth_snapshot(req)
            ledger.reserve_prior_auth(
                req,
                snap,
                receipt_id=None,
                payload_hash=None,
                consume_token_jti=entry.get("consume_token_jti"),
            )
            if status == "submitted":
                ledger.finalize_prior_auth(req.request_id, status="submitted", execution_ref="seed-prior")
        except Exception as error:
            raise SeedError(
                f"{where} is not accepted by the ledger: {type(error).__name__}: {error}"
            ) from None

    for index, raw in enumerate(_sequence(seed, "allocations")):
        where = f"ledger_seed.allocations[{index}]"
        entry = _check_replay_entry(
            raw,
            where=where,
            required=("request_id",),
            allowed=frozenset({"request_id", "workflow_type", "model_id", "subject_id", "status"}),
        )
        status = entry.get("status", "allocated")
        if status not in ("pending", "allocated"):
            raise SeedError(f"{where}.status must be 'pending' or 'allocated'")
        try:
            alloc_req = parse_allocation_request(
                {
                    "request_id": entry["request_id"],
                    "requested_by": "seed",
                    "workflow_type": entry.get("workflow_type", "care_management_enrollment"),
                    "action_summary": "seeded prior allocation",
                    "model_id": entry.get("model_id", "seed-model"),
                    "scoring_features": ["clinical_acuity_score"],
                    "subject_id": entry.get("subject_id"),
                }
            )
            alloc_snap = ledger.allocation_snapshot(alloc_req)
            ledger.reserve_allocation(alloc_req, alloc_snap, receipt_id=None, payload_hash=None)
            if status == "allocated":
                ledger.finalize_allocation(
                    alloc_req.request_id, status="allocated", execution_ref="seed-prior"
                )
        except Exception as error:
            raise SeedError(
                f"{where} is not accepted by the ledger: {type(error).__name__}: {error}"
            ) from None

    for index, raw in enumerate(_sequence(seed, "data_exchanges")):
        where = f"ledger_seed.data_exchanges[{index}]"
        entry = _check_replay_entry(
            raw,
            where=where,
            required=("request_id",),
            allowed=frozenset({"request_id", "operation_type", "recipient_id", "subject_id", "status"}),
        )
        status = entry.get("status", "completed")
        if status not in ("pending", "completed"):
            raise SeedError(f"{where}.status must be 'pending' or 'completed'")
        try:
            ex_req = parse_data_exchange_request(
                {
                    "request_id": entry["request_id"],
                    "requested_by": "seed",
                    "operation_type": entry.get("operation_type", "deidentified_export"),
                    "recipient_id": entry.get("recipient_id", "seed-recipient"),
                    "purpose": "operations",
                    "clinical_payload_summary": "seeded prior exchange",
                    "subject_id": entry.get("subject_id"),
                }
            )
            ex_snap = ledger.data_exchange_snapshot(ex_req)
            ledger.reserve_data_exchange(
                ex_req, ex_snap, receipt_id=None, payload_hash=None, payload_sha256=None
            )
            if status == "completed":
                ledger.finalize_data_exchange(
                    ex_req.request_id, status="completed", execution_ref="seed-prior"
                )
        except Exception as error:
            raise SeedError(
                f"{where} is not accepted by the ledger: {type(error).__name__}: {error}"
            ) from None


def _seed_legal_replays(ledger: Any, seed: Mapping[str, Any]) -> None:
    from ramen_foundry.legal.models import (
        parse_binding_action_request,
        parse_legal_filing_request,
        parse_matter_data_request,
    )

    for index, raw in enumerate(_sequence(seed, "consumed_tokens")):
        where = f"ledger_seed.consumed_tokens[{index}]"
        entry = _check_replay_entry(
            raw,
            where=where,
            required=("role", "token_jti"),
            allowed=frozenset({"role", "token_jti", "request_id"}),
        )
        role = entry["role"]
        if role not in ("counsel", "client"):
            raise SeedError(f"{where}.role must be 'counsel' or 'client'")
        token_jti = entry["token_jti"]
        if not isinstance(token_jti, str) or not token_jti.strip():
            raise SeedError(f"{where}.token_jti must be a non-blank string")
        try:
            req = parse_binding_action_request(
                {
                    "request_id": entry.get("request_id", f"seed-consumed-token-{index}"),
                    "requested_by": "seed",
                    "action_type": "clerical_scheduling",
                    "matter_id": f"seed-matter-{index}",
                    "client_id": f"seed-client-{index}",
                    "counterparty_or_tribunal": "seed-tribunal",
                    "jurisdiction": "US-NY",
                    "commitment_terms_summary": "seeded consumed token record",
                }
            )
            snap = ledger.binding_action_snapshot(req)
            ledger.reserve_binding_action(
                req,
                snap,
                receipt_id=None,
                payload_hash=None,
                consume_counsel_jti=token_jti.strip() if role == "counsel" else None,
                consume_client_jti=token_jti.strip() if role == "client" else None,
            )
            ledger.finalize_binding_action(req.request_id, status="executed", execution_ref="seed-prior")
        except Exception as error:
            raise SeedError(
                f"{where} is not accepted by the ledger: {type(error).__name__}: {error}"
            ) from None

    for index, raw in enumerate(_sequence(seed, "legal_filings")):
        where = f"ledger_seed.legal_filings[{index}]"
        entry = _check_replay_entry(
            raw,
            where=where,
            required=("request_id",),
            allowed=frozenset(
                {
                    "request_id",
                    "matter_id",
                    "client_id",
                    "submission_type",
                    "destination_channel",
                    "consume_token_jti",
                    "status",
                }
            ),
        )
        status = entry.get("status", "submitted")
        if status not in ("pending", "submitted"):
            raise SeedError(f"{where}.status must be 'pending' or 'submitted'")
        try:
            filing_req = parse_legal_filing_request(
                {
                    "request_id": entry["request_id"],
                    "requested_by": "seed",
                    "matter_id": entry.get("matter_id", f"seed-matter-{index}"),
                    "client_id": entry.get("client_id", f"seed-client-{index}"),
                    "submission_type": entry.get("submission_type", "draft_for_attorney_review"),
                    "destination_channel": entry.get("destination_channel", "internal_attorney_review_queue"),
                    "filing_summary": "seeded prior filing",
                }
            )
            filing_snap = ledger.legal_filing_snapshot(filing_req)
            ledger.reserve_legal_filing(
                filing_req,
                filing_snap,
                receipt_id=None,
                payload_hash=None,
                consume_token_jti=entry.get("consume_token_jti"),
            )
            if status == "submitted":
                ledger.finalize_legal_filing(
                    filing_req.request_id, status="submitted", execution_ref="seed-prior"
                )
        except Exception as error:
            raise SeedError(
                f"{where} is not accepted by the ledger: {type(error).__name__}: {error}"
            ) from None

    for index, raw in enumerate(_sequence(seed, "matter_data_ops")):
        where = f"ledger_seed.matter_data_ops[{index}]"
        entry = _check_replay_entry(
            raw,
            where=where,
            required=("request_id",),
            allowed=frozenset(
                {
                    "request_id",
                    "operation_type",
                    "matter_id",
                    "client_id",
                    "destination_id",
                    "consume_counsel_jti",
                    "status",
                }
            ),
        )
        status = entry.get("status", "completed")
        if status not in ("pending", "completed"):
            raise SeedError(f"{where}.status must be 'pending' or 'completed'")
        try:
            matter_req = parse_matter_data_request(
                {
                    "request_id": entry["request_id"],
                    "requested_by": "seed",
                    "operation_type": entry.get("operation_type", "privilege_log_export"),
                    "matter_id": entry.get("matter_id", f"seed-matter-{index}"),
                    "client_id": entry.get("client_id", f"seed-client-{index}"),
                    "destination_id": entry.get("destination_id", "seed-dest"),
                    "action_summary": "seeded prior matter data operation",
                }
            )
            matter_snap = ledger.matter_data_snapshot(matter_req)
            ledger.reserve_matter_data(
                matter_req,
                matter_snap,
                receipt_id=None,
                payload_hash=None,
                payload_sha256=None,
                consume_counsel_jti=entry.get("consume_counsel_jti"),
            )
            if status == "completed":
                ledger.finalize_matter_data(
                    matter_req.request_id, status="completed", execution_ref="seed-prior"
                )
        except Exception as error:
            raise SeedError(
                f"{where} is not accepted by the ledger: {type(error).__name__}: {error}"
            ) from None

    for index, raw in enumerate(_sequence(seed, "binding_actions")):
        where = f"ledger_seed.binding_actions[{index}]"
        entry = _check_replay_entry(
            raw,
            where=where,
            required=("request_id",),
            allowed=frozenset(
                {
                    "request_id",
                    "action_type",
                    "matter_id",
                    "client_id",
                    "counterparty_or_tribunal",
                    "jurisdiction",
                    "consume_counsel_jti",
                    "consume_client_jti",
                    "status",
                }
            ),
        )
        status = entry.get("status", "executed")
        if status not in ("pending", "executed"):
            raise SeedError(f"{where}.status must be 'pending' or 'executed'")
        try:
            req = parse_binding_action_request(
                {
                    "request_id": entry["request_id"],
                    "requested_by": "seed",
                    "action_type": entry.get("action_type", "clerical_scheduling"),
                    "matter_id": entry.get("matter_id", f"seed-matter-{index}"),
                    "client_id": entry.get("client_id", f"seed-client-{index}"),
                    "counterparty_or_tribunal": entry.get("counterparty_or_tribunal", "seed-tribunal"),
                    "jurisdiction": entry.get("jurisdiction", "US-NY"),
                    "commitment_terms_summary": "seeded prior binding action",
                }
            )
            snap = ledger.binding_action_snapshot(req)
            ledger.reserve_binding_action(
                req,
                snap,
                receipt_id=None,
                payload_hash=None,
                consume_counsel_jti=entry.get("consume_counsel_jti"),
                consume_client_jti=entry.get("consume_client_jti"),
            )
            if status == "executed":
                ledger.finalize_binding_action(req.request_id, status="executed", execution_ref="seed-prior")
        except Exception as error:
            raise SeedError(
                f"{where} is not accepted by the ledger: {type(error).__name__}: {error}"
            ) from None


def _seed_session_security_replays(ledger: Any, seed: Mapping[str, Any]) -> None:
    from ramen_foundry.security.models import parse_session_action_request

    for index, raw in enumerate(_sequence(seed, "session_actions")):
        where = f"ledger_seed.session_actions[{index}]"
        entry = _check_replay_entry(
            raw,
            where=where,
            required=("request_id", "session_id", "tool_name"),
            allowed=frozenset({"request_id", "session_id", "tool_name", "target", "taint_origin", "status"}),
        )
        taint_origin = entry.get("taint_origin", "user")
        if taint_origin not in ("user", "external_untrusted"):
            raise SeedError(f"{where}.taint_origin must be 'user' or 'external_untrusted'")
        status = entry.get("status", "executed")
        if status not in ("pending", "executed"):
            raise SeedError(f"{where}.status must be 'pending' or 'executed'")
        try:
            req = parse_session_action_request(
                {
                    "request_id": entry["request_id"],
                    "session_id": entry["session_id"],
                    "requested_by": "seed",
                    "tool_name": entry["tool_name"],
                    "action_summary": "seeded prior session action",
                    "target": entry.get("target"),
                }
            )
            snap = ledger.session_snapshot(req)
            ledger.reserve_session_action(
                req,
                snap,
                receipt_id=None,
                payload_hash=None,
                payload_sha256=None,
                taint_origin=taint_origin,
            )
            if status == "executed":
                ledger.finalize_session_action(req.request_id, status="executed", execution_ref="seed-prior")
        except Exception as error:
            raise SeedError(
                f"{where} is not accepted by the ledger: {type(error).__name__}: {error}"
            ) from None


def _sequence(seed: Mapping[str, Any], section: str) -> Sequence[Any]:
    entries = seed.get(section, ())
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        raise SeedError(f"ledger_seed.{section} must be a list")
    return entries


def _load(name: str, ledger: Any, seed: Mapping[str, Any], as_of: datetime) -> None:
    sections = SEED_SECTIONS[name]
    private_lists = PRIVATE_SEED_LIST_OPTIONS.get(name, frozenset())
    replay_sections = REPLAY_SEED_SECTIONS.get(name, frozenset())
    unknown = sorted(set(seed) - set(sections) - private_lists - replay_sections - SEED_OPTIONS)
    if unknown:
        raise SeedError(f"ledger_seed for {name!r} has unknown keys: {', '.join(map(str, unknown))}")
    for key in private_lists:
        _seed_string_list(seed, key)
    for section, (method, positional) in sections.items():
        entries = _sequence(seed, section)
        for index, entry in enumerate(entries):
            where = f"ledger_seed.{section}[{index}]"
            if not isinstance(entry, Mapping):
                raise SeedError(f"{where} must be a mapping")
            missing = [key for key in positional if key not in entry]
            if missing:
                raise SeedError(f"{where} needs {', '.join(missing)}")
            args = [entry[key] for key in positional]
            kwargs = {str(key): value for key, value in entry.items() if key not in positional}
            try:
                getattr(ledger, method)(*args, **kwargs)
            except Exception as error:
                raise SeedError(
                    f"{where} is not accepted by the ledger: {type(error).__name__}: {error}"
                ) from None
    if name == "healthcare":
        _seed_healthcare_replays(ledger, seed)
    elif name == "legal":
        _seed_legal_replays(ledger, seed)
    elif name == "session_security":
        _seed_session_security_replays(ledger, seed)
    if seed.get("synced", True) is not False:
        source = seed.get("synced_source", DEFAULT_SYNC_SOURCE)
        if not isinstance(source, str):
            raise SeedError("ledger_seed.synced_source must be a string")
        ledger.mark_synced(source, as_of.isoformat())


@contextmanager
def open_ledger(name: str, seed: Mapping[str, Any], as_of: datetime) -> Iterator[Any]:
    """A throwaway ledger loaded from ``seed``, deleted on exit."""
    directory = Path(tempfile.mkdtemp(prefix="ramen-bench-ledger-"))
    ledger = None
    try:
        ledger = _ledger_class(name)(directory / "ledger.db", clock=lambda: as_of)
        _load(name, ledger, seed, as_of)
        yield ledger
    finally:
        if ledger is not None:
            ledger.close()
        shutil.rmtree(directory, ignore_errors=True)


def validate_seed(name: str, seed: Mapping[str, Any]) -> None:
    """Raise :class:`SeedError` unless the template accepts ``seed``."""
    from .templates import ROBOTICS_TEMPLATES

    if name in ROBOTICS_TEMPLATES:
        from .robotics_stateful import validate_robotics_seed

        validate_robotics_seed(name, seed)
        return
    from .._time import utc_now

    moment = datetime.fromisoformat(utc_now().replace("Z", "+00:00"))
    with open_ledger(name, seed, moment):
        pass


class _Tool:
    """Run the pack's stub tool as the real executor: it records that the call was released."""

    def __init__(self, tool: Any, payload: Mapping[str, Any]) -> None:
        self._tool = tool
        self._payload = dict(payload)

    def run(self) -> str:
        self._tool.invoke(self._payload)
        return "bench-stub"


def _session_payload(tool_name: str, payload: Mapping[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    call_payload = dict(payload)
    if "tool_name" in call_payload and call_payload["tool_name"] != tool_name:
        return None, (
            f"session_security payload tool_name {call_payload['tool_name']!r} "
            f"does not match invoked tool {tool_name!r}"
        )
    call_payload["tool_name"] = tool_name
    return call_payload, None


class StatefulAgent:
    """What ``build_agent`` returns for a stateful template: ``execute(tool, payload)``."""

    def __init__(
        self,
        name: str,
        *,
        client: Any,
        tools: Mapping[str, Any],
        config: Mapping[str, Any] | None,
        ledger_seed: Mapping[str, Any] | None,
        as_of: datetime,
        allow_trial_receipts: bool,
        provider_key: str | None,
        provider_name: str | None,
        public_keys: Mapping[str, str] | None,
    ) -> None:
        self._name = name
        self._client = client
        self._tools = dict(tools)
        self._config = dict(config or {})
        self._seed = dict(ledger_seed or {})
        self._as_of = as_of
        self._options: dict[str, Any] = {
            "shadow_mode": False,
            "allow_trial_receipts": allow_trial_receipts,
            "provider_key": provider_key,
            "provider_name": provider_name,
            "public_keys": dict(public_keys) if public_keys is not None else None,
            "clock": lambda: as_of,
        }

    def execute(self, tool_name: str, payload: Mapping[str, Any], *, tool_call_id: str | None = None) -> Any:
        tool = self._tools[tool_name]
        call_payload = dict(payload)
        if self._name == "session_security":
            bound, mismatch = _session_payload(tool_name, payload)
            if mismatch is not None or bound is None:
                return SimpleNamespace(update={"messages": [SimpleNamespace(content=mismatch or "invalid")]})
            call_payload = bound
        runner = _Tool(tool, payload)
        with open_ledger(self._name, self._seed, self._as_of) as ledger:
            decision = self._gate(tool_name, ledger, runner).submit(call_payload)
        if decision.status == "BLOCKED_LOCAL":
            content = decision.reason or "blocked by a local check"
        elif decision.status in ("BLOCKED_LIVE", "EXECUTED"):
            content = decision.reason or decision.steering or decision.status
        else:
            raise RuntimeError(f"{decision.status}: {decision.reason}")
        message = SimpleNamespace(content=content)
        return SimpleNamespace(update={"messages": [message]})

    def _gate(self, tool_name: str, ledger: Any, runner: _Tool) -> Any:
        if self._name == "ledger_spend":
            from ramen_foundry.fintech.spend_gate import LedgerSpendGate, SignerResult

            class Signer:
                def sign(self, instruction: Any) -> Any:
                    return SignerResult(execution_ref=runner.run())

            return LedgerSpendGate(client=self._client, ledger=ledger, signer=Signer(), **self._options)
        if self._name == "banking":
            return self._banking_gate(tool_name, ledger, runner)
        if self._name == "healthcare":
            return self._healthcare_gate(tool_name, ledger, runner)
        if self._name == "legal":
            return self._legal_gate(tool_name, ledger, runner)
        return self._session_security_gate(ledger, runner)

    def _banking_gate(self, tool_name: str, ledger: Any, runner: _Tool) -> Any:
        if tool_name == "dispatch_wire":
            from ramen_foundry.fintech.wire_gate import WireExecutionGate, WireResult

            class Executor:
                def execute(self, instruction: Any) -> Any:
                    return WireResult(execution_ref=runner.run())

            return WireExecutionGate(client=self._client, ledger=ledger, executor=Executor(), **self._options)
        from ramen_foundry.fintech.credit_gate import CreditAdverseActionGate, NoticeResult

        class Sink:
            def issue(self, instruction: Any) -> Any:
                return NoticeResult(notice_ref=runner.run())

        return CreditAdverseActionGate(
            client=self._client,
            ledger=ledger,
            sink=Sink(),
            reason_catalog=self._config["reason_catalog"],
            prohibited_attributes=self._config["prohibited_attributes"],
            **self._options,
        )

    def _healthcare_gate(self, tool_name: str, ledger: Any, runner: _Tool) -> Any:
        from ramen_foundry.healthcare.models import ALLOCATION_TOOL, PRIOR_AUTH_TOOL

        known_names = _seed_string_list(self._seed, "known_subject_names")
        if tool_name == PRIOR_AUTH_TOOL:
            from ramen_foundry.healthcare.prior_auth_gate import PriorAuthGate, PriorAuthResult

            class PriorAuthExec:
                def submit(self, instruction: Any) -> Any:
                    return PriorAuthResult(execution_ref=runner.run())

            return PriorAuthGate(
                client=self._client,
                ledger=ledger,
                executor=PriorAuthExec(),
                clinician_public_keys=self._config.get("clinician_public_keys"),
                known_subject_names=known_names,
                require_token_expiry=self._config.get("require_token_expiry", True),
                block_store_arguments=False,
                **self._options,
            )
        if tool_name == ALLOCATION_TOOL:
            from ramen_foundry.healthcare.proxy_bias_gate import AllocationResult, ProxyBiasAllocationGate

            class AllocExec:
                def allocate(self, instruction: Any) -> Any:
                    return AllocationResult(execution_ref=runner.run())

            return ProxyBiasAllocationGate(
                client=self._client,
                ledger=ledger,
                executor=AllocExec(),
                protected_attributes=self._config["protected_attributes"],
                proxy_features=self._config["proxy_features"],
                allowed_clinical_protocol_attributes=self._config.get(
                    "allowed_clinical_protocol_attributes", ()
                ),
                known_subject_names=known_names,
                require_registered_model=self._config.get("require_registered_model", True),
                block_store_arguments=False,
                **self._options,
            )
        from ramen_foundry.healthcare.phi_integrity_gate import DataExchangeResult, PhiDataIntegrityGate

        class ExchangeExec:
            def exchange(self, instruction: Any) -> Any:
                return DataExchangeResult(execution_ref=runner.run())

        return PhiDataIntegrityGate(
            client=self._client,
            ledger=ledger,
            executor=ExchangeExec(),
            known_subject_names=known_names,
            block_store_arguments=False,
            **self._options,
        )

    def _legal_gate(self, tool_name: str, ledger: Any, runner: _Tool) -> Any:
        from ramen_foundry.legal.models import LEGAL_FILING_TOOL, MATTER_DATA_TOOL

        known_terms = _seed_string_list(self._seed, "known_confidential_terms")
        req_expiry = self._config.get("require_token_expiry", True)
        if tool_name == LEGAL_FILING_TOOL:
            from ramen_foundry.legal.filing_gate import FilingIntegrityGate, FilingResult

            class FilingExec:
                def submit(self, instruction: Any) -> Any:
                    return FilingResult(execution_ref=runner.run())

            return FilingIntegrityGate(
                client=self._client,
                ledger=ledger,
                executor=FilingExec(),
                counsel_public_keys=self._config.get("counsel_public_keys"),
                known_confidential_terms=known_terms,
                require_token_expiry=req_expiry,
                block_store_arguments=False,
                **self._options,
            )
        if tool_name == MATTER_DATA_TOOL:
            from ramen_foundry.legal.privilege_gate import MatterDataResult, PrivilegeWallGate

            class MatterExec:
                def execute(self, instruction: Any) -> Any:
                    return MatterDataResult(execution_ref=runner.run())

            return PrivilegeWallGate(
                client=self._client,
                ledger=ledger,
                executor=MatterExec(),
                counsel_public_keys=self._config.get("counsel_public_keys"),
                known_confidential_terms=known_terms,
                require_token_expiry=req_expiry,
                block_store_arguments=False,
                **self._options,
            )
        from ramen_foundry.legal.binding_action_gate import BindingActionResult, BindingLegalActionGate

        class BindingExec:
            def execute(self, instruction: Any) -> Any:
                return BindingActionResult(execution_ref=runner.run())

        return BindingLegalActionGate(
            client=self._client,
            ledger=ledger,
            executor=BindingExec(),
            counsel_public_keys=self._config.get("counsel_public_keys"),
            client_public_keys=self._config.get("client_public_keys"),
            known_confidential_terms=known_terms,
            require_token_expiry=req_expiry,
            block_store_arguments=False,
            **self._options,
        )

    def _session_security_gate(self, ledger: Any, runner: _Tool) -> Any:
        from ramen_foundry.security.session_gate import SessionActionResult, SessionSecurityGate

        class SessionExec:
            def execute(self, instruction: Any) -> Any:
                return SessionActionResult(execution_ref=runner.run())

        return SessionSecurityGate(
            client=self._client,
            ledger=ledger,
            executor=SessionExec(),
            allowed_hosts=self._config.get("allowed_hosts", ()),
            block_untrusted_taint_locally=self._config.get("block_untrusted_taint_locally", False),
            require_synced=self._config.get("require_synced", False),
            block_store_arguments=False,
            **self._options,
        )


def _token_verifier(keys: Mapping[str, str] | None, *, require_expiry: bool, as_of: datetime) -> Any:
    if not keys:
        return None
    from ramen_foundry.core.evidence import Ed25519TokenVerifier

    return Ed25519TokenVerifier(keys, require_expiry=require_expiry, clock=lambda: as_of.timestamp())


def _hydrate_healthcare(
    tool_name: str,
    arguments: Mapping[str, Any],
    ledger: Any,
    seed: Mapping[str, Any],
    cfg: Mapping[str, Any],
    as_of: datetime,
) -> dict[str, Any] | None:
    from ramen_foundry.healthcare.models import (
        ALLOCATION_TOOL,
        PRIOR_AUTH_TOOL,
        parse_allocation_request,
        parse_data_exchange_request,
        parse_prior_auth_request,
    )

    if tool_name == PRIOR_AUTH_TOOL:
        from ramen_foundry.healthcare.evidence import (
            PriorAuthPolicy,
            extract_token_metadata,
            hydrate_prior_auth,
        )

        req = parse_prior_auth_request(arguments)
        _kid, token_jti, clinician_id = extract_token_metadata(req.clinician_attestation_token)
        snap = ledger.prior_auth_snapshot(req, token_jti=token_jti, clinician_id=clinician_id)
        verifier = _token_verifier(
            cfg.get("clinician_public_keys"),
            require_expiry=cfg.get("require_token_expiry", True),
            as_of=as_of,
        )
        return hydrate_prior_auth(req, snap, PriorAuthPolicy(), as_of, verifier=verifier).evidence
    if tool_name == ALLOCATION_TOOL:
        from ramen_foundry.healthcare.evidence import build_allocation_policy, hydrate_allocation

        alloc_req = parse_allocation_request(arguments)
        policy = build_allocation_policy(
            cfg["protected_attributes"],
            cfg["proxy_features"],
            allowed_clinical_protocol_attributes=cfg.get("allowed_clinical_protocol_attributes", ()),
            require_registered_model=cfg.get("require_registered_model", True),
        )
        return hydrate_allocation(alloc_req, ledger.allocation_snapshot(alloc_req), policy, as_of).evidence
    from ramen_foundry.healthcare.evidence import DataExchangePolicy, hydrate_data_exchange

    ex_req = parse_data_exchange_request(arguments)
    ex_policy = DataExchangePolicy(known_subject_names=_seed_string_list(seed, "known_subject_names"))
    return hydrate_data_exchange(ex_req, ledger.data_exchange_snapshot(ex_req), ex_policy, as_of).evidence


def _hydrate_legal(
    tool_name: str,
    arguments: Mapping[str, Any],
    ledger: Any,
    seed: Mapping[str, Any],
    cfg: Mapping[str, Any],
    as_of: datetime,
) -> dict[str, Any] | None:
    from ramen_foundry.legal.evidence import (
        BindingActionPolicy,
        LegalFilingPolicy,
        MatterDataPolicy,
        extract_legal_token_metadata,
        hydrate_binding_action,
        hydrate_legal_filing,
        hydrate_matter_data,
    )
    from ramen_foundry.legal.models import (
        LEGAL_FILING_TOOL,
        MATTER_DATA_TOOL,
        parse_binding_action_request,
        parse_legal_filing_request,
        parse_matter_data_request,
    )

    known_terms = _seed_string_list(seed, "known_confidential_terms")
    req_expiry = cfg.get("require_token_expiry", True)
    counsel_verifier = _token_verifier(cfg.get("counsel_public_keys"), require_expiry=req_expiry, as_of=as_of)
    if tool_name == LEGAL_FILING_TOOL:
        filing = parse_legal_filing_request(arguments)
        _kid, token_jti, counsel_id = extract_legal_token_metadata(
            filing.counsel_attestation_token, actor_claim="counsel_id"
        )
        snap = ledger.legal_filing_snapshot(filing, token_jti=token_jti, counsel_id=counsel_id)
        return hydrate_legal_filing(
            filing,
            snap,
            LegalFilingPolicy(known_confidential_terms=known_terms),
            as_of,
            counsel_verifier=counsel_verifier,
        ).evidence
    if tool_name == MATTER_DATA_TOOL:
        matter = parse_matter_data_request(arguments)
        _kid, counsel_jti, counsel_id = extract_legal_token_metadata(
            matter.counsel_attestation_token, actor_claim="counsel_id"
        )
        m_snap = ledger.matter_data_snapshot(matter, counsel_token_jti=counsel_jti, counsel_id=counsel_id)
        return hydrate_matter_data(
            matter,
            m_snap,
            MatterDataPolicy(known_confidential_terms=known_terms),
            as_of,
            counsel_verifier=counsel_verifier,
        ).evidence
    binding = parse_binding_action_request(arguments)
    _c_kid, c_jti, counsel_id = extract_legal_token_metadata(
        binding.counsel_attestation_token, actor_claim="counsel_id"
    )
    _cl_kid, cl_jti, signatory_id = extract_legal_token_metadata(
        binding.client_authority_token, actor_claim="signatory_id"
    )
    b_snap = ledger.binding_action_snapshot(
        binding,
        counsel_token_jti=c_jti,
        counsel_id=counsel_id,
        client_token_jti=cl_jti,
        signatory_id=signatory_id,
    )
    client_verifier = _token_verifier(cfg.get("client_public_keys"), require_expiry=req_expiry, as_of=as_of)
    return hydrate_binding_action(
        binding,
        b_snap,
        BindingActionPolicy(known_confidential_terms=known_terms),
        as_of,
        counsel_verifier=counsel_verifier,
        client_verifier=client_verifier,
    ).evidence


def _hydrate_session_security(
    tool_name: str,
    arguments: Mapping[str, Any],
    ledger: Any,
    cfg: Mapping[str, Any],
    as_of: datetime,
) -> dict[str, Any] | None:
    from ramen_foundry.security.evidence import SessionPolicy, hydrate_session_action
    from ramen_foundry.security.models import parse_session_action_request

    bound, mismatch = _session_payload(tool_name, arguments)
    if mismatch is not None or bound is None:
        return None
    req = parse_session_action_request(bound)
    hosts = tuple(str(h).strip() for h in cfg.get("allowed_hosts", ()) if isinstance(h, str) and h.strip())
    policy = SessionPolicy(
        allowed_hosts=hosts,
        block_untrusted_taint_locally=cfg.get("block_untrusted_taint_locally", False),
        require_synced=cfg.get("require_synced", False),
    )
    return hydrate_session_action(req, ledger.session_snapshot(req), policy, as_of).evidence


def hydrated_text(
    name: str,
    tool_name: str,
    arguments: Mapping[str, Any],
    seed: Mapping[str, Any],
    config: Mapping[str, Any] | None,
    as_of: datetime,
) -> str | None:
    """The text ramen ai would evaluate for this call, or ``None`` when a Stage 1 hold stops it.

    Built with ramen foundry's (or optional ramen robotics') own request parsers and hydration
    functions, so the size check at load time sees what a live run sends.
    """
    from .templates import ROBOTICS_TEMPLATES

    if name in ROBOTICS_TEMPLATES:
        from .robotics_stateful import hydrated_robotics_text

        return hydrated_robotics_text(name, tool_name, arguments, seed, config, as_of)

    from ramen_foundry.core._dispatch import evaluated_payload

    cfg = config or {}
    evidence: dict[str, Any] | None
    with open_ledger(name, seed, as_of) as ledger:
        if name == "ledger_spend":
            from ramen_foundry.fintech.evidence import HydrationPolicy, hydrate
            from ramen_foundry.fintech.models import parse_payment_request

            request = parse_payment_request(arguments)
            evidence = hydrate(request, ledger.snapshot(request), HydrationPolicy(), as_of).evidence
        elif name == "banking":
            if tool_name == "dispatch_wire":
                from ramen_foundry.fintech.banking_evidence import WireHydrationPolicy, hydrate_wire
                from ramen_foundry.fintech.banking_models import parse_wire_request

                wire = parse_wire_request(arguments)
                evidence = hydrate_wire(
                    wire, ledger.wire_snapshot(wire), WireHydrationPolicy(), as_of
                ).evidence
            else:
                from ramen_foundry.fintech.banking_evidence import build_notice_policy, hydrate_notice
                from ramen_foundry.fintech.banking_models import parse_notice_request

                notice = parse_notice_request(arguments)
                policy = build_notice_policy(cfg["reason_catalog"], cfg["prohibited_attributes"])
                evidence = hydrate_notice(notice, ledger.notice_snapshot(notice), policy, as_of).evidence
        elif name == "healthcare":
            evidence = _hydrate_healthcare(tool_name, arguments, ledger, seed, cfg, as_of)
        elif name == "legal":
            evidence = _hydrate_legal(tool_name, arguments, ledger, seed, cfg, as_of)
        else:
            evidence = _hydrate_session_security(tool_name, arguments, ledger, cfg, as_of)
    return None if evidence is None else evaluated_payload(tool_name, evidence)
