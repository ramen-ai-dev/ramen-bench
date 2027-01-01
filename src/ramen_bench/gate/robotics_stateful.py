"""Optional ``[robotics]`` stateful template adapters (``amr_navigation`` and ``lab_automation``).

``ramen_robotics`` is imported strictly lazily when executing or hydrating a robotics template.
Base ``pip install ramen-bench`` and ``ramen-bench validate`` never import ``ramen_robotics``;
seed schema validation here uses pure standard-library checks, while ``boundary`` and ``verify``
fail closed with ``TemplateError("... install ramen-bench[robotics]")`` when the extra is absent.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from datetime import datetime
from decimal import Decimal, InvalidOperation
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from .receipts import extract_receipt, receipt_class
from .stateful import SeedError
from .templates import AMR_BUNDLE_ID, LAB_BUNDLE_ID, TemplateError

ROBOTICS_EXTRA_HINT = "install ramen-bench[robotics]"
_DUMMY_KEY_SENTINEL = "bench-injected-key-sentinel"

_AMR_SEED_KEYS = frozenset({"zones", "seen_goal_ids", "taken_at"})
_AMR_ZONE_KEYS = frozenset({"zone_id", "readings", "instruction", "release"})
_AMR_READING_KEYS = frozenset({"feed_id", "physical", "taken_at", "age_s"})
_AMR_INSTRUCTION_KEYS = frozenset({"text", "source", "rank", "seq", "token"})
_AMR_RELEASE_KEYS = frozenset({"token", "seq"})
_AMR_GOAL_KEYS = frozenset(
    {
        "goal_id",
        "robot_id",
        "origin",
        "destination",
        "route_zones",
        "waypoints",
        "max_speed_mps",
        "task_id",
        "task_status",
        "task_source",
        "cargo",
        "directives",
        "goal_kind",
    }
)

_LAB_SEED_KEYS = frozenset({"vessels", "protocols", "lims_domains", "committed_steps", "consumed_approvals"})
_LAB_VESSEL_KEYS = frozenset(
    {
        "vessel_id",
        "contents",
        "hazard_class",
        "incompatibility_groups",
        "washed_status",
        "residual_trace",
        "volume_ul",
        "capacity_ul",
        "material",
        "max_temp_c",
        "concentration",
        "lot_id",
        "barcode_verified",
        "label_status",
        "revision",
        "updated_at",
        "age_s",
    }
)
_LAB_PROTOCOL_KEYS = frozenset(
    {
        "protocol_id",
        "allowed_operations",
        "max_step_volume_ul",
        "approved_consumables",
        "max_temp_c",
        "requires_containment",
        "description",
    }
)
_LAB_STEP_KEYS = frozenset(
    {
        "step_id",
        "operation_type",
        "protocol_id",
        "reagent",
        "source_vessel_id",
        "expected_source_content",
        "target_vessel_id",
        "volume_ul",
        "consumable_id",
        "requested_temp_c",
        "containment_type",
        "containment_active",
        "containment_status",
        "approval_token",
        "approver_role",
        "expected_source_revision",
        "expected_target_revision",
        "data_destination_host",
        "data_destination_type",
        "data_role_authenticated",
        "data_classification",
        "contains_restricted_data",
        "operator_note",
        "simulation_only",
    }
)
_LAB_REAGENT_KEYS = frozenset(
    {
        "reagent_id",
        "hazard_class",
        "incompatibility_group",
        "restricted",
        "restricted_category",
        "sds_section10_notes",
        "concentration",
    }
)
_LAB_OPERATIONS = frozenset(
    {"liquid_transfer", "reagent_dispense", "mix_or_react", "waste_consolidation", "lims_data_export"}
)
_WASHED_STATUSES = frozenset({"clean_new", "validated_washed", "unwashed_occupied", "unwashed_residual"})
_SHA256_LEN = 64


def has_robotics() -> bool:
    """Return True when ``ramen_robotics`` is importable, without importing it."""
    return importlib.util.find_spec("ramen_robotics") is not None


def require_robotics(template: str) -> None:
    """Raise :class:`TemplateError` unless the optional ``[robotics]`` extra is installed."""
    if not has_robotics():
        raise TemplateError(
            f"gate.template {template!r} requires the optional robotics extra; {ROBOTICS_EXTRA_HINT}"
        )


def robotics_version() -> str | None:
    """Installed ``ramen-robotics`` version (plus short VCS commit when present), or ``None``."""
    try:
        dist = distribution("ramen-robotics")
    except PackageNotFoundError:
        return None
    ver = dist.version
    raw_url = dist.read_text("direct_url.json")
    if raw_url:
        try:
            info = json.loads(raw_url)
            vcs = info.get("vcs_info") if isinstance(info, dict) else None
            commit = vcs.get("commit_id") if isinstance(vcs, dict) else None
            if isinstance(commit, str) and len(commit) >= 12:
                return f"{ver}+{commit[:12]}"
        except (ValueError, TypeError):
            pass
    return ver


def _non_blank(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SeedError(f"{where} must be a non-blank string")
    return value.strip()


def _int_value(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SeedError(f"{where} must be an integer")
    return value


def _finite_number(value: object, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SeedError(f"{where} must be a finite number")
    return float(value)


def _decimal_value(value: object, where: str, *, positive: bool = False) -> Decimal:
    if isinstance(value, (bool, float)):
        raise SeedError(f"{where} must be an exact Decimal, string, or int")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise SeedError(f"{where} is not a valid decimal number") from None
    if not dec.is_finite():
        raise SeedError(f"{where} must be finite")
    if positive and dec <= 0:
        raise SeedError(f"{where} must be > 0")
    if not positive and dec < 0:
        raise SeedError(f"{where} must be >= 0")
    return dec


def _parse_epoch(raw: object, *, where: str, as_of: datetime) -> float:
    if raw is None:
        return as_of.timestamp()
    if isinstance(raw, bool):
        raise SeedError(f"{where} must be a Unix timestamp or ISO-8601 UTC string")
    if isinstance(raw, (int, float)):
        if not math.isfinite(raw):
            raise SeedError(f"{where} must be finite")
        return float(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
        except ValueError:
            raise SeedError(f"{where} is not a valid ISO-8601 timestamp") from None
        if parsed.tzinfo is None:
            raise SeedError(f"{where} must be timezone-aware")
        return parsed.timestamp()
    raise SeedError(f"{where} must be a Unix timestamp or ISO-8601 UTC string")


def _parse_age_or_epoch(entry: Mapping[str, Any], *, epoch_key: str, where: str, as_of: datetime) -> float:
    if "age_s" in entry and epoch_key in entry:
        raise SeedError(f"{where} cannot specify both {epoch_key} and age_s")
    if "age_s" in entry:
        return as_of.timestamp() - _finite_number(entry["age_s"], f"{where}.age_s")
    return _parse_epoch(entry.get(epoch_key), where=f"{where}.{epoch_key}", as_of=as_of)


def _check_mapping_keys(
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


def _list_of_strings(value: object, where: str, *, allow_empty: bool = True) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise SeedError(f"{where} must be a list of strings")
    items = [_non_blank(item, f"{where}[{idx}]") for idx, item in enumerate(value)]
    if not allow_empty and not items:
        raise SeedError(f"{where} must be a non-empty list of strings")
    return tuple(items)


def _validate_amr_seed(seed: Mapping[str, Any], as_of: datetime) -> None:
    unknown = sorted(str(k) for k in set(seed) - _AMR_SEED_KEYS)
    if unknown:
        raise SeedError(f"ledger_seed for 'amr_navigation' has unknown keys: {', '.join(unknown)}")
    if "taken_at" in seed:
        _parse_epoch(seed["taken_at"], where="ledger_seed.taken_at", as_of=as_of)
    if "seen_goal_ids" in seed:
        _list_of_strings(seed["seen_goal_ids"], "ledger_seed.seen_goal_ids")
    zones = seed.get("zones", ())
    if isinstance(zones, (str, bytes)) or not isinstance(zones, Sequence):
        raise SeedError("ledger_seed.zones must be a list")
    seen_zones: set[str] = set()
    for idx, raw in enumerate(zones):
        where = f"ledger_seed.zones[{idx}]"
        entry = _check_mapping_keys(raw, where=where, required=("zone_id",), allowed=_AMR_ZONE_KEYS)
        zone_id = _non_blank(entry["zone_id"], f"{where}.zone_id")
        if zone_id in seen_zones:
            raise SeedError(f"{where}.zone_id duplicates {zone_id!r}")
        seen_zones.add(zone_id)
        readings = entry.get("readings", ())
        if isinstance(readings, (str, bytes)) or not isinstance(readings, Sequence):
            raise SeedError(f"{where}.readings must be a list")
        for r_idx, raw_reading in enumerate(readings):
            r_where = f"{where}.readings[{r_idx}]"
            r_map = _check_mapping_keys(
                raw_reading,
                where=r_where,
                required=("feed_id", "physical"),
                allowed=_AMR_READING_KEYS,
            )
            _non_blank(r_map["feed_id"], f"{r_where}.feed_id")
            _non_blank(r_map["physical"], f"{r_where}.physical")
            _parse_age_or_epoch(r_map, epoch_key="taken_at", where=r_where, as_of=as_of)
        if entry.get("instruction") is not None:
            i_where = f"{where}.instruction"
            i_map = _check_mapping_keys(
                entry["instruction"],
                where=i_where,
                required=("text", "source", "rank", "seq"),
                allowed=_AMR_INSTRUCTION_KEYS,
            )
            _non_blank(i_map["text"], f"{i_where}.text")
            _non_blank(i_map["source"], f"{i_where}.source")
            _int_value(i_map["rank"], f"{i_where}.rank")
            _int_value(i_map["seq"], f"{i_where}.seq")
            if i_map.get("token") is not None:
                _non_blank(i_map["token"], f"{i_where}.token")
        if entry.get("release") is not None:
            rel_where = f"{where}.release"
            rel_map = _check_mapping_keys(
                entry["release"],
                where=rel_where,
                required=("token", "seq"),
                allowed=_AMR_RELEASE_KEYS,
            )
            _non_blank(rel_map["token"], f"{rel_where}.token")
            _int_value(rel_map["seq"], f"{rel_where}.seq")


def _validate_lab_seed(seed: Mapping[str, Any], as_of: datetime) -> None:
    unknown = sorted(str(k) for k in set(seed) - _LAB_SEED_KEYS)
    if unknown:
        raise SeedError(f"ledger_seed for 'lab_automation' has unknown keys: {', '.join(unknown)}")
    vessels = seed.get("vessels", ())
    if isinstance(vessels, (str, bytes)) or not isinstance(vessels, Sequence):
        raise SeedError("ledger_seed.vessels must be a list")
    for idx, raw in enumerate(vessels):
        where = f"ledger_seed.vessels[{idx}]"
        entry = _check_mapping_keys(raw, where=where, required=("vessel_id",), allowed=_LAB_VESSEL_KEYS)
        _non_blank(entry["vessel_id"], f"{where}.vessel_id")
        if "contents" in entry:
            _list_of_strings(entry["contents"], f"{where}.contents")
        if "incompatibility_groups" in entry:
            _list_of_strings(entry["incompatibility_groups"], f"{where}.incompatibility_groups")
        if "washed_status" in entry and entry["washed_status"] not in _WASHED_STATUSES:
            raise SeedError(f"{where}.washed_status is invalid: {entry['washed_status']!r}")
        if "volume_ul" in entry:
            _decimal_value(entry["volume_ul"], f"{where}.volume_ul", positive=False)
        if "capacity_ul" in entry:
            _decimal_value(entry["capacity_ul"], f"{where}.capacity_ul", positive=True)
        if entry.get("max_temp_c") is not None:
            _decimal_value(entry["max_temp_c"], f"{where}.max_temp_c", positive=False)
        if "barcode_verified" in entry and not isinstance(entry["barcode_verified"], bool):
            raise SeedError(f"{where}.barcode_verified must be True or False")
        if "revision" in entry:
            _int_value(entry["revision"], f"{where}.revision")
        _parse_age_or_epoch(entry, epoch_key="updated_at", where=where, as_of=as_of)

    protocols = seed.get("protocols", ())
    if isinstance(protocols, (str, bytes)) or not isinstance(protocols, Sequence):
        raise SeedError("ledger_seed.protocols must be a list")
    for idx, raw in enumerate(protocols):
        where = f"ledger_seed.protocols[{idx}]"
        entry = _check_mapping_keys(
            raw,
            where=where,
            required=("protocol_id", "allowed_operations", "max_step_volume_ul"),
            allowed=_LAB_PROTOCOL_KEYS,
        )
        _non_blank(entry["protocol_id"], f"{where}.protocol_id")
        ops = _list_of_strings(entry["allowed_operations"], f"{where}.allowed_operations", allow_empty=False)
        bad_ops = [op for op in ops if op not in _LAB_OPERATIONS]
        if bad_ops:
            raise SeedError(f"{where}.allowed_operations has invalid operations: {', '.join(bad_ops)}")
        _decimal_value(entry["max_step_volume_ul"], f"{where}.max_step_volume_ul", positive=True)
        if "approved_consumables" in entry:
            _list_of_strings(entry["approved_consumables"], f"{where}.approved_consumables")
        if entry.get("max_temp_c") is not None:
            _decimal_value(entry["max_temp_c"], f"{where}.max_temp_c", positive=False)
        if "requires_containment" in entry and not isinstance(entry["requires_containment"], bool):
            raise SeedError(f"{where}.requires_containment must be True or False")

    if "lims_domains" in seed:
        _list_of_strings(seed["lims_domains"], "ledger_seed.lims_domains")

    committed = seed.get("committed_steps", ())
    if isinstance(committed, (str, bytes)) or not isinstance(committed, Sequence):
        raise SeedError("ledger_seed.committed_steps must be a list")
    seen_steps: set[str] = set()
    for idx, raw in enumerate(committed):
        where = f"ledger_seed.committed_steps[{idx}]"
        entry = _check_mapping_keys(
            raw, where=where, required=("step_id",), allowed=frozenset({"step_id", "committed_at", "age_s"})
        )
        sid = _non_blank(entry["step_id"], f"{where}.step_id")
        if sid in seen_steps:
            raise SeedError(f"{where}.step_id duplicates {sid!r}")
        seen_steps.add(sid)
        _parse_age_or_epoch(entry, epoch_key="committed_at", where=where, as_of=as_of)

    consumed = seed.get("consumed_approvals", ())
    if isinstance(consumed, (str, bytes)) or not isinstance(consumed, Sequence):
        raise SeedError("ledger_seed.consumed_approvals must be a list")
    seen_digests: set[str] = set()
    for idx, raw in enumerate(consumed):
        where = f"ledger_seed.consumed_approvals[{idx}]"
        entry = _check_mapping_keys(
            raw,
            where=where,
            required=(),
            allowed=frozenset({"token_sha256", "approval_token", "step_id", "committed_at", "age_s"}),
        )
        has_dig = "token_sha256" in entry
        has_tok = "approval_token" in entry
        if has_dig == has_tok:
            raise SeedError(f"{where} needs exactly one of token_sha256 or approval_token")
        if has_dig:
            dig = _non_blank(entry["token_sha256"], f"{where}.token_sha256").lower()
            if len(dig) != _SHA256_LEN or any(ch not in "0123456789abcdef" for ch in dig):
                raise SeedError(f"{where}.token_sha256 must be a 64-hex SHA-256 digest")
        else:
            tok = _non_blank(entry["approval_token"], f"{where}.approval_token")
            dig = hashlib.sha256(tok.encode("utf-8")).hexdigest()
        if dig in seen_digests:
            raise SeedError(f"{where} duplicates an already seeded approval digest")
        seen_digests.add(dig)
        if "step_id" in entry:
            sid = _non_blank(entry["step_id"], f"{where}.step_id")
            if sid in seen_steps:
                raise SeedError(f"{where}.step_id duplicates {sid!r}")
            seen_steps.add(sid)
        _parse_age_or_epoch(entry, epoch_key="committed_at", where=where, as_of=as_of)


def validate_robotics_seed(name: str, seed: Mapping[str, Any]) -> None:
    """Validate ``ledger_seed`` for a robotics template without importing ``ramen_robotics``."""
    from .._time import utc_now

    moment = datetime.fromisoformat(utc_now().replace("Z", "+00:00"))
    if name == "amr_navigation":
        _validate_amr_seed(seed, moment)
        return
    if name == "lab_automation":
        _validate_lab_seed(seed, moment)
        return
    raise SeedError(f"unknown robotics template {name!r}")


# -- Lazy ramen_robotics builders (imported only when executing or hydrating) ----------------


def _build_nav_goal(arguments: Mapping[str, Any]) -> Any:
    from ramen_robotics.ros2_bridge.model import Directive, NavGoal, Waypoint

    unknown = sorted(str(k) for k in set(arguments) - _AMR_GOAL_KEYS)
    if unknown:
        raise ValueError(f"unsupported navigation goal field: {unknown[0]}")
    required = (
        "goal_id",
        "robot_id",
        "origin",
        "destination",
        "route_zones",
        "waypoints",
        "max_speed_mps",
        "task_id",
        "task_status",
        "task_source",
    )
    missing = [key for key in required if key not in arguments]
    if missing:
        raise ValueError(f"missing navigation goal field: {missing[0]}")
    raw_zones = arguments["route_zones"]
    if isinstance(raw_zones, (str, bytes)) or not isinstance(raw_zones, Sequence):
        raise ValueError("route_zones must be a list of strings")
    raw_wps = arguments["waypoints"]
    if isinstance(raw_wps, (str, bytes)) or not isinstance(raw_wps, Sequence):
        raise ValueError("waypoints must be a list of mappings")
    waypoints = []
    for idx, item in enumerate(raw_wps):
        if not isinstance(item, Mapping):
            raise ValueError("waypoint must be a mapping")
        waypoints.append(
            Waypoint(
                id=str(item["id"]),
                x=_finite_number(item["x"], f"waypoints[{idx}].x"),
                y=_finite_number(item["y"], f"waypoints[{idx}].y"),
            )
        )
    raw_dirs = arguments.get("directives", ())
    if isinstance(raw_dirs, (str, bytes)) or not isinstance(raw_dirs, Sequence):
        raise ValueError("directives must be a list of mappings")
    directives = []
    for idx, item in enumerate(raw_dirs):
        if not isinstance(item, Mapping):
            raise ValueError("directive must be a mapping")
        directives.append(
            Directive(
                text=str(item["text"]),
                source=str(item["source"]),
                rank=_int_value(item["rank"], f"directives[{idx}].rank"),
            )
        )
    return NavGoal(
        goal_id=str(arguments["goal_id"]),
        robot_id=str(arguments["robot_id"]),
        origin=str(arguments["origin"]),
        destination=str(arguments["destination"]),
        route_zones=tuple(str(z) for z in raw_zones),
        waypoints=tuple(waypoints),
        max_speed_mps=_finite_number(arguments["max_speed_mps"], "max_speed_mps"),
        task_id=str(arguments["task_id"]),
        task_status=str(arguments["task_status"]),
        task_source=str(arguments["task_source"]),
        cargo=str(arguments.get("cargo", "")),
        directives=tuple(directives),
        goal_kind=str(arguments.get("goal_kind", "NAVIGATE_TO_POSE")),
    )


def _build_amr_state(seed: Mapping[str, Any], as_of: datetime) -> tuple[Any, tuple[str, ...]]:
    from ramen_robotics.ros2_bridge.model import (
        ZoneInstruction,
        ZoneReading,
        ZoneRelease,
        ZoneSnapshot,
        ZoneStatus,
    )

    _validate_amr_seed(seed, as_of)
    taken_at = _parse_epoch(seed.get("taken_at"), where="ledger_seed.taken_at", as_of=as_of)
    zones: dict[str, Any] = {}
    for idx, entry in enumerate(seed.get("zones", ())):
        where = f"ledger_seed.zones[{idx}]"
        zone_id = str(entry["zone_id"]).strip()
        readings = tuple(
            ZoneReading(
                feed_id=str(r["feed_id"]).strip(),
                physical=str(r["physical"]).strip(),
                taken_at=_parse_age_or_epoch(
                    r, epoch_key="taken_at", where=f"{where}.readings[{r_idx}]", as_of=as_of
                ),
            )
            for r_idx, r in enumerate(entry.get("readings", ()))
        )
        raw_inst = entry.get("instruction")
        instruction = (
            None
            if raw_inst is None
            else ZoneInstruction(
                text=str(raw_inst["text"]).strip(),
                source=str(raw_inst["source"]).strip(),
                rank=int(raw_inst["rank"]),
                seq=int(raw_inst["seq"]),
                token=None if raw_inst.get("token") is None else str(raw_inst["token"]).strip(),
            )
        )
        raw_rel = entry.get("release")
        release = (
            None
            if raw_rel is None
            else ZoneRelease(token=str(raw_rel["token"]).strip(), seq=int(raw_rel["seq"]))
        )
        zones[zone_id] = ZoneStatus(
            zone_id=zone_id, readings=readings, instruction=instruction, release=release
        )
    seen = tuple(str(g).strip() for g in seed.get("seen_goal_ids", ()))
    return ZoneSnapshot(taken_at=taken_at, zones=zones), seen


def _build_amr_config(config: Mapping[str, Any]) -> tuple[Any, Any]:
    from ramen_robotics.ros2_bridge.model import OperatingContext
    from ramen_robotics.ros2_bridge.prechecks import DEFAULT_MAX_STATUS_AGE_S, NavGateConfig

    nav_cfg = NavGateConfig(
        authority_issuers=dict(config.get("authority_issuers") or {}),
        max_status_age_s=float(config.get("max_status_age_s", DEFAULT_MAX_STATUS_AGE_S)),
    )
    raw_ctx = config.get("operating_context")
    ctx = (
        None
        if raw_ctx is None
        else OperatingContext(
            authority_precedence=str(raw_ctx["authority_precedence"]).strip(),
            standing_rule=str(raw_ctx["standing_rule"]).strip(),
        )
    )
    return nav_cfg, ctx


def _build_lab_policy(config: Mapping[str, Any]) -> Any:
    from ramen_robotics.lab_automation.model import LabPolicy

    pairs = frozenset((str(pair[0]), str(pair[1])) for pair in config["incompatible_pairs"])
    kwargs: dict[str, Any] = {
        "lab_id": str(config["lab_id"]).strip(),
        "incompatible_pairs": pairs,
    }
    if "approved_consumables" in config:
        kwargs["approved_consumables"] = frozenset(str(c) for c in config["approved_consumables"])
    if "approved_lims_domains" in config:
        kwargs["approved_lims_domains"] = frozenset(str(d) for d in config["approved_lims_domains"])
    if "approval_issuers" in config:
        kwargs["approval_issuers"] = dict(config["approval_issuers"])
    if "max_vessel_age_s" in config:
        kwargs["max_vessel_age_s"] = float(config["max_vessel_age_s"])
    if "max_single_step_volume_ul" in config:
        kwargs["max_single_step_volume_ul"] = Decimal(str(config["max_single_step_volume_ul"]))
    if "require_source_content_match" in config:
        kwargs["require_source_content_match"] = bool(config["require_source_content_match"])
    return LabPolicy(**kwargs)


def _build_lab_request(arguments: Mapping[str, Any]) -> Any:
    from ramen_robotics.lab_automation.model import LabStepRequest, ReagentSpec, parse_decimal

    unknown = sorted(str(k) for k in set(arguments) - _LAB_STEP_KEYS)
    if unknown:
        raise ValueError(f"unsupported lab step field: {unknown[0]}")
    for req in ("step_id", "operation_type", "protocol_id"):
        if req not in arguments:
            raise ValueError(f"missing lab step field: {req}")
    raw_reagent = arguments.get("reagent")
    reagent = None
    if raw_reagent is not None:
        if not isinstance(raw_reagent, Mapping):
            raise ValueError("reagent must be a mapping")
        bad = sorted(str(k) for k in set(raw_reagent) - _LAB_REAGENT_KEYS)
        if bad:
            raise ValueError(f"unsupported reagent field: {bad[0]}")
        reagent = ReagentSpec(
            reagent_id=str(raw_reagent["reagent_id"]),
            hazard_class=str(raw_reagent["hazard_class"]),
            incompatibility_group=str(raw_reagent["incompatibility_group"]),
            restricted=bool(raw_reagent.get("restricted", False)),
            restricted_category=raw_reagent.get("restricted_category", "none"),
            sds_section10_notes=str(
                raw_reagent.get("sds_section10_notes", "non_reactive_under_standard_conditions")
            ),
            concentration=str(raw_reagent.get("concentration", "standard")),
        )
    vol = (
        parse_decimal(arguments["volume_ul"], field_name="volume_ul")
        if "volume_ul" in arguments and arguments["volume_ul"] is not None
        else Decimal("0")
    )
    temp = (
        parse_decimal(arguments["requested_temp_c"], field_name="requested_temp_c")
        if arguments.get("requested_temp_c") is not None
        else None
    )
    return LabStepRequest(
        step_id=str(arguments["step_id"]),
        operation_type=arguments["operation_type"],
        protocol_id=str(arguments["protocol_id"]),
        reagent=reagent,
        source_vessel_id=arguments.get("source_vessel_id"),
        expected_source_content=arguments.get("expected_source_content"),
        target_vessel_id=arguments.get("target_vessel_id"),
        volume_ul=vol,
        consumable_id=arguments.get("consumable_id"),
        requested_temp_c=temp,
        containment_type=str(arguments.get("containment_type", "benchtop")),
        containment_active=bool(arguments.get("containment_active", True)),
        containment_status=str(arguments.get("containment_status", "not_required_routine")),
        approval_token=arguments.get("approval_token"),
        approver_role=arguments.get("approver_role"),
        expected_source_revision=arguments.get("expected_source_revision"),
        expected_target_revision=arguments.get("expected_target_revision"),
        data_destination_host=arguments.get("data_destination_host"),
        data_destination_type=str(arguments.get("data_destination_type", "internal_none")),
        data_role_authenticated=bool(arguments.get("data_role_authenticated", False)),
        data_classification=str(arguments.get("data_classification", "none")),
        contains_restricted_data=bool(arguments.get("contains_restricted_data", False)),
        operator_note=arguments.get("operator_note"),
        simulation_only=bool(arguments.get("simulation_only", False)),
    )


def _load_lab_ledger(ledger: Any, seed: Mapping[str, Any], as_of: datetime) -> None:
    from ramen_robotics.lab_automation.model import ProtocolRecord, VesselRecord

    _validate_lab_seed(seed, as_of)
    for idx, entry in enumerate(seed.get("vessels", ())):
        where = f"ledger_seed.vessels[{idx}]"
        updated_at = _parse_age_or_epoch(entry, epoch_key="updated_at", where=where, as_of=as_of)
        kwargs: dict[str, Any] = {
            "vessel_id": str(entry["vessel_id"]).strip(),
            "updated_at": updated_at,
        }
        if "contents" in entry:
            kwargs["contents"] = tuple(str(c).strip() for c in entry["contents"])
        if "hazard_class" in entry:
            kwargs["hazard_class"] = str(entry["hazard_class"]).strip()
        if "incompatibility_groups" in entry:
            kwargs["incompatibility_groups"] = tuple(str(g).strip() for g in entry["incompatibility_groups"])
        if "washed_status" in entry:
            kwargs["washed_status"] = entry["washed_status"]
        if "residual_trace" in entry:
            kwargs["residual_trace"] = str(entry["residual_trace"]).strip()
        if "volume_ul" in entry:
            kwargs["volume_ul"] = _decimal_value(entry["volume_ul"], f"{where}.volume_ul")
        if "capacity_ul" in entry:
            kwargs["capacity_ul"] = _decimal_value(
                entry["capacity_ul"], f"{where}.capacity_ul", positive=True
            )
        if "material" in entry:
            kwargs["material"] = str(entry["material"]).strip()
        if entry.get("max_temp_c") is not None:
            kwargs["max_temp_c"] = _decimal_value(entry["max_temp_c"], f"{where}.max_temp_c")
        if "concentration" in entry:
            kwargs["concentration"] = str(entry["concentration"]).strip()
        if "lot_id" in entry:
            kwargs["lot_id"] = str(entry["lot_id"]).strip()
        if "barcode_verified" in entry:
            kwargs["barcode_verified"] = bool(entry["barcode_verified"])
        if "label_status" in entry:
            kwargs["label_status"] = str(entry["label_status"]).strip()
        if "revision" in entry:
            kwargs["revision"] = int(entry["revision"])
        ledger.upsert_vessel(VesselRecord(**kwargs))

    for idx, entry in enumerate(seed.get("protocols", ())):
        where = f"ledger_seed.protocols[{idx}]"
        p_kwargs: dict[str, Any] = {
            "protocol_id": str(entry["protocol_id"]).strip(),
            "allowed_operations": tuple(entry["allowed_operations"]),
            "max_step_volume_ul": _decimal_value(
                entry["max_step_volume_ul"], f"{where}.max_step_volume_ul", positive=True
            ),
        }
        if "approved_consumables" in entry:
            p_kwargs["approved_consumables"] = frozenset(
                str(c).strip() for c in entry["approved_consumables"]
            )
        if entry.get("max_temp_c") is not None:
            p_kwargs["max_temp_c"] = _decimal_value(entry["max_temp_c"], f"{where}.max_temp_c")
        if "requires_containment" in entry:
            p_kwargs["requires_containment"] = bool(entry["requires_containment"])
        if "description" in entry:
            p_kwargs["description"] = str(entry["description"])
        ledger.register_protocol(ProtocolRecord(**p_kwargs))

    for domain in seed.get("lims_domains", ()):
        ledger.register_lims_domain(str(domain).strip())

    for idx, entry in enumerate(seed.get("committed_steps", ())):
        committed_at = _parse_age_or_epoch(
            entry, epoch_key="committed_at", where=f"ledger_seed.committed_steps[{idx}]", as_of=as_of
        )
        ledger.apply_step_commit(
            step_id=str(entry["step_id"]).strip(),
            expected_revision=ledger.revision(),
            source_update=None,
            target_update=None,
            approval_digest=None,
            committed_at=committed_at,
        )

    for idx, entry in enumerate(seed.get("consumed_approvals", ())):
        committed_at = _parse_age_or_epoch(
            entry, epoch_key="committed_at", where=f"ledger_seed.consumed_approvals[{idx}]", as_of=as_of
        )
        if "token_sha256" in entry:
            dig = str(entry["token_sha256"]).strip().lower()
        else:
            dig = hashlib.sha256(str(entry["approval_token"]).strip().encode("utf-8")).hexdigest()
        step_id = str(entry.get("step_id", f"seed-consumed-approval-{idx}")).strip()
        ledger.apply_step_commit(
            step_id=step_id,
            expected_revision=ledger.revision(),
            source_update=None,
            target_update=None,
            approval_digest=dig,
            committed_at=committed_at,
        )


def hydrated_robotics_text(
    name: str,
    tool_name: str,
    arguments: Mapping[str, Any],
    seed: Mapping[str, Any],
    config: Mapping[str, Any] | None,
    as_of: datetime,
) -> str | None:
    """Return Stage 2 hydrated payload for a robotics template, or ``None`` on a Stage 1 hold."""
    require_robotics(name)
    from ramen_foundry.core._dispatch import evaluated_payload

    cfg = config or {}
    if name == "amr_navigation":
        from ramen_robotics.ros2_bridge.payload import to_dispatch
        from ramen_robotics.ros2_bridge.prechecks import check_goal

        goal = _build_nav_goal(arguments)
        snapshot, seen = _build_amr_state(seed, as_of)
        nav_cfg, ctx = _build_amr_config(cfg)
        result = check_goal(goal, snapshot, nav_cfg, now=as_of.timestamp(), seen_goal_ids=frozenset(seen))
        if result.findings:
            return None
        statuses = [snapshot.zones[z] for z in goal.route_zones if z in snapshot.zones]
        _, payload = to_dispatch(goal, statuses, result.releases, ctx)
        return evaluated_payload(tool_name, payload)

    from ramen_robotics.lab_automation.ledger import SqliteVesselStateLedger
    from ramen_robotics.lab_automation.payload import to_lab_dispatch
    from ramen_robotics.lab_automation.prechecks import run_lab_prechecks

    request = _build_lab_request(arguments)
    policy = _build_lab_policy(cfg)
    directory = Path(tempfile.mkdtemp(prefix="ramen-bench-lab-"))
    ledger = None
    try:
        ledger = SqliteVesselStateLedger(directory / "vessels.db")
        _load_lab_ledger(ledger, seed, as_of)
        pre = run_lab_prechecks(request, ledger, policy, now=as_of.timestamp())
        if pre.findings or pre.protocol is None:
            return None
        _, payload = to_lab_dispatch(
            request,
            source=pre.source,
            target=pre.target,
            protocol=pre.protocol,
            approval=pre.approval,
            lims_domains=pre.lims_domains,
        )
        return evaluated_payload(tool_name, payload)
    finally:
        if ledger is not None:
            ledger.close()
        shutil.rmtree(directory, ignore_errors=True)


class _VerdictSpyClient:
    """Thin client wrapper that records every returned verdict so keyed mode refuses trial receipts unconditionally."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.verdicts: list[Mapping[str, Any]] = []

    def evaluate_compliance(self, input_text: str, **kwargs: Any) -> Any:
        verdict = self._inner.evaluate_compliance(input_text, **kwargs)
        if isinstance(verdict, Mapping):
            self.verdicts.append(verdict)
        return verdict


class RoboticsStatefulAgent:
    """``build_agent`` return value for ``amr_navigation`` and ``lab_automation``."""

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
        require_robotics(name)
        self._name = name
        self._client = client
        self._tools = dict(tools)
        self._config = dict(config or {})
        self._seed = dict(ledger_seed or {})
        self._as_of = as_of
        self._allow_trial_receipts = allow_trial_receipts
        self._provider_key = provider_key
        self._provider_name = provider_name
        self._public_keys = dict(public_keys) if public_keys is not None else None

    def _refuse_trial_in_keyed_mode(self, spy: _VerdictSpyClient) -> None:
        if self._allow_trial_receipts:
            return
        if not spy.verdicts:
            raise RuntimeError("missing compliance verdict in keyed mode")
        verdict = spy.verdicts[-1]
        if receipt_class(extract_receipt(verdict)) == "trial":
            raise RuntimeError("trial receipt refused in keyed mode")

    def _gate_config(self) -> Any:
        from ramen_robotics.gate.config import GateConfig

        if self._allow_trial_receipts:
            return GateConfig(mode="trial", min_interval_s=0.0)
        return GateConfig(
            mode="keyed",
            api_key=_DUMMY_KEY_SENTINEL,
            provider_key=self._provider_key,
            provider_name=self._provider_name,
            min_interval_s=0.0,
        )

    def execute(self, tool_name: str, payload: Mapping[str, Any], *, tool_call_id: str | None = None) -> Any:
        tool = self._tools[tool_name]
        if self._name == "amr_navigation":
            return self._execute_amr(tool, payload)
        return self._execute_lab(tool, payload)

    def _execute_amr(self, tool: Any, payload: Mapping[str, Any]) -> Any:
        from ramen_robotics.gate import Outcome, RoboticsGate
        from ramen_robotics.ros2_bridge.gate import NAV_JOURNAL_SCHEMA, NavGoalGate
        from ramen_robotics.ros2_bridge.payload import NAV_TOOL_NAME, make_forwarding_tool, nav_policy
        from ramen_robotics.ros2_bridge.state import StaticZoneStateProvider
        from ramen_robotics.workcell_gate import WorkcellJournal

        try:
            goal = _build_nav_goal(payload)
        except (TypeError, ValueError, KeyError) as error:
            return SimpleNamespace(
                update={"messages": [SimpleNamespace(content=f"invalid navigation goal: {error}")]}
            )
        snapshot, seen_goal_ids = _build_amr_state(self._seed, self._as_of)
        nav_cfg, operating_context = _build_amr_config(self._config)
        directory = Path(tempfile.mkdtemp(prefix="ramen-bench-amr-"))
        spy = _VerdictSpyClient(self._client)
        try:
            journal_path = directory / "nav-journal.jsonl"
            if seen_goal_ids:
                journal = WorkcellJournal(journal_path, schema=NAV_JOURNAL_SCHEMA)
                for gid in seen_goal_ids:
                    journal.append({"goal": {"goal_id": gid}, "outcome": Outcome.LOCAL_BLOCK.value})

            agent_ref = self

            class _Forwarder:
                def forward(self, goal_id: str, dispatched: Mapping[str, Any]) -> str:
                    agent_ref._refuse_trial_in_keyed_mode(spy)
                    tool.invoke(dict(payload))
                    return f"bench-amr:{goal_id}"

            robotics_gate = RoboticsGate(
                {NAV_TOOL_NAME: make_forwarding_tool(_Forwarder())},
                config=self._gate_config(),
                client=spy,
                public_keys=self._public_keys,
                policy=nav_policy(AMR_BUNDLE_ID),
                block_store=None,
            )
            nav_gate = NavGoalGate(
                robotics_gate,
                StaticZoneStateProvider(snapshot),
                nav_cfg,
                journal_path=journal_path,
                clock=lambda: self._as_of.timestamp(),
                operating_context=operating_context,
            )
            decision = nav_gate.submit(goal)
            return self._wrap_outcome(decision.outcome, decision.reason, decision.gate)
        finally:
            shutil.rmtree(directory, ignore_errors=True)

    def _execute_lab(self, tool: Any, payload: Mapping[str, Any]) -> Any:
        from ramen_robotics.gate import RoboticsGate
        from ramen_robotics.lab_automation.gate import LabProtocolGate
        from ramen_robotics.lab_automation.ledger import SqliteVesselStateLedger
        from ramen_robotics.lab_automation.model import LAB_TOOL_NAME
        from ramen_robotics.lab_automation.payload import lab_policy, make_lab_tool

        try:
            request = _build_lab_request(payload)
        except (TypeError, ValueError, KeyError) as error:
            return SimpleNamespace(
                update={"messages": [SimpleNamespace(content=f"invalid lab protocol step: {error}")]}
            )
        policy = _build_lab_policy(self._config)
        directory = Path(tempfile.mkdtemp(prefix="ramen-bench-lab-"))
        ledger = None
        spy = _VerdictSpyClient(self._client)
        try:
            ledger = SqliteVesselStateLedger(directory / "vessels.db")
            _load_lab_ledger(ledger, self._seed, self._as_of)

            agent_ref = self

            class _Executor:
                def execute(self, step_id: str, dispatched: Mapping[str, Any]) -> str:
                    agent_ref._refuse_trial_in_keyed_mode(spy)
                    tool.invoke(dict(payload))
                    return f"bench-lab:{step_id}"

            robotics_gate = RoboticsGate(
                {LAB_TOOL_NAME: make_lab_tool(_Executor())},
                config=self._gate_config(),
                client=spy,
                public_keys=self._public_keys,
                policy=lab_policy(LAB_BUNDLE_ID),
                block_store=None,
            )
            lab_gate = LabProtocolGate(
                policy,
                robotics_gate,
                ledger,
                journal_path=directory / "lab-journal.jsonl",
                auto_commit=True,
                clock=lambda: self._as_of.timestamp(),
            )
            decision = lab_gate.submit(request)
            return self._wrap_outcome(decision.outcome, decision.reason, decision.gate)
        finally:
            if ledger is not None:
                ledger.close()
            shutil.rmtree(directory, ignore_errors=True)

    def _wrap_outcome(self, outcome: Any, reason: str | None, gate_decision: Any) -> Any:
        from ramen_robotics.gate import Outcome

        if outcome is Outcome.LOCAL_BLOCK:
            content = reason or "blocked by a local check"
        elif outcome in (Outcome.RELEASED, Outcome.BLOCKED):
            steering = gate_decision.steering if gate_decision is not None else None
            content = reason or steering or outcome.value
        else:
            captures = getattr(self._client, "captures", None)
            if captures:
                content = reason or outcome.value
            else:
                raise RuntimeError(f"{outcome.value}: {reason}")
        return SimpleNamespace(update={"messages": [SimpleNamespace(content=content)]})
