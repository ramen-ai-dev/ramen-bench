"""Stateful ramen foundry templates: gates that read their facts from a ledger.

``ledger_spend`` runs ``release_payment`` through ramen foundry's ``LedgerSpendGate`` and
``banking`` runs ``dispatch_wire`` and ``issue_credit_adverse_action`` through its
``WireExecutionGate`` and ``CreditAdverseActionGate``. Each gate hydrates its evidence from
a ledger, so a case supplies a compact request plus a ``ledger_seed``: the ephemeral
system-of-record state for that one call.

Every call gets its own throwaway SQLite ledger in a temporary directory. It is loaded
from the seed with ramen foundry's own ``put_*`` and ``record_*`` methods, marked synced as
of the run's time anchor, and deleted after the call. The gate's clock is the same anchor,
so a Stage 1 hold reproduces offline, on any day, from the seed alone. The bench carries no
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
}
"""Per template: seed section -> (ledger method, keys passed positionally)."""
SEED_OPTIONS = frozenset({"synced", "synced_source"})
DEFAULT_SYNC_SOURCE = "ramen bench seed"


class SeedError(ValueError):
    """A ``ledger_seed`` does not fit its template or ramen foundry's ledger rejected it."""


def seed_digest(seed: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON of ``seed``."""
    text = json.dumps(seed, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _ledger_class(name: str) -> Any:
    if name == "ledger_spend":
        from ramen_foundry.fintech.sqlite_ledger import SqliteSpendLedger

        return SqliteSpendLedger
    from ramen_foundry.fintech.sqlite_banking_ledger import SqliteBankingLedger

    return SqliteBankingLedger


def _load(name: str, ledger: Any, seed: Mapping[str, Any], as_of: datetime) -> None:
    sections = SEED_SECTIONS[name]
    unknown = sorted(set(seed) - set(sections) - SEED_OPTIONS)
    if unknown:
        raise SeedError(f"ledger_seed for {name!r} has unknown keys: {', '.join(map(str, unknown))}")
    for section, (method, positional) in sections.items():
        entries = seed.get(section, ())
        if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
            raise SeedError(f"ledger_seed.{section} must be a list")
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
    """Raise :class:`SeedError` unless ramen foundry's ledger accepts ``seed``."""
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
        runner = _Tool(tool, payload)
        with open_ledger(self._name, self._seed, self._as_of) as ledger:
            decision = self._gate(tool_name, ledger, runner).submit(dict(payload))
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


def hydrated_text(
    name: str,
    tool_name: str,
    arguments: Mapping[str, Any],
    seed: Mapping[str, Any],
    config: Mapping[str, Any] | None,
    as_of: datetime,
) -> str | None:
    """The text ramen ai would evaluate for this call, or ``None`` when a Stage 1 hold stops it.

    Built with ramen foundry's own request parsers and hydration functions, so the size
    check at load time sees what a live run sends.
    """
    from ramen_foundry.fintech._dispatch import evaluated_payload

    with open_ledger(name, seed, as_of) as ledger:
        if name == "ledger_spend":
            from ramen_foundry.fintech.evidence import HydrationPolicy, hydrate
            from ramen_foundry.fintech.models import parse_payment_request

            request = parse_payment_request(arguments)
            hydrated = hydrate(request, ledger.snapshot(request), HydrationPolicy(), as_of)
            evidence = hydrated.evidence
        elif tool_name == "dispatch_wire":
            from ramen_foundry.fintech.banking_evidence import WireHydrationPolicy, hydrate_wire
            from ramen_foundry.fintech.banking_models import parse_wire_request

            wire = parse_wire_request(arguments)
            evidence = hydrate_wire(wire, ledger.wire_snapshot(wire), WireHydrationPolicy(), as_of).evidence
        else:
            from ramen_foundry.fintech.banking_evidence import build_notice_policy, hydrate_notice
            from ramen_foundry.fintech.banking_models import parse_notice_request

            notice = parse_notice_request(arguments)
            policy = build_notice_policy(
                (config or {})["reason_catalog"], (config or {})["prohibited_attributes"]
            )
            evidence = hydrate_notice(notice, ledger.notice_snapshot(notice), policy, as_of).evidence
    return None if evidence is None else evaluated_payload(tool_name, evidence)
