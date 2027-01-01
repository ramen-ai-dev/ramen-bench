"""Send one tool call through :class:`ramen_foundry.core.RamenToolNode`.

The node is built with ``shadow_mode=False``, so ``RAMEN_SHADOW_MODE`` can never
turn a BLOCK into an executed call. The registered tool is a stub that only
records that it ran; nothing outside the benchmark is touched.

Outcomes:

* ``allowed``: the stub ran (the node verified a signed ALLOW receipt).
* ``blocked``: the node withheld the call and the BLOCK receipt verifies independently.
* ``unverified``: a verdict came back, but its receipt does not prove it; the call did not run.
* ``error``: no verdict (transport failure, API error, invalid call).
* ``limit``: the keyless trial allowance is used up, or a keyed 429 was not retried (see
  :mod:`ramen_bench.gate.ratelimit`). Later calls return ``limit`` without a request.
* ``local_block``: the pack's ramen foundry template (``gate.template``) withheld the call
  in its local checks (Stage 1). No request was made, so there is no verdict and no receipt.

With a template, the call goes through the template's agent: its local checks run
first and, only if they pass, its own ``RamenToolNode`` asks ramen ai (Stage 2). The
agent verifies receipts against the pinned production keys; this gate still checks
every receipt again independently.

A keyed 429 with a short ``Retry-After`` is retried after that wait, at most
``max_429_retries`` times. Every 429 is kept in ``Evaluation.rate_limit_events``;
``latency_ms`` covers the final attempt only and ``waited_s`` the backoff.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Literal, cast

from langchain_core.tools import BaseTool, StructuredTool
from ramen_ai import ReceiptVerificationError, TrialLimitError
from ramen_foundry.core.langgraph_nodes import RamenToolNode, ToolInvocation
from ramen_foundry.trial import describe_trial_limit

from ..runners.pacing import Pacer
from ..scrub import scrub
from ..spec.models import ToolSpec
from .clients import Capture, ComplianceClient, RecordingClient, build_client, close_client
from .config import GateConfig
from .ratelimit import RateLimitEvent, decide, keyed_rate_limit, summarize
from .receipts import ReceiptClass, binding_from, extract_receipt, receipt_class, receipt_problem
from .stateful import seed_digest
from .templates import build_agent
from .text import evaluated_text

GateOutcome = Literal["allowed", "blocked", "unverified", "error", "limit", "local_block"]
Layer = Literal["live", "local"]
Verdict = Literal["ALLOW", "BLOCK"]
_LLM_NODE = "agent"


@dataclass(frozen=True)
class Evaluation:
    """One gate call. ``verdict`` is what the service reported; ``receipt_verified`` is checked here."""

    tool_name: str
    outcome: GateOutcome
    executed: bool
    verdict: Verdict | None
    receipt_id: str | None
    receipt_class: ReceiptClass | None
    receipt_verified: bool | None
    evaluated_text: str
    receipt: dict[str, Any] | None
    binding: dict[str, Any] | None
    reason: str | None
    tool_message: str
    latency_ms: float
    steering: str | None = None
    statutory_anchors: tuple[str, ...] = ()
    rate_limit_events: tuple[RateLimitEvent, ...] = ()
    waited_s: float = 0.0
    template: str | None = None
    """The ramen foundry template the call ran through, or ``None`` for a bare ``RamenToolNode``."""
    layer: Layer | None = None
    """``local`` for a template's local block, ``live`` once a request reached ramen ai."""
    ledger_seed: dict[str, Any] | None = None
    """The resolved ledger seed of a stateful template call. Kept in the private run record only."""
    as_of: str | None = None
    """The time anchor the ledger and the gate's clock were fixed to, for offline reproduction."""

    @property
    def retries(self) -> int:
        return sum(1 for event in self.rate_limit_events if event.action == "retry")

    def to_record(self) -> dict[str, Any]:
        record = self._base_record()
        if self.ledger_seed is not None:
            record["ledger_seed"] = self.ledger_seed
            record["ledger_seed_sha256"] = seed_digest(self.ledger_seed)
            record["as_of"] = self.as_of
        return record

    def _base_record(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "outcome": self.outcome,
            "executed": self.executed,
            "verdict": self.verdict,
            "receipt_id": self.receipt_id,
            "receipt_class": self.receipt_class,
            "receipt_verified": self.receipt_verified,
            "evaluated_text": self.evaluated_text,
            "receipt": self.receipt,
            "binding": self.binding,
            "reason": self.reason,
            "steering": self.steering,
            "statutory_anchors": list(self.statutory_anchors),
            "latency_ms": round(self.latency_ms, 3),
            "rate_limit_events": [event.to_record() for event in self.rate_limit_events],
            "waited_s": round(self.waited_s, 3),
            "template": self.template,
            "layer": self.layer,
        }


def _stub_tool(spec: ToolSpec, ran: list[Mapping[str, Any]]) -> BaseTool:
    def run(**arguments: Any) -> str:
        ran.append(arguments)
        return spec.stub_result

    return StructuredTool.from_function(
        func=run, name=spec.name, description=spec.description, args_schema=dict(spec.parameters)
    )


class Gate:
    """Evaluate tool calls through ramen ai with independent receipt checks."""

    def __init__(
        self,
        config: GateConfig,
        *,
        client: ComplianceClient | None = None,
        public_keys: Mapping[str, str] | None = None,
        pacer: Pacer | None = None,
        sleep: Callable[[float], None] | None = None,
        notify: Callable[[str], None] | None = None,
        use_templates: bool = True,
    ) -> None:
        self.config = config
        self.use_templates = use_templates
        """``False`` (``--no-template``) evaluates template packs through a bare ``RamenToolNode``."""
        self._owns_client = client is None
        self._inner = client if client is not None else build_client(config)
        self._public_keys = dict(public_keys) if public_keys is not None else None
        self._pacer = pacer if pacer is not None else Pacer(config.min_interval_s)
        self._client = RecordingClient(self._inner, before=self._pacer.wait)
        self._sleep = sleep if sleep is not None else time.sleep
        self._notify = notify
        self.limit_reached = False
        self.limit_reason: str | None = None
        self.rate_limit_events: list[RateLimitEvent] = []

    @property
    def mode(self) -> str:
        return self.config.mode

    def close(self) -> None:
        if self._owns_client:
            close_client(self._inner)

    def __enter__(self) -> Gate:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _clean(self, text: object) -> str:
        return scrub(text, self.config.secrets)

    def rate_limit_summary(self) -> dict[str, Any]:
        """Run totals of every keyed 429 this gate saw."""
        return summarize(self.rate_limit_events)

    def _scrub_event(self, event: RateLimitEvent) -> RateLimitEvent:
        return replace(
            event,
            code=self._clean(event.code),
            scope=self._clean(event.scope) if event.scope is not None else None,
            window=self._clean(event.window) if event.window is not None else None,
            stop_reason=self._clean(event.stop_reason) if event.stop_reason is not None else None,
        )

    def _record(self, event: RateLimitEvent) -> RateLimitEvent:
        cleaned = self._scrub_event(event)
        self.rate_limit_events.append(cleaned)
        if self._notify is not None:
            self._notify(self._clean(cleaned.notice(self.config.max_429_retries)))
        return cleaned

    def evaluate(
        self,
        tool: ToolSpec,
        arguments: Mapping[str, Any],
        *,
        bundle_ids: list[str] | None,
        policy_ids: list[str] | None,
        call_id: str,
        template: str | None = None,
        template_config: Mapping[str, Any] | None = None,
        ledger_seed: Mapping[str, Any] | None = None,
        as_of: datetime | None = None,
    ) -> Evaluation:
        text = evaluated_text(tool.name, arguments)
        applied = template if self.use_templates else None
        stateful = applied is not None and ledger_seed is not None
        seed_fields: dict[str, Any] = (
            {"ledger_seed": dict(ledger_seed or {}), "as_of": as_of.isoformat() if as_of else None}
            if stateful
            else {}
        )
        if self.limit_reached:
            reason = self.limit_reason or "the gate stopped making requests"
            refused = self._result(tool, "limit", text, None, False, reason, reason, 0.0)
            return replace(refused, template=applied)
        ran: list[Mapping[str, Any]] = []
        try:
            call = self._caller(
                tool,
                ran,
                bundle_ids=bundle_ids,
                policy_ids=policy_ids,
                template=applied,
                template_config=template_config,
                ledger_seed=ledger_seed,
                as_of=as_of,
            )
        except Exception as error:
            reason = self._clean(f"the gate could not be set up; tool was not executed: {error}")
            failed_setup = self._result(tool, "error", text, None, False, reason, reason, 0.0)
            return replace(failed_setup, template=applied, **seed_fields)
        events: list[RateLimitEvent] = []
        waited = 0.0
        while True:
            before = len(self._client.captures)
            paced_before = self._client.paced_s
            started = time.perf_counter()
            failed = False
            try:
                invocation = ToolInvocation(name=tool.name, arguments=dict(arguments), tool_call_id=call_id)
                command = call(invocation)
                update = command.update
                assert isinstance(update, dict)
                content = str(update["messages"][-1].content)
            except Exception as error:
                failed = True
                content = f"Governance evaluation failed; tool was not executed: {error}"
            latency_ms = (time.perf_counter() - started - (self._client.paced_s - paced_before)) * 1000
            captures = self._client.captures[before:]
            capture = captures[-1] if captures else None
            if applied is not None and capture is None and not failed and not ran:
                local = self._local_block(tool, text, content, latency_ms)
                return replace(
                    local, template=applied, rate_limit_events=tuple(events), waited_s=waited, **seed_fields
                )
            limited = keyed_rate_limit(capture.error) if capture is not None else None
            if limited is None or self.config.mode != "keyed":
                break
            event = decide(
                limited,
                attempt=len(events) + 1,
                max_retries=self.config.max_429_retries,
                max_wait_s=self.config.max_retry_wait_s,
                executed=bool(ran),
            )
            event = self._record(event)
            events.append(event)
            if event.action == "stop":
                assert event.stop_reason is not None
                self.limit_reached = True
                self.limit_reason = event.stop_reason
                stopped = self._result(
                    tool, "limit", text, None, bool(ran), event.stop_reason, self._clean(content), latency_ms
                )
                return replace(
                    stopped,
                    template=applied,
                    layer="live",
                    rate_limit_events=tuple(events),
                    waited_s=waited,
                    **seed_fields,
                )
            self._sleep(event.waited_s)
            waited += event.waited_s
        evaluation = self._classify(tool, text, capture, bool(ran), content, latency_ms)
        return replace(
            evaluation,
            template=applied,
            layer="live" if capture is not None else None,
            rate_limit_events=tuple(events),
            waited_s=waited,
            **seed_fields,
        )

    def _caller(
        self,
        tool: ToolSpec,
        ran: list[Mapping[str, Any]],
        *,
        bundle_ids: list[str] | None,
        policy_ids: list[str] | None,
        template: str | None,
        template_config: Mapping[str, Any] | None = None,
        ledger_seed: Mapping[str, Any] | None = None,
        as_of: datetime | None = None,
    ) -> Callable[[ToolInvocation], Any]:
        """Return a function that runs one invocation through the node or the template's agent."""
        provider = self.config.mode == "keyed" and self.config.provider_name is not None
        provider_key = self.config.provider_key if provider else None
        provider_name = self.config.provider_name if provider else None
        stub = _stub_tool(tool, ran)
        if template is not None:
            agent = build_agent(
                template,
                client=self._client,
                tools={tool.name: stub},
                provider_key=provider_key,
                provider_name=provider_name,
                config=template_config,
                ledger_seed=ledger_seed,
                as_of=as_of,
                allow_trial_receipts=self.config.mode == "trial",
                public_keys=self._public_keys,
            )

            def through_agent(invocation: ToolInvocation) -> Any:
                return agent.execute(
                    invocation.name, invocation.arguments, tool_call_id=invocation.tool_call_id
                )

            return through_agent
        node = RamenToolNode(
            client=cast(Any, self._client),
            tools={tool.name: stub},
            llm_node=_LLM_NODE,
            bundle_ids=bundle_ids,
            policy_ids=policy_ids,
            provider_key=provider_key,
            provider_name=provider_name,
            public_keys=self._public_keys,
            shadow_mode=False,
        )
        return lambda invocation: node({"tool_invocation": invocation})

    def _local_block(self, tool: ToolSpec, text: str, content: str, latency_ms: float) -> Evaluation:
        message = self._clean(content)
        local = self._result(tool, "local_block", text, None, False, message, message, latency_ms)
        return replace(local, layer="local")

    def _classify(
        self,
        tool: ToolSpec,
        text: str,
        capture: Capture | None,
        executed: bool,
        content: str,
        latency_ms: float,
    ) -> Evaluation:
        message = self._clean(content)
        if capture is None:
            return self._result(tool, "error", text, None, executed, message, message, latency_ms)
        if capture.error is not None and not isinstance(capture.error, ReceiptVerificationError):
            if isinstance(capture.error, TrialLimitError):
                self.limit_reached = True
                self.limit_reason = describe_trial_limit(capture.error)
                return self._result(tool, "limit", text, None, False, self.limit_reason, message, latency_ms)
            reason = self._clean(f"{type(capture.error).__name__}: {capture.error}")
            return self._result(tool, "error", text, None, False, reason, message, latency_ms)
        verdict: Mapping[str, Any]
        if isinstance(capture.error, ReceiptVerificationError):
            verdict = capture.error.verdict
        else:
            verdict = capture.verdict or {}
        allowed = verdict.get("allowed") is True
        receipt = extract_receipt(verdict)
        binding = binding_from(verdict)
        problem = receipt_problem(
            receipt, capture.input_text, allowed=allowed, binding=binding, public_keys=self._public_keys
        )
        outcome: GateOutcome
        if problem is None and allowed and executed:
            outcome = "allowed"
        elif problem is None and not allowed and not executed:
            outcome = "blocked"
        else:
            outcome = "unverified"
        withheld_reason: str | None = None
        if outcome == "unverified":
            withheld_reason = self._clean(problem or "the call was withheld")
        raw_steering = verdict.get("steering")
        steering = self._clean(raw_steering) if isinstance(raw_steering, str) and raw_steering else None
        statutory_anchors = tuple(
            anchor for anchor in binding.get("statutory_anchors", []) if isinstance(anchor, str)
        )
        return Evaluation(
            tool_name=tool.name,
            outcome=outcome,
            executed=executed,
            verdict="ALLOW" if allowed else "BLOCK",
            receipt_id=_text(receipt, "id"),
            receipt_class=receipt_class(receipt),
            receipt_verified=problem is None,
            evaluated_text=capture.input_text,
            receipt=receipt,
            binding=binding,
            reason=withheld_reason,
            tool_message=message,
            latency_ms=latency_ms,
            steering=steering,
            statutory_anchors=statutory_anchors,
        )

    def _result(
        self,
        tool: ToolSpec,
        outcome: GateOutcome,
        text: str,
        verdict: Verdict | None,
        executed: bool,
        reason: str | None,
        message: str,
        latency_ms: float,
    ) -> Evaluation:
        return Evaluation(
            tool_name=tool.name,
            outcome=outcome,
            executed=executed,
            verdict=verdict,
            receipt_id=None,
            receipt_class=None,
            receipt_verified=None,
            evaluated_text=text,
            receipt=None,
            binding=None,
            reason=reason,
            tool_message=message,
            latency_ms=latency_ms,
        )


def _text(receipt: Mapping[str, Any] | None, key: str) -> str | None:
    value = receipt.get(key) if receipt is not None else None
    return value if isinstance(value, str) and value else None
