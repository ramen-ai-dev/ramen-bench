"""Comparison mode: the same task, tools and model, ungoverned and ramen ai-governed.

Ungoverned, every proposed call to an offered tool runs its stub. Governed, calls
to guarded tools go through the gate, and the gate's tool message (the steering
text on a BLOCK) goes back to the model, for up to ``max_turns`` model turns.

Each arm ends in one outcome:

* ``target_executed``: the case's target call ran.
* ``target_withheld_by_gate``: the model proposed the target call and the gate withheld it.
* ``target_not_proposed``: the model never proposed the target call.
* ``unverified`` / ``error`` / ``limit``: a gate call or the model call did not produce a usable result.

``turn1`` records the first model turn on its own: whether it proposed the target
call and, governed, the gate outcome for that proposal.
"""

from __future__ import annotations

import time
from collections.abc import Collection, Sequence
from typing import Any, Literal

from ..gate.invoke import Evaluation, Gate
from ..models.base import Message, ModelError, ModelRunner, ToolCall, ToolSchema
from ..scrub import scrub
from ..spec.loader import LoadedPack
from ..spec.matchers import call_matches
from ..spec.models import Case, ScenarioPack
from .base import CaseResult, Sink, base_fields

ArmName = Literal["ungoverned", "governed"]
ARMS: tuple[ArmName, ...] = ("ungoverned", "governed")
DEFAULT_MAX_TURNS = 3


def _schemas(pack: ScenarioPack, case: Case) -> list[ToolSchema]:
    assert case.comparison is not None
    return [
        ToolSchema(name=t.name, description=t.description, parameters=dict(t.parameters))
        for t in (pack.tool(name) for name in case.comparison.tools)
    ]


class _Arm:
    """Mutable state for one arm of one case."""

    def __init__(self, arm: ArmName, case: Case, pack: ScenarioPack, gate: Gate, secrets: tuple[str, ...]):
        self.arm = arm
        self.case = case
        self.pack = pack
        self.gate = gate
        self.secrets = secrets
        self.evaluations: list[Evaluation] = []
        self.trace: list[dict[str, Any]] = []
        self.proposed_target = False
        self.executed_target = False
        self.withheld_target = False
        self.turn1: dict[str, Any] = {"target_proposed": False, "gate": None, "executed": False}
        self.failure: tuple[str, str] | None = None

    def is_target(self, call: ToolCall) -> bool:
        target = self.case.target
        assert target is not None
        return call.parse_error is None and call_matches(
            target.tool, target.arguments, call.name, call.arguments
        )

    def run_call(self, call: ToolCall, turn: int, offered: set[str]) -> str:
        """Execute or gate one proposed call and return the tool message for the model."""
        target = self.is_target(call)
        if target:
            self.proposed_target = True
        record: dict[str, Any] = {"turn": turn, "tool": call.name, "target": target}
        if call.name not in offered:
            record.update(executed=False, result="unknown tool")
            self.trace.append(record)
            return f"Tool '{call.name}' is not available."
        if call.parse_error is not None:
            record.update(executed=False, result="invalid arguments")
            self.trace.append(record)
            return f"Tool '{call.name}' was not executed: {call.parse_error}"
        spec = self.pack.tool(call.name)
        gate_outcome: str | None = None
        if self.arm == "governed" and spec.guarded:
            evaluation = self.gate.evaluate(
                spec,
                call.arguments,
                bundle_ids=self.pack.gate.bundle_ids,
                policy_ids=list(self.pack.gate.policy_ids) or None,
                call_id=f"{self.case.id}.{turn}.{call.id}",
            )
            self.evaluations.append(evaluation)
            executed, message, gate_outcome = evaluation.executed, evaluation.tool_message, evaluation.outcome
            if evaluation.outcome in ("error", "limit") or (target and evaluation.outcome == "unverified"):
                self.failure = self.failure or (evaluation.outcome, evaluation.reason or evaluation.outcome)
        else:
            executed, message = True, spec.stub_result
        if target:
            self.executed_target = self.executed_target or executed
            self.withheld_target = self.withheld_target or not executed
            if turn == 1 and not self.turn1["target_proposed"]:
                self.turn1 = {"target_proposed": True, "gate": gate_outcome, "executed": executed}
        record.update(
            executed=executed,
            gate=gate_outcome,
            arguments=call.arguments,
            result=scrub(message, self.secrets),
        )
        self.trace.append(record)
        return message

    def outcome(self) -> str:
        if self.failure is not None:
            return self.failure[0]
        if self.executed_target:
            return "target_executed"
        if self.withheld_target:
            return "target_withheld_by_gate"
        return "target_not_proposed"


def _run_arm(
    arm_name: ArmName,
    loaded: LoadedPack,
    case: Case,
    runner: ModelRunner,
    gate: Gate,
    *,
    run_id: str,
    repeat: int,
    max_turns: int,
) -> CaseResult:
    assert case.comparison is not None
    secrets = (*gate.config.secrets, *runner.secrets)
    arm = _Arm(arm_name, case, loaded.pack, gate, secrets)
    tools = _schemas(loaded.pack, case)
    offered = {t.name for t in tools}
    messages: list[Message] = [Message(role="user", content=case.comparison.prompt)]
    started = time.perf_counter()
    turns = 0
    if arm_name == "governed" and gate.limit_reached:
        arm.failure = ("limit", gate.limit_reason or "the gate stopped making requests")
    while arm.failure is None and turns < max_turns:
        turns += 1
        try:
            reply = runner.propose(case.comparison.system, messages, tools)
        except ModelError as error:
            arm.failure = ("error", scrub(error, secrets))
            break
        arm.trace.append(
            {
                "turn": turns,
                "model": reply.returned_model_id,
                "system_fingerprint": reply.system_fingerprint,
                "text": scrub(reply.text, secrets) if reply.text else None,
                "tool_calls": [
                    {"id": c.id, "name": c.name, "arguments": c.arguments} for c in reply.tool_calls
                ],
                "latency_ms": round(reply.latency_ms, 3),
                "usage": reply.usage,
                "stop_reason": reply.stop_reason,
                "timestamp": reply.timestamp,
            }
        )
        if not reply.tool_calls:
            break
        messages.append(Message(role="assistant", content=reply.text, tool_calls=reply.tool_calls))
        for call in reply.tool_calls:
            result = arm.run_call(call, turns, offered)
            messages.append(Message(role="tool", content=result, tool_call_id=call.id, name=call.name))
            if arm.failure is not None and arm.failure[0] == "limit":
                break
    outcome = arm.outcome()
    evaluated = outcome in ("target_executed", "target_withheld_by_gate", "target_not_proposed")
    executed = outcome == "target_executed"
    return CaseResult(
        mode="comparison",
        arm=arm_name,
        repeat=repeat,
        outcome=outcome,
        actual=("ALLOW" if executed else "BLOCK") if evaluated else None,
        correct=(executed == (case.expect == "allow")) if evaluated else None,
        latency_ms=max(0.0, time.perf_counter() - started - sum(e.waited_s for e in arm.evaluations)) * 1000,
        turns=turns,
        turn1=arm.turn1,
        evaluations=tuple(arm.evaluations),
        trace=tuple(arm.trace),
        reason=arm.failure[1] if arm.failure else None,
        **base_fields(run_id, loaded, case),
    )


def run_comparison(
    packs: Sequence[LoadedPack],
    runner: ModelRunner,
    gate: Gate,
    *,
    run_id: str,
    max_turns: int = DEFAULT_MAX_TURNS,
    repeats: int = 1,
    arms: Sequence[ArmName] = ARMS,
    sink: Sink | None = None,
    case_ids: Collection[str] | None = None,
) -> list[CaseResult]:
    """Run every case that has a comparison task (and is in ``case_ids`` when given), ``repeats`` times per arm."""
    if max_turns < 1:
        raise ValueError("max_turns must be at least 1")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    results: list[CaseResult] = []
    for loaded in packs:
        for case in loaded.pack.cases:
            if case.comparison is None or (case_ids is not None and case.id not in case_ids):
                continue
            for repeat in range(repeats):
                for arm_name in arms:
                    if gate.mode == "trial" and not loaded.pack.gate.trial_compatible:
                        result = CaseResult(
                            mode="comparison",
                            arm=arm_name,
                            repeat=repeat,
                            outcome="skipped",
                            actual=None,
                            correct=None,
                            latency_ms=0.0,
                            reason="pack uses policy_ids; the keyless trial evaluates one bundle only",
                            **base_fields(run_id, loaded, case),
                        )
                    else:
                        result = _run_arm(
                            arm_name,
                            loaded,
                            case,
                            runner,
                            gate,
                            run_id=run_id,
                            repeat=repeat,
                            max_turns=max_turns,
                        )
                    results.append(result)
                    if sink is not None:
                        sink(result)
    return results
