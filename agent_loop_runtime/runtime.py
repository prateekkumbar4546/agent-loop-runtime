"""Plan, act, observe, reflect loop with budgets and guardrails.

The model is any object with three methods:

- ``plan(task, tool_schemas) -> Plan``
- ``act(task, plan, history) -> Action``
- ``reflect(task, plan, history) -> Reflection``

History is the list of past (action, observation) pairs, so a model
can be stateless and a run can resume from a checkpoint with a fresh
model instance. The runtime owns everything else: budget charging,
allowlist and loop checks, tool execution, failure classification,
trace recording, checkpointing, and stopping criteria.

Stopping criteria, in the order they can fire:

1. The success predicate returns True after an observation.
2. The model emits a finish action.
3. The model reflection asks to stop.
4. A guardrail fires (loop, no progress, retry cap, repeated
   attempts against an open circuit; allowlist, single circuit,
   rate limit, and deadline denials are recoverable and do not
   stop the run by themselves). A configured fallback chain can
   rescue the retry cap and blocked-circuit stops when a
   substitute tool serves the step.
5. A budget cap is hit (steps, tokens, cost, time).
6. The model raises, classified as MODEL_ERROR.
"""

from __future__ import annotations

import copy
import enum
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from .budgets import Budget, BudgetTracker, DeadlinePolicy, Usage
from .errors import (
    BudgetExceededError,
    CheckpointError,
    DeadlineExceededError,
    FailureKind,
    FailureRecord,
    GuardrailError,
    classify_exception,
    make_failure_record,
)
from .fallbacks import (
    FallbackAttempt,
    FallbackPolicy,
    coerce_fallback_policy,
)
from .guardrails import GuardrailConfig, GuardrailState, Guardrails
from .tools import ToolRegistry
from .trace import Trace

CHECKPOINT_VERSION = 1


class StopReason(str, enum.Enum):
    FINISHED = "finished"
    SUCCESS_PREDICATE = "success_predicate"
    MODEL_STOPPED = "model_stopped"
    BUDGET = "budget"
    GUARDRAIL = "guardrail"
    MODEL_ERROR = "model_error"


@dataclass
class Plan:
    goal: str
    steps: list[str] = field(default_factory=list)
    tokens: int = 0
    cost_usd: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Plan":
        return cls(**data)


@dataclass
class Action:
    kind: str  # "tool" or "finish"
    tool_name: str | None = None
    arguments: dict = field(default_factory=dict)
    answer: str | None = None
    rationale: str = ""
    tokens: int = 0
    cost_usd: float = 0.0

    @classmethod
    def tool(
        cls,
        tool_name: str,
        arguments: dict | None = None,
        rationale: str = "",
        tokens: int = 0,
        cost_usd: float = 0.0,
    ) -> "Action":
        return cls(
            kind="tool",
            tool_name=tool_name,
            arguments=arguments or {},
            rationale=rationale,
            tokens=tokens,
            cost_usd=cost_usd,
        )

    @classmethod
    def finish(
        cls, answer: str, rationale: str = "", tokens: int = 0, cost_usd: float = 0.0
    ) -> "Action":
        return cls(
            kind="finish",
            answer=answer,
            rationale=rationale,
            tokens=tokens,
            cost_usd=cost_usd,
        )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Action":
        return cls(**data)


@dataclass
class Observation:
    tool_name: str
    ok: bool
    output: Any = None
    error: str | None = None
    error_kind: str | None = None
    truncated: bool = False
    # Slice granted to this call by deadline propagation. On a
    # deadline denial it is the smaller slice that could have
    # been granted; None when no slice was computed, for example
    # an unknown tool or an older checkpoint.
    deadline_seconds: float | None = None
    # Fallback chain outcome. ``served_by`` names the fallback
    # tool that produced the output when the primary failed and a
    # substitute served the step; None means the primary tool
    # itself served it, or nothing did. ``fallback_attempts``
    # records the primary attempt and every fallback attempt in
    # order, and stays empty when no chain fired, so observations
    # from runs without chains look exactly as they did before.
    served_by: str | None = None
    fallback_attempts: list[FallbackAttempt] = field(default_factory=list)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["fallback_attempts"] = [
            attempt.to_dict() for attempt in self.fallback_attempts
        ]
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "Observation":
        data = dict(data)
        attempts = data.get("fallback_attempts") or []
        data["fallback_attempts"] = [
            attempt
            if isinstance(attempt, FallbackAttempt)
            else FallbackAttempt.from_dict(attempt)
            for attempt in attempts
        ]
        return cls(**data)


@dataclass
class Reflection:
    made_progress: bool = True
    note: str = ""
    should_stop: bool = False
    tokens: int = 0
    cost_usd: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class HistoryEntry:
    step: int
    action: Action
    observation: Observation

    def to_dict(self) -> dict:
        return {
            "step": self.step,
            "action": self.action.to_dict(),
            "observation": self.observation.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "HistoryEntry":
        return cls(
            step=data["step"],
            action=Action.from_dict(data["action"]),
            observation=Observation.from_dict(data["observation"]),
        )


class Model(Protocol):
    def plan(self, task: str, tool_schemas: list[dict]) -> Plan: ...

    def act(self, task: str, plan: Plan, history: list[HistoryEntry]) -> Action: ...

    def reflect(
        self, task: str, plan: Plan, history: list[HistoryEntry]
    ) -> Reflection: ...


@dataclass
class RunResult:
    task: str
    status: str  # "success", "failure", or "stopped"
    stop_reason: str
    answer: str | None
    plan: Plan
    history: list[HistoryEntry]
    usage: Usage
    failures: list[FailureRecord]
    trace: Trace

    @property
    def steps(self) -> int:
        return self.usage.steps

    def to_dict(self) -> dict:
        return {
            "task": self.task,
            "status": self.status,
            "stop_reason": self.stop_reason,
            "answer": self.answer,
            "plan": self.plan.to_dict(),
            "history": [entry.to_dict() for entry in self.history],
            "usage": self.usage.to_dict(),
            "failures": [failure.to_dict() for failure in self.failures],
            "trace": self.trace.to_dict(),
        }


@dataclass
class Checkpoint:
    task: str
    plan: Plan
    history: list[HistoryEntry]
    usage: Usage
    guardrail_state: GuardrailState
    failures: list[FailureRecord]
    trace: Trace
    version: int = CHECKPOINT_VERSION

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "task": self.task,
            "plan": self.plan.to_dict(),
            "history": [entry.to_dict() for entry in self.history],
            "usage": self.usage.to_dict(),
            "guardrail_state": self.guardrail_state.to_dict(),
            "failures": [failure.to_dict() for failure in self.failures],
            "trace": self.trace.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Checkpoint":
        if data.get("version") != CHECKPOINT_VERSION:
            raise CheckpointError(
                f"unsupported checkpoint version: {data.get('version')!r}"
            )
        try:
            return cls(
                task=data["task"],
                plan=Plan.from_dict(data["plan"]),
                history=[HistoryEntry.from_dict(item) for item in data["history"]],
                usage=Usage.from_dict(data["usage"]),
                guardrail_state=GuardrailState.from_dict(data["guardrail_state"]),
                failures=[
                    FailureRecord.from_dict(item) for item in data.get("failures", [])
                ],
                trace=Trace.from_dict(data["trace"]),
                version=data["version"],
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise CheckpointError(f"corrupt checkpoint: {exc}") from exc

    def save(self, path: str | Path) -> None:
        """Atomic write: a crash mid-write never leaves a torn file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, target)

    @classmethod
    def load(cls, path: str | Path) -> "Checkpoint":
        try:
            text = Path(path).read_text(encoding="utf-8")
        except OSError as exc:
            raise CheckpointError(f"cannot read checkpoint: {exc}") from exc
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise CheckpointError(f"checkpoint is not valid JSON: {exc}") from exc
        return cls.from_dict(data)


class AgentLoop:
    def __init__(
        self,
        model: Model,
        registry: ToolRegistry,
        budget: Budget | None = None,
        guardrails: GuardrailConfig | None = None,
        deadline: DeadlinePolicy | None = None,
        fallbacks: FallbackPolicy | dict | None = None,
        success_predicate: Callable[[list[HistoryEntry]], bool] | None = None,
        time_fn: Callable[[], float] = time.monotonic,
    ):
        self.model = model
        self.registry = registry
        self.budget = budget if budget is not None else Budget()
        self.guardrail_config = guardrails if guardrails is not None else GuardrailConfig()
        self.deadline_policy = deadline if deadline is not None else DeadlinePolicy()
        if self.deadline_policy.cleanup_reserve_seconds >= self.budget.max_seconds:
            raise ValueError(
                "cleanup_reserve_seconds must be smaller than "
                "budget max_seconds, or no ordinary tool could ever run"
            )
        self.fallback_policy = coerce_fallback_policy(fallbacks)
        # Fail fast on a chain that names a tool the registry does
        # not have. Discovering a typo at the moment the primary
        # fails, mid-run and mid-outage, is the worst time to learn
        # the degradation path was never real. Register every tool
        # before constructing the loop.
        unknown = self.fallback_policy.tool_names() - set(registry.names())
        if unknown:
            raise ValueError(
                "fallback policy names unregistered tools: "
                f"{sorted(unknown)}"
            )
        self.success_predicate = success_predicate
        # One injectable clock drives both the time budget and
        # token bucket refill, so a scripted clock makes both
        # deterministic. A frozen clock therefore never refills a
        # bucket and never trips the time budget.
        self.time_fn = time_fn

    def run(
        self,
        task: str,
        checkpoint_path: str | Path | None = None,
        resume_from: str | Path | Checkpoint | None = None,
    ) -> RunResult:
        """Run the loop, optionally checkpointing after every step.

        With ``resume_from``, plan, history, usage, guardrail state,
        and trace are restored and the loop continues where it left
        off. Usage carries over, so pass a budget that covers the
        whole run, not just the resumed part. Stateful tools are the
        caller's responsibility: supply a registry whose tool state
        matches the point the checkpoint was taken at, or design tools
        so their state can be rebuilt from history.
        """
        started = self.time_fn()
        if resume_from is not None:
            checkpoint = (
                resume_from
                if isinstance(resume_from, Checkpoint)
                else Checkpoint.load(resume_from)
            )
            if checkpoint.task != task:
                raise CheckpointError(
                    "checkpoint task does not match the requested task"
                )
            plan = checkpoint.plan
            history = list(checkpoint.history)
            failures = list(checkpoint.failures)
            trace = checkpoint.trace
            tracker = BudgetTracker(self.budget, copy.deepcopy(checkpoint.usage))
            guardrails = Guardrails(
                self.guardrail_config,
                copy.deepcopy(checkpoint.guardrail_state),
                time_fn=self.time_fn,
            )
            # Elapsed time from the earlier segment counts against the
            # time budget, so back-date the start by the saved usage.
            started -= tracker.usage.elapsed_seconds
        else:
            history = []
            failures = []
            trace = Trace(task=task)
            tracker = BudgetTracker(self.budget)
            guardrails = Guardrails(
                self.guardrail_config, time_fn=self.time_fn
            )
            try:
                plan = self.model.plan(task, self.registry.schemas())
                tracker.charge(tokens=plan.tokens, cost_usd=plan.cost_usd)
            except BudgetExceededError as exc:
                plan = Plan(goal=task)
                return self._finish(
                    task, "failure", StopReason.BUDGET, None, plan, history,
                    tracker, failures, trace, exc,
                )
            except Exception as exc:
                plan = Plan(goal=task)
                return self._finish(
                    task, "failure", StopReason.MODEL_ERROR, None, plan, history,
                    tracker, failures, trace, exc, FailureKind.MODEL_ERROR,
                )
            trace.record("plan", 0, plan.to_dict())

        status = "failure"
        stop_reason = StopReason.BUDGET
        answer: str | None = None

        while True:
            step = tracker.usage.steps + 1
            try:
                tracker.check_time(self.time_fn() - started)
                tracker.charge_step()
            except BudgetExceededError as exc:
                failures.append(
                    make_failure_record(exc.kind, str(exc), tracker.usage.steps)
                )
                status, stop_reason = "failure", StopReason.BUDGET
                break

            try:
                action = self.model.act(task, plan, list(history))
                tracker.charge(tokens=action.tokens, cost_usd=action.cost_usd)
            except BudgetExceededError as exc:
                failures.append(make_failure_record(exc.kind, str(exc), step))
                status, stop_reason = "failure", StopReason.BUDGET
                break
            except Exception as exc:
                failures.append(
                    make_failure_record(FailureKind.MODEL_ERROR, str(exc), step)
                )
                status, stop_reason = "failure", StopReason.MODEL_ERROR
                break

            trace.record("act", step, action.to_dict())

            if action.kind == "finish":
                answer = action.answer
                status, stop_reason = "success", StopReason.FINISHED
                break
            if action.kind != "tool" or not action.tool_name:
                failures.append(
                    make_failure_record(
                        FailureKind.MODEL_ERROR,
                        f"invalid action kind: {action.kind!r}",
                        step,
                    )
                )
                status, stop_reason = "failure", StopReason.MODEL_ERROR
                break

            observation, fatal = self._execute(
                action, step, tracker, guardrails, failures, started
            )
            # Time spent inside the handler counts now, not at the
            # next loop top, so checkpoints and deadline slices on
            # a resumed run see the true elapsed time.
            tracker.usage.elapsed_seconds = max(
                tracker.usage.elapsed_seconds, self.time_fn() - started
            )
            trace.record("observe", step, observation.to_dict())
            history.append(HistoryEntry(step=step, action=action, observation=observation))

            if fatal is not None:
                status, stop_reason = "failure", fatal
                break

            if self.success_predicate is not None and self.success_predicate(
                list(history)
            ):
                status, stop_reason = "success", StopReason.SUCCESS_PREDICATE
                answer = answer or "success predicate satisfied"
                self._save_checkpoint(
                    checkpoint_path, task, plan, history, tracker, guardrails,
                    failures, trace,
                )
                break

            try:
                reflection = self.model.reflect(task, plan, list(history))
                tracker.charge(tokens=reflection.tokens, cost_usd=reflection.cost_usd)
            except BudgetExceededError as exc:
                failures.append(make_failure_record(exc.kind, str(exc), step))
                status, stop_reason = "failure", StopReason.BUDGET
                break
            except Exception as exc:
                failures.append(
                    make_failure_record(FailureKind.MODEL_ERROR, str(exc), step)
                )
                status, stop_reason = "failure", StopReason.MODEL_ERROR
                break
            trace.record("reflect", step, reflection.to_dict())

            self._save_checkpoint(
                checkpoint_path, task, plan, history, tracker, guardrails,
                failures, trace,
            )

            if reflection.should_stop:
                status, stop_reason = "stopped", StopReason.MODEL_STOPPED
                break
            try:
                guardrails.record_progress(reflection.made_progress)
            except GuardrailError as exc:
                failures.append(make_failure_record(exc.kind, str(exc), step))
                status, stop_reason = "failure", StopReason.GUARDRAIL
                break

        tracker.usage.elapsed_seconds = max(
            tracker.usage.elapsed_seconds, self.time_fn() - started
        )
        trace.record(
            "stop",
            tracker.usage.steps,
            {"status": status, "stop_reason": stop_reason.value, "answer": answer},
        )
        self._save_checkpoint(
            checkpoint_path, task, plan, history, tracker, guardrails, failures, trace
        )
        return RunResult(
            task=task,
            status=status,
            stop_reason=stop_reason.value,
            answer=answer,
            plan=plan,
            history=history,
            usage=tracker.usage,
            failures=failures,
            trace=trace,
        )

    # Fatal kinds a fallback success can rescue. Both say the
    # primary tool is not serving, which is what a chain exists
    # for. Loop detection and budget stops are never rescuable:
    # one means the model is repeating itself, the other means
    # there is nothing left to spend on a substitute.
    _RESCUABLE_FATAL_KINDS = frozenset(
        {FailureKind.RETRY_EXHAUSTED.value, FailureKind.CIRCUIT_OPEN.value}
    )

    def _execute(
        self,
        action: Action,
        step: int,
        tracker: BudgetTracker,
        guardrails: Guardrails,
        failures: list[FailureRecord],
        started: float,
    ) -> tuple[Observation, StopReason | None]:
        """Run one tool action, degrading through its fallback chain.

        The primary attempt runs first. When it fails with a kind
        the policy triggers on, or with a rescuable fatal (retry
        cap, blocked attempts on an open circuit), each fallback
        step is tried in order inside the same step, through the
        full execution path. The first success serves the step:
        the observation carries its output, ``served_by`` names
        the substitute, and ``fallback_attempts`` records every
        attempt. When no fallback succeeds, the observation
        reports the last attempt and summarises the chain, and a
        rescuable fatal from any attempt stops the run. A fatal
        that is not rescuable, loop detection or budget, stops
        the chain where it stands.
        """
        tool_name = action.tool_name or ""
        observation, fatal, fatal_kind = self._execute_once(
            tool_name, action.arguments, step, tracker, guardrails,
            failures, started,
        )
        chain = self.fallback_policy.chain_for(tool_name)
        if observation.ok or not chain:
            return observation, fatal
        if fatal is not None and fatal_kind not in self._RESCUABLE_FATAL_KINDS:
            return observation, fatal
        if fatal is None and not self.fallback_policy.triggers_on(
            observation.error_kind
        ):
            return observation, fatal

        attempts = [
            FallbackAttempt(
                tool_name=tool_name,
                ok=False,
                arguments=copy.deepcopy(action.arguments),
                error=observation.error,
                error_kind=observation.error_kind,
                deadline_seconds=observation.deadline_seconds,
            )
        ]
        pending_fatal = fatal
        last = observation
        for fallback_step in chain:
            arguments, missing = fallback_step.build_arguments(
                action.arguments
            )
            if missing is not None:
                message = (
                    f"fallback {fallback_step.tool_name} for "
                    f"{tool_name} maps argument from {missing!r}, "
                    "which the primary call did not carry"
                )
                failures.append(
                    make_failure_record(
                        FailureKind.VALIDATION_ERROR, message, step,
                        fallback_step.tool_name,
                    )
                )
                attempts.append(
                    FallbackAttempt(
                        tool_name=fallback_step.tool_name,
                        ok=False,
                        arguments=arguments,
                        error=message,
                        error_kind=FailureKind.VALIDATION_ERROR.value,
                    )
                )
                last = Observation(
                    fallback_step.tool_name, False, error=message,
                    error_kind=FailureKind.VALIDATION_ERROR.value,
                )
                continue
            attempt_obs, attempt_fatal, attempt_fatal_kind = (
                self._execute_once(
                    fallback_step.tool_name, arguments, step, tracker,
                    guardrails, failures, started,
                )
            )
            attempts.append(
                FallbackAttempt(
                    tool_name=fallback_step.tool_name,
                    ok=attempt_obs.ok,
                    arguments=copy.deepcopy(arguments),
                    error=attempt_obs.error,
                    error_kind=attempt_obs.error_kind,
                    deadline_seconds=attempt_obs.deadline_seconds,
                )
            )
            if attempt_obs.ok:
                attempt_obs.served_by = fallback_step.tool_name
                attempt_obs.fallback_attempts = attempts
                return attempt_obs, None
            last = attempt_obs
            if attempt_fatal is not None:
                if attempt_fatal_kind in self._RESCUABLE_FATAL_KINDS:
                    pending_fatal = pending_fatal or attempt_fatal
                    continue
                attempt_obs.fallback_attempts = attempts
                return attempt_obs, attempt_fatal
        summary = "; ".join(
            f"{attempt.tool_name} failed ({attempt.error_kind})"
            for attempt in attempts
        )
        last.error = f"fallback chain exhausted: {summary}. Last error: {last.error}"
        last.fallback_attempts = attempts
        return last, pending_fatal

    def _execute_once(
        self,
        tool_name: str,
        arguments: dict,
        step: int,
        tracker: BudgetTracker,
        guardrails: Guardrails,
        failures: list[FailureRecord],
        started: float,
    ) -> tuple[Observation, StopReason | None, str | None]:
        """Run one tool call. Returns (observation, fatal, fatal kind).

        Recoverable failures (unknown tool, allowlist, circuit denial,
        rate limit denial, deadline denial, validation, tool error,
        deadline overrun) become observations the model can react to.
        The deadline gate runs before the guardrails, so a call denied
        for time spends no rate limit token and feeds no loop counter,
        and circuit, rate limit, and deadline denials happen before
        the tool charge, so a blocked call costs a step and the model
        call but no tool tokens or cost, and the handler never runs.
        Guardrail and budget failures are fatal to the run, and the
        fatal kind tells the fallback orchestrator whether a
        substitute success may rescue the step.
        """
        try:
            spec = self.registry.get(tool_name)
        except Exception:
            spec = None

        granted = None
        if spec is not None:
            remaining_steps = self.budget.max_steps - tracker.usage.steps + 1
            try:
                granted = tracker.deadline_slice(
                    self.deadline_policy,
                    tool_name,
                    self.time_fn() - started,
                    remaining_steps=remaining_steps,
                )
            except DeadlineExceededError as exc:
                failures.append(
                    make_failure_record(exc.kind, str(exc), step, tool_name)
                )
                return (
                    Observation(
                        tool_name,
                        False,
                        error=str(exc),
                        error_kind=exc.kind.value,
                        deadline_seconds=exc.slice_seconds,
                    ),
                    None,
                    None,
                )
        slice_seconds = granted.seconds if granted is not None else None
        # Record the slice only when it carries information: a
        # configured policy, or a cooperative handler that received
        # it. Under the default policy the slice is just the wall
        # clock remainder, and recording it would make traces of
        # deterministic runs differ run to run.
        recorded_slice = slice_seconds
        if (
            spec is not None
            and not spec.accepts_deadline
            and self.deadline_policy == DeadlinePolicy()
        ):
            recorded_slice = None

        try:
            fingerprint = guardrails.check_before_action(tool_name, arguments)
        except GuardrailError as exc:
            failures.append(
                make_failure_record(exc.kind, str(exc), step, tool_name)
            )
            return (
                Observation(
                    tool_name, False, error=str(exc),
                    error_kind=exc.kind.value, deadline_seconds=recorded_slice,
                ),
                StopReason.GUARDRAIL,
                exc.kind.value,
            )
        except Exception as exc:  # allowlist, circuit, or rate denial
            kind = classify_exception(exc)
            failures.append(make_failure_record(kind, str(exc), step, tool_name))
            return (
                Observation(
                    tool_name, False, error=str(exc),
                    error_kind=kind.value, deadline_seconds=recorded_slice,
                ),
                None,
                None,
            )

        try:
            if spec is None:
                spec = self.registry.get(tool_name)
            tracker.charge(
                tokens=spec.tokens_per_call, cost_usd=spec.cost_usd_per_call
            )
        except BudgetExceededError as exc:
            failures.append(make_failure_record(exc.kind, str(exc), step, tool_name))
            return (
                Observation(
                    tool_name, False, error=str(exc),
                    error_kind=exc.kind.value, deadline_seconds=recorded_slice,
                ),
                StopReason.BUDGET,
                exc.kind.value,
            )
        except Exception as exc:  # unknown tool: recoverable
            kind = classify_exception(exc)
            failures.append(make_failure_record(kind, str(exc), step, tool_name))
            guardrails.record_action(
                fingerprint, ok=False, tool_name=tool_name,
                arguments=arguments, failure_kind=kind.value,
            )
            return (
                Observation(tool_name, False, error=str(exc), error_kind=kind.value),
                None,
                None,
            )

        call_started = self.time_fn()
        try:
            output = self.registry.call(
                tool_name, arguments, deadline_seconds=slice_seconds
            )
        except Exception as exc:
            kind = classify_exception(exc)
            failures.append(make_failure_record(kind, str(exc), step, tool_name))
            guardrails.record_action(
                fingerprint, ok=False, tool_name=tool_name,
                arguments=arguments, failure_kind=kind.value,
            )
            return self._failed_observation(
                tool_name, str(exc), kind, fingerprint, guardrails,
                failures, step, recorded_slice,
            )

        duration = self.time_fn() - call_started
        if slice_seconds is not None and duration > slice_seconds + 1e-9:
            # The handler cannot be preempted, so its side effects
            # stand, but the late output is discarded. Accepting it
            # would make the granted slice advisory. Cooperative
            # handlers read deadline_seconds and stop inside it.
            kind = FailureKind.DEADLINE_OVERRUN
            message = (
                f"deadline overrun for {tool_name}: handler took "
                f"{duration:.3f}s, slice was {slice_seconds:.3f}s, "
                "output discarded"
            )
            failures.append(make_failure_record(kind, message, step, tool_name))
            guardrails.record_action(
                fingerprint, ok=False, tool_name=tool_name,
                arguments=arguments, failure_kind=kind.value,
            )
            return self._failed_observation(
                tool_name, message, kind, fingerprint, guardrails,
                failures, step, recorded_slice,
            )

        guardrails.record_action(
            fingerprint, ok=True, tool_name=tool_name,
            arguments=arguments,
        )
        truncated = False
        if isinstance(output, str):
            output, truncated = guardrails.truncate_observation(output)
        else:
            # Keep outputs JSON-serializable for trace and checkpoint.
            try:
                json.dumps(output)
            except (TypeError, ValueError):
                output = str(output)
                output, truncated = guardrails.truncate_observation(output)
        return (
            Observation(
                tool_name, True, output=output, truncated=truncated,
                deadline_seconds=recorded_slice,
            ),
            None,
            None,
        )

    def _failed_observation(
        self, tool_name, message, kind, fingerprint, guardrails,
        failures, step, slice_seconds,
    ) -> tuple[Observation, StopReason | None, str | None]:
        """Observation for a handler failure, with the retry cap.

        The cap is enforced here, right after the failure that
        crosses it, so a model cannot burn extra steps first. A
        deadline overrun counts toward it like any handler failure:
        repeating a call that cannot fit its slice is a retry loop.
        """
        observation = Observation(
            tool_name, False, error=message, error_kind=kind.value,
            deadline_seconds=slice_seconds,
        )
        failed = guardrails.state.failed_action_counts.get(fingerprint, 0)
        if failed > guardrails.config.max_retries:
            cap_message = (
                f"retry cap exceeded for {tool_name}: {failed} failed attempts"
            )
            failures.append(
                make_failure_record(
                    FailureKind.RETRY_EXHAUSTED, cap_message, step, tool_name
                )
            )
            return (
                observation,
                StopReason.GUARDRAIL,
                FailureKind.RETRY_EXHAUSTED.value,
            )
        return observation, None, None

    def _save_checkpoint(
        self, path, task, plan, history, tracker, guardrails, failures, trace
    ) -> None:
        if path is None:
            return
        Checkpoint(
            task=task,
            plan=plan,
            history=list(history),
            usage=copy.deepcopy(tracker.usage),
            guardrail_state=copy.deepcopy(guardrails.state),
            failures=list(failures),
            trace=trace,
        ).save(path)
        trace.record("checkpoint", tracker.usage.steps, {"path": str(path)})

    def _finish(
        self, task, status, stop_reason, answer, plan, history, tracker,
        failures, trace, exc, kind=None,
    ) -> RunResult:
        failures.append(
            make_failure_record(kind or classify_exception(exc), str(exc), 0)
        )
        trace.record(
            "stop", 0, {"status": status, "stop_reason": stop_reason.value}
        )
        return RunResult(
            task=task,
            status=status,
            stop_reason=stop_reason.value,
            answer=answer,
            plan=plan,
            history=history,
            usage=tracker.usage,
            failures=failures,
            trace=trace,
        )
