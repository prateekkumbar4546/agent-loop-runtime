"""KV cache preemption recovery contracts for inference serving.

Admission planning decides how many sequences fit. It cannot
decide what happens when the running set outgrows the cache
anyway, because contexts grow one token per decode step and a
batch that fit at admission can stop fitting mid-generation.
Real servers answer by preempting a sequence: evict its
key-value state, let the rest keep decoding, and bring it back
later. Bringing it back is where the bill arrives, and there
are two ways to pay it. Recompute throws the state away and
rebuilds it by running prefill over the whole context again,
so the cost grows with context length at the prefill rate.
Swap copies the state to host memory on eviction and copies it
back on resume, so the cost grows with context length at the
transfer rate, plus whatever fixed cost a transfer carries.
Which one is cheaper flips at a break-even context length that
depends on the prefill rate, the bytes per token, and the link
bandwidth, and picking the wrong side of it is discovered
under load, one stall at a time.

The second failure is thrash. A resumed sequence that only
just fits is the first candidate for the next preemption, so
it can pay recovery, decode a few tokens, and be evicted
again. Each cycle looks cheap in isolation and the sequence
never finishes. The guard here is a resume rule: after a
caller-set number of preemptions, a sequence only resumes
when the cache has room for its full final context, prompt
plus every output token still to come, so it cannot be
evicted for growth it was always going to do.

This module is arithmetic, not serving. There is no model, no
GPU, and no network here. The caller supplies measured costs:
seconds per recomputed token, swap bandwidth in bytes per
second, key-value bytes per token, optional fixed costs per
recovery, and a flat decode step cost. The planner simulates
decode steps under a token capacity and reports preemptions,
recovery time, and completion per sequence.

The step model is explicit. Every running sequence decodes one
token per step and the step costs the caller rate regardless
of batch size, a caller approximation to measure at the batch
being planned. Context is prompt plus generated tokens. When
a step pushes total context past capacity, victims are chosen
lowest priority first, then latest arrival, then largest
context, then id, and preempted until the running set fits.
A preempted sequence keeps its generated tokens; only its
key-value state is gone. Recovery is charged when it resumes,
as one serial stall that blocks decoding, because that is how
a recompute or a copy-back presents to the streams waiting
behind it. Swap charges both directions, out and back, lumped
at resume. Initial prefill is not charged: admission cost
belongs to prefill scheduling, and this module prices what
preemption adds on top of it. A sequence whose final context
exceeds capacity is rejected up front, since no policy can
ever finish it and admitting it only manufactures thrash.

Three mechanisms do the work:

- Break-even. ``RecoveryCostModel.break_even_context_tokens``
  solves the two linear costs for the context length where
  the cheaper recovery flips, and returns ``None`` when one
  mode wins at every length, so "swap never pays on this
  link" is a stated answer rather than a huge number.
- Planning. ``PreemptionPlanner.plan`` runs one workload
  under ``recompute``, ``swap``, or ``cheapest`` (the cheaper
  mode per victim, priced at its context when evicted), with
  an optional anti-thrash resume guard, and reports makespan
  against an uncapacitated baseline run of the same workload,
  so slowdown is measured, not asserted.
- Recovery contracts. ``RecoveryContract`` states caller
  bounds on preemptions per sequence, total recovery seconds,
  and makespan slowdown against baseline. ``check`` names
  every sequence that broke a bound. A contract with no bounds
  is rejected, because a gate that cannot fail is decoration.
  ``choose_policy`` plans candidate policies, keeps those
  passing the contract when one is given, and picks the
  fastest makespan, preferring the earlier candidate on ties.
  When none pass it returns no policy at all, with every
  candidate scored.

Limits, stated plainly. Costs are linear and caller measured;
attention cost grows with context length, prefix cache hits
shorten a recompute, and real transfers can overlap decode,
none of which this module models. Victim choice is one stated
rule, not a claim about any particular server. Arrivals are a
fixed list, so queueing under sustained overload is out of
scope. Read the numbers as a comparison between recovery
policies under one stated model and as a deployment gate, not
as a prediction of a specific server.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

__all__ = [
    "PolicyChoice",
    "PreemptionPlan",
    "PreemptionPlanner",
    "PlannedSequence",
    "RecoveryChoice",
    "RecoveryContract",
    "RecoveryCostModel",
    "RecoveryReport",
    "RunningSequence",
]

_POLICIES = ("recompute", "swap", "cheapest")


def _check_int(name: str, value: int, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")


def _check_number(name: str, value: float, *, minimum: float,
                  exclusive_minimum: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if exclusive_minimum and value <= minimum:
        raise ValueError(f"{name} must be above {minimum}, got {value}")
    if not exclusive_minimum and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")


@dataclass(frozen=True)
class RunningSequence:
    """One sequence competing for key-value cache capacity."""

    sequence_id: str
    arrival_seconds: float
    prompt_tokens: int
    output_tokens: int
    priority: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.sequence_id, str) or not self.sequence_id:
            raise ValueError("sequence_id must be a non-empty string")
        _check_number("arrival_seconds", self.arrival_seconds, minimum=0.0)
        _check_int("prompt_tokens", self.prompt_tokens, minimum=1)
        _check_int("output_tokens", self.output_tokens, minimum=1)
        _check_int("priority", self.priority, minimum=-10**9)

    @property
    def final_context_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens


@dataclass(frozen=True)
class RecoveryChoice:
    """The cheaper recovery for one context length, with both prices."""

    mode: str
    context_tokens: int
    recompute_seconds: float
    swap_seconds: float

    @property
    def seconds(self) -> float:
        return (self.recompute_seconds if self.mode == "recompute"
                else self.swap_seconds)

    @property
    def saved_seconds(self) -> float:
        return abs(self.recompute_seconds - self.swap_seconds)

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "context_tokens": self.context_tokens,
            "recompute_seconds": self.recompute_seconds,
            "swap_seconds": self.swap_seconds,
            "seconds": self.seconds,
            "saved_seconds": self.saved_seconds,
        }


@dataclass(frozen=True)
class RecoveryCostModel:
    """Caller-measured recovery costs. Rates have no defaults."""

    recompute_seconds_per_token: float
    swap_bandwidth_bytes_per_second: float
    kv_bytes_per_token: float
    recompute_fixed_seconds: float = 0.0
    swap_fixed_seconds: float = 0.0

    def __post_init__(self) -> None:
        _check_number("recompute_seconds_per_token",
                      self.recompute_seconds_per_token,
                      minimum=0.0, exclusive_minimum=True)
        _check_number("swap_bandwidth_bytes_per_second",
                      self.swap_bandwidth_bytes_per_second,
                      minimum=0.0, exclusive_minimum=True)
        _check_number("kv_bytes_per_token", self.kv_bytes_per_token,
                      minimum=0.0, exclusive_minimum=True)
        _check_number("recompute_fixed_seconds",
                      self.recompute_fixed_seconds, minimum=0.0)
        _check_number("swap_fixed_seconds", self.swap_fixed_seconds,
                      minimum=0.0)

    @property
    def swap_seconds_per_token(self) -> float:
        """Round-trip transfer seconds per context token."""
        return 2.0 * self.kv_bytes_per_token / (
            self.swap_bandwidth_bytes_per_second)

    def recompute_seconds(self, context_tokens: int) -> float:
        _check_int("context_tokens", context_tokens, minimum=0)
        return (self.recompute_fixed_seconds
                + context_tokens * self.recompute_seconds_per_token)

    def swap_seconds(self, context_tokens: int) -> float:
        _check_int("context_tokens", context_tokens, minimum=0)
        return (self.swap_fixed_seconds
                + context_tokens * self.swap_seconds_per_token)

    def choose(self, context_tokens: int) -> RecoveryChoice:
        recompute = self.recompute_seconds(context_tokens)
        swap = self.swap_seconds(context_tokens)
        mode = "recompute" if recompute <= swap else "swap"
        return RecoveryChoice(mode, context_tokens, recompute, swap)

    def break_even_context_tokens(self) -> float | None:
        """Context length where the cheaper mode flips, if it does.

        Returns ``None`` when one mode is cheaper at every
        positive length, including when the two costs only
        meet at the origin.
        """
        slope_gap = (self.recompute_seconds_per_token
                     - self.swap_seconds_per_token)
        fixed_gap = (self.swap_fixed_seconds
                     - self.recompute_fixed_seconds)
        if slope_gap == 0.0:
            return None
        crossing = fixed_gap / slope_gap
        if crossing <= 0.0:
            return None
        return crossing


@dataclass(frozen=True)
class PlannedSequence:
    sequence_id: str
    completion_seconds: float
    preemptions: int
    recovery_seconds: float
    recovery_modes: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {
            "sequence_id": self.sequence_id,
            "completion_seconds": self.completion_seconds,
            "preemptions": self.preemptions,
            "recovery_seconds": self.recovery_seconds,
            "recovery_modes": list(self.recovery_modes),
        }


@dataclass(frozen=True)
class PreemptionPlan:
    policy: str
    thrash_guard_after: int | None
    sequences: tuple[PlannedSequence, ...]
    makespan_seconds: float
    baseline_makespan_seconds: float
    total_preemptions: int
    total_recovery_seconds: float
    thrash_preemptions: int

    @property
    def makespan_slowdown(self) -> float:
        if self.baseline_makespan_seconds <= 0.0:
            return 1.0
        return self.makespan_seconds / self.baseline_makespan_seconds

    @property
    def max_preemptions_per_sequence(self) -> int:
        return max((s.preemptions for s in self.sequences), default=0)

    def to_dict(self) -> dict:
        return {
            "policy": self.policy,
            "thrash_guard_after": self.thrash_guard_after,
            "sequences": [s.to_dict() for s in self.sequences],
            "makespan_seconds": self.makespan_seconds,
            "baseline_makespan_seconds": self.baseline_makespan_seconds,
            "makespan_slowdown": self.makespan_slowdown,
            "total_preemptions": self.total_preemptions,
            "total_recovery_seconds": self.total_recovery_seconds,
            "thrash_preemptions": self.thrash_preemptions,
            "max_preemptions_per_sequence":
                self.max_preemptions_per_sequence,
        }


@dataclass(frozen=True)
class RecoveryReport:
    passed: bool
    failures: tuple[str, ...]
    sequences_checked: int

    def to_dict(self) -> dict:
        return {
            "passed": self.passed,
            "failures": list(self.failures),
            "sequences_checked": self.sequences_checked,
        }


@dataclass(frozen=True)
class RecoveryContract:
    """Caller bounds on a preemption plan. At least one is required."""

    max_preemptions_per_sequence: int | None = None
    max_total_recovery_seconds: float | None = None
    max_makespan_slowdown: float | None = None

    def __post_init__(self) -> None:
        if (self.max_preemptions_per_sequence is None
                and self.max_total_recovery_seconds is None
                and self.max_makespan_slowdown is None):
            raise ValueError(
                "a recovery contract needs at least one bound; "
                "a gate that cannot fail is decoration")
        if self.max_preemptions_per_sequence is not None:
            _check_int("max_preemptions_per_sequence",
                       self.max_preemptions_per_sequence, minimum=0)
        if self.max_total_recovery_seconds is not None:
            _check_number("max_total_recovery_seconds",
                          self.max_total_recovery_seconds, minimum=0.0)
        if self.max_makespan_slowdown is not None:
            _check_number("max_makespan_slowdown",
                          self.max_makespan_slowdown,
                          minimum=0.0, exclusive_minimum=True)

    def check(self, plan: PreemptionPlan) -> RecoveryReport:
        failures: list[str] = []
        if self.max_preemptions_per_sequence is not None:
            for seq in plan.sequences:
                if seq.preemptions > self.max_preemptions_per_sequence:
                    failures.append(
                        f"{seq.sequence_id}: {seq.preemptions} "
                        f"preemptions above bound "
                        f"{self.max_preemptions_per_sequence}")
        if (self.max_total_recovery_seconds is not None
                and plan.total_recovery_seconds
                > self.max_total_recovery_seconds):
            failures.append(
                f"total recovery {plan.total_recovery_seconds:.4f}s "
                f"above bound {self.max_total_recovery_seconds:.4f}s")
        if (self.max_makespan_slowdown is not None
                and plan.makespan_slowdown > self.max_makespan_slowdown):
            failures.append(
                f"makespan slowdown {plan.makespan_slowdown:.3f}x "
                f"above bound {self.max_makespan_slowdown:.3f}x")
        return RecoveryReport(
            passed=not failures,
            failures=tuple(failures),
            sequences_checked=len(plan.sequences),
        )


@dataclass(frozen=True)
class PolicyChoice:
    policy: str | None
    plan: PreemptionPlan | None
    scored: tuple[tuple[str, float, bool | None], ...]

    def to_dict(self) -> dict:
        return {
            "policy": self.policy,
            "plan": self.plan.to_dict() if self.plan else None,
            "scored": [
                {"policy": p, "makespan_seconds": m, "passed": ok}
                for p, m, ok in self.scored
            ],
        }


@dataclass
class _State:
    request: RunningSequence
    generated: int = 0
    preemptions: int = 0
    recovery_seconds: float = 0.0
    recovery_modes: list[str] = field(default_factory=list)
    pending_recovery: float = 0.0
    pending_mode: str | None = None
    completion: float | None = None

    @property
    def context_tokens(self) -> int:
        return self.request.prompt_tokens + self.generated


class PreemptionPlanner:
    """Simulate decode under a KV token capacity with preemption."""

    def __init__(self, cost_model: RecoveryCostModel, *,
                 capacity_tokens: int,
                 decode_seconds_per_step: float) -> None:
        if not isinstance(cost_model, RecoveryCostModel):
            raise ValueError("cost_model must be a RecoveryCostModel")
        _check_int("capacity_tokens", capacity_tokens, minimum=1)
        _check_number("decode_seconds_per_step", decode_seconds_per_step,
                      minimum=0.0, exclusive_minimum=True)
        self.cost_model = cost_model
        self.capacity_tokens = capacity_tokens
        self.decode_seconds_per_step = float(decode_seconds_per_step)

    def plan(self, requests: list[RunningSequence], *,
             policy: str = "cheapest",
             thrash_guard_after: int | None = None) -> PreemptionPlan:
        if policy not in _POLICIES:
            raise ValueError(
                f"policy must be one of {_POLICIES}, got {policy!r}")
        if thrash_guard_after is not None:
            _check_int("thrash_guard_after", thrash_guard_after, minimum=1)
        states = self._validate(requests)
        baseline = self._simulate(
            [ _State(s.request) for s in states],
            policy=policy, thrash_guard_after=None,
            capacity=10**18)
        makespan = self._simulate(
            states, policy=policy,
            thrash_guard_after=thrash_guard_after,
            capacity=self.capacity_tokens)
        sequences = tuple(
            PlannedSequence(
                sequence_id=s.request.sequence_id,
                completion_seconds=float(s.completion),
                preemptions=s.preemptions,
                recovery_seconds=s.recovery_seconds,
                recovery_modes=tuple(s.recovery_modes),
            )
            for s in sorted(states, key=lambda s: s.request.sequence_id)
        )
        return PreemptionPlan(
            policy=policy,
            thrash_guard_after=thrash_guard_after,
            sequences=sequences,
            makespan_seconds=makespan,
            baseline_makespan_seconds=baseline,
            total_preemptions=sum(s.preemptions for s in states),
            total_recovery_seconds=sum(
                s.recovery_seconds for s in states),
            thrash_preemptions=sum(
                max(0, s.preemptions - 1) for s in states),
        )

    def choose_policy(self, requests: list[RunningSequence],
                      policies: list[str], *,
                      contract: RecoveryContract | None = None,
                      thrash_guard_after: int | None = None
                      ) -> PolicyChoice:
        if not policies:
            raise ValueError("policies must not be empty")
        if len(set(policies)) != len(policies):
            raise ValueError("policies must not contain duplicates")
        scored: list[tuple[str, float, bool | None]] = []
        best: tuple[str, PreemptionPlan] | None = None
        for policy in policies:
            plan = self.plan(requests, policy=policy,
                             thrash_guard_after=thrash_guard_after)
            passed = (contract.check(plan).passed
                      if contract is not None else None)
            scored.append((policy, plan.makespan_seconds, passed))
            if passed is False:
                continue
            if (best is None
                    or plan.makespan_seconds < best[1].makespan_seconds):
                best = (policy, plan)
        if best is None:
            return PolicyChoice(None, None, tuple(scored))
        return PolicyChoice(best[0], best[1], tuple(scored))

    def _validate(self, requests: list[RunningSequence]) -> list[_State]:
        if not requests:
            raise ValueError("requests must not be empty")
        seen: set[str] = set()
        states: list[_State] = []
        for request in requests:
            if not isinstance(request, RunningSequence):
                raise ValueError(
                    "requests must be RunningSequence values")
            if request.sequence_id in seen:
                raise ValueError(
                    f"duplicate sequence_id {request.sequence_id!r}")
            seen.add(request.sequence_id)
            if request.final_context_tokens > self.capacity_tokens:
                raise ValueError(
                    f"{request.sequence_id}: final context "
                    f"{request.final_context_tokens} tokens exceeds "
                    f"capacity {self.capacity_tokens}; no recovery "
                    f"policy can finish it")
            states.append(_State(request))
        return states

    def _recovery_price(self, state: _State,
                        policy: str) -> tuple[str, float]:
        context = state.context_tokens
        if policy == "recompute":
            return "recompute", self.cost_model.recompute_seconds(context)
        if policy == "swap":
            return "swap", self.cost_model.swap_seconds(context)
        choice = self.cost_model.choose(context)
        return choice.mode, choice.seconds

    def _simulate(self, states: list[_State], *, policy: str,
                  thrash_guard_after: int | None,
                  capacity: int) -> float:
        clock = 0.0
        running: list[_State] = []
        waiting = sorted(
            states,
            key=lambda s: (s.request.arrival_seconds,
                           s.request.sequence_id))
        unfinished = len(states)
        while unfinished:
            # Admit or resume whatever has arrived and fits, in
            # priority order. Guarded sequences need room for
            # their full final context, not just current context.
            arrived = [s for s in waiting
                       if s.request.arrival_seconds <= clock]
            arrived.sort(key=lambda s: (-s.request.priority,
                                        s.request.arrival_seconds,
                                        s.request.sequence_id))
            used = sum(s.context_tokens for s in running)
            for state in arrived:
                guarded = (thrash_guard_after is not None
                           and state.preemptions >= thrash_guard_after)
                need = (state.request.final_context_tokens if guarded
                        else state.context_tokens)
                if used + need <= capacity:
                    waiting.remove(state)
                    running.append(state)
                    used += state.context_tokens
                    if state.pending_mode is not None:
                        clock += state.pending_recovery
                        state.recovery_seconds += state.pending_recovery
                        state.recovery_modes.append(state.pending_mode)
                        state.pending_recovery = 0.0
                        state.pending_mode = None
            if not running:
                future = [s.request.arrival_seconds for s in waiting]
                if not future:
                    raise RuntimeError(
                        "no running or waiting sequences but work "
                        "remains; this is a planner bug")
                clock = max(clock, min(future))
                continue
            clock += self.decode_seconds_per_step
            for state in running:
                state.generated += 1
            still_running: list[_State] = []
            for state in running:
                if state.generated >= state.request.output_tokens:
                    state.completion = clock
                    unfinished -= 1
                else:
                    still_running.append(state)
            running = still_running
            # Preempt until the running set fits again.
            while (len(running) > 1
                   and sum(s.context_tokens for s in running)
                   > capacity):
                victim = min(
                    running,
                    key=lambda s: (s.request.priority,
                                   -s.request.arrival_seconds,
                                   -s.context_tokens,
                                   s.request.sequence_id))
                running.remove(victim)
                victim.preemptions += 1
                mode, seconds = self._recovery_price(victim, policy)
                victim.pending_mode = mode
                victim.pending_recovery = seconds
                waiting.append(victim)
        return clock
