"""Chunked prefill scheduling and latency contracts for inference.

A serving step does two kinds of work with opposite shapes.
Prefill processes a whole prompt at once and is compute heavy.
Decode advances every running sequence by one token and is
latency sensitive: a user watching a stream feels the gap
between tokens, not the average throughput. Put one long prompt
into a step beside running decodes and that step runs long, so
every streaming sequence stalls for the length of the prefill.
Chunked prefill caps the tokens in one step, reserves room for
the decode tokens first, and spends what is left of the budget
on a slice of the next prompt. The stall shrinks. The price is
that the long prompt takes more steps to land, so its time to
first token grows, and each extra chunk pays whatever fixed
cost a step carries. Whether a given token budget is a win, a
wash, or a loss depends on prompt lengths, batch size, and
measured step costs, and it is decidable before deployment.

This module is arithmetic, not serving. There is no model, no
GPU, and no network here. The caller supplies measured costs:
seconds per prefill token, seconds per decoding sequence per
step, and optional fixed step and per-chunk overheads. The
planner simulates steps under two policies and reports time to
first token, inter-token gaps, makespan, and throughput for
each request and for the batch.

The step model is explicit. One step costs

    step_overhead
    + prefill_tokens * prefill_seconds_per_token
    + decode_sequences * decode_seconds_per_sequence
    + chunk_overhead, when the step carries any prefill

Decode cost is linear in the number of decoding sequences,
which is a caller approximation: real decode steps are closer
to flat while memory bound and rise once compute bound, so the
per-sequence rate should be measured at the batch size being
planned. Tokens land at the end of the step that produced
them. Completing prefill emits the first output token, so a
request with one output token finishes in its prefill step.

Two policies share one admission rule. At most
``max_running_sequences`` sequences occupy the server at once,
counting a sequence whose prefill is part done, because its
key-value state already exists. Waiting requests start prefill
in priority order, larger priority first, then arrival, then
id. A started prefill is never preempted by a later arrival,
however urgent: abandoning part-built state to start another
prompt is how both end up late. One prompt prefills at a time.

- ``chunked``: every running sequence decodes in every step,
  those decode tokens count against ``token_budget_per_step``,
  and the remainder of the budget is spent on the next chunk
  of the waiting prompt. When the decode batch alone fills
  the budget, no prefill progress happens that step. The plan
  counts those starved steps rather than hiding them, because
  a budget below the decode batch size is a configuration
  error this module exists to catch: the waiting request only
  starts once running sequences finish.
- ``unchunked``: the same step decodes every running sequence
  and prefills one whole waiting prompt beside them, with no
  token budget. Time to first token is as good as it gets and
  the inter-token gap for everyone else is as bad as it gets.
  This is the honest baseline, a hybrid batch without a cap,
  not a strawman that idles the decoders.

Three mechanisms do the work:

- Planning. ``ChunkedPrefillPlanner.plan`` returns a
  ``SchedulePlan`` with per-request time to first token,
  largest and mean inter-token gap, completion time, and
  chunk count, plus batch makespan, throughput, starved
  steps, and the longest single step, so the stall is visible
  as a number rather than an anecdote.
- Latency contracts. ``LatencyContract`` states caller bounds
  on time to first token, inter-token gap, and throughput.
  ``check`` scores a plan clause by clause and names every
  request that broke a bound, with the measured value beside
  it. A contract with no bounds is rejected, because a gate
  that cannot fail is decoration.
- Token budget choice. ``choose_token_budget`` plans a list of
  candidate budgets, keeps the ones whose plan passes the
  contract when one is given, and picks the fastest makespan
  among them, preferring the smaller budget on ties because it
  leaves more headroom against a longer prompt than the plan
  assumed. When no candidate passes, it returns no budget at
  all, with every candidate scored, so "no budget meets this
  contract" is a first-class answer instead of the least bad
  violation shipped quietly.

Limits, stated plainly. Costs are linear and caller measured;
attention cost grows with context length, prefix cache hits
shorten effective prompts, and speculative decoding changes
tokens per step, none of which this module models. Arrivals
are a fixed list, so queueing under sustained overload is out
of scope: if work arrives faster than it drains, every policy
here eventually misses every bound. Read the numbers as a
comparison between budgets under one stated model and as a
deployment gate, not as a prediction of a specific server.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "ChunkedPrefillPlanner",
    "LatencyContract",
    "LatencyReport",
    "SchedulePlan",
    "ScheduledRequest",
    "ServeRequest",
    "StepCostModel",
    "TokenBudgetChoice",
]

_POLICIES = ("chunked", "unchunked")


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
class ServeRequest:
    """One request to schedule.

    ``arrival_seconds`` is on the caller's clock; only
    differences matter. ``output_tokens`` counts the first
    token, which prefill itself produces. Larger ``priority``
    starts prefill earlier among waiting requests; it never
    preempts a prefill already started.
    """

    id: str
    arrival_seconds: float
    prompt_tokens: int
    output_tokens: int
    priority: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError(f"id must be a non-empty string, got {self.id!r}")
        _check_number("arrival_seconds", self.arrival_seconds, minimum=0.0)
        _check_int("prompt_tokens", self.prompt_tokens, minimum=1)
        _check_int("output_tokens", self.output_tokens, minimum=1)
        if isinstance(self.priority, bool) or not isinstance(self.priority, int):
            raise ValueError(f"priority must be an int, got {self.priority!r}")


@dataclass(frozen=True)
class StepCostModel:
    """Measured step costs, in seconds.

    ``prefill_seconds_per_token`` and
    ``decode_seconds_per_sequence`` are required with no
    defaults, because a guessed rate is how a stall ships
    dressed as a schedule. Measure the decode rate at the
    batch size being planned. ``step_overhead_seconds`` is
    paid by every step and ``chunk_overhead_seconds`` by every
    step that carries prefill, which is what makes very small
    token budgets expensive: the prompt lands in many pieces
    and each piece pays.
    """

    prefill_seconds_per_token: float
    decode_seconds_per_sequence: float
    step_overhead_seconds: float = 0.0
    chunk_overhead_seconds: float = 0.0

    def __post_init__(self) -> None:
        _check_number("prefill_seconds_per_token",
                      self.prefill_seconds_per_token,
                      minimum=0.0, exclusive_minimum=True)
        _check_number("decode_seconds_per_sequence",
                      self.decode_seconds_per_sequence,
                      minimum=0.0, exclusive_minimum=True)
        _check_number("step_overhead_seconds",
                      self.step_overhead_seconds, minimum=0.0)
        _check_number("chunk_overhead_seconds",
                      self.chunk_overhead_seconds, minimum=0.0)

    def step_seconds(self, prefill_tokens: int,
                     decode_sequences: int) -> float:
        """Cost of one step under the stated linear model."""
        _check_int("prefill_tokens", prefill_tokens, minimum=0)
        _check_int("decode_sequences", decode_sequences, minimum=0)
        seconds = (
            self.step_overhead_seconds
            + prefill_tokens * self.prefill_seconds_per_token
            + decode_sequences * self.decode_seconds_per_sequence
        )
        if prefill_tokens:
            seconds += self.chunk_overhead_seconds
        return seconds


@dataclass(frozen=True)
class ScheduledRequest:
    """What the plan did to one request, all times in seconds."""

    id: str
    arrival_seconds: float
    first_token_seconds: float
    completion_seconds: float
    time_to_first_token_seconds: float
    max_inter_token_seconds: float | None
    mean_inter_token_seconds: float | None
    prefill_chunks: int
    prompt_tokens: int
    output_tokens: int

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "arrival_seconds": self.arrival_seconds,
            "first_token_seconds": self.first_token_seconds,
            "completion_seconds": self.completion_seconds,
            "time_to_first_token_seconds":
                self.time_to_first_token_seconds,
            "max_inter_token_seconds": self.max_inter_token_seconds,
            "mean_inter_token_seconds": self.mean_inter_token_seconds,
            "prefill_chunks": self.prefill_chunks,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
        }


@dataclass(frozen=True)
class SchedulePlan:
    """A whole batch under one policy and token budget."""

    policy: str
    token_budget_per_step: int | None
    requests: tuple[ScheduledRequest, ...]
    steps: int
    makespan_seconds: float
    idle_seconds: float
    starved_steps: int
    longest_step_seconds: float
    output_tokens_per_second: float

    @property
    def mean_time_to_first_token_seconds(self) -> float:
        return (sum(r.time_to_first_token_seconds for r in self.requests)
                / len(self.requests))

    @property
    def max_time_to_first_token_seconds(self) -> float:
        return max(r.time_to_first_token_seconds for r in self.requests)

    @property
    def max_inter_token_seconds(self) -> float | None:
        gaps = [r.max_inter_token_seconds for r in self.requests
                if r.max_inter_token_seconds is not None]
        return max(gaps) if gaps else None

    def to_dict(self) -> dict:
        return {
            "policy": self.policy,
            "token_budget_per_step": self.token_budget_per_step,
            "requests": [r.to_dict() for r in self.requests],
            "steps": self.steps,
            "makespan_seconds": self.makespan_seconds,
            "idle_seconds": self.idle_seconds,
            "starved_steps": self.starved_steps,
            "longest_step_seconds": self.longest_step_seconds,
            "output_tokens_per_second": self.output_tokens_per_second,
            "mean_time_to_first_token_seconds":
                self.mean_time_to_first_token_seconds,
            "max_time_to_first_token_seconds":
                self.max_time_to_first_token_seconds,
            "max_inter_token_seconds": self.max_inter_token_seconds,
        }


@dataclass(frozen=True)
class LatencyReport:
    """A plan scored against a contract, clause by clause."""

    passed: bool
    failures: tuple[str, ...]
    requests_checked: int
    gap_samples: int


@dataclass(frozen=True)
class LatencyContract:
    """Caller bounds a schedule must meet.

    At least one bound is required. The inter-token bound is
    checked only for requests with two or more output tokens,
    since a single-token reply has no gap to break; the
    report counts how many requests actually carried a gap,
    so a pass over zero samples is visible as such.
    """

    max_time_to_first_token_seconds: float | None = None
    max_inter_token_seconds: float | None = None
    min_output_tokens_per_second: float | None = None

    def __post_init__(self) -> None:
        bounds = (
            self.max_time_to_first_token_seconds,
            self.max_inter_token_seconds,
            self.min_output_tokens_per_second,
        )
        if all(bound is None for bound in bounds):
            raise ValueError(
                "a latency contract needs at least one bound; "
                "a gate that cannot fail is decoration")
        for name, bound in zip(
                ("max_time_to_first_token_seconds",
                 "max_inter_token_seconds",
                 "min_output_tokens_per_second"), bounds):
            if bound is not None:
                _check_number(name, bound, minimum=0.0,
                              exclusive_minimum=True)

    def check(self, plan: SchedulePlan) -> LatencyReport:
        failures: list[str] = []
        gap_samples = 0
        for request in plan.requests:
            if (self.max_time_to_first_token_seconds is not None
                    and request.time_to_first_token_seconds
                    > self.max_time_to_first_token_seconds):
                failures.append(
                    f"{request.id}: time to first token "
                    f"{request.time_to_first_token_seconds:.4f}s "
                    f"above bound "
                    f"{self.max_time_to_first_token_seconds:.4f}s")
            if request.max_inter_token_seconds is not None:
                gap_samples += 1
                if (self.max_inter_token_seconds is not None
                        and request.max_inter_token_seconds
                        > self.max_inter_token_seconds):
                    failures.append(
                        f"{request.id}: max inter-token gap "
                        f"{request.max_inter_token_seconds:.4f}s "
                        f"above bound "
                        f"{self.max_inter_token_seconds:.4f}s")
        if (self.min_output_tokens_per_second is not None
                and plan.output_tokens_per_second
                < self.min_output_tokens_per_second):
            failures.append(
                f"batch: throughput "
                f"{plan.output_tokens_per_second:.2f} output "
                f"tokens/s below bound "
                f"{self.min_output_tokens_per_second:.2f}")
        return LatencyReport(
            passed=not failures,
            failures=tuple(failures),
            requests_checked=len(plan.requests),
            gap_samples=gap_samples,
        )


@dataclass(frozen=True)
class TokenBudgetChoice:
    """The best budget found, or none, with every candidate scored.

    ``scored`` holds one ``(budget, makespan_seconds, passed)``
    per candidate, where ``passed`` is True when no contract
    was given. ``token_budget_per_step`` and ``plan`` are None
    when a contract was given and no candidate met it.
    """

    token_budget_per_step: int | None
    plan: SchedulePlan | None
    scored: tuple[tuple[int, float, bool], ...]


@dataclass
class _State:
    request: ServeRequest
    prefill_remaining: int
    output_remaining: int
    chunks: int = 0
    first_token_seconds: float | None = None
    last_token_seconds: float | None = None
    completion_seconds: float | None = None
    gap_sum: float = 0.0
    gap_count: int = 0
    gap_max: float | None = None

    def emit(self, when: float) -> None:
        if self.first_token_seconds is None:
            self.first_token_seconds = when
        if self.last_token_seconds is not None:
            gap = when - self.last_token_seconds
            self.gap_sum += gap
            self.gap_count += 1
            self.gap_max = gap if self.gap_max is None else max(
                self.gap_max, gap)
        self.last_token_seconds = when
        self.output_remaining -= 1
        if self.output_remaining == 0:
            self.completion_seconds = when


class ChunkedPrefillPlanner:
    """Simulate prefill and decode sharing one server, step by step.

    ``max_running_sequences`` is the admission cap, counting a
    part-prefilled sequence. It is where a key-value capacity
    limit enters this module: size it from capacity planning,
    then ask here what schedule that cap produces.
    """

    def __init__(self, cost_model: StepCostModel,
                 max_running_sequences: int) -> None:
        if not isinstance(cost_model, StepCostModel):
            raise ValueError(
                f"cost_model must be a StepCostModel, got {cost_model!r}")
        _check_int("max_running_sequences", max_running_sequences,
                   minimum=1)
        self.cost_model = cost_model
        self.max_running_sequences = max_running_sequences

    def plan(self, requests, policy: str = "chunked",
             token_budget_per_step: int | None = None,
             max_steps: int = 1_000_000) -> SchedulePlan:
        """Plan ``requests`` under ``policy``.

        ``chunked`` requires ``token_budget_per_step``.
        ``unchunked`` refuses one, so a budget that would be
        silently ignored is a stated error instead.
        """
        if policy not in _POLICIES:
            raise ValueError(
                f"policy must be one of {_POLICIES}, got {policy!r}")
        if policy == "chunked":
            if token_budget_per_step is None:
                raise ValueError(
                    "chunked planning requires token_budget_per_step")
            _check_int("token_budget_per_step", token_budget_per_step,
                       minimum=1)
        elif token_budget_per_step is not None:
            raise ValueError(
                "unchunked planning takes no token budget; "
                "pass policy='chunked' to cap the step")
        _check_int("max_steps", max_steps, minimum=1)
        states = self._states(requests)
        return self._simulate(states, policy, token_budget_per_step,
                              max_steps)

    def choose_token_budget(self, requests, budgets,
                            contract: LatencyContract | None = None,
                            max_steps: int = 1_000_000
                            ) -> TokenBudgetChoice:
        """Pick the fastest candidate budget that meets ``contract``.

        Ties prefer the smaller budget. With no contract the
        fastest budget wins outright, which is usually the
        largest, and that is exactly why the contract exists:
        makespan alone never chooses to protect a stream.
        """
        budgets = list(budgets)
        if not budgets:
            raise ValueError("budgets must name at least one candidate")
        if len(set(budgets)) != len(budgets):
            raise ValueError(f"budgets must be distinct, got {budgets!r}")
        for budget in budgets:
            _check_int("token_budget_per_step", budget, minimum=1)
        if contract is not None and not isinstance(
                contract, LatencyContract):
            raise ValueError(
                f"contract must be a LatencyContract, got {contract!r}")
        scored: list[tuple[int, float, bool]] = []
        best: tuple[float, int, SchedulePlan] | None = None
        for budget in budgets:
            plan = self.plan(requests, policy="chunked",
                             token_budget_per_step=budget,
                             max_steps=max_steps)
            passed = contract.check(plan).passed if contract else True
            scored.append((budget, plan.makespan_seconds, passed))
            if passed and (best is None
                           or (plan.makespan_seconds, budget)
                           < (best[0], best[1])):
                best = (plan.makespan_seconds, budget, plan)
        if best is None:
            return TokenBudgetChoice(
                token_budget_per_step=None, plan=None,
                scored=tuple(scored))
        return TokenBudgetChoice(
            token_budget_per_step=best[1], plan=best[2],
            scored=tuple(scored))

    @staticmethod
    def _states(requests) -> list[_State]:
        requests = list(requests)
        if not requests:
            raise ValueError(
                "requests must name at least one request; "
                "an empty batch is no evidence about a schedule")
        seen: set[str] = set()
        for request in requests:
            if not isinstance(request, ServeRequest):
                raise ValueError(
                    f"requests must be ServeRequest values, "
                    f"got {request!r}")
            if request.id in seen:
                raise ValueError(f"duplicate request id {request.id!r}")
            seen.add(request.id)
        return [
            _State(request=request,
                   prefill_remaining=request.prompt_tokens,
                   output_remaining=request.output_tokens)
            for request in requests
        ]

    def _simulate(self, states: list[_State], policy: str,
                  token_budget: int | None,
                  max_steps: int) -> SchedulePlan:
        pending = sorted(
            states,
            key=lambda s: (s.request.arrival_seconds, s.request.id))
        waiting: list[_State] = []
        running: list[_State] = []
        prefilling: _State | None = None
        first_arrival = pending[0].request.arrival_seconds
        now = first_arrival
        idle = 0.0
        steps = 0
        starved = 0
        longest_step = 0.0

        while pending or waiting or running or prefilling is not None:
            while pending and pending[0].request.arrival_seconds <= now:
                waiting.append(pending.pop(0))
            if not waiting and not running and prefilling is None:
                # Nothing can run until the next arrival.
                idle += pending[0].request.arrival_seconds - now
                now = pending[0].request.arrival_seconds
                continue
            if steps >= max_steps:
                raise RuntimeError(
                    f"schedule did not finish within {max_steps} steps; "
                    "raise max_steps or shorten the workload")

            if prefilling is None and waiting and (
                    len(running) < self.max_running_sequences):
                waiting.sort(key=lambda s: (
                    -s.request.priority,
                    s.request.arrival_seconds,
                    s.request.id))
                prefilling = waiting.pop(0)

            decode = list(running)
            chunk = 0
            if prefilling is not None:
                if policy == "unchunked":
                    chunk = prefilling.prefill_remaining
                else:
                    room = token_budget - len(decode)
                    if room <= 0:
                        starved += 1
                    else:
                        chunk = min(prefilling.prefill_remaining, room)
            if not decode and chunk == 0:
                # Only reachable when admission is blocked with
                # nobody running, which the cap cannot cause, or
                # a zero budget, which validation refuses. Fail
                # loudly rather than spin if that ever changes.
                raise RuntimeError(
                    "schedule made no progress in a step with work "
                    "waiting; this is a planner bug, not a policy")

            duration = self.cost_model.step_seconds(chunk, len(decode))
            longest_step = max(longest_step, duration)
            now += duration
            steps += 1

            for state in decode:
                state.emit(now)
            running = [s for s in running
                       if s.completion_seconds is None]

            if chunk:
                prefilling.prefill_remaining -= chunk
                prefilling.chunks += 1
                if prefilling.prefill_remaining == 0:
                    prefilling.emit(now)
                    if prefilling.completion_seconds is None:
                        running.append(prefilling)
                    prefilling = None

        scheduled = tuple(
            ScheduledRequest(
                id=state.request.id,
                arrival_seconds=state.request.arrival_seconds,
                first_token_seconds=state.first_token_seconds,
                completion_seconds=state.completion_seconds,
                time_to_first_token_seconds=(
                    state.first_token_seconds
                    - state.request.arrival_seconds),
                max_inter_token_seconds=state.gap_max,
                mean_inter_token_seconds=(
                    state.gap_sum / state.gap_count
                    if state.gap_count else None),
                prefill_chunks=state.chunks,
                prompt_tokens=state.request.prompt_tokens,
                output_tokens=state.request.output_tokens,
            )
            for state in sorted(
                states,
                key=lambda s: (s.request.arrival_seconds, s.request.id))
        )
        last_completion = max(s.completion_seconds for s in scheduled)
        makespan = last_completion - first_arrival
        total_output = sum(s.output_tokens for s in scheduled)
        return SchedulePlan(
            policy=policy,
            token_budget_per_step=token_budget,
            requests=scheduled,
            steps=steps,
            makespan_seconds=makespan,
            idle_seconds=idle,
            starved_steps=starved,
            longest_step_seconds=longest_step,
            output_tokens_per_second=(
                total_output / makespan if makespan > 0 else 0.0),
        )
