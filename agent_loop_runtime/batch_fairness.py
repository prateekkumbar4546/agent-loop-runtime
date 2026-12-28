"""Continuous batching admission fairness contracts.

Capacity planning says how many sequences fit. It does not say
which waiting sequence gets the next free slot, and that choice
is where starvation hides. Shortest-first admission keeps mean
latency low while one long request is passed by every short
request that arrives after it. Strict priority admission does
the same to a low tier under a steady stream of higher tiers.
Both look healthy in a throughput dashboard, because the batch
stays full either way. The waiting request is the only place
the failure shows up.

This module audits admission policies against that failure
before deployment. It is accounting, not serving: no model, no
GPU, and no network. The caller describes each request with an
arrival step, an output length in tokens, a tenant, and a
priority tier where higher is more urgent. The planner runs a
stated continuous batching model: a fixed number of sequence
slots, one token per running sequence per step, a finished
sequence freeing its slot at the step it completes, and waiting
requests admitted whenever a slot is free, in the order the
policy picks. Every request eventually runs; the question the
plan answers is how long each one waited and how many later
arrivals were admitted ahead of it.

Four policies share one simulation:

- ``fcfs`` admits in arrival order. Nobody is overtaken, and a
  long request admitted early holds its slot while short
  requests queue behind the full batch, so mean slowdown is
  where this policy pays.
- ``shortest`` admits the waiting request with the fewest
  output tokens first. Mean slowdown drops, and a long request
  under a steady stream of short ones waits until the stream
  ends. Its overtake count names the starvation directly.
- ``priority`` admits the highest tier first, arrival order
  inside a tier. A low tier under a sustained higher tier
  stream waits the same way, and the plan charges the wait to
  the tier that paid it.
- ``aging`` adds one effective priority point per
  ``aging_interval_steps`` spent waiting. A request that has
  waited longer than the tier gap times the interval outranks
  any request that arrives after that point, so fresh arrivals
  stop passing it. ``promotion_bound_steps`` states that bound
  for the workload: after it, only requests already waiting or
  running can still be ahead. The honest cost is that a stale
  low tier request can be admitted ahead of a fresh urgent
  one, and the per-priority wait table shows that too.

Model of the batch, stated plainly:

- Slots are the only resource. Key-value memory, prompt
  length, and prefill cost are not modelled, so a plan can be
  fair in slots and still infeasible in memory. Pair it with
  capacity planning, do not replace it.
- Decode cost is flat. One token per sequence per step
  regardless of batch size, so step counts compare admission
  orders, not wall clock latency on real hardware.
- Output length is known up front. A real scheduler estimates
  it, and shortest-first with bad estimates starves whoever
  the estimator keeps calling long.
- An overtake is a later arrival admitted at an earlier step.
  Requests admitted at the same step do not overtake each
  other. Overtake counting is quadratic in request count,
  which is fine for audit-sized workloads and stated here so
  nobody feeds it a production trace unchunked.
- Fairness across tenants is the Jain index over per-tenant
  mean slowdown, where slowdown is time in system divided by
  output tokens. The index measures equality of slowdown, not
  its level: tenants can be equally badly served and score
  1.0, which is why the contract also bounds wait directly.

``BatchFairnessContract`` bounds maximum wait, maximum
overtakes, minimum Jain index, and mean slowdown, and names
every bound that broke. ``choose_policy`` keeps candidates
passing the contract and picks the lowest mean slowdown,
returning no policy at all when none pass, with every
candidate scored. No policy here enforces a per-tenant quota;
when one tenant floods the queue, the contract refusing every
candidate is the correct answer, not a tuning problem.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

__all__ = [
    "BatchFairnessContract",
    "BatchFairnessPlan",
    "BatchFairnessPlanner",
    "BatchRequest",
    "FairnessPolicyChoice",
    "FairnessReport",
    "PlannedBatchRequest",
]

POLICIES = ("fcfs", "shortest", "priority", "aging")


def _check_number(name: str, value, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if not positive and value < 0:
        raise ValueError(f"{name} must not be negative")


def _check_int(name: str, value, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if not positive and value < 0:
        raise ValueError(f"{name} must not be negative")


def _check_name(name: str, value) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")


@dataclass(frozen=True)
class BatchRequest:
    """One request arriving at the continuous batch.

    ``arrival_step`` and ``output_tokens`` are in decode steps:
    a running sequence produces one token per step, so output
    tokens are also the steps it holds a slot. ``priority`` is
    a tier where higher is more urgent; tiers are caller
    labels, and only their gaps matter to the aging bound.
    """

    request_id: str
    tenant: str
    arrival_step: int
    output_tokens: int
    priority: int = 0

    def __post_init__(self) -> None:
        _check_name("request_id", self.request_id)
        _check_name("tenant", self.tenant)
        _check_int("arrival_step", self.arrival_step)
        _check_int("output_tokens", self.output_tokens, positive=True)
        if isinstance(self.priority, bool) or not isinstance(
                self.priority, int):
            raise ValueError("priority must be an integer")


@dataclass(frozen=True)
class PlannedBatchRequest:
    request_id: str
    tenant: str
    priority: int
    arrival_step: int
    admission_step: int
    completion_step: int
    wait_steps: int
    output_tokens: int
    slowdown: float
    overtakes: int

    def to_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "tenant": self.tenant,
            "priority": self.priority,
            "arrival_step": self.arrival_step,
            "admission_step": self.admission_step,
            "completion_step": self.completion_step,
            "wait_steps": self.wait_steps,
            "output_tokens": self.output_tokens,
            "slowdown": self.slowdown,
            "overtakes": self.overtakes,
        }


@dataclass(frozen=True)
class BatchFairnessPlan:
    policy: str
    requests: tuple[PlannedBatchRequest, ...]
    makespan_steps: int
    mean_wait_steps: float
    max_wait_steps: int
    p95_wait_steps: int
    mean_slowdown: float
    max_slowdown: float
    max_overtakes: int
    total_overtakes: int
    jain_index: float
    promotion_bound_steps: float | None = None
    mean_wait_by_tenant: dict = field(default_factory=dict)
    mean_wait_by_priority: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "policy": self.policy,
            "requests": [r.to_dict() for r in self.requests],
            "makespan_steps": self.makespan_steps,
            "mean_wait_steps": self.mean_wait_steps,
            "max_wait_steps": self.max_wait_steps,
            "p95_wait_steps": self.p95_wait_steps,
            "mean_slowdown": self.mean_slowdown,
            "max_slowdown": self.max_slowdown,
            "max_overtakes": self.max_overtakes,
            "total_overtakes": self.total_overtakes,
            "jain_index": self.jain_index,
            "promotion_bound_steps": self.promotion_bound_steps,
            "mean_wait_by_tenant": dict(self.mean_wait_by_tenant),
            "mean_wait_by_priority": {
                str(k): v
                for k, v in self.mean_wait_by_priority.items()},
        }


@dataclass(frozen=True)
class FairnessReport:
    passed: bool
    violations: tuple[str, ...]

    def to_dict(self) -> dict:
        return {"passed": self.passed,
                "violations": list(self.violations)}


@dataclass(frozen=True)
class BatchFairnessContract:
    """Caller bounds an admission policy must meet to ship."""

    max_wait_steps: int | None = None
    max_overtakes: int | None = None
    min_jain_index: float | None = None
    max_mean_slowdown: float | None = None

    def __post_init__(self) -> None:
        if (self.max_wait_steps is None
                and self.max_overtakes is None
                and self.min_jain_index is None
                and self.max_mean_slowdown is None):
            raise ValueError(
                "contract needs at least one bound; a gate that "
                "cannot fail is decoration")
        if self.max_wait_steps is not None:
            _check_int("max_wait_steps", self.max_wait_steps)
        if self.max_overtakes is not None:
            _check_int("max_overtakes", self.max_overtakes)
        if self.min_jain_index is not None:
            _check_number("min_jain_index", self.min_jain_index)
            if self.min_jain_index > 1.0:
                raise ValueError("min_jain_index must be at most 1")
        if self.max_mean_slowdown is not None:
            _check_number(
                "max_mean_slowdown", self.max_mean_slowdown)
            if self.max_mean_slowdown < 1.0:
                raise ValueError(
                    "max_mean_slowdown must be at least 1; "
                    "slowdown cannot go below 1")

    def check(self, plan: BatchFairnessPlan) -> FairnessReport:
        violations = []
        if (self.max_wait_steps is not None
                and plan.max_wait_steps > self.max_wait_steps):
            violations.append(
                f"max_wait_steps {plan.max_wait_steps} exceeds "
                f"{self.max_wait_steps}")
        if (self.max_overtakes is not None
                and plan.max_overtakes > self.max_overtakes):
            violations.append(
                f"max_overtakes {plan.max_overtakes} exceeds "
                f"{self.max_overtakes}")
        if (self.min_jain_index is not None
                and plan.jain_index < self.min_jain_index):
            violations.append(
                f"jain_index {plan.jain_index:.3f} below "
                f"{self.min_jain_index:.3f}")
        if (self.max_mean_slowdown is not None
                and plan.mean_slowdown > self.max_mean_slowdown):
            violations.append(
                f"mean_slowdown {plan.mean_slowdown:.3f} exceeds "
                f"{self.max_mean_slowdown:.3f}")
        return FairnessReport(passed=not violations,
                              violations=tuple(violations))


@dataclass(frozen=True)
class FairnessPolicyChoice:
    policy: str | None
    plans: dict = field(default_factory=dict)
    reports: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "policy": self.policy,
            "plans": {k: v.to_dict() for k, v in self.plans.items()},
            "reports": {k: v.to_dict()
                        for k, v in self.reports.items()},
        }


class BatchFairnessPlanner:
    """Simulate continuous batching admission under fairness policies."""

    def __init__(self, *, max_running: int,
                 aging_interval_steps: float = 25.0) -> None:
        _check_int("max_running", max_running, positive=True)
        _check_number("aging_interval_steps",
                      aging_interval_steps, positive=True)
        self.max_running = max_running
        self.aging_interval_steps = float(aging_interval_steps)

    def promotion_bound_steps(self, requests) -> float:
        """Steps after which fresh arrivals stop passing a waiter.

        Under ``aging`` a waiting request gains one effective
        priority point per interval, so the lowest tier in the
        workload outranks any later arrival once it has waited
        the tier gap times the interval. Requests already
        waiting or running can still be ahead after that point;
        the bound stops new overtakes, it does not promise an
        admission step.
        """
        ordered = self._validate(requests)
        if not ordered:
            return 0.0
        tiers = [r.priority for _, r in ordered]
        return (max(tiers) - min(tiers)) * self.aging_interval_steps

    def plan(self, requests, *, policy: str = "aging"
             ) -> BatchFairnessPlan:
        if policy not in POLICIES:
            raise ValueError(
                f"policy must be one of {POLICIES}, got {policy!r}")
        ordered = self._validate(requests)
        admission: dict[str, int] = {}
        pending = list(ordered)
        waiting: list[tuple[int, BatchRequest]] = []
        running: list[int] = []
        step = pending[0][1].arrival_step if pending else 0
        while pending or waiting or running:
            while pending and pending[0][1].arrival_step <= step:
                waiting.append(pending.pop(0))
            while waiting and len(running) < self.max_running:
                pick = min(
                    range(len(waiting)),
                    key=lambda i: self._key(
                        policy, waiting[i], step))
                _, request = waiting.pop(pick)
                admission[request.request_id] = step
                running.append(step + request.output_tokens)
            if not running:
                step = pending[0][1].arrival_step
                continue
            next_finish = min(running)
            if waiting:
                step = next_finish
            elif pending and len(running) < self.max_running:
                step = min(next_finish,
                           pending[0][1].arrival_step)
            else:
                step = next_finish
            running = [f for f in running if f > step]

        planned = []
        for seq, request in ordered:
            admitted = admission[request.request_id]
            completion = admitted + request.output_tokens
            wait = admitted - request.arrival_step
            overtakes = sum(
                1 for other_seq, other in ordered
                if other_seq > seq
                and admission[other.request_id] < admitted)
            planned.append(PlannedBatchRequest(
                request_id=request.request_id,
                tenant=request.tenant,
                priority=request.priority,
                arrival_step=request.arrival_step,
                admission_step=admitted,
                completion_step=completion,
                wait_steps=wait,
                output_tokens=request.output_tokens,
                slowdown=(completion - request.arrival_step)
                / request.output_tokens,
                overtakes=overtakes,
            ))
        waits = sorted(r.wait_steps for r in planned)
        return BatchFairnessPlan(
            policy=policy,
            requests=tuple(planned),
            makespan_steps=max(
                (r.completion_step for r in planned), default=0),
            mean_wait_steps=(sum(waits) / len(waits)
                             if waits else 0.0),
            max_wait_steps=waits[-1] if waits else 0,
            p95_wait_steps=self._percentile95(waits),
            mean_slowdown=(sum(r.slowdown for r in planned)
                           / len(planned) if planned else 0.0),
            max_slowdown=max(
                (r.slowdown for r in planned), default=0.0),
            max_overtakes=max(
                (r.overtakes for r in planned), default=0),
            total_overtakes=sum(r.overtakes for r in planned),
            jain_index=self._jain(planned),
            promotion_bound_steps=(
                self.promotion_bound_steps(requests)
                if policy == "aging" else None),
            mean_wait_by_tenant=self._mean_wait(
                planned, key=lambda r: r.tenant),
            mean_wait_by_priority=self._mean_wait(
                planned, key=lambda r: r.priority),
        )

    def choose_policy(self, requests, policies=POLICIES, *,
                      contract: BatchFairnessContract | None = None
                      ) -> FairnessPolicyChoice:
        policies = tuple(policies)
        if not policies:
            raise ValueError("choose_policy needs a candidate")
        if len(set(policies)) != len(policies):
            raise ValueError("candidate policies must be unique")
        plans = {p: self.plan(requests, policy=p) for p in policies}
        reports = {}
        if contract is not None:
            reports = {p: contract.check(plans[p]) for p in policies}
            passing = [p for p in policies if reports[p].passed]
        else:
            passing = list(policies)
        chosen = None
        for policy in passing:
            if chosen is None:
                chosen = policy
                continue
            plan, best = plans[policy], plans[chosen]
            if (plan.mean_slowdown, plan.max_wait_steps) < (
                    best.mean_slowdown, best.max_wait_steps):
                chosen = policy
        return FairnessPolicyChoice(policy=chosen, plans=plans,
                                    reports=reports)

    def _key(self, policy: str, item, step: int) -> tuple:
        seq, request = item
        if policy == "fcfs":
            return (request.arrival_step, seq)
        if policy == "shortest":
            return (request.output_tokens,
                    request.arrival_step, seq)
        if policy == "priority":
            return (-request.priority,
                    request.arrival_step, seq)
        effective = request.priority + (
            step - request.arrival_step) / self.aging_interval_steps
        return (-effective, request.arrival_step, seq)

    @staticmethod
    def _percentile95(sorted_waits: list[int]) -> int:
        if not sorted_waits:
            return 0
        rank = math.ceil(0.95 * len(sorted_waits))
        return sorted_waits[max(rank - 1, 0)]

    @staticmethod
    def _jain(planned) -> float:
        by_tenant: dict[str, list[float]] = {}
        for record in planned:
            by_tenant.setdefault(record.tenant, []).append(
                record.slowdown)
        if len(by_tenant) < 2:
            return 1.0
        means = [sum(v) / len(v) for v in by_tenant.values()]
        return (sum(means) ** 2) / (
            len(means) * sum(m * m for m in means))

    @staticmethod
    def _mean_wait(planned, *, key) -> dict:
        groups: dict = {}
        for record in planned:
            groups.setdefault(key(record), []).append(
                record.wait_steps)
        return {name: sum(values) / len(values)
                for name, values in sorted(
                    groups.items(), key=lambda item: str(item[0]))}

    @staticmethod
    def _validate(requests) -> list[tuple[int, BatchRequest]]:
        requests = list(requests)
        seen = set()
        for request in requests:
            if not isinstance(request, BatchRequest):
                raise ValueError(
                    "requests must be BatchRequest values")
            if request.request_id in seen:
                raise ValueError(
                    f"duplicate request_id {request.request_id!r}")
            seen.add(request.request_id)
        indexed = list(enumerate(requests))
        indexed.sort(key=lambda item: (item[1].arrival_step,
                                       item[0]))
        return [(seq, request) for seq, (_, request)
                in enumerate(indexed)]
