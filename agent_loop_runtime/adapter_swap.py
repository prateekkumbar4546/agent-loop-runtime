"""LoRA adapter swap contracts for multi-adapter serving.

A base model can serve many LoRA adapters, but only the
adapters resident in device memory are free to use. A request
that names a non-resident adapter pays a load stall before it
can decode, and loading one adapter into a full cache evicts
another, so the next request for the evicted adapter pays
again. Which failure a given resident capacity and eviction
policy produces, a rare stall, a steady tax, or a thrash
cycle where every request loads, is usually discovered under
load. This module prices it before deployment.

It is arithmetic, not serving: no model, no GPU, and no
network. Load cost is a fixed term plus adapter size at a
required caller bandwidth, service time is a required caller
input per request, and requests run on one serial server in
arrival order, so a load stall delays every request queued
behind it. That serial queue is the point: a swap policy that
looks cheap per request can be expensive per queue.

Four policies share one simulation:

- ``lru`` evicts the least recently used resident adapter.
- ``lfu`` evicts the least frequently used, ties broken by
  least recent use. Frequency counts every request served,
  including bypassed ones.
- ``admission`` is LRU eviction behind a second-touch
  admission filter: an adapter is only retained after its
  second request, so one-hit adapters load transiently and
  never evict a resident. The price is that the second
  request also pays a load.
- ``pinned`` preloads a caller-named set before the window
  (that load is not charged) and never evicts it; other
  adapters share the remaining capacity under LRU. When the
  pins fill the cache, every other adapter loads transiently
  on every request, which is how a wrong pin set shows up.

An adapter larger than the whole capacity can never be
retained under any policy; it loads transiently on every
request and the plan says so per request, instead of the
planner quietly pretending it fits.

Plans report per-request outcome (``hit``, ``load``, or
``bypass``), load seconds, and latency, plus totals against
an all-resident baseline run of the same workload, so mean
latency slowdown is measured rather than asserted.
``AdapterSwapContract`` bounds load fraction, total load
seconds, and mean latency slowdown, and names every bound
that broke. ``choose_policy`` keeps candidates passing the
contract and picks the lowest mean latency, returning no
policy at all when none pass.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

__all__ = [
    "Adapter",
    "AdapterRequest",
    "AdapterSwapContract",
    "AdapterSwapPlan",
    "AdapterSwapPlanner",
    "PlannedAdapterRequest",
    "SwapPolicyChoice",
    "SwapReport",
]

POLICIES = ("lru", "lfu", "admission", "pinned")


def _check_number(name: str, value, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if not positive and value < 0:
        raise ValueError(f"{name} must not be negative")


@dataclass(frozen=True)
class Adapter:
    """One LoRA adapter that may or may not be resident."""

    name: str
    size_mb: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("adapter name must be a non-empty string")
        _check_number("size_mb", self.size_mb, positive=True)


@dataclass(frozen=True)
class AdapterRequest:
    """One request naming the adapter it needs."""

    request_id: str
    arrival_seconds: float
    adapter: str
    service_seconds: float

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("request_id must be a non-empty string")
        if not isinstance(self.adapter, str) or not self.adapter:
            raise ValueError("adapter must be a non-empty string")
        _check_number("arrival_seconds", self.arrival_seconds)
        _check_number("service_seconds", self.service_seconds,
                      positive=True)


@dataclass(frozen=True)
class PlannedAdapterRequest:
    request_id: str
    adapter: str
    outcome: str  # "hit", "load", or "bypass"
    load_seconds: float
    start_seconds: float
    completion_seconds: float
    latency_seconds: float

    def to_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "adapter": self.adapter,
            "outcome": self.outcome,
            "load_seconds": self.load_seconds,
            "start_seconds": self.start_seconds,
            "completion_seconds": self.completion_seconds,
            "latency_seconds": self.latency_seconds,
        }


@dataclass(frozen=True)
class AdapterSwapPlan:
    policy: str
    requests: tuple[PlannedAdapterRequest, ...]
    loads: int
    bypasses: int
    evictions: int
    total_load_seconds: float
    makespan_seconds: float
    mean_latency_seconds: float
    p95_latency_seconds: float
    baseline_mean_latency_seconds: float
    mean_latency_slowdown: float

    @property
    def hit_rate(self) -> float:
        if not self.requests:
            return 1.0
        hits = sum(1 for r in self.requests if r.outcome == "hit")
        return hits / len(self.requests)

    @property
    def load_fraction(self) -> float:
        if not self.requests:
            return 0.0
        return (self.loads + self.bypasses) / len(self.requests)

    def to_dict(self) -> dict:
        return {
            "policy": self.policy,
            "requests": [r.to_dict() for r in self.requests],
            "loads": self.loads,
            "bypasses": self.bypasses,
            "evictions": self.evictions,
            "total_load_seconds": self.total_load_seconds,
            "makespan_seconds": self.makespan_seconds,
            "mean_latency_seconds": self.mean_latency_seconds,
            "p95_latency_seconds": self.p95_latency_seconds,
            "baseline_mean_latency_seconds":
                self.baseline_mean_latency_seconds,
            "mean_latency_slowdown": self.mean_latency_slowdown,
            "hit_rate": self.hit_rate,
            "load_fraction": self.load_fraction,
        }


@dataclass(frozen=True)
class SwapReport:
    passed: bool
    violations: tuple[str, ...]

    def to_dict(self) -> dict:
        return {"passed": self.passed,
                "violations": list(self.violations)}


@dataclass(frozen=True)
class AdapterSwapContract:
    """Caller bounds a swap policy must meet to ship."""

    max_load_fraction: float | None = None
    max_total_load_seconds: float | None = None
    max_mean_latency_slowdown: float | None = None

    def __post_init__(self) -> None:
        if (self.max_load_fraction is None
                and self.max_total_load_seconds is None
                and self.max_mean_latency_slowdown is None):
            raise ValueError(
                "contract needs at least one bound; a gate that "
                "cannot fail is decoration")
        if self.max_load_fraction is not None:
            _check_number("max_load_fraction", self.max_load_fraction)
            if self.max_load_fraction > 1.0:
                raise ValueError("max_load_fraction must be at most 1")
        if self.max_total_load_seconds is not None:
            _check_number("max_total_load_seconds",
                          self.max_total_load_seconds)
        if self.max_mean_latency_slowdown is not None:
            _check_number("max_mean_latency_slowdown",
                          self.max_mean_latency_slowdown, positive=True)
            if self.max_mean_latency_slowdown < 1.0:
                raise ValueError(
                    "max_mean_latency_slowdown must be at least 1; "
                    "no policy beats the all-resident baseline")

    def check(self, plan: AdapterSwapPlan) -> SwapReport:
        violations = []
        if (self.max_load_fraction is not None
                and plan.load_fraction > self.max_load_fraction):
            violations.append(
                f"load_fraction {plan.load_fraction:.3f} exceeds "
                f"{self.max_load_fraction:.3f}")
        if (self.max_total_load_seconds is not None
                and plan.total_load_seconds
                > self.max_total_load_seconds):
            violations.append(
                f"total_load_seconds {plan.total_load_seconds:.3f} "
                f"exceeds {self.max_total_load_seconds:.3f}")
        if (self.max_mean_latency_slowdown is not None
                and plan.mean_latency_slowdown
                > self.max_mean_latency_slowdown):
            violations.append(
                f"mean_latency_slowdown "
                f"{plan.mean_latency_slowdown:.3f} exceeds "
                f"{self.max_mean_latency_slowdown:.3f}")
        return SwapReport(passed=not violations,
                          violations=tuple(violations))


@dataclass(frozen=True)
class SwapPolicyChoice:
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


class AdapterSwapPlanner:
    """Price adapter residency policies for one workload.

    ``capacity_mb`` is the device memory set aside for resident
    adapters. ``load_bandwidth_mb_per_second`` and
    ``load_fixed_seconds`` price one load; both are required
    caller measurements in spirit, so bandwidth has no default
    and the fixed term defaults only to zero. ``pinned`` names
    adapters preloaded before the window for the ``pinned``
    policy; naming pins without using that policy is allowed
    but has no effect, and pins that exceed capacity are
    rejected up front.
    """

    def __init__(self, adapters, *, capacity_mb: float,
                 load_bandwidth_mb_per_second: float,
                 load_fixed_seconds: float = 0.0,
                 pinned=()) -> None:
        _check_number("capacity_mb", capacity_mb, positive=True)
        _check_number("load_bandwidth_mb_per_second",
                      load_bandwidth_mb_per_second, positive=True)
        _check_number("load_fixed_seconds", load_fixed_seconds)
        self._adapters: dict[str, Adapter] = {}
        for adapter in adapters:
            if not isinstance(adapter, Adapter):
                raise ValueError("adapters must be Adapter values")
            if adapter.name in self._adapters:
                raise ValueError(f"duplicate adapter {adapter.name!r}")
            self._adapters[adapter.name] = adapter
        if not self._adapters:
            raise ValueError("at least one adapter is required")
        self.capacity_mb = float(capacity_mb)
        self.load_bandwidth_mb_per_second = float(
            load_bandwidth_mb_per_second)
        self.load_fixed_seconds = float(load_fixed_seconds)
        self.pinned = tuple(pinned)
        for name in self.pinned:
            if name not in self._adapters:
                raise ValueError(f"pinned adapter {name!r} is unknown")
        if len(set(self.pinned)) != len(self.pinned):
            raise ValueError("pinned adapters must be unique")
        pinned_mb = sum(self._adapters[n].size_mb for n in self.pinned)
        if pinned_mb > self.capacity_mb:
            raise ValueError(
                "pinned adapters exceed capacity; no policy can "
                "honour that pin set")

    def load_seconds(self, adapter_name: str) -> float:
        adapter = self._adapters.get(adapter_name)
        if adapter is None:
            raise ValueError(f"unknown adapter {adapter_name!r}")
        return (self.load_fixed_seconds
                + adapter.size_mb / self.load_bandwidth_mb_per_second)

    def plan(self, requests, *, policy: str = "lru") -> AdapterSwapPlan:
        if policy not in POLICIES:
            raise ValueError(
                f"policy must be one of {POLICIES}, got {policy!r}")
        ordered = self._validate_requests(requests)
        planned, loads, bypasses, evictions, total_load = \
            self._simulate(ordered, policy)
        baseline_mean = self._baseline_mean_latency(ordered)
        latencies = sorted(r.latency_seconds for r in planned)
        mean_latency = (sum(latencies) / len(latencies)
                        if latencies else 0.0)
        p95 = (latencies[min(len(latencies) - 1,
                             math.ceil(0.95 * len(latencies)) - 1)]
               if latencies else 0.0)
        slowdown = (mean_latency / baseline_mean
                    if baseline_mean > 0 else 1.0)
        return AdapterSwapPlan(
            policy=policy,
            requests=tuple(planned),
            loads=loads,
            bypasses=bypasses,
            evictions=evictions,
            total_load_seconds=total_load,
            makespan_seconds=(planned[-1].completion_seconds
                              if planned else 0.0),
            mean_latency_seconds=mean_latency,
            p95_latency_seconds=p95,
            baseline_mean_latency_seconds=baseline_mean,
            mean_latency_slowdown=slowdown,
        )

    def choose_policy(self, requests, policies=POLICIES, *,
                      contract: AdapterSwapContract | None = None
                      ) -> SwapPolicyChoice:
        policies = tuple(policies)
        if not policies:
            raise ValueError("at least one candidate policy is required")
        if len(set(policies)) != len(policies):
            raise ValueError("candidate policies must be unique")
        plans = {p: self.plan(requests, policy=p) for p in policies}
        reports = ({p: contract.check(plans[p]) for p in policies}
                   if contract is not None else {})
        eligible = [p for p in policies
                    if contract is None or reports[p].passed]
        chosen = None
        for name in eligible:
            if (chosen is None or plans[name].mean_latency_seconds
                    < plans[chosen].mean_latency_seconds):
                chosen = name
        return SwapPolicyChoice(policy=chosen, plans=plans,
                                reports=reports)

    def _validate_requests(self, requests) -> list[AdapterRequest]:
        ordered = list(requests)
        seen = set()
        for request in ordered:
            if not isinstance(request, AdapterRequest):
                raise ValueError(
                    "requests must be AdapterRequest values")
            if request.request_id in seen:
                raise ValueError(
                    f"duplicate request_id {request.request_id!r}")
            seen.add(request.request_id)
            if request.adapter not in self._adapters:
                raise ValueError(
                    f"request {request.request_id!r} names unknown "
                    f"adapter {request.adapter!r}")
        ordered.sort(key=lambda r: (r.arrival_seconds, r.request_id))
        return ordered

    def _baseline_mean_latency(self, ordered) -> float:
        server_free = 0.0
        total = 0.0
        for request in ordered:
            start = max(request.arrival_seconds, server_free)
            completion = start + request.service_seconds
            total += completion - request.arrival_seconds
            server_free = completion
        return total / len(ordered) if ordered else 0.0

    def _simulate(self, ordered, policy):
        resident: dict[str, float] = {}  # name -> last used tick
        resident_mb = 0.0
        if policy == "pinned":
            for name in self.pinned:
                resident[name] = -1.0
                resident_mb += self._adapters[name].size_mb
        use_counts: dict[str, int] = {}
        seen_counts: dict[str, int] = {}
        planned = []
        loads = bypasses = evictions = 0
        total_load = 0.0
        server_free = 0.0
        for tick, request in enumerate(ordered):
            name = request.adapter
            adapter = self._adapters[name]
            seen_counts[name] = seen_counts.get(name, 0) + 1
            use_counts[name] = use_counts.get(name, 0) + 1
            load = 0.0
            if name in resident:
                outcome = "hit"
                resident[name] = float(tick)
            else:
                load = self.load_seconds(name)
                total_load += load
                retain = adapter.size_mb <= self.capacity_mb
                if policy == "admission" and seen_counts[name] < 2:
                    retain = False
                if retain:
                    evictable = [
                        n for n in resident
                        if not (policy == "pinned"
                                and n in self.pinned)]
                    room = self.capacity_mb - resident_mb
                    victims = []
                    if room < adapter.size_mb:
                        for victim in self._eviction_order(
                                evictable, resident, use_counts,
                                policy):
                            victims.append(victim)
                            room += self._adapters[victim].size_mb
                            if room >= adapter.size_mb:
                                break
                    if room >= adapter.size_mb:
                        for victim in victims:
                            resident_mb -= \
                                self._adapters[victim].size_mb
                            del resident[victim]
                            evictions += 1
                        resident[name] = float(tick)
                        resident_mb += adapter.size_mb
                        outcome = "load"
                        loads += 1
                    else:
                        outcome = "bypass"
                        bypasses += 1
                else:
                    outcome = "bypass"
                    bypasses += 1
            start = max(request.arrival_seconds, server_free)
            completion = start + load + request.service_seconds
            planned.append(PlannedAdapterRequest(
                request_id=request.request_id,
                adapter=name,
                outcome=outcome,
                load_seconds=load,
                start_seconds=start,
                completion_seconds=completion,
                latency_seconds=completion - request.arrival_seconds,
            ))
            server_free = completion
        return planned, loads, bypasses, evictions, total_load

    @staticmethod
    def _eviction_order(evictable, resident, use_counts, policy):
        if policy == "lfu":
            return sorted(
                evictable,
                key=lambda n: (use_counts.get(n, 0), resident[n], n))
        return sorted(evictable, key=lambda n: (resident[n], n))
