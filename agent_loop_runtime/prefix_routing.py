"""Prefix-aware request routing contracts for replicas.

When several replicas serve the same model, each one
holds its own prefix key-value cache, and a request is
cheaper on a replica that already caches its prompt
prefix: those tokens skip prefill. Routing is where that
saving is won or lost. Send every request to the cache
holder and a hot shared prefix, one system prompt behind
most of the traffic, pins the load to one replica while
the rest idle, so queueing delay eats the prefill saving
and then some. Ignore the caches and spread the load
evenly, and every replica recomputes prefixes its
neighbours already hold. Neither extreme is a policy. The
question a deployment has to answer with numbers is how
much imbalance a cache hit is worth, and that depends on
the prefix mix, the cache capacity, and how stale the
router view of the caches is.

This module makes that trade executable before
deployment. It is accounting, not serving: no model, no
GPU, and no network. The caller describes each replica
(cache capacity in tokens, a fixed token processing
rate, and any prefixes already resident) and a request
stream in arrival order. Each request names a prefix,
its token length, and the new uncached tokens behind
it. Four policies replay the same stream:

- ``round_robin`` cycles replicas in order, ignoring
  cache contents and load. It is the baseline a router
  with no information produces.
- ``least_loaded`` picks the replica with the smallest
  queued backlog in tokens, ignoring cache contents.
  Ties, which are every replica when the system is idle,
  break toward the replica that has served fewest
  requests so far, then replica order, so an idle system
  spreads instead of pinning to the first replica.
- ``cache_affinity`` picks the replica the router
  believes caches the longest match for the prefix,
  breaking ties toward the smallest backlog, and falls
  back to least loaded when no replica is believed to
  hold it. It maximises hits and is the policy a hot
  prefix can pin to one replica.
- ``bounded_affinity`` is cache affinity with a leash:
  it routes to a believed holder only when that holder
  backlog is within a caller slack in queued tokens of
  the least loaded replica, choosing the longest match
  among holders inside the bound. Otherwise it takes
  the least loaded replica and accepts the prefill
  recompute, which also plants the prefix on a second
  replica for later requests.

On the chosen replica, cached prefix tokens skip
prefill. A partial match skips only the cached length,
because the rest was never computed there. On a miss or
partial match the full prefix is inserted into that
replica cache, evicting least recently used prefixes
until it fits; a prefix larger than the whole cache is
never admitted and evicts nothing. A hit refreshes the
prefix recency. Work tokens are the recomputed prefix
tokens plus the new tokens, processed first come first
served at the replica rate, so latency is queue wait
plus service and both are deterministic functions of
the stream. Decode is not modelled: new tokens are
charged as prefill work, which is the part routing can
change.

The router view can lag the caches. With
``router_view_refresh_requests`` above 1, the router
believes a snapshot of the caches taken before every
Nth request, counting from the first, and insertions
and evictions inside the window are invisible to it in
both directions: a prefix inserted since the snapshot
is not believed to exist anywhere, and a prefix evicted
since the snapshot is still believed resident. A
request an affinity policy routes to a believed holder
whose actual cached length is shorter than believed is
a stale route: it pays the recompute the router thought
it was avoiding. Round robin and least loaded never
route on a belief, so they record no stale routes by
construction, which is a statement about the metric,
not a virtue of those policies. Refresh of 1, the
default, is a fresh view before every request.

Plans report requests routed, cache hit requests, hit
token fraction (skipped prefix tokens over total prefix
tokens), prefill tokens computed, stale routes and
their fraction, mean and p95 completion latency
(nearest rank: the smallest latency at or above the
95th percentile position), the largest replica share of
requests, a Jain fairness index over replica busy
tokens (1.0 when busy tokens are spread evenly, 1 over
the replica count when one replica does all the work),
latency SLO violations when a bound is supplied, and
evictions. ``PrefixRoutingContract`` bounds hit token
fraction from below and p95 latency, replica share,
and stale route fraction from above, names every bound
that broke, and rejects an empty contract.
``choose_policy`` keeps policies passing the contract
and picks the fewest prefill tokens computed, then the
lowest p95 latency, then the earlier candidate,
returning no policy when none pass. A contract that
bounds only hit fraction can pick pure cache affinity
under a hot prefix and ship the queue with it, which
is why the eval contract bounds share and p95 too.

Model limits, stated plainly:

- One prefix per request, matched by caller supplied
  id. Partial overlap between different prefixes, block
  alignment, and tokenizer effects are not modelled, so
  a shared sub-prefix across ids earns no credit here.
- Service is one fixed token rate per replica with a
  first come first served queue. Batching, chunked
  prefill, decode, and attention cost growing with
  context length are not modelled, and the rate is a
  caller input to measure, not a prediction.
- Backlog is queued tokens at the arrival instant.
  Replicas with different rates are compared in tokens,
  not seconds, so least loaded is a token rule; with
  equal rates the two readings coincide.
- The stale view is a periodic snapshot. Real
  advertisement lag is time based and per replica, and
  a router may also learn from its own routing
  decisions; none of that is modelled.
- Cache insertion happens on the routed replica even
  when the request queues behind a long backlog, and
  eviction is strict least recently used over whole
  prefixes. Pinned prefixes, admission filters, and
  cross-replica cache transfer are not modelled.
- Arrivals are a fixed stream in nondecreasing arrival
  order. Retries, cancellations, and a router that
  sheds load are out of scope: every request routes
  somewhere and completes.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field

__all__ = [
    "ROUTING_POLICIES",
    "PlannedRoute",
    "PrefixRoutingContract",
    "PrefixRoutingPlan",
    "PrefixRoutingPlanner",
    "Replica",
    "RoutingPolicyChoice",
    "RoutingReport",
    "RoutingRequest",
]

ROUTING_POLICIES = (
    "round_robin",
    "least_loaded",
    "cache_affinity",
    "bounded_affinity",
)


def _check_int(name: str, value, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if not positive and value < 0:
        raise ValueError(f"{name} must not be negative")


def _check_number(name: str, value, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if not positive and value < 0:
        raise ValueError(f"{name} must not be negative")


def _check_name(name: str, value) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")


@dataclass(frozen=True)
class Replica:
    """One serving replica and its prefix cache.

    ``initial_prefixes`` is a tuple of (prefix id, cached
    token length) pairs already resident when the stream
    starts, in least to most recently used order. Their
    total must fit the capacity.
    """

    replica_id: str
    cache_capacity_tokens: int
    tokens_per_second: float
    initial_prefixes: tuple[tuple[str, int], ...] = ()

    def __post_init__(self) -> None:
        _check_name("replica_id", self.replica_id)
        _check_int("cache_capacity_tokens",
                   self.cache_capacity_tokens)
        _check_number("tokens_per_second", self.tokens_per_second,
                      positive=True)
        try:
            pairs = tuple(
                (prefix_id, tokens)
                for prefix_id, tokens in self.initial_prefixes)
        except (TypeError, ValueError):
            raise ValueError(
                "initial_prefixes must be (prefix id, tokens) "
                "pairs") from None
        seen = set()
        total = 0
        for prefix_id, tokens in pairs:
            _check_name("initial prefix id", prefix_id)
            _check_int("initial prefix tokens", tokens, positive=True)
            if prefix_id in seen:
                raise ValueError(
                    f"initial prefix {prefix_id!r} listed twice "
                    f"for replica {self.replica_id!r}")
            seen.add(prefix_id)
            total += tokens
        if total > self.cache_capacity_tokens:
            raise ValueError(
                f"initial prefixes hold {total} tokens, over "
                f"capacity {self.cache_capacity_tokens} for "
                f"replica {self.replica_id!r}")
        object.__setattr__(self, "initial_prefixes", pairs)


@dataclass(frozen=True)
class RoutingRequest:
    """One request in the stream, in arrival order.

    ``prefix_id`` is None only for a request with no
    reusable prefix, which then has ``prefix_tokens`` 0.
    ``new_tokens`` are the uncached tokens behind the
    prefix and are always computed.
    """

    request_id: str
    arrival_seconds: float
    prefix_id: str | None
    prefix_tokens: int
    new_tokens: int

    def __post_init__(self) -> None:
        _check_name("request_id", self.request_id)
        _check_number("arrival_seconds", self.arrival_seconds)
        _check_int("prefix_tokens", self.prefix_tokens)
        _check_int("new_tokens", self.new_tokens)
        if self.prefix_id is None:
            if self.prefix_tokens:
                raise ValueError(
                    "prefix_tokens must be 0 without a prefix_id")
        else:
            _check_name("prefix_id", self.prefix_id)
            if not self.prefix_tokens:
                raise ValueError(
                    "prefix_tokens must be positive with a "
                    "prefix_id")
        if not self.prefix_tokens + self.new_tokens:
            raise ValueError(
                "request must carry at least one token")


@dataclass(frozen=True)
class PlannedRoute:
    """Where one request went and what it paid."""

    request_id: str
    replica_id: str
    arrival_seconds: float
    queue_wait_seconds: float
    service_seconds: float
    latency_seconds: float
    prefix_tokens: int
    skipped_tokens: int
    prefill_tokens: int
    cache_hit: bool
    stale_route: bool
    evictions: int

    def to_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "replica_id": self.replica_id,
            "arrival_seconds": self.arrival_seconds,
            "queue_wait_seconds": self.queue_wait_seconds,
            "service_seconds": self.service_seconds,
            "latency_seconds": self.latency_seconds,
            "prefix_tokens": self.prefix_tokens,
            "skipped_tokens": self.skipped_tokens,
            "prefill_tokens": self.prefill_tokens,
            "cache_hit": self.cache_hit,
            "stale_route": self.stale_route,
            "evictions": self.evictions,
        }


@dataclass(frozen=True)
class PrefixRoutingPlan:
    policy: str
    requests_routed: int
    cache_hit_requests: int
    prefix_tokens: int
    skipped_tokens: int
    hit_token_fraction: float
    prefill_tokens_computed: int
    prefix_tokens_recomputed: int
    stale_routes: int
    stale_route_fraction: float
    mean_latency_seconds: float
    p95_latency_seconds: float
    max_latency_seconds: float
    max_replica_share: float
    jain_index: float
    slo_violations: int | None
    evictions: int
    replica_request_counts: dict = field(default_factory=dict)
    replica_busy_tokens: dict = field(default_factory=dict)
    final_cached_prefixes: dict = field(default_factory=dict)
    routes: tuple[PlannedRoute, ...] = ()

    def to_dict(self) -> dict:
        return {
            "policy": self.policy,
            "requests_routed": self.requests_routed,
            "cache_hit_requests": self.cache_hit_requests,
            "prefix_tokens": self.prefix_tokens,
            "skipped_tokens": self.skipped_tokens,
            "hit_token_fraction": self.hit_token_fraction,
            "prefill_tokens_computed":
                self.prefill_tokens_computed,
            "prefix_tokens_recomputed":
                self.prefix_tokens_recomputed,
            "stale_routes": self.stale_routes,
            "stale_route_fraction": self.stale_route_fraction,
            "mean_latency_seconds": self.mean_latency_seconds,
            "p95_latency_seconds": self.p95_latency_seconds,
            "max_latency_seconds": self.max_latency_seconds,
            "max_replica_share": self.max_replica_share,
            "jain_index": self.jain_index,
            "slo_violations": self.slo_violations,
            "evictions": self.evictions,
            "replica_request_counts":
                dict(self.replica_request_counts),
            "replica_busy_tokens": dict(self.replica_busy_tokens),
            "final_cached_prefixes": {
                key: list(value)
                for key, value in self.final_cached_prefixes.items()
            },
            "routes": [route.to_dict() for route in self.routes],
        }


@dataclass(frozen=True)
class RoutingReport:
    passed: bool
    violations: tuple[str, ...]

    def to_dict(self) -> dict:
        return {"passed": self.passed,
                "violations": list(self.violations)}


@dataclass(frozen=True)
class PrefixRoutingContract:
    """Caller bounds a routing policy must meet to ship."""

    min_hit_token_fraction: float | None = None
    max_p95_latency_seconds: float | None = None
    max_replica_share: float | None = None
    max_stale_route_fraction: float | None = None

    def __post_init__(self) -> None:
        bounds = (self.min_hit_token_fraction,
                  self.max_p95_latency_seconds,
                  self.max_replica_share,
                  self.max_stale_route_fraction)
        if all(bound is None for bound in bounds):
            raise ValueError(
                "contract needs at least one bound; a gate that "
                "cannot fail is decoration")
        for name in ("min_hit_token_fraction", "max_replica_share",
                     "max_stale_route_fraction"):
            value = getattr(self, name)
            if value is not None:
                _check_number(name, value)
                if value > 1.0:
                    raise ValueError(f"{name} must be at most 1")
        if self.max_p95_latency_seconds is not None:
            _check_number("max_p95_latency_seconds",
                          self.max_p95_latency_seconds)

    def check(self, plan: PrefixRoutingPlan) -> RoutingReport:
        violations = []
        if (self.min_hit_token_fraction is not None
                and plan.hit_token_fraction
                < self.min_hit_token_fraction):
            violations.append(
                f"hit_token_fraction {plan.hit_token_fraction:.3f} "
                f"below {self.min_hit_token_fraction:.3f}")
        if (self.max_p95_latency_seconds is not None
                and plan.p95_latency_seconds
                > self.max_p95_latency_seconds):
            violations.append(
                f"p95_latency_seconds "
                f"{plan.p95_latency_seconds:.3f} exceeds "
                f"{self.max_p95_latency_seconds:.3f}")
        if (self.max_replica_share is not None
                and plan.max_replica_share > self.max_replica_share):
            violations.append(
                f"max_replica_share {plan.max_replica_share:.3f} "
                f"exceeds {self.max_replica_share:.3f}")
        if (self.max_stale_route_fraction is not None
                and plan.stale_route_fraction
                > self.max_stale_route_fraction):
            violations.append(
                f"stale_route_fraction "
                f"{plan.stale_route_fraction:.3f} exceeds "
                f"{self.max_stale_route_fraction:.3f}")
        return RoutingReport(passed=not violations,
                             violations=tuple(violations))


@dataclass(frozen=True)
class RoutingPolicyChoice:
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


class _ReplicaState:
    """Mutable per-plan replica cache and queue."""

    def __init__(self, replica: Replica) -> None:
        self.replica = replica
        self.cache: OrderedDict[str, int] = OrderedDict(
            replica.initial_prefixes)
        self.cached_tokens = sum(self.cache.values())
        self.available_at = 0.0
        self.requests = 0
        self.busy_tokens = 0
        self.evictions = 0

    def backlog_tokens(self, arrival: float) -> float:
        queued_seconds = max(0.0, self.available_at - arrival)
        return queued_seconds * self.replica.tokens_per_second

    def serve(self, request: RoutingRequest) -> tuple[int, int]:
        """Charge one request, return (skipped, evictions)."""
        skipped = 0
        evictions = 0
        if request.prefix_id is not None:
            cached = self.cache.get(request.prefix_id, 0)
            skipped = min(cached, request.prefix_tokens)
            if skipped:
                self.cache.move_to_end(request.prefix_id)
            if cached < request.prefix_tokens:
                evictions = self._insert(request)
        work = request.prefix_tokens - skipped + request.new_tokens
        start = max(request.arrival_seconds, self.available_at)
        self.available_at = (
            start + work / self.replica.tokens_per_second)
        self.requests += 1
        self.busy_tokens += work
        self.evictions += evictions
        return skipped, evictions

    def _insert(self, request: RoutingRequest) -> int:
        capacity = self.replica.cache_capacity_tokens
        if request.prefix_tokens > capacity:
            return 0
        previous = self.cache.pop(request.prefix_id, 0)
        self.cached_tokens += request.prefix_tokens - previous
        self.cache[request.prefix_id] = request.prefix_tokens
        evictions = 0
        while self.cached_tokens > capacity:
            evicted_id, evicted_tokens = self.cache.popitem(
                last=False)
            if evicted_id == request.prefix_id:
                # Unreachable while the prefix fits alone, but
                # keep the invariant explicit rather than
                # evicting the entry just inserted.
                self.cache[evicted_id] = evicted_tokens
                break
            self.cached_tokens -= evicted_tokens
            evictions += 1
        return evictions


class PrefixRoutingPlanner:
    """Replay one request stream under each routing policy."""

    def __init__(self, replicas, *,
                 bounded_affinity_slack_tokens: int = 1024,
                 router_view_refresh_requests: int = 1,
                 latency_slo_seconds: float | None = None) -> None:
        replicas = tuple(replicas)
        if not replicas:
            raise ValueError("planner needs at least one replica")
        for replica in replicas:
            if not isinstance(replica, Replica):
                raise ValueError("replicas must be Replica values")
        ids = [replica.replica_id for replica in replicas]
        if len(set(ids)) != len(ids):
            raise ValueError("replica ids must be unique")
        _check_int("bounded_affinity_slack_tokens",
                   bounded_affinity_slack_tokens)
        _check_int("router_view_refresh_requests",
                   router_view_refresh_requests, positive=True)
        if latency_slo_seconds is not None:
            _check_number("latency_slo_seconds", latency_slo_seconds,
                          positive=True)
        self.replicas = replicas
        self.bounded_affinity_slack_tokens = (
            bounded_affinity_slack_tokens)
        self.router_view_refresh_requests = (
            router_view_refresh_requests)
        self.latency_slo_seconds = latency_slo_seconds

    def plan(self, requests, *, policy: str = "bounded_affinity"
             ) -> PrefixRoutingPlan:
        if policy not in ROUTING_POLICIES:
            raise ValueError(
                f"policy must be one of {ROUTING_POLICIES}, got {policy!r}")
        requests = self._validate(requests)
        states = [_ReplicaState(replica) for replica in self.replicas]
        view: list[dict[str, int]] = [dict() for _ in states]
        routes = []
        for index, request in enumerate(requests):
            if index % self.router_view_refresh_requests == 0:
                view = [dict(state.cache) for state in states]
            chosen, believed = self._route(
                policy, index, request, states, view)
            state = states[chosen]
            actual = (
                state.cache.get(request.prefix_id, 0)
                if request.prefix_id is not None else 0)
            stale = believed > min(actual, request.prefix_tokens)
            wait = max(0.0, state.available_at
                       - request.arrival_seconds)
            skipped, evictions = state.serve(request)
            prefill = (request.prefix_tokens - skipped
                       + request.new_tokens)
            service = prefill / state.replica.tokens_per_second
            routes.append(PlannedRoute(
                request_id=request.request_id,
                replica_id=state.replica.replica_id,
                arrival_seconds=request.arrival_seconds,
                queue_wait_seconds=wait,
                service_seconds=service,
                latency_seconds=wait + service,
                prefix_tokens=request.prefix_tokens,
                skipped_tokens=skipped,
                prefill_tokens=prefill,
                cache_hit=skipped > 0,
                stale_route=stale,
                evictions=evictions,
            ))
        return self._summarise(policy, states, routes)

    def choose_policy(self, requests, policies=ROUTING_POLICIES, *,
                      contract: PrefixRoutingContract | None = None
                      ) -> RoutingPolicyChoice:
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
            if (plan.prefill_tokens_computed,
                    plan.p95_latency_seconds) < (
                        best.prefill_tokens_computed,
                        best.p95_latency_seconds):
                chosen = policy
        return RoutingPolicyChoice(
            policy=chosen, plans=plans, reports=reports)

    def _route(self, policy: str, index: int,
               request: RoutingRequest, states, view
               ) -> tuple[int, int]:
        """Return (replica index, believed skipped tokens).

        Believed skipped tokens are nonzero only when an
        affinity policy routes on a believed cache match,
        which is what makes a stale route definable.
        """
        if policy == "round_robin":
            return index % len(states), 0
        backlogs = [state.backlog_tokens(request.arrival_seconds)
                    for state in states]
        least = min(range(len(states)),
                    key=lambda i: (backlogs[i], states[i].requests,
                                   i))
        if policy == "least_loaded" or request.prefix_id is None:
            return least, 0
        matches = [
            min(view[i].get(request.prefix_id, 0),
                request.prefix_tokens)
            for i in range(len(states))]
        holders = [i for i, match in enumerate(matches) if match > 0]
        if not holders:
            return least, 0
        if policy == "bounded_affinity":
            bound = backlogs[least] + (
                self.bounded_affinity_slack_tokens)
            holders = [i for i in holders if backlogs[i] <= bound]
            if not holders:
                return least, 0
        chosen = min(
            holders,
            key=lambda i: (-matches[i], backlogs[i],
                           states[i].requests, i))
        return chosen, matches[chosen]

    def _summarise(self, policy: str, states, routes
                   ) -> PrefixRoutingPlan:
        routed = len(routes)
        prefix_tokens = sum(r.prefix_tokens for r in routes)
        skipped = sum(r.skipped_tokens for r in routes)
        latencies = sorted(r.latency_seconds for r in routes)
        stale = sum(1 for r in routes if r.stale_route)
        busy = [state.busy_tokens for state in states]
        busy_total = sum(busy)
        jain = (
            busy_total * busy_total
            / (len(busy) * sum(value * value for value in busy))
            if busy_total else 1.0)
        return PrefixRoutingPlan(
            policy=policy,
            requests_routed=routed,
            cache_hit_requests=sum(
                1 for r in routes if r.cache_hit),
            prefix_tokens=prefix_tokens,
            skipped_tokens=skipped,
            hit_token_fraction=(
                skipped / prefix_tokens if prefix_tokens else 0.0),
            prefill_tokens_computed=sum(
                r.prefill_tokens for r in routes),
            prefix_tokens_recomputed=prefix_tokens - skipped,
            stale_routes=stale,
            stale_route_fraction=stale / routed if routed else 0.0,
            mean_latency_seconds=(
                sum(latencies) / routed if routed else 0.0),
            p95_latency_seconds=self._p95(latencies),
            max_latency_seconds=latencies[-1] if latencies else 0.0,
            max_replica_share=(
                max(state.requests for state in states) / routed
                if routed else 0.0),
            jain_index=jain,
            slo_violations=(
                sum(1 for r in routes
                    if r.latency_seconds > self.latency_slo_seconds)
                if self.latency_slo_seconds is not None else None),
            evictions=sum(state.evictions for state in states),
            replica_request_counts={
                state.replica.replica_id: state.requests
                for state in states},
            replica_busy_tokens={
                state.replica.replica_id: state.busy_tokens
                for state in states},
            final_cached_prefixes={
                state.replica.replica_id: tuple(state.cache)
                for state in states},
            routes=tuple(routes),
        )

    @staticmethod
    def _p95(latencies: list[float]) -> float:
        if not latencies:
            return 0.0
        rank = math.ceil(0.95 * len(latencies))
        return latencies[rank - 1]

    @staticmethod
    def _validate(requests) -> list[RoutingRequest]:
        requests = list(requests)
        seen = set()
        previous_arrival = None
        for request in requests:
            if not isinstance(request, RoutingRequest):
                raise ValueError(
                    "requests must be RoutingRequest values")
            if request.request_id in seen:
                raise ValueError(
                    f"request {request.request_id!r} listed twice")
            seen.add(request.request_id)
            if (previous_arrival is not None
                    and request.arrival_seconds < previous_arrival):
                raise ValueError(
                    "requests must arrive in nondecreasing "
                    "arrival order")
            previous_arrival = request.arrival_seconds
        return requests
