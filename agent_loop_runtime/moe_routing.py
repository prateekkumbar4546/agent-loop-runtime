"""Mixture of experts routing and capacity contracts.

A sparse mixture of experts layer promises the capacity of
many feed forward networks at the compute cost of a few:
each token is routed to its top ``k`` experts and the rest
sit idle for that token. The promise breaks at the router.
If most tokens prefer the same expert, that expert is the
step time for the whole batch while the others wait, and
the usual fix, a per expert capacity cap, converts the
straggler into dropped tokens: a token whose chosen
experts are full passes through the residual stream with
no expert computation at all, silently, unless somebody
counts it. Each repair moves the failure somewhere else.
Dropping by arrival order punishes late tokens whatever
their gate weight. Dropping by gate weight protects the
confident tokens and still drops the rest. Rerouting
overflow to the next best expert with room keeps every
token served and sends it somewhere the router ranked
lower. Expert choice routing, where each expert picks
its favourite tokens up to capacity, balances load by
construction and can leave a token picked by no expert,
or picked by five, with no per token guarantee at all.

This module makes the trade executable before deployment.
It is accounting, not serving: no model, no GPU, and no
network. The caller supplies, per batch, one router score
row per token with one score per expert, plus the
activation bytes one assigned slot costs. Scores are a
caller measurement or a scenario input, never something
this module invents. Rows are normalised to sum to one
before gate mass and the auxiliary loss are computed, so
probabilities and unnormalised positive scores both work.
Five policies replay the same batches under one top ``k``
and one capacity factor, where capacity per expert is
``ceil(capacity_factor * tokens * top_k / experts)``:

- ``topk_unbounded``: every token to its top ``k``
  experts, no cap. Nothing is dropped and the hottest
  expert sets the step time.
- ``topk_drop_order``: top ``k`` with the cap, tokens in
  arrival order. Overflow slots are dropped.
- ``topk_drop_priority``: top ``k`` with the cap, slots
  admitted in descending gate weight order, so a late
  token with a confident router beats an early token the
  router was unsure about. Overflow slots are dropped.
- ``topk_reroute``: top ``k`` with the cap, tokens in
  arrival order, but a token whose chosen expert is full
  walks down its own ranking to the next expert with
  room. Rerouted slots are counted apart from dropped
  ones, because the token is served by a lower ranked
  expert rather than not served.
- ``expert_choice``: each expert takes the capacity of
  tokens that score it highest. Load is balanced by
  construction, a token can receive more than ``k``
  experts or none, and unserved tokens are the failure
  to watch.

Plans report assigned and dropped slots against the
``tokens * top_k`` desired, unserved tokens (no expert
at all) and partial tokens (fewer than ``k``) as separate
counts, because a policy can drop few slots and still
leave whole tokens unserved, gate mass retained against
the top ``k`` gate mass (above 1.0 is possible under
expert choice, which can assign a token more than ``k``
experts), rerouted slots, the load imbalance of the
hottest expert against the perfectly balanced desired
load, padded slots in the expert buffers (buffers are
sized to capacity, or to the hottest expert when
unbounded, and the padding is compute a real kernel
either skips with ragged batches or pays for), idle
experts, assigned slots as a fraction of desired (expert
choice fills the whole capacity buffer, so at a capacity
factor of 1.25 it does a quarter more expert compute
than top ``k`` routing while reporting no padding at
all, and only this fraction prices that), activation
transfer bytes for assigned and padded slots, and the
Switch style auxiliary load
balancing loss ``experts * sum(f_i * P_i)``, where
``f_i`` is the fraction of assigned slots dispatched to
expert ``i`` and ``P_i`` is the mean router probability
for expert ``i``. The auxiliary loss is 1.0 at perfect
balance and rises as dispatch concentrates, which is why
training adds it to the loss; here it is reported, not
optimised. ``MoERoutingContract`` bounds gate mass from
below and dropped slots, unserved tokens, imbalance,
padded slots, assigned slot fraction, and auxiliary
loss from above, names every
bound that broke, and rejects an empty contract.
``choose_policy`` keeps policies passing the contract and
picks the highest gate mass retained, then the fewest
dropped slots, then the fewest padded slots, then the
earlier candidate, returning no policy when none pass.

``verify_routing`` checks one assignment at a time. It
recomputes the assignment the stated policy should have
produced and compares, so a duplicated pair, an out of
range token or expert, an expert over capacity, a token
over ``top_k`` under a top ``k`` policy, or any other
mismatch with the policy selection shows up as a named
violation instead of a silent quality drop. The verdict
is ``pass``, ``fail``, or ``unknown``: fewer tokens than
a caller stated minimum is thin evidence and reads
``unknown`` rather than passing by vacuity.

Model limits, stated plainly:

- Gate mass retained is a proxy, not task quality. A
  rerouted token served by its third ranked expert keeps
  most of its gate mass and may still compute something
  quite different, and a dropped token is not always a
  disaster, since the residual stream carries it. A
  contract on gate mass and drops is a deployment gate,
  not a quality measurement.
- Scores are fixed per token as supplied. A real router
  reacts to training, to the auxiliary loss, and to
  noise added for exploration, and routing in one layer
  changes the inputs to the next. None of that feedback
  is modelled.
- One capacity for every expert and one batch at a time.
  Expert parallelism across devices, where the all to
  all exchange and a hot expert on a slow device both
  matter, shared experts that every token visits, fine
  grained expert segmentation, and device limited routing
  are deployment choices outside this module.
- Bytes are assigned slots times a caller stated bytes
  per slot. Whether that figure covers dispatch only or
  dispatch plus combine, and whether activations travel
  compressed, is the caller's accounting choice.
- Padding assumes dense expert buffers. Ragged or
  grouped matrix multiplication kernels pay less for
  imbalance than the padded count suggests, and pay it
  in scheduling instead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "MOE_ROUTING_POLICIES",
    "MoERoutingContract",
    "MoERoutingPlan",
    "MoERoutingPlanner",
    "MoERoutingPolicyChoice",
    "MoERoutingReport",
    "MoERoutingRequest",
    "PlannedMoERouting",
    "RoutingVerification",
    "expert_capacity",
    "verify_routing",
]

MOE_ROUTING_POLICIES = (
    "topk_unbounded",
    "topk_drop_order",
    "topk_drop_priority",
    "topk_reroute",
    "expert_choice",
)

_TOPK_POLICIES = MOE_ROUTING_POLICIES[:4]


def _check_name(name: str, value) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")


def _check_int(name: str, value, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if not positive and value < 0:
        raise ValueError(f"{name} must not be negative")


def _to_fraction(name: str, value) -> Fraction:
    if isinstance(value, bool) or not isinstance(
            value, (int, float, Fraction)):
        raise ValueError(f"{name} must be a number")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    # Floats convert through their decimal spelling, so a
    # caller who wrote 0.1 gets one tenth exactly rather
    # than the binary expansion of the nearest double.
    return Fraction(str(value))


def _validate_scores(name: str, scores) -> tuple:
    try:
        rows = tuple(tuple(row) for row in scores)
    except TypeError:
        raise ValueError(
            f"{name} must be a sequence of score rows") from None
    if not rows:
        raise ValueError(f"{name} must have at least one token")
    width = len(rows[0])
    if width == 0:
        raise ValueError(f"{name} rows must name at least one expert")
    converted = []
    for row in rows:
        if len(row) != width:
            raise ValueError(
                f"{name} rows must all have the same width")
        values = []
        for value in row:
            if isinstance(value, bool) or not isinstance(
                    value, (int, float, Fraction)):
                raise ValueError(
                    f"{name} element must be a number")
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(
                    f"{name} element must be finite")
            if number < 0:
                raise ValueError(
                    f"{name} elements must not be negative")
            values.append(number)
        total = sum(values)
        if total == 0:
            raise ValueError(
                f"{name} rows must not be all zero")
        converted.append(tuple(v / total for v in values))
    return tuple(converted)


def _check_policy(policy) -> str:
    if policy not in MOE_ROUTING_POLICIES:
        raise ValueError(
            "policy must be one of "
            + ", ".join(MOE_ROUTING_POLICIES))
    return policy


def expert_capacity(token_count: int, num_experts: int,
                    top_k: int, capacity_factor) -> int:
    """Slots one expert buffer holds under the stated cap."""
    _check_int("token_count", token_count, positive=True)
    _check_int("num_experts", num_experts, positive=True)
    _check_int("top_k", top_k, positive=True)
    factor = _to_fraction("capacity_factor", capacity_factor)
    if factor <= 0:
        raise ValueError("capacity_factor must be positive")
    exact = factor * token_count * top_k / num_experts
    return max(1, math.ceil(exact))


def _ranked_experts(row: tuple) -> tuple:
    return tuple(sorted(
        range(len(row)), key=lambda e: (-row[e], e)))


def _assign(scores: tuple, policy: str, *, top_k: int,
            capacity: int) -> tuple:
    """Return sorted (token, expert) pairs for one batch."""
    tokens = len(scores)
    experts = len(scores[0])
    ranked = [_ranked_experts(row) for row in scores]
    pairs = []
    if policy == "topk_unbounded":
        for token in range(tokens):
            for expert in ranked[token][:top_k]:
                pairs.append((token, expert))
        return tuple(sorted(pairs))
    loads = [0] * experts
    if policy == "expert_choice":
        for expert in range(experts):
            order = sorted(
                range(tokens),
                key=lambda t: (-scores[t][expert], t))
            for token in order[:capacity]:
                pairs.append((token, expert))
                loads[expert] += 1
        return tuple(sorted(pairs))
    if policy == "topk_drop_priority":
        desired = [
            (scores[token][expert], token, expert)
            for token in range(tokens)
            for expert in ranked[token][:top_k]
        ]
        desired.sort(key=lambda item: (-item[0], item[1], item[2]))
        for _score, token, expert in desired:
            if loads[expert] < capacity:
                loads[expert] += 1
                pairs.append((token, expert))
        return tuple(sorted(pairs))
    for token in range(tokens):
        if policy == "topk_drop_order":
            candidates = ranked[token][:top_k]
        else:  # topk_reroute walks the full ranking.
            candidates = ranked[token]
        served = 0
        for expert in candidates:
            if served >= top_k:
                break
            if loads[expert] < capacity:
                loads[expert] += 1
                pairs.append((token, expert))
                served += 1
    return tuple(sorted(pairs))


@dataclass(frozen=True)
class MoERoutingRequest:
    """One batch: one router score row per token."""

    name: str
    router_scores: tuple
    activation_bytes_per_slot: int = 1

    def __post_init__(self) -> None:
        _check_name("name", self.name)
        object.__setattr__(
            self, "router_scores",
            _validate_scores("router_scores", self.router_scores))
        _check_int(
            "activation_bytes_per_slot",
            self.activation_bytes_per_slot, positive=True)

    @property
    def token_count(self) -> int:
        return len(self.router_scores)

    @property
    def num_experts(self) -> int:
        return len(self.router_scores[0])


@dataclass(frozen=True)
class PlannedMoERouting:
    """The assignment and its accounting for one batch."""

    name: str
    policy: str
    assignments: tuple
    expert_loads: tuple
    capacity_per_expert: int
    token_count: int
    desired_slots: int
    dropped_slots: int
    rerouted_slots: int
    unserved_tokens: int
    partial_tokens: int
    gate_mass_retained_fraction: float
    load_imbalance: float
    padded_slots: int
    idle_experts: int
    aux_load_balancing_loss: float
    transfer_bytes: int
    padded_bytes: int

    @property
    def assigned_slots(self) -> int:
        return len(self.assignments)

    @property
    def dropped_slot_fraction(self) -> float:
        return self.dropped_slots / self.desired_slots

    @property
    def assigned_slot_fraction(self) -> float:
        return self.assigned_slots / self.desired_slots

    @property
    def unserved_token_fraction(self) -> float:
        return self.unserved_tokens / self.token_count

    @property
    def padded_slot_fraction(self) -> float:
        buffer = self.assigned_slots + self.padded_slots
        return self.padded_slots / buffer if buffer else 0.0


@dataclass(frozen=True)
class MoERoutingPlan:
    """Aggregate accounting for one policy over batches."""

    policy: str
    requests: tuple
    total_tokens: int
    desired_slots: int
    assigned_slots: int
    dropped_slots: int
    rerouted_slots: int
    unserved_tokens: int
    partial_tokens: int
    gate_mass_retained_fraction: float
    worst_load_imbalance: float
    padded_slots: int
    idle_experts: int
    aux_load_balancing_loss: float
    transfer_bytes: int
    padded_bytes: int

    @property
    def dropped_slot_fraction(self) -> float:
        return self.dropped_slots / self.desired_slots

    @property
    def assigned_slot_fraction(self) -> float:
        return self.assigned_slots / self.desired_slots

    @property
    def unserved_token_fraction(self) -> float:
        return self.unserved_tokens / self.total_tokens

    @property
    def padded_slot_fraction(self) -> float:
        buffer = self.assigned_slots + self.padded_slots
        return self.padded_slots / buffer if buffer else 0.0


@dataclass(frozen=True)
class MoERoutingReport:
    passed: bool
    violations: tuple


@dataclass(frozen=True)
class MoERoutingContract:
    """Bounds a policy plan must satisfy, all optional."""

    min_gate_mass_retained_fraction: float = None
    max_dropped_slot_fraction: float = None
    max_unserved_token_fraction: float = None
    max_load_imbalance: float = None
    max_padded_slot_fraction: float = None
    max_assigned_slot_fraction: float = None
    max_aux_load_balancing_loss: float = None

    def __post_init__(self) -> None:
        bounds = (
            "min_gate_mass_retained_fraction",
            "max_dropped_slot_fraction",
            "max_unserved_token_fraction",
            "max_load_imbalance",
            "max_padded_slot_fraction",
            "max_assigned_slot_fraction",
            "max_aux_load_balancing_loss",
        )
        if all(getattr(self, name) is None for name in bounds):
            raise ValueError(
                "contract must bound at least one quantity")
        fractions = (
            "max_dropped_slot_fraction",
            "max_unserved_token_fraction",
            "max_padded_slot_fraction",
        )
        for name in bounds:
            value = getattr(self, name)
            if value is None:
                continue
            fraction = _to_fraction(name, value)
            if name in fractions and not 0 <= fraction <= 1:
                raise ValueError(
                    f"{name} must be between 0 and 1")
            if name not in fractions and fraction < 0:
                raise ValueError(f"{name} must not be negative")
            object.__setattr__(self, name, float(fraction))

    def check(self, plan: MoERoutingPlan) -> MoERoutingReport:
        violations = []
        bound = self.min_gate_mass_retained_fraction
        if (bound is not None
                and plan.gate_mass_retained_fraction < bound):
            violations.append(
                "min_gate_mass_retained_fraction: "
                f"{plan.gate_mass_retained_fraction:.4f} "
                f"below {bound:.4f}")
        upper = (
            ("max_dropped_slot_fraction",
             plan.dropped_slot_fraction),
            ("max_unserved_token_fraction",
             plan.unserved_token_fraction),
            ("max_load_imbalance", plan.worst_load_imbalance),
            ("max_padded_slot_fraction",
             plan.padded_slot_fraction),
            ("max_assigned_slot_fraction",
             plan.assigned_slot_fraction),
            ("max_aux_load_balancing_loss",
             plan.aux_load_balancing_loss),
        )
        for name, actual in upper:
            bound = getattr(self, name)
            if bound is not None and actual > bound:
                violations.append(
                    f"{name}: {actual:.4f} above {bound:.4f}")
        return MoERoutingReport(
            passed=not violations,
            violations=tuple(violations))


@dataclass(frozen=True)
class MoERoutingPolicyChoice:
    policy: str
    plan: MoERoutingPlan
    report: MoERoutingReport


@dataclass(frozen=True)
class RoutingVerification:
    verdict: str
    violations: tuple
    expected_assignments: tuple


def verify_routing(router_scores, assignments, *,
                   policy: str, top_k: int = 2,
                   capacity_factor=1.25,
                   min_tokens: int = 1) -> RoutingVerification:
    """Check one assignment against the stated policy.

    The verdict is ``unknown`` when the batch is shorter
    than ``min_tokens``, because thin evidence cannot
    distinguish policies.
    """
    _check_policy(policy)
    _check_int("top_k", top_k, positive=True)
    _check_int("min_tokens", min_tokens)
    scores = _validate_scores("router_scores", router_scores)
    tokens = len(scores)
    experts = len(scores[0])
    if top_k > experts:
        raise ValueError("top_k must not exceed num_experts")
    capacity = expert_capacity(
        tokens, experts, top_k, capacity_factor)
    expected = _assign(
        scores, policy, top_k=top_k, capacity=capacity)
    if tokens < min_tokens:
        return RoutingVerification(
            verdict="unknown", violations=(),
            expected_assignments=expected)
    try:
        supplied = tuple(tuple(pair) for pair in assignments)
    except TypeError:
        raise ValueError(
            "assignments must be a sequence of pairs") from None
    violations = []
    pairs = []
    for pair in supplied:
        if len(pair) != 2 or any(
                isinstance(v, bool) or not isinstance(v, int)
                for v in pair):
            violations.append(
                f"assignment {pair!r} is not a token, expert pair")
        else:
            pairs.append((pair[0], pair[1]))
    if len(set(pairs)) != len(pairs):
        violations.append("duplicate assignments")
    out_of_range = [
        pair for pair in pairs
        if not 0 <= pair[0] < tokens
        or not 0 <= pair[1] < experts]
    if out_of_range:
        violations.append(
            f"assignments out of range: {sorted(out_of_range)}")
    in_range = [pair for pair in pairs if pair not in out_of_range]
    loads = [0] * experts
    per_token = [0] * tokens
    for token, expert in in_range:
        loads[expert] += 1
        per_token[token] += 1
    if policy != "topk_unbounded":
        over = [e for e in range(experts) if loads[e] > capacity]
        if over:
            violations.append(
                f"experts over capacity {capacity}: {over}")
    if policy in _TOPK_POLICIES:
        over = [t for t in range(tokens) if per_token[t] > top_k]
        if over:
            violations.append(
                f"tokens over top_k {top_k}: {over}")
    if set(pairs) != set(expected):
        missing = sorted(set(expected) - set(pairs))
        extra = sorted(set(pairs) - set(expected))
        violations.append(
            "assignment does not match policy: "
            f"missing {missing}, extra {extra}")
    return RoutingVerification(
        verdict="fail" if violations else "pass",
        violations=tuple(violations),
        expected_assignments=expected)


class MoERoutingPlanner:
    """Replay routing policies over the same batches."""

    def __init__(self, *, top_k: int = 2,
                 capacity_factor=1.25) -> None:
        _check_int("top_k", top_k, positive=True)
        factor = _to_fraction("capacity_factor", capacity_factor)
        if factor <= 0:
            raise ValueError("capacity_factor must be positive")
        self.top_k = top_k
        self.capacity_factor = factor

    def plan_request(self, request: MoERoutingRequest,
                     policy: str) -> PlannedMoERouting:
        _check_policy(policy)
        scores = request.router_scores
        tokens = request.token_count
        experts = request.num_experts
        if self.top_k > experts:
            raise ValueError("top_k must not exceed num_experts")
        capacity = expert_capacity(
            tokens, experts, self.top_k, self.capacity_factor)
        assignments = _assign(
            scores, policy, top_k=self.top_k, capacity=capacity)
        loads = [0] * experts
        per_token = [0] * tokens
        for token, expert in assignments:
            loads[expert] += 1
            per_token[token] += 1
        desired = tokens * self.top_k
        assigned = len(assignments)
        topk_sets = [
            set(_ranked_experts(row)[:self.top_k]) for row in scores]
        rerouted = sum(
            1 for token, expert in assignments
            if expert not in topk_sets[token])
        topk_mass = sum(
            scores[token][expert]
            for token in range(tokens)
            for expert in topk_sets[token])
        assigned_mass = sum(
            scores[token][expert]
            for token, expert in assignments)
        if policy == "topk_unbounded":
            buffer = experts * max(loads)
        else:
            buffer = experts * capacity
        padded = buffer - assigned
        mean_prob = [
            sum(row[e] for row in scores) / tokens
            for e in range(experts)]
        if assigned:
            aux = experts * sum(
                loads[e] / assigned * mean_prob[e]
                for e in range(experts))
        else:
            aux = 0.0
        bytes_per_slot = request.activation_bytes_per_slot
        return PlannedMoERouting(
            name=request.name,
            policy=policy,
            assignments=assignments,
            expert_loads=tuple(loads),
            capacity_per_expert=capacity,
            token_count=tokens,
            desired_slots=desired,
            dropped_slots=max(0, desired - assigned),
            rerouted_slots=rerouted,
            unserved_tokens=sum(
                1 for count in per_token if count == 0),
            partial_tokens=sum(
                1 for count in per_token
                if 0 < count < self.top_k),
            gate_mass_retained_fraction=(
                assigned_mass / topk_mass if topk_mass else 0.0),
            load_imbalance=(
                float(Fraction(max(loads) * experts, desired))),
            padded_slots=padded,
            idle_experts=sum(1 for load in loads if load == 0),
            aux_load_balancing_loss=aux,
            transfer_bytes=assigned * bytes_per_slot,
            padded_bytes=padded * bytes_per_slot)

    def plan(self, requests, policy: str) -> MoERoutingPlan:
        _check_policy(policy)
        requests = tuple(requests)
        if not requests:
            raise ValueError("at least one request is required")
        planned = tuple(
            self.plan_request(request, policy)
            for request in requests)
        # Gate mass and the auxiliary loss aggregate weighted
        # by tokens, so a large batch counts for more than a
        # small one; imbalance reports the worst batch,
        # because the straggler batch sets the latency.
        total_tokens = sum(item.token_count for item in planned)
        gate = sum(
            item.gate_mass_retained_fraction * item.token_count
            for item in planned) / total_tokens
        aux = sum(
            item.aux_load_balancing_loss * item.token_count
            for item in planned) / total_tokens
        return MoERoutingPlan(
            policy=policy,
            requests=planned,
            total_tokens=total_tokens,
            desired_slots=sum(
                item.desired_slots for item in planned),
            assigned_slots=sum(
                item.assigned_slots for item in planned),
            dropped_slots=sum(
                item.dropped_slots for item in planned),
            rerouted_slots=sum(
                item.rerouted_slots for item in planned),
            unserved_tokens=sum(
                item.unserved_tokens for item in planned),
            partial_tokens=sum(
                item.partial_tokens for item in planned),
            gate_mass_retained_fraction=gate,
            worst_load_imbalance=max(
                item.load_imbalance for item in planned),
            padded_slots=sum(
                item.padded_slots for item in planned),
            idle_experts=sum(
                item.idle_experts for item in planned),
            aux_load_balancing_loss=aux,
            transfer_bytes=sum(
                item.transfer_bytes for item in planned),
            padded_bytes=sum(
                item.padded_bytes for item in planned))

    def choose_policy(self, requests, *,
                      contract: MoERoutingContract,
                      policies=MOE_ROUTING_POLICIES):
        """Return the best passing policy, or None.

        Highest gate mass retained wins, then fewest dropped
        slots, then fewest padded slots, then the earlier
        candidate.
        """
        best = None
        for policy in policies:
            plan = self.plan(requests, policy)
            report = contract.check(plan)
            if not report.passed:
                continue
            key = (plan.gate_mass_retained_fraction,
                   -plan.dropped_slots, -plan.padded_slots)
            if best is None or key > best[0]:
                best = (key, MoERoutingPolicyChoice(
                    policy=policy, plan=plan, report=report))
        return best[1] if best is not None else None
