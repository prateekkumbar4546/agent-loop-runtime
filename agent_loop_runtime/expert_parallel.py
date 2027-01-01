"""Expert parallel all to all routing contracts.

Expert parallelism places each mixture of experts expert on
one rank and moves tokens to the experts the router chose.
Every MoE layer then runs two all to all exchanges: dispatch
sends each token slot from its home rank to the rank holding
the chosen expert, and combine sends the expert output back
home. The exchange is where quiet corruption lives. If the
send counts one rank declares do not match the receive
counts its peers declare, a real collective either hangs or
reads a buffer nobody wrote. If a token is dispatched twice
it is computed twice and combined twice, which double counts
its gate weight. If it is never combined, its expert output
is lost and the residual stream carries on as if the expert
had said nothing. And the capacity cap that keeps one hot
expert from setting the step time converts overload into
dropped tokens, which is a quality decision that must be
counted, never silent.

This module makes those rules executable on a declared
snapshot. It is accounting and audit, not serving: no model,
no GPU, and no network. The caller declares the rank count,
the expert count, which rank holds each expert, one route
per token (its home rank and the experts the router chose),
a capacity factor, and the bytes one dispatched slot costs.
Capacity per expert is ``ceil(capacity_factor * desired
slots / experts)``. Three policies replay the same routes:

- ``unbounded``: every chosen slot is dispatched. Nothing
  is dropped and the hottest expert, and its rank, set the
  exchange and compute time.
- ``capacity_drop``: slots are admitted in token order up
  to the per expert cap. Overflow slots are dropped and
  counted, with unserved and partial tokens reported apart.
- ``capacity_reroute``: a slot whose expert is full moves
  to the least loaded expert with room that the token did
  not already choose. Rerouted slots are counted apart
  from dropped ones, and a slot drops only when every
  expert is full or already chosen.

Plans report desired, dispatched, dropped, and rerouted
slots, unserved and partial tokens, per expert and per rank
load, expert and rank imbalance against the mean desired
load, the send count matrix between rank pairs, local and
remote slots, remote fraction, dispatch and combine bytes
for remote slots, and padded slots against the capacity
buffer. ``ExpertParallelContract`` bounds dropped fraction,
unserved tokens, expert and rank imbalance, and remote
fraction, names every bound that broke, and rejects an
empty contract. Policy choice keeps passing policies and
picks the fewest dropped slots, then the lowest rank
imbalance, then the fewest remote slots, then the earlier
candidate, returning no policy when none pass.

``audit_all_to_all`` grades recorded dispatch, combine, and
drop records against the plan the stated policy should have
produced. Every dispatched slot must combine exactly once
back to its home rank, every dropped slot must carry an
explicit drop record, no slot may dispatch or combine
twice, records must name known tokens, experts, and ranks
with the source and destination the placement implies, per
expert dispatch must stay inside capacity under a capacity
policy, and declared send and receive count matrices, when
supplied, must agree with each other per rank pair and with
the records. Findings are structured with kind, token,
expert, and detail. The verdict is ``pass``, ``fail``, or
``unknown``: fewer records than a caller stated minimum is
thin evidence and reads ``unknown`` rather than passing by
vacuity, unless a finding already failed it.

Model limits, stated plainly:

- This grades a declared snapshot of routes, not a live
  collective. A route the caller never declared cannot be
  caught, and consistently wrong records that match a wrong
  declaration pass.
- Bytes are one declared figure per slot. There is no link
  bandwidth, latency, topology, message coalescing, or
  overlap with compute, so remote fraction and byte totals
  are a traffic gate, not a step time prediction.
- Rerouting sends a token to an expert the router did not
  choose. The plan counts those slots; it does not claim
  the substitute expert computes anything equivalent.
- One capacity for every expert and one layer at a time.
  Expert replication, redundant experts, shared experts,
  and sequence parallel token sharding are out of scope.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

EXPERT_PARALLEL_POLICIES = (
    "unbounded", "capacity_drop", "capacity_reroute")
RECORD_PHASES = ("dispatch", "combine", "drop")
EP_FINDING_KINDS = (
    "capacity_exceeded",
    "duplicate_combine",
    "duplicate_dispatch",
    "duplicate_drop",
    "false_drop",
    "missing_combine",
    "missing_dispatch",
    "send_recv_asymmetry",
    "silent_drop",
    "unexpected_combine",
    "unexpected_dispatch",
    "unknown_expert",
    "unknown_rank",
    "unknown_token",
    "wrong_destination",
    "wrong_source",
)
_EPS = 1e-9


def _check_int(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def _check_number(name, value, minimum, exclusive=False):
    if isinstance(value, bool) or not isinstance(
            value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if exclusive and not value > minimum:
        raise ValueError(f"{name} must exceed {minimum}")
    if not exclusive and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


@dataclass(frozen=True)
class TokenRoute:
    token_id: int
    home_rank: int
    experts: tuple

    def __post_init__(self):
        _check_int("token_id", self.token_id, 0)
        _check_int("home_rank", self.home_rank, 0)
        experts = tuple(self.experts)
        if not experts:
            raise ValueError("experts must not be empty")
        for expert in experts:
            _check_int("expert", expert, 0)
        if len(set(experts)) != len(experts):
            raise ValueError(
                "a token cannot choose one expert twice")
        object.__setattr__(self, "experts", experts)


@dataclass(frozen=True)
class ExpertParallelRequest:
    ranks: int
    experts: int
    routes: tuple
    capacity_factor: float = 1.25
    slot_bytes: int = 1
    placement: object = None

    def __post_init__(self):
        _check_int("ranks", self.ranks, 1)
        _check_int("experts", self.experts, 1)
        _check_number("capacity_factor",
                      self.capacity_factor, 0.0, exclusive=True)
        _check_int("slot_bytes", self.slot_bytes, 0)
        routes = tuple(self.routes)
        if not routes:
            raise ValueError("routes must not be empty")
        seen = set()
        for route in routes:
            if not isinstance(route, TokenRoute):
                raise ValueError("routes must be TokenRoute")
            if route.token_id in seen:
                raise ValueError(
                    f"duplicate token_id {route.token_id}")
            seen.add(route.token_id)
            if route.home_rank >= self.ranks:
                raise ValueError(
                    f"home_rank {route.home_rank} outside "
                    f"{self.ranks} declared ranks")
            for expert in route.experts:
                if expert >= self.experts:
                    raise ValueError(
                        f"expert {expert} outside "
                        f"{self.experts} declared experts")
        object.__setattr__(self, "routes", routes)
        if self.placement is None:
            # Contiguous blocks, as even as the counts allow.
            placement = tuple(
                min(self.ranks - 1,
                    expert * self.ranks // self.experts)
                for expert in range(self.experts))
        else:
            placement = tuple(self.placement)
            if len(placement) != self.experts:
                raise ValueError(
                    "placement must have one rank per expert")
            for rank in placement:
                _check_int("placement rank", rank, 0)
                if rank >= self.ranks:
                    raise ValueError(
                        f"placement rank {rank} outside "
                        f"{self.ranks} declared ranks")
        object.__setattr__(self, "placement", placement)

    @property
    def desired_slots(self) -> int:
        return sum(len(r.experts) for r in self.routes)

    @property
    def capacity_per_expert(self) -> int:
        return math.ceil(
            self.capacity_factor * self.desired_slots
            / self.experts)

    def expert_rank(self, expert: int) -> int:
        return self.placement[expert]

    def route_by_token(self) -> dict:
        return {r.token_id: r for r in self.routes}


@dataclass(frozen=True)
class PlannedSlot:
    token_id: int
    chosen_expert: int
    expert: int
    home_rank: int
    expert_rank: int
    rerouted: bool

    @property
    def remote(self) -> bool:
        return self.home_rank != self.expert_rank


@dataclass(frozen=True)
class ExpertParallelPlan:
    policy: str
    capacity_per_expert: int
    desired_slots: int
    dispatched: tuple
    dropped: tuple
    rerouted_slots: int
    unserved_tokens: int
    partial_tokens: int
    expert_load: tuple
    rank_load: tuple
    expert_imbalance: float
    rank_imbalance: float
    send_counts: tuple
    local_slots: int
    remote_slots: int
    remote_fraction: float
    dispatch_bytes: int
    combine_bytes: int
    padded_slots: int

    @property
    def dispatched_slots(self) -> int:
        return len(self.dispatched)

    @property
    def dropped_slots(self) -> int:
        return len(self.dropped)

    @property
    def dropped_fraction(self) -> float:
        if self.desired_slots == 0:
            return 0.0
        return self.dropped_slots / self.desired_slots

    @property
    def total_bytes(self) -> int:
        return self.dispatch_bytes + self.combine_bytes


class ExpertParallelPlanner:
    def __init__(self, request: ExpertParallelRequest):
        if not isinstance(request, ExpertParallelRequest):
            raise ValueError(
                "request must be an ExpertParallelRequest")
        self.request = request

    def plan(self, policy: str) -> ExpertParallelPlan:
        if policy not in EXPERT_PARALLEL_POLICIES:
            raise ValueError(f"unknown policy {policy!r}")
        req = self.request
        cap = req.capacity_per_expert
        load = [0] * req.experts
        dispatched = []
        dropped = []
        rerouted = 0
        served = {r.token_id: 0 for r in req.routes}
        for route in req.routes:
            chosen = set(route.experts)
            for expert in route.experts:
                target = expert
                was_rerouted = False
                if policy != "unbounded" and load[expert] >= cap:
                    if policy == "capacity_reroute":
                        candidates = [
                            e for e in range(req.experts)
                            if e not in chosen
                            and load[e] < cap]
                        if candidates:
                            target = min(
                                candidates,
                                key=lambda e: (load[e], e))
                            chosen.add(target)
                            was_rerouted = True
                        else:
                            target = None
                    else:
                        target = None
                if target is None:
                    dropped.append((route.token_id, expert))
                    continue
                load[target] += 1
                served[route.token_id] += 1
                if was_rerouted:
                    rerouted += 1
                dispatched.append(PlannedSlot(
                    token_id=route.token_id,
                    chosen_expert=expert,
                    expert=target,
                    home_rank=route.home_rank,
                    expert_rank=req.expert_rank(target),
                    rerouted=was_rerouted))
        rank_load = [0] * req.ranks
        send = [[0] * req.ranks for _ in range(req.ranks)]
        local = 0
        for slot in dispatched:
            rank_load[slot.expert_rank] += 1
            send[slot.home_rank][slot.expert_rank] += 1
            if not slot.remote:
                local += 1
        remote = len(dispatched) - local
        mean_expert = req.desired_slots / req.experts
        mean_rank = req.desired_slots / req.ranks
        unserved = sum(
            1 for r in req.routes if served[r.token_id] == 0)
        partial = sum(
            1 for r in req.routes
            if 0 < served[r.token_id] < len(r.experts))
        buffer = (max(load, default=0)
                  if policy == "unbounded" else cap)
        return ExpertParallelPlan(
            policy=policy,
            capacity_per_expert=cap,
            desired_slots=req.desired_slots,
            dispatched=tuple(dispatched),
            dropped=tuple(dropped),
            rerouted_slots=rerouted,
            unserved_tokens=unserved,
            partial_tokens=partial,
            expert_load=tuple(load),
            rank_load=tuple(rank_load),
            expert_imbalance=(
                max(load, default=0) / mean_expert
                if mean_expert else 0.0),
            rank_imbalance=(
                max(rank_load, default=0) / mean_rank
                if mean_rank else 0.0),
            send_counts=tuple(tuple(row) for row in send),
            local_slots=local,
            remote_slots=remote,
            remote_fraction=(
                remote / len(dispatched) if dispatched
                else 0.0),
            dispatch_bytes=remote * req.slot_bytes,
            combine_bytes=remote * req.slot_bytes,
            padded_slots=sum(
                max(0, buffer - n) for n in load),
        )

    def compare(self, contract):
        reports = tuple(
            contract.evaluate(self.plan(policy))
            for policy in EXPERT_PARALLEL_POLICIES)
        passing = [r for r in reports if r.passes]
        chosen = None
        if passing:
            chosen = min(
                passing,
                key=lambda r: (
                    r.plan.dropped_slots,
                    r.plan.rank_imbalance,
                    r.plan.remote_slots,
                    EXPERT_PARALLEL_POLICIES.index(
                        r.plan.policy))).plan.policy
        return ExpertParallelPolicyChoice(
            chosen=chosen, reports=reports)


@dataclass(frozen=True)
class ExpertParallelContract:
    max_dropped_fraction: object = None
    max_unserved_tokens: object = None
    max_expert_imbalance: object = None
    max_rank_imbalance: object = None
    max_remote_fraction: object = None

    def __post_init__(self):
        for name in ("max_dropped_fraction",
                     "max_remote_fraction"):
            value = getattr(self, name)
            if value is not None:
                _check_number(name, value, 0.0)
                if value > 1.0:
                    raise ValueError(f"{name} must be at most 1")
        if self.max_unserved_tokens is not None:
            _check_int("max_unserved_tokens",
                       self.max_unserved_tokens, 0)
        for name in ("max_expert_imbalance",
                     "max_rank_imbalance"):
            value = getattr(self, name)
            if value is not None:
                _check_number(name, value, 0.0, exclusive=True)
        if all(v is None for v in (
                self.max_dropped_fraction,
                self.max_unserved_tokens,
                self.max_expert_imbalance,
                self.max_rank_imbalance,
                self.max_remote_fraction)):
            raise ValueError("contract must bound something")

    def evaluate(self, plan) -> "ExpertParallelReport":
        violations = []
        checks = (
            ("dropped_fraction", plan.dropped_fraction,
             self.max_dropped_fraction),
            ("unserved_tokens", plan.unserved_tokens,
             self.max_unserved_tokens),
            ("expert_imbalance", plan.expert_imbalance,
             self.max_expert_imbalance),
            ("rank_imbalance", plan.rank_imbalance,
             self.max_rank_imbalance),
            ("remote_fraction", plan.remote_fraction,
             self.max_remote_fraction),
        )
        for name, value, bound in checks:
            if bound is not None and value > bound + _EPS:
                violations.append(
                    f"{name} {value} exceeds {bound}")
        return ExpertParallelReport(
            plan=plan, passes=not violations,
            violations=tuple(violations))


@dataclass(frozen=True)
class ExpertParallelReport:
    plan: ExpertParallelPlan
    passes: bool
    violations: tuple


@dataclass(frozen=True)
class ExpertParallelPolicyChoice:
    chosen: object
    reports: tuple


@dataclass(frozen=True)
class AllToAllRecord:
    phase: str
    token_id: int
    expert: int
    source_rank: int
    destination_rank: int

    def __post_init__(self):
        if self.phase not in RECORD_PHASES:
            raise ValueError(f"unknown phase {self.phase!r}")
        _check_int("token_id", self.token_id, 0)
        _check_int("expert", self.expert, 0)
        _check_int("source_rank", self.source_rank, 0)
        _check_int("destination_rank",
                   self.destination_rank, 0)


@dataclass(frozen=True)
class ExpertParallelFinding:
    kind: str
    token_id: object
    expert: object
    detail: str


@dataclass(frozen=True)
class ExpertParallelAudit:
    verdict: str
    findings: tuple
    records_seen: int
    dispatched_slots: int
    combined_slots: int
    dropped_slots: int

    def kinds(self) -> tuple:
        return tuple(f.kind for f in self.findings)


def _count_matrix(name, matrix, ranks):
    rows = tuple(tuple(row) for row in matrix)
    if len(rows) != ranks or any(
            len(row) != ranks for row in rows):
        raise ValueError(
            f"{name} must be a {ranks} by {ranks} matrix")
    for row in rows:
        for value in row:
            _check_int(name, value, 0)
    return rows


def audit_all_to_all(request, records, policy="capacity_drop",
                     declared_send_counts=None,
                     declared_recv_counts=None,
                     min_records=1) -> ExpertParallelAudit:
    if policy not in EXPERT_PARALLEL_POLICIES:
        raise ValueError(f"unknown policy {policy!r}")
    _check_int("min_records", min_records, 0)
    records = list(records)
    plan = ExpertParallelPlanner(request).plan(policy)
    expected_dispatch = {
        (s.token_id, s.expert): s for s in plan.dispatched}
    expected_drop = set(plan.dropped)
    routes = request.route_by_token()
    findings = []

    def add(kind, token_id, expert, detail):
        findings.append(ExpertParallelFinding(
            kind=kind, token_id=token_id, expert=expert,
            detail=detail))

    seen = {phase: {} for phase in RECORD_PHASES}
    valid = []
    for record in records:
        if record.token_id not in routes:
            add("unknown_token", record.token_id,
                record.expert,
                f"token {record.token_id} was not declared")
            continue
        if record.expert >= request.experts:
            add("unknown_expert", record.token_id,
                record.expert,
                f"expert {record.expert} outside "
                f"{request.experts} declared experts")
            continue
        if (record.source_rank >= request.ranks
                or record.destination_rank >= request.ranks):
            add("unknown_rank", record.token_id,
                record.expert,
                f"ranks {record.source_rank} to "
                f"{record.destination_rank} outside "
                f"{request.ranks} declared ranks")
            continue
        key = (record.token_id, record.expert)
        if key in seen[record.phase]:
            add(f"duplicate_{record.phase}",
                record.token_id, record.expert,
                f"second {record.phase} record for this "
                "token and expert")
            continue
        seen[record.phase][key] = record
        valid.append(record)
        route = routes[record.token_id]
        expert_rank = request.expert_rank(record.expert)
        if record.phase == "dispatch":
            if record.source_rank != route.home_rank:
                add("wrong_source", record.token_id,
                    record.expert,
                    f"dispatch leaves rank "
                    f"{record.source_rank}, token lives on "
                    f"rank {route.home_rank}")
            if record.destination_rank != expert_rank:
                add("wrong_destination", record.token_id,
                    record.expert,
                    f"dispatch lands on rank "
                    f"{record.destination_rank}, expert "
                    f"{record.expert} lives on rank "
                    f"{expert_rank}")
        elif record.phase == "combine":
            if record.source_rank != expert_rank:
                add("wrong_source", record.token_id,
                    record.expert,
                    f"combine leaves rank "
                    f"{record.source_rank}, expert "
                    f"{record.expert} lives on rank "
                    f"{expert_rank}")
            if record.destination_rank != route.home_rank:
                add("wrong_destination", record.token_id,
                    record.expert,
                    f"combine lands on rank "
                    f"{record.destination_rank}, token "
                    f"lives on rank {route.home_rank}")

    for key in seen["dispatch"]:
        if key not in expected_dispatch:
            add("unexpected_dispatch", key[0], key[1],
                "dispatched slot the policy did not admit, "
                "so it was dropped, rerouted, or never "
                "chosen")
    for key in expected_dispatch:
        if key not in seen["dispatch"]:
            add("missing_dispatch", key[0], key[1],
                "admitted slot with no dispatch record")
        if key not in seen["combine"]:
            add("missing_combine", key[0], key[1],
                "dispatched slot never combined back home")
    for key in seen["combine"]:
        if key not in expected_dispatch:
            add("unexpected_combine", key[0], key[1],
                "combine record for a slot that was not "
                "admitted")
    for key in expected_drop:
        if key not in seen["drop"]:
            add("silent_drop", key[0], key[1],
                "dropped slot with no drop record, so the "
                "drop is silent")
    for key in seen["drop"]:
        if key not in expected_drop:
            add("false_drop", key[0], key[1],
                "drop record for a slot the policy admitted")

    if policy != "unbounded":
        per_expert = [0] * request.experts
        for _, expert in seen["dispatch"]:
            per_expert[expert] += 1
        for expert, count in enumerate(per_expert):
            if count > plan.capacity_per_expert:
                add("capacity_exceeded", None, expert,
                    f"expert {expert} dispatched {count} "
                    f"slots against a cap of "
                    f"{plan.capacity_per_expert}")

    if (declared_send_counts is not None
            or declared_recv_counts is not None):
        if (declared_send_counts is None
                or declared_recv_counts is None):
            raise ValueError(
                "declared send and receive counts must be "
                "supplied together")
        send = _count_matrix(
            "declared_send_counts", declared_send_counts,
            request.ranks)
        recv = _count_matrix(
            "declared_recv_counts", declared_recv_counts,
            request.ranks)
        actual = [[0] * request.ranks
                  for _ in range(request.ranks)]
        for record in valid:
            if record.phase == "dispatch":
                actual[record.source_rank][
                    record.destination_rank] += 1
        for src in range(request.ranks):
            for dst in range(request.ranks):
                if send[src][dst] != recv[dst][src]:
                    add("send_recv_asymmetry", None, None,
                        f"rank {src} declares sending "
                        f"{send[src][dst]} slots to rank "
                        f"{dst}, rank {dst} declares "
                        f"receiving {recv[dst][src]} from "
                        f"rank {src}")
                elif send[src][dst] != actual[src][dst]:
                    add("send_recv_asymmetry", None, None,
                        f"declared {send[src][dst]} slots "
                        f"from rank {src} to rank {dst} "
                        f"against {actual[src][dst]} "
                        "dispatch records")

    if findings:
        verdict = "fail"
    elif len(valid) < min_records:
        verdict = "unknown"
    else:
        verdict = "pass"
    return ExpertParallelAudit(
        verdict=verdict,
        findings=tuple(findings),
        records_seen=len(valid),
        dispatched_slots=len(seen["dispatch"]),
        combined_slots=len(seen["combine"]),
        dropped_slots=len(seen["drop"]),
    )
