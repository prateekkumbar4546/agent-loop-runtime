"""Fully sharded data parallel (FSDP) sharding contracts.

Sharding trades memory for communication. Replicating
parameters, gradients, and optimizer state on every rank
costs no parameter communication, but the replicated
state is usually the largest resident term in training.
Sharding gradients and optimizer state removes two of
the three terms and replaces a gradient allreduce with
a reduce-scatter. Sharding parameters as well removes
the last replicated term, but then every unit must be
all-gathered back to full size before its forward
compute, and again before its backward compute when
the gathered copy is freed after forward (resharding).
Whether that trade pays depends on three declared
quantities: how large the units are, how much compute
each unit carries to hide a gather behind, and how
deep gather prefetch runs. A gather that finishes
after the compute that needs it is exposed time on the
step, and a prefetched gather is resident memory, so
prefetch depth moves cost between the clock and the
memory peak rather than removing it. Hybrid sharding
shards inside a group and replicates across groups,
which caps the saving at the group size but keeps
gathers on the faster intra group links a caller
declares through the same bandwidth term.

This module makes those rules executable on declared
records. It is accounting and audit, not training: no
model, no tensors, no GPU, and no collective library.
The caller declares units in forward order, each with
an element count, forward and backward compute times,
bytes per element for parameters, gradients, and
optimizer state, saved activation bytes, and whether
the unit trains. Four policies replay the same units:

- ``no_shard``: parameters, gradients, and optimizer
  state replicated; gradients allreduced.
- ``shard_grad_op``: parameters replicated, gradients
  and optimizer state sharded across all ranks;
  gradients reduce-scattered.
- ``full_shard``: parameters, gradients, and optimizer
  state sharded across all ranks; parameters
  all-gathered per unit, gradients reduce-scattered.
- ``hybrid_shard``: sharding inside a declared group,
  replication across groups; parameters all-gathered
  inside the group, gradients reduce-scattered inside
  the group and then allreduced across replica groups.

Shard sizes round up, so padding elements are resident
and reported. Plans report persistent bytes per rank
split by parameter, gradient, and optimizer shards,
the transient gathered buffer peak under the declared
prefetch depth and reshard setting, saved activation
peak, total peak bytes per rank, padding, memory saved
against the replicated plan, moved communication bytes
per rank, collective count, a serialized communication
schedule beside the compute stream, step time, exposed
communication, and overlap. A gather for a unit may
start ``prefetch_depth`` units early, gradient
communication for a unit starts no earlier than the
end of its backward compute and overlaps later
backward units, and both streams are serialized.
``FsdpContract`` bounds peak bytes, exposed time, step
time, moved bytes, and overlap fraction, names every
broken bound, and rejects an empty contract. Policy
choice keeps passing policies and picks the lowest
step time, then the lowest peak, then the earlier
candidate, returning no policy when none pass, which
is the usual shape of the decision: a memory cap
forces sharding, then speed decides among the layouts
that fit.

``audit_fsdp_events`` grades recorded collective
completions against the declared units and a stated
policy. Every expected collective must complete exactly
once per rank with the declared moved byte count, a
gather must complete no later than the start of the
compute that needs the full parameters, gradient
communication must not complete before the backward
compute that produces the gradient ends, a hybrid
replica allreduce must not complete before the
reduce-scatter that produced its shard, sequence
numbers on a rank must be a gap free order, and the
collective order must agree across ranks, because
collectives issued in different orders on different
ranks can match the wrong partners and hang or
silently average the wrong buffers. A backward gather
recorded under a no reshard setting, or a gather under
a policy that never shards parameters, is an
unexpected phase. Findings are structured with kind,
rank, unit, phase, and detail. The verdict is
``pass``, ``fail``, or ``unknown``: fewer records than
a caller stated minimum is thin evidence and reads
``unknown`` rather than passing by vacuity, unless a
finding already failed it.

Model limits, stated plainly:

- This grades declared unit sizes and compute times,
  not a real model. A unit the caller never declared
  cannot be caught, and compute times are inputs, not
  predictions. Mixed precision master weights, gradient
  accumulation with synchronization suppression, and
  communication hooks such as compression are folded
  into the declared bytes per element or out of scope.
- Communication is one serialized stream with a ring
  byte term and a fixed latency per collective. There
  is no topology, so hybrid sharding gets no faster
  intra group link unless the caller declares one
  bandwidth for the whole plan, and there is no compute
  slowdown from communication contention.
- The gathered buffer holds the current unit plus
  ``prefetch_depth`` prefetched units, or every unit
  when resharding is off. Real allocators reuse and
  fragment buffers, and activation checkpointing,
  offloaded optimizer state, and uneven unit sizes
  across ranks are out of scope.
- One step at a time. Checkpoint writing, elastic
  membership changes, and uneven inputs across ranks
  are out of scope.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

FSDP_POLICIES = (
    "no_shard",
    "shard_grad_op",
    "full_shard",
    "hybrid_shard",
)
FSDP_PHASES = (
    "all_gather_forward",
    "all_gather_backward",
    "reduce_scatter",
    "allreduce",
)
FSDP_FINDING_KINDS = (
    "duplicate_event",
    "duplicate_sequence",
    "late_gather",
    "missing_event",
    "order_mismatch",
    "out_of_order_phase",
    "premature_grad_comm",
    "sequence_gap",
    "unexpected_phase",
    "unknown_rank",
    "unknown_unit",
    "wrong_bytes",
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


def _ceil_div(value, divisor):
    return -(-value // divisor)


@dataclass(frozen=True)
class FsdpUnit:
    name: str
    numel: int
    forward_seconds: float
    backward_seconds: float
    param_bytes_per_element: int = 2
    grad_bytes_per_element: int = 2
    optimizer_bytes_per_element: int = 12
    activation_bytes: int = 0
    requires_grad: bool = True

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty string")
        _check_int("numel", self.numel, 1)
        _check_number("forward_seconds",
                      self.forward_seconds, 0.0)
        _check_number("backward_seconds",
                      self.backward_seconds, 0.0)
        for name in ("param_bytes_per_element",
                     "grad_bytes_per_element",
                     "optimizer_bytes_per_element"):
            _check_int(name, getattr(self, name), 1)
        _check_int("activation_bytes", self.activation_bytes, 0)
        if not isinstance(self.requires_grad, bool):
            raise ValueError("requires_grad must be a bool")


@dataclass(frozen=True)
class FsdpRequest:
    units: tuple
    world_size: int
    bandwidth_bytes_per_second: float
    latency_seconds: float = 0.0
    hybrid_group_size: object = None
    prefetch_depth: int = 1
    reshard_after_forward: bool = True

    def __post_init__(self):
        units = tuple(self.units)
        if not units:
            raise ValueError("units must not be empty")
        for unit in units:
            if not isinstance(unit, FsdpUnit):
                raise ValueError("units must be FsdpUnit")
        names = [u.name for u in units]
        if len(set(names)) != len(names):
            raise ValueError("unit names must be unique")
        object.__setattr__(self, "units", units)
        _check_int("world_size", self.world_size, 1)
        _check_number("bandwidth_bytes_per_second",
                      self.bandwidth_bytes_per_second,
                      0.0, exclusive=True)
        _check_number("latency_seconds",
                      self.latency_seconds, 0.0)
        if self.hybrid_group_size is not None:
            _check_int("hybrid_group_size",
                       self.hybrid_group_size, 1)
            if self.hybrid_group_size > self.world_size:
                raise ValueError(
                    "hybrid_group_size must not exceed "
                    "world_size")
            if self.world_size % self.hybrid_group_size:
                raise ValueError(
                    "hybrid_group_size must divide world_size")
        _check_int("prefetch_depth", self.prefetch_depth, 0)
        if not isinstance(self.reshard_after_forward, bool):
            raise ValueError(
                "reshard_after_forward must be a bool")

    @property
    def group_size(self) -> int:
        if self.hybrid_group_size is not None:
            return self.hybrid_group_size
        return self.world_size

    @property
    def replica_groups(self) -> int:
        return self.world_size // self.group_size


@dataclass(frozen=True)
class PlannedFsdpUnit:
    name: str
    shard_numel: int
    padded_numel: int
    padding_numel: int
    param_shard_bytes: int
    grad_shard_bytes: int
    optimizer_shard_bytes: int
    gathered_bytes: int
    forward_start_seconds: float
    forward_end_seconds: float
    backward_start_seconds: float
    backward_end_seconds: float
    gather_forward_finish_seconds: object
    gather_backward_finish_seconds: object
    grad_comm_finish_seconds: tuple


@dataclass(frozen=True)
class FsdpPlan:
    policy: str
    units: tuple
    shard_divisor: int
    replica_groups: int
    persistent_bytes_per_rank: int
    param_shard_bytes_per_rank: int
    grad_shard_bytes_per_rank: int
    optimizer_shard_bytes_per_rank: int
    transient_peak_bytes: int
    activation_peak_bytes: int
    peak_bytes_per_rank: int
    padding_numel: int
    memory_saved_fraction: float
    comm_bytes_per_rank: float
    collective_count: int
    total_comm_seconds: float
    compute_seconds: float
    step_seconds: float
    exposed_seconds: float
    overlap_fraction: float


@dataclass(frozen=True)
class FsdpReport:
    plan: FsdpPlan
    passes: bool
    violations: tuple


@dataclass(frozen=True)
class FsdpPolicyChoice:
    chosen: object
    reports: tuple


class FsdpPlanner:
    def __init__(self, request: FsdpRequest):
        if not isinstance(request, FsdpRequest):
            raise ValueError("request must be a FsdpRequest")
        self.request = request

    def _layout(self, policy):
        req = self.request
        world = req.world_size
        if policy == "no_shard":
            return 1, 1, False
        if policy == "shard_grad_op":
            return 1, world, False
        if policy == "full_shard":
            return world, world, True
        return req.group_size, req.group_size, True

    def _duration(self, moved_bytes, participants):
        if participants <= 1 or moved_bytes <= 0:
            return 0.0
        return (self.request.latency_seconds
                + moved_bytes
                / self.request.bandwidth_bytes_per_second)

    def _expected(self, policy):
        """Per unit moved bytes by phase, before timing."""
        req = self.request
        param_div, grad_div, gathers = self._layout(policy)
        rows = []
        for unit in req.units:
            param_shard_numel = _ceil_div(unit.numel, param_div)
            grad_shard_numel = _ceil_div(unit.numel, grad_div)
            param_shard = (param_shard_numel
                           * unit.param_bytes_per_element)
            grad_shard = (grad_shard_numel
                          * unit.grad_bytes_per_element
                          if unit.requires_grad else 0)
            optimizer_shard = (grad_shard_numel
                               * unit.optimizer_bytes_per_element
                               if unit.requires_grad else 0)
            gathered = (param_shard_numel * param_div
                        * unit.param_bytes_per_element
                        if gathers else 0)
            phases = {}
            if gathers:
                moved = gathered - param_shard
                phases["all_gather_forward"] = (
                    moved, self._duration(moved, param_div))
                if req.reshard_after_forward:
                    phases["all_gather_backward"] = (
                        moved,
                        self._duration(moved, param_div))
            if unit.requires_grad:
                if policy == "no_shard":
                    full = (unit.numel
                            * unit.grad_bytes_per_element)
                    ring = (2.0 * (req.world_size - 1)
                            / req.world_size
                            if req.world_size > 1 else 0.0)
                    moved = ring * full
                    phases["allreduce"] = (
                        moved,
                        self._duration(moved, req.world_size))
                else:
                    padded_grad = (grad_shard_numel * grad_div
                                   * unit.grad_bytes_per_element)
                    moved = padded_grad - grad_shard
                    phases["reduce_scatter"] = (
                        moved, self._duration(moved, grad_div))
                    if policy == "hybrid_shard" \
                            and req.replica_groups > 1:
                        ring = (2.0 * (req.replica_groups - 1)
                                / req.replica_groups)
                        moved = ring * grad_shard
                        phases["allreduce"] = (
                            moved,
                            self._duration(
                                moved, req.replica_groups))
            rows.append({
                "unit": unit,
                "param_shard_numel": param_shard_numel,
                "param_shard": param_shard,
                "grad_shard": grad_shard,
                "optimizer_shard": optimizer_shard,
                "gathered": gathered,
                "phases": phases,
            })
        return rows

    def plan(self, policy: str) -> FsdpPlan:
        if policy not in FSDP_POLICIES:
            raise ValueError(f"unknown policy {policy!r}")
        req = self.request
        param_div, grad_div, gathers = self._layout(policy)
        rows = self._expected(policy)
        depth = req.prefetch_depth

        # Forward: gathers on the communication stream,
        # compute on its own stream. A gather may start
        # depth units early; depth zero releases it only
        # when compute reaches the unit.
        comm_clock = 0.0
        compute_clock = 0.0
        total_comm = 0.0
        comm_bytes = 0.0
        collectives = 0
        forward_starts = []
        for index, row in enumerate(rows):
            unit = row["unit"]
            gather_finish = None
            if "all_gather_forward" in row["phases"]:
                moved, duration = row["phases"][
                    "all_gather_forward"]
                if depth == 0:
                    release = compute_clock
                elif index - depth >= 0:
                    release = forward_starts[index - depth]
                else:
                    release = 0.0
                gather_finish = max(comm_clock, release) \
                    + duration
                comm_clock = gather_finish
                total_comm += duration
                comm_bytes += moved
                collectives += 1
            start = max(compute_clock,
                        gather_finish or 0.0)
            forward_starts.append(start)
            row["forward_start"] = start
            row["forward_end"] = start + unit.forward_seconds
            row["gather_forward_finish"] = gather_finish
            compute_clock = row["forward_end"]

        # Backward in reverse unit order. The re-gather
        # for a unit and the gradient communication of
        # the previous backward unit compete for the one
        # communication stream; whichever is released
        # first is scheduled first.
        backward_starts = []
        pending_grad = None
        for position, row in enumerate(reversed(rows)):
            unit = row["unit"]
            gather = row["phases"].get("all_gather_backward")
            if gather is None:
                release = None
            elif depth == 0:
                release = compute_clock
            elif position - depth >= 0:
                release = backward_starts[position - depth]
            else:
                release = compute_clock if position == 0 \
                    else backward_starts[0]
            def schedule_grad(pending):
                nonlocal comm_clock, total_comm
                nonlocal comm_bytes, collectives
                if pending is None:
                    return
                prow, prelease = pending
                finishes = []
                for phase in ("reduce_scatter", "allreduce"):
                    if phase not in prow["phases"]:
                        continue
                    moved, duration = prow["phases"][phase]
                    finish = max(comm_clock, prelease) \
                        + duration
                    comm_clock = finish
                    total_comm += duration
                    comm_bytes += moved
                    collectives += 1
                    finishes.append(finish)
                prow["grad_finishes"] = tuple(finishes)

            if pending_grad is not None and (
                    release is None
                    or pending_grad[1] <= release):
                schedule_grad(pending_grad)
                pending_grad = None
            gather_finish = None
            if gather is not None:
                moved, duration = gather
                gather_finish = max(comm_clock, release) \
                    + duration
                comm_clock = gather_finish
                total_comm += duration
                comm_bytes += moved
                collectives += 1
            if pending_grad is not None:
                schedule_grad(pending_grad)
                pending_grad = None
            start = max(compute_clock,
                        gather_finish or 0.0)
            backward_starts.append(start)
            row["backward_start"] = start
            row["backward_end"] = start \
                + unit.backward_seconds
            row["gather_backward_finish"] = gather_finish
            compute_clock = row["backward_end"]
            if any(phase in row["phases"] for phase in
                   ("reduce_scatter", "allreduce")):
                pending_grad = (row, row["backward_end"])
            else:
                row["grad_finishes"] = ()
        if pending_grad is not None:
            prow, prelease = pending_grad
            finishes = []
            for phase in ("reduce_scatter", "allreduce"):
                if phase not in prow["phases"]:
                    continue
                moved, duration = prow["phases"][phase]
                finish = max(comm_clock, prelease) + duration
                comm_clock = finish
                total_comm += duration
                comm_bytes += moved
                collectives += 1
                finishes.append(finish)
            prow["grad_finishes"] = tuple(finishes)

        step = max(compute_clock, comm_clock)
        compute_total = sum(
            u.forward_seconds + u.backward_seconds
            for u in req.units)
        exposed = max(0.0, step - compute_total)
        if exposed < 1e-12:
            exposed = 0.0
        overlap = (1.0 - exposed / total_comm
                   if total_comm > 0 else 1.0)
        overlap = min(1.0, max(0.0, overlap))

        param_shard_total = sum(r["param_shard"] for r in rows)
        grad_shard_total = sum(r["grad_shard"] for r in rows)
        optimizer_total = sum(
            r["optimizer_shard"] for r in rows)
        persistent = (param_shard_total + grad_shard_total
                      + optimizer_total)
        activation_peak = sum(
            u.activation_bytes for u in req.units)
        if not gathers:
            transient_peak = 0
            peak = persistent + activation_peak
        elif not req.reshard_after_forward:
            transient_peak = sum(r["gathered"] for r in rows)
            peak = (persistent + transient_peak
                    + activation_peak)
        else:
            window = depth + 1
            transient_peak = 0
            peak = persistent
            saved = 0
            for index, row in enumerate(rows):
                saved += row["unit"].activation_bytes
                held = sum(
                    r["gathered"]
                    for r in rows[index:index + window])
                transient_peak = max(transient_peak, held)
                peak = max(peak, persistent + held + saved)
            remaining = activation_peak
            for index in range(len(rows) - 1, -1, -1):
                held = sum(
                    r["gathered"] for r in rows[
                        max(0, index - window + 1):index + 1])
                transient_peak = max(transient_peak, held)
                peak = max(
                    peak, persistent + held + remaining)
                remaining -= rows[index][
                    "unit"].activation_bytes
        padding = sum(
            r["param_shard_numel"] * param_div
            - r["unit"].numel for r in rows)
        planned = tuple(PlannedFsdpUnit(
            name=r["unit"].name,
            shard_numel=r["param_shard_numel"],
            padded_numel=r["param_shard_numel"] * param_div,
            padding_numel=(r["param_shard_numel"] * param_div
                           - r["unit"].numel),
            param_shard_bytes=r["param_shard"],
            grad_shard_bytes=r["grad_shard"],
            optimizer_shard_bytes=r["optimizer_shard"],
            gathered_bytes=r["gathered"],
            forward_start_seconds=r["forward_start"],
            forward_end_seconds=r["forward_end"],
            backward_start_seconds=r["backward_start"],
            backward_end_seconds=r["backward_end"],
            gather_forward_finish_seconds=r[
                "gather_forward_finish"],
            gather_backward_finish_seconds=r[
                "gather_backward_finish"],
            grad_comm_finish_seconds=r["grad_finishes"],
        ) for r in rows)
        if policy == "no_shard":
            saved_fraction = 0.0
        else:
            baseline = self.plan("no_shard")
            saved_fraction = (
                1.0 - peak / baseline.peak_bytes_per_rank
                if baseline.peak_bytes_per_rank else 0.0)
        return FsdpPlan(
            policy=policy,
            units=planned,
            shard_divisor=grad_div,
            replica_groups=(req.replica_groups
                            if policy == "hybrid_shard"
                            else 1),
            persistent_bytes_per_rank=persistent,
            param_shard_bytes_per_rank=param_shard_total,
            grad_shard_bytes_per_rank=grad_shard_total,
            optimizer_shard_bytes_per_rank=optimizer_total,
            transient_peak_bytes=transient_peak,
            activation_peak_bytes=activation_peak,
            peak_bytes_per_rank=peak,
            padding_numel=padding,
            memory_saved_fraction=saved_fraction,
            comm_bytes_per_rank=comm_bytes,
            collective_count=collectives,
            total_comm_seconds=total_comm,
            compute_seconds=compute_total,
            step_seconds=step,
            exposed_seconds=exposed,
            overlap_fraction=overlap,
        )

    def compare(self, contract):
        reports = tuple(
            contract.evaluate(self.plan(policy))
            for policy in FSDP_POLICIES)
        passing = [r for r in reports if r.passes]
        chosen = None
        if passing:
            chosen = min(
                passing,
                key=lambda r: (
                    r.plan.step_seconds,
                    r.plan.peak_bytes_per_rank,
                    FSDP_POLICIES.index(
                        r.plan.policy))).plan.policy
        return FsdpPolicyChoice(
            chosen=chosen, reports=reports)


@dataclass(frozen=True)
class FsdpContract:
    max_peak_bytes_per_rank: object = None
    max_exposed_seconds: object = None
    max_step_seconds: object = None
    max_comm_bytes_per_rank: object = None
    min_overlap_fraction: object = None

    def __post_init__(self):
        for name in ("max_exposed_seconds",
                     "max_step_seconds",
                     "max_comm_bytes_per_rank"):
            value = getattr(self, name)
            if value is not None:
                _check_number(name, value, 0.0)
        if self.max_peak_bytes_per_rank is not None:
            _check_int("max_peak_bytes_per_rank",
                       self.max_peak_bytes_per_rank, 0)
        if self.min_overlap_fraction is not None:
            _check_number("min_overlap_fraction",
                          self.min_overlap_fraction, 0.0)
            if self.min_overlap_fraction > 1.0:
                raise ValueError(
                    "min_overlap_fraction must be at most 1")
        if all(v is None for v in (
                self.max_peak_bytes_per_rank,
                self.max_exposed_seconds,
                self.max_step_seconds,
                self.max_comm_bytes_per_rank,
                self.min_overlap_fraction)):
            raise ValueError("contract must bound something")

    def evaluate(self, plan) -> FsdpReport:
        violations = []
        if self.max_peak_bytes_per_rank is not None and \
                plan.peak_bytes_per_rank \
                > self.max_peak_bytes_per_rank:
            violations.append(
                f"peak_bytes_per_rank "
                f"{plan.peak_bytes_per_rank} exceeds "
                f"{self.max_peak_bytes_per_rank}")
        if self.max_exposed_seconds is not None and \
                plan.exposed_seconds \
                > self.max_exposed_seconds + _EPS:
            violations.append(
                f"exposed_seconds {plan.exposed_seconds} "
                f"exceeds {self.max_exposed_seconds}")
        if self.max_step_seconds is not None and \
                plan.step_seconds \
                > self.max_step_seconds + _EPS:
            violations.append(
                f"step_seconds {plan.step_seconds} exceeds "
                f"{self.max_step_seconds}")
        if self.max_comm_bytes_per_rank is not None and \
                plan.comm_bytes_per_rank \
                > self.max_comm_bytes_per_rank + _EPS:
            violations.append(
                f"comm_bytes_per_rank "
                f"{plan.comm_bytes_per_rank} exceeds "
                f"{self.max_comm_bytes_per_rank}")
        if self.min_overlap_fraction is not None and \
                plan.overlap_fraction \
                < self.min_overlap_fraction - _EPS:
            violations.append(
                f"overlap_fraction {plan.overlap_fraction} "
                f"below {self.min_overlap_fraction}")
        return FsdpReport(
            plan=plan, passes=not violations,
            violations=tuple(violations))


@dataclass(frozen=True)
class FsdpEventRecord:
    rank: int
    unit: str
    phase: str
    sequence: int
    completed_at_seconds: float
    bytes: float

    def __post_init__(self):
        _check_int("rank", self.rank, 0)
        if not isinstance(self.unit, str) or not self.unit:
            raise ValueError("unit must be a non-empty string")
        if self.phase not in FSDP_PHASES:
            raise ValueError(f"unknown phase {self.phase!r}")
        _check_int("sequence", self.sequence, 0)
        _check_number("completed_at_seconds",
                      self.completed_at_seconds, 0.0)
        _check_number("bytes", self.bytes, 0.0)


@dataclass(frozen=True)
class FsdpFinding:
    kind: str
    rank: object
    unit: object
    phase: object
    detail: str


@dataclass(frozen=True)
class FsdpAudit:
    verdict: str
    findings: tuple
    records_seen: int
    expected_events: int
    ranks_seen: int

    def kinds(self) -> tuple:
        return tuple(f.kind for f in self.findings)


def audit_fsdp_events(request, policy, records,
                      min_records=1) -> FsdpAudit:
    """Grade recorded collective completions."""
    _check_int("min_records", min_records, 0)
    planner = FsdpPlanner(request)
    plan = planner.plan(policy)
    rows = planner._expected(policy)
    expected = {}
    for row, planned in zip(rows, plan.units):
        for phase, (moved, _duration) in row["phases"].items():
            expected[(planned.name, phase)] = (
                moved, planned)
    findings = []

    def add(kind, rank, unit, phase, detail):
        findings.append(FsdpFinding(
            kind=kind, rank=rank, unit=unit, phase=phase,
            detail=detail))

    known_units = {u.name for u in request.units}
    seen = {}
    valid = []
    for record in records:
        if not isinstance(record, FsdpEventRecord):
            raise ValueError(
                "records must be FsdpEventRecord")
        if record.rank >= request.world_size:
            add("unknown_rank", record.rank, record.unit,
                record.phase,
                f"rank {record.rank} is outside the "
                f"declared world of {request.world_size}")
            continue
        if record.unit not in known_units:
            add("unknown_unit", record.rank, record.unit,
                record.phase,
                f"unit {record.unit!r} was never declared")
            continue
        key = (record.rank, record.unit, record.phase)
        if key in seen:
            add("duplicate_event", record.rank, record.unit,
                record.phase,
                f"second {record.phase} completion for "
                f"unit {record.unit} on rank {record.rank}")
            continue
        seen[key] = record
        valid.append(record)
        if (record.unit, record.phase) not in expected:
            add("unexpected_phase", record.rank, record.unit,
                record.phase,
                f"{record.phase} for unit {record.unit} is "
                f"not part of the {policy} layout")
            continue
        moved, planned = expected[(record.unit, record.phase)]
        if abs(record.bytes - moved) > max(0.5, moved * 1e-9):
            add("wrong_bytes", record.rank, record.unit,
                record.phase,
                f"recorded {record.bytes} bytes, "
                f"{record.phase} for unit {record.unit} "
                f"moves {moved} bytes per rank")
        if record.phase == "all_gather_forward":
            deadline = planned.forward_start_seconds
            if record.completed_at_seconds > deadline + _EPS:
                add("late_gather", record.rank, record.unit,
                    record.phase,
                    f"gather completed at "
                    f"{record.completed_at_seconds} after "
                    f"forward compute for unit "
                    f"{record.unit} started at {deadline}")
        elif record.phase == "all_gather_backward":
            deadline = planned.backward_start_seconds
            if record.completed_at_seconds > deadline + _EPS:
                add("late_gather", record.rank, record.unit,
                    record.phase,
                    f"gather completed at "
                    f"{record.completed_at_seconds} after "
                    f"backward compute for unit "
                    f"{record.unit} started at {deadline}")
        elif record.completed_at_seconds \
                < planned.backward_end_seconds - _EPS:
            add("premature_grad_comm", record.rank,
                record.unit, record.phase,
                f"{record.phase} completed at "
                f"{record.completed_at_seconds} before "
                f"backward compute for unit {record.unit} "
                f"ended at {planned.backward_end_seconds}")
    for (unit, phase) in expected:
        for rank in range(request.world_size):
            if (rank, unit, phase) not in seen:
                add("missing_event", rank, unit, phase,
                    f"{phase} for unit {unit} never "
                    f"completed on rank {rank}")
    for (rank, unit, phase), record in seen.items():
        if phase != "allreduce":
            continue
        scatter = seen.get((rank, unit, "reduce_scatter"))
        if scatter is not None and \
                record.completed_at_seconds \
                < scatter.completed_at_seconds - _EPS:
            add("out_of_order_phase", rank, unit, phase,
                f"replica allreduce for unit {unit} "
                f"completed at "
                f"{record.completed_at_seconds} before "
                f"the reduce-scatter that produced its "
                f"shard completed at "
                f"{scatter.completed_at_seconds}")
    by_rank = {}
    for record in valid:
        by_rank.setdefault(record.rank, []).append(record)
    orders = {}
    for rank, rank_records in by_rank.items():
        sequences = [r.sequence for r in rank_records]
        if len(set(sequences)) != len(sequences):
            add("duplicate_sequence", rank, None, None,
                f"rank {rank} reused a collective "
                "sequence number")
        elif set(sequences) != set(range(len(sequences))):
            add("sequence_gap", rank, None, None,
                f"rank {rank} collective sequences "
                f"{sorted(sequences)} are not a gap free "
                "order from zero")
        orders[rank] = tuple(
            (r.unit, r.phase) for r in sorted(
                rank_records,
                key=lambda r: (r.sequence, r.unit, r.phase)))
    if 0 in orders:
        reference = orders[0]
        for rank in sorted(orders):
            if rank == 0:
                continue
            common = [item for item in orders[rank]
                      if item in reference]
            reference_common = [item for item in reference
                                if item in orders[rank]]
            if common != reference_common:
                add("order_mismatch", rank, None, None,
                    f"rank {rank} collective order disagrees "
                    "with rank 0, so collectives can match "
                    "the wrong partners")
    if findings:
        verdict = "fail"
    elif len(valid) < min_records:
        verdict = "unknown"
    else:
        verdict = "pass"
    return FsdpAudit(
        verdict=verdict,
        findings=tuple(findings),
        records_seen=len(valid),
        expected_events=len(expected) * request.world_size,
        ranks_seen=len(by_rank),
    )
