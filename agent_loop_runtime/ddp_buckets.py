"""Data parallel gradient bucket contracts.

Distributed data parallel training overlaps gradient
communication with backward compute by grouping parameter
gradients into buckets. A bucket allreduce can launch
only when every gradient in the bucket is ready on a
rank, and the collective completes only when every rank
has launched it, so bucket membership decides how much
communication hides behind the rest of backward and how
much is exposed after backward ends. Buckets are usually
built in reverse registration order, which approximates
the order gradients become ready, then rebuilt from the
ready order seen in the first iteration. When the
approximation is wrong, for example with shared layers,
branches, or parameters that receive gradients early
despite being registered late, one late gradient holds a
whole bucket of ready gradients hostage and the exposed
tail grows.

Unused parameters are the sharper failure. A parameter
that takes no part in the loss on some rank in some step
never produces a gradient there. With unused parameter
detection off, the bucket holding it waits for a ready
signal that never arrives and the step hangs. With
detection on, the unused parameters are marked ready
after a graph traversal, which unblocks the bucket but
usually late, so where unused parameters sit in the
bucket layout still costs exposed time.

This module makes those rules executable on declared
records. It is accounting and audit, not training: no
model, no tensors, no GPU, and no collective library.
The caller declares parameters in registration order,
each with a size in bytes, a dtype label, and the time
its gradient becomes ready on each rank, with ``None``
for a rank where the parameter is unused in this step.
Four bucket policies replay the same parameters:

- ``reverse_registration``: greedy buckets in reverse
  registration order under the byte cap, the usual
  initial layout.
- ``ready_order``: greedy buckets ordered by when each
  gradient becomes ready on the slowest rank, the layout
  a rebuild from observed ready order aims for.
- ``single_bucket``: no byte cap, so one bucket per
  dtype and no overlap until the last gradient is ready.
- ``per_parameter``: one bucket per parameter, maximum
  overlap at maximum collective count and latency cost.

Buckets never mix dtypes, and a parameter larger than
the cap gets a bucket of its own. Plans report bucket
membership and bytes, per rank and collective ready
times, blocked buckets that contain a gradient that
never becomes ready, unused parameters, and a
communication schedule: collectives run one at a time on
a single communication stream in collective ready order,
each costing a fixed latency plus a ring allreduce byte
term, ``2 * (world - 1) / world`` times bucket bytes
over the declared bandwidth. Exposed time is how long
communication runs past the end of backward, and overlap
is the share of communication hidden behind backward.
``DdpBucketContract`` bounds exposed time, bucket count,
blocked buckets, total communication time, and overlap
fraction, names every broken bound, and rejects an
empty contract. Policy choice keeps passing policies
and picks the lowest exposed time, then the fewest
buckets, then the earlier candidate, returning no policy
when none pass.

``audit_bucket_launches`` grades recorded bucket
launches against the declared parameters and a stated
policy. Every bucket that can become ready on a rank
must launch exactly once there with the declared byte
count, no launch may precede the moment every gradient
in the bucket is ready on that rank, a bucket blocked
by an unused parameter must not launch at all, sequence
numbers on a rank must be a gap free launch order, and
the launch order must agree across ranks, because
collectives that are issued in different orders on
different ranks can match the wrong partners and hang
or silently average the wrong buffers. Findings are
structured with kind, rank, bucket, and detail. The
verdict is ``pass``, ``fail``, or ``unknown``: fewer
records than a caller stated minimum is thin evidence
and reads ``unknown`` rather than passing by vacuity,
unless a finding already failed it.

Model limits, stated plainly:

- This grades declared ready times, not a real backward
  pass. A parameter the caller never declared cannot be
  caught, and ready times are inputs, not predictions.
- Unused parameters are marked ready at one declared
  time when detection is on, defaulting to the end of
  backward. The real traversal cost and timing vary by
  framework and graph, and this model does not claim
  either.
- Communication is one serialized stream with a ring
  byte term and a fixed latency per collective. There
  is no topology, no multi channel or hierarchical
  allreduce, no compression, and no compute slowdown
  from communication contention.
- One step at a time. Gradient accumulation with
  synchronization suppression, bucket views, sharded
  optimizer state, and uneven input handling across
  ranks are out of scope.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

DDP_BUCKET_POLICIES = (
    "reverse_registration",
    "ready_order",
    "single_bucket",
    "per_parameter",
)
DDP_FINDING_KINDS = (
    "duplicate_launch",
    "duplicate_sequence",
    "launched_blocked_bucket",
    "missing_launch",
    "order_mismatch",
    "premature_launch",
    "sequence_gap",
    "unknown_bucket",
    "unknown_rank",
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


@dataclass(frozen=True)
class DdpParameter:
    name: str
    size_bytes: int
    ready_times: tuple
    dtype: str = "float32"
    requires_grad: bool = True

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty string")
        _check_int("size_bytes", self.size_bytes, 1)
        if not isinstance(self.dtype, str) or not self.dtype:
            raise ValueError("dtype must be a non-empty string")
        if not isinstance(self.requires_grad, bool):
            raise ValueError("requires_grad must be a bool")
        ready = tuple(self.ready_times)
        if not ready:
            raise ValueError("ready_times must not be empty")
        for value in ready:
            if value is not None:
                _check_number("ready_times", value, 0.0)
        object.__setattr__(self, "ready_times", ready)


@dataclass(frozen=True)
class DdpBucketRequest:
    parameters: tuple
    world_size: int
    bucket_cap_bytes: int
    bandwidth_bytes_per_second: float
    latency_seconds: float = 0.0
    find_unused_parameters: bool = False
    unused_ready_seconds: object = None

    def __post_init__(self):
        parameters = tuple(self.parameters)
        if not parameters:
            raise ValueError("parameters must not be empty")
        for parameter in parameters:
            if not isinstance(parameter, DdpParameter):
                raise ValueError(
                    "parameters must be DdpParameter")
        names = [p.name for p in parameters]
        if len(set(names)) != len(names):
            raise ValueError("parameter names must be unique")
        object.__setattr__(self, "parameters", parameters)
        _check_int("world_size", self.world_size, 1)
        for parameter in parameters:
            if len(parameter.ready_times) != self.world_size:
                raise ValueError(
                    "ready_times must have one entry per rank")
        if not any(p.requires_grad for p in parameters):
            raise ValueError(
                "at least one parameter must require grad")
        _check_int("bucket_cap_bytes",
                   self.bucket_cap_bytes, 1)
        _check_number("bandwidth_bytes_per_second",
                      self.bandwidth_bytes_per_second,
                      0.0, exclusive=True)
        _check_number("latency_seconds",
                      self.latency_seconds, 0.0)
        if not isinstance(self.find_unused_parameters, bool):
            raise ValueError(
                "find_unused_parameters must be a bool")
        if self.unused_ready_seconds is not None:
            _check_number("unused_ready_seconds",
                          self.unused_ready_seconds, 0.0)

    @property
    def trainable(self) -> tuple:
        return tuple(p for p in self.parameters
                     if p.requires_grad)

    @property
    def backward_end_seconds(self) -> float:
        times = [t for p in self.trainable
                 for t in p.ready_times if t is not None]
        return max(times) if times else 0.0

    @property
    def unused_ready_time(self) -> float:
        if self.unused_ready_seconds is not None:
            return float(self.unused_ready_seconds)
        return self.backward_end_seconds

    def parameter_ready(self, parameter, rank):
        """Ready time of one parameter on one rank.

        ``None`` means the gradient never becomes ready
        there: the parameter is unused on that rank and
        unused parameter detection is off.
        """
        value = parameter.ready_times[rank]
        if value is not None:
            return float(value)
        if self.find_unused_parameters:
            return self.unused_ready_time
        return None


@dataclass(frozen=True)
class DdpBucketPlan:
    policy: str
    buckets: tuple
    bucket_bytes: tuple
    bucket_dtypes: tuple
    per_rank_ready_times: tuple
    collective_ready_times: tuple
    blocked_buckets: tuple
    unused_parameters: tuple
    unused_rank_slots: int
    total_bytes: int
    backward_end_seconds: float
    comm_seconds: tuple
    total_comm_seconds: float
    finish_seconds: object
    exposed_seconds: object
    overlap_seconds: object
    overlap_fraction: object

    @property
    def bucket_count(self) -> int:
        return len(self.buckets)


class DdpBucketPlanner:
    def __init__(self, request: DdpBucketRequest):
        if not isinstance(request, DdpBucketRequest):
            raise ValueError(
                "request must be a DdpBucketRequest")
        self.request = request

    def _order(self, policy) -> tuple:
        req = self.request
        trainable = req.trainable
        if policy == "ready_order":
            def key(indexed):
                index, parameter = indexed
                times = []
                for rank in range(req.world_size):
                    value = req.parameter_ready(parameter, rank)
                    times.append(
                        math.inf if value is None else value)
                return (max(times), -index)
            return tuple(p for _, p in sorted(
                enumerate(trainable), key=key))
        return tuple(reversed(trainable))

    def _buckets(self, policy) -> tuple:
        req = self.request
        if policy == "per_parameter":
            return tuple((p,) for p in self._order(policy))
        cap = None if policy == "single_bucket" \
            else req.bucket_cap_bytes
        buckets = []
        current = []
        current_bytes = 0
        for parameter in self._order(policy):
            if current and (
                    parameter.dtype != current[0].dtype
                    or (cap is not None
                        and current_bytes
                        + parameter.size_bytes > cap)):
                buckets.append(tuple(current))
                current = []
                current_bytes = 0
            current.append(parameter)
            current_bytes += parameter.size_bytes
            if cap is not None and parameter.size_bytes > cap:
                buckets.append(tuple(current))
                current = []
                current_bytes = 0
        if current:
            buckets.append(tuple(current))
        return tuple(buckets)

    def plan(self, policy: str) -> DdpBucketPlan:
        if policy not in DDP_BUCKET_POLICIES:
            raise ValueError(f"unknown policy {policy!r}")
        req = self.request
        buckets = self._buckets(policy)
        bucket_bytes = tuple(
            sum(p.size_bytes for p in bucket)
            for bucket in buckets)
        per_rank_ready = []
        for bucket in buckets:
            rank_times = []
            for rank in range(req.world_size):
                times = [req.parameter_ready(p, rank)
                         for p in bucket]
                rank_times.append(
                    None if any(t is None for t in times)
                    else max(times))
            per_rank_ready.append(tuple(rank_times))
        per_rank_ready = tuple(per_rank_ready)
        collective_ready = tuple(
            None if any(t is None for t in rank_times)
            else max(rank_times)
            for rank_times in per_rank_ready)
        blocked = tuple(
            index for index, value
            in enumerate(collective_ready) if value is None)
        unused = tuple(
            p.name for p in req.trainable
            if any(t is None for t in p.ready_times))
        unused_slots = sum(
            1 for p in req.trainable
            for t in p.ready_times if t is None)
        if req.world_size == 1:
            comm = tuple(0.0 for _ in buckets)
        else:
            ring = 2.0 * (req.world_size - 1) / req.world_size
            comm = tuple(
                req.latency_seconds
                + ring * size
                / req.bandwidth_bytes_per_second
                for size in bucket_bytes)
        total_comm = sum(comm)
        backward_end = req.backward_end_seconds
        if blocked:
            finish = exposed = overlap = fraction = None
        else:
            clock = 0.0
            order = sorted(
                range(len(buckets)),
                key=lambda i: (collective_ready[i], i))
            for index in order:
                clock = max(clock, collective_ready[index]) \
                    + comm[index]
            finish = clock
            exposed = max(0.0, finish - backward_end)
            overlap = total_comm - exposed
            fraction = (overlap / total_comm
                        if total_comm > 0 else 1.0)
        return DdpBucketPlan(
            policy=policy,
            buckets=tuple(
                tuple(p.name for p in bucket)
                for bucket in buckets),
            bucket_bytes=bucket_bytes,
            bucket_dtypes=tuple(
                bucket[0].dtype for bucket in buckets),
            per_rank_ready_times=per_rank_ready,
            collective_ready_times=collective_ready,
            blocked_buckets=blocked,
            unused_parameters=unused,
            unused_rank_slots=unused_slots,
            total_bytes=sum(bucket_bytes),
            backward_end_seconds=backward_end,
            comm_seconds=comm,
            total_comm_seconds=total_comm,
            finish_seconds=finish,
            exposed_seconds=exposed,
            overlap_seconds=overlap,
            overlap_fraction=fraction,
        )

    def compare(self, contract):
        reports = tuple(
            contract.evaluate(self.plan(policy))
            for policy in DDP_BUCKET_POLICIES)
        passing = [r for r in reports if r.passes]
        chosen = None
        if passing:
            chosen = min(
                passing,
                key=lambda r: (
                    r.plan.exposed_seconds
                    if r.plan.exposed_seconds is not None
                    else math.inf,
                    r.plan.bucket_count,
                    DDP_BUCKET_POLICIES.index(
                        r.plan.policy))).plan.policy
        return DdpPolicyChoice(
            chosen=chosen, reports=reports)


@dataclass(frozen=True)
class DdpBucketContract:
    max_exposed_seconds: object = None
    max_bucket_count: object = None
    max_blocked_buckets: object = None
    max_total_comm_seconds: object = None
    min_overlap_fraction: object = None

    def __post_init__(self):
        for name in ("max_exposed_seconds",
                     "max_total_comm_seconds"):
            value = getattr(self, name)
            if value is not None:
                _check_number(name, value, 0.0)
        for name in ("max_bucket_count",
                     "max_blocked_buckets"):
            value = getattr(self, name)
            if value is not None:
                _check_int(name, value, 0)
        if self.min_overlap_fraction is not None:
            _check_number("min_overlap_fraction",
                          self.min_overlap_fraction, 0.0)
            if self.min_overlap_fraction > 1.0:
                raise ValueError(
                    "min_overlap_fraction must be at most 1")
        if all(v is None for v in (
                self.max_exposed_seconds,
                self.max_bucket_count,
                self.max_blocked_buckets,
                self.max_total_comm_seconds,
                self.min_overlap_fraction)):
            raise ValueError("contract must bound something")

    def evaluate(self, plan) -> "DdpBucketReport":
        violations = []
        if self.max_blocked_buckets is not None and len(
                plan.blocked_buckets) \
                > self.max_blocked_buckets:
            violations.append(
                f"blocked_buckets {len(plan.blocked_buckets)}"
                f" exceeds {self.max_blocked_buckets}")
        if self.max_bucket_count is not None and \
                plan.bucket_count > self.max_bucket_count:
            violations.append(
                f"bucket_count {plan.bucket_count} exceeds "
                f"{self.max_bucket_count}")
        if self.max_total_comm_seconds is not None and \
                plan.total_comm_seconds \
                > self.max_total_comm_seconds + _EPS:
            violations.append(
                f"total_comm_seconds "
                f"{plan.total_comm_seconds} exceeds "
                f"{self.max_total_comm_seconds}")
        if self.max_exposed_seconds is not None:
            if plan.exposed_seconds is None:
                violations.append(
                    "exposed_seconds unknown, "
                    f"{len(plan.blocked_buckets)} blocked "
                    "buckets never launch")
            elif plan.exposed_seconds \
                    > self.max_exposed_seconds + _EPS:
                violations.append(
                    f"exposed_seconds {plan.exposed_seconds}"
                    f" exceeds {self.max_exposed_seconds}")
        if self.min_overlap_fraction is not None:
            if plan.overlap_fraction is None:
                violations.append(
                    "overlap_fraction unknown, "
                    f"{len(plan.blocked_buckets)} blocked "
                    "buckets never launch")
            elif plan.overlap_fraction \
                    < self.min_overlap_fraction - _EPS:
                violations.append(
                    f"overlap_fraction "
                    f"{plan.overlap_fraction} below "
                    f"{self.min_overlap_fraction}")
        return DdpBucketReport(
            plan=plan, passes=not violations,
            violations=tuple(violations))


@dataclass(frozen=True)
class DdpBucketReport:
    plan: DdpBucketPlan
    passes: bool
    violations: tuple


@dataclass(frozen=True)
class DdpPolicyChoice:
    chosen: object
    reports: tuple


@dataclass(frozen=True)
class BucketLaunchRecord:
    rank: int
    bucket: int
    sequence: int
    launched_at_seconds: float
    bytes: int

    def __post_init__(self):
        _check_int("rank", self.rank, 0)
        _check_int("bucket", self.bucket, 0)
        _check_int("sequence", self.sequence, 0)
        _check_number("launched_at_seconds",
                      self.launched_at_seconds, 0.0)
        _check_int("bytes", self.bytes, 0)


@dataclass(frozen=True)
class DdpFinding:
    kind: str
    rank: object
    bucket: object
    detail: str


@dataclass(frozen=True)
class DdpBucketAudit:
    verdict: str
    findings: tuple
    records_seen: int
    expected_launches: int
    ranks_seen: int

    def kinds(self) -> tuple:
        return tuple(f.kind for f in self.findings)


def audit_bucket_launches(request, policy, records,
                          min_records=1) -> DdpBucketAudit:
    """Grade recorded launches against declared parameters."""
    _check_int("min_records", min_records, 0)
    plan = DdpBucketPlanner(request).plan(policy)
    findings = []

    def add(kind, rank, bucket, detail):
        findings.append(DdpFinding(
            kind=kind, rank=rank, bucket=bucket,
            detail=detail))

    seen = {}
    valid = []
    for record in records:
        if not isinstance(record, BucketLaunchRecord):
            raise ValueError(
                "records must be BucketLaunchRecord")
        if record.rank >= request.world_size:
            add("unknown_rank", record.rank, record.bucket,
                f"rank {record.rank} is outside the "
                f"declared world of {request.world_size}")
            continue
        if record.bucket >= plan.bucket_count:
            add("unknown_bucket", record.rank, record.bucket,
                f"bucket {record.bucket} was not in the "
                f"{policy} layout of {plan.bucket_count} "
                "buckets")
            continue
        key = (record.rank, record.bucket)
        if key in seen:
            add("duplicate_launch", record.rank,
                record.bucket,
                f"second launch of bucket {record.bucket} "
                f"on rank {record.rank}")
            continue
        seen[key] = record
        valid.append(record)
        ready = plan.per_rank_ready_times[record.bucket][
            record.rank]
        if ready is None:
            add("launched_blocked_bucket", record.rank,
                record.bucket,
                f"bucket {record.bucket} holds a parameter "
                f"unused on rank {record.rank} with unused "
                "parameter detection off, so it can never "
                "become ready there")
        elif record.launched_at_seconds < ready - _EPS:
            add("premature_launch", record.rank,
                record.bucket,
                f"launched at {record.launched_at_seconds} "
                f"before every gradient in bucket "
                f"{record.bucket} was ready on rank "
                f"{record.rank} at {ready}")
        if record.bytes != plan.bucket_bytes[record.bucket]:
            add("wrong_bytes", record.rank, record.bucket,
                f"recorded {record.bytes} bytes, bucket "
                f"{record.bucket} holds "
                f"{plan.bucket_bytes[record.bucket]} bytes")
    expected = 0
    for bucket in range(plan.bucket_count):
        for rank in range(request.world_size):
            if plan.per_rank_ready_times[bucket][rank] \
                    is None:
                continue
            expected += 1
            if (rank, bucket) not in seen:
                add("missing_launch", rank, bucket,
                    f"bucket {bucket} became ready on rank "
                    f"{rank} but never launched there")
    by_rank = {}
    for record in valid:
        by_rank.setdefault(record.rank, []).append(record)
    orders = {}
    for rank, rank_records in by_rank.items():
        sequences = [r.sequence for r in rank_records]
        if len(set(sequences)) != len(sequences):
            add("duplicate_sequence", rank, None,
                f"rank {rank} reused a launch sequence "
                "number")
        elif set(sequences) != set(range(len(sequences))):
            add("sequence_gap", rank, None,
                f"rank {rank} launch sequences "
                f"{sorted(sequences)} are not a gap free "
                "order from zero")
        orders[rank] = tuple(
            r.bucket for r in sorted(
                rank_records,
                key=lambda r: (r.sequence, r.bucket)))
    if 0 in orders:
        reference = orders[0]
        for rank in sorted(orders):
            if rank == 0:
                continue
            common = [b for b in orders[rank]
                      if b in reference]
            reference_common = [b for b in reference
                                if b in orders[rank]]
            if common != reference_common:
                add("order_mismatch", rank, None,
                    f"rank {rank} launch order {common} "
                    f"disagrees with rank 0 order "
                    f"{reference_common}, so collectives "
                    "can match the wrong partners")
    if findings:
        verdict = "fail"
    elif len(valid) < min_records:
        verdict = "unknown"
    else:
        verdict = "pass"
    return DdpBucketAudit(
        verdict=verdict,
        findings=tuple(findings),
        records_seen=len(valid),
        expected_launches=expected,
        ranks_seen=len(by_rank),
    )
