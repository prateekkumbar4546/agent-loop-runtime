"""Tensor parallel KV shard consistency contracts.

Tensor parallelism splits attention heads across ranks so
each rank stores and computes only its shard of the KV
cache. The split is clean only when the KV head count
divides by the tensor parallel degree, and grouped query
attention makes that fail in practice: a model with 4 KV
heads on 8 ranks, or 17 KV heads on 4 ranks, has no even
split. Every repair moves the cost somewhere. Uneven
shards keep one copy of every head and let the rank with
the extra head set the step time while lighter ranks wait
at the collective. Padding to the next multiple gives
every rank the same slot count and spends memory and
compute on dummy heads that hold no real keys. Replicating
heads to fill the ranks keeps every rank busy with real
work, at the price of extra KV copies that must stay
identical: a replica that misses an append, or survives a
reshard with a stale copy, serves attention from a cache
nobody else agrees with, and nothing in the collective
notices, because the shapes still match.

This module makes both halves executable before deployment
and auditable after it. It is accounting and verification,
not serving: no model, no GPU, and no network. The caller
supplies the KV head count, the tensor parallel degree,
the layer count, head dimension, dtype bytes, and the
token count the cache must hold. Three policies replay
the same shape:

- ``uneven``: heads split as evenly as possible, sizes
  differing by at most one. No dummy slots, no copies.
  When heads are fewer than ranks, the extra ranks are
  idle for attention and still join every collective.
- ``pad``: dummy head slots pad the count up to the next
  multiple of the degree. Every rank holds the same
  number of slots, and the dummy fraction is wasted KV
  memory and, in dense kernels, wasted compute.
- ``replicate``: existing heads are copied to fill up to
  the next multiple of the degree, lowest head indices
  first. Every rank holds the same number of real slots,
  total KV bytes grow by the replication overhead, and
  each copy is a consistency obligation the verifier
  below can check.

Placement is contiguous by default, matching how serving
stacks shard heads, or interleaved, where head ``h`` goes
to rank ``h % degree`` for the uneven policy. Plans report
slots, real heads, dummy slots, and replicated copies per
rank, the hottest rank load against the perfectly divided
ideal ``heads / degree``, idle ranks, wasted slot
fraction, replication overhead as extra copies over the
head count, per rank KV bytes for the stated token count,
and total KV bytes against the single copy ideal.
``TPShardContract`` bounds imbalance, wasted slots,
replication overhead, and idle ranks from above, names
every bound that broke, and rejects an empty contract.
``choose_policy`` keeps policies passing the contract and
picks the lowest total KV bytes against the single copy
ideal, then the lowest imbalance, then the fewest wasted
slots, then the earlier candidate, returning no policy
when none pass. The contract is the gate on imbalance, so
among passing policies the cheaper cache wins; a tighter
imbalance bound is how a caller buys balance with copies.

``verify_rank_reports`` audits what ranks claim to hold
against the plan. Each rank report carries its epoch, the
head ids it holds, a checksum per held head, and the
sequence length it holds per sequence. The verifier fails
by name on a missing or duplicated rank report, a stale
epoch left over from before a reshard, a head set that
does not match the plan, a head no rank holds, a head held
by more ranks than the plan allows, replicated copies of
one head whose checksums disagree, and sequence lengths
that diverge across ranks for one sequence, which is the
signature of a rank that missed an append or kept a
preempted sequence. The verdict is ``pass``, ``fail``, or
``unknown``: fewer sequences than a caller stated minimum
is thin evidence and reads ``unknown`` rather than passing
by vacuity, unless a violation already failed it.

Model limits, stated plainly:

- Head count is the load proxy. Real step time also
  depends on query head grouping, sequence length skew
  across ranks, kernel efficiency at small shard sizes,
  and collective latency, none of which is modelled.
  Imbalance here is a deployment gate, not a latency
  measurement.
- KV bytes assume every rank holds every sequence at the
  stated token count, with no paging, quantization, or
  prefix sharing. Bytes compare policies under one stated
  shape; they are not a memory plan for a real server.
- Checksums are caller supplied strings compared for
  equality. The verifier catches disagreement between
  copies, not a copy that is wrong in the same way on
  every rank, and not corruption inside a head whose
  checksum was computed after the corruption.
- One model shape and one epoch at a time. Resharding
  cost, pipeline or data parallel interaction, and expert
  parallelism are out of scope.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

TP_SHARD_POLICIES = ("uneven", "pad", "replicate")
PLACEMENTS = ("contiguous", "interleaved")


def _check_int(name: str, value, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


@dataclass(frozen=True)
class TPShardRequest:
    kv_heads: int
    tp_degree: int
    layers: int = 1
    head_dim: int = 128
    dtype_bytes: int = 2
    tokens: int = 0
    placement: str = "contiguous"

    def __post_init__(self) -> None:
        _check_int("kv_heads", self.kv_heads, 1)
        _check_int("tp_degree", self.tp_degree, 1)
        _check_int("layers", self.layers, 1)
        _check_int("head_dim", self.head_dim, 1)
        _check_int("dtype_bytes", self.dtype_bytes, 1)
        _check_int("tokens", self.tokens, 0)
        if self.placement not in PLACEMENTS:
            raise ValueError(
                f"placement must be one of {PLACEMENTS}")

    @property
    def bytes_per_head(self) -> int:
        # Keys plus values, every layer, stated token count.
        return (2 * self.layers * self.head_dim
                * self.dtype_bytes * self.tokens)


@dataclass(frozen=True)
class RankShard:
    rank: int
    head_ids: tuple = ()
    dummy_slots: int = 0
    replicated_head_ids: tuple = ()

    @property
    def slots(self) -> int:
        return len(self.head_ids) + self.dummy_slots

    @property
    def real_heads(self) -> int:
        return len(self.head_ids)


@dataclass(frozen=True)
class TPShardPlan:
    policy: str
    request: TPShardRequest
    ranks: tuple = ()

    @property
    def total_slots(self) -> int:
        return sum(r.slots for r in self.ranks)

    @property
    def dummy_slots(self) -> int:
        return sum(r.dummy_slots for r in self.ranks)

    @property
    def replicated_copies(self) -> int:
        return sum(len(r.replicated_head_ids)
                   for r in self.ranks)

    @property
    def idle_ranks(self) -> int:
        return sum(1 for r in self.ranks if r.real_heads == 0)

    @property
    def max_slots(self) -> int:
        return max((r.slots for r in self.ranks), default=0)

    @property
    def min_slots(self) -> int:
        return min((r.slots for r in self.ranks), default=0)

    @property
    def load_imbalance(self) -> float:
        # Hottest rank against the mean slot load. Padding
        # and replication balance ranks against each other
        # and pay in wasted slots or copies instead, which
        # their own fractions price; dividing by the ideal
        # heads per rank would charge that cost twice.
        if self.total_slots == 0:
            return 1.0
        mean = self.total_slots / self.request.tp_degree
        return self.max_slots / mean

    @property
    def wasted_slot_fraction(self) -> float:
        if self.total_slots == 0:
            return 0.0
        return self.dummy_slots / self.total_slots

    @property
    def replication_overhead_fraction(self) -> float:
        return self.replicated_copies / self.request.kv_heads

    @property
    def kv_bytes_per_rank(self) -> tuple:
        per_head = self.request.bytes_per_head
        return tuple(r.slots * per_head for r in self.ranks)

    @property
    def max_rank_kv_bytes(self) -> int:
        return max(self.kv_bytes_per_rank, default=0)

    @property
    def total_kv_bytes(self) -> int:
        return sum(self.kv_bytes_per_rank)

    @property
    def ideal_total_kv_bytes(self) -> int:
        return self.request.kv_heads * self.request.bytes_per_head

    @property
    def total_bytes_ratio(self) -> float:
        # Slot based, so the ratio holds at any token
        # count, including zero, where byte totals are
        # both zero and their ratio is undefined.
        return self.total_slots / self.request.kv_heads

    def planned_copies(self) -> dict:
        copies: dict = {}
        for shard in self.ranks:
            for head in shard.head_ids:
                copies[head] = copies.get(head, 0) + 1
        return copies


@dataclass(frozen=True)
class TPShardContract:
    max_load_imbalance: float | None = None
    max_wasted_slot_fraction: float | None = None
    max_replication_overhead_fraction: float | None = None
    max_idle_ranks: int | None = None
    max_total_bytes_ratio: float | None = None

    def __post_init__(self) -> None:
        bounds = (
            self.max_load_imbalance,
            self.max_wasted_slot_fraction,
            self.max_replication_overhead_fraction,
            self.max_idle_ranks,
            self.max_total_bytes_ratio,
        )
        if all(b is None for b in bounds):
            raise ValueError("contract needs at least one bound")
        for name, value in (
            ("max_load_imbalance", self.max_load_imbalance),
            ("max_wasted_slot_fraction",
             self.max_wasted_slot_fraction),
            ("max_replication_overhead_fraction",
             self.max_replication_overhead_fraction),
            ("max_total_bytes_ratio", self.max_total_bytes_ratio),
        ):
            if value is not None and (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and >= 0")
        if self.max_idle_ranks is not None:
            _check_int("max_idle_ranks", self.max_idle_ranks, 0)

    def check(self, plan: TPShardPlan) -> tuple:
        broken = []
        if (self.max_load_imbalance is not None
                and plan.load_imbalance > self.max_load_imbalance):
            broken.append("max_load_imbalance")
        if (self.max_wasted_slot_fraction is not None
                and plan.wasted_slot_fraction
                > self.max_wasted_slot_fraction):
            broken.append("max_wasted_slot_fraction")
        if (self.max_replication_overhead_fraction is not None
                and plan.replication_overhead_fraction
                > self.max_replication_overhead_fraction):
            broken.append("max_replication_overhead_fraction")
        if (self.max_idle_ranks is not None
                and plan.idle_ranks > self.max_idle_ranks):
            broken.append("max_idle_ranks")
        if (self.max_total_bytes_ratio is not None
                and plan.total_bytes_ratio
                > self.max_total_bytes_ratio):
            broken.append("max_total_bytes_ratio")
        return tuple(broken)


@dataclass(frozen=True)
class PlannedTPShard:
    plan: TPShardPlan
    broken_bounds: tuple = ()

    @property
    def passed(self) -> bool:
        return not self.broken_bounds


@dataclass(frozen=True)
class TPShardReport:
    planned: tuple = ()

    def by_policy(self, policy: str) -> PlannedTPShard:
        for entry in self.planned:
            if entry.plan.policy == policy:
                return entry
        raise KeyError(policy)


@dataclass(frozen=True)
class TPShardPolicyChoice:
    policy: str | None
    report: TPShardReport


class TPShardPlanner:
    def __init__(self, contract: TPShardContract | None = None):
        self.contract = contract

    def plan(self, request: TPShardRequest,
             policy: str) -> TPShardPlan:
        if policy not in TP_SHARD_POLICIES:
            raise ValueError(
                f"policy must be one of {TP_SHARD_POLICIES}")
        heads = request.kv_heads
        degree = request.tp_degree
        if policy == "uneven":
            rank_heads = self._uneven(request)
            ranks = tuple(
                RankShard(rank=r, head_ids=tuple(hs))
                for r, hs in enumerate(rank_heads))
        else:
            per_rank = math.ceil(heads / degree)
            total = per_rank * degree
            extra = total - heads
            rank_heads = []
            dummy = [0] * degree
            replicated: list = [[] for _ in range(degree)]
            if policy == "pad":
                slots = list(range(heads)) + [None] * extra
            else:
                slots = list(range(heads)) + [
                    h % heads for h in range(extra)]
            for r in range(degree):
                chunk = slots[r * per_rank:(r + 1) * per_rank]
                real = []
                for position, head in enumerate(chunk):
                    if head is None:
                        dummy[r] += 1
                    else:
                        real.append(head)
                        global_pos = r * per_rank + position
                        if global_pos >= heads:
                            replicated[r].append(head)
                rank_heads.append(real)
            ranks = tuple(
                RankShard(
                    rank=r,
                    head_ids=tuple(rank_heads[r]),
                    dummy_slots=dummy[r],
                    replicated_head_ids=tuple(replicated[r]),
                )
                for r in range(degree))
        return TPShardPlan(policy=policy, request=request,
                           ranks=ranks)

    @staticmethod
    def _uneven(request: TPShardRequest) -> list:
        heads = request.kv_heads
        degree = request.tp_degree
        rank_heads: list = [[] for _ in range(degree)]
        if request.placement == "interleaved":
            for head in range(heads):
                rank_heads[head % degree].append(head)
            return rank_heads
        base, remainder = divmod(heads, degree)
        start = 0
        for r in range(degree):
            size = base + (1 if r < remainder else 0)
            rank_heads[r] = list(range(start, start + size))
            start += size
        return rank_heads

    def evaluate(self, request: TPShardRequest,
                 policies=TP_SHARD_POLICIES) -> TPShardReport:
        planned = []
        for policy in policies:
            plan = self.plan(request, policy)
            broken = (self.contract.check(plan)
                      if self.contract is not None else ())
            planned.append(PlannedTPShard(plan, broken))
        return TPShardReport(tuple(planned))

    def choose_policy(self, request: TPShardRequest,
                      policies=TP_SHARD_POLICIES
                      ) -> TPShardPolicyChoice:
        report = self.evaluate(request, policies)
        passing = [e for e in report.planned if e.passed]
        if not passing:
            return TPShardPolicyChoice(None, report)
        best = min(
            enumerate(passing),
            key=lambda pair: (
                pair[1].plan.total_bytes_ratio,
                pair[1].plan.load_imbalance,
                pair[1].plan.wasted_slot_fraction,
                pair[0],
            ),
        )[1]
        return TPShardPolicyChoice(best.plan.policy, report)


@dataclass(frozen=True)
class RankReport:
    rank: int
    epoch: int
    head_ids: tuple = ()
    checksums: dict = field(default_factory=dict)
    seq_lens: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        _check_int("rank", self.rank, 0)
        _check_int("epoch", self.epoch, 0)
        for head in self.head_ids:
            _check_int("head id", head, 0)
        for seq, length in self.seq_lens.items():
            _check_int(f"seq_len for {seq!r}", length, 0)


@dataclass(frozen=True)
class ShardVerification:
    verdict: str
    violations: tuple = ()
    ranks_checked: int = 0
    sequences_checked: int = 0
    replicated_heads_checked: int = 0


def verify_rank_reports(plan: TPShardPlan, reports,
                        expected_epoch: int,
                        min_sequences: int = 1
                        ) -> ShardVerification:
    _check_int("expected_epoch", expected_epoch, 0)
    _check_int("min_sequences", min_sequences, 0)
    reports = list(reports)
    violations: list = []
    degree = plan.request.tp_degree
    by_rank: dict = {}
    for report in reports:
        if report.rank in by_rank:
            violations.append(
                f"duplicate_rank_report:{report.rank}")
        elif report.rank >= degree:
            violations.append(
                f"unknown_rank:{report.rank}")
        else:
            by_rank[report.rank] = report
    for r in range(degree):
        if r not in by_rank:
            violations.append(f"missing_rank_report:{r}")
    planned = {s.rank: s for s in plan.ranks}
    held_copies: dict = {}
    checksums_by_head: dict = {}
    seq_lens_by_seq: dict = {}
    sequences: set = set()
    for r, report in sorted(by_rank.items()):
        if report.epoch != expected_epoch:
            violations.append(
                f"stale_epoch:rank{r}:epoch{report.epoch}"
                f"!=expected{expected_epoch}")
        if len(set(report.head_ids)) != len(report.head_ids):
            violations.append(f"duplicate_head_on_rank:{r}")
        if set(report.head_ids) != set(planned[r].head_ids):
            violations.append(
                f"head_set_mismatch:rank{r}:"
                f"held{sorted(set(report.head_ids))}"
                f"!=planned{sorted(set(planned[r].head_ids))}")
        for head in set(report.head_ids):
            held_copies[head] = held_copies.get(head, 0) + 1
            checksum = report.checksums.get(head)
            if checksum is None:
                violations.append(
                    f"missing_checksum:rank{r}:head{head}")
            else:
                checksums_by_head.setdefault(head, set()).add(
                    checksum)
        for seq, length in report.seq_lens.items():
            sequences.add(seq)
            seq_lens_by_seq.setdefault(seq, set()).add(length)
    planned_copies = plan.planned_copies()
    for head in range(plan.request.kv_heads):
        held = held_copies.get(head, 0)
        if held == 0:
            violations.append(f"head_gap:{head}")
        elif held != planned_copies.get(head, 0):
            violations.append(
                f"head_copy_count:head{head}:held{held}"
                f"!=planned{planned_copies.get(head, 0)}")
    for head in sorted(held_copies):
        if head >= plan.request.kv_heads:
            violations.append(f"unknown_head:{head}")
    replicated_checked = 0
    for head, sums in sorted(checksums_by_head.items()):
        if planned_copies.get(head, 0) > 1:
            replicated_checked += 1
            if len(sums) > 1:
                violations.append(
                    f"replica_checksum_mismatch:head{head}")
    for seq in sorted(seq_lens_by_seq, key=repr):
        if len(seq_lens_by_seq[seq]) > 1:
            violations.append(
                f"seq_len_divergence:{seq}:"
                f"{sorted(seq_lens_by_seq[seq])}")
    # A sequence some reporting rank does not know about is
    # divergence too, once at least one rank reports it.
    if by_rank:
        for seq in sorted(sequences, key=repr):
            missing = [r for r, rep in sorted(by_rank.items())
                       if seq not in rep.seq_lens]
            if missing:
                violations.append(
                    f"seq_missing_on_ranks:{seq}:{missing}")
    if violations:
        verdict = "fail"
    elif len(sequences) < min_sequences:
        verdict = "unknown"
    else:
        verdict = "pass"
    return ShardVerification(
        verdict=verdict,
        violations=tuple(violations),
        ranks_checked=len(by_rank),
        sequences_checked=len(sequences),
        replicated_heads_checked=replicated_checked,
    )
