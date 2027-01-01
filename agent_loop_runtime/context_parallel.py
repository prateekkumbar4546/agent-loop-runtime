"""Context parallel ring attention contracts.

Long context attention does not fit on one device, so
context parallelism shards the sequence across ranks.
Each rank owns the queries for its shard and the key and
value rows for the same positions, then key and value
shards circulate around a ring: at step ``s`` rank ``r``
attends its queries against the shard that started on
rank ``(r - s) mod cp``, forwards that shard to the next
rank while it computes, and merges the per step partial
results with the online softmax rescaling rule. Three
decisions decide whether that works well or quietly
wastes the cluster.

First, how the sequence is cut. A contiguous cut gives
the last rank almost every causal pair and the first
rank almost none, so the step ends when the busiest
rank ends and the rest idle at the barrier. A zigzag
cut pairs an early chunk with a late chunk on every
rank, which balances causal pairs by construction. A
striped (block cyclic) cut also balances pairs, but
each rank then owns many disjoint ranges, and every
extra range is kernel launches, gathers, and position
bookkeeping that a pair count alone does not price.

Second, whether communication hides. The shard a rank
forwards during a step is only free if that step has
enough compute to cover the transfer. Early causal
steps on early ranks have little compute, and a fully
masked step, where every key position is after every
query position on the rank, has none at all, yet the
shard still has to be forwarded in a plain ring. Under
a contiguous causal cut those masked forwards are
provably prunable, because every rank that could use
the shard already saw it before it wrapped around.

Third, whether the partial results merge correctly.
Each ring step produces a partial softmax: a running
maximum logit, a sum of exponentials relative to that
maximum, and a weighted value sum relative to the same
maximum. Merging steps by averaging their outputs, or
by adding sums that were taken against different
maxima, gives a wrong answer that still looks like an
attention output. The merge has to rescale every
partial to the global maximum first.

This module makes those rules executable on declared
records. It is accounting and audit, not attention: no
model, no tensors, no GPU, and no collective library.
The caller declares sequence length, context parallel
degree, layers, key and value heads, head dimension,
element size, whether attention is causal, a compute
rate in attended pairs per second, link bandwidth and
per exchange latency, saved activation bytes per token
per layer, and a per range overhead that prices range
fragmentation. Three cuts replay the same request:

- ``contiguous``: one range per rank, in order.
- ``zigzag``: the sequence is cut into twice as many
  chunks as ranks and rank ``r`` takes chunk ``r`` and
  chunk ``2 * cp - 1 - r``.
- ``striped``: blocks of a declared size are dealt to
  ranks round robin.

Plans report the ranges each rank owns, attended pairs
per rank and per ring step recomputed from the ranges,
causal imbalance and utilisation, fully masked steps
and the bytes forwarded during them, sent bytes per
rank, a per rank schedule where forwarding overlaps the
compute of the step that produced the shard, step time
at the barrier, exposed communication, barrier idle
time, and peak bytes per rank split into resident key
and value rows, a double buffered ring buffer for one
layer, and saved activations. ``ContextParallelContract``
bounds imbalance, utilisation, masked steps, step time,
sent bytes, and peak bytes, names every broken bound,
and rejects an empty contract. Policy choice keeps
passing cuts and picks the lowest step time, then the
lowest peak, then the earlier candidate.

``merge_attention_partials`` merges recorded partials
with the rescaling rule and refuses partials that
cannot have come from a softmax step, such as a
positive sum against a negative infinity maximum or a
zero sum carrying a nonzero weighted value.
``audit_context_parallel_steps`` grades recorded ring
steps against the declared request and cut: every rank
must record every step exactly once, the shard at each
step must be the one the ring order predicts, claimed
attended pairs and sent bytes must recompute from the
ranges, a fully masked step must claim zero pairs, and
the declared first query position must match the cut,
so a rank that restarted positions at zero, which
would corrupt rotary position offsets, is named.
Recorded merges are graded against the rescaling rule,
so an averaged merge is caught. Findings are
structured with kind, rank, step, and detail. The
verdict is ``pass``, ``fail``, or ``unknown``: fewer
step records than a caller stated minimum is thin
evidence and reads ``unknown`` rather than passing by
vacuity, unless a finding already failed it.

Model limits, stated plainly:

- This grades declared shapes and rates, not a real
  kernel. The compute rate folds head count, head
  dimension, and hardware into one caller number, and
  there is no separate query projection, output
  projection, or backward pass accounting. Backward
  ring traffic, which circulates key and value
  gradients the other way, is out of scope.
- Communication is one ring link per rank with a
  declared bandwidth and latency. There is no topology,
  so a ring that crosses a slow inter node link pays
  the same declared rate as one inside a node unless
  the caller declares the slow rate, and there is no
  compute slowdown from communication contention.
- The schedule assumes forwarding starts with the step
  that holds the shard and the next step waits for
  both. Implementations that send before computing,
  split keys and values into separate transfers, or
  prune masked forwards will beat this schedule; the
  masked forward bytes say how much pruning could
  save under a contiguous causal cut.
- Peak bytes count resident key and value rows for
  every layer, one double buffered ring buffer, and
  declared saved activations. Allocator reuse,
  fragmentation, gradient and optimizer state, and
  activation checkpointing are out of scope.
- One sequence at a time. Packed sequences, padding to
  a multiple of the degree, and uneven sequence lengths
  across data parallel replicas are out of scope, and
  a first position check cannot prove every rotary
  offset inside a multi range shard is right.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

CONTEXT_PARALLEL_POLICIES = (
    "contiguous",
    "zigzag",
    "striped",
)
CONTEXT_PARALLEL_FINDING_KINDS = (
    "duplicate_merge",
    "duplicate_step",
    "empty_merge_partials",
    "masked_step_pairs",
    "merge_logsumexp_mismatch",
    "merge_output_mismatch",
    "missing_step",
    "position_offset_reset",
    "unknown_merge_rank",
    "unknown_rank",
    "unknown_step",
    "wrong_first_position",
    "wrong_kv_rank",
    "wrong_pairs",
    "wrong_sent_bytes",
)


def _check_int(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _check_number(name, value, minimum, strict=False):
    if isinstance(value, bool) or not isinstance(
            value, (int, float)):
        raise ValueError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if strict and not value > minimum:
        raise ValueError(f"{name} must exceed {minimum}")
    if not strict and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


@dataclass(frozen=True)
class ContextParallelRequest:
    """One declared long context attention shape."""

    seq_len: int
    cp_size: int
    num_layers: int
    kv_heads: int
    head_dim: int
    compute_pairs_per_second: float
    bandwidth_bytes_per_second: float
    dtype_bytes: int = 2
    causal: bool = True
    latency_seconds: float = 5e-6
    striped_block_tokens: int = 1024
    activation_bytes_per_token_per_layer: int = 0
    range_overhead_seconds: float = 0.0

    def __post_init__(self):
        _check_int("seq_len", self.seq_len, 1)
        _check_int("cp_size", self.cp_size, 1)
        _check_int("num_layers", self.num_layers, 1)
        _check_int("kv_heads", self.kv_heads, 1)
        _check_int("head_dim", self.head_dim, 1)
        _check_int("dtype_bytes", self.dtype_bytes, 1)
        _check_int("striped_block_tokens",
                   self.striped_block_tokens, 1)
        _check_int("activation_bytes_per_token_per_layer",
                   self.activation_bytes_per_token_per_layer, 0)
        if self.seq_len < self.cp_size:
            raise ValueError(
                "seq_len must be at least cp_size so every "
                "rank owns a query position")
        if not isinstance(self.causal, bool):
            raise ValueError("causal must be a bool")
        for name in ("compute_pairs_per_second",
                     "bandwidth_bytes_per_second"):
            object.__setattr__(self, name, _check_number(
                name, getattr(self, name), 0.0, strict=True))
        for name in ("latency_seconds",
                     "range_overhead_seconds"):
            object.__setattr__(self, name, _check_number(
                name, getattr(self, name), 0.0))

    @property
    def kv_bytes_per_token_per_layer(self) -> int:
        # Keys and values, every declared head.
        return (2 * self.kv_heads * self.head_dim
                * self.dtype_bytes)


@dataclass(frozen=True)
class PlannedRank:
    rank: int
    ranges: tuple
    tokens: int
    first_position: int
    pairs: int
    step_pairs: tuple
    step_kv_ranks: tuple
    masked_steps: int
    sent_bytes: int
    masked_forward_bytes: int
    compute_seconds: float
    range_overhead_seconds: float
    step_seconds: float
    exposed_seconds: float
    peak_bytes: int


@dataclass(frozen=True)
class ContextParallelPlan:
    policy: str
    ranks: tuple
    total_pairs: int
    imbalance_ratio: float
    utilisation: float
    masked_steps: int
    masked_forward_bytes: int
    max_sent_bytes_per_rank: int
    step_seconds: float
    exposed_seconds: float
    barrier_idle_seconds: float
    peak_bytes_per_rank: int
    exchanges_per_rank: int


@dataclass(frozen=True)
class ContextParallelContract:
    max_imbalance_ratio: float | None = None
    min_utilisation: float | None = None
    max_masked_steps: int | None = None
    max_step_seconds: float | None = None
    max_sent_bytes_per_rank: int | None = None
    max_peak_bytes_per_rank: int | None = None

    def __post_init__(self):
        if all(getattr(self, name) is None for name in (
                "max_imbalance_ratio", "min_utilisation",
                "max_masked_steps", "max_step_seconds",
                "max_sent_bytes_per_rank",
                "max_peak_bytes_per_rank")):
            raise ValueError(
                "contract must bound at least one quantity")
        if self.max_imbalance_ratio is not None:
            object.__setattr__(
                self, "max_imbalance_ratio", _check_number(
                    "max_imbalance_ratio",
                    self.max_imbalance_ratio, 1.0))
        if self.min_utilisation is not None:
            value = _check_number(
                "min_utilisation", self.min_utilisation, 0.0,
                strict=True)
            if value > 1.0:
                raise ValueError(
                    "min_utilisation must not exceed 1")
            object.__setattr__(self, "min_utilisation", value)
        if self.max_masked_steps is not None:
            _check_int("max_masked_steps",
                       self.max_masked_steps, 0)
        if self.max_step_seconds is not None:
            object.__setattr__(
                self, "max_step_seconds", _check_number(
                    "max_step_seconds", self.max_step_seconds,
                    0.0, strict=True))
        for name in ("max_sent_bytes_per_rank",
                     "max_peak_bytes_per_rank"):
            if getattr(self, name) is not None:
                _check_int(name, getattr(self, name), 0)


@dataclass(frozen=True)
class ContextParallelReport:
    plan: ContextParallelPlan
    passes: bool
    violations: tuple


@dataclass(frozen=True)
class ContextParallelPolicyChoice:
    chosen: str | None
    reports: tuple


def _split_ranges(seq_len, count):
    """Split [0, seq_len) into count near equal ranges."""
    base, extra = divmod(seq_len, count)
    ranges = []
    start = 0
    for index in range(count):
        size = base + (1 if index < extra else 0)
        ranges.append((start, start + size))
        start += size
    return ranges


def _range_pairs(query, key, causal):
    """Attended pairs between one query and one key range."""
    q_start, q_end = query
    k_start, k_end = key
    if q_end <= q_start or k_end <= k_start:
        return 0
    if not causal:
        return (q_end - q_start) * (k_end - k_start)
    total = 0
    # Queries before the key range attend nothing in it.
    # Queries inside it attend keys up to themselves.
    inside_start = max(q_start, k_start)
    inside_end = min(q_end, k_end)
    if inside_end > inside_start:
        # Sum of (q + 1 - k_start) for q in the overlap.
        first = inside_start + 1 - k_start
        last = inside_end - k_start
        count = inside_end - inside_start
        total += count * (first + last) // 2
    # Queries after the key range attend all of it.
    after_start = max(q_start, k_end)
    if q_end > after_start:
        total += (q_end - after_start) * (k_end - k_start)
    return total


class ContextParallelPlanner:
    def __init__(self, request: ContextParallelRequest):
        if not isinstance(request, ContextParallelRequest):
            raise ValueError(
                "request must be a ContextParallelRequest")
        self.request = request

    def _rank_ranges(self, policy):
        req = self.request
        if policy == "contiguous":
            return tuple(
                (chunk,) for chunk in _split_ranges(
                    req.seq_len, req.cp_size))
        if policy == "zigzag":
            chunks = _split_ranges(req.seq_len, 2 * req.cp_size)
            return tuple(
                tuple(chunk for chunk in (
                    chunks[rank],
                    chunks[2 * req.cp_size - 1 - rank])
                    if chunk[1] > chunk[0])
                for rank in range(req.cp_size))
        # striped
        blocks = []
        start = 0
        while start < req.seq_len:
            end = min(req.seq_len,
                      start + req.striped_block_tokens)
            blocks.append((start, end))
            start = end
        if len(blocks) < req.cp_size:
            raise ValueError(
                "striped cut needs at least cp_size blocks; "
                "lower striped_block_tokens or cp_size")
        return tuple(
            tuple(block for index, block in enumerate(blocks)
                  if index % req.cp_size == rank)
            for rank in range(req.cp_size))

    def plan(self, policy: str) -> ContextParallelPlan:
        if policy not in CONTEXT_PARALLEL_POLICIES:
            raise ValueError(f"unknown policy: {policy!r}")
        req = self.request
        rank_ranges = self._rank_ranges(policy)
        tokens = tuple(
            sum(end - start for start, end in ranges)
            for ranges in rank_ranges)
        kv_per_token = req.kv_bytes_per_token_per_layer
        max_shard_tokens = max(tokens)
        planned = []
        for rank in range(req.cp_size):
            step_pairs = []
            step_kv_ranks = []
            sent_bytes = 0
            masked_forward = 0
            masked_steps = 0
            step_compute = []
            step_comm = []
            for step in range(req.cp_size):
                kv_rank = (rank - step) % req.cp_size
                step_kv_ranks.append(kv_rank)
                pairs = sum(
                    _range_pairs(query, key, req.causal)
                    for query in rank_ranges[rank]
                    for key in rank_ranges[kv_rank])
                step_pairs.append(pairs)
                step_compute.append(
                    pairs * req.num_layers
                    / req.compute_pairs_per_second)
                if pairs == 0:
                    masked_steps += 1
                if step < req.cp_size - 1:
                    shard_bytes = (
                        tokens[kv_rank] * kv_per_token
                        * req.num_layers)
                    sent_bytes += shard_bytes
                    if pairs == 0:
                        masked_forward += shard_bytes
                    step_comm.append(
                        shard_bytes
                        / req.bandwidth_bytes_per_second
                        + req.latency_seconds * req.num_layers)
                else:
                    step_comm.append(0.0)
            # Forwarding overlaps the compute of the step
            # holding the shard; the next step waits for
            # whichever finishes later.
            clock = 0.0
            for step in range(req.cp_size):
                compute_end = clock + step_compute[step]
                comm_end = clock + step_comm[step]
                clock = max(compute_end, comm_end)
            compute_seconds = sum(step_compute)
            overhead = (len(rank_ranges[rank]) * req.num_layers
                        * req.range_overhead_seconds)
            resident = tokens[rank] * kv_per_token * req.num_layers
            ring_buffer = (
                2 * max_shard_tokens * kv_per_token
                if req.cp_size > 1 else 0)
            activations = (
                tokens[rank] * req.num_layers
                * req.activation_bytes_per_token_per_layer)
            planned.append(PlannedRank(
                rank=rank,
                ranges=rank_ranges[rank],
                tokens=tokens[rank],
                first_position=rank_ranges[rank][0][0],
                pairs=sum(step_pairs),
                step_pairs=tuple(step_pairs),
                step_kv_ranks=tuple(step_kv_ranks),
                masked_steps=masked_steps,
                sent_bytes=sent_bytes,
                masked_forward_bytes=masked_forward,
                compute_seconds=compute_seconds,
                range_overhead_seconds=overhead,
                step_seconds=clock + overhead,
                exposed_seconds=max(
                    0.0, clock - compute_seconds),
                peak_bytes=resident + ring_buffer + activations,
            ))
        total_pairs = sum(item.pairs for item in planned)
        mean_pairs = total_pairs / req.cp_size
        max_pairs = max(item.pairs for item in planned)
        step_seconds = max(
            item.step_seconds for item in planned)
        return ContextParallelPlan(
            policy=policy,
            ranks=tuple(planned),
            total_pairs=total_pairs,
            imbalance_ratio=(
                max_pairs / mean_pairs if mean_pairs else 1.0),
            utilisation=(
                mean_pairs / max_pairs if max_pairs else 1.0),
            masked_steps=sum(
                item.masked_steps for item in planned),
            masked_forward_bytes=sum(
                item.masked_forward_bytes for item in planned),
            max_sent_bytes_per_rank=max(
                item.sent_bytes for item in planned),
            step_seconds=step_seconds,
            exposed_seconds=max(
                item.exposed_seconds for item in planned),
            barrier_idle_seconds=step_seconds - min(
                item.step_seconds for item in planned),
            peak_bytes_per_rank=max(
                item.peak_bytes for item in planned),
            exchanges_per_rank=max(0, req.cp_size - 1),
        )

    def check(self, policy, contract) -> ContextParallelReport:
        if not isinstance(contract, ContextParallelContract):
            raise ValueError(
                "contract must be a ContextParallelContract")
        plan = self.plan(policy)
        violations = []
        if (contract.max_imbalance_ratio is not None
                and plan.imbalance_ratio
                > contract.max_imbalance_ratio):
            violations.append(
                f"imbalance {plan.imbalance_ratio:.3f} exceeds "
                f"{contract.max_imbalance_ratio:.3f}")
        if (contract.min_utilisation is not None
                and plan.utilisation
                < contract.min_utilisation):
            violations.append(
                f"utilisation {plan.utilisation:.3f} below "
                f"{contract.min_utilisation:.3f}")
        if (contract.max_masked_steps is not None
                and plan.masked_steps
                > contract.max_masked_steps):
            violations.append(
                f"masked steps {plan.masked_steps} exceeds "
                f"{contract.max_masked_steps}")
        if (contract.max_step_seconds is not None
                and plan.step_seconds
                > contract.max_step_seconds):
            violations.append(
                f"step {plan.step_seconds:.6f}s exceeds "
                f"{contract.max_step_seconds:.6f}s")
        if (contract.max_sent_bytes_per_rank is not None
                and plan.max_sent_bytes_per_rank
                > contract.max_sent_bytes_per_rank):
            violations.append(
                f"sent bytes {plan.max_sent_bytes_per_rank} "
                f"exceeds {contract.max_sent_bytes_per_rank}")
        if (contract.max_peak_bytes_per_rank is not None
                and plan.peak_bytes_per_rank
                > contract.max_peak_bytes_per_rank):
            violations.append(
                f"peak bytes {plan.peak_bytes_per_rank} "
                f"exceeds {contract.max_peak_bytes_per_rank}")
        return ContextParallelReport(
            plan=plan, passes=not violations,
            violations=tuple(violations))

    def compare(self, contract, policies=None):
        if policies is None:
            policies = CONTEXT_PARALLEL_POLICIES
        reports = tuple(
            self.check(policy, contract)
            for policy in policies)
        passing = [report for report in reports
                   if report.passes]
        chosen = None
        if passing:
            best = min(
                passing,
                key=lambda report: (
                    report.plan.step_seconds,
                    report.plan.peak_bytes_per_rank,
                    policies.index(report.plan.policy)))
            chosen = best.plan.policy
        return ContextParallelPolicyChoice(
            chosen=chosen, reports=reports)


@dataclass(frozen=True)
class AttentionPartial:
    """One ring step partial softmax for one query row.

    ``sum_exp`` is the sum of ``exp(logit - max_logit)``
    over the keys the step attended, and
    ``weighted_value`` is the sum of
    ``exp(logit - max_logit) * value`` over the same
    keys. A fully masked step is ``max_logit`` negative
    infinity, ``sum_exp`` zero, and a zero weighted
    value.
    """

    max_logit: float
    sum_exp: float
    weighted_value: tuple

    def __post_init__(self):
        if isinstance(self.max_logit, bool) or not isinstance(
                self.max_logit, (int, float)):
            raise ValueError("max_logit must be a number")
        if math.isnan(float(self.max_logit)):
            raise ValueError("max_logit must not be nan")
        object.__setattr__(
            self, "max_logit", float(self.max_logit))
        object.__setattr__(self, "sum_exp", _check_number(
            "sum_exp", self.sum_exp, 0.0))
        if not isinstance(self.weighted_value, (tuple, list)):
            raise ValueError("weighted_value must be a tuple")
        raw = tuple(self.weighted_value)
        if any(isinstance(value, bool)
               or not isinstance(value, (int, float))
               for value in raw):
            raise ValueError(
                "weighted_value entries must be numbers")
        values = tuple(float(value) for value in raw)
        if not values:
            raise ValueError("weighted_value must not be empty")
        if any(isinstance(value, bool)
               or not math.isfinite(value) for value in values):
            raise ValueError(
                "weighted_value entries must be finite numbers")
        object.__setattr__(self, "weighted_value", values)
        if self.sum_exp == 0.0:
            if self.max_logit != -math.inf:
                raise ValueError(
                    "a zero sum_exp partial is a masked step "
                    "and must carry max_logit -inf")
            if any(value != 0.0 for value in values):
                raise ValueError(
                    "a masked partial must carry a zero "
                    "weighted value")
        elif not math.isfinite(self.max_logit):
            raise ValueError(
                "a partial with positive sum_exp must carry "
                "a finite max_logit")


@dataclass(frozen=True)
class MergedAttention:
    max_logit: float
    sum_exp: float
    logsumexp: float
    output: tuple


def partial_from_logits(logits, values, width=None):
    """Build the partial a correct step would record.

    An empty step, such as a fully masked ring step,
    passes no logits or values and states the value
    ``width`` so the empty partial still lines up with
    the live partials it merges with.
    """
    logits = tuple(logits)
    values = tuple(tuple(row) for row in values)
    if len(logits) != len(values):
        raise ValueError("logits and values must align")
    if not values:
        if width is None:
            raise ValueError(
                "an empty partial must state its width")
        _check_int("width", width, 1)
        return AttentionPartial(
            -math.inf, 0.0, tuple(0.0 for _ in range(width)))
    if not values[0]:
        raise ValueError("values must have a nonzero width")
    width = len(values[0])
    if any(len(row) != width for row in values):
        raise ValueError("value rows must share one width")
    if any(isinstance(logit, bool)
           or not isinstance(logit, (int, float))
           for logit in logits):
        raise ValueError("logits must be numbers")
    checked = tuple(float(logit) for logit in logits)
    if any(not math.isfinite(logit) for logit in checked):
        raise ValueError("logits must be finite")
    if any(isinstance(entry, bool)
           or not isinstance(entry, (int, float))
           or not math.isfinite(float(entry))
           for row in values for entry in row):
        raise ValueError("value entries must be finite numbers")
    peak = max(checked)
    weights = [math.exp(logit - peak) for logit in checked]
    weighted = tuple(
        sum(weight * float(row[index])
            for weight, row in zip(weights, values))
        for index in range(width))
    return AttentionPartial(peak, sum(weights), weighted)


def merge_attention_partials(partials) -> MergedAttention:
    """Merge ring step partials by rescaling to one maximum."""
    partials = tuple(partials)
    if not partials:
        raise ValueError("at least one partial is required")
    for partial in partials:
        if not isinstance(partial, AttentionPartial):
            raise ValueError(
                "partials must be AttentionPartial records")
    width = len(partials[0].weighted_value)
    if any(len(partial.weighted_value) != width
           for partial in partials):
        raise ValueError(
            "partials must share one value width")
    live = [partial for partial in partials
            if partial.sum_exp > 0.0]
    if not live:
        return MergedAttention(
            -math.inf, 0.0, -math.inf,
            tuple(0.0 for _ in range(width)))
    peak = max(partial.max_logit for partial in live)
    denom = 0.0
    numerator = [0.0] * width
    for partial in live:
        scale = math.exp(partial.max_logit - peak)
        denom += partial.sum_exp * scale
        for index in range(width):
            numerator[index] += (
                partial.weighted_value[index] * scale)
    return MergedAttention(
        max_logit=peak,
        sum_exp=denom,
        logsumexp=peak + math.log(denom),
        output=tuple(value / denom for value in numerator),
    )


@dataclass(frozen=True)
class ContextParallelStepRecord:
    rank: int
    step: int
    kv_rank: int
    claimed_pairs: int
    claimed_sent_bytes: int
    claimed_first_position: int

    def __post_init__(self):
        for name in ("rank", "step", "kv_rank"):
            if isinstance(getattr(self, name), bool) or not \
                    isinstance(getattr(self, name), int):
                raise ValueError(f"{name} must be an int")
        _check_int("claimed_pairs", self.claimed_pairs, 0)
        _check_int("claimed_sent_bytes",
                   self.claimed_sent_bytes, 0)
        _check_int("claimed_first_position",
                   self.claimed_first_position, 0)


@dataclass(frozen=True)
class ContextParallelMergeRecord:
    rank: int
    partials: tuple
    claimed_output: tuple
    claimed_logsumexp: float

    def __post_init__(self):
        if isinstance(self.rank, bool) or not isinstance(
                self.rank, int):
            raise ValueError("rank must be an int")
        object.__setattr__(self, "partials",
                           tuple(self.partials))
        object.__setattr__(
            self, "claimed_output",
            tuple(float(value)
                  for value in self.claimed_output))
        if isinstance(self.claimed_logsumexp, bool) or not \
                isinstance(self.claimed_logsumexp, (int, float)):
            raise ValueError(
                "claimed_logsumexp must be a number")
        if math.isnan(float(self.claimed_logsumexp)):
            raise ValueError(
                "claimed_logsumexp must not be nan")
        object.__setattr__(
            self, "claimed_logsumexp",
            float(self.claimed_logsumexp))


@dataclass(frozen=True)
class ContextParallelFinding:
    kind: str
    rank: int | None
    step: int | None
    detail: str


@dataclass(frozen=True)
class ContextParallelAudit:
    verdict: str
    findings: tuple
    records_checked: int
    merges_checked: int


def audit_context_parallel_steps(
        request, policy, records, merge_records=(),
        min_records=1, tolerance=1e-6):
    """Grade recorded ring steps and merges against a cut."""
    planner = ContextParallelPlanner(request)
    plan = planner.plan(policy)
    req = request
    _check_int("min_records", min_records, 0)
    tolerance = _check_number(
        "tolerance", tolerance, 0.0, strict=True)
    records = tuple(records)
    merge_records = tuple(merge_records)
    findings = []

    def add(kind, rank, step, detail):
        findings.append(ContextParallelFinding(
            kind=kind, rank=rank, step=step, detail=detail))

    seen = set()
    for record in records:
        if not isinstance(record, ContextParallelStepRecord):
            raise ValueError(
                "records must be ContextParallelStepRecord "
                "records")
        if not 0 <= record.rank < req.cp_size:
            add("unknown_rank", record.rank, record.step,
                f"rank {record.rank} is outside the context "
                f"parallel degree {req.cp_size}")
            continue
        if not 0 <= record.step < req.cp_size:
            add("unknown_step", record.rank, record.step,
                f"step {record.step} is outside the ring of "
                f"{req.cp_size} steps")
            continue
        key = (record.rank, record.step)
        if key in seen:
            add("duplicate_step", record.rank, record.step,
                "step recorded more than once for this rank")
            continue
        seen.add(key)
        planned = plan.ranks[record.rank]
        expected_kv = planned.step_kv_ranks[record.step]
        if record.kv_rank != expected_kv:
            add("wrong_kv_rank", record.rank, record.step,
                f"ring order predicts shard {expected_kv}, "
                f"record claims shard {record.kv_rank}")
        expected_pairs = planned.step_pairs[record.step]
        if record.claimed_pairs != expected_pairs:
            if expected_pairs == 0:
                add("masked_step_pairs", record.rank,
                    record.step,
                    f"step is fully masked under the causal "
                    f"cut but claims {record.claimed_pairs} "
                    f"attended pairs")
            else:
                add("wrong_pairs", record.rank, record.step,
                    f"claimed {record.claimed_pairs} pairs, "
                    f"ranges recompute to {expected_pairs}")
        if record.step < req.cp_size - 1:
            expected_sent = (
                plan.ranks[expected_kv].tokens
                * req.kv_bytes_per_token_per_layer
                * req.num_layers)
        else:
            expected_sent = 0
        if record.claimed_sent_bytes != expected_sent:
            add("wrong_sent_bytes", record.rank, record.step,
                f"claimed {record.claimed_sent_bytes} sent "
                f"bytes, shard recomputes to {expected_sent}")
        if (record.claimed_first_position
                != planned.first_position):
            if (record.claimed_first_position == 0
                    and planned.first_position > 0):
                add("position_offset_reset", record.rank,
                    record.step,
                    f"first query position restarts at 0, "
                    f"the cut starts this rank at "
                    f"{planned.first_position}")
            else:
                add("wrong_first_position", record.rank,
                    record.step,
                    f"claimed first position "
                    f"{record.claimed_first_position}, the "
                    f"cut starts this rank at "
                    f"{planned.first_position}")
    for rank in range(req.cp_size):
        for step in range(req.cp_size):
            if (rank, step) not in seen:
                add("missing_step", rank, step,
                    "no record for this rank and ring step")

    seen_merges = set()
    for record in merge_records:
        if not isinstance(record, ContextParallelMergeRecord):
            raise ValueError(
                "merge records must be "
                "ContextParallelMergeRecord records")
        if not 0 <= record.rank < req.cp_size:
            add("unknown_merge_rank", record.rank, None,
                f"merge rank {record.rank} is outside the "
                f"context parallel degree {req.cp_size}")
            continue
        if record.rank in seen_merges:
            add("duplicate_merge", record.rank, None,
                "merge recorded more than once for this rank")
            continue
        seen_merges.add(record.rank)
        if not record.partials:
            add("empty_merge_partials", record.rank, None,
                "merge claims an output from no partials")
            continue
        merged = merge_attention_partials(record.partials)
        claimed = record.claimed_output
        output_ok = (
            len(claimed) == len(merged.output)
            and all(
                math.isfinite(value)
                and abs(value - expected)
                <= tolerance + tolerance * abs(expected)
                for value, expected in zip(
                    claimed, merged.output)))
        if not output_ok:
            add("merge_output_mismatch", record.rank, None,
                "claimed output does not match the rescaled "
                "merge of the recorded partials; averaging "
                "step outputs is not a softmax merge")
        expected_lse = merged.logsumexp
        claimed_lse = record.claimed_logsumexp
        if math.isinf(expected_lse):
            lse_ok = claimed_lse == expected_lse
        else:
            lse_ok = (
                math.isfinite(claimed_lse)
                and abs(claimed_lse - expected_lse)
                <= tolerance + tolerance * abs(expected_lse))
        if not lse_ok:
            add("merge_logsumexp_mismatch", record.rank,
                None,
                f"claimed logsumexp {claimed_lse}, partials "
                f"recompute to {expected_lse}")

    if findings:
        verdict = "fail"
    elif len(records) < min_records:
        verdict = "unknown"
    else:
        verdict = "pass"
    return ContextParallelAudit(
        verdict=verdict,
        findings=tuple(findings),
        records_checked=len(records),
        merges_checked=len(merge_records),
    )
