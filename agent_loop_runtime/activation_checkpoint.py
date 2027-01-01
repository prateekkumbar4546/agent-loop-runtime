"""Activation checkpointing contracts.

Training memory is often not the weights. It is the
activations saved during the forward pass so the backward
pass can use them, and that term grows with layers, tokens,
and hidden size while the weights stay fixed. Activation
checkpointing trades compute for that memory: keep only
the input tensor at the start of a segment of layers,
throw the interior activations away, and recompute the
segment forward during backward when its gradients are
needed. Three decisions decide whether that trade is worth
making, and each one fails quietly when it is wrong.

First, segment length. Checkpointing every layer keeps
every boundary input and rematerialises one layer at a
time, which is the smallest rematerialisation peak and
the largest boundary bill. Checkpointing nothing keeps
every saved tensor and recomputes nothing. Between those
ends the peak is boundaries plus the largest segment
interior, so the best segment length balances the two
terms. The textbook square root rule only balances them
when a boundary costs about as much as one layer of
saved activations. When boundaries are cheap next to
saved tensors, shorter segments win, and when layers are
uneven the optimum moves again, so this module searches
every segment length instead of trusting the rule.

Second, what to recompute. Full checkpointing repeats
one whole forward pass, which against a backward pass
that costs about two forwards is roughly a third more
compute. Selective recompute drops only a declared
subset of each layer, the large cheap to recompute part
such as attention probabilities, keeps the rest, and
repeats only that subset. It saves less memory and costs
far less compute, and combining it with segment
checkpointing lowers the rematerialisation peak inside a
segment. A policy that looks free on memory can be the
most expensive one on the clock, so both numbers are
reported together and a contract can bound each.

Third, whether the recompute is the same forward. A
segment that contains dropout or any other stochastic
operation only reproduces its activations if the random
state at the segment start was saved and restored.
Recomputing with a fresh random state gives different
masks, different activations, and gradients for a forward
pass that never happened, with no error anywhere. The
same silence covers a checkpoint that quietly keeps its
interior activations anyway, a boundary that was never
saved, and a segment recomputed twice.

This module makes those rules executable on declared
records. It is accounting and audit, not training: no
model, no tensors, no GPU, and no autograd. The caller
declares each layer in forward order with the bytes it
saves for backward, the bytes of its boundary input
tensor, the subset of saved bytes a selective policy
would drop and the flops to recompute that subset,
forward and backward flops, and whether the layer is
stochastic, plus a compute rate, fixed resident bytes
such as parameters, gradients, and optimizer state, an
optional segment length, and per boundary and per
recompute overheads. Six policies replay the same layers:

- ``none``: save everything, recompute nothing.
- ``selective``: drop the declared subset per layer and
  recompute only that subset during backward.
- ``full``: checkpoint every layer on its own.
- ``uniform``: checkpoint segments of the declared
  length, or the square root of the layer count rounded
  up when none is declared.
- ``uniform_optimal``: checkpoint segments of the length
  that minimises the peak, found by trying every length.
- ``uniform_selective``: uniform segments whose interior
  also drops the selective subset, so the rematerialised
  segment peak is the kept interior plus one layer of
  dropped bytes.

Plans report segments with their layer ranges, boundary
bytes, interior bytes, and recompute flops, boundary
count and total boundary bytes, bytes kept after the
forward pass, the rematerialisation peak, peak activation
bytes and peak bytes including the fixed resident term,
memory saved against saving everything, base and
recompute flops with the recompute fraction, overhead,
and step time. ``ActivationCheckpointContract`` bounds
peak bytes, step time, recompute fraction, memory saved
fraction, and boundary count, names every broken bound,
and rejects an empty contract. Policy choice keeps
passing policies and picks the lowest step time, then
the lowest peak, then the earlier candidate, returning
none when nothing passes.

``audit_activation_checkpoint_layers`` grades recorded
per layer evidence against a declared policy: every layer
records exactly once, claimed saved bytes recompute from
the policy, a boundary is saved exactly at segment
starts, interior activations are not quietly kept,
recompute happens exactly once where the policy requires
it and never where it does not, claimed recompute flops
match the layer, and a stochastic layer under a
recomputing policy saved its random state. Findings are
structured with kind, layer, and detail. The verdict is
``pass``, ``fail``, or ``unknown``: fewer records than a
caller stated minimum is thin evidence and reads
``unknown`` rather than passing by vacuity, unless a
finding already failed it.

Model limits, stated plainly:

- This grades declared layer sizes and flop counts, not
  a real training step. The compute rate folds kernel
  efficiency and hardware into one caller number, and
  memory bandwidth for writing boundaries and reading
  them back is only the declared per boundary overhead,
  not a traffic model.
- Peak activation bytes for a checkpointing policy are
  all boundaries plus the larger of the largest segment
  interior and the largest single layer, which is
  conservative: it assumes every boundary is still
  resident when the last segment is rematerialised and
  that a recompute holds its whole segment at once.
  Allocator reuse, fragmentation, in place operations,
  and saved tensor hooks that compress or offload are
  out of scope.
- Selective recompute is one declared subset per layer.
  There is no per operator choice inside a layer, no
  distinction between recomputing in the forward pass
  under no grad and recomputing during backward, and no
  accounting for a subset whose recompute needs another
  dropped tensor first.
- Backward flops default to twice forward flops when
  not declared, which is the usual dense estimate and
  wrong for layers dominated by embedding lookups,
  normalisation, or communication. Declare them when
  they matter.
- The audit checks that random state was recorded as
  saved. It cannot prove the restored state was the
  right one, that recomputed activations matched the
  originals bitwise, or that a layer declared
  deterministic really is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

ACTIVATION_CHECKPOINT_POLICIES = (
    "none",
    "selective",
    "full",
    "uniform",
    "uniform_optimal",
    "uniform_selective",
)
ACTIVATION_CHECKPOINT_FINDING_KINDS = (
    "double_recompute",
    "duplicate_layer",
    "missing_boundary",
    "missing_layer",
    "missing_recompute",
    "rng_not_saved",
    "saved_interior_activations",
    "unexpected_boundary",
    "unexpected_recompute",
    "unknown_layer",
    "wrong_recompute_flops",
    "wrong_saved_bytes",
)
_CHECKPOINT_POLICIES = (
    "full",
    "uniform",
    "uniform_optimal",
    "uniform_selective",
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
class CheckpointLayer:
    """One declared layer in forward order.

    ``saved_bytes`` is everything the layer keeps for
    backward when nothing is checkpointed.
    ``boundary_bytes`` is its input tensor, the one
    tensor a checkpoint segment starting here keeps.
    ``selective_drop_bytes`` is the subset of saved bytes
    a selective policy drops, and
    ``selective_recompute_flops`` is what recomputing
    that subset costs. ``backward_flops`` defaults to
    twice the forward flops.
    """

    saved_bytes: int
    boundary_bytes: int
    forward_flops: float
    backward_flops: float | None = None
    selective_drop_bytes: int = 0
    selective_recompute_flops: float = 0.0
    stochastic: bool = False
    name: str = ""

    def __post_init__(self):
        _check_int("saved_bytes", self.saved_bytes, 1)
        _check_int("boundary_bytes", self.boundary_bytes, 0)
        _check_int("selective_drop_bytes",
                   self.selective_drop_bytes, 0)
        if self.selective_drop_bytes > self.saved_bytes:
            raise ValueError(
                "selective_drop_bytes must not exceed "
                "saved_bytes")
        object.__setattr__(self, "forward_flops",
                           _check_number(
                               "forward_flops",
                               self.forward_flops, 0.0,
                               strict=True))
        if self.backward_flops is None:
            object.__setattr__(
                self, "backward_flops",
                2.0 * self.forward_flops)
        else:
            object.__setattr__(self, "backward_flops",
                               _check_number(
                                   "backward_flops",
                                   self.backward_flops, 0.0))
        object.__setattr__(
            self, "selective_recompute_flops",
            _check_number("selective_recompute_flops",
                          self.selective_recompute_flops, 0.0))
        if (self.selective_recompute_flops
                > self.forward_flops):
            raise ValueError(
                "selective_recompute_flops must not exceed "
                "forward_flops")
        if not isinstance(self.stochastic, bool):
            raise ValueError("stochastic must be a bool")
        if not isinstance(self.name, str):
            raise ValueError("name must be a string")

    @property
    def kept_bytes(self) -> int:
        """Saved bytes a selective policy still keeps."""
        return self.saved_bytes - self.selective_drop_bytes


@dataclass(frozen=True)
class ActivationCheckpointRequest:
    """Declared layers and rates for one training step."""

    layers: tuple
    flops_per_second: float
    fixed_bytes: int = 0
    segment_layers: int | None = None
    checkpoint_overhead_seconds: float = 0.0
    recompute_overhead_seconds: float = 0.0

    def __post_init__(self):
        layers = tuple(self.layers)
        if not layers:
            raise ValueError("at least one layer is required")
        for layer in layers:
            if not isinstance(layer, CheckpointLayer):
                raise ValueError(
                    "layers must be CheckpointLayer records")
        object.__setattr__(self, "layers", layers)
        object.__setattr__(self, "flops_per_second",
                           _check_number(
                               "flops_per_second",
                               self.flops_per_second, 0.0,
                               strict=True))
        _check_int("fixed_bytes", self.fixed_bytes, 0)
        if self.segment_layers is not None:
            _check_int("segment_layers",
                       self.segment_layers, 1)
            if self.segment_layers > len(layers):
                raise ValueError(
                    "segment_layers must not exceed the "
                    "layer count")
        for name in ("checkpoint_overhead_seconds",
                     "recompute_overhead_seconds"):
            object.__setattr__(self, name, _check_number(
                name, getattr(self, name), 0.0))

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def sqrt_segment_layers(self) -> int:
        return math.ceil(math.sqrt(len(self.layers)))


@dataclass(frozen=True)
class PlannedSegment:
    start_layer: int
    end_layer: int
    boundary_bytes: int
    interior_bytes: int
    recompute_flops: float


@dataclass(frozen=True)
class ActivationCheckpointPlan:
    policy: str
    segment_layers: int | None
    segments: tuple
    boundary_count: int
    boundary_bytes: int
    kept_bytes: int
    rematerialised_peak_bytes: int
    peak_activation_bytes: int
    peak_bytes: int
    memory_saved_bytes: int
    memory_saved_fraction: float
    base_flops: float
    recompute_flops: float
    recompute_fraction: float
    overhead_seconds: float
    step_seconds: float


@dataclass(frozen=True)
class ActivationCheckpointContract:
    max_peak_bytes: int | None = None
    max_step_seconds: float | None = None
    max_recompute_fraction: float | None = None
    min_memory_saved_fraction: float | None = None
    max_boundary_count: int | None = None

    def __post_init__(self):
        names = ("max_peak_bytes", "max_step_seconds",
                 "max_recompute_fraction",
                 "min_memory_saved_fraction",
                 "max_boundary_count")
        if all(getattr(self, name) is None for name in names):
            raise ValueError(
                "contract must bound at least one quantity")
        if self.max_peak_bytes is not None:
            _check_int("max_peak_bytes",
                       self.max_peak_bytes, 0)
        if self.max_boundary_count is not None:
            _check_int("max_boundary_count",
                       self.max_boundary_count, 0)
        if self.max_step_seconds is not None:
            object.__setattr__(
                self, "max_step_seconds", _check_number(
                    "max_step_seconds",
                    self.max_step_seconds, 0.0, strict=True))
        if self.max_recompute_fraction is not None:
            object.__setattr__(
                self, "max_recompute_fraction",
                _check_number("max_recompute_fraction",
                              self.max_recompute_fraction,
                              0.0))
        if self.min_memory_saved_fraction is not None:
            value = _check_number(
                "min_memory_saved_fraction",
                self.min_memory_saved_fraction, -1.0)
            if value > 1.0:
                raise ValueError(
                    "min_memory_saved_fraction must not "
                    "exceed 1")
            object.__setattr__(
                self, "min_memory_saved_fraction", value)


@dataclass(frozen=True)
class ActivationCheckpointReport:
    plan: ActivationCheckpointPlan
    passes: bool
    violations: tuple


@dataclass(frozen=True)
class ActivationCheckpointPolicyChoice:
    chosen: str | None
    reports: tuple


class ActivationCheckpointPlanner:
    def __init__(self, request):
        if not isinstance(
                request, ActivationCheckpointRequest):
            raise ValueError(
                "request must be an "
                "ActivationCheckpointRequest")
        self.request = request

    def _segment_ranges(self, segment_layers):
        count = self.request.num_layers
        return tuple(
            (start, min(count, start + segment_layers))
            for start in range(0, count, segment_layers))

    def _checkpoint_peak(self, segment_layers, selective):
        """Peak activation bytes for a segment length."""
        req = self.request
        boundary_total = 0
        interior_peak = 0
        for start, end in self._segment_ranges(
                segment_layers):
            boundary_total += req.layers[start].boundary_bytes
            if selective:
                interior = (
                    sum(layer.kept_bytes
                        for layer in req.layers[start:end])
                    + max(layer.selective_drop_bytes
                          for layer in req.layers[start:end]))
            else:
                interior = sum(
                    layer.saved_bytes
                    for layer in req.layers[start:end])
            interior_peak = max(interior_peak, interior)
        transient = max(
            layer.saved_bytes for layer in req.layers)
        return boundary_total + max(interior_peak, transient)

    def optimal_segment_layers(self, selective=False):
        """Segment length minimising the peak.

        Every length from one layer to the whole stack is
        tried, so uneven layers and cheap or expensive
        boundaries move the optimum away from the square
        root rule when they should. Ties go to the length
        with fewer boundaries, then the shorter length.
        """
        best = None
        for length in range(1, self.request.num_layers + 1):
            peak = self._checkpoint_peak(length, selective)
            boundaries = len(self._segment_ranges(length))
            key = (peak, boundaries, length)
            if best is None or key < best[0]:
                best = (key, length)
        return best[1]

    def plan(self, policy):
        if policy not in ACTIVATION_CHECKPOINT_POLICIES:
            raise ValueError(f"unknown policy: {policy!r}")
        req = self.request
        layers = req.layers
        base_flops = sum(
            layer.forward_flops + layer.backward_flops
            for layer in layers)
        none_peak = sum(
            layer.saved_bytes for layer in layers)
        if policy == "none":
            segments = (PlannedSegment(
                start_layer=0,
                end_layer=len(layers),
                boundary_bytes=0,
                interior_bytes=none_peak,
                recompute_flops=0.0),)
            segment_layers = None
            boundary_count = 0
            boundary_bytes = 0
            kept = none_peak
            rematerialised = 0
            peak_activation = none_peak
            recompute = 0.0
            overhead = 0.0
        elif policy == "selective":
            segments = tuple(
                PlannedSegment(
                    start_layer=index,
                    end_layer=index + 1,
                    boundary_bytes=0,
                    interior_bytes=layer.kept_bytes,
                    recompute_flops=(
                        layer.selective_recompute_flops))
                for index, layer in enumerate(layers))
            segment_layers = 1
            boundary_count = 0
            boundary_bytes = 0
            kept = sum(layer.kept_bytes for layer in layers)
            rematerialised = max(
                layer.selective_drop_bytes for layer in layers)
            peak_activation = kept + rematerialised
            recompute = sum(
                layer.selective_recompute_flops
                for layer in layers)
            overhead = (
                len(layers)
                * req.recompute_overhead_seconds)
        else:
            selective = policy == "uniform_selective"
            if policy == "full":
                segment_layers = 1
            elif policy == "uniform_optimal":
                segment_layers = self.optimal_segment_layers()
            elif req.segment_layers is not None:
                segment_layers = req.segment_layers
            else:
                segment_layers = req.sqrt_segment_layers
            planned = []
            for start, end in self._segment_ranges(
                    segment_layers):
                if selective:
                    interior = (
                        sum(layer.kept_bytes
                            for layer in layers[start:end])
                        + max(layer.selective_drop_bytes
                              for layer in layers[start:end]))
                else:
                    interior = sum(
                        layer.saved_bytes
                        for layer in layers[start:end])
                planned.append(PlannedSegment(
                    start_layer=start,
                    end_layer=end,
                    boundary_bytes=(
                        layers[start].boundary_bytes),
                    interior_bytes=interior,
                    recompute_flops=sum(
                        layer.forward_flops
                        for layer in layers[start:end]),
                ))
            segments = tuple(planned)
            boundary_count = len(segments)
            boundary_bytes = sum(
                segment.boundary_bytes
                for segment in segments)
            kept = boundary_bytes
            rematerialised = max(
                segment.interior_bytes for segment in segments)
            peak_activation = self._checkpoint_peak(
                segment_layers, selective)
            recompute = sum(
                layer.forward_flops for layer in layers)
            overhead = (
                boundary_count
                * req.checkpoint_overhead_seconds
                + boundary_count
                * req.recompute_overhead_seconds)
        saved = none_peak - peak_activation
        return ActivationCheckpointPlan(
            policy=policy,
            segment_layers=segment_layers,
            segments=segments,
            boundary_count=boundary_count,
            boundary_bytes=boundary_bytes,
            kept_bytes=kept,
            rematerialised_peak_bytes=rematerialised,
            peak_activation_bytes=peak_activation,
            peak_bytes=req.fixed_bytes + peak_activation,
            memory_saved_bytes=saved,
            memory_saved_fraction=(
                saved / none_peak if none_peak else 0.0),
            base_flops=base_flops,
            recompute_flops=recompute,
            recompute_fraction=(
                recompute / base_flops if base_flops else 0.0),
            overhead_seconds=overhead,
            step_seconds=(
                (base_flops + recompute)
                / req.flops_per_second + overhead),
        )

    def check(self, policy, contract):
        if not isinstance(
                contract, ActivationCheckpointContract):
            raise ValueError(
                "contract must be an "
                "ActivationCheckpointContract")
        plan = self.plan(policy)
        violations = []
        if (contract.max_peak_bytes is not None
                and plan.peak_bytes
                > contract.max_peak_bytes):
            violations.append(
                f"peak bytes {plan.peak_bytes} exceeds "
                f"{contract.max_peak_bytes}")
        if (contract.max_step_seconds is not None
                and plan.step_seconds
                > contract.max_step_seconds):
            violations.append(
                f"step {plan.step_seconds:.6f}s exceeds "
                f"{contract.max_step_seconds:.6f}s")
        if (contract.max_recompute_fraction is not None
                and plan.recompute_fraction
                > contract.max_recompute_fraction):
            violations.append(
                f"recompute fraction "
                f"{plan.recompute_fraction:.3f} exceeds "
                f"{contract.max_recompute_fraction:.3f}")
        if (contract.min_memory_saved_fraction is not None
                and plan.memory_saved_fraction
                < contract.min_memory_saved_fraction):
            violations.append(
                f"memory saved fraction "
                f"{plan.memory_saved_fraction:.3f} below "
                f"{contract.min_memory_saved_fraction:.3f}")
        if (contract.max_boundary_count is not None
                and plan.boundary_count
                > contract.max_boundary_count):
            violations.append(
                f"boundary count {plan.boundary_count} "
                f"exceeds {contract.max_boundary_count}")
        return ActivationCheckpointReport(
            plan=plan, passes=not violations,
            violations=tuple(violations))

    def compare(self, contract, policies=None):
        if policies is None:
            policies = ACTIVATION_CHECKPOINT_POLICIES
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
                    report.plan.peak_bytes,
                    policies.index(report.plan.policy)))
            chosen = best.plan.policy
        return ActivationCheckpointPolicyChoice(
            chosen=chosen, reports=reports)


@dataclass(frozen=True)
class ActivationCheckpointLayerRecord:
    """Recorded evidence for one layer of one step."""

    layer: int
    claimed_saved_bytes: int
    boundary_saved: bool
    recompute_count: int
    claimed_recompute_flops: float
    rng_state_saved: bool = False

    def __post_init__(self):
        if isinstance(self.layer, bool) or not isinstance(
                self.layer, int):
            raise ValueError("layer must be an int")
        _check_int("claimed_saved_bytes",
                   self.claimed_saved_bytes, 0)
        _check_int("recompute_count",
                   self.recompute_count, 0)
        object.__setattr__(
            self, "claimed_recompute_flops",
            _check_number("claimed_recompute_flops",
                          self.claimed_recompute_flops, 0.0))
        for name in ("boundary_saved", "rng_state_saved"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")


@dataclass(frozen=True)
class ActivationCheckpointFinding:
    kind: str
    layer: int | None
    detail: str


@dataclass(frozen=True)
class ActivationCheckpointAudit:
    verdict: str
    findings: tuple
    records_checked: int


def _expected_layer(request, policy, segment_layers, index):
    """Saved bytes, boundary flag, and recompute for a layer."""
    layer = request.layers[index]
    if policy == "none":
        return layer.saved_bytes, False, 0, 0.0
    if policy == "selective":
        count = 1 if layer.selective_drop_bytes else 0
        return (layer.kept_bytes, False, count,
                layer.selective_recompute_flops)
    at_start = index % segment_layers == 0
    saved = layer.boundary_bytes if at_start else 0
    return saved, at_start, 1, layer.forward_flops


def audit_activation_checkpoint_layers(
        request, policy, records, min_records=1):
    """Grade recorded layers against a declared policy."""
    planner = ActivationCheckpointPlanner(request)
    plan = planner.plan(policy)
    req = request
    _check_int("min_records", min_records, 0)
    records = tuple(records)
    findings = []

    def add(kind, layer, detail):
        findings.append(ActivationCheckpointFinding(
            kind=kind, layer=layer, detail=detail))

    seen = set()
    for record in records:
        if not isinstance(
                record, ActivationCheckpointLayerRecord):
            raise ValueError(
                "records must be "
                "ActivationCheckpointLayerRecord records")
        if not 0 <= record.layer < req.num_layers:
            add("unknown_layer", record.layer,
                f"layer {record.layer} is outside the "
                f"declared {req.num_layers} layers")
            continue
        if record.layer in seen:
            add("duplicate_layer", record.layer,
                "layer recorded more than once")
            continue
        seen.add(record.layer)
        layer = req.layers[record.layer]
        saved, boundary, count, flops = _expected_layer(
            req, policy, plan.segment_layers, record.layer)
        if record.claimed_saved_bytes != saved:
            if (policy in _CHECKPOINT_POLICIES
                    and not boundary
                    and record.claimed_saved_bytes
                    == layer.saved_bytes):
                add("saved_interior_activations",
                    record.layer,
                    "interior layer kept its full saved "
                    "activations under a checkpointing "
                    "policy, so the segment saved no "
                    "memory there")
            else:
                add("wrong_saved_bytes", record.layer,
                    f"claimed {record.claimed_saved_bytes} "
                    f"saved bytes, the policy recomputes "
                    f"to {saved}")
        if boundary and not record.boundary_saved:
            add("missing_boundary", record.layer,
                "segment start did not save its boundary "
                "input, so the segment cannot be "
                "recomputed")
        if not boundary and record.boundary_saved:
            add("unexpected_boundary", record.layer,
                "boundary saved away from a segment start, "
                "which the declared segment length does "
                "not predict")
        if count == 1 and record.recompute_count == 0:
            add("missing_recompute", record.layer,
                "layer was never recomputed, so backward "
                "used activations the policy said were "
                "dropped")
        elif count == 0 and record.recompute_count > 0:
            add("unexpected_recompute", record.layer,
                "layer recomputed under a policy that "
                "saves everything")
        elif record.recompute_count > count:
            add("double_recompute", record.layer,
                f"layer recomputed "
                f"{record.recompute_count} times, the "
                f"policy recomputes it once")
        if record.claimed_recompute_flops != flops:
            add("wrong_recompute_flops", record.layer,
                f"claimed "
                f"{record.claimed_recompute_flops:.6g} "
                f"recompute flops, the layer recomputes "
                f"to {flops:.6g}")
        if (count == 1 and layer.stochastic
                and not record.rng_state_saved):
            add("rng_not_saved", record.layer,
                "stochastic layer recomputed without saved "
                "random state, so its masks on recompute "
                "are not the masks from the forward pass")
    for index in range(req.num_layers):
        if index not in seen:
            add("missing_layer", index,
                "no record for this layer")

    if findings:
        verdict = "fail"
    elif len(records) < min_records:
        verdict = "unknown"
    else:
        verdict = "pass"
    return ActivationCheckpointAudit(
        verdict=verdict,
        findings=tuple(findings),
        records_checked=len(records),
    )
