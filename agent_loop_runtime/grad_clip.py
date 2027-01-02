"""Gradient clipping contracts.

Clipping decides how much of a gradient step survives,
and the common mistakes are silent: training still runs,
loss still moves, and the update that lands is not the
update that was declared. A global norm cap computed
over the wrong parameter list leaves the tensors that
spike outside the cap. A per tensor cap read as a global
cap lets the total norm grow with the square root of
the tensor count. Elementwise value clamping quietly
rotates the update toward its small coordinates, because
only the large ones are cut. Adaptive clipping by the
ratio of gradient norm to weight norm protects small
weights, but only when bias and norm parameters are
excluded the way the method requires, and only when the
weight norm floor is the declared one rather than zero.
A coefficient applied before unscaling in a mixed
precision step clips a scaled gradient to an unscaled
cap. None of these raise. Each one trains a slightly
different model than the configuration says.

This module makes those rules executable on declared
records. It is accounting and audit, not training: no
model, no optimizer, no gradients, no GPU. The caller
declares tensors by name with an element count, a
gradient norm, the largest absolute gradient element,
a weight norm, and whether the tensor is excluded from
clipping, plus the caps each policy needs. Five
policies replay the same declaration:

- ``no_clip``: the gradient as declared. The baseline
  every cap is measured against.
- ``global_norm``: one coefficient for every included
  tensor, ``max_norm / (pool_norm + eps)`` capped at
  one, the convention common frameworks use. Direction
  over the included pool is preserved exactly, and one
  spiking tensor shrinks every other tensor with it.
- ``per_tensor_norm``: each included tensor capped at
  ``max_norm`` on its own. A spike is contained in its
  own tensor, the total norm can still reach
  ``max_norm`` times the square root of the tensor
  count, and the direction rotates toward the tensors
  that were not clipped.
- ``value``: every element clamped to the declared
  clip value. Exact only when each included tensor
  declares an absolute value histogram consistent with
  its norm, element count, and largest element, because
  a norm and a maximum do not determine how much of the
  norm sits above the clamp. A declaration without
  histograms reports this policy as not runnable rather
  than estimating it.
- ``adaptive``: adaptive gradient clipping. Each
  included tensor is capped at ``agc_lambda`` times the
  larger of its weight norm and the declared weight
  norm floor, so the update to weight ratio is bounded
  per tensor instead of the gradient norm alone.

Excluded tensors are never scaled and never enter the
global pool norm, under every policy. That is the
declaration the caller makes for bias and norm
parameters, and the audit holds a run to it: an excluded
tensor that was scaled anyway is its own finding.

Plans report the pool norm and the total norm before
and after, the retained fraction of the total norm,
the direction cosine between the declared gradient and
the clipped one over all tensors, clipped tensor and
element counts, the smallest and largest coefficient
applied, the largest tensor norm and largest absolute
element after clipping, the excluded share of the
declared norm, and, when a learning rate is declared,
the update norm and the largest per tensor update to
weight ratio. ``GradClipContract`` bounds the pool and
total norm after, retained fraction, direction cosine,
clipped tensors, largest tensor norm and element after,
and update to weight ratio, can require the direction
to be preserved, names every broken bound, and rejects
an empty contract. Policy choice keeps passing policies
and picks the one whose total norm after is closest to
a declared target, or the earliest candidate when no
target is declared, returning none when nothing passes.
A policy that cannot run on the declaration, such as
value clamping without histograms, reports as not
passing with the reason named instead of raising.

``audit_grad_clip_records`` grades one recorded step
against the declaration and the policy the run claims
it used. It recomputes the coefficient and the norm
after for every tensor and names the shape of each
mistake: a tensor missing, duplicated, or unknown, a
recorded norm before that does not match the
declaration, a coefficient or norm after that does not
match the policy, a clipped flag that disagrees, an
excluded tensor scaled anyway, a norm after still above
the cap the policy promises, a coefficient above one
that scaled the gradient up, a largest element after
that does not match or sits above the clamp, and
claimed totals or a claimed direction cosine that do
not match the records they summarise. A norm after left
unrecorded reads ``unknown`` rather than passing by
vacuity, as does a step with no records at all.

Model limits, stated plainly:

- This grades declared norms, not gradients. It cannot
  say whether a cap suits the model, the batch, or the
  loss scale, and retained fraction and direction
  cosine are accounting quantities, not quality
  predictions. Whether clipping helps a given run is a
  training question this module does not answer.
- One cap set covers the whole declaration. Per layer
  caps, gradient centralisation, noise added for
  privacy, and clipping inside a sharded optimizer step
  are out of scope. The global coefficient uses the
  declared epsilon in the denominator, so a run that
  divides without it reads as a small coefficient
  mismatch only when the audit tolerance is tighter
  than the epsilon effect.
- Value clamping is exact only over a declared
  histogram. A histogram that matches the norm, count,
  and maximum can still misstate the distribution
  between buckets, and the audit cannot catch a run
  that clamped different elements than it recorded.
- The audit checks recorded norms, coefficients, and
  flags against the declared policy. A run that clipped
  the right norms from the wrong gradients, or clipped
  before unscaling and recorded the unscaled figures,
  cannot be caught from these records.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

GRAD_CLIP_POLICIES = (
    "no_clip",
    "global_norm",
    "per_tensor_norm",
    "value",
    "adaptive",
)
GRAD_CLIP_FINDING_KINDS = (
    "clipped_flag_mismatch",
    "coefficient_mismatch",
    "cosine_mismatch",
    "duplicate_tensor",
    "excluded_tensor_clipped",
    "invalid_record",
    "max_abs_above_clamp",
    "max_abs_mismatch",
    "missing_tensor",
    "norm_above_cap",
    "norm_after_mismatch",
    "norm_before_mismatch",
    "scaled_up",
    "total_mismatch",
    "unknown_tensor",
)
_MAX_TENSORS = 100_000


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


def _check_int(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


@dataclass(frozen=True)
class GradTensor:
    """One declared tensor and its gradient summary.

    ``abs_histogram`` is a tuple of ``(abs_value, count)``
    pairs over gradient elements. When present it must
    agree with ``numel``, ``grad_norm``, and ``max_abs``
    so value clamping over it is exact accounting rather
    than a second, conflicting declaration.
    """

    name: str
    numel: int
    grad_norm: float
    max_abs: float
    weight_norm: float = 0.0
    excluded: bool = False
    abs_histogram: tuple | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty string")
        _check_int("numel", self.numel, 1)
        for field in ("grad_norm", "max_abs", "weight_norm"):
            object.__setattr__(self, field, _check_number(
                field, getattr(self, field), 0.0))
        if not isinstance(self.excluded, bool):
            raise ValueError("excluded must be a bool")
        if self.max_abs > self.grad_norm * (1.0 + 1e-9) + 1e-12:
            raise ValueError(
                "max_abs cannot exceed grad_norm for "
                f"tensor {self.name}")
        if self.grad_norm > self.max_abs * math.sqrt(
                self.numel) * (1.0 + 1e-9) + 1e-12:
            raise ValueError(
                "grad_norm cannot exceed max_abs times the "
                f"square root of numel for tensor {self.name}")
        if self.abs_histogram is not None:
            histogram = tuple(
                (float(value), count)
                for value, count in self.abs_histogram)
            if not histogram:
                raise ValueError(
                    "abs_histogram must not be empty")
            total_count = 0
            total_square = 0.0
            largest = 0.0
            for value, count in histogram:
                _check_number("abs_histogram value", value, 0.0)
                _check_int("abs_histogram count", count, 1)
                total_count += count
                total_square += count * value * value
                largest = max(largest, value)
            if total_count != self.numel:
                raise ValueError(
                    "abs_histogram counts must sum to numel "
                    f"for tensor {self.name}")
            implied = math.sqrt(total_square)
            if not math.isclose(
                    implied, self.grad_norm,
                    rel_tol=1e-6, abs_tol=1e-9):
                raise ValueError(
                    "abs_histogram norm must match grad_norm "
                    f"for tensor {self.name}")
            if not math.isclose(
                    largest, self.max_abs,
                    rel_tol=1e-6, abs_tol=1e-9):
                raise ValueError(
                    "abs_histogram largest value must match "
                    f"max_abs for tensor {self.name}")
            object.__setattr__(
                self, "abs_histogram", histogram)


@dataclass(frozen=True)
class GradClipRequest:
    """One declared clipping problem.

    ``max_norm`` caps the global pool norm under
    ``global_norm`` and each tensor under
    ``per_tensor_norm``. ``clip_value`` is the element
    clamp under ``value``. ``agc_lambda`` and
    ``agc_weight_floor`` set the adaptive cap.
    ``learning_rate`` only scales the reported update
    quantities; it changes no coefficient.
    """

    tensors: tuple
    max_norm: float = 1.0
    clip_value: float = 0.1
    agc_lambda: float = 0.01
    agc_weight_floor: float = 1e-3
    coeff_eps: float = 1e-6
    learning_rate: float | None = None

    def __post_init__(self):
        tensors = tuple(self.tensors)
        if not tensors:
            raise ValueError("tensors must not be empty")
        if len(tensors) > _MAX_TENSORS:
            raise ValueError(
                f"tensors must not exceed {_MAX_TENSORS}")
        for tensor in tensors:
            if not isinstance(tensor, GradTensor):
                raise ValueError(
                    "tensors must be GradTensor records")
        names = [tensor.name for tensor in tensors]
        if len(set(names)) != len(names):
            raise ValueError("tensor names must be unique")
        object.__setattr__(self, "tensors", tensors)
        for field in ("max_norm", "clip_value", "agc_lambda"):
            object.__setattr__(self, field, _check_number(
                field, getattr(self, field), 0.0, strict=True))
        for field in ("agc_weight_floor", "coeff_eps"):
            object.__setattr__(self, field, _check_number(
                field, getattr(self, field), 0.0))
        if self.learning_rate is not None:
            object.__setattr__(
                self, "learning_rate", _check_number(
                    "learning_rate", self.learning_rate,
                    0.0, strict=True))

    @property
    def pool_tensors(self):
        return tuple(
            t for t in self.tensors if not t.excluded)

    @property
    def total_norm_before(self) -> float:
        return math.sqrt(sum(
            t.grad_norm ** 2 for t in self.tensors))

    @property
    def pool_norm_before(self) -> float:
        return math.sqrt(sum(
            t.grad_norm ** 2 for t in self.pool_tensors))


@dataclass(frozen=True)
class PlannedTensorClip:
    name: str
    excluded: bool
    coefficient: float
    norm_before: float
    norm_after: float
    max_abs_after: float
    clipped: bool
    elements_clipped: int


@dataclass(frozen=True)
class GradClipPlan:
    policy: str
    tensors: int
    pool_tensors: int
    clipped_tensors: int
    elements_clipped: int
    total_norm_before: float
    total_norm_after: float
    pool_norm_before: float
    pool_norm_after: float
    retained_fraction: float
    direction_cosine: float
    coefficient_min: float
    coefficient_max: float
    max_tensor_norm_after: float
    max_abs_after: float
    excluded_norm_fraction: float
    update_norm_after: float | None
    max_update_to_weight_ratio: float | None
    per_tensor: tuple


@dataclass(frozen=True)
class GradClipContract:
    max_total_norm_after: float | None = None
    max_pool_norm_after: float | None = None
    min_retained_fraction: float | None = None
    min_direction_cosine: float | None = None
    max_clipped_tensors: int | None = None
    max_tensor_norm_after: float | None = None
    max_abs_after: float | None = None
    max_update_to_weight_ratio: float | None = None
    target_total_norm_after: float | None = None
    require_direction_preserved: bool = False

    def __post_init__(self):
        if not isinstance(
                self.require_direction_preserved, bool):
            raise ValueError(
                "require_direction_preserved must be a bool")
        bounded = (
            self.require_direction_preserved
            or any(
                getattr(self, name) is not None
                for name in (
                    "max_total_norm_after",
                    "max_pool_norm_after",
                    "min_retained_fraction",
                    "min_direction_cosine",
                    "max_clipped_tensors",
                    "max_tensor_norm_after",
                    "max_abs_after",
                    "max_update_to_weight_ratio",
                )))
        if not bounded:
            raise ValueError(
                "contract must bound at least one quantity")
        for name in ("min_retained_fraction",
                     "min_direction_cosine"):
            if getattr(self, name) is not None:
                value = _check_number(
                    name, getattr(self, name), 0.0)
                if value > 1.0:
                    raise ValueError(
                        f"{name} must be at most 1")
                object.__setattr__(self, name, value)
        for name in (
                "max_total_norm_after", "max_pool_norm_after",
                "max_tensor_norm_after", "max_abs_after",
                "max_update_to_weight_ratio",
                "target_total_norm_after"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, _check_number(
                    name, getattr(self, name), 0.0))
        if self.max_clipped_tensors is not None:
            _check_int(
                "max_clipped_tensors",
                self.max_clipped_tensors, 0)


@dataclass(frozen=True)
class GradClipReport:
    plan: GradClipPlan | None
    policy: str
    passes: bool
    violations: tuple


@dataclass(frozen=True)
class GradClipPolicyChoice:
    chosen: str | None
    reports: tuple


def _tensor_outcome(request, policy, tensor, global_coeff):
    """Coefficient, norm after, max after, clipped count.

    Returns None when the policy cannot run exactly on
    this tensor, which only value clamping without a
    histogram can cause.
    """
    if tensor.excluded or policy == "no_clip":
        return 1.0, tensor.grad_norm, tensor.max_abs, 0, 0.0
    if policy == "global_norm":
        coeff = global_coeff
    elif policy == "per_tensor_norm":
        coeff = min(
            1.0,
            request.max_norm
            / (tensor.grad_norm + request.coeff_eps))
    elif policy == "adaptive":
        cap = request.agc_lambda * max(
            tensor.weight_norm, request.agc_weight_floor)
        coeff = min(
            1.0,
            cap / (tensor.grad_norm + request.coeff_eps))
    elif policy == "value":
        if tensor.abs_histogram is None:
            return None
        clamp = request.clip_value
        square_after = 0.0
        dot = 0.0
        clipped = 0
        for value, count in tensor.abs_histogram:
            kept = min(value, clamp)
            square_after += count * kept * kept
            dot += count * value * kept
            if value > clamp:
                clipped += count
        norm_after = math.sqrt(square_after)
        coeff = (
            norm_after / tensor.grad_norm
            if tensor.grad_norm > 0.0 else 1.0)
        return (
            coeff, norm_after, min(tensor.max_abs, clamp),
            clipped, dot)
    else:
        raise ValueError(f"unknown policy {policy}")
    norm_after = coeff * tensor.grad_norm
    return (
        coeff, norm_after, coeff * tensor.max_abs, 0,
        coeff * tensor.grad_norm ** 2)


class GradClipPlanner:
    def __init__(self, request):
        if not isinstance(request, GradClipRequest):
            raise ValueError(
                "request must be a GradClipRequest")
        self.request = request

    def plan(self, policy):
        if policy not in GRAD_CLIP_POLICIES:
            raise ValueError(f"unknown policy {policy}")
        request = self.request
        pool_before = request.pool_norm_before
        global_coeff = min(
            1.0,
            request.max_norm
            / (pool_before + request.coeff_eps))
        rows = []
        dot = 0.0
        for tensor in request.tensors:
            outcome = _tensor_outcome(
                request, policy, tensor, global_coeff)
            if outcome is None:
                raise ValueError(
                    "value policy needs an abs_histogram on "
                    f"every included tensor, {tensor.name} "
                    "has none")
            coeff, norm_after, max_after, clipped, part = (
                outcome)
            if tensor.excluded or policy == "no_clip":
                part = tensor.grad_norm ** 2
            dot += part
            rows.append(PlannedTensorClip(
                name=tensor.name,
                excluded=tensor.excluded,
                coefficient=coeff,
                norm_before=tensor.grad_norm,
                norm_after=norm_after,
                max_abs_after=max_after,
                clipped=norm_after < tensor.grad_norm
                and not math.isclose(
                    norm_after, tensor.grad_norm,
                    rel_tol=1e-12, abs_tol=1e-15),
                elements_clipped=clipped,
            ))
        total_before = request.total_norm_before
        total_after = math.sqrt(sum(
            row.norm_after ** 2 for row in rows))
        pool_after = math.sqrt(sum(
            row.norm_after ** 2 for row in rows
            if not row.excluded))
        excluded_square = sum(
            t.grad_norm ** 2 for t in request.tensors
            if t.excluded)
        coeffs = [row.coefficient for row in rows]
        ratio = None
        if request.learning_rate is not None:
            ratios = [
                request.learning_rate * row.norm_after
                / tensor.weight_norm
                for row, tensor in zip(rows, request.tensors)
                if tensor.weight_norm > 0.0]
            ratio = max(ratios) if ratios else None
        return GradClipPlan(
            policy=policy,
            tensors=len(rows),
            pool_tensors=len(request.pool_tensors),
            clipped_tensors=sum(
                1 for row in rows if row.clipped),
            elements_clipped=sum(
                row.elements_clipped for row in rows),
            total_norm_before=total_before,
            total_norm_after=total_after,
            pool_norm_before=pool_before,
            pool_norm_after=pool_after,
            retained_fraction=(
                total_after / total_before
                if total_before > 0.0 else 1.0),
            direction_cosine=(
                min(1.0, dot / (total_before * total_after))
                if total_before > 0.0 and total_after > 0.0
                else 1.0),
            coefficient_min=min(coeffs),
            coefficient_max=max(coeffs),
            max_tensor_norm_after=max(
                row.norm_after for row in rows),
            max_abs_after=max(
                row.max_abs_after for row in rows),
            excluded_norm_fraction=(
                math.sqrt(excluded_square) / total_before
                if total_before > 0.0 else 0.0),
            update_norm_after=(
                request.learning_rate * total_after
                if request.learning_rate is not None
                else None),
            max_update_to_weight_ratio=ratio,
            per_tensor=tuple(rows),
        )

    def check(self, policy, contract):
        if not isinstance(contract, GradClipContract):
            raise ValueError(
                "contract must be a GradClipContract")
        try:
            plan = self.plan(policy)
        except ValueError as error:
            return GradClipReport(
                None, policy, False, (str(error),))
        violations = []

        def bound(name, actual, limit, kind):
            if limit is None:
                return
            if kind == "max" and actual > limit:
                violations.append(
                    f"{name} {actual:.6g} exceeds {limit:.6g}")
            if kind == "min" and actual < limit:
                violations.append(
                    f"{name} {actual:.6g} below {limit:.6g}")

        bound("total_norm_after", plan.total_norm_after,
              contract.max_total_norm_after, "max")
        bound("pool_norm_after", plan.pool_norm_after,
              contract.max_pool_norm_after, "max")
        bound("retained_fraction", plan.retained_fraction,
              contract.min_retained_fraction, "min")
        bound("direction_cosine", plan.direction_cosine,
              contract.min_direction_cosine, "min")
        bound("clipped_tensors", plan.clipped_tensors,
              contract.max_clipped_tensors, "max")
        bound("max_tensor_norm_after",
              plan.max_tensor_norm_after,
              contract.max_tensor_norm_after, "max")
        bound("max_abs_after", plan.max_abs_after,
              contract.max_abs_after, "max")
        if contract.max_update_to_weight_ratio is not None:
            if plan.max_update_to_weight_ratio is None:
                violations.append(
                    "max_update_to_weight_ratio cannot be "
                    "checked without a learning rate and a "
                    "positive weight norm")
            else:
                bound(
                    "max_update_to_weight_ratio",
                    plan.max_update_to_weight_ratio,
                    contract.max_update_to_weight_ratio, "max")
        if contract.require_direction_preserved and (
                plan.direction_cosine < 1.0 - 1e-12):
            violations.append(
                "direction_cosine "
                f"{plan.direction_cosine:.6g} is not "
                "preserved")
        return GradClipReport(
            plan, policy, not violations, tuple(violations))

    def compare(self, contract, policies=None):
        candidates = (
            tuple(policies) if policies is not None
            else GRAD_CLIP_POLICIES)
        if not candidates:
            raise ValueError("policies must not be empty")
        reports = tuple(
            self.check(policy, contract)
            for policy in candidates)
        passing = [r for r in reports if r.passes]
        if not passing:
            return GradClipPolicyChoice(None, reports)
        if contract.target_total_norm_after is None:
            return GradClipPolicyChoice(
                passing[0].policy, reports)
        target = contract.target_total_norm_after
        best = min(
            passing,
            key=lambda r: abs(
                r.plan.total_norm_after - target))
        return GradClipPolicyChoice(best.policy, reports)


@dataclass(frozen=True)
class GradClipTensorRecord:
    name: str
    norm_before: float | None = None
    norm_after: float | None = None
    coefficient: float | None = None
    max_abs_after: float | None = None
    clipped: bool | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty string")
        for field in ("norm_before", "norm_after",
                      "coefficient", "max_abs_after"):
            value = getattr(self, field)
            if value is not None:
                object.__setattr__(self, field, _check_number(
                    field, value, 0.0))
        if self.clipped is not None and not isinstance(
                self.clipped, bool):
            raise ValueError("clipped must be a bool or None")


@dataclass(frozen=True)
class GradClipStepRecord:
    policy: str
    tensors: tuple
    claimed_total_norm_before: float | None = None
    claimed_total_norm_after: float | None = None
    claimed_direction_cosine: float | None = None

    def __post_init__(self):
        if self.policy not in GRAD_CLIP_POLICIES:
            raise ValueError(f"unknown policy {self.policy}")
        tensors = tuple(self.tensors)
        for record in tensors:
            if not isinstance(record, GradClipTensorRecord):
                raise ValueError(
                    "tensors must be GradClipTensorRecord "
                    "records")
        object.__setattr__(self, "tensors", tensors)
        for field in ("claimed_total_norm_before",
                      "claimed_total_norm_after"):
            value = getattr(self, field)
            if value is not None:
                object.__setattr__(self, field, _check_number(
                    field, value, 0.0))
        if self.claimed_direction_cosine is not None:
            value = _check_number(
                "claimed_direction_cosine",
                self.claimed_direction_cosine, -1.0)
            if value > 1.0:
                raise ValueError(
                    "claimed_direction_cosine must be at "
                    "most 1")
            object.__setattr__(
                self, "claimed_direction_cosine", value)


@dataclass(frozen=True)
class GradClipFinding:
    kind: str
    tensor: str | None
    detail: str


@dataclass(frozen=True)
class GradClipAudit:
    verdict: str
    findings: tuple


def audit_grad_clip_records(
        request, record, rel_tol=1e-6, abs_tol=1e-9):
    """Grade one recorded clipping step.

    ``verdict`` is ``pass``, ``fail``, or ``unknown``.
    Unknown means the records do not carry enough to
    grade, never that a fault was found and forgiven.
    """
    if not isinstance(request, GradClipRequest):
        raise ValueError("request must be a GradClipRequest")
    if not isinstance(record, GradClipStepRecord):
        raise ValueError("record must be a GradClipStepRecord")
    findings = []
    unknown = False

    def add(kind, tensor, detail):
        findings.append(GradClipFinding(kind, tensor, detail))

    def close(actual, expected):
        return math.isclose(
            actual, expected, rel_tol=rel_tol, abs_tol=abs_tol)

    if not record.tensors:
        return GradClipAudit("unknown", ())
    planner = GradClipPlanner(request)
    try:
        plan = planner.plan(record.policy)
    except ValueError:
        return GradClipAudit("unknown", (GradClipFinding(
            "invalid_record", None,
            "policy cannot be replayed on the declaration, "
            "value clamping needs histograms"),))
    expected = {row.name: row for row in plan.per_tensor}
    declared = {t.name: t for t in request.tensors}
    seen = {}
    for entry in record.tensors:
        if entry.name in seen:
            add("duplicate_tensor", entry.name,
                "tensor recorded more than once")
            continue
        seen[entry.name] = entry
        if entry.name not in declared:
            add("unknown_tensor", entry.name,
                "tensor is not in the declaration")
    for name in declared:
        if name not in seen:
            add("missing_tensor", name,
                "declared tensor has no record")
    recorded_after_square = 0.0
    recorded_after_complete = bool(seen) and all(
        name in seen and seen[name].norm_after is not None
        for name in declared)
    for name, entry in seen.items():
        if name not in declared:
            continue
        tensor = declared[name]
        row = expected[name]
        if entry.norm_before is not None and not close(
                entry.norm_before, tensor.grad_norm):
            add("norm_before_mismatch", name,
                f"recorded norm before {entry.norm_before:.6g} "
                f"does not match declared "
                f"{tensor.grad_norm:.6g}")
        if entry.coefficient is not None:
            if entry.coefficient > 1.0 and not close(
                    entry.coefficient, 1.0):
                add("scaled_up", name,
                    f"coefficient {entry.coefficient:.6g} "
                    "scales the gradient up")
            elif not close(entry.coefficient, row.coefficient):
                add("coefficient_mismatch", name,
                    f"recorded coefficient "
                    f"{entry.coefficient:.6g} does not match "
                    f"policy coefficient {row.coefficient:.6g}")
        if entry.norm_after is None:
            unknown = True
        else:
            recorded_after_square += entry.norm_after ** 2
            if entry.norm_after > tensor.grad_norm and (
                    not close(
                        entry.norm_after, tensor.grad_norm)):
                add("scaled_up", name,
                    f"norm after {entry.norm_after:.6g} "
                    f"exceeds norm before "
                    f"{tensor.grad_norm:.6g}")
            elif not close(entry.norm_after, row.norm_after):
                if tensor.excluded:
                    add("excluded_tensor_clipped", name,
                        "excluded tensor was scaled from "
                        f"{tensor.grad_norm:.6g} to "
                        f"{entry.norm_after:.6g}")
                else:
                    add("norm_after_mismatch", name,
                        f"recorded norm after "
                        f"{entry.norm_after:.6g} does not "
                        f"match policy norm after "
                        f"{row.norm_after:.6g}")
            cap = None
            if not tensor.excluded:
                if record.policy == "per_tensor_norm":
                    cap = request.max_norm
                elif record.policy == "adaptive":
                    cap = request.agc_lambda * max(
                        tensor.weight_norm,
                        request.agc_weight_floor)
            if cap is not None and entry.norm_after > cap and (
                    not close(entry.norm_after, cap)):
                add("norm_above_cap", name,
                    f"norm after {entry.norm_after:.6g} is "
                    f"above the policy cap {cap:.6g}")
        if entry.clipped is not None and (
                entry.clipped != row.clipped):
            add("clipped_flag_mismatch", name,
                f"recorded clipped {entry.clipped} does not "
                f"match policy clipped {row.clipped}")
        if entry.max_abs_after is not None:
            if record.policy == "value" and (
                    not tensor.excluded
                    and entry.max_abs_after
                    > request.clip_value
                    and not close(
                        entry.max_abs_after,
                        request.clip_value)):
                add("max_abs_above_clamp", name,
                    f"largest element after "
                    f"{entry.max_abs_after:.6g} is above the "
                    f"clamp {request.clip_value:.6g}")
            elif not close(
                    entry.max_abs_after, row.max_abs_after):
                add("max_abs_mismatch", name,
                    f"recorded largest element after "
                    f"{entry.max_abs_after:.6g} does not "
                    f"match policy value "
                    f"{row.max_abs_after:.6g}")

    if record.policy == "global_norm" and (
            recorded_after_complete):
        pool_after = math.sqrt(sum(
            seen[name].norm_after ** 2
            for name in declared if not declared[name].excluded))
        if pool_after > request.max_norm and not close(
                pool_after, request.max_norm):
            add("norm_above_cap", None,
                f"pool norm after {pool_after:.6g} is above "
                f"the global cap {request.max_norm:.6g}")

    if record.claimed_total_norm_before is not None and (
            not close(
                record.claimed_total_norm_before,
                plan.total_norm_before)):
        add("total_mismatch", None,
            f"claimed total norm before "
            f"{record.claimed_total_norm_before:.6g} does not "
            f"match declared {plan.total_norm_before:.6g}")
    if record.claimed_total_norm_after is not None:
        if recorded_after_complete:
            recorded_total = math.sqrt(recorded_after_square)
            if not close(
                    record.claimed_total_norm_after,
                    recorded_total):
                add("total_mismatch", None,
                    f"claimed total norm after "
                    f"{record.claimed_total_norm_after:.6g} "
                    f"does not match recorded tensors "
                    f"{recorded_total:.6g}")
        elif not close(
                record.claimed_total_norm_after,
                plan.total_norm_after):
            add("total_mismatch", None,
                f"claimed total norm after "
                f"{record.claimed_total_norm_after:.6g} does "
                f"not match policy total "
                f"{plan.total_norm_after:.6g}")
    if record.claimed_direction_cosine is not None and (
            not close(
                record.claimed_direction_cosine,
                plan.direction_cosine)):
        add("cosine_mismatch", None,
            f"claimed direction cosine "
            f"{record.claimed_direction_cosine:.6g} does not "
            f"match policy cosine {plan.direction_cosine:.6g}")

    if findings:
        verdict = "fail"
    elif unknown or not recorded_after_complete:
        verdict = "unknown"
    else:
        verdict = "pass"
    return GradClipAudit(verdict, tuple(findings))
