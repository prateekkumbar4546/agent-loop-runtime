"""Gradient accumulation and loss scale contracts.

Gradient accumulation splits one optimizer step into
microbatches, and the split is where two quiet errors
live. The first is weighting. A microbatch loss is usually
a mean over its supervised tokens, so dividing every
microbatch gradient by the accumulation step count gives a
token in a short microbatch more weight than a token in a
long one. With packed sequences, variable lengths, or a
short final microbatch, the optimizer then follows a
gradient that no declared objective produced. Dividing by
a nominal token count instead fixes the per token weight
only when the actual token count matches the nominal one;
when it does not, the total weight drifts away from one
and the effective learning rate drifts with it.

The second error is the loss scale state machine used
with half precision training. A dynamic scaler multiplies
the loss by a scale, skips the optimizer step when the
scaled gradients overflow, halves the scale after an
overflow, and grows it after a run of clean steps. A step
applied on overflow writes non finite updates into the
weights, a clean step skipped for no stated reason wastes
data, and a scale that does not follow the declared
growth and backoff rules means the recorded run is not
the run the config describes.

This module makes those rules executable on declared
records. It is accounting and audit, not training: no
model, no tensors, and no GPU. The caller declares one
accumulation group as microbatches with supervised token
counts, sample counts, and mean loss per token, a nominal
token count per microbatch, a scaler config, and the
overflow flag of each declared optimizer step. Four
weighting policies replay the same group:

- ``equal_microbatch``: every microbatch weighs
  ``1 / microbatches``, the divide by accumulation steps
  rule.
- ``token_weighted``: weight is the microbatch share of
  supervised tokens, exact for a token mean objective.
- ``sample_weighted``: weight is the microbatch share of
  samples, exact for a sample mean objective.
- ``nominal_token``: weight is tokens over microbatches
  times the nominal token count, the fixed divisor rule.

Plans report the weights, total weight, per token weight
distortion as the ratio of the largest to the smallest
effective per token weight, the weighted loss against the
token weighted loss, a gradient norm upper bound when
every microbatch declares a norm, and the scaler outcome
over the declared overflow flags: applied and skipped
steps, the scale before and after each step, and the
final scale. ``GradAccumContract`` bounds distortion,
absolute loss bias, total weight deviation from one, and
skipped step fraction, names every bound that broke, and
rejects an empty contract. Policy choice keeps passing
policies and picks the lowest distortion, then the lowest
loss bias, then the earlier candidate, returning no
policy when none pass.

``audit_grad_steps`` grades recorded optimizer steps
against the declared steps and the scaler rules. Every
declared step must have exactly one record with the
declared microbatch count, token total, and overflow
flag, a step may apply only when its gradients did not
overflow, the recorded scale before and after must match
the state machine, the recorded total weight must match
the stated weighting policy, and scales must stay inside
the declared bounds. Findings are structured with kind,
step, and detail. The verdict is ``pass``, ``fail``, or
``unknown``: fewer records than a caller stated minimum
is thin evidence and reads ``unknown`` rather than
passing by vacuity, unless a finding already failed it.

Model limits, stated plainly:

- This grades declared microbatch summaries, not real
  gradients. A microbatch the caller never declared
  cannot be caught, and the weighted loss is exact only
  for the declared mean losses.
- Token weighting is the right target only for a token
  mean objective. A sample mean or sequence mean
  objective wants a different weighting, which is why
  the policies are compared rather than one being
  declared correct.
- The scaler model is the common growth and backoff
  state machine over declared overflow flags. It does
  not model gradient clipping, unscaling order,
  optimizer state, or how overflow is detected.
- One accumulation group at a time, with no data
  parallel gradient averaging across ranks and no
  partial group carry into the next step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

GRAD_ACCUM_POLICIES = (
    "equal_microbatch",
    "token_weighted",
    "sample_weighted",
    "nominal_token",
)
GRAD_FINDING_KINDS = (
    "applied_on_overflow",
    "duplicate_step",
    "missing_step",
    "overflow_mismatch",
    "scale_out_of_bounds",
    "skipped_without_overflow",
    "unknown_step",
    "wrong_microbatch_count",
    "wrong_scale_after",
    "wrong_scale_before",
    "wrong_token_total",
    "wrong_weight_total",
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
class Microbatch:
    tokens: int
    samples: int
    mean_loss: float
    grad_norm: object = None

    def __post_init__(self):
        _check_int("tokens", self.tokens, 1)
        _check_int("samples", self.samples, 1)
        _check_number("mean_loss", self.mean_loss, 0.0)
        if self.grad_norm is not None:
            _check_number("grad_norm", self.grad_norm, 0.0)


@dataclass(frozen=True)
class LossScalerConfig:
    initial_scale: float = 65536.0
    growth_factor: float = 2.0
    backoff_factor: float = 0.5
    growth_interval: int = 2000
    min_scale: float = 1.0
    max_scale: object = None

    def __post_init__(self):
        _check_number("initial_scale", self.initial_scale,
                      0.0, exclusive=True)
        _check_number("growth_factor", self.growth_factor,
                      1.0, exclusive=True)
        _check_number("backoff_factor", self.backoff_factor,
                      0.0, exclusive=True)
        if self.backoff_factor >= 1.0:
            raise ValueError("backoff_factor must be below 1")
        _check_int("growth_interval", self.growth_interval, 1)
        _check_number("min_scale", self.min_scale, 0.0,
                      exclusive=True)
        if self.max_scale is not None:
            _check_number("max_scale", self.max_scale, 0.0,
                          exclusive=True)
            if self.max_scale < self.min_scale:
                raise ValueError(
                    "max_scale must be at least min_scale")
        if self.initial_scale < self.min_scale:
            raise ValueError(
                "initial_scale below min_scale")
        if (self.max_scale is not None
                and self.initial_scale > self.max_scale):
            raise ValueError(
                "initial_scale above max_scale")


@dataclass(frozen=True)
class DeclaredStep:
    microbatches: int
    tokens: int
    overflow: bool

    def __post_init__(self):
        _check_int("microbatches", self.microbatches, 1)
        _check_int("tokens", self.tokens, 1)
        if not isinstance(self.overflow, bool):
            raise ValueError("overflow must be a bool")


@dataclass(frozen=True)
class GradAccumRequest:
    microbatches: tuple
    nominal_tokens: int
    scaler: LossScalerConfig = LossScalerConfig()
    overflow_flags: tuple = ()

    def __post_init__(self):
        microbatches = tuple(self.microbatches)
        if not microbatches:
            raise ValueError("microbatches must not be empty")
        for microbatch in microbatches:
            if not isinstance(microbatch, Microbatch):
                raise ValueError(
                    "microbatches must be Microbatch")
        object.__setattr__(self, "microbatches", microbatches)
        _check_int("nominal_tokens", self.nominal_tokens, 1)
        if not isinstance(self.scaler, LossScalerConfig):
            raise ValueError(
                "scaler must be a LossScalerConfig")
        flags = tuple(self.overflow_flags)
        for flag in flags:
            if not isinstance(flag, bool):
                raise ValueError(
                    "overflow_flags must be bools")
        object.__setattr__(self, "overflow_flags", flags)

    @property
    def total_tokens(self) -> int:
        return sum(m.tokens for m in self.microbatches)

    @property
    def total_samples(self) -> int:
        return sum(m.samples for m in self.microbatches)

    @property
    def token_weighted_loss(self) -> float:
        return sum(m.tokens * m.mean_loss
                   for m in self.microbatches) \
            / self.total_tokens


@dataclass(frozen=True)
class ScalerStep:
    step: int
    overflow: bool
    applied: bool
    scale_before: float
    scale_after: float


def simulate_scaler(config, overflow_flags) -> tuple:
    """Replay the growth and backoff state machine."""
    if not isinstance(config, LossScalerConfig):
        raise ValueError("config must be a LossScalerConfig")
    steps = []
    scale = float(config.initial_scale)
    clean_run = 0
    for index, overflow in enumerate(overflow_flags):
        if not isinstance(overflow, bool):
            raise ValueError("overflow flags must be bools")
        before = scale
        if overflow:
            scale = max(config.min_scale,
                        scale * config.backoff_factor)
            clean_run = 0
            applied = False
        else:
            applied = True
            clean_run += 1
            if clean_run >= config.growth_interval:
                scale = scale * config.growth_factor
                if config.max_scale is not None:
                    scale = min(config.max_scale, scale)
                clean_run = 0
        steps.append(ScalerStep(
            step=index, overflow=overflow, applied=applied,
            scale_before=before, scale_after=scale))
    return tuple(steps)


@dataclass(frozen=True)
class GradAccumPlan:
    policy: str
    weights: tuple
    total_weight: float
    total_weight_deviation: float
    token_weight_distortion: float
    weighted_loss: float
    token_weighted_loss: float
    loss_bias: float
    grad_norm_upper_bound: object
    scaler_steps: tuple
    applied_steps: int
    skipped_steps: int
    skipped_fraction: float
    final_scale: float


class GradAccumPlanner:
    def __init__(self, request: GradAccumRequest):
        if not isinstance(request, GradAccumRequest):
            raise ValueError(
                "request must be a GradAccumRequest")
        self.request = request

    def _weights(self, policy) -> tuple:
        req = self.request
        count = len(req.microbatches)
        if policy == "equal_microbatch":
            return tuple(1.0 / count for _ in req.microbatches)
        if policy == "token_weighted":
            return tuple(m.tokens / req.total_tokens
                         for m in req.microbatches)
        if policy == "sample_weighted":
            return tuple(m.samples / req.total_samples
                         for m in req.microbatches)
        divisor = count * req.nominal_tokens
        return tuple(m.tokens / divisor
                     for m in req.microbatches)

    def plan(self, policy: str) -> GradAccumPlan:
        if policy not in GRAD_ACCUM_POLICIES:
            raise ValueError(f"unknown policy {policy!r}")
        req = self.request
        weights = self._weights(policy)
        per_token = [w / m.tokens for w, m in
                     zip(weights, req.microbatches)]
        weighted_loss = sum(
            w * m.mean_loss
            for w, m in zip(weights, req.microbatches))
        truth = req.token_weighted_loss
        if all(m.grad_norm is not None
               for m in req.microbatches):
            norm_bound = sum(
                w * m.grad_norm
                for w, m in zip(weights, req.microbatches))
        else:
            norm_bound = None
        scaler_steps = simulate_scaler(
            req.scaler, req.overflow_flags)
        applied = sum(1 for s in scaler_steps if s.applied)
        skipped = len(scaler_steps) - applied
        return GradAccumPlan(
            policy=policy,
            weights=weights,
            total_weight=sum(weights),
            total_weight_deviation=abs(sum(weights) - 1.0),
            token_weight_distortion=(
                max(per_token) / min(per_token)),
            weighted_loss=weighted_loss,
            token_weighted_loss=truth,
            loss_bias=abs(weighted_loss - truth),
            grad_norm_upper_bound=norm_bound,
            scaler_steps=scaler_steps,
            applied_steps=applied,
            skipped_steps=skipped,
            skipped_fraction=(
                skipped / len(scaler_steps)
                if scaler_steps else 0.0),
            final_scale=(
                scaler_steps[-1].scale_after
                if scaler_steps
                else float(req.scaler.initial_scale)),
        )

    def compare(self, contract):
        reports = tuple(
            contract.evaluate(self.plan(policy))
            for policy in GRAD_ACCUM_POLICIES)
        passing = [r for r in reports if r.passes]
        chosen = None
        if passing:
            chosen = min(
                passing,
                key=lambda r: (
                    r.plan.token_weight_distortion,
                    r.plan.loss_bias,
                    GRAD_ACCUM_POLICIES.index(
                        r.plan.policy))).plan.policy
        return GradAccumPolicyChoice(
            chosen=chosen, reports=reports)


@dataclass(frozen=True)
class GradAccumContract:
    max_token_weight_distortion: object = None
    max_loss_bias: object = None
    max_total_weight_deviation: object = None
    max_skipped_fraction: object = None

    def __post_init__(self):
        if self.max_token_weight_distortion is not None:
            _check_number("max_token_weight_distortion",
                          self.max_token_weight_distortion,
                          1.0)
        for name in ("max_loss_bias",
                     "max_total_weight_deviation"):
            value = getattr(self, name)
            if value is not None:
                _check_number(name, value, 0.0)
        if self.max_skipped_fraction is not None:
            _check_number("max_skipped_fraction",
                          self.max_skipped_fraction, 0.0)
            if self.max_skipped_fraction > 1.0:
                raise ValueError(
                    "max_skipped_fraction must be at most 1")
        if all(v is None for v in (
                self.max_token_weight_distortion,
                self.max_loss_bias,
                self.max_total_weight_deviation,
                self.max_skipped_fraction)):
            raise ValueError("contract must bound something")

    def evaluate(self, plan) -> "GradAccumReport":
        violations = []
        checks = (
            ("token_weight_distortion",
             plan.token_weight_distortion,
             self.max_token_weight_distortion),
            ("loss_bias", plan.loss_bias,
             self.max_loss_bias),
            ("total_weight_deviation",
             plan.total_weight_deviation,
             self.max_total_weight_deviation),
            ("skipped_fraction", plan.skipped_fraction,
             self.max_skipped_fraction),
        )
        for name, value, bound in checks:
            if bound is not None and value > bound + _EPS:
                violations.append(
                    f"{name} {value} exceeds {bound}")
        return GradAccumReport(
            plan=plan, passes=not violations,
            violations=tuple(violations))


@dataclass(frozen=True)
class GradAccumReport:
    plan: GradAccumPlan
    passes: bool
    violations: tuple


@dataclass(frozen=True)
class GradAccumPolicyChoice:
    chosen: object
    reports: tuple


@dataclass(frozen=True)
class GradStepRecord:
    step: int
    microbatches: int
    tokens: int
    overflow: bool
    applied: bool
    scale_before: float
    scale_after: float
    weight_total: float

    def __post_init__(self):
        _check_int("step", self.step, 0)
        _check_int("microbatches", self.microbatches, 0)
        _check_int("tokens", self.tokens, 0)
        for name in ("overflow", "applied"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")
        for name in ("scale_before", "scale_after",
                     "weight_total"):
            _check_number(name, getattr(self, name), 0.0)


@dataclass(frozen=True)
class GradFinding:
    kind: str
    step: object
    detail: str


@dataclass(frozen=True)
class GradAccumAudit:
    verdict: str
    findings: tuple
    records_seen: int
    applied_steps: int
    skipped_steps: int

    def kinds(self) -> tuple:
        return tuple(f.kind for f in self.findings)


def audit_grad_steps(config, declared_steps, records,
                     expected_weight_total=1.0,
                     min_records=1) -> GradAccumAudit:
    """Grade recorded steps against declared steps.

    ``expected_weight_total`` is the total microbatch
    weight the stated weighting policy should produce for
    each step, 1.0 for the normalized policies.
    """
    _check_int("min_records", min_records, 0)
    _check_number("expected_weight_total",
                  expected_weight_total, 0.0, exclusive=True)
    declared = tuple(declared_steps)
    for step in declared:
        if not isinstance(step, DeclaredStep):
            raise ValueError(
                "declared_steps must be DeclaredStep")
    expected = simulate_scaler(
        config, tuple(s.overflow for s in declared))
    findings = []

    def add(kind, step, detail):
        findings.append(GradFinding(
            kind=kind, step=step, detail=detail))

    seen = {}
    valid = []
    for record in records:
        if not isinstance(record, GradStepRecord):
            raise ValueError(
                "records must be GradStepRecord")
        if record.step >= len(declared):
            add("unknown_step", record.step,
                f"step {record.step} was not declared")
            continue
        if record.step in seen:
            add("duplicate_step", record.step,
                f"second record for step {record.step}")
            continue
        seen[record.step] = record
        valid.append(record)
        want = declared[record.step]
        state = expected[record.step]
        if record.microbatches != want.microbatches:
            add("wrong_microbatch_count", record.step,
                f"recorded {record.microbatches} "
                f"microbatches, declared "
                f"{want.microbatches}")
        if record.tokens != want.tokens:
            add("wrong_token_total", record.step,
                f"recorded {record.tokens} tokens, "
                f"declared {want.tokens}")
        if record.overflow != want.overflow:
            add("overflow_mismatch", record.step,
                f"recorded overflow {record.overflow}, "
                f"declared {want.overflow}")
        if record.applied and want.overflow:
            add("applied_on_overflow", record.step,
                "optimizer step applied although the "
                "scaled gradients overflowed")
        if not record.applied and not want.overflow:
            add("skipped_without_overflow", record.step,
                "clean step skipped with no overflow to "
                "justify it")
        for name, recorded, wanted in (
                ("scale_before", record.scale_before,
                 state.scale_before),
                ("scale_after", record.scale_after,
                 state.scale_after)):
            if recorded < config.min_scale - _EPS or (
                    config.max_scale is not None
                    and recorded > config.max_scale + _EPS):
                add("scale_out_of_bounds", record.step,
                    f"{name} {recorded} outside declared "
                    f"scale bounds")
            elif abs(recorded - wanted) > _EPS * max(
                    1.0, abs(wanted)):
                add(f"wrong_{name}", record.step,
                    f"{name} {recorded}, state machine "
                    f"says {wanted}")
        if abs(record.weight_total
               - expected_weight_total) > 1e-6:
            add("wrong_weight_total", record.step,
                f"total microbatch weight "
                f"{record.weight_total}, policy says "
                f"{expected_weight_total}")
    for index in range(len(declared)):
        if index not in seen:
            add("missing_step", index,
                f"declared step {index} has no record")
    if findings:
        verdict = "fail"
    elif len(valid) < min_records:
        verdict = "unknown"
    else:
        verdict = "pass"
    return GradAccumAudit(
        verdict=verdict,
        findings=tuple(findings),
        records_seen=len(valid),
        applied_steps=sum(1 for r in valid if r.applied),
        skipped_steps=sum(
            1 for r in valid if not r.applied),
    )
