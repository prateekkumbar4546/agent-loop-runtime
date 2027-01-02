"""Learning rate schedule contracts.

A learning rate schedule is a small function with an
outsized blast radius. Warmup, peak, decay shape, and
floor decide how large every update in a run is, and
every common way to get one wrong is silent: training
still runs, loss still moves, and the run that comes
out is simply a different run from the one that was
declared. The failures worth naming are specific.

First, indexing. Schedules are usually written as a
function of a step counter, and whether step zero or
step one is the first optimizer step, whether warmup
divides by the warmup length or one more, and whether
decay progress starts at the end of warmup or at the
start of the run each shift the whole curve. A decay
that measures progress from step one while warmup is
also running spends part of its decay before the peak
is ever reached, so the peak lasts one step and the
final rate is reached early. Second, the floor. A
cosine or linear decay declared to end at ten percent
of peak that actually decays to zero anneals harder
than declared in exactly the phase where the final
weights are being settled, and a final rate that never
reaches the declared floor leaves the run hotter than
planned. Third, the plateau. Warmup stable decay
schedules hold the peak for most of the run so a
checkpoint can branch into a short decay later; a
stable phase that quietly drifts is not a plateau, and
a constant schedule after warmup is a deliberate choice
that a decay shaped contract should reject, not a
default nobody noticed.

This module makes those rules executable on declared
records. It is accounting and audit, not training: no
model, no optimizer, no gradients. The caller declares
total steps, peak and minimum learning rate, warmup
steps and the rate warmup starts from, the decay
fraction a warmup stable decay schedule reserves at
the end, the final fraction an exponential decay aims
at, and optionally tokens per step. Six policies replay
the same declaration:

- ``constant``: warmup, then peak for the rest.
- ``cosine``: warmup, then cosine decay to the floor.
- ``linear``: warmup, then linear decay to the floor.
- ``exponential``: warmup, then geometric decay toward
  the declared final fraction of peak, floored at the
  minimum rate.
- ``inverse_sqrt``: warmup, then peak times the square
  root of warmup steps over the current step, floored
  at the minimum rate. It need not reach the floor.
- ``wsd``: warmup, a stable plateau at peak, then a
  linear decay to the floor over the declared final
  fraction of post warmup steps.

Steps are one indexed optimizer steps, and the rate at
a step is the rate that step trains with. Warmup step
``s`` of ``w`` trains at the start rate plus the gap to
peak times ``s / w``, so the last warmup step trains
at peak exactly. Decay progress at step ``s`` is
``(s - w) / (total - w)``, so the first decay step has
moved one step into the decay and the final step sits
exactly on the floor for cosine, linear, and wsd.
Plans report first, peak attained, minimum attained,
and final rate, the sum of rates over steps and its
fraction of running at peak throughout, mean rate,
steps at peak, the fraction of steps above ninety and
fifty percent of peak, the first post warmup step at
or below half peak, the decay start step where one
exists, sampled rates, and token totals when tokens
per step are declared. Cosine and linear decay have
the same discrete area under this convention, which is
why the contract can bound the fraction of steps spent
above ninety percent of peak separately: the shapes
spend their area at different times.
``LrScheduleContract`` bounds peak, final rate from
both sides, area fraction from both sides, warmup
fraction, steps at peak, and the above ninety percent
fraction from both sides, can require the final rate
to sit on the declared floor, names every broken
bound, and rejects an empty contract. Policy choice
keeps passing policies and picks the one whose area
fraction is closest to a declared target, or the
earliest candidate when no target is declared,
returning none when nothing passes.

``audit_lr_records`` grades recorded per step evidence
against a declared policy: every step records exactly
once when completeness is required, the recorded rate
recomputes from the policy within a caller tolerance,
a claimed phase matches the phase the step is in, and
claimed cumulative tokens match steps times tokens per
step. When a rate is wrong, the audit tests the usual
suspects before reporting a bare mismatch: a rate above
peak, peak reached early in warmup, a rate below the
floor, the neighbouring step rate that an off by one
counter would produce, decay progress measured from
the start of the run instead of the end of warmup, a
decay to zero instead of the declared floor, drift
inside a stable plateau, and a final step that never
reached the floor each get their own finding kind.
Findings are structured with kind, step, and detail.
The verdict is ``pass``, ``fail``, or ``unknown``:
fewer records than a caller stated minimum, or a
partial record set audited without a completeness
requirement, reads ``unknown`` rather than passing by
vacuity, unless a finding already failed it.

Model limits, stated plainly:

- This grades a declared schedule shape, not a training
  run. It cannot say whether the peak, warmup length,
  or decay shape suits the model, the batch size, or
  the data, and area under the curve is an accounting
  quantity, not a quality prediction.
- One schedule for the whole run. Per parameter group
  multipliers, restarts, cyclic schedules, loss spike
  interventions that skip or roll back steps, and
  schedules driven by validation loss are out of scope.
- The step convention is the one stated above. A
  framework that evaluates the schedule at step zero,
  steps the scheduler before the optimizer, or counts
  microbatches instead of optimizer steps produces a
  shifted record set, which the audit names as off by
  one rather than silently accepting.
- Tokens per step is one declared figure. Variable
  sequence packing, padding, and dropped tokens make
  real cumulative tokens differ, so the token check is
  only as honest as that declaration, and it is skipped
  when tokens per step are not declared.
- The audit checks recorded rates against the declared
  policy. A run that recorded the declared rates while
  applying different ones, for example through a
  per group multiplier nobody declared, cannot be
  caught from these records.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

LR_SCHEDULE_POLICIES = (
    "constant",
    "cosine",
    "linear",
    "exponential",
    "inverse_sqrt",
    "wsd",
)
LR_SCHEDULE_PHASES = ("warmup", "stable", "decay")
LR_SCHEDULE_FINDING_KINDS = (
    "decay_without_warmup_offset",
    "duplicate_step",
    "final_not_at_min",
    "lr_above_peak",
    "lr_below_min",
    "missing_step",
    "off_by_one_step",
    "phase_mismatch",
    "stable_phase_drift",
    "tokens_mismatch",
    "unknown_step",
    "warmup_peak_early",
    "wrong_lr",
    "zero_floor_instead_of_min",
)
_MAX_TOTAL_STEPS = 2_000_000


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


def _check_fraction(name, value):
    value = _check_number(name, value, 0.0)
    if value > 1.0:
        raise ValueError(f"{name} must not exceed 1")
    return value


@dataclass(frozen=True)
class LrScheduleRequest:
    """One declared schedule shape for a whole run.

    Steps are one indexed optimizer steps. Warmup runs
    for ``warmup_steps`` steps from ``warmup_start_lr``
    to ``peak_lr``, reaching peak on the last warmup
    step. ``min_lr`` is the floor decay policies aim
    at. ``decay_fraction`` is the share of post warmup
    steps a wsd schedule reserves for its final decay,
    and ``exponential_final_fraction`` is the share of
    peak an exponential decay reaches on the final step
    before the floor is applied.
    """

    total_steps: int
    peak_lr: float
    min_lr: float = 0.0
    warmup_steps: int = 0
    warmup_start_lr: float = 0.0
    decay_fraction: float = 0.2
    exponential_final_fraction: float = 0.1
    tokens_per_step: int | None = None

    def __post_init__(self):
        _check_int("total_steps", self.total_steps, 1)
        if self.total_steps > _MAX_TOTAL_STEPS:
            raise ValueError(
                "total_steps must not exceed "
                f"{_MAX_TOTAL_STEPS}, the planner sums "
                "every step")
        object.__setattr__(self, "peak_lr", _check_number(
            "peak_lr", self.peak_lr, 0.0, strict=True))
        object.__setattr__(self, "min_lr", _check_number(
            "min_lr", self.min_lr, 0.0))
        if self.min_lr > self.peak_lr:
            raise ValueError(
                "min_lr must not exceed peak_lr")
        _check_int("warmup_steps", self.warmup_steps, 0)
        if self.warmup_steps >= self.total_steps:
            raise ValueError(
                "warmup_steps must be less than "
                "total_steps, a run that only warms up "
                "never decays")
        object.__setattr__(
            self, "warmup_start_lr", _check_number(
                "warmup_start_lr", self.warmup_start_lr, 0.0))
        if self.warmup_start_lr > self.peak_lr:
            raise ValueError(
                "warmup_start_lr must not exceed peak_lr")
        object.__setattr__(
            self, "decay_fraction", _check_number(
                "decay_fraction", self.decay_fraction, 0.0,
                strict=True))
        if self.decay_fraction > 1.0:
            raise ValueError(
                "decay_fraction must not exceed 1")
        object.__setattr__(
            self, "exponential_final_fraction",
            _check_number(
                "exponential_final_fraction",
                self.exponential_final_fraction, 0.0,
                strict=True))
        if self.exponential_final_fraction > 1.0:
            raise ValueError(
                "exponential_final_fraction must not "
                "exceed 1")
        if self.tokens_per_step is not None:
            _check_int(
                "tokens_per_step", self.tokens_per_step, 1)

    @property
    def post_warmup_steps(self) -> int:
        return self.total_steps - self.warmup_steps

    @property
    def warmup_fraction(self) -> float:
        return self.warmup_steps / self.total_steps

    @property
    def decay_steps(self) -> int:
        """Steps a wsd schedule reserves for final decay."""
        steps = round(
            self.decay_fraction * self.post_warmup_steps)
        return min(self.post_warmup_steps, max(1, steps))

    @property
    def decay_start_step(self) -> int:
        """Last stable step of a wsd schedule."""
        return self.total_steps - self.decay_steps


@dataclass(frozen=True)
class LrSchedulePlan:
    policy: str
    total_steps: int
    warmup_steps: int
    first_lr: float
    peak_lr_attained: float
    min_lr_attained: float
    final_lr: float
    lr_sum: float
    mean_lr: float
    area_fraction_of_peak: float
    steps_at_peak: int
    fraction_above_ninety_percent: float
    fraction_above_half_peak: float
    half_peak_step: int | None
    decay_start_step: int | None
    samples: tuple
    total_tokens: int | None
    lr_token_area: float | None


@dataclass(frozen=True)
class LrScheduleContract:
    max_peak_lr: float | None = None
    max_final_lr: float | None = None
    min_final_lr: float | None = None
    min_area_fraction: float | None = None
    max_area_fraction: float | None = None
    target_area_fraction: float | None = None
    max_warmup_fraction: float | None = None
    min_steps_at_peak: int | None = None
    min_fraction_above_ninety_percent: float | None = None
    max_fraction_above_ninety_percent: float | None = None
    require_final_at_min: bool = False

    def __post_init__(self):
        names = (
            "max_peak_lr", "max_final_lr", "min_final_lr",
            "min_area_fraction", "max_area_fraction",
            "target_area_fraction", "max_warmup_fraction",
            "min_steps_at_peak",
            "min_fraction_above_ninety_percent",
            "max_fraction_above_ninety_percent",
        )
        if not isinstance(self.require_final_at_min, bool):
            raise ValueError(
                "require_final_at_min must be a bool")
        if (all(getattr(self, name) is None for name in names)
                and not self.require_final_at_min):
            raise ValueError(
                "contract must bound at least one quantity")
        for name in ("max_peak_lr", "max_final_lr",
                     "min_final_lr"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, _check_number(
                    name, getattr(self, name), 0.0))
        for name in (
                "min_area_fraction", "max_area_fraction",
                "target_area_fraction", "max_warmup_fraction",
                "min_fraction_above_ninety_percent",
                "max_fraction_above_ninety_percent"):
            if getattr(self, name) is not None:
                object.__setattr__(self, name, _check_fraction(
                    name, getattr(self, name)))
        if self.min_steps_at_peak is not None:
            _check_int(
                "min_steps_at_peak", self.min_steps_at_peak, 0)


@dataclass(frozen=True)
class LrScheduleReport:
    plan: LrSchedulePlan
    passes: bool
    violations: tuple


@dataclass(frozen=True)
class LrSchedulePolicyChoice:
    chosen: str | None
    reports: tuple


def _decay_lr(request, policy, progress, floor):
    """Rate at decay progress in [0, 1] for shape policies."""
    peak = request.peak_lr
    if policy == "constant":
        return peak
    if policy == "cosine":
        shape = 0.5 * (1.0 + math.cos(math.pi * progress))
        return floor + (peak - floor) * shape
    if policy == "linear":
        return floor + (peak - floor) * (1.0 - progress)
    if policy == "exponential":
        return max(
            floor,
            peak * request.exponential_final_fraction
            ** progress)
    raise ValueError(f"no decay shape for policy: {policy!r}")


def _lr_at(request, policy, step, floor=None,
           warmup_offset=True):
    if floor is None:
        floor = request.min_lr
    if step <= request.warmup_steps:
        start = request.warmup_start_lr
        return start + (request.peak_lr - start) * (
            step / request.warmup_steps)
    if policy == "inverse_sqrt":
        reference = max(request.warmup_steps, 1)
        return max(
            floor,
            request.peak_lr * math.sqrt(reference / step))
    if policy == "wsd":
        if step <= request.decay_start_step:
            return request.peak_lr
        progress = (
            (step - request.decay_start_step)
            / request.decay_steps)
        return floor + (request.peak_lr - floor) * (
            1.0 - progress)
    if warmup_offset:
        progress = (
            (step - request.warmup_steps)
            / request.post_warmup_steps)
    else:
        progress = step / request.total_steps
    return _decay_lr(request, policy, progress, floor)


def _phase_at(request, policy, step):
    if step <= request.warmup_steps:
        return "warmup"
    if policy == "constant":
        return "stable"
    if policy == "wsd" and step <= request.decay_start_step:
        return "stable"
    return "decay"


def lr_at(request, policy, step):
    """Rate a declared policy trains with at a step."""
    if policy not in LR_SCHEDULE_POLICIES:
        raise ValueError(f"unknown policy: {policy!r}")
    _check_int("step", step, 1)
    if step > request.total_steps:
        raise ValueError(
            f"step {step} is outside the declared "
            f"{request.total_steps} steps")
    return _lr_at(request, policy, step)


def phase_at(request, policy, step):
    """Phase a step is in under a declared policy."""
    if policy not in LR_SCHEDULE_POLICIES:
        raise ValueError(f"unknown policy: {policy!r}")
    _check_int("step", step, 1)
    if step > request.total_steps:
        raise ValueError(
            f"step {step} is outside the declared "
            f"{request.total_steps} steps")
    return _phase_at(request, policy, step)


class LrSchedulePlanner:
    def __init__(self, request):
        if not isinstance(request, LrScheduleRequest):
            raise ValueError(
                "request must be an LrScheduleRequest")
        self.request = request

    def plan(self, policy):
        if policy not in LR_SCHEDULE_POLICIES:
            raise ValueError(f"unknown policy: {policy!r}")
        req = self.request
        rates = [
            _lr_at(req, policy, step)
            for step in range(1, req.total_steps + 1)]
        lr_sum = math.fsum(rates)
        at_peak = sum(
            1 for rate in rates
            if math.isclose(rate, req.peak_lr, rel_tol=1e-12))
        above_ninety = sum(
            1 for rate in rates
            if rate > 0.9 * req.peak_lr)
        above_half = sum(
            1 for rate in rates
            if rate > 0.5 * req.peak_lr)
        half_peak_step = None
        for step in range(
                req.warmup_steps + 1, req.total_steps + 1):
            if rates[step - 1] <= 0.5 * req.peak_lr:
                half_peak_step = step
                break
        sample_steps = sorted({
            1,
            max(1, req.warmup_steps),
            max(1, math.ceil(req.total_steps / 4)),
            max(1, math.ceil(req.total_steps / 2)),
            max(1, math.ceil(3 * req.total_steps / 4)),
            req.total_steps,
        })
        total_tokens = None
        lr_token_area = None
        if req.tokens_per_step is not None:
            total_tokens = req.tokens_per_step * req.total_steps
            lr_token_area = lr_sum * req.tokens_per_step
        return LrSchedulePlan(
            policy=policy,
            total_steps=req.total_steps,
            warmup_steps=req.warmup_steps,
            first_lr=rates[0],
            peak_lr_attained=max(rates),
            min_lr_attained=min(rates),
            final_lr=rates[-1],
            lr_sum=lr_sum,
            mean_lr=lr_sum / req.total_steps,
            area_fraction_of_peak=(
                lr_sum / (req.peak_lr * req.total_steps)),
            steps_at_peak=at_peak,
            fraction_above_ninety_percent=(
                above_ninety / req.total_steps),
            fraction_above_half_peak=(
                above_half / req.total_steps),
            half_peak_step=half_peak_step,
            decay_start_step=(
                req.decay_start_step if policy == "wsd"
                else None),
            samples=tuple(
                (step, rates[step - 1])
                for step in sample_steps),
            total_tokens=total_tokens,
            lr_token_area=lr_token_area,
        )

    def check(self, policy, contract):
        if not isinstance(contract, LrScheduleContract):
            raise ValueError(
                "contract must be an LrScheduleContract")
        plan = self.plan(policy)
        req = self.request
        violations = []
        if (contract.max_peak_lr is not None
                and plan.peak_lr_attained
                > contract.max_peak_lr):
            violations.append(
                f"peak learning rate "
                f"{plan.peak_lr_attained:.6g} exceeds "
                f"{contract.max_peak_lr:.6g}")
        if (contract.max_final_lr is not None
                and plan.final_lr > contract.max_final_lr):
            violations.append(
                f"final learning rate {plan.final_lr:.6g} "
                f"exceeds {contract.max_final_lr:.6g}")
        if (contract.min_final_lr is not None
                and plan.final_lr < contract.min_final_lr):
            violations.append(
                f"final learning rate {plan.final_lr:.6g} "
                f"below {contract.min_final_lr:.6g}")
        if (contract.min_area_fraction is not None
                and plan.area_fraction_of_peak
                < contract.min_area_fraction):
            violations.append(
                f"area fraction "
                f"{plan.area_fraction_of_peak:.3f} below "
                f"{contract.min_area_fraction:.3f}")
        if (contract.max_area_fraction is not None
                and plan.area_fraction_of_peak
                > contract.max_area_fraction):
            violations.append(
                f"area fraction "
                f"{plan.area_fraction_of_peak:.3f} exceeds "
                f"{contract.max_area_fraction:.3f}")
        if (contract.max_warmup_fraction is not None
                and req.warmup_fraction
                > contract.max_warmup_fraction):
            violations.append(
                f"warmup fraction {req.warmup_fraction:.3f} "
                f"exceeds "
                f"{contract.max_warmup_fraction:.3f}")
        if (contract.min_steps_at_peak is not None
                and plan.steps_at_peak
                < contract.min_steps_at_peak):
            violations.append(
                f"steps at peak {plan.steps_at_peak} below "
                f"{contract.min_steps_at_peak}")
        if (contract.min_fraction_above_ninety_percent
                is not None
                and plan.fraction_above_ninety_percent
                < contract
                .min_fraction_above_ninety_percent):
            violations.append(
                f"fraction above ninety percent of peak "
                f"{plan.fraction_above_ninety_percent:.3f} "
                f"below "
                f"{contract.min_fraction_above_ninety_percent:.3f}")
        if (contract.max_fraction_above_ninety_percent
                is not None
                and plan.fraction_above_ninety_percent
                > contract
                .max_fraction_above_ninety_percent):
            violations.append(
                f"fraction above ninety percent of peak "
                f"{plan.fraction_above_ninety_percent:.3f} "
                f"exceeds "
                f"{contract.max_fraction_above_ninety_percent:.3f}")
        if contract.require_final_at_min and not math.isclose(
                plan.final_lr, req.min_lr, rel_tol=1e-9,
                abs_tol=1e-15):
            violations.append(
                f"final learning rate {plan.final_lr:.6g} "
                f"does not sit on the declared floor "
                f"{req.min_lr:.6g}")
        return LrScheduleReport(
            plan=plan, passes=not violations,
            violations=tuple(violations))

    def compare(self, contract, policies=None):
        if policies is None:
            policies = LR_SCHEDULE_POLICIES
        reports = tuple(
            self.check(policy, contract)
            for policy in policies)
        passing = [report for report in reports
                   if report.passes]
        chosen = None
        if passing:
            target = contract.target_area_fraction

            def key(report):
                distance = (
                    abs(report.plan.area_fraction_of_peak
                        - target)
                    if target is not None else 0.0)
                return (distance,
                        policies.index(report.plan.policy))

            chosen = min(passing, key=key).plan.policy
        return LrSchedulePolicyChoice(
            chosen=chosen, reports=reports)


@dataclass(frozen=True)
class LrStepRecord:
    """Recorded evidence for one optimizer step."""

    step: int
    learning_rate: float
    phase: str | None = None
    tokens_seen: int | None = None

    def __post_init__(self):
        if isinstance(self.step, bool) or not isinstance(
                self.step, int):
            raise ValueError("step must be an int")
        object.__setattr__(
            self, "learning_rate", _check_number(
                "learning_rate", self.learning_rate, 0.0))
        if (self.phase is not None
                and self.phase not in LR_SCHEDULE_PHASES):
            raise ValueError(
                f"phase must be one of "
                f"{LR_SCHEDULE_PHASES} or None")
        if self.tokens_seen is not None:
            _check_int("tokens_seen", self.tokens_seen, 0)


@dataclass(frozen=True)
class LrScheduleFinding:
    kind: str
    step: int | None
    detail: str


@dataclass(frozen=True)
class LrScheduleAudit:
    verdict: str
    findings: tuple
    records_checked: int
    steps_covered: int


def _diagnose(request, policy, step, rate, expected,
              rel_tol, abs_tol):
    """Name the likely bug behind a wrong recorded rate."""

    def close(value, target):
        return math.isclose(
            value, target, rel_tol=rel_tol, abs_tol=abs_tol)

    req = request
    if rate > req.peak_lr and not close(rate, req.peak_lr):
        return ("lr_above_peak",
                f"recorded {rate:.6g} above the declared "
                f"peak {req.peak_lr:.6g}")
    if step < req.warmup_steps and close(rate, req.peak_lr):
        return ("warmup_peak_early",
                f"peak reached at step {step} of "
                f"{req.warmup_steps} warmup steps, so "
                f"warmup ended early or never ran")
    zero_floor = None
    if req.min_lr > 0.0:
        zero_floor = _lr_at(req, policy, step, floor=0.0)
    if rate < req.min_lr and not close(rate, req.min_lr):
        if zero_floor is not None and close(rate, zero_floor):
            return ("zero_floor_instead_of_min",
                    f"recorded {rate:.6g} matches decay to "
                    f"zero, not to the declared floor "
                    f"{req.min_lr:.6g}")
        return ("lr_below_min",
                f"recorded {rate:.6g} below the declared "
                f"floor {req.min_lr:.6g}")
    for neighbour in (step - 1, step + 1):
        if 1 <= neighbour <= req.total_steps and close(
                rate, _lr_at(req, policy, neighbour)):
            return ("off_by_one_step",
                    f"recorded {rate:.6g} is the rate for "
                    f"step {neighbour}, the schedule "
                    f"counter is shifted by one")
    if policy in ("cosine", "linear", "exponential") and (
            step > req.warmup_steps):
        no_offset = _lr_at(
            req, policy, step, warmup_offset=False)
        if close(rate, no_offset):
            return ("decay_without_warmup_offset",
                    f"recorded {rate:.6g} matches decay "
                    f"progress measured from step one, "
                    f"so decay ran during warmup and the "
                    f"peak lasted one step")
    if zero_floor is not None and close(rate, zero_floor):
        return ("zero_floor_instead_of_min",
                f"recorded {rate:.6g} matches decay to "
                f"zero, not to the declared floor "
                f"{req.min_lr:.6g}")
    if _phase_at(req, policy, step) == "stable" and (
            step > req.warmup_steps):
        return ("stable_phase_drift",
                f"recorded {rate:.6g} inside a stable "
                f"plateau that should hold peak "
                f"{req.peak_lr:.6g}")
    if (step == req.total_steps
            and close(expected, req.min_lr)
            and rate > req.min_lr):
        return ("final_not_at_min",
                f"final recorded {rate:.6g} never reached "
                f"the declared floor {req.min_lr:.6g}")
    return ("wrong_lr",
            f"recorded {rate:.6g}, the policy recomputes "
            f"to {expected:.6g}")


def audit_lr_records(request, policy, records,
                     min_records=1, require_complete=True,
                     rel_tol=1e-6, abs_tol=1e-15):
    """Grade recorded steps against a declared policy."""
    planner = LrSchedulePlanner(request)
    if policy not in LR_SCHEDULE_POLICIES:
        raise ValueError(f"unknown policy: {policy!r}")
    _check_int("min_records", min_records, 0)
    if not isinstance(require_complete, bool):
        raise ValueError("require_complete must be a bool")
    rel_tol = _check_number("rel_tol", rel_tol, 0.0)
    abs_tol = _check_number("abs_tol", abs_tol, 0.0)
    req = planner.request
    records = tuple(records)
    findings = []

    def add(kind, step, detail):
        findings.append(LrScheduleFinding(
            kind=kind, step=step, detail=detail))

    seen = set()
    for record in records:
        if not isinstance(record, LrStepRecord):
            raise ValueError(
                "records must be LrStepRecord records")
        if not 1 <= record.step <= req.total_steps:
            add("unknown_step", record.step,
                f"step {record.step} is outside the "
                f"declared {req.total_steps} steps")
            continue
        if record.step in seen:
            add("duplicate_step", record.step,
                "step recorded more than once")
            continue
        seen.add(record.step)
        expected = _lr_at(req, policy, record.step)
        if not math.isclose(
                record.learning_rate, expected,
                rel_tol=rel_tol, abs_tol=abs_tol):
            kind, detail = _diagnose(
                req, policy, record.step,
                record.learning_rate, expected,
                rel_tol, abs_tol)
            add(kind, record.step, detail)
        if record.phase is not None:
            phase = _phase_at(req, policy, record.step)
            if record.phase != phase:
                add("phase_mismatch", record.step,
                    f"claimed phase {record.phase}, step "
                    f"{record.step} is in {phase}")
        if (record.tokens_seen is not None
                and req.tokens_per_step is not None):
            expected_tokens = (
                record.step * req.tokens_per_step)
            if record.tokens_seen != expected_tokens:
                add("tokens_mismatch", record.step,
                    f"claimed {record.tokens_seen} tokens "
                    f"seen, {record.step} steps at "
                    f"{req.tokens_per_step} tokens per "
                    f"step is {expected_tokens}")
    if require_complete:
        missing = [
            step for step in range(1, req.total_steps + 1)
            if step not in seen]
        if len(missing) <= 20:
            for step in missing:
                add("missing_step", step,
                    "no record for this step")
        elif missing:
            add("missing_step", None,
                f"{len(missing)} steps have no record, "
                f"first missing step {missing[0]}, last "
                f"missing step {missing[-1]}")

    if findings:
        verdict = "fail"
    elif len(records) < min_records:
        verdict = "unknown"
    elif not require_complete and len(seen) < req.total_steps:
        verdict = "unknown"
    else:
        verdict = "pass"
    return LrScheduleAudit(
        verdict=verdict,
        findings=tuple(findings),
        records_checked=len(records),
        steps_covered=len(seen),
    )
