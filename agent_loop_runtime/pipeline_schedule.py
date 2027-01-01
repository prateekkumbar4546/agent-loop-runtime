"""Pipeline parallel microbatch schedule contracts.

Pipeline parallelism splits a model into stages on different
devices and streams microbatches through them. Two classic
schedules make opposite trades. GPipe runs every forward pass
on a stage before any backward pass, which is simple and
keeps every microbatch activation alive on the early stages
until the backward sweep reaches it. One forward one backward
(1F1B) caps how many microbatches a stage may hold in flight,
so activations are freed sooner, at the cost of a stricter
interleaving that a buggy scheduler can break silently: a
backward that starts before its gradient arrives from the
next stage computes with whatever gradient buffer happens to
hold, a forward that runs past the in flight cap quietly
restores the GPipe memory peak the schedule was chosen to
avoid, and two tasks booked on one stage at the same time
mean the recorded timeline cannot have happened at all.

This module makes those rules executable. It is accounting
and audit, not a training engine: no model, no devices, and
no communication. The caller declares the stage count, the
microbatch count, forward and backward seconds per stage,
and the activation bytes one microbatch holds on one stage.
The planner replays both schedules under the dependency
rules, forward of a microbatch after its forward on the
previous stage, backward after its backward on the next
stage and after its own forward, one task per stage at a
time, and reports makespan, bubble fraction, idle seconds
per stage, and peak in flight microbatches and activation
bytes per stage. The audit grades a recorded trace of tasks
against the same rules.

The rules the audit enforces:

- Every stage and microbatch pair has exactly one forward
  and one backward task. Missing, duplicated, and unknown
  stage or microbatch tasks are findings of their own kind.
- A task ends after it starts, starts no earlier than zero,
  and lasts the declared forward or backward seconds for its
  stage, so a trace cannot hide time inside a task.
- One stage runs one task at a time. Overlapping tasks on a
  stage are a finding, however plausible each looks alone.
- Dependencies hold in time. A forward starts no earlier
  than the same microbatch forward on the previous stage
  ends, and a backward starts no earlier than its own
  forward ends and no earlier than the same microbatch
  backward on the next stage ends.
- Under 1F1B, a stage holds at most ``stages - stage``
  microbatches in flight, forwarded but not yet backwarded,
  which is the cap that bounds activation memory. Under
  GPipe, no backward on a stage starts before every forward
  on that stage has ended.

Findings are structured, with a kind, the stage, the
microbatch, and a plain detail string. The verdict is
``pass``, ``fail``, or ``unknown``: a trace with fewer tasks
than a caller stated minimum is thin evidence and reads
``unknown`` rather than passing by vacuity, unless a finding
already failed it.

Model limits, stated plainly:

- Task seconds are declared constants, not measurements.
  There is no communication time between stages, no kernel
  launch or synchronization cost, no gradient accumulation
  or optimizer step, and no variance between microbatches,
  so a real makespan will differ from the planned one.
- Activation bytes are one declared figure per microbatch
  per stage. Gradient checkpointing, activation offloading,
  sequence length variation, and uneven layer splits that
  change per stage memory are not modelled.
- The planner is a greedy list scheduler with fixed
  priorities, forward first for GPipe and backward first
  for 1F1B. It reproduces the textbook schedules for
  uniform stages; it does not search for an optimal
  schedule under straggler stages, and interleaved or
  zero bubble variants are out of scope.
- The audit grades a recorded trace. A trace that omits a
  task is caught as missing only because the full grid is
  declared; a trace that records wrong start and end times
  consistently cannot be caught here.
"""

from __future__ import annotations

from dataclasses import dataclass

PIPELINE_POLICIES = ("gpipe", "one_f_one_b")
TASK_KINDS = ("forward", "backward")
FINDING_KINDS = (
    "backward_dependency",
    "duplicate_task",
    "duration_mismatch",
    "forward_dependency",
    "gpipe_order",
    "inflight_cap_exceeded",
    "invalid_interval",
    "missing_task",
    "stage_overlap",
    "unknown_microbatch",
    "unknown_stage",
)
_EPS = 1e-9


def _check_int(name: str, value, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def _check_number(name: str, value, minimum: float,
                  exclusive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(
            value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if exclusive and not value > minimum:
        raise ValueError(f"{name} must exceed {minimum}")
    if not exclusive and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def _stage_seconds(name: str, value, stages: int) -> tuple:
    if isinstance(value, (tuple, list)):
        if len(value) != stages:
            raise ValueError(
                f"{name} must have one entry per stage")
        out = tuple(float(v) for v in value)
    else:
        _check_number(name, value, 0.0, exclusive=True)
        out = (float(value),) * stages
    for v in out:
        _check_number(name, v, 0.0, exclusive=True)
    return out


@dataclass(frozen=True)
class PipelineRequest:
    stages: int
    microbatches: int
    forward_seconds: object = 1.0
    backward_seconds: object = 2.0
    activation_bytes_per_microbatch: int = 1

    def __post_init__(self):
        _check_int("stages", self.stages, 1)
        _check_int("microbatches", self.microbatches, 1)
        _check_int("activation_bytes_per_microbatch",
                   self.activation_bytes_per_microbatch, 0)
        object.__setattr__(
            self, "forward_seconds",
            _stage_seconds("forward_seconds",
                           self.forward_seconds, self.stages))
        object.__setattr__(
            self, "backward_seconds",
            _stage_seconds("backward_seconds",
                           self.backward_seconds, self.stages))

    def duration(self, stage: int, kind: str) -> float:
        if kind == "forward":
            return self.forward_seconds[stage]
        return self.backward_seconds[stage]

    def inflight_cap(self, stage: int) -> int:
        return self.stages - stage


@dataclass(frozen=True)
class ScheduledTask:
    stage: int
    microbatch: int
    kind: str
    start: float
    end: float


@dataclass(frozen=True)
class PipelinePlan:
    policy: str
    tasks: tuple
    makespan_seconds: float
    busy_seconds: float
    bubble_fraction: float
    idle_seconds: tuple
    peak_inflight: tuple
    peak_activation_bytes: tuple

    @property
    def max_peak_inflight(self) -> int:
        return max(self.peak_inflight, default=0)

    @property
    def total_peak_activation_bytes(self) -> int:
        return sum(self.peak_activation_bytes)


def _peak_inflight(request: PipelineRequest, tasks) -> tuple:
    peaks = []
    for stage in range(request.stages):
        points = []
        for task in tasks:
            if task.stage != stage:
                continue
            if task.kind == "forward":
                points.append((task.end, 1))
            else:
                points.append((task.end, -1))
        # A backward ending at the same instant a forward
        # ends frees its activation before the new one is
        # counted, so decrements sort first.
        points.sort(key=lambda p: (p[0], p[1]))
        current = 0
        peak = 0
        for _, delta in points:
            current += delta
            peak = max(peak, current)
        peaks.append(peak)
    return tuple(peaks)


class PipelinePlanner:
    def __init__(self, request: PipelineRequest):
        if not isinstance(request, PipelineRequest):
            raise ValueError("request must be a PipelineRequest")
        self.request = request

    def plan(self, policy: str) -> PipelinePlan:
        if policy not in PIPELINE_POLICIES:
            raise ValueError(f"unknown policy {policy!r}")
        req = self.request
        total = 2 * req.stages * req.microbatches
        done = {}          # (stage, mb, kind) -> end
        started = set()
        running = []       # ScheduledTask list
        tasks = []
        stage_free_at = [0.0] * req.stages
        forwards_started = [0] * req.stages
        backwards_done = [0] * req.stages
        now = 0.0

        def ready(stage, mb, kind):
            if (stage, mb, kind) in started:
                return False
            if stage_free_at[stage] > now + _EPS:
                return False
            if kind == "forward":
                if mb > 0 and (stage, mb - 1, "forward") \
                        not in started:
                    return False
                if stage > 0:
                    prev = done.get((stage - 1, mb, "forward"))
                    if prev is None or prev > now + _EPS:
                        return False
                if policy == "one_f_one_b":
                    inflight = (forwards_started[stage]
                                - backwards_done[stage])
                    if inflight >= req.inflight_cap(stage):
                        return False
                return True
            own = done.get((stage, mb, "forward"))
            if own is None or own > now + _EPS:
                return False
            if mb > 0 and (stage, mb - 1, "backward") \
                    not in started:
                return False
            if stage < req.stages - 1:
                nxt = done.get((stage + 1, mb, "backward"))
                if nxt is None or nxt > now + _EPS:
                    return False
            if policy == "gpipe":
                if forwards_started[stage] < req.microbatches:
                    return False
                last = done.get(
                    (stage, req.microbatches - 1, "forward"))
                if last is None or last > now + _EPS:
                    return False
            return True

        while len(done) < total:
            # Retire tasks ending at or before now.
            still = []
            for task in running:
                if task.end <= now + _EPS:
                    done[(task.stage, task.microbatch,
                          task.kind)] = task.end
                    if task.kind == "backward":
                        backwards_done[task.stage] += 1
                else:
                    still.append(task)
            running = still
            if len(done) >= total:
                break
            kinds = (("forward", "backward")
                     if policy == "gpipe"
                     else ("backward", "forward"))
            progressed = False
            for stage in range(req.stages):
                for kind in kinds:
                    for mb in range(req.microbatches):
                        if not ready(stage, mb, kind):
                            continue
                        dur = req.duration(stage, kind)
                        task = ScheduledTask(
                            stage=stage, microbatch=mb,
                            kind=kind, start=now, end=now + dur)
                        tasks.append(task)
                        running.append(task)
                        started.add((stage, mb, kind))
                        stage_free_at[stage] = task.end
                        if kind == "forward":
                            forwards_started[stage] += 1
                        progressed = True
                        break
                    if stage_free_at[stage] > now + _EPS:
                        break
            if progressed:
                # Same instant: other stages may now be
                # startable only after a completion, since a
                # start does not satisfy a dependency. Move
                # to the next completion unless a stage is
                # still idle and startable, which the loop
                # above already covered for every stage.
                if not running:
                    raise RuntimeError("schedule deadlocked")
                now = min(t.end for t in running)
                continue
            if not running:
                raise RuntimeError("schedule deadlocked")
            now = min(t.end for t in running)

        tasks.sort(key=lambda t: (t.start, t.stage,
                                  t.microbatch, t.kind))
        makespan = max(t.end for t in tasks)
        busy = sum(t.end - t.start for t in tasks)
        peak = _peak_inflight(req, tasks)
        idle = tuple(
            makespan - sum(
                t.end - t.start for t in tasks
                if t.stage == stage)
            for stage in range(req.stages))
        return PipelinePlan(
            policy=policy,
            tasks=tuple(tasks),
            makespan_seconds=makespan,
            busy_seconds=busy,
            bubble_fraction=(
                1.0 - busy / (req.stages * makespan)
                if makespan > 0 else 0.0),
            idle_seconds=idle,
            peak_inflight=peak,
            peak_activation_bytes=tuple(
                p * req.activation_bytes_per_microbatch
                for p in peak),
        )

    def compare(self, contract: "PipelineContract"
                ) -> "PipelinePolicyChoice":
        reports = tuple(
            contract.evaluate(self.plan(policy))
            for policy in PIPELINE_POLICIES)
        passing = [r for r in reports if r.passes]
        chosen = None
        if passing:
            chosen = min(
                passing,
                key=lambda r: (
                    r.plan.total_peak_activation_bytes,
                    r.plan.makespan_seconds,
                    r.plan.policy)).plan.policy
        return PipelinePolicyChoice(chosen=chosen,
                                    reports=reports)


@dataclass(frozen=True)
class PipelineContract:
    max_bubble_fraction: object = None
    max_peak_inflight: object = None
    max_total_peak_activation_bytes: object = None
    max_makespan_seconds: object = None

    def __post_init__(self):
        if self.max_bubble_fraction is not None:
            _check_number("max_bubble_fraction",
                          self.max_bubble_fraction, 0.0)
            if self.max_bubble_fraction > 1.0:
                raise ValueError(
                    "max_bubble_fraction must be at most 1")
        if self.max_peak_inflight is not None:
            _check_int("max_peak_inflight",
                       self.max_peak_inflight, 1)
        if self.max_total_peak_activation_bytes is not None:
            _check_int("max_total_peak_activation_bytes",
                       self.max_total_peak_activation_bytes, 0)
        if self.max_makespan_seconds is not None:
            _check_number("max_makespan_seconds",
                          self.max_makespan_seconds, 0.0,
                          exclusive=True)
        if all(v is None for v in (
                self.max_bubble_fraction,
                self.max_peak_inflight,
                self.max_total_peak_activation_bytes,
                self.max_makespan_seconds)):
            raise ValueError("contract must bound something")

    def evaluate(self, plan: PipelinePlan) -> "PipelineReport":
        violations = []
        if (self.max_bubble_fraction is not None
                and plan.bubble_fraction
                > self.max_bubble_fraction + _EPS):
            violations.append(
                f"bubble_fraction {plan.bubble_fraction:.4f} "
                f"exceeds {self.max_bubble_fraction}")
        if (self.max_peak_inflight is not None
                and plan.max_peak_inflight
                > self.max_peak_inflight):
            violations.append(
                f"peak_inflight {plan.max_peak_inflight} "
                f"exceeds {self.max_peak_inflight}")
        if (self.max_total_peak_activation_bytes is not None
                and plan.total_peak_activation_bytes
                > self.max_total_peak_activation_bytes):
            violations.append(
                "total_peak_activation_bytes "
                f"{plan.total_peak_activation_bytes} exceeds "
                f"{self.max_total_peak_activation_bytes}")
        if (self.max_makespan_seconds is not None
                and plan.makespan_seconds
                > self.max_makespan_seconds + _EPS):
            violations.append(
                f"makespan_seconds {plan.makespan_seconds} "
                f"exceeds {self.max_makespan_seconds}")
        return PipelineReport(
            plan=plan, passes=not violations,
            violations=tuple(violations))


@dataclass(frozen=True)
class PipelineReport:
    plan: PipelinePlan
    passes: bool
    violations: tuple


@dataclass(frozen=True)
class PipelinePolicyChoice:
    chosen: object
    reports: tuple


@dataclass(frozen=True)
class PipelineEvent:
    stage: int
    microbatch: int
    kind: str
    start: float
    end: float

    def __post_init__(self):
        _check_int("stage", self.stage, 0)
        _check_int("microbatch", self.microbatch, 0)
        if self.kind not in TASK_KINDS:
            raise ValueError(f"unknown kind {self.kind!r}")
        _check_number("start", self.start, -1e18)
        _check_number("end", self.end, -1e18)


@dataclass(frozen=True)
class PipelineFinding:
    kind: str
    stage: object
    microbatch: object
    detail: str


@dataclass(frozen=True)
class PipelineAudit:
    verdict: str
    findings: tuple
    tasks_seen: int
    makespan_seconds: float
    bubble_fraction: float
    peak_inflight: tuple

    def kinds(self) -> tuple:
        return tuple(f.kind for f in self.findings)


def audit_pipeline_trace(request: PipelineRequest, events,
                         policy: object = None,
                         min_tasks: int = 1) -> PipelineAudit:
    if policy is not None and policy not in PIPELINE_POLICIES:
        raise ValueError(f"unknown policy {policy!r}")
    _check_int("min_tasks", min_tasks, 0)
    events = list(events)
    findings = []

    def add(kind, stage, mb, detail):
        findings.append(PipelineFinding(
            kind=kind, stage=stage, microbatch=mb,
            detail=detail))

    by_key = {}
    valid = []
    for event in events:
        if event.stage >= request.stages:
            add("unknown_stage", event.stage,
                event.microbatch,
                f"stage {event.stage} outside "
                f"{request.stages} declared stages")
            continue
        if event.microbatch >= request.microbatches:
            add("unknown_microbatch", event.stage,
                event.microbatch,
                f"microbatch {event.microbatch} outside "
                f"{request.microbatches} declared")
            continue
        key = (event.stage, event.microbatch, event.kind)
        if key in by_key:
            add("duplicate_task", event.stage,
                event.microbatch,
                f"second {event.kind} task for this stage "
                "and microbatch")
            continue
        by_key[key] = event
        valid.append(event)
        if event.start < -_EPS or event.end <= event.start:
            add("invalid_interval", event.stage,
                event.microbatch,
                f"{event.kind} runs {event.start} to "
                f"{event.end}")
        elif abs((event.end - event.start)
                 - request.duration(event.stage,
                                    event.kind)) > 1e-6:
            add("duration_mismatch", event.stage,
                event.microbatch,
                f"{event.kind} lasts "
                f"{event.end - event.start} against "
                f"declared {request.duration(event.stage, event.kind)}")

    for stage in range(request.stages):
        for mb in range(request.microbatches):
            for kind in TASK_KINDS:
                if (stage, mb, kind) not in by_key:
                    add("missing_task", stage, mb,
                        f"no {kind} task recorded")

    for stage in range(request.stages):
        stage_tasks = sorted(
            (e for e in valid if e.stage == stage),
            key=lambda e: (e.start, e.end))
        for prev, cur in zip(stage_tasks, stage_tasks[1:]):
            if cur.start < prev.end - _EPS:
                add("stage_overlap", stage, cur.microbatch,
                    f"{cur.kind} starts at {cur.start} while "
                    f"{prev.kind} of microbatch "
                    f"{prev.microbatch} runs to {prev.end}")

    for event in valid:
        stage, mb = event.stage, event.microbatch
        if event.kind == "forward" and stage > 0:
            prev = by_key.get((stage - 1, mb, "forward"))
            if prev is not None and event.start < prev.end - _EPS:
                add("forward_dependency", stage, mb,
                    f"forward starts at {event.start} before "
                    f"stage {stage - 1} forward ends at "
                    f"{prev.end}")
        if event.kind == "backward":
            own = by_key.get((stage, mb, "forward"))
            if own is not None and event.start < own.end - _EPS:
                add("backward_dependency", stage, mb,
                    f"backward starts at {event.start} before "
                    f"its forward ends at {own.end}")
            if stage < request.stages - 1:
                nxt = by_key.get((stage + 1, mb, "backward"))
                if (nxt is not None
                        and event.start < nxt.end - _EPS):
                    add("backward_dependency", stage, mb,
                        f"backward starts at {event.start} "
                        f"before stage {stage + 1} backward "
                        f"ends at {nxt.end}")

    peak = _peak_inflight(request, valid)
    if policy == "one_f_one_b":
        for stage in range(request.stages):
            if peak[stage] > request.inflight_cap(stage):
                add("inflight_cap_exceeded", stage, None,
                    f"stage holds {peak[stage]} microbatches "
                    f"in flight against a cap of "
                    f"{request.inflight_cap(stage)}")
    if policy == "gpipe":
        for stage in range(request.stages):
            forwards = [by_key[(stage, mb, "forward")]
                        for mb in range(request.microbatches)
                        if (stage, mb, "forward") in by_key]
            backwards = [by_key[(stage, mb, "backward")]
                         for mb in range(request.microbatches)
                         if (stage, mb, "backward") in by_key]
            if forwards and backwards:
                last_forward_end = max(e.end for e in forwards)
                first_backward = min(
                    backwards, key=lambda e: e.start)
                if first_backward.start < last_forward_end - _EPS:
                    add("gpipe_order", stage,
                        first_backward.microbatch,
                        "backward starts at "
                        f"{first_backward.start} before the "
                        "last forward on the stage ends at "
                        f"{last_forward_end}")

    makespan = max((e.end for e in valid), default=0.0)
    busy = sum(max(0.0, e.end - e.start) for e in valid)
    bubble = (1.0 - busy / (request.stages * makespan)
              if makespan > 0 else 0.0)
    if findings:
        verdict = "fail"
    elif len(valid) < min_tasks:
        verdict = "unknown"
    else:
        verdict = "pass"
    return PipelineAudit(
        verdict=verdict,
        findings=tuple(findings),
        tasks_seen=len(valid),
        makespan_seconds=makespan,
        bubble_fraction=bubble,
        peak_inflight=peak,
    )
