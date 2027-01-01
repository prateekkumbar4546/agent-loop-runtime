"""Seeded eval for pipeline parallel schedule contracts.

Each family is a stated pipeline shape, not a measurement
from a training run: a small balanced pipeline, many
microbatches amortising the bubble, too few microbatches
for the stage count, backward heavy stages, and one
straggler stage at twice the task seconds. Seeded jitter
varies the microbatch count around each family shape while
keeping stage seconds fixed, so the comparison between
GPipe and 1F1B is the variable under test. The contract
bounds bubble fraction and peak in flight microbatches,
and policy choice picks the passing schedule with the
lowest total peak activation bytes.

A second seeded pass injects one named fault at a time
into a clean 1F1B trace and counts how often the audit
fails with the expected finding kind. Faults are synthetic
corruptions of the record, not observations from a
training cluster.
"""

from __future__ import annotations

import random

from .pipeline_schedule import (
    PIPELINE_POLICIES,
    PipelineContract,
    PipelineEvent,
    PipelinePlanner,
    PipelineRequest,
    audit_pipeline_trace,
)

FAMILIES = (
    "balanced_small",
    "many_microbatches",
    "few_microbatches",
    "backward_heavy",
    "straggler_stage",
)
# family -> (stages, base microbatches, forward, backward)
SHAPES = {
    "balanced_small": (4, 8, 1.0, 2.0),
    "many_microbatches": (8, 64, 1.0, 2.0),
    "few_microbatches": (8, 4, 1.0, 2.0),
    "backward_heavy": (4, 16, 1.0, 3.0),
    "straggler_stage": (4, 16, 1.0, 2.0),
}
ACTIVATION_BYTES = 1024 * 1024
CONTRACT = PipelineContract(
    max_bubble_fraction=0.30,
    max_peak_inflight=8,
)
FAULTS = (
    "clean",
    "stage_overlap",
    "forward_dependency",
    "backward_dependency",
    "duplicate_task",
    "missing_task",
    "unknown_stage",
    "unknown_microbatch",
    "duration_mismatch",
    "invalid_interval",
    "inflight_cap_exceeded",
    "gpipe_order",
)
EXPECTED_KIND = {name: name for name in FAULTS if name != "clean"}


def _request(family: str, rng: random.Random) -> PipelineRequest:
    stages, microbatches, forward, backward = SHAPES[family]
    microbatches = max(1, microbatches + rng.choice((-2, 0, 0, 2)))
    if family == "straggler_stage":
        return PipelineRequest(
            stages=stages,
            microbatches=microbatches,
            forward_seconds=(1.0, 1.0, 2.0, 1.0),
            backward_seconds=(2.0, 2.0, 4.0, 2.0),
            activation_bytes_per_microbatch=ACTIVATION_BYTES,
        )
    return PipelineRequest(
        stages=stages,
        microbatches=microbatches,
        forward_seconds=forward,
        backward_seconds=backward,
        activation_bytes_per_microbatch=ACTIVATION_BYTES,
    )


def _events(plan):
    return [PipelineEvent(stage=t.stage, microbatch=t.microbatch,
                          kind=t.kind, start=t.start, end=t.end)
            for t in plan.tasks]


def _fault_trace(fault: str, rng: random.Random):
    request = PipelineRequest(
        stages=4, microbatches=8, forward_seconds=1.0,
        backward_seconds=2.0,
        activation_bytes_per_microbatch=ACTIVATION_BYTES)
    planner = PipelinePlanner(request)
    plan = planner.plan("one_f_one_b")
    events = _events(plan)
    policy = "one_f_one_b"
    if fault == "clean":
        pass
    elif fault == "stage_overlap":
        # Shift a stage 0 forward one second earlier, onto
        # the previous task on the same stage.
        idx = next(i for i, e in enumerate(events)
                   if e.stage == 0 and e.kind == "forward"
                   and e.microbatch == 2)
        e = events[idx]
        events[idx] = PipelineEvent(
            e.stage, e.microbatch, e.kind,
            e.start - 0.5, e.end - 0.5)
    elif fault == "forward_dependency":
        idx = next(i for i, e in enumerate(events)
                   if e.stage == 3 and e.kind == "forward"
                   and e.microbatch == 0)
        e = events[idx]
        events[idx] = PipelineEvent(
            e.stage, e.microbatch, e.kind, 0.0, 1.0)
    elif fault == "backward_dependency":
        idx = next(i for i, e in enumerate(events)
                   if e.stage == 0 and e.kind == "backward"
                   and e.microbatch == 0)
        e = events[idx]
        events[idx] = PipelineEvent(
            e.stage, e.microbatch, e.kind,
            e.start - 4.0, e.end - 4.0)
    elif fault == "duplicate_task":
        events.append(events[rng.randrange(len(events))])
    elif fault == "missing_task":
        events.pop(rng.randrange(len(events)))
    elif fault == "unknown_stage":
        events.append(PipelineEvent(9, 0, "forward", 0.0, 1.0))
    elif fault == "unknown_microbatch":
        events.append(PipelineEvent(0, 99, "forward", 0.0, 1.0))
    elif fault == "duration_mismatch":
        idx = next(i for i, e in enumerate(events)
                   if e.stage == 3 and e.kind == "backward"
                   and e.microbatch == 7)
        e = events[idx]
        events[idx] = PipelineEvent(
            e.stage, e.microbatch, e.kind, e.start, e.end + 1.0)
    elif fault == "invalid_interval":
        idx = next(i for i, e in enumerate(events)
                   if e.stage == 3 and e.kind == "backward"
                   and e.microbatch == 7)
        e = events[idx]
        events[idx] = PipelineEvent(
            e.stage, e.microbatch, e.kind, e.end, e.start)
    elif fault == "inflight_cap_exceeded":
        events = _events(planner.plan("gpipe"))
    elif fault == "gpipe_order":
        policy = "gpipe"
    else:
        raise ValueError(f"unknown fault {fault!r}")
    return request, events, policy


def run_pipeline_schedule_eval(seed: int = 42,
                               per_family: int = 10) -> dict:
    if per_family < 1:
        raise ValueError("per_family must be at least 1")
    families = {}
    for family in FAMILIES:
        rng = random.Random(f"{seed}:{family}")
        rows = {policy: [] for policy in PIPELINE_POLICIES}
        chosen_none = 0
        chosen_counts = {policy: 0 for policy in PIPELINE_POLICIES}
        for _ in range(per_family):
            request = _request(family, rng)
            choice = PipelinePlanner(request).compare(CONTRACT)
            if choice.chosen is None:
                chosen_none += 1
            else:
                chosen_counts[choice.chosen] += 1
            for report in choice.reports:
                rows[report.plan.policy].append(report.plan)
        entry = {
            "stages": SHAPES[family][0],
            "chosen_none": chosen_none / per_family,
            "chosen": {k: v / per_family
                       for k, v in chosen_counts.items()},
        }
        for policy, plans in rows.items():
            entry[policy] = {
                "mean_makespan_seconds": sum(
                    p.makespan_seconds for p in plans) / len(plans),
                "mean_bubble_fraction": sum(
                    p.bubble_fraction for p in plans) / len(plans),
                "mean_max_peak_inflight": sum(
                    p.max_peak_inflight for p in plans) / len(plans),
                "mean_total_peak_activation_bytes": sum(
                    p.total_peak_activation_bytes
                    for p in plans) / len(plans),
            }
        families[family] = entry

    faults = {}
    for fault in FAULTS:
        rng = random.Random(f"{seed}:fault:{fault}")
        failed = 0
        named = 0
        for _ in range(per_family):
            request, events, policy = _fault_trace(fault, rng)
            audit = audit_pipeline_trace(
                request, events, policy=policy)
            if audit.verdict == "fail":
                failed += 1
            if fault != "clean" and EXPECTED_KIND[fault] \
                    in audit.kinds():
                named += 1
        faults[fault] = {
            "failed": failed / per_family,
            "named_expected": (
                named / per_family if fault != "clean" else 0.0),
        }
    return {"seed": seed, "per_family": per_family,
            "families": families, "faults": faults}


def format_report(report: dict) -> str:
    lines = [
        "Pipeline schedule contract eval "
        f"(seed {report['seed']}, "
        f"{report['per_family']} scenarios per family)",
        "",
        "| Family | Stages | Makespan GPipe | Makespan 1F1B "
        "| Bubble GPipe | Bubble 1F1B | Peak in flight GPipe "
        "| Peak in flight 1F1B | Chosen 1F1B | Chosen none |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for family in FAMILIES:
        e = report["families"][family]
        g, o = e["gpipe"], e["one_f_one_b"]
        lines.append(
            f"| {family} | {e['stages']} "
            f"| {g['mean_makespan_seconds']:.4f} "
            f"| {o['mean_makespan_seconds']:.4f} "
            f"| {g['mean_bubble_fraction']:.4f} "
            f"| {o['mean_bubble_fraction']:.4f} "
            f"| {g['mean_max_peak_inflight']:.4f} "
            f"| {o['mean_max_peak_inflight']:.4f} "
            f"| {e['chosen']['one_f_one_b']:.4f} "
            f"| {e['chosen_none']:.4f} |")
    lines += ["", "Seeded fault injection "
              "(fraction failed / fraction naming expected kind):"]
    for fault in FAULTS:
        f = report["faults"][fault]
        lines.append(
            f"  {fault}: {f['failed']:.4f} / "
            f"{f['named_expected']:.4f}")
    return "\n".join(lines)
