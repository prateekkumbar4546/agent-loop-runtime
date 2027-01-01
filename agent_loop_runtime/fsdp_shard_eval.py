"""Seeded eval for fully sharded data parallel contracts.

Each family is a stated unit shape, not a measurement
from a training run: uniform layers with enough compute
to hide gathers, compute light layers where gathers
cannot hide, many small units where per collective
latency dominates, one large embedding whose gathered
buffer spikes the transient peak, and parameter heavy
units with a small optimizer state where hybrid
sharding fits the memory cap and beats full sharding
on step time. The contract bounds peak bytes per rank
and exposed communication, and policy choice picks the
passing layout with the lowest step time.

A second seeded pass injects one named fault at a time
into clean recorded collective completions and counts
how often the audit fails with the expected finding
kind. Faults are synthetic corruptions of the record,
not observations from a training cluster.
"""

from __future__ import annotations

import random
from dataclasses import replace

from .fsdp_shard import (
    FSDP_POLICIES,
    FsdpContract,
    FsdpEventRecord,
    FsdpPlanner,
    FsdpRequest,
    FsdpUnit,
    audit_fsdp_events,
)

FAMILIES = (
    "uniform_layers",
    "compute_light",
    "many_small_units",
    "large_embedding",
    "param_heavy",
)
WORLD = 8
GROUP = 4
BANDWIDTH = 10.0e9
LATENCY = 20e-6
CONTRACT = FsdpContract(
    max_peak_bytes_per_rank=600 * 1024 * 1024,
    max_exposed_seconds=0.010,
)
FAULTS = (
    "clean",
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
EXPECTED_KIND = {name: name for name in FAULTS
                 if name != "clean"}


def _unit(rng, name, numel, forward, backward,
          activation=4 * 1024 * 1024, optimizer=12):
    return FsdpUnit(
        name=name,
        numel=int(numel * rng.uniform(0.95, 1.05)),
        forward_seconds=forward * rng.uniform(0.95, 1.05),
        backward_seconds=backward * rng.uniform(0.95, 1.05),
        optimizer_bytes_per_element=optimizer,
        activation_bytes=activation,
    )


def _request(family, rng):
    if family == "many_small_units":
        units = tuple(
            _unit(rng, f"unit{index}", 200_000,
                  0.0002, 0.0004, activation=0)
            for index in range(200))
        latency = 50e-6
    elif family == "large_embedding":
        units = (_unit(rng, "embedding", 200_000_000,
                       0.010, 0.020,
                       activation=8 * 1024 * 1024),) + tuple(
            _unit(rng, f"layer{index}", 8_000_000,
                  0.004, 0.008)
            for index in range(12))
        latency = LATENCY
    elif family == "param_heavy":
        # Small declared optimizer state, so replicated
        # parameters dominate shard_grad_op memory while
        # hybrid sharding still fits the cap.
        units = tuple(
            _unit(rng, f"layer{index}", 12_000_000,
                  0.004, 0.008, optimizer=2)
            for index in range(24))
        latency = LATENCY
    elif family == "compute_light":
        units = tuple(
            _unit(rng, f"layer{index}", 8_000_000,
                  0.0005, 0.001)
            for index in range(24))
        latency = LATENCY
    else:
        units = tuple(
            _unit(rng, f"layer{index}", 8_000_000,
                  0.004, 0.008)
            for index in range(24))
        latency = LATENCY
    return FsdpRequest(
        units=units,
        world_size=WORLD,
        bandwidth_bytes_per_second=BANDWIDTH,
        latency_seconds=latency,
        hybrid_group_size=GROUP,
        prefetch_depth=1,
        reshard_after_forward=True,
    )


def _clean_records(request, policy="full_shard"):
    planner = FsdpPlanner(request)
    plan = planner.plan(policy)
    rows = planner._expected(policy)
    events = []
    for row, planned in zip(rows, plan.units):
        finishes = {
            "all_gather_forward":
                planned.gather_forward_finish_seconds,
            "all_gather_backward":
                planned.gather_backward_finish_seconds,
        }
        grad_phases = [phase for phase in
                       ("reduce_scatter", "allreduce")
                       if phase in row["phases"]]
        for phase, finish in zip(
                grad_phases,
                planned.grad_comm_finish_seconds):
            finishes[phase] = finish
        for phase, (moved, _duration) in row["phases"].items():
            events.append((finishes[phase], planned.name,
                           phase, moved))
    events.sort(key=lambda item: (item[0], item[1], item[2]))
    sequence = {(name, phase): position
                for position, (_finish, name, phase, _moved)
                in enumerate(events)}
    records = [
        FsdpEventRecord(
            rank=rank, unit=name, phase=phase,
            sequence=sequence[(name, phase)],
            completed_at_seconds=finish, bytes=moved)
        for finish, name, phase, moved in events
        for rank in range(request.world_size)]
    return plan, records


def _fault_case(fault, rng):
    request = _request("uniform_layers", rng)
    policy = "full_shard"
    if fault == "out_of_order_phase":
        policy = "hybrid_shard"
    plan, records = _clean_records(request, policy)
    records = list(records)
    per_rank = len(records) // request.world_size
    if fault == "clean":
        pass
    elif fault == "duplicate_event":
        records.append(records[0])
    elif fault == "duplicate_sequence":
        target = next(r for r in records
                      if r.rank == 1 and r.sequence == 1)
        records[records.index(target)] = replace(
            target, sequence=0)
    elif fault == "late_gather":
        target = next(
            r for r in records if r.rank == 0
            and r.phase == "all_gather_forward"
            and r.unit == "layer5")
        planned = next(u for u in plan.units
                       if u.name == "layer5")
        records[records.index(target)] = replace(
            target,
            completed_at_seconds=(
                planned.forward_start_seconds + 0.01))
    elif fault == "missing_event":
        records = records[1:]
    elif fault == "order_mismatch":
        first = next(r for r in records
                     if r.rank == 1 and r.sequence == 0)
        second = next(r for r in records
                      if r.rank == 1 and r.sequence == 1)
        records[records.index(first)] = replace(
            first, sequence=1)
        records[records.index(second)] = replace(
            second, sequence=0)
    elif fault == "out_of_order_phase":
        target = next(
            r for r in records if r.rank == 0
            and r.phase == "allreduce")
        planned = next(u for u in plan.units
                       if u.name == target.unit)
        records[records.index(target)] = replace(
            target,
            completed_at_seconds=(
                planned.backward_end_seconds))
    elif fault == "premature_grad_comm":
        target = next(
            r for r in records if r.rank == 0
            and r.phase == "reduce_scatter")
        records[records.index(target)] = replace(
            target,
            completed_at_seconds=(
                target.completed_at_seconds / 2.0))
    elif fault == "sequence_gap":
        target = next(r for r in records
                      if r.rank == 2
                      and r.sequence == per_rank - 1)
        records[records.index(target)] = replace(
            target, sequence=999)
    elif fault == "unexpected_phase":
        records.append(FsdpEventRecord(
            rank=0, unit="layer0", phase="allreduce",
            sequence=per_rank, completed_at_seconds=1.0,
            bytes=1))
    elif fault == "unknown_rank":
        records.append(FsdpEventRecord(
            rank=99, unit="layer0",
            phase="all_gather_forward", sequence=0,
            completed_at_seconds=0.0, bytes=1))
    elif fault == "unknown_unit":
        records.append(FsdpEventRecord(
            rank=0, unit="never_declared",
            phase="all_gather_forward",
            sequence=per_rank, completed_at_seconds=0.0,
            bytes=1))
    elif fault == "wrong_bytes":
        records[0] = replace(
            records[0], bytes=records[0].bytes + 1)
    return audit_fsdp_events(request, policy, records)


def run_fsdp_shard_eval(seed=42, per_family=10):
    if per_family < 1:
        raise ValueError("per_family must be at least 1")
    families = {}
    for family in FAMILIES:
        rng = random.Random(f"{seed}:{family}")
        peak = {policy: [] for policy in FSDP_POLICIES}
        step = {policy: [] for policy in FSDP_POLICIES}
        exposed = {policy: [] for policy in FSDP_POLICIES}
        chosen = {policy: 0 for policy in FSDP_POLICIES}
        chosen_none = 0
        for _ in range(per_family):
            request = _request(family, rng)
            planner = FsdpPlanner(request)
            for policy in FSDP_POLICIES:
                plan = planner.plan(policy)
                peak[policy].append(
                    plan.peak_bytes_per_rank)
                step[policy].append(plan.step_seconds)
                exposed[policy].append(plan.exposed_seconds)
            choice = planner.compare(CONTRACT)
            if choice.chosen is None:
                chosen_none += 1
            else:
                chosen[choice.chosen] += 1
        families[family] = {
            "mean_peak_bytes_per_rank": {
                policy: sum(values) / len(values)
                for policy, values in peak.items()},
            "mean_step_seconds": {
                policy: sum(values) / len(values)
                for policy, values in step.items()},
            "mean_exposed_seconds": {
                policy: sum(values) / len(values)
                for policy, values in exposed.items()},
            "chosen_fraction": {
                policy: count / per_family
                for policy, count in chosen.items()},
            "chosen_none_fraction": chosen_none / per_family,
        }
    faults = {}
    for fault in FAULTS:
        rng = random.Random(f"{seed}:fault:{fault}")
        failed = 0
        named = 0
        for _ in range(per_family):
            audit = _fault_case(fault, rng)
            if audit.verdict == "fail":
                failed += 1
            if fault != "clean" and EXPECTED_KIND[fault] \
                    in audit.kinds():
                named += 1
        faults[fault] = {
            "failed_fraction": failed / per_family,
            "named_fraction": (named / per_family
                               if fault != "clean"
                               else None),
        }
    return {
        "seed": seed,
        "per_family": per_family,
        "families": families,
        "faults": faults,
    }


def format_report(report):
    lines = [
        "family peak_full_mb step_no_shard "
        "step_shard_grad_op step_full step_hybrid "
        "exposed_full chosen_full chosen_hybrid "
        "chosen_none",
    ]
    for family in FAMILIES:
        row = report["families"][family]
        step = row["mean_step_seconds"]
        lines.append(
            f"{family} "
            f"{row['mean_peak_bytes_per_rank']['full_shard'] / 1e6:.1f} "
            f"{step['no_shard']:.4f} "
            f"{step['shard_grad_op']:.4f} "
            f"{step['full_shard']:.4f} "
            f"{step['hybrid_shard']:.4f} "
            f"{row['mean_exposed_seconds']['full_shard']:.4f} "
            f"{row['chosen_fraction']['full_shard']:.4f} "
            f"{row['chosen_fraction']['hybrid_shard']:.4f} "
            f"{row['chosen_none_fraction']:.4f}")
    lines.append("fault failed named")
    for fault in FAULTS:
        row = report["faults"][fault]
        named = row["named_fraction"]
        lines.append(
            f"{fault} {row['failed_fraction']:.4f} "
            f"{'n/a' if named is None else f'{named:.4f}'}")
    return "\n".join(lines)
