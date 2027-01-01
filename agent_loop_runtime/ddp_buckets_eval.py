"""Seeded eval for data parallel gradient bucket contracts.

Each family is a stated parameter shape, not a
measurement from a training run: uniform layers whose
gradients become ready in reverse registration order,
shared and branch parameters that become ready early
despite late registration, many small parameters where
per collective latency dominates, a conditional branch
whose parameters are unused on some ranks, and one
large embedding whose gradient arrives late. The
contract bounds exposed communication and blocked
buckets, and policy choice picks the passing policy
with the lowest exposed time.

A second seeded pass injects one named fault at a time
into clean recorded bucket launches and counts how
often the audit fails with the expected finding kind.
Faults are synthetic corruptions of the record, not
observations from a training cluster.
"""

from __future__ import annotations

import random
from dataclasses import replace

from .ddp_buckets import (
    DDP_BUCKET_POLICIES,
    BucketLaunchRecord,
    DdpBucketContract,
    DdpBucketPlanner,
    DdpBucketRequest,
    DdpParameter,
    audit_bucket_launches,
)

FAMILIES = (
    "uniform_layers",
    "skewed_ready",
    "many_small",
    "unused_branch",
    "large_embedding",
)
WORLD = 4
CAP_BYTES = 8 * 1024 * 1024
BANDWIDTH = 2.0e9
LATENCY = 100e-6
CONTRACT = DdpBucketContract(
    max_exposed_seconds=0.010,
    max_blocked_buckets=0,
    max_bucket_count=20,
)
FAULTS = (
    "clean",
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
EXPECTED_KIND = {name: name for name in FAULTS
                 if name != "clean"}


def _jitter(rng, base):
    return tuple(
        base * rng.uniform(0.95, 1.05) for _ in range(WORLD))


def _request(family, rng):
    parameters = []
    if family == "many_small":
        count = 120
        for index in range(count):
            # Gradients bunch near the end of backward,
            # so per collective latency cannot hide.
            ready = 0.195 + 0.005 * (count - index) / count
            parameters.append(DdpParameter(
                name=f"p{index}",
                size_bytes=rng.randint(8, 64) * 1024,
                ready_times=_jitter(rng, ready)))
    elif family == "large_embedding":
        parameters.append(DdpParameter(
            name="embedding",
            size_bytes=64 * 1024 * 1024,
            ready_times=_jitter(rng, 0.19)))
        for index in range(23):
            ready = 0.18 * (23 - index) / 23
            parameters.append(DdpParameter(
                name=f"layer{index}",
                size_bytes=rng.randint(2, 6) * 1024 * 1024,
                ready_times=_jitter(rng, ready)))
    else:
        count = 24
        for index in range(count):
            if family == "skewed_ready" and index % 2:
                # Two branches interleaved in registration
                # order: odd parameters are ready early,
                # even ones late, so reverse registration
                # buckets pair early gradients with late
                # ones and hold them hostage.
                ready = 0.02 + 0.005 * index
            elif family == "skewed_ready":
                ready = 0.185 + 0.0005 * index
            else:
                ready = 0.20 * (count - index) / count
            ready_times = list(_jitter(rng, ready))
            if family == "unused_branch" and index >= 20:
                for rank in range(WORLD):
                    if rng.random() < 0.5:
                        ready_times[rank] = None
                if all(t is not None for t in ready_times):
                    ready_times[rng.randrange(WORLD)] = None
            if family == "skewed_ready":
                # The early branch carries the large
                # parameters, so holding them hostage in
                # a late bucket is expensive.
                size = (6 if index % 2 else 2) * 1024 * 1024
            else:
                size = rng.randint(2, 6) * 1024 * 1024
            parameters.append(DdpParameter(
                name=f"layer{index}",
                size_bytes=size,
                ready_times=tuple(ready_times)))
    return DdpBucketRequest(
        parameters=tuple(parameters),
        world_size=WORLD,
        bucket_cap_bytes=CAP_BYTES,
        bandwidth_bytes_per_second=BANDWIDTH,
        latency_seconds=LATENCY,
        find_unused_parameters=(family == "unused_branch"),
    )


def _clean_records(request, policy="ready_order"):
    plan = DdpBucketPlanner(request).plan(policy)
    order = sorted(
        range(plan.bucket_count),
        key=lambda i: (
            plan.collective_ready_times[i]
            if plan.collective_ready_times[i] is not None
            else float("inf"), i))
    sequence = {bucket: position
                for position, bucket in enumerate(order)}
    records = []
    for bucket in range(plan.bucket_count):
        for rank in range(request.world_size):
            ready = plan.per_rank_ready_times[bucket][rank]
            if ready is None:
                continue
            records.append(BucketLaunchRecord(
                rank=rank, bucket=bucket,
                sequence=sequence[bucket],
                launched_at_seconds=ready,
                bytes=plan.bucket_bytes[bucket]))
    return plan, records


def _fault_case(fault, rng):
    request = _request("uniform_layers", rng)
    if fault == "launched_blocked_bucket":
        parameters = list(request.parameters)
        last = parameters[-1]
        ready = list(last.ready_times)
        ready[1] = None
        parameters[-1] = replace(
            last, ready_times=tuple(ready))
        request = replace(
            request, parameters=tuple(parameters),
            find_unused_parameters=False)
    plan, records = _clean_records(request)
    records = list(records)
    if fault == "clean":
        pass
    elif fault == "duplicate_launch":
        records.append(records[0])
    elif fault == "duplicate_sequence":
        target = next(r for r in records
                      if r.rank == 1 and r.sequence == 1)
        records[records.index(target)] = replace(
            target, sequence=0)
    elif fault == "launched_blocked_bucket":
        blocked = plan.blocked_buckets[0]
        records.append(BucketLaunchRecord(
            rank=1, bucket=blocked,
            sequence=plan.bucket_count,
            launched_at_seconds=plan.backward_end_seconds,
            bytes=plan.bucket_bytes[blocked]))
    elif fault == "missing_launch":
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
    elif fault == "premature_launch":
        target = max(records,
                     key=lambda r: r.launched_at_seconds)
        records[records.index(target)] = replace(
            target,
            launched_at_seconds=target.launched_at_seconds
            / 2.0)
    elif fault == "sequence_gap":
        target = next(r for r in records
                      if r.rank == 2
                      and r.sequence == plan.bucket_count - 1)
        records[records.index(target)] = replace(
            target, sequence=99)
    elif fault == "unknown_bucket":
        records.append(BucketLaunchRecord(
            rank=0, bucket=999, sequence=99,
            launched_at_seconds=0.0, bytes=1))
    elif fault == "unknown_rank":
        records.append(BucketLaunchRecord(
            rank=99, bucket=0, sequence=0,
            launched_at_seconds=0.0,
            bytes=plan.bucket_bytes[0]))
    elif fault == "wrong_bytes":
        records[0] = replace(
            records[0], bytes=records[0].bytes + 1)
    audit = audit_bucket_launches(
        request, "ready_order", records)
    return audit


def run_ddp_buckets_eval(seed=42, per_family=10):
    if per_family < 1:
        raise ValueError("per_family must be at least 1")
    families = {}
    for family in FAMILIES:
        rng = random.Random(f"{seed}:{family}")
        exposed = {policy: [] for policy in DDP_BUCKET_POLICIES}
        buckets = {policy: [] for policy in DDP_BUCKET_POLICIES}
        blocked = {policy: 0 for policy in DDP_BUCKET_POLICIES}
        chosen = {policy: 0 for policy in DDP_BUCKET_POLICIES}
        chosen_none = 0
        for _ in range(per_family):
            request = _request(family, rng)
            planner = DdpBucketPlanner(request)
            for policy in DDP_BUCKET_POLICIES:
                plan = planner.plan(policy)
                buckets[policy].append(plan.bucket_count)
                blocked[policy] += len(plan.blocked_buckets)
                if plan.exposed_seconds is not None:
                    exposed[policy].append(
                        plan.exposed_seconds)
            choice = planner.compare(CONTRACT)
            if choice.chosen is None:
                chosen_none += 1
            else:
                chosen[choice.chosen] += 1
        families[family] = {
            "mean_exposed_seconds": {
                policy: (sum(values) / len(values)
                         if values else None)
                for policy, values in exposed.items()},
            "mean_bucket_count": {
                policy: sum(values) / len(values)
                for policy, values in buckets.items()},
            "blocked_buckets": blocked,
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
        "family exposed_reverse exposed_ready "
        "exposed_single exposed_per_param buckets_ready "
        "chosen_ready chosen_none",
    ]
    for family in FAMILIES:
        row = report["families"][family]
        exposed = row["mean_exposed_seconds"]

        def show(policy):
            value = exposed[policy]
            return "blocked" if value is None \
                else f"{value:.4f}"
        lines.append(
            f"{family} {show('reverse_registration')} "
            f"{show('ready_order')} "
            f"{show('single_bucket')} "
            f"{show('per_parameter')} "
            f"{row['mean_bucket_count']['ready_order']:.1f} "
            f"{row['chosen_fraction']['ready_order']:.4f} "
            f"{row['chosen_none_fraction']:.4f}")
    lines.append("fault failed named")
    for fault in FAULTS:
        row = report["faults"][fault]
        named = row["named_fraction"]
        lines.append(
            f"{fault} {row['failed_fraction']:.4f} "
            f"{'n/a' if named is None else f'{named:.4f}'}")
    return "\n".join(lines)
