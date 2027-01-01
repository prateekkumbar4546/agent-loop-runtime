#!/usr/bin/env python3
"""Data parallel gradient bucket example.

Two branches interleaved in registration order: the odd
parameters carry large gradients that become ready
early, the even ones small gradients that become ready
late. Reverse registration buckets pair each early
gradient with a late one, so the large early gradients
wait in the bucket until backward is nearly done.
Ready order buckets group the early gradients together
and their communication hides behind the rest of
backward. A second pass shows an unused branch
parameter blocking its bucket with detection off, then
audits clean recorded launches and the same records
with the launch order swapped on one rank.
"""

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime.ddp_buckets import (
    BucketLaunchRecord,
    DdpBucketContract,
    DdpBucketPlanner,
    DdpBucketRequest,
    DdpParameter,
    audit_bucket_launches,
)

MIB = 1024 * 1024


def main() -> int:
    parameters = []
    for index in range(12):
        if index % 2:
            parameters.append(DdpParameter(
                name=f"branch_a_{index}",
                size_bytes=6 * MIB,
                ready_times=(0.02 + 0.01 * index,) * 4))
        else:
            parameters.append(DdpParameter(
                name=f"branch_b_{index}",
                size_bytes=2 * MIB,
                ready_times=(0.19,) * 4))
    request = DdpBucketRequest(
        parameters=tuple(parameters),
        world_size=4,
        bucket_cap_bytes=8 * MIB,
        bandwidth_bytes_per_second=2.0e9,
        latency_seconds=100e-6,
    )
    planner = DdpBucketPlanner(request)
    contract = DdpBucketContract(
        max_exposed_seconds=0.015,
        max_blocked_buckets=0,
        max_bucket_count=10)
    choice = planner.compare(contract)
    for report in choice.reports:
        plan = report.plan
        print(f"{plan.policy}: buckets "
              f"{plan.bucket_count}, exposed "
              f"{plan.exposed_seconds:.4f}s, overlap "
              f"{plan.overlap_fraction:.4f}, passes "
              f"{report.passes}")
    print(f"chosen: {choice.chosen}")

    unused = DdpBucketRequest(
        parameters=(
            DdpParameter("branch", MIB,
                         (0.05, None, 0.05, 0.05)),
            DdpParameter("main", MIB, (0.10,) * 4),
        ),
        world_size=4,
        bucket_cap_bytes=8 * MIB,
        bandwidth_bytes_per_second=2.0e9,
    )
    plan = DdpBucketPlanner(unused).plan("per_parameter")
    print(f"unused parameter, detection off: blocked "
          f"buckets {plan.blocked_buckets}, exposed "
          f"{plan.exposed_seconds}")
    detected = replace(unused, find_unused_parameters=True)
    plan = DdpBucketPlanner(detected).plan("per_parameter")
    print(f"unused parameter, detection on: blocked "
          f"buckets {plan.blocked_buckets}, exposed "
          f"{plan.exposed_seconds:.4f}s")

    plan = planner.plan("ready_order")
    order = sorted(
        range(plan.bucket_count),
        key=lambda i: (plan.collective_ready_times[i], i))
    sequence = {bucket: position
                for position, bucket in enumerate(order)}
    records = [
        BucketLaunchRecord(
            rank=rank, bucket=bucket,
            sequence=sequence[bucket],
            launched_at_seconds=plan.per_rank_ready_times[
                bucket][rank],
            bytes=plan.bucket_bytes[bucket])
        for bucket in range(plan.bucket_count)
        for rank in range(request.world_size)]
    audit = audit_bucket_launches(
        request, "ready_order", records)
    print(f"clean records: {audit.verdict}")
    broken = [
        replace(r, sequence=1 - r.sequence)
        if r.rank == 1 and r.sequence < 2 else r
        for r in records]
    audit = audit_bucket_launches(
        request, "ready_order", broken)
    print(f"launch order swapped on rank 1: "
          f"{audit.verdict}")
    for finding in audit.findings[:3]:
        print(f"  rank {finding.rank} {finding.kind}: "
              f"{finding.detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
