#!/usr/bin/env python3
"""Fully sharded data parallel example.

Twenty four uniform layers on eight ranks. Replicated
state peaks above three gigabytes per rank, full
sharding fits a 600 MiB cap, and hybrid sharding fits
neither the cap nor the speed of the layout that does.
A second pass drops compute per layer until gathers
cannot hide, shows prefetch depth moving cost between
exposed time and resident memory, and audits clean
recorded collectives plus the same records with one
gather completing after its forward compute started.
"""

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime.fsdp_shard import (
    FsdpContract,
    FsdpPlanner,
    FsdpRequest,
    FsdpUnit,
    audit_fsdp_events,
)
from agent_loop_runtime.fsdp_shard_eval import _clean_records

MIB = 1024 * 1024


def make_request(forward=0.004, backward=0.008, **overrides):
    units = tuple(
        FsdpUnit(f"layer{index}", 8_000_000, forward,
                 backward, activation_bytes=4 * MIB)
        for index in range(24))
    values = dict(
        units=units,
        world_size=8,
        bandwidth_bytes_per_second=10.0e9,
        latency_seconds=20e-6,
        hybrid_group_size=4,
    )
    values.update(overrides)
    return FsdpRequest(**values)


def main() -> int:
    request = make_request()
    planner = FsdpPlanner(request)
    contract = FsdpContract(
        max_peak_bytes_per_rank=600 * MIB,
        max_exposed_seconds=0.010)
    choice = planner.compare(contract)
    for report in choice.reports:
        plan = report.plan
        print(f"{plan.policy}: peak "
              f"{plan.peak_bytes_per_rank / 1e6:.1f} MB, "
              f"step {plan.step_seconds:.4f}s, exposed "
              f"{plan.exposed_seconds:.4f}s, passes "
              f"{report.passes}")
    print(f"chosen: {choice.chosen}")

    light = make_request(forward=0.0005, backward=0.001)
    for depth in (0, 1, 3):
        plan = FsdpPlanner(replace(
            light, prefetch_depth=depth)).plan("full_shard")
        print(f"compute light, prefetch depth {depth}: "
              f"peak {plan.peak_bytes_per_rank / 1e6:.1f} "
              f"MB, exposed {plan.exposed_seconds:.4f}s")
    plan = FsdpPlanner(replace(
        light, reshard_after_forward=False)).plan(
            "full_shard")
    print(f"compute light, no reshard: peak "
          f"{plan.peak_bytes_per_rank / 1e6:.1f} MB, "
          f"exposed {plan.exposed_seconds:.4f}s")

    plan, records = _clean_records(request)
    audit = audit_fsdp_events(request, "full_shard", records)
    print(f"clean records: {audit.verdict}")
    planned = plan.units[5]
    broken = [
        replace(r, completed_at_seconds=(
            planned.forward_start_seconds + 0.01))
        if r.rank == 0 and r.unit == "layer5"
        and r.phase == "all_gather_forward" else r
        for r in records]
    audit = audit_fsdp_events(request, "full_shard", broken)
    print(f"one gather late on rank 0: {audit.verdict}")
    for finding in audit.findings[:3]:
        print(f"  rank {finding.rank} {finding.kind}: "
              f"{finding.detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
