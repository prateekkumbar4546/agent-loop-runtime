#!/usr/bin/env python3
"""Context parallel ring attention example.

A 128k causal sequence on eight ranks. A contiguous cut
gives the last rank 1.875 times the mean causal pairs
and leaves 28 ring steps fully masked, a zigzag cut
balances pairs exactly, and a striped cut balances
pairs but pays range overhead on every block it owns.
A second pass drops the link bandwidth until forwarding
cannot hide behind compute, and audits clean recorded
ring steps plus the same records with one rank
restarting its query positions at zero.
"""

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime.context_parallel import (
    ContextParallelContract,
    ContextParallelPlanner,
    ContextParallelRequest,
    audit_context_parallel_steps,
)
from agent_loop_runtime.context_parallel_eval import (
    _clean_records,
)


def make_request(**overrides):
    values = dict(
        seq_len=131072,
        cp_size=8,
        num_layers=32,
        kv_heads=8,
        head_dim=128,
        compute_pairs_per_second=5.0e11,
        bandwidth_bytes_per_second=200.0e9,
        activation_bytes_per_token_per_layer=4096,
        range_overhead_seconds=2e-6,
    )
    values.update(overrides)
    return ContextParallelRequest(**values)


def main() -> int:
    request = make_request()
    planner = ContextParallelPlanner(request)
    contract = ContextParallelContract(
        max_imbalance_ratio=1.35, max_masked_steps=0)
    choice = planner.compare(contract)
    for report in choice.reports:
        plan = report.plan
        print(f"{plan.policy}: imbalance "
              f"{plan.imbalance_ratio:.3f}, masked steps "
              f"{plan.masked_steps}, step "
              f"{plan.step_seconds:.4f}s, exposed "
              f"{plan.exposed_seconds:.4f}s, peak "
              f"{plan.peak_bytes_per_rank / 1e9:.2f} GB, "
              f"passes {report.passes}")
    print(f"chosen: {choice.chosen}")

    slow = ContextParallelPlanner(make_request(
        bandwidth_bytes_per_second=25.0e9)).plan("zigzag")
    print(f"slow link zigzag: step {slow.step_seconds:.4f}s, "
          f"exposed {slow.exposed_seconds:.4f}s")

    _, records, merges = _clean_records(request)
    audit = audit_context_parallel_steps(
        request, "contiguous", records, merges)
    print(f"clean records: {audit.verdict}")
    broken = [
        replace(record, claimed_first_position=0)
        if record.rank == 3 and record.step == 0 else record
        for record in records]
    audit = audit_context_parallel_steps(
        request, "contiguous", broken, merges)
    print(f"rank 3 positions restarted at zero: "
          f"{audit.verdict}")
    for finding in audit.findings[:3]:
        print(f"  rank {finding.rank} {finding.kind}: "
              f"{finding.detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
