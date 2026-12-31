#!/usr/bin/env python3
"""Tensor parallel KV shard example.

A grouped query shape with 4 KV heads on 8 ranks has no
even split. The example prices uneven, padded, and
replicated shards under one contract, then audits clean
rank reports and one report set with a stale epoch and a
diverged replica checksum.
"""

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime.tp_shard import (
    RankReport,
    TPShardContract,
    TPShardPlanner,
    TPShardRequest,
    verify_rank_reports,
)


def main() -> int:
    planner = TPShardPlanner(contract=TPShardContract(
        max_load_imbalance=1.10,
        max_wasted_slot_fraction=0.10,
        max_replication_overhead_fraction=1.00,
        max_idle_ranks=0,
    ))
    request = TPShardRequest(
        kv_heads=4, tp_degree=8, layers=32, head_dim=128,
        dtype_bytes=2, tokens=16384)
    choice = planner.choose_policy(request)
    for entry in choice.report.planned:
        plan = entry.plan
        print(
            f"{plan.policy}: imbalance "
            f"{plan.load_imbalance:.2f}, wasted "
            f"{plan.wasted_slot_fraction:.2f}, replication "
            f"{plan.replication_overhead_fraction:.2f}, idle "
            f"{plan.idle_ranks}, max rank KV bytes "
            f"{plan.max_rank_kv_bytes}, broken "
            f"{entry.broken_bounds or 'none'}")
    print(f"chosen: {choice.policy}")
    plan = planner.plan(request, "replicate")
    reports = [
        RankReport(
            rank=shard.rank, epoch=3,
            head_ids=tuple(shard.head_ids),
            checksums={h: f"head{h}-v1"
                       for h in shard.head_ids},
            seq_lens={"seq0": 4096, "seq1": 1024})
        for shard in plan.ranks
    ]
    clean = verify_rank_reports(plan, reports, expected_epoch=3)
    print(f"clean reports: {clean.verdict}, "
          f"replicated heads checked "
          f"{clean.replicated_heads_checked}")
    stale = list(reports)
    checksums = dict(stale[5].checksums)
    checksums[stale[5].head_ids[0]] = "stale-copy"
    stale[5] = replace(stale[5], epoch=2, checksums=checksums)
    bad = verify_rank_reports(plan, stale, expected_epoch=3)
    print(f"stale rank 5: {bad.verdict} {bad.violations}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
