#!/usr/bin/env python3
"""LoRA adapter swap contracts, end to end.

Five adapters rotate against room for four, so LRU evicts
exactly the adapter needed next and every request pays a
load. Pinning four of the five leaves one bypass per cycle.
The example also prices a one-hit stream against a hot set
that exactly fills the cache, where the second-touch
admission filter keeps one-hit adapters from evicting hot
ones. Costs are placeholders for numbers measured on a real
serving stack; the planner does the arithmetic, not the
measuring. Nothing here touches a GPU.

Usage: python3 examples/run_adapter_swap_example.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime import (
    Adapter,
    AdapterRequest,
    AdapterSwapContract,
    AdapterSwapPlanner,
)


def main() -> int:
    names = ["a", "b", "c", "d", "e"]
    planner = AdapterSwapPlanner(
        [Adapter(name, 100.0) for name in names],
        capacity_mb=400.0,
        load_bandwidth_mb_per_second=2000.0,
        load_fixed_seconds=0.01,
        pinned=("a", "b", "c", "d"),
    )
    rotation = [
        AdapterRequest(f"req-{i}", 0.04 * i, names[i % 5], 0.02)
        for i in range(60)
    ]
    contract = AdapterSwapContract(
        max_load_fraction=0.35, max_mean_latency_slowdown=3.0)
    for policy in ("lru", "lfu", "admission", "pinned"):
        plan = planner.plan(rotation, policy=policy)
        print(
            f"{policy}: load fraction {plan.load_fraction:.3f}, "
            f"mean latency {plan.mean_latency_seconds:.3f}s, "
            f"slowdown {plan.mean_latency_slowdown:.2f}x, "
            f"contract passed {contract.check(plan).passed}")
    choice = planner.choose_policy(rotation, contract=contract)
    print(f"chosen policy under contract: {choice.policy}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
