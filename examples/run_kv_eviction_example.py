#!/usr/bin/env python3
"""Attention sink KV eviction contracts, end to end.

Two batches of 1024 token sequences under a 128 token
budget. In the first, attention mass sits on the first
four tokens and the most recent 64, the sink and local
shape. In the second, 40 heavy tokens are scattered
through the middle and the sinks and recent window carry
little mass, so a policy that only protects positions
loses the tokens later queries return to. Mass shapes
are seeded scenario inputs, not measurements. Nothing
here touches a GPU.

Usage: python3 examples/run_kv_eviction_example.py
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime import (
    KV_EVICTION_POLICIES,
    KVEvictionContract,
    KVEvictionPlanner,
    KVEvictionRequest,
)

TOKENS = 1024
KV_BYTES_PER_TOKEN = 2 * 32 * 8 * 128 * 2


def normalised(weights):
    total = sum(weights)
    return tuple(round(weight / total, 8) for weight in weights)


def sink_and_local(rng):
    weights = [rng.uniform(0.5, 1.5) for _ in range(TOKENS)]
    for pos in range(4):
        weights[pos] += TOKENS * rng.uniform(0.80, 1.00)
    for pos in range(TOKENS - 64, TOKENS):
        weights[pos] += TOKENS * rng.uniform(0.048, 0.064)
    return normalised(weights)


def scattered_heavy(rng):
    weights = [rng.uniform(0.5, 1.5) for _ in range(TOKENS)]
    for pos in rng.sample(range(4, TOKENS - 64), 40):
        weights[pos] += TOKENS * rng.uniform(0.16, 0.24)
    for pos in range(4):
        weights[pos] += TOKENS * rng.uniform(0.016, 0.024)
    for pos in range(TOKENS - 64, TOKENS):
        weights[pos] += TOKENS * rng.uniform(0.004, 0.008)
    return normalised(weights)


def main() -> int:
    planner = KVEvictionPlanner(
        budget_tokens=128, sink_tokens=4, window_tokens=64)
    contract = KVEvictionContract(
        min_retained_mass_fraction=0.80,
        min_worst_request_retained_fraction=0.75,
        min_sink_retention_fraction=1.0,
        min_recent_retention_fraction=1.0,
        max_retained_token_fraction=0.20)
    for label, build in (
            ("sink and local mass", sink_and_local),
            ("scattered heavy hitters", scattered_heavy)):
        rng = random.Random(f"kv-eviction-example-{label}")
        requests = [
            KVEvictionRequest(
                f"sequence-{index}", build(rng),
                kv_bytes_per_token=KV_BYTES_PER_TOKEN)
            for index in range(4)
        ]
        print(f"batch: {label}, 1024 tokens, budget 128")
        print("policy | retained mass | sink kept | "
              "recent kept | largest evicted run | "
              "saved MiB | contract passed")
        for policy in KV_EVICTION_POLICIES:
            plan = planner.plan(requests, policy=policy)
            print(
                f"{policy} | "
                f"{plan.retained_mass_fraction:.4f} | "
                f"{plan.sink_retention_fraction:.2f} | "
                f"{plan.recent_retention_fraction:.2f} | "
                f"{plan.largest_evicted_run} | "
                f"{plan.saved_bytes / 1048576:.1f} | "
                f"{contract.check(plan).passed}")
        choice = planner.choose_policy(
            requests, contract=contract)
        print("chosen policy under contract: "
              f"{choice.policy if choice else None}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
