#!/usr/bin/env python3
"""Mixture of experts routing contracts, end to end.

Two batches of 512 tokens over 8 experts, top 2 routing,
capacity factor 1.25. In the first batch most tokens want
expert 0 first, so the cap either drops them, reroutes
them, or leaves expert choice to pick who gets served. In
the second, tokens cluster on expert pairs and the load
spreads on its own. Score shapes are seeded scenario
inputs, not measurements. Nothing here touches a GPU.

Usage: python3 examples/run_moe_routing_example.py
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime import (
    MOE_ROUTING_POLICIES,
    MoERoutingContract,
    MoERoutingPlanner,
    MoERoutingRequest,
)

TOKENS = 512
EXPERTS = 8
ACTIVATION_BYTES_PER_SLOT = 4096 * 2 * 2


def hot_expert(rng):
    rows = []
    for _ in range(TOKENS):
        weights = [math.exp(rng.gauss(0.0, 0.5))
                   for _ in range(EXPERTS)]
        weights[0] *= 24.0
        rows.append(tuple(weights))
    return tuple(rows)


def topic_clusters(rng):
    rows = []
    for _ in range(TOKENS):
        weights = [math.exp(rng.gauss(0.0, 0.5))
                   for _ in range(EXPERTS)]
        cluster = rng.randrange(EXPERTS // 2)
        weights[2 * cluster] *= 12.0
        weights[2 * cluster + 1] *= 8.0
        rows.append(tuple(weights))
    return tuple(rows)


def main() -> int:
    planner = MoERoutingPlanner(top_k=2, capacity_factor=1.25)
    contract = MoERoutingContract(
        min_gate_mass_retained_fraction=0.80,
        max_dropped_slot_fraction=0.05,
        max_unserved_token_fraction=0.02,
        max_load_imbalance=1.40,
        max_padded_slot_fraction=0.30,
        max_assigned_slot_fraction=1.05,
        max_aux_load_balancing_loss=1.50)
    for label, build in (
            ("hot expert", hot_expert),
            ("topic clusters", topic_clusters)):
        rng = random.Random(f"moe-routing-example-{label}")
        requests = [
            MoERoutingRequest(
                f"batch-{index}", build(rng),
                activation_bytes_per_slot=(
                    ACTIVATION_BYTES_PER_SLOT))
            for index in range(2)
        ]
        print(f"batch: {label}, 512 tokens, 8 experts, top 2")
        print("policy | gate mass | dropped | unserved | "
              "imbalance | padded | aux loss | "
              "contract passed")
        for policy in MOE_ROUTING_POLICIES:
            plan = planner.plan(requests, policy=policy)
            print(
                f"{policy} | "
                f"{plan.gate_mass_retained_fraction:.4f} | "
                f"{plan.dropped_slot_fraction:.4f} | "
                f"{plan.unserved_token_fraction:.4f} | "
                f"{plan.worst_load_imbalance:.2f} | "
                f"{plan.padded_slot_fraction:.4f} | "
                f"{plan.aux_load_balancing_loss:.4f} | "
                f"{contract.check(plan).passed}")
        choice = planner.choose_policy(
            requests, contract=contract)
        print("chosen policy under contract: "
              f"{choice.policy if choice else None}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
