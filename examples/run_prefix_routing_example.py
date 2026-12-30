#!/usr/bin/env python3
"""Prefix-aware routing across replicas, end to end.

Four replicas each hold part of a prefix set, and one
hot 2048 token prefix lives on replica-0 only. About
seven requests in ten share the hot prefix and arrive
fast enough to queue. Pure cache affinity keeps a
perfect hit rate by pinning those requests to replica-0,
and p95 latency pays for it. Bounded affinity gives up
a little hit rate planting the hot prefix on the other
replicas and keeps the queue short. Round robin and
least loaded spread the load but recompute colder
prefixes on replicas that never held them. Shapes are
placeholders for a real serving trace; the planner does
the accounting, not the measuring. Nothing here touches
a GPU.

Usage: python3 examples/run_prefix_routing_example.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime import (
    ROUTING_POLICIES,
    PrefixRoutingContract,
    PrefixRoutingPlanner,
    Replica,
    RoutingRequest,
)


def build_planner() -> PrefixRoutingPlanner:
    seeds = [
        [("hot", 2048)] + [(f"prefix-{j}", 1024) for j in range(3)],
        [(f"prefix-{j}", 1024) for j in range(3, 7)],
        [(f"prefix-{j}", 1024) for j in range(7, 11)],
        [(f"prefix-{j}", 1024) for j in range(11, 14)],
    ]
    replicas = [
        Replica(f"replica-{index}", 8192, 20_000,
                initial_prefixes=tuple(seeds[index]))
        for index in range(4)
    ]
    return PrefixRoutingPlanner(
        replicas, bounded_affinity_slack_tokens=1024,
        latency_slo_seconds=0.25)


def build_requests() -> list[RoutingRequest]:
    requests = []
    cold = 0
    for index in range(300):
        if index % 10 < 7:
            prefix_id, prefix_tokens = "hot", 2048
        else:
            prefix_id = f"prefix-{cold % 14}"
            prefix_tokens = 1024
            cold += 1
        requests.append(RoutingRequest(
            f"request-{index}", index * 0.004, prefix_id,
            prefix_tokens, 256))
    return requests


def main() -> int:
    planner = build_planner()
    requests = build_requests()
    contract = PrefixRoutingContract(
        min_hit_token_fraction=0.80,
        max_p95_latency_seconds=0.25,
        max_replica_share=0.50,
        max_stale_route_fraction=0.05)
    print("policy | hit fraction | prefill tokens | "
          "p95 latency s | max replica share | stale routes | "
          "contract passed")
    for policy in ROUTING_POLICIES:
        plan = planner.plan(requests, policy=policy)
        print(
            f"{policy} | {plan.hit_token_fraction:.3f} | "
            f"{plan.prefill_tokens_computed} | "
            f"{plan.p95_latency_seconds:.3f} | "
            f"{plan.max_replica_share:.3f} | "
            f"{plan.stale_routes} | "
            f"{contract.check(plan).passed}")
    choice = planner.choose_policy(requests, contract=contract)
    print(f"chosen policy under contract: {choice.policy}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
