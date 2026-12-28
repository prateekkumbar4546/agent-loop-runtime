#!/usr/bin/env python3
"""Prefix KV cache reuse safety contracts, end to end.

Eight tenants share a public system segment and each uses the
same private slot name for its own account segment. Naive block
identity reuses the most and serves private state across
tenants. Blanket tenant isolation is safe but stops sharing
the public segment. Versioned identity shares the public part,
scopes the private part, and refuses stale content. The
example also prices a block lifetime shorter than the request
gap, where the guarded policy is safe and earns no reuse.
Shapes are placeholders for a real serving trace; the planner
does the accounting, not the measuring. Nothing here touches
a GPU.

Usage: python3 examples/run_prefix_reuse_example.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime import (
    PrefixReuseContract,
    PrefixReusePlanner,
    ReuseRequest,
    ReuseSegment,
)


def main() -> int:
    planner = PrefixReusePlanner(
        capacity_blocks=512, block_tokens=16, ttl_seconds=3600.0)
    requests = [
        ReuseRequest(
            f"req-{i}", f"tenant-{i % 8}", float(i),
            (ReuseSegment("system", 512),
             ReuseSegment("account", 256, "private")))
        for i in range(120)
    ]
    contract = PrefixReuseContract(
        max_fault_blocks=0, min_reuse_rate=0.40)
    for policy in ("naive", "tenant", "versioned", "guarded"):
        plan = planner.plan(requests, policy=policy)
        print(
            f"{policy}: reuse rate {plan.reuse_rate:.3f}, "
            f"fault blocks {plan.fault_blocks}, "
            f"contract passed {contract.check(plan).passed}")
    choice = planner.choose_policy(requests, contract=contract)
    print(f"chosen policy under contract: {choice.policy}")

    slow = PrefixReusePlanner(
        capacity_blocks=512, block_tokens=16, ttl_seconds=60.0)
    sparse = [
        ReuseRequest(
            f"sparse-{i}", "tenant-0", 90.0 * i,
            (ReuseSegment("system", 512),))
        for i in range(10)
    ]
    for policy in ("versioned", "guarded"):
        plan = slow.plan(sparse, policy=policy)
        print(
            f"sparse {policy}: reuse rate {plan.reuse_rate:.3f}, "
            f"expired fault blocks {plan.expired_blocks}, "
            f"expirations {plan.expirations}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
