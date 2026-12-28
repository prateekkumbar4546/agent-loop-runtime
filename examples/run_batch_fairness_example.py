#!/usr/bin/env python3
"""Continuous batching admission fairness contracts, end to end.

Four slots, one low tier request arriving just after the batch
fills, then a sustained higher tier stream that keeps the batch
full. Strict priority and shortest-first both leave the low
tier request waiting until the stream ends, with the best mean
slowdown on the page. Arrival order admits it first and pays
in mean slowdown. Aging caps its wait near the promotion
bound, the tier gap times the aging interval, after which
fresh arrivals stop passing it. The example also prices the
aging harm case: low tier requests that queued long enough to
age past a fresh urgent tier are admitted ahead of it. Shapes
are placeholders for a real serving trace; the planner does
the accounting, not the measuring. Nothing here touches a GPU.

Usage: python3 examples/run_batch_fairness_example.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime import (
    BatchFairnessContract,
    BatchFairnessPlanner,
    BatchRequest,
)


def main() -> int:
    planner = BatchFairnessPlanner(
        max_running=4, aging_interval_steps=25.0)
    requests = [
        BatchRequest(f"fill-{i}", "tenant-a", 0, 20, 2)
        for i in range(4)]
    requests.append(BatchRequest("victim", "tenant-b", 1, 40, 0))
    requests.extend(
        BatchRequest(f"high-{i}", "tenant-a", 5 * (i + 1), 20, 2)
        for i in range(80))
    contract = BatchFairnessContract(
        max_wait_steps=120, max_overtakes=40,
        min_jain_index=0.70, max_mean_slowdown=5.0)
    print(f"promotion bound steps: "
          f"{planner.promotion_bound_steps(requests):.0f}")
    for policy in ("fcfs", "shortest", "priority", "aging"):
        plan = planner.plan(requests, policy=policy)
        print(
            f"{policy}: max wait {plan.max_wait_steps}, "
            f"max overtakes {plan.max_overtakes}, "
            f"mean slowdown {plan.mean_slowdown:.3f}, "
            f"jain {plan.jain_index:.3f}, "
            f"contract passed {contract.check(plan).passed}")
    choice = planner.choose_policy(requests, contract=contract)
    print(f"chosen policy under contract: {choice.policy}")

    burst = [
        BatchRequest(f"low-{i}", "tenant-a", i % 30, 60, 0)
        for i in range(60)]
    burst.extend(
        BatchRequest(f"urgent-{i}", "tenant-b", 200 + i, 20, 3)
        for i in range(12))
    for policy in ("priority", "aging"):
        plan = planner.plan(burst, policy=policy)
        print(
            f"burst {policy}: urgent mean wait "
            f"{plan.mean_wait_by_priority[3]:.0f}, "
            f"max wait {plan.max_wait_steps}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
