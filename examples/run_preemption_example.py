#!/usr/bin/env python3
"""KV cache preemption recovery, end to end.

One low-priority sequence decodes beside a stream of shorter
high-priority arrivals against a tight token capacity. Growth
pushes the running set past capacity, the low-priority
sequence is preempted, resumes into the same pressure, and is
preempted again. The example prices recompute against swap,
plans both policies and the per-victim cheapest choice, then
turns on the anti-thrash resume guard. The costs are
placeholders for numbers measured on a real serving stack;
the planner does the arithmetic, not the measuring. Nothing
here touches a GPU.

Usage: python3 examples/run_preemption_example.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime import (
    PreemptionPlanner,
    RecoveryContract,
    RecoveryCostModel,
    RunningSequence,
)


def main() -> int:
    model = RecoveryCostModel(
        recompute_seconds_per_token=20e-6,
        swap_bandwidth_bytes_per_second=16e9,
        kv_bytes_per_token=64 * 1024,
        swap_fixed_seconds=0.05,
    )
    planner = PreemptionPlanner(
        model, capacity_tokens=2800, decode_seconds_per_step=0.0005)
    requests = [RunningSequence("low", 0.0, 800, 1800, priority=0)]
    requests += [
        RunningSequence(f"hi-{i}", 0.12 * i, 1450, 310, priority=1)
        for i in range(10)
    ]
    contract = RecoveryContract(max_preemptions_per_sequence=2)

    crossing = model.break_even_context_tokens()
    print(f"break-even context: {crossing:.0f} tokens; below it "
          f"recompute is cheaper, above it swap is")
    for policy in ("recompute", "swap", "cheapest"):
        plan = planner.plan(requests, policy=policy)
        report = contract.check(plan)
        print(
            f"{policy}: makespan {plan.makespan_seconds:.3f}s, "
            f"preemptions {plan.total_preemptions}, "
            f"recovery {plan.total_recovery_seconds:.3f}s, "
            f"contract passed {report.passed}")
    guarded = planner.plan(requests, policy="cheapest",
                           thrash_guard_after=2)
    print(
        f"cheapest with thrash guard after 2: makespan "
        f"{guarded.makespan_seconds:.3f}s, preemptions "
        f"{guarded.total_preemptions}, recovery "
        f"{guarded.total_recovery_seconds:.3f}s, contract passed "
        f"{contract.check(guarded).passed}")
    choice = planner.choose_policy(
        requests, ["recompute", "swap", "cheapest"],
        contract=contract, thrash_guard_after=2)
    print(f"chosen policy under contract and guard: {choice.policy}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
