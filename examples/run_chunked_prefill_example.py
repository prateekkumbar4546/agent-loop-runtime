#!/usr/bin/env python3
"""Chunked prefill scheduling, end to end.

Eight short requests are already decoding when four long
prompts arrive. The example plans the same batch unchunked
and at three token budgets, checks each plan against a
latency contract, and asks the planner to choose a budget
from candidates. The costs are placeholders for numbers
measured on a real serving stack; the planner does the
arithmetic, not the measuring. Nothing here touches a GPU.

Usage: python3 examples/run_chunked_prefill_example.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime import (
    ChunkedPrefillPlanner,
    LatencyContract,
    ServeRequest,
    StepCostModel,
)


def main() -> int:
    planner = ChunkedPrefillPlanner(
        StepCostModel(
            prefill_seconds_per_token=0.00002,
            decode_seconds_per_sequence=0.0005,
            chunk_overhead_seconds=0.001,
        ),
        max_running_sequences=16,
    )
    requests = [
        ServeRequest(f"decode-{i}", 0.0, 256, 128) for i in range(8)
    ] + [
        ServeRequest(f"long-{i}", 0.05 * i, 8192, 64) for i in range(4)
    ]
    contract = LatencyContract(
        max_time_to_first_token_seconds=1.0,
        max_inter_token_seconds=0.02,
    )

    plans = [("unchunked", planner.plan(requests, policy="unchunked"))]
    for budget in (64, 512, 2048):
        plans.append((
            f"budget {budget}",
            planner.plan(requests, policy="chunked",
                         token_budget_per_step=budget),
        ))
    for name, plan in plans:
        report = contract.check(plan)
        print(
            f"{name}: max gap {plan.max_inter_token_seconds:.4f}s, "
            f"max TTFT {plan.max_time_to_first_token_seconds:.3f}s, "
            f"makespan {plan.makespan_seconds:.3f}s, "
            f"contract passed {report.passed}")
        for failure in report.failures[:2]:
            print(f"  failed clause: {failure}")

    choice = planner.choose_token_budget(
        requests, [64, 128, 256, 512, 1024, 2048], contract=contract)
    print(f"chosen budget: {choice.token_budget_per_step}")
    for budget, makespan, passed in choice.scored:
        print(f"  budget {budget}: makespan {makespan:.3f}s, "
              f"contract passed {passed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
