#!/usr/bin/env python3
"""Prefill and decode disaggregation KV transfer, end to end.

Six bulk prompts from one tenant arrive together and fill
the shared link with key-value state, then interactive
requests stream in behind them. Arrival order leaves the
interactive tenant queued behind bulk transfers it cannot
preempt. Smallest-first, deadline ordering, and fair share
by bytes moved all move it ahead, and charge the wait to
the bulk tenant instead. The example also prices the slow
link case, where no ordering helps because the transfer
alone exceeds the budget and recomputing the prompt on the
decode worker is cheaper past the break-even length.
Shapes are placeholders for a real serving trace; the
planner does the accounting, not the measuring. Nothing
here touches a GPU.

Usage: python3 examples/run_kv_transfer_example.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime import (
    KVTransferContract,
    KVTransferPlanner,
    TransferRequest,
)


def main() -> int:
    planner = KVTransferPlanner(
        prefill_tokens_per_second=100_000,
        link_bytes_per_second=1_000_000_000,
        bytes_per_token=100_000,
        transfer_fixed_seconds=0.001,
        recompute_tokens_per_second=20_000,
        recompute_fixed_seconds=0.05)
    requests = [
        TransferRequest(f"bulk-{i}", "tenant-bulk", 0.0, 8000, 10.0)
        for i in range(6)]
    requests.extend(
        TransferRequest(f"interactive-{i}", "tenant-interactive",
                        0.2 + 0.5 * i, 500, 1.0)
        for i in range(12))
    contract = KVTransferContract(
        max_mean_ttft_seconds=2.0, max_deadline_miss_fraction=0.01)
    for policy in ("fcfs", "smallest", "deadline", "fair_share"):
        plan = planner.plan(requests, policy=policy)
        print(
            f"{policy}: mean ttft {plan.mean_ttft_seconds:.3f}s, "
            f"miss {plan.deadline_miss_fraction:.3f}, "
            f"interactive mean ttft "
            f"{plan.mean_ttft_by_tenant['tenant-interactive']:.3f}s, "
            f"contract passed {contract.check(plan).passed}")
    choice = planner.choose_policy(requests, contract=contract)
    print(f"chosen policy under contract: {choice.policy}")
    print(f"break-even prompt tokens, transfer versus recompute: "
          f"{planner.break_even_prompt_tokens():.0f}")

    slow = KVTransferPlanner(
        prefill_tokens_per_second=100_000,
        link_bytes_per_second=100_000_000,
        bytes_per_token=100_000,
        transfer_fixed_seconds=0.001,
        recompute_tokens_per_second=20_000,
        recompute_fixed_seconds=0.05)
    lone = [TransferRequest("lone", "tenant-a", 0.0, 4000, 1.0)]
    plan = slow.plan(lone, policy="deadline")
    print(
        f"slow link lone request: ttft {plan.mean_ttft_seconds:.3f}s, "
        f"slowdown {plan.mean_slowdown:.2f}, "
        f"cheaper mode at 4000 tokens: {slow.cheaper_mode(4000)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
