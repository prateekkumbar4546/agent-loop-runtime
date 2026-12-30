#!/usr/bin/env python3
"""Paged block table fork safety, end to end.

One parent sequence with a partial tail block forks into
eight branches that append different tokens, the beam
search shape. Copy-on-write copies only the shared tail
block per branch, eager copy pays the whole prefix per
branch, and shared mutable writing corrupts branches
without raising any error. A second workload forks at an
exact block boundary, where even the unsafe mode corrupts
nothing, which is how a missing guard hides from a test
suite. Shapes are placeholders for a real serving trace;
the planner does the accounting, not the measuring.
Nothing here touches a GPU.

Usage: python3 examples/run_paged_blocks_example.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime import (
    BlockOperation,
    PagedBlockContract,
    PagedBlockPlanner,
)


def branch_operations(parent_tokens: int) -> list[BlockOperation]:
    operations = [BlockOperation(
        "create", "parent", tokens=tuple(range(parent_tokens)))]
    for branch in range(8):
        operations.append(BlockOperation(
            "fork", f"branch-{branch}", source_id="parent"))
    for branch in range(8):
        operations.append(BlockOperation(
            "append", f"branch-{branch}",
            tokens=tuple(100_000 + branch * 1_000 + i
                         for i in range(64))))
    return operations


def main() -> int:
    planner = PagedBlockPlanner(total_blocks=1024, block_tokens=16)
    contract = PagedBlockContract(
        max_corrupted_sequences=0,
        max_leaked_blocks=0,
        max_tokens_copied=4096,
        max_allocation_failure_fraction=0.05)
    for label, parent_tokens in (
            ("partial tail fork", 1032), ("full tail fork", 1024)):
        operations = branch_operations(parent_tokens)
        for mode in ("copy_on_write", "eager_copy", "shared_mutable"):
            plan = planner.plan(operations, mode=mode)
            print(
                f"{label}, {mode}: corrupted "
                f"{plan.corrupted_sequences}, tokens copied "
                f"{plan.tokens_copied}, peak blocks "
                f"{plan.peak_used_blocks}, contract passed "
                f"{contract.check(plan).passed}")
        choice = planner.choose_mode(operations, contract=contract)
        print(f"{label}: chosen mode under contract: {choice.mode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
