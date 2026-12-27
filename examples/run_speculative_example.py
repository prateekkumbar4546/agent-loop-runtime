#!/usr/bin/env python3
"""Speculative decoding acceptance contracts, end to end.

Three draft and target pairings priced before deployment: a cheap
draft the target usually agrees with, the same draft after an
acceptance drop, and an expensive draft where a short draft length
is the difference between winning and losing. The acceptance rates
and cost ratios are placeholders for numbers measured on a real
serving stack; the planner does the arithmetic, not the measuring.
Nothing here touches a GPU.

Usage: python3 examples/run_speculative_example.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime import (
    AcceptanceContract,
    RoundRecord,
    SpeculativeConfig,
    SpeculativePlanner,
)


def describe(name, acceptance, draft_cost, verify_cost=1.0):
    choice = SpeculativePlanner.choose_draft_length(
        acceptance, draft_cost, verify_cost)
    break_even = SpeculativePlanner.break_even_acceptance(
        5, draft_cost, verify_cost)
    fixed = SpeculativePlanner.expected_speedup(
        SpeculativeConfig(5, acceptance, draft_cost, verify_cost))
    break_even_text = ("never" if break_even is None
                       else f"{break_even:.3f}")
    print(
        f"{name}: acceptance {acceptance:.2f}, draft cost "
        f"{draft_cost:.2f}, verify cost {verify_cost:.2f}")
    print(
        f"  draft length 5 expected speedup {fixed:.3f}, "
        f"break-even acceptance at length 5 is {break_even_text}")
    print(
        f"  best length {choice.draft_length} at expected speedup "
        f"{choice.expected_speedup:.3f}, beats plain decoding: "
        f"{choice.beats_plain_decoding}")


def main() -> int:
    describe("cheap draft, high agreement", 0.80, 0.10)
    describe("same draft, acceptance dropped", 0.25, 0.20)
    describe("expensive draft", 0.70, 0.50)
    describe("cheap draft, compute bound verify", 0.80, 0.10,
             verify_cost=2.5)

    contract = AcceptanceContract(
        min_acceptance_rate=0.5, min_speedup=1.05,
        max_wasted_draft_fraction=0.6, draft_cost_ratio=0.20)
    trace = [RoundRecord(drafted=5, accepted=accepted)
             for accepted in (1, 0, 2, 0, 1, 0, 3, 0, 1, 0)]
    report = contract.check(trace)
    print(
        f"contract on a weak trace: passed {report.passed}, "
        f"acceptance {report.acceptance_rate:.3f}, realised "
        f"speedup {report.realised_speedup:.3f}")
    for failure in report.failures:
        print(f"  failed clause: {failure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
