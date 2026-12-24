#!/usr/bin/env python3
"""Run the three example tasks and print status, answer, and usage."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime import AgentLoop, Budget
from agent_loop_runtime.examples import all_examples
from agent_loop_runtime.trace import replay_trace
from agent_loop_runtime.examples import (
    make_data_cleaning,
    make_research,
    make_ticket_triage,
)

FACTORIES = {
    "data_cleaning": make_data_cleaning,
    "research_synthesis": make_research,
    "ticket_triage": make_ticket_triage,
}


def main() -> int:
    for bundle in all_examples():
        loop = AgentLoop(
            model=bundle.model,
            registry=bundle.registry,
            budget=Budget(max_steps=30),
        )
        result = loop.run(bundle.task)
        print(f"[{bundle.family}] status={result.status} "
              f"stop={result.stop_reason} steps={result.usage.steps} "
              f"tokens={result.usage.tokens} cost=${result.usage.cost_usd:.6f}")
        print(f"  answer: {result.answer}")
        fresh = FACTORIES[bundle.family]()
        replay = replay_trace(result.trace, fresh.registry)
        print(f"  replay: {replay.matched} matched, {replay.mismatched} mismatched")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
