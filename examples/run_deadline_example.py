#!/usr/bin/env python3
"""Deadline budget propagation with a scripted clock.

The run has a 10 second budget with a 2 second cleanup reserve,
a 3 second cap per tool call, and a 0.5 second minimum slice.
The search handler is cooperative: it receives deadline_seconds
and does only as much of its 4 second job as the slice allows,
so two calls take slices of 3 and 3 seconds and the third takes
the 2 usable seconds that remain. The next search finds the
usable time spent and is denied before execution with the
reserve intact, and the cleanup tool, which may spend the
reserve, still runs. No real time passes and nothing sleeps.

Usage: python3 examples/run_deadline_example.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime import (
    Action,
    AgentLoop,
    Budget,
    DeadlinePolicy,
    ScriptedModel,
    ToolRegistry,
    ToolSpec,
)

VALUE_SCHEMA = {
    "type": "object",
    "properties": {"value": {"type": "integer"}},
    "required": ["value"],
    "additionalProperties": False,
}


def main() -> int:
    clock = {"now": 0.0}
    calls = {"search": 0, "cleanup": 0}

    def search(value: int, deadline_seconds=None) -> dict:
        calls["search"] += 1
        done = min(4.0, deadline_seconds or 0.0)
        clock["now"] += done
        return {"done_seconds": done}

    def cleanup(value: int) -> dict:
        calls["cleanup"] += 1
        clock["now"] += 0.5
        return {"cleaned": value}

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            "search",
            "Search, cooperatively.",
            VALUE_SCHEMA,
            search,
            tokens_per_call=10,
            cost_usd_per_call=0.001,
            accepts_deadline=True,
        )
    )
    registry.register(
        ToolSpec("cleanup", "Release resources.", VALUE_SCHEMA, cleanup)
    )

    actions = [
        Action.tool("search", {"value": 1}),
        Action.tool("search", {"value": 2}),
        Action.tool("search", {"value": 3}),
        Action.tool("search", {"value": 4}),
        Action.tool("cleanup", {"value": 1}),
        Action.finish("done"),
    ]
    loop = AgentLoop(
        model=ScriptedModel(actions),
        registry=registry,
        budget=Budget(max_steps=20, max_seconds=10.0),
        deadline=DeadlinePolicy(
            cleanup_reserve_seconds=2.0,
            default_tool_seconds=3.0,
            min_tool_seconds=0.5,
            cleanup_tools=frozenset({"cleanup"}),
        ),
        time_fn=lambda: clock["now"],
    )
    result = loop.run("deadline example")
    for entry in result.history:
        observation = entry.observation
        detail = observation.output if observation.ok else observation.error
        print(
            f"step {entry.step}: {entry.action.tool_name} "
            f"ok={observation.ok} "
            f"slice={observation.deadline_seconds} {detail}"
        )
    print(f"status={result.status} stop={result.stop_reason}")
    print(f"handler calls: {calls}")
    print(
        f"usage: steps={result.usage.steps} "
        f"tokens={result.usage.tokens} cost=${result.usage.cost_usd:.6f} "
        f"elapsed={result.usage.elapsed_seconds:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
