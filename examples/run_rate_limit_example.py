#!/usr/bin/env python3
"""Per-tool rate limiting with a scripted clock.

The search tool is limited to 1 call per second with a burst of 3.
The scripted model fires four searches at one instant, so the
fourth is denied before execution with a retry-after observation:
the handler does not run and no tool cost is charged. A note call
to a different, unlimited tool still runs, and in this example it
also advances the scripted clock by one second, standing in for
time spent on other work. The next search then finds a refilled
token and succeeds. No real time passes and nothing sleeps.

Usage: python3 examples/run_rate_limit_example.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime import (
    Action,
    AgentLoop,
    Budget,
    GuardrailConfig,
    ScriptedModel,
    ToolRateLimit,
    ToolRegistry,
    ToolSpec,
)

SEARCH_SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string"}},
    "required": ["query"],
    "additionalProperties": False,
}
NOTE_SCHEMA = {
    "type": "object",
    "properties": {"value": {"type": "integer"}},
    "required": ["value"],
    "additionalProperties": False,
}


def main() -> int:
    clock = {"now": 0.0}
    calls = {"search": 0, "note": 0}

    def search(query: str) -> dict:
        calls["search"] += 1
        return {"hits": [query]}

    def note(value: int) -> dict:
        calls["note"] += 1
        # Other work takes time. Advancing the scripted clock here
        # stands in for that second passing; a real run refills
        # from the monotonic clock while other calls execute.
        clock["now"] += 1.0
        return {"noted": value}

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            "search",
            "Search the index.",
            SEARCH_SCHEMA,
            search,
            tokens_per_call=10,
            cost_usd_per_call=0.001,
        )
    )
    registry.register(
        ToolSpec("note", "Record a note.", NOTE_SCHEMA, note)
    )

    actions = [
        Action.tool("search", {"query": "cache invalidation"}),
        Action.tool("search", {"query": "billing retries"}),
        Action.tool("search", {"query": "queue backpressure"}),
        Action.tool("search", {"query": "storage compaction"}),
        Action.tool("note", {"value": 1}),
        Action.tool("search", {"query": "storage compaction"}),
        Action.finish("done"),
    ]
    loop = AgentLoop(
        model=ScriptedModel(actions),
        registry=registry,
        budget=Budget(max_steps=20),
        guardrails=GuardrailConfig(
            tool_rate_limits={"search": ToolRateLimit(1.0, 3)}
        ),
        time_fn=lambda: clock["now"],
    )
    result = loop.run("rate limit example")
    for entry in result.history:
        observation = entry.observation
        detail = observation.output if observation.ok else observation.error
        print(
            f"step {entry.step}: {entry.action.tool_name} "
            f"ok={observation.ok} {detail}"
        )
    print(f"status={result.status} stop={result.stop_reason}")
    print(f"handler calls: {calls}")
    print(
        f"usage: steps={result.usage.steps} "
        f"tokens={result.usage.tokens} cost=${result.usage.cost_usd:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
