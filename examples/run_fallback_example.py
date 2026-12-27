#!/usr/bin/env python3
"""Graceful degradation fallback chain, end to end.

The primary search backend is down. The chain declared on the
loop degrades to a cached search inside the same step, with the
query argument mapped to the name the cached tool expects, so
the model sees one successful observation that names the
degraded source instead of a failure it has to pivot around.
The second call shows the chain running out: the archive lookup
fails and its fallback fails too, and the observation summarises
every attempt.

Usage: python3 examples/run_fallback_example.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime import (
    Action,
    AgentLoop,
    Budget,
    FallbackPolicy,
    FallbackStep,
    ScriptedModel,
    ToolRegistry,
    ToolSpec,
)

QUERY_SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string"}},
    "required": ["query"],
    "additionalProperties": False,
}
TERM_SCHEMA = {
    "type": "object",
    "properties": {
        "term": {"type": "string"},
        "limit": {"type": "integer"},
    },
    "required": ["term", "limit"],
    "additionalProperties": False,
}


def main() -> int:
    calls = {"search": 0, "cached_search": 0, "archive": 0, "mirror": 0}

    def search(query: str) -> dict:
        calls["search"] += 1
        raise RuntimeError("search backend unavailable")

    def cached_search(term: str, limit: int) -> dict:
        calls["cached_search"] += 1
        return {"hits": [term], "limit": limit, "source": "cache"}

    def archive(query: str) -> dict:
        calls["archive"] += 1
        raise RuntimeError("archive unavailable")

    def mirror(query: str) -> dict:
        calls["mirror"] += 1
        raise RuntimeError("mirror unavailable")

    registry = ToolRegistry()
    registry.register(
        ToolSpec("search", "Live search.", QUERY_SCHEMA, search,
                 tokens_per_call=100)
    )
    registry.register(
        ToolSpec("cached_search", "Cached search.", TERM_SCHEMA,
                 cached_search, tokens_per_call=40)
    )
    registry.register(
        ToolSpec("archive", "Archive lookup.", QUERY_SCHEMA, archive)
    )
    registry.register(
        ToolSpec("mirror", "Archive mirror.", QUERY_SCHEMA, mirror)
    )

    actions = [
        Action.tool("search", {"query": "quarterly report"}),
        Action.tool("archive", {"query": "quarterly report"}),
        Action.finish("done"),
    ]
    loop = AgentLoop(
        model=ScriptedModel(actions),
        registry=registry,
        budget=Budget(max_steps=10, max_tokens=10000),
        fallbacks=FallbackPolicy(
            chains={
                "search": [
                    FallbackStep(
                        "cached_search",
                        argument_map={"term": "query"},
                        static_arguments={"limit": 5},
                    )
                ],
                "archive": ["mirror"],
            }
        ),
    )
    result = loop.run("fallback example")
    for entry in result.history:
        observation = entry.observation
        attempts = ", ".join(
            f"{attempt.tool_name}={'ok' if attempt.ok else attempt.error_kind}"
            for attempt in observation.fallback_attempts
        )
        detail = observation.output if observation.ok else observation.error
        print(
            f"step {entry.step}: {entry.action.tool_name} "
            f"ok={observation.ok} served_by={observation.served_by} "
            f"attempts=[{attempts}] {detail}"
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
