"""Seeded evaluation of graceful degradation fallback chains.

When the primary tool failed, the model used to have to notice the
failure observation and pivot to a substitute tool on a later
step, spending a model call and depending on the model knowing
which tools substitute for which. A fallback chain moves the
pivot into the runtime: the caller declares substitutes per
primary tool, and the runtime tries them inside the same step.

Each scenario runs the full loop twice with the same scripted
model: once with a chain from ``search`` to ``cached_search`` and
once with no policy. The model is deliberately naive, which is
the point of the comparison: it calls ``search`` with a fresh
query until an observation succeeds or its attempt budget runs
out, and never pivots on its own. Any success difference is the
chain, not model cleverness. The circuit breaker and loop
detector are disabled so the comparison isolates the chain; both
still apply to fallback attempts in real runs and are covered by
the test suite.

Families:

- ``primary_outage`` (benefit): ``search`` always raises,
  ``cached_search`` is healthy. Without a chain the model burns
  its whole attempt budget on a dead tool. With one, the first
  step degrades and succeeds.
- ``primary_healthy`` (legitimate): ``search`` works. The chain
  should change nothing and the fallback should never run.
- ``both_down`` (harm): both tools raise. The chain cannot
  manufacture success; it only spends extra handler calls and
  tool tokens inside every step. Success and steps are identical,
  cost is not.
- ``flaky_primary`` (tradeoff): ``search`` fails its first few
  calls, then recovers. Both sides succeed. The chain succeeds
  sooner, but from the degraded source, and the primary recovery
  is never discovered because the run ends first.

Task success is an observation succeeding and the run finishing.
The scenarios are synthetic templates with seeded variation in
attempt budgets and failure counts, and the counts are exact by
construction, so this measures the degradation mechanics, not a
real model or a real tool. Reflections always report progress, so
the no-progress guardrail stays out of the comparison.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass

from .budgets import Budget
from .fallbacks import FallbackPolicy
from .guardrails import GuardrailConfig
from .mock_model import DeterministicMockModel
from .runtime import Action, AgentLoop, HistoryEntry, Plan, Reflection
from .tools import ToolRegistry, ToolSpec

_SEARCH_SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string"}},
    "required": ["query"],
    "additionalProperties": False,
}

# The fallback is the cheaper, degraded source: fewer tokens per
# call, which is what makes the both-down cost visible but bounded.
_PRIMARY_TOKENS = 100
_FALLBACK_TOKENS = 40
_POLICY = FallbackPolicy(chains={"search": ["cached_search"]})


@dataclass
class _Scenario:
    family: str
    kind: str
    max_attempts: int
    primary_failures: int  # handler failures before success; -1 = always


class _NaiveSearchModel(DeterministicMockModel):
    """Call search until an observation succeeds. Never pivot."""

    def __init__(self, max_attempts: int):
        self._max_attempts = max_attempts

    def act(self, task: str, plan: Plan, history: list[HistoryEntry]) -> Action:
        if any(entry.observation.ok for entry in history):
            return self.finish_action("answered")
        if len(history) >= self._max_attempts:
            return self.finish_action("gave up")
        return self.tool_action(
            "search", {"query": f"query {len(history)}"}
        )

    def reflect(
        self, task: str, plan: Plan, history: list[HistoryEntry]
    ) -> Reflection:
        return Reflection(made_progress=True, note="eval", tokens=0)


def _scenarios(seed: int, per_family: int) -> list[_Scenario]:
    rng = random.Random(seed)
    scenarios = []
    for _ in range(per_family):
        scenarios.append(
            _Scenario("primary_outage", "benefit", rng.randint(4, 6), -1)
        )
    for _ in range(per_family):
        scenarios.append(
            _Scenario("primary_healthy", "legitimate", rng.randint(4, 6), 0)
        )
    for _ in range(per_family):
        scenarios.append(
            _Scenario("both_down", "harm", rng.randint(4, 6), -1)
        )
    for _ in range(per_family):
        scenarios.append(
            _Scenario(
                "flaky_primary", "tradeoff", 6, rng.randint(1, 3)
            )
        )
    return scenarios


def _run_one(scenario: _Scenario, with_policy: bool) -> dict:
    calls = {"search": 0, "cached_search": 0}

    def search(query: str) -> dict:
        calls["search"] += 1
        if (
            scenario.primary_failures < 0
            or calls["search"] <= scenario.primary_failures
        ):
            raise RuntimeError("search backend unavailable")
        return {"hits": [query], "source": "search"}

    def cached_search(query: str) -> dict:
        calls["cached_search"] += 1
        if scenario.family == "both_down":
            raise RuntimeError("cache backend unavailable")
        return {"hits": [query], "source": "cached_search"}

    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            "search", "Search.", _SEARCH_SCHEMA, search,
            tokens_per_call=_PRIMARY_TOKENS,
        )
    )
    registry.register(
        ToolSpec(
            "cached_search", "Cached search.", _SEARCH_SCHEMA,
            cached_search, tokens_per_call=_FALLBACK_TOKENS,
        )
    )
    loop = AgentLoop(
        model=_NaiveSearchModel(scenario.max_attempts),
        registry=registry,
        budget=Budget(max_steps=30, max_tokens=100000, max_cost_usd=10.0),
        guardrails=GuardrailConfig(
            max_retries=100,
            max_repeated_action=100,
            max_near_duplicate_action=0,
            circuit_breaker_threshold=0,
        ),
        fallbacks=_POLICY if with_policy else None,
    )
    result = loop.run("fallback eval")
    succeeded = result.status == "success" and any(
        entry.observation.ok for entry in result.history
    )
    served_by_fallback = sum(
        1
        for entry in result.history
        if entry.observation.served_by is not None
    )
    return {
        "success": succeeded,
        "steps": result.usage.steps,
        "primary_calls": calls["search"],
        "fallback_calls": calls["cached_search"],
        "tokens": result.usage.tokens,
        "served_by_fallback": served_by_fallback,
    }


def _summarize(rows: list[dict]) -> dict:
    return {
        "success_rate": statistics.fmean(row["success"] for row in rows),
        "mean_steps": statistics.fmean(row["steps"] for row in rows),
        "mean_primary_calls": statistics.fmean(
            row["primary_calls"] for row in rows
        ),
        "mean_fallback_calls": statistics.fmean(
            row["fallback_calls"] for row in rows
        ),
        "mean_tokens": statistics.fmean(row["tokens"] for row in rows),
        "total_served_by_fallback": sum(
            row["served_by_fallback"] for row in rows
        ),
    }


def run_fallback_eval(seed: int = 42, per_family: int = 10) -> dict:
    families: dict[str, dict] = {}
    for scenario in _scenarios(seed, per_family):
        entry = families.setdefault(
            scenario.family,
            {"kind": scenario.kind, "policy": [], "no_policy": []},
        )
        entry["policy"].append(_run_one(scenario, with_policy=True))
        entry["no_policy"].append(_run_one(scenario, with_policy=False))
    summary = {
        family: {
            "kind": entry["kind"],
            "policy": _summarize(entry["policy"]),
            "no_policy": _summarize(entry["no_policy"]),
        }
        for family, entry in families.items()
    }
    outage = summary["primary_outage"]
    healthy = summary["primary_healthy"]
    both = summary["both_down"]
    flaky = summary["flaky_primary"]
    return {
        "seed": seed,
        "per_family": per_family,
        "primary_tokens_per_call": _PRIMARY_TOKENS,
        "fallback_tokens_per_call": _FALLBACK_TOKENS,
        "families": summary,
        "totals": {
            "outage_success_rate_policy": outage["policy"]["success_rate"],
            "outage_success_rate_no_policy": outage["no_policy"][
                "success_rate"
            ],
            "outage_mean_steps_policy": outage["policy"]["mean_steps"],
            "outage_mean_steps_no_policy": outage["no_policy"]["mean_steps"],
            "outage_mean_primary_calls_policy": outage["policy"][
                "mean_primary_calls"
            ],
            "outage_mean_primary_calls_no_policy": outage["no_policy"][
                "mean_primary_calls"
            ],
            "healthy_fallback_calls_policy": healthy["policy"][
                "mean_fallback_calls"
            ],
            "healthy_success_rate_policy": healthy["policy"]["success_rate"],
            "healthy_success_rate_no_policy": healthy["no_policy"][
                "success_rate"
            ],
            "both_down_success_rate_policy": both["policy"]["success_rate"],
            "both_down_mean_fallback_calls_policy": both["policy"][
                "mean_fallback_calls"
            ],
            "both_down_mean_tokens_policy": both["policy"]["mean_tokens"],
            "both_down_mean_tokens_no_policy": both["no_policy"][
                "mean_tokens"
            ],
            "flaky_success_rate_policy": flaky["policy"]["success_rate"],
            "flaky_success_rate_no_policy": flaky["no_policy"][
                "success_rate"
            ],
            "flaky_mean_steps_policy": flaky["policy"]["mean_steps"],
            "flaky_mean_steps_no_policy": flaky["no_policy"]["mean_steps"],
            "flaky_served_by_fallback_policy": flaky["policy"][
                "total_served_by_fallback"
            ],
        },
    }


def format_report(report: dict) -> str:
    lines = [
        f"Fallback eval (seed {report['seed']}, "
        f"{report['per_family']} scenarios per family, "
        f"primary {report['primary_tokens_per_call']} tokens per call, "
        f"fallback {report['fallback_tokens_per_call']} tokens per call)",
        "",
        "| Family | Kind | Success policy | Success no policy | "
        "Steps policy | Steps no policy | Primary calls policy | "
        "Primary calls no policy | Fallback calls policy | "
        "Tokens policy | Tokens no policy |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for family, entry in report["families"].items():
        policy = entry["policy"]
        no_policy = entry["no_policy"]
        lines.append(
            f"| {family} | {entry['kind']} | "
            f"{policy['success_rate']:.2f} | "
            f"{no_policy['success_rate']:.2f} | "
            f"{policy['mean_steps']:.2f} | "
            f"{no_policy['mean_steps']:.2f} | "
            f"{policy['mean_primary_calls']:.2f} | "
            f"{no_policy['mean_primary_calls']:.2f} | "
            f"{policy['mean_fallback_calls']:.2f} | "
            f"{policy['mean_tokens']:.0f} | "
            f"{no_policy['mean_tokens']:.0f} |"
        )
    totals = report["totals"]
    lines += [
        "",
        "Primary outage success: "
        f"{totals['outage_success_rate_policy']:.2f} with the chain, "
        f"{totals['outage_success_rate_no_policy']:.2f} without; "
        f"mean steps {totals['outage_mean_steps_policy']:.2f} against "
        f"{totals['outage_mean_steps_no_policy']:.2f}, mean primary "
        f"calls {totals['outage_mean_primary_calls_policy']:.2f} "
        f"against {totals['outage_mean_primary_calls_no_policy']:.2f}.",
        "Primary healthy fallback calls with the chain: "
        f"{totals['healthy_fallback_calls_policy']:.2f} mean, at "
        f"success {totals['healthy_success_rate_policy']:.2f} on both "
        "sides.",
        "Both down success with the chain: "
        f"{totals['both_down_success_rate_policy']:.2f}, the same as "
        "without, at mean tokens "
        f"{totals['both_down_mean_tokens_policy']:.0f} against "
        f"{totals['both_down_mean_tokens_no_policy']:.0f}. The chain "
        "spends calls and tokens when nothing can serve the step.",
        "Flaky primary success: "
        f"{totals['flaky_success_rate_policy']:.2f} with the chain, "
        f"{totals['flaky_success_rate_no_policy']:.2f} without; mean "
        f"steps {totals['flaky_mean_steps_policy']:.2f} against "
        f"{totals['flaky_mean_steps_no_policy']:.2f}, with "
        f"{totals['flaky_served_by_fallback_policy']} answers served "
        "by the degraded source.",
    ]
    return "\n".join(lines)
