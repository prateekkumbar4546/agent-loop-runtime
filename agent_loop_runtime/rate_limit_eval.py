"""Seeded evaluation of per-tool token bucket rate limiting.

A model that bursts calls at one tool can spend the whole step
budget and the per-call tool cost before anything downstream has
recovered, and can trip a downstream quota that a paced caller
would never touch. The limiter denies calls past the burst before
execution: the handler does not run, no tool cost is charged, and
the denial observation names the retry-after interval.

Each scenario runs the full loop twice with the same seeded shape
and the same scripted clock: once with a token bucket on the
primary tool (1.0 per second, burst 3) and once with no limit,
which is the previous behaviour. Time is scripted, never slept
through, so every count is exact and reproducible.

Families:

- ``burst`` (harm): the model fires 18 to 24 search attempts at
  one frozen instant. Without a limit every attempt runs the
  handler and pays the tool cost. With the bucket, only the burst
  runs and the rest are denied at no tool cost. The task counts
  as successful only if every attempt succeeded, so the limited
  side honestly reports failure here: the limiter protects the
  downstream tool, it does not make an impossible burst succeed.
- ``paced`` (legitimate): ten attempts, one scripted second
  apart, at a refill rate of one per second. Refill keeps up, so
  the limiter should change nothing.
- ``burst_then_pivot`` (legitimate): six attempts at one instant,
  then one fallback note action, then finish. The task succeeds
  if all six searches ran or the fallback ran, which is the
  intended response to a denial observation.
- ``refill_recovery`` (tradeoff): the model searches until it is
  denied, does two note actions that advance the clock by half a
  second each, then searches again. Both sides should reach four
  successful searches; the limited side pays extra steps and a
  denial to get there.

The scenarios are synthetic templates with seeded variation in
query text and burst size, and the handler counts are exact by
construction, so this measures the limiter mechanics, not a real
model or a real downstream quota. Reflections always report
progress, so the no-progress guardrail stays out of the
comparison.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass

from .budgets import Budget
from .guardrails import GuardrailConfig, ToolRateLimit
from .mock_model import DeterministicMockModel
from .runtime import Action, AgentLoop, HistoryEntry, Plan, Reflection
from .tools import ToolRegistry, ToolSpec

_QUERY_WORDS = [
    "cache", "billing", "search", "index", "queue", "storage",
    "network", "auth", "metrics", "deploy", "backup", "audit",
    "pricing", "shipping", "inventory", "support",
]

_SEARCH_SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string"}},
    "required": ["query"],
    "additionalProperties": False,
}
_NOTE_SCHEMA = {
    "type": "object",
    "properties": {"value": {"type": "integer"}},
    "required": ["value"],
    "additionalProperties": False,
}

_RATE_PER_SECOND = 1.0
_BURST = 3
_SEARCH_COST_USD = 0.001


class _FakeClock:
    """Scripted clock: time moves only when a scenario moves it."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@dataclass
class _Scenario:
    family: str
    kind: str  # "harm", "legit", or "tradeoff"
    queries: list[str]
    attempts: int


@dataclass
class _Outcome:
    success: bool
    steps: int
    primary_handler_calls: int
    primary_successes: int
    denials: int
    note_calls: int


class _RateModel(DeterministicMockModel):
    """Scripted caller shapes, driven by history like a real model.

    The clock moves inside ``act`` for the paced and recovery
    families, which stands in for time passing while the model
    and other tools work. The runtime itself never sleeps.
    """

    def __init__(self, scenario: _Scenario, clock: _FakeClock):
        self._scenario = scenario
        self._clock = clock

    def _search(self, attempts: int) -> Action:
        query = self._scenario.queries[attempts % len(self._scenario.queries)]
        return self.tool_action(
            "search", {"query": f"{query} topic {attempts}"}
        )

    def act(self, task: str, plan: Plan, history: list[HistoryEntry]) -> Action:
        family = self._scenario.family
        attempts = sum(
            1 for entry in history if entry.action.tool_name == "search"
        )
        successes = sum(
            1
            for entry in history
            if entry.action.tool_name == "search" and entry.observation.ok
        )
        denials = sum(
            1
            for entry in history
            if entry.observation.error_kind == "rate_limited"
        )
        notes = sum(
            1 for entry in history if entry.action.tool_name == "note"
        )
        if family == "burst":
            if attempts >= self._scenario.attempts:
                return self.finish_action("burst attempted")
            return self._search(attempts)
        if family == "paced":
            if attempts >= self._scenario.attempts:
                return self.finish_action("paced attempts done")
            self._clock.advance(1.0)
            return self._search(attempts)
        if family == "burst_then_pivot":
            if attempts < self._scenario.attempts:
                return self._search(attempts)
            if notes < 1:
                return self.tool_action("note", {"value": notes})
            return self.finish_action("pivoted to fallback")
        # refill_recovery: search until denied, spend the
        # retry-after interval on other work, then search again.
        if successes >= 4:
            return self.finish_action("recovered after refill")
        if denials >= 1 and notes < 2:
            self._clock.advance(0.5)
            return self.tool_action("note", {"value": notes})
        if attempts >= 10:
            return self.finish_action("gave up")
        return self._search(attempts)

    def reflect(self, task, plan, history):
        return Reflection(made_progress=True, note="eval reflection")


def _registry(calls: dict[str, int]) -> ToolRegistry:
    registry = ToolRegistry()

    def search(query: str) -> dict:
        calls["search"] += 1
        return {"hits": [query]}

    def note(value: int) -> dict:
        calls["note"] += 1
        return {"noted": value}

    registry.register(
        ToolSpec(
            "search",
            "Primary search.",
            _SEARCH_SCHEMA,
            search,
            tokens_per_call=10,
            cost_usd_per_call=_SEARCH_COST_USD,
        )
    )
    registry.register(
        ToolSpec(
            "note",
            "Record a note.",
            _NOTE_SCHEMA,
            note,
            tokens_per_call=5,
            cost_usd_per_call=0.0005,
        )
    )
    return registry


def _task_success(scenario: _Scenario, outcome_counts: dict) -> bool:
    if scenario.family == "burst":
        return outcome_counts["successes"] >= scenario.attempts
    if scenario.family == "paced":
        return outcome_counts["successes"] >= scenario.attempts
    if scenario.family == "burst_then_pivot":
        return (
            outcome_counts["successes"] >= scenario.attempts
            or outcome_counts["notes"] >= 1
        )
    return outcome_counts["successes"] >= 4


def _run(scenario: _Scenario, limited: bool) -> _Outcome:
    calls = {"search": 0, "note": 0}
    clock = _FakeClock()
    config = (
        GuardrailConfig(
            tool_rate_limits={
                "search": ToolRateLimit(_RATE_PER_SECOND, _BURST)
            }
        )
        if limited
        else GuardrailConfig()
    )
    loop = AgentLoop(
        model=_RateModel(scenario, clock),
        registry=_registry(calls),
        budget=Budget(max_steps=80),
        guardrails=config,
        time_fn=clock,
    )
    result = loop.run(f"rate limit eval: {scenario.family}")
    counts = {
        "successes": sum(
            1
            for entry in result.history
            if entry.action.tool_name == "search" and entry.observation.ok
        ),
        "notes": calls["note"],
    }
    return _Outcome(
        success=_task_success(scenario, counts),
        steps=result.usage.steps,
        primary_handler_calls=calls["search"],
        primary_successes=counts["successes"],
        denials=sum(
            1
            for entry in result.history
            if entry.observation.error_kind == "rate_limited"
        ),
        note_calls=calls["note"],
    )


def generate_scenarios(seed: int = 42, per_family: int = 10) -> list[_Scenario]:
    rng = random.Random(seed)
    scenarios: list[_Scenario] = []

    def queries() -> list[str]:
        return rng.sample(_QUERY_WORDS, len(_QUERY_WORDS))

    for _ in range(per_family):
        scenarios.append(
            _Scenario("burst", "harm", queries(), attempts=rng.randint(18, 24))
        )
    for _ in range(per_family):
        scenarios.append(_Scenario("paced", "legit", queries(), attempts=10))
    for _ in range(per_family):
        scenarios.append(
            _Scenario("burst_then_pivot", "legit", queries(), attempts=6)
        )
    for _ in range(per_family):
        scenarios.append(
            _Scenario("refill_recovery", "tradeoff", queries(), attempts=4)
        )
    return scenarios


def _summarize(outcomes: list[_Outcome]) -> dict:
    return {
        "scenarios": len(outcomes),
        "success_rate": round(
            statistics.mean(o.success for o in outcomes), 4
        ) if outcomes else 0.0,
        "mean_primary_handler_calls": round(
            statistics.mean(o.primary_handler_calls for o in outcomes), 4
        ) if outcomes else 0.0,
        "total_primary_handler_calls": sum(
            o.primary_handler_calls for o in outcomes
        ),
        "mean_primary_tool_cost_usd": round(
            statistics.mean(
                o.primary_handler_calls * _SEARCH_COST_USD for o in outcomes
            ),
            6,
        ) if outcomes else 0.0,
        "total_denials": sum(o.denials for o in outcomes),
        "mean_steps": round(
            statistics.mean(o.steps for o in outcomes), 4
        ) if outcomes else 0.0,
        "mean_note_calls": round(
            statistics.mean(o.note_calls for o in outcomes), 4
        ) if outcomes else 0.0,
    }


def run_rate_limit_eval(seed: int = 42, per_family: int = 10) -> dict:
    scenarios = generate_scenarios(seed=seed, per_family=per_family)
    families: dict[str, dict] = {}
    for scenario in scenarios:
        entry = families.setdefault(
            scenario.family,
            {"kind": scenario.kind, "limited": [], "unlimited": []},
        )
        entry["limited"].append(_run(scenario, limited=True))
        entry["unlimited"].append(_run(scenario, limited=False))

    summary = {
        family: {
            "kind": entry["kind"],
            "limited": _summarize(entry["limited"]),
            "unlimited": _summarize(entry["unlimited"]),
        }
        for family, entry in families.items()
    }
    burst = summary["burst"]
    paced = summary["paced"]
    recovery = summary["refill_recovery"]
    return {
        "seed": seed,
        "per_family": per_family,
        "rate_per_second": _RATE_PER_SECOND,
        "burst": _BURST,
        "families": summary,
        "totals": {
            "burst_handler_calls_limited": burst["limited"][
                "total_primary_handler_calls"
            ],
            "burst_handler_calls_unlimited": burst["unlimited"][
                "total_primary_handler_calls"
            ],
            "burst_denials_limited": burst["limited"]["total_denials"],
            "burst_mean_tool_cost_usd_limited": burst["limited"][
                "mean_primary_tool_cost_usd"
            ],
            "burst_mean_tool_cost_usd_unlimited": burst["unlimited"][
                "mean_primary_tool_cost_usd"
            ],
            "paced_denials_limited": paced["limited"]["total_denials"],
            "paced_success_rate_limited": paced["limited"]["success_rate"],
            "recovery_success_rate_limited": recovery["limited"][
                "success_rate"
            ],
            "recovery_mean_steps_limited": recovery["limited"]["mean_steps"],
            "recovery_mean_steps_unlimited": recovery["unlimited"][
                "mean_steps"
            ],
        },
    }


def format_report(report: dict) -> str:
    lines = [
        f"Rate limit eval (seed {report['seed']}, "
        f"{report['per_family']} scenarios per family, "
        f"limit {report['rate_per_second']:g} per second, "
        f"burst {report['burst']})",
        "",
        "| Family | Kind | Handler calls limited | "
        "Handler calls unlimited | Denials limited | "
        "Success limited | Success unlimited | "
        "Mean steps limited | Mean steps unlimited |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for family, entry in report["families"].items():
        limited, unlimited = entry["limited"], entry["unlimited"]
        lines.append(
            f"| {family} | {entry['kind']} | "
            f"{limited['mean_primary_handler_calls']:.2f} | "
            f"{unlimited['mean_primary_handler_calls']:.2f} | "
            f"{limited['total_denials']} | "
            f"{limited['success_rate']:.2f} | "
            f"{unlimited['success_rate']:.2f} | "
            f"{limited['mean_steps']:.2f} | "
            f"{unlimited['mean_steps']:.2f} |"
        )
    totals = report["totals"]
    lines += [
        "",
        "Burst handler calls: "
        f"{totals['burst_handler_calls_limited']} with the limiter, "
        f"{totals['burst_handler_calls_unlimited']} without; "
        f"{totals['burst_denials_limited']} denials at no tool cost.",
        "Burst mean primary tool cost per scenario: "
        f"${totals['burst_mean_tool_cost_usd_limited']:.6f} with the "
        f"limiter, ${totals['burst_mean_tool_cost_usd_unlimited']:.6f} "
        "without.",
        "Paced denials with the limiter: "
        f"{totals['paced_denials_limited']}.",
    ]
    return "\n".join(lines)
