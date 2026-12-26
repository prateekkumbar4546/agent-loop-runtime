"""Seeded evaluation of the per-tool circuit breaker.

Each scenario runs the full loop against a scripted or adaptive mock
model and tools with a fixed failure plan, twice: once with the
default guardrails (breaker on) and once with
``circuit_breaker_threshold=0`` (breaker off, the previous
behaviour). The metric that matters is how many times the failing
tool's handler actually ran, because that is the downstream load and
cost the breaker exists to cut, plus whether the run still finished
its task.

Families:

- ``outage_varied_args`` (harm): the primary tool always raises and
  the model keeps retrying with different arguments, which the
  identical-action retry cap cannot see.
- ``outage_with_fallback`` (harm): the model pivots to a fallback
  tool when it sees a circuit denial, or after twelve attempts when
  no denial ever comes.
- ``probe_failure_reopens`` (harm): the tool is still down when the
  half-open probe runs, so the breaker reopens and later attempts
  are denied again.
- ``transient_below_threshold`` (legitimate): the tool fails a few
  times, then recovers before the threshold.
- ``intermittent_failures`` (legitimate): failures alternate with
  successes, so the consecutive count never reaches the threshold.
- ``validation_errors`` (legitimate): the model sends invalid
  arguments repeatedly, then valid ones. Validation errors are the
  caller's fault and must not trip the breaker.
- ``recovery_after_cooldown`` (legitimate): the tool fails enough
  to open the breaker, other work fills the cooldown, and the probe
  finds the tool healthy again.

The scenarios are synthetic templates with seeded variation in query
text and transient failure counts. Handler call counts are exact by
construction, so this measures the breaker mechanics against the
shapes it was designed for, not against a real model or a real
outage. Reflections always report progress, so the no-progress
guardrail does not interfere with the comparison.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass

from .budgets import Budget
from .guardrails import GuardrailConfig
from .mock_model import DeterministicMockModel, ScriptedModel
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


@dataclass
class _Scenario:
    family: str
    kind: str  # "harm" or "legit"
    queries: list[str]
    transient_failures: int = 0


@dataclass
class _Outcome:
    success: bool
    steps: int
    primary_handler_calls: int
    circuit_denials: int
    stopped_by_circuit: bool


class _FallbackModel(DeterministicMockModel):
    """Retry the primary tool, pivot to the fallback when told to.

    Pivots on the first circuit denial, or after twelve primary
    attempts if no denial comes. This is the behaviour the denial
    observation is designed to produce.
    """

    def __init__(self, queries: list[str]):
        self._queries = queries

    def act(self, task: str, plan: Plan, history: list[HistoryEntry]) -> Action:
        primary_attempts = sum(
            1 for entry in history if entry.action.tool_name == "search"
        )
        denied = any(
            entry.observation.error_kind == "circuit_open" for entry in history
        )
        fallback_done = any(
            entry.action.tool_name == "fallback_search"
            and entry.observation.ok
            for entry in history
        )
        if fallback_done:
            return self.finish_action("answered from fallback")
        if denied or primary_attempts >= 12:
            return self.tool_action(
                "fallback_search", {"query": self._queries[0]}
            )
        return self.tool_action(
            "search", {"query": self._queries[primary_attempts]}
        )

    def reflect(self, task, plan, history):
        # Always report progress, like the scripted models, so the
        # no-progress guardrail stays out of this comparison. A model
        # whose reflections claim progress while a tool keeps failing
        # is exactly the case the breaker has to cover on its own.
        return Reflection(made_progress=True, note="eval reflection")


def _registry(scenario: _Scenario, calls: dict[str, int]) -> ToolRegistry:
    """Tools with the failure plan for this scenario family."""
    registry = ToolRegistry()

    def search(query: str) -> dict:
        calls["search"] += 1
        if scenario.family in (
            "outage_varied_args",
            "outage_with_fallback",
            "probe_failure_reopens",
        ):
            raise RuntimeError("primary search unavailable")
        if scenario.family == "intermittent_failures":
            if calls["search"] % 2 == 1:
                raise RuntimeError("intermittent failure")
            return {"hits": [query]}
        # transient_below_threshold, recovery_after_cooldown, and
        # validation_errors (valid calls only reach the handler).
        if calls["search"] <= scenario.transient_failures:
            raise RuntimeError("transient failure")
        return {"hits": [query]}

    def fallback_search(query: str) -> dict:
        calls["fallback_search"] += 1
        return {"hits": [query], "source": "fallback"}

    def note(value: int) -> dict:
        calls["note"] += 1
        return {"noted": value}

    registry.register(ToolSpec("search", "Primary search.", _SEARCH_SCHEMA, search))
    registry.register(
        ToolSpec("fallback_search", "Fallback search.", _SEARCH_SCHEMA,
                 fallback_search)
    )
    registry.register(ToolSpec("note", "Record a note.", _NOTE_SCHEMA, note))
    return registry


def _model(scenario: _Scenario):
    queries = scenario.queries
    search = lambda i: Action.tool("search", {"query": queries[i]})  # noqa: E731
    finish = Action.finish("done")
    if scenario.family == "outage_varied_args":
        return ScriptedModel([search(i) for i in range(20)] + [finish])
    if scenario.family == "outage_with_fallback":
        return _FallbackModel(queries)
    if scenario.family == "probe_failure_reopens":
        actions = [search(i) for i in range(5)]
        actions += [Action.tool("note", {"value": i}) for i in range(8)]
        actions += [search(5 + i) for i in range(5)]
        return ScriptedModel(actions + [finish])
    if scenario.family == "transient_below_threshold":
        count = scenario.transient_failures + 1
        return ScriptedModel([search(i) for i in range(count)] + [finish])
    if scenario.family == "intermittent_failures":
        return ScriptedModel([search(i) for i in range(12)] + [finish])
    if scenario.family == "validation_errors":
        invalid = [
            Action.tool("search", {"query": i}) for i in range(8)
        ]
        return ScriptedModel(invalid + [search(0), finish])
    if scenario.family == "recovery_after_cooldown":
        actions = [search(i) for i in range(5)]
        actions += [Action.tool("note", {"value": i}) for i in range(8)]
        actions += [search(5), finish]
        return ScriptedModel(actions)
    raise ValueError(f"unknown family: {scenario.family}")


def _run(scenario: _Scenario, config: GuardrailConfig) -> _Outcome:
    calls = {"search": 0, "fallback_search": 0, "note": 0}
    loop = AgentLoop(
        model=_model(scenario),
        registry=_registry(scenario, calls),
        budget=Budget(max_steps=40),
        guardrails=config,
    )
    result = loop.run(f"circuit breaker eval: {scenario.family}")
    denials = sum(
        1
        for entry in result.history
        if entry.observation.error_kind == "circuit_open"
    )
    stopped = (
        result.stop_reason == "guardrail"
        and bool(result.failures)
        and result.failures[-1].kind == "circuit_open"
    )
    return _Outcome(
        success=result.status == "success",
        steps=result.usage.steps,
        primary_handler_calls=calls["search"],
        circuit_denials=denials,
        stopped_by_circuit=stopped,
    )


def generate_scenarios(seed: int = 42, per_family: int = 10) -> list[_Scenario]:
    rng = random.Random(seed)
    scenarios: list[_Scenario] = []

    def queries(count: int = 24) -> list[str]:
        # Distinct single-topic queries, so loop detection stays out
        # of the comparison and only the breaker differs between sides.
        words = rng.sample(_QUERY_WORDS, len(_QUERY_WORDS))
        return [f"{words[i % len(words)]} topic {i}" for i in range(count)]

    families = [
        ("outage_varied_args", "harm", 0),
        ("outage_with_fallback", "harm", 0),
        ("probe_failure_reopens", "harm", 0),
        ("transient_below_threshold", "legit", None),
        ("intermittent_failures", "legit", 0),
        ("validation_errors", "legit", 0),
        ("recovery_after_cooldown", "legit", 5),
    ]
    for family, kind, transient in families:
        for _ in range(per_family):
            scenarios.append(
                _Scenario(
                    family=family,
                    kind=kind,
                    queries=queries(),
                    transient_failures=(
                        rng.randint(1, 4) if transient is None else transient
                    ),
                )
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
        "mean_steps": round(
            statistics.mean(o.steps for o in outcomes), 4
        ) if outcomes else 0.0,
        "circuit_denials": sum(o.circuit_denials for o in outcomes),
        "stopped_by_circuit": sum(o.stopped_by_circuit for o in outcomes),
    }


def run_circuit_breaker_eval(seed: int = 42, per_family: int = 10) -> dict:
    scenarios = generate_scenarios(seed=seed, per_family=per_family)
    on_config = GuardrailConfig()
    off_config = GuardrailConfig(circuit_breaker_threshold=0)

    families: dict[str, dict] = {}
    for scenario in scenarios:
        entry = families.setdefault(
            scenario.family,
            {"kind": scenario.kind, "on": [], "off": []},
        )
        entry["on"].append(_run(scenario, on_config))
        entry["off"].append(_run(scenario, off_config))

    summary = {
        family: {
            "kind": entry["kind"],
            "breaker_on": _summarize(entry["on"]),
            "breaker_off": _summarize(entry["off"]),
        }
        for family, entry in families.items()
    }

    def total(kind: str, side: str, field_name: str) -> float:
        return sum(
            entry[side][field_name] * entry[side]["scenarios"]
            if field_name.startswith("mean_")
            else entry[side][field_name]
            for entry in summary.values()
            if entry["kind"] == kind
        )

    harm_on = total("harm", "breaker_on", "mean_primary_handler_calls")
    harm_off = total("harm", "breaker_off", "mean_primary_handler_calls")
    return {
        "seed": seed,
        "per_family": per_family,
        "families": summary,
        "totals": {
            "harm_primary_handler_calls_breaker_on": harm_on,
            "harm_primary_handler_calls_breaker_off": harm_off,
            "legit_circuit_denials_breaker_on": total(
                "legit", "breaker_on", "circuit_denials"
            ),
            "legit_success_rate_breaker_on": round(
                sum(
                    entry["breaker_on"]["success_rate"]
                    * entry["breaker_on"]["scenarios"]
                    for entry in summary.values()
                    if entry["kind"] == "legit"
                )
                / max(
                    1,
                    sum(
                        entry["breaker_on"]["scenarios"]
                        for entry in summary.values()
                        if entry["kind"] == "legit"
                    ),
                ),
                4,
            ),
        },
    }


def format_report(report: dict) -> str:
    lines = [
        f"Circuit breaker eval (seed {report['seed']}, "
        f"{report['per_family']} scenarios per family)",
        "",
        "| Family | Kind | Handler calls on | Handler calls off | "
        "Success on | Success off | Denials on |",
        "|---|---|---|---|---|---|---|",
    ]
    for family, entry in report["families"].items():
        on, off = entry["breaker_on"], entry["breaker_off"]
        lines.append(
            f"| {family} | {entry['kind']} | "
            f"{on['mean_primary_handler_calls']:.2f} | "
            f"{off['mean_primary_handler_calls']:.2f} | "
            f"{on['success_rate']:.2f} | {off['success_rate']:.2f} | "
            f"{on['circuit_denials']} |"
        )
    totals = report["totals"]
    lines += [
        "",
        "Harm families, primary handler calls: "
        f"{totals['harm_primary_handler_calls_breaker_on']:.0f} with the "
        f"breaker, {totals['harm_primary_handler_calls_breaker_off']:.0f} "
        "without.",
        "Legitimate families, circuit denials with the breaker: "
        f"{totals['legit_circuit_denials_breaker_on']}, success rate "
        f"{totals['legit_success_rate_breaker_on']:.2f}.",
    ]
    return "\n".join(lines)
