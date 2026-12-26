"""Seeded evaluation of circuit breaker cooldown backoff.

With a fixed cooldown, a tool that stays down is probed at a
constant rate for the whole run: every cooldown of other work earns
another handler call against whatever is already failing. Backoff
grows the cooldown after each failed probe (default: double, capped
at 64 executed actions), so probes get rarer the longer the outage
lasts. The cost is symmetric and real: when the tool does recover,
a longer cooldown can delay the probe that notices.

Each scenario runs the full loop twice with the same seeded shape:
once with ``circuit_breaker_backoff_multiplier=1.0`` (the previous
fixed cooldown) and once with the default backoff. The model
alternates one primary search attempt with one filler note action,
so executed actions keep accruing and probes keep being earned;
it finishes when a search succeeds. The blocked-attempt limit is
raised for this eval so the run is not stopped early and the probe
rate over a long horizon is what gets measured. That is a
measurement choice, not a recommendation: with the default limit
of 3, a model that keeps trying an open circuit stops the run long
before backoff matters.

Families:

- ``long_outage`` (harm): the primary tool never recovers inside
  the horizon. Fewer handler calls is better; those calls are load
  and cost spent on a tool that is down.
- ``recovery_during_outage`` (tradeoff): the tool recovers once a
  seeded number of filler actions have run. Both sides should
  eventually succeed; the metric that can get worse with backoff
  is how many executed actions pass between recovery and the
  successful probe that detects it.
- ``recovery_at_first_probe`` (legitimate): the tool recovers
  before the first probe. The first cooldown is the base value on
  both sides, so backoff should change nothing here.

The scenarios are synthetic templates with seeded variation in
query text and recovery point. Handler counts are exact by
construction, so this measures the cooldown schedule mechanics,
not a real model or a real outage. Reflections always report
progress, so the no-progress guardrail stays out of the
comparison.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass

from .budgets import Budget
from .guardrails import GuardrailConfig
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

# Steps, not executed actions: denied search attempts also consume a
# step. Alternating search and note means roughly half the steps are
# filler, so this horizon covers a few hundred executed actions,
# long enough for the fixed cooldown to probe many times.
_HORIZON_STEPS = 480


@dataclass
class _Scenario:
    family: str
    kind: str  # "harm", "tradeoff", or "legit"
    queries: list[str]
    # Filler (note) actions after which the tool is healthy again.
    # None means it never recovers inside the horizon.
    recover_after_notes: int | None = None


@dataclass
class _Outcome:
    success: bool
    steps: int
    primary_handler_calls: int
    probes: int
    circuit_denials: int
    # Executed actions between the recovery point and the successful
    # probe, or None when the scenario has no recovery point or the
    # run never detected it.
    detection_delay_actions: int | None


class _AlternatingModel(DeterministicMockModel):
    """Try the primary tool, do one filler action, repeat.

    Finishes as soon as a search succeeds. This is the patient
    caller shape: it keeps other work going while the circuit is
    open and retries the primary tool whenever it gets the chance,
    which is exactly the behaviour whose probe rate the cooldown
    schedule controls.
    """

    def __init__(self, queries: list[str]):
        self._queries = queries

    def act(self, task: str, plan: Plan, history: list[HistoryEntry]) -> Action:
        if any(
            entry.action.tool_name == "search" and entry.observation.ok
            for entry in history
        ):
            return self.finish_action("primary search recovered")
        search_attempts = sum(
            1 for entry in history if entry.action.tool_name == "search"
        )
        notes = sum(
            1 for entry in history if entry.action.tool_name == "note"
        )
        if search_attempts <= notes:
            query = self._queries[search_attempts % len(self._queries)]
            return self.tool_action(
                "search", {"query": f"{query} topic {search_attempts}"}
            )
        return self.tool_action("note", {"value": notes})

    def reflect(self, task, plan, history):
        return Reflection(made_progress=True, note="eval reflection")


def _registry(scenario: _Scenario, calls: dict[str, int]) -> ToolRegistry:
    registry = ToolRegistry()

    def search(query: str) -> dict:
        calls["search"] += 1
        recover = scenario.recover_after_notes
        if recover is None or calls["note"] < recover:
            raise RuntimeError("primary search unavailable")
        return {"hits": [query]}

    def note(value: int) -> dict:
        calls["note"] += 1
        return {"noted": value}

    registry.register(ToolSpec("search", "Primary search.", _SEARCH_SCHEMA, search))
    registry.register(ToolSpec("note", "Record a note.", _NOTE_SCHEMA, note))
    return registry


def _run(scenario: _Scenario, config: GuardrailConfig) -> _Outcome:
    calls = {"search": 0, "note": 0}
    loop = AgentLoop(
        model=_AlternatingModel(scenario.queries),
        registry=_registry(scenario, calls),
        budget=Budget(max_steps=_HORIZON_STEPS),
        guardrails=config,
    )
    result = loop.run(f"circuit backoff eval: {scenario.family}")
    denials = sum(
        1
        for entry in result.history
        if entry.observation.error_kind == "circuit_open"
    )
    # The first threshold failures open the breaker; every handler
    # call after those is a half-open probe.
    probes = max(
        0, calls["search"] - config.circuit_breaker_threshold
    )
    delay = None
    recover = scenario.recover_after_notes
    if recover is not None and result.status == "success":
        # Executed actions are the history entries that were not
        # denied before execution. Recovery happens once `recover`
        # notes have executed; find how many executed actions ran
        # after that point before the successful search, inclusive
        # of the successful probe itself.
        executed = 0
        notes = 0
        recovered_at = None
        for entry in result.history:
            if entry.observation.error_kind == "circuit_open":
                continue
            executed += 1
            if entry.action.tool_name == "note":
                notes += 1
                if notes == recover and recovered_at is None:
                    recovered_at = executed
            if (
                entry.action.tool_name == "search"
                and entry.observation.ok
                and recovered_at is not None
            ):
                delay = executed - recovered_at
                break
        if delay is None and recover == 0:
            delay = 0
    return _Outcome(
        success=result.status == "success",
        steps=result.usage.steps,
        primary_handler_calls=calls["search"],
        probes=probes,
        circuit_denials=denials,
        detection_delay_actions=delay,
    )


def generate_scenarios(seed: int = 42, per_family: int = 10) -> list[_Scenario]:
    rng = random.Random(seed)
    scenarios: list[_Scenario] = []

    def queries() -> list[str]:
        return rng.sample(_QUERY_WORDS, len(_QUERY_WORDS))

    for _ in range(per_family):
        scenarios.append(
            _Scenario("long_outage", "harm", queries(), None)
        )
    for _ in range(per_family):
        # Recovery lands well after the breaker opens (5 failures,
        # then filler), at a seeded point where several probes may
        # already have failed and grown the cooldown.
        scenarios.append(
            _Scenario(
                "recovery_during_outage",
                "tradeoff",
                queries(),
                recover_after_notes=rng.randint(30, 160),
            )
        )
    for _ in range(per_family):
        # Healthy again before the first probe. Four filler actions
        # run while the first five failures open the breaker, and
        # eight more fill the first cooldown, so recovery anywhere
        # in this range is found by the first probe. That cooldown
        # is the base value on both sides.
        scenarios.append(
            _Scenario(
                "recovery_at_first_probe",
                "legit",
                queries(),
                recover_after_notes=rng.randint(5, 12),
            )
        )
    return scenarios


def _summarize(outcomes: list[_Outcome]) -> dict:
    delays = [
        o.detection_delay_actions
        for o in outcomes
        if o.detection_delay_actions is not None
    ]
    return {
        "scenarios": len(outcomes),
        "success_rate": round(
            statistics.mean(o.success for o in outcomes), 4
        ) if outcomes else 0.0,
        "mean_primary_handler_calls": round(
            statistics.mean(o.primary_handler_calls for o in outcomes), 4
        ) if outcomes else 0.0,
        "total_probes": sum(o.probes for o in outcomes),
        "mean_steps": round(
            statistics.mean(o.steps for o in outcomes), 4
        ) if outcomes else 0.0,
        "circuit_denials": sum(o.circuit_denials for o in outcomes),
        "mean_detection_delay_actions": round(
            statistics.mean(delays), 4
        ) if delays else None,
        "max_detection_delay_actions": max(delays) if delays else None,
    }


def run_circuit_backoff_eval(seed: int = 42, per_family: int = 10) -> dict:
    scenarios = generate_scenarios(seed=seed, per_family=per_family)
    # Raise the blocked-attempt limit on both sides so the horizon,
    # not the stop rule, bounds the probe count being measured.
    fixed_config = GuardrailConfig(
        circuit_breaker_backoff_multiplier=1.0,
        circuit_breaker_max_blocked_attempts=_HORIZON_STEPS,
    )
    backoff_config = GuardrailConfig(
        circuit_breaker_max_blocked_attempts=_HORIZON_STEPS,
    )

    families: dict[str, dict] = {}
    for scenario in scenarios:
        entry = families.setdefault(
            scenario.family,
            {"kind": scenario.kind, "fixed": [], "backoff": []},
        )
        entry["fixed"].append(_run(scenario, fixed_config))
        entry["backoff"].append(_run(scenario, backoff_config))

    summary = {
        family: {
            "kind": entry["kind"],
            "fixed": _summarize(entry["fixed"]),
            "backoff": _summarize(entry["backoff"]),
        }
        for family, entry in families.items()
    }
    outage = summary["long_outage"]
    recovery = summary["recovery_during_outage"]
    return {
        "seed": seed,
        "per_family": per_family,
        "horizon_steps": _HORIZON_STEPS,
        "families": summary,
        "totals": {
            "long_outage_probes_fixed": outage["fixed"]["total_probes"],
            "long_outage_probes_backoff": outage["backoff"]["total_probes"],
            "recovery_success_rate_fixed": recovery["fixed"]["success_rate"],
            "recovery_success_rate_backoff": recovery["backoff"][
                "success_rate"
            ],
            "recovery_mean_detection_delay_fixed": recovery["fixed"][
                "mean_detection_delay_actions"
            ],
            "recovery_mean_detection_delay_backoff": recovery["backoff"][
                "mean_detection_delay_actions"
            ],
        },
    }


def format_report(report: dict) -> str:
    lines = [
        f"Circuit backoff eval (seed {report['seed']}, "
        f"{report['per_family']} scenarios per family, "
        f"{report['horizon_steps']} step horizon)",
        "",
        "| Family | Kind | Handler calls fixed | Handler calls backoff | "
        "Probes fixed | Probes backoff | Success fixed | "
        "Success backoff | Mean detection delay fixed | "
        "Mean detection delay backoff |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for family, entry in report["families"].items():
        fixed, backoff = entry["fixed"], entry["backoff"]

        def delay(side: dict) -> str:
            value = side["mean_detection_delay_actions"]
            return "n/a" if value is None else f"{value:.2f}"

        lines.append(
            f"| {family} | {entry['kind']} | "
            f"{fixed['mean_primary_handler_calls']:.2f} | "
            f"{backoff['mean_primary_handler_calls']:.2f} | "
            f"{fixed['total_probes']} | {backoff['total_probes']} | "
            f"{fixed['success_rate']:.2f} | {backoff['success_rate']:.2f} | "
            f"{delay(fixed)} | {delay(backoff)} |"
        )
    totals = report["totals"]
    lines += [
        "",
        "Long outage probes: "
        f"{totals['long_outage_probes_fixed']} with a fixed cooldown, "
        f"{totals['long_outage_probes_backoff']} with backoff.",
        "Recovery detection delay, mean executed actions: "
        f"{totals['recovery_mean_detection_delay_fixed']} fixed, "
        f"{totals['recovery_mean_detection_delay_backoff']} with backoff.",
    ]
    return "\n".join(lines)
