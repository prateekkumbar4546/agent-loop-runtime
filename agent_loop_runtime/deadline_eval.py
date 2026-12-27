"""Seeded evaluation of deadline budget propagation.

A run with a wall-clock budget used to discover time trouble only
at the top of the next loop iteration: one slow tool could spend
the whole budget, including the time needed to finish or clean
up, and the next step simply failed. Deadline propagation grants
each tool call a slice of the usable remainder before it starts,
holds a cleanup reserve back from ordinary tools, and denies a
call that cannot be granted a minimum slice while the reserve is
still intact.

Each scenario runs the full loop twice on the same scripted
clock: once with a policy (10s budget, 2s cleanup reserve, 3s
per-call cap, 0.5s minimum slice, ``cleanup`` may spend the
reserve) and once with no policy, where each call is granted the
whole remainder and only a return past the hard budget is an
overrun. Time is scripted, never slept through, so every count
is exact and reproducible.

Families:

- ``slow_tool_reserve`` (harm): the work handler ignores its
  deadline and takes about 4 seconds. The model reacts to two
  overruns, or one denial, by running cleanup and finishing.
  With the policy the cap turns the first two calls into
  overruns, their output is discarded, and cleanup still runs
  inside the reserve. Without it the first two calls succeed,
  the third runs past the hard budget, and the run dies at the
  next loop top before cleanup. Task success is cleanup
  succeeding and the run finishing, so the policy side honestly
  trades work successes for a preserved ending.
- ``cooperative_work`` (tradeoff): the handler accepts
  ``deadline_seconds`` and does as much of a 4 second job as the
  slice allows. The model repeats until 8 seconds of work are
  done. Both sides succeed; the cap costs extra calls and steps
  because no call may take more than 3 seconds of slice.
- ``short_calls`` (legitimate): half-second calls, well inside
  every slice. The policy should change nothing.
- ``late_start_min_slice`` (tradeoff): other work spends 7.6 to
  7.9 seconds before the first work call. The usable remainder
  is below the minimum slice, so the policy denies a call that
  would in fact have fitted in the reserve. That refusal is the
  price of protecting the reserve without knowing the future.

The scenarios are synthetic templates with seeded variation in
durations and call counts, and the counts are exact by
construction, so this measures the propagation mechanics, not a
real model or a real tool. Reflections always report progress,
so the no-progress guardrail stays out of the comparison.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass

from .budgets import Budget, DeadlinePolicy
from .mock_model import DeterministicMockModel
from .runtime import Action, AgentLoop, HistoryEntry, Plan, Reflection
from .tools import ToolRegistry, ToolSpec

_VALUE_SCHEMA = {
    "type": "object",
    "properties": {"value": {"type": "integer"}},
    "required": ["value"],
    "additionalProperties": False,
}

_BUDGET_SECONDS = 10.0
_RESERVE_SECONDS = 2.0
_CAP_SECONDS = 3.0
_MIN_SLICE_SECONDS = 0.5
_POLICY = DeadlinePolicy(
    cleanup_reserve_seconds=_RESERVE_SECONDS,
    default_tool_seconds=_CAP_SECONDS,
    min_tool_seconds=_MIN_SLICE_SECONDS,
    cleanup_tools=frozenset({"cleanup"}),
)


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
    duration: float
    attempts: int


@dataclass
class _Outcome:
    success: bool
    finished: bool
    steps: int
    work_handler_calls: int
    work_successes: int
    denials: int
    overruns: int
    cleanup_calls: int
    elapsed_seconds: float


class _DeadlineModel(DeterministicMockModel):
    """Scripted caller shapes, driven by history like a real model."""

    def __init__(self, scenario: _Scenario, clock: _FakeClock):
        self._scenario = scenario
        self._clock = clock

    def act(self, task: str, plan: Plan, history: list[HistoryEntry]) -> Action:
        family = self._scenario.family
        work = [e for e in history if e.action.tool_name == "work"]
        cleanup = [e for e in history if e.action.tool_name == "cleanup"]
        if family == "slow_tool_reserve":
            overruns = sum(
                1 for e in work if e.observation.error_kind == "deadline_overrun"
            )
            denials = sum(
                1 for e in work if e.observation.error_kind == "deadline_exceeded"
            )
            if cleanup:
                return self.finish_action("cleaned up")
            if overruns >= 2 or denials >= 1 or len(work) >= 3:
                return self.tool_action("cleanup", {"value": 1})
            return self.tool_action("work", {"value": len(work)})
        if family == "cooperative_work":
            done = sum(
                e.observation.output["done_seconds"]
                for e in work
                if e.observation.ok
            )
            if done >= 8.0 or len(work) >= 6:
                return self.finish_action("work complete")
            return self.tool_action("work", {"value": len(work)})
        if family == "short_calls":
            if len(work) >= self._scenario.attempts:
                return self.finish_action("short calls done")
            return self.tool_action("work", {"value": len(work)})
        # late_start_min_slice: time passes in act, standing in
        # for other work, then one call is attempted.
        if not work:
            self._clock.advance(self._scenario.duration)
            return self.tool_action("work", {"value": 1})
        return self.finish_action("late start handled")

    def reflect(self, task, plan, history):
        return Reflection(made_progress=True, note="eval reflection")


def _registry(scenario: _Scenario, clock: _FakeClock, calls: dict) -> ToolRegistry:
    registry = ToolRegistry()

    def work(value: int, deadline_seconds=None) -> dict:
        calls["work"] += 1
        if scenario.family == "cooperative_work":
            done = min(4.0, deadline_seconds or 0.0)
            clock.advance(done)
            return {"done_seconds": done}
        # In the late start family the duration is the time other
        # work spent before the call, and the call itself is 1s.
        clock.advance(
            1.0 if scenario.family == "late_start_min_slice"
            else scenario.duration
        )
        return {"value": value}

    def cleanup(value: int) -> dict:
        calls["cleanup"] += 1
        clock.advance(0.5)
        return {"cleaned": value}

    registry.register(
        ToolSpec(
            "work",
            "Do work.",
            _VALUE_SCHEMA,
            work,
            tokens_per_call=10,
            cost_usd_per_call=0.001,
            accepts_deadline=True,
        )
    )
    registry.register(
        ToolSpec("cleanup", "Clean up.", _VALUE_SCHEMA, cleanup)
    )
    return registry


def _task_success(scenario: _Scenario, result, calls: dict) -> bool:
    work_ok = sum(
        1
        for entry in result.history
        if entry.action.tool_name == "work" and entry.observation.ok
    )
    if scenario.family == "slow_tool_reserve":
        cleanup_ok = any(
            entry.action.tool_name == "cleanup" and entry.observation.ok
            for entry in result.history
        )
        return cleanup_ok and result.status == "success"
    if scenario.family == "cooperative_work":
        done = sum(
            entry.observation.output["done_seconds"]
            for entry in result.history
            if entry.action.tool_name == "work" and entry.observation.ok
        )
        return done >= 8.0 and result.status == "success"
    if scenario.family == "short_calls":
        return work_ok >= scenario.attempts and result.status == "success"
    return work_ok >= 1 and result.status == "success"


def _run(scenario: _Scenario, with_policy: bool) -> _Outcome:
    calls = {"work": 0, "cleanup": 0}
    clock = _FakeClock()
    loop = AgentLoop(
        model=_DeadlineModel(scenario, clock),
        registry=_registry(scenario, clock, calls),
        budget=Budget(max_steps=40, max_seconds=_BUDGET_SECONDS),
        deadline=_POLICY if with_policy else None,
        time_fn=clock,
    )
    result = loop.run(f"deadline eval: {scenario.family}")
    return _Outcome(
        success=_task_success(scenario, result, calls),
        finished=result.status == "success",
        steps=result.usage.steps,
        work_handler_calls=calls["work"],
        work_successes=sum(
            1
            for entry in result.history
            if entry.action.tool_name == "work" and entry.observation.ok
        ),
        denials=sum(
            1
            for entry in result.history
            if entry.observation.error_kind == "deadline_exceeded"
        ),
        overruns=sum(
            1
            for entry in result.history
            if entry.observation.error_kind == "deadline_overrun"
        ),
        cleanup_calls=calls["cleanup"],
        elapsed_seconds=round(result.usage.elapsed_seconds, 4),
    )


def generate_scenarios(seed: int = 42, per_family: int = 10) -> list[_Scenario]:
    rng = random.Random(seed)
    scenarios: list[_Scenario] = []
    for _ in range(per_family):
        scenarios.append(
            _Scenario(
                "slow_tool_reserve", "harm",
                duration=rng.choice([3.75, 4.0, 4.25]), attempts=3,
            )
        )
    for _ in range(per_family):
        scenarios.append(
            _Scenario("cooperative_work", "tradeoff", duration=4.0, attempts=6)
        )
    for _ in range(per_family):
        scenarios.append(
            _Scenario(
                "short_calls", "legit",
                duration=0.5, attempts=rng.randint(5, 7),
            )
        )
    for _ in range(per_family):
        scenarios.append(
            _Scenario(
                "late_start_min_slice", "tradeoff",
                duration=rng.choice([7.6, 7.8, 7.9]), attempts=1,
            )
        )
    return scenarios


def _summarize(outcomes: list[_Outcome]) -> dict:
    def mean(values) -> float:
        return round(statistics.mean(values), 4) if outcomes else 0.0

    return {
        "scenarios": len(outcomes),
        "success_rate": mean([o.success for o in outcomes]),
        "finished_rate": mean([o.finished for o in outcomes]),
        "mean_work_handler_calls": mean(
            [o.work_handler_calls for o in outcomes]
        ),
        "total_work_handler_calls": sum(
            o.work_handler_calls for o in outcomes
        ),
        "mean_work_successes": mean([o.work_successes for o in outcomes]),
        "total_denials": sum(o.denials for o in outcomes),
        "total_overruns": sum(o.overruns for o in outcomes),
        "mean_cleanup_calls": mean([o.cleanup_calls for o in outcomes]),
        "mean_steps": mean([o.steps for o in outcomes]),
        "mean_elapsed_seconds": mean(
            [o.elapsed_seconds for o in outcomes]
        ),
    }


def run_deadline_eval(seed: int = 42, per_family: int = 10) -> dict:
    scenarios = generate_scenarios(seed=seed, per_family=per_family)
    families: dict[str, dict] = {}
    for scenario in scenarios:
        entry = families.setdefault(
            scenario.family,
            {"kind": scenario.kind, "policy": [], "no_policy": []},
        )
        entry["policy"].append(_run(scenario, with_policy=True))
        entry["no_policy"].append(_run(scenario, with_policy=False))

    summary = {
        family: {
            "kind": entry["kind"],
            "policy": _summarize(entry["policy"]),
            "no_policy": _summarize(entry["no_policy"]),
        }
        for family, entry in families.items()
    }
    slow = summary["slow_tool_reserve"]
    cooperative = summary["cooperative_work"]
    short = summary["short_calls"]
    late = summary["late_start_min_slice"]
    return {
        "seed": seed,
        "per_family": per_family,
        "budget_seconds": _BUDGET_SECONDS,
        "reserve_seconds": _RESERVE_SECONDS,
        "cap_seconds": _CAP_SECONDS,
        "min_slice_seconds": _MIN_SLICE_SECONDS,
        "families": summary,
        "totals": {
            "slow_success_rate_policy": slow["policy"]["success_rate"],
            "slow_success_rate_no_policy": slow["no_policy"]["success_rate"],
            "slow_work_handler_calls_policy": slow["policy"][
                "total_work_handler_calls"
            ],
            "slow_work_handler_calls_no_policy": slow["no_policy"][
                "total_work_handler_calls"
            ],
            "slow_work_successes_policy": slow["policy"][
                "mean_work_successes"
            ],
            "slow_work_successes_no_policy": slow["no_policy"][
                "mean_work_successes"
            ],
            "cooperative_success_rate_policy": cooperative["policy"][
                "success_rate"
            ],
            "cooperative_mean_work_calls_policy": cooperative["policy"][
                "mean_work_handler_calls"
            ],
            "cooperative_mean_work_calls_no_policy": cooperative[
                "no_policy"
            ]["mean_work_handler_calls"],
            "short_denials_policy": short["policy"]["total_denials"],
            "short_success_rate_policy": short["policy"]["success_rate"],
            "late_success_rate_policy": late["policy"]["success_rate"],
            "late_success_rate_no_policy": late["no_policy"]["success_rate"],
            "late_denials_policy": late["policy"]["total_denials"],
            "late_work_handler_calls_policy": late["policy"][
                "total_work_handler_calls"
            ],
        },
    }


def format_report(report: dict) -> str:
    lines = [
        f"Deadline eval (seed {report['seed']}, "
        f"{report['per_family']} scenarios per family, "
        f"budget {report['budget_seconds']:g}s, "
        f"reserve {report['reserve_seconds']:g}s, "
        f"cap {report['cap_seconds']:g}s, "
        f"minimum slice {report['min_slice_seconds']:g}s)",
        "",
        "| Family | Kind | Success policy | Success no policy | "
        "Work calls policy | Work calls no policy | Denials policy | "
        "Overruns policy | Mean steps policy | "
        "Mean steps no policy |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for family, entry in report["families"].items():
        policy = entry["policy"]
        no_policy = entry["no_policy"]
        lines.append(
            f"| {family} | {entry['kind']} | "
            f"{policy['success_rate']:.2f} | "
            f"{no_policy['success_rate']:.2f} | "
            f"{policy['mean_work_handler_calls']:.2f} | "
            f"{no_policy['mean_work_handler_calls']:.2f} | "
            f"{policy['total_denials']} | "
            f"{policy['total_overruns']} | "
            f"{policy['mean_steps']:.2f} | "
            f"{no_policy['mean_steps']:.2f} |"
        )
    totals = report["totals"]
    lines += [
        "",
        "Slow tool cleanup and finish success: "
        f"{totals['slow_success_rate_policy']:.2f} with the policy, "
        f"{totals['slow_success_rate_no_policy']:.2f} without; "
        "work handler calls "
        f"{totals['slow_work_handler_calls_policy']} against "
        f"{totals['slow_work_handler_calls_no_policy']}, mean work "
        f"successes {totals['slow_work_successes_policy']:.2f} "
        f"against {totals['slow_work_successes_no_policy']:.2f}.",
        "Cooperative work mean calls: "
        f"{totals['cooperative_mean_work_calls_policy']:.2f} with "
        "the policy, "
        f"{totals['cooperative_mean_work_calls_no_policy']:.2f} "
        "without, at the same success rate.",
        "Short call denials with the policy: "
        f"{totals['short_denials_policy']}.",
        "Late start success: "
        f"{totals['late_success_rate_policy']:.2f} with the policy, "
        f"{totals['late_success_rate_no_policy']:.2f} without; "
        f"{totals['late_denials_policy']} denials and "
        f"{totals['late_work_handler_calls_policy']} handler calls "
        "with the policy.",
    ]
    return "\n".join(lines)
