"""Deterministic mock models for tests, examples, and evaluation.

No network, no randomness, no clock reads. Token and cost charges are
fixed constants so budget behaviour in tests and evals is exact and
reproducible. A real model integration only needs the same three
methods: plan, act, reflect.
"""

from __future__ import annotations

from .runtime import Action, HistoryEntry, Plan, Reflection

PLAN_TOKENS = 50
ACT_TOKENS = 60
REFLECT_TOKENS = 30
COST_PER_TOKEN_USD = 0.00001


def _cost(tokens: int) -> float:
    return round(tokens * COST_PER_TOKEN_USD, 10)


class DeterministicMockModel:
    """Base class with fixed charges. Subclasses override act()."""

    plan_steps: list[str] = []

    def plan(self, task: str, tool_schemas: list[dict]) -> Plan:
        return Plan(
            goal=task,
            steps=list(self.plan_steps),
            tokens=PLAN_TOKENS,
            cost_usd=_cost(PLAN_TOKENS),
        )

    def act(self, task: str, plan: Plan, history: list[HistoryEntry]) -> Action:
        raise NotImplementedError

    def reflect(
        self, task: str, plan: Plan, history: list[HistoryEntry]
    ) -> Reflection:
        last = history[-1] if history else None
        made_progress = bool(last and last.observation.ok)
        note = "last tool call succeeded" if made_progress else "last step failed"
        return Reflection(
            made_progress=made_progress,
            note=note,
            tokens=REFLECT_TOKENS,
            cost_usd=_cost(REFLECT_TOKENS),
        )

    def tool_action(
        self, tool_name: str, arguments: dict | None = None, rationale: str = ""
    ) -> Action:
        return Action.tool(
            tool_name,
            arguments or {},
            rationale=rationale,
            tokens=ACT_TOKENS,
            cost_usd=_cost(ACT_TOKENS),
        )

    def finish_action(self, answer: str, rationale: str = "") -> Action:
        return Action.finish(
            answer, rationale=rationale, tokens=ACT_TOKENS, cost_usd=_cost(ACT_TOKENS)
        )


class ScriptedModel(DeterministicMockModel):
    """Plays back a fixed list of actions, then finishes.

    Useful for guardrail and budget tests where the exact action
    sequence is the point. ``progress`` optionally scripts the
    reflection progress flags; the last flag repeats.
    """

    def __init__(
        self,
        actions: list[Action],
        progress: list[bool] | None = None,
        plan_steps: list[str] | None = None,
    ):
        self._actions = list(actions)
        self._progress = list(progress) if progress else [True]
        self._act_calls = 0
        self._reflect_calls = 0
        if plan_steps is not None:
            self.plan_steps = plan_steps

    def act(self, task: str, plan: Plan, history: list[HistoryEntry]) -> Action:
        index = self._act_calls
        self._act_calls += 1
        if index < len(self._actions):
            action = self._actions[index]
            if action.tokens == 0:
                action.tokens = ACT_TOKENS
                action.cost_usd = _cost(ACT_TOKENS)
            return action
        return self.finish_action("script exhausted")

    def reflect(
        self, task: str, plan: Plan, history: list[HistoryEntry]
    ) -> Reflection:
        index = min(self._reflect_calls, len(self._progress) - 1)
        self._reflect_calls += 1
        return Reflection(
            made_progress=self._progress[index],
            note="scripted reflection",
            tokens=REFLECT_TOKENS,
            cost_usd=_cost(REFLECT_TOKENS),
        )
