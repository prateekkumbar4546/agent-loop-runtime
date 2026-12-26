import tempfile
import unittest
from pathlib import Path

from agent_loop_runtime import (
    Action,
    AgentLoop,
    Budget,
    FailureKind,
    GuardrailConfig,
    ScriptedModel,
    ToolRegistry,
    ToolSpec,
)
from agent_loop_runtime.circuit_breaker_eval import run_circuit_breaker_eval
from agent_loop_runtime.errors import make_failure_record
from agent_loop_runtime.guardrails import GuardrailState, Guardrails
from agent_loop_runtime.trace import replay_trace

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
WORDS = [
    "cache", "billing", "index", "queue", "storage", "network",
    "auth", "metrics", "deploy", "backup", "audit", "pricing",
    "shipping", "inventory", "support", "search",
]


def query(i):
    return f"{WORDS[i % len(WORDS)]} topic {i}"


def search(i):
    return Action.tool("search", {"query": query(i)})


def make_registry(calls, fail_first=None, always_fail=False, pattern=None,
                  cost_per_call=0.0):
    registry = ToolRegistry()

    def search_handler(query):
        calls["search"] += 1
        if always_fail:
            raise RuntimeError("primary search unavailable")
        if pattern is not None and pattern(calls["search"]):
            raise RuntimeError("pattern failure")
        if fail_first is not None and calls["search"] <= fail_first:
            raise RuntimeError("transient failure")
        return {"hits": [query]}

    def fallback_handler(query):
        calls["fallback_search"] += 1
        return {"hits": [query], "source": "fallback"}

    def note_handler(value):
        calls["note"] += 1
        return {"noted": value}

    registry.register(
        ToolSpec("search", "Primary search.", SEARCH_SCHEMA, search_handler,
                 cost_usd_per_call=cost_per_call)
    )
    registry.register(
        ToolSpec("fallback_search", "Fallback search.", SEARCH_SCHEMA,
                 fallback_handler)
    )
    registry.register(ToolSpec("note", "Record a note.", NOTE_SCHEMA,
                               note_handler))
    return registry


def run(actions, registry, guardrails=None, budget=None, **kwargs):
    loop = AgentLoop(
        model=ScriptedModel(actions),
        registry=registry,
        budget=budget or Budget(max_steps=40),
        guardrails=guardrails or GuardrailConfig(),
    )
    return loop.run("test task", **kwargs)


def fresh_calls():
    return {"search": 0, "fallback_search": 0, "note": 0}


class CircuitBreakerTests(unittest.TestCase):
    def test_opens_after_threshold_with_varied_arguments(self):
        calls = fresh_calls()
        actions = [search(i) for i in range(20)] + [Action.finish("done")]
        result = run(actions, make_registry(calls, always_fail=True))
        # Five handler failures open the breaker. Three denied calls
        # are recoverable observations; the fourth ends the run.
        self.assertEqual(calls["search"], 5)
        self.assertEqual(result.status, "failure")
        self.assertEqual(result.stop_reason, "guardrail")
        self.assertEqual(result.usage.steps, 9)
        kinds = [entry.observation.error_kind for entry in result.history]
        self.assertEqual(kinds[:5], ["tool_error"] * 5)
        self.assertEqual(kinds[5:], ["circuit_open"] * 4)
        self.assertEqual(result.failures[-1].kind, "circuit_open")
        self.assertTrue(result.failures[-1].recoverable)
        self.assertFalse(result.failures[-1].retryable)

    def test_model_can_pivot_to_fallback_after_denial(self):
        calls = fresh_calls()
        actions = [search(i) for i in range(6)]
        actions.append(
            Action.tool("fallback_search", {"query": query(0)})
        )
        actions.append(Action.finish("answered from fallback"))
        result = run(actions, make_registry(calls, always_fail=True))
        self.assertEqual(result.status, "success")
        self.assertEqual(calls["search"], 5)
        self.assertEqual(calls["fallback_search"], 1)
        self.assertEqual(
            result.history[5].observation.error_kind, "circuit_open"
        )

    def test_success_resets_consecutive_failure_count(self):
        calls = fresh_calls()
        # Fail four, succeed, fail four, succeed: never five in a row.
        fail_calls = {1, 2, 3, 4, 6, 7, 8, 9}
        actions = [search(i) for i in range(10)] + [Action.finish("done")]
        result = run(
            actions,
            make_registry(calls, pattern=lambda n: n in fail_calls),
        )
        self.assertEqual(result.status, "success")
        self.assertEqual(calls["search"], 10)
        self.assertNotIn(
            "circuit_open",
            [entry.observation.error_kind for entry in result.history],
        )

    def test_intermittent_failures_never_trip(self):
        calls = fresh_calls()
        actions = [search(i) for i in range(12)] + [Action.finish("done")]
        result = run(
            actions,
            make_registry(calls, pattern=lambda n: n % 2 == 1),
        )
        self.assertEqual(result.status, "success")
        self.assertEqual(calls["search"], 12)

    def test_validation_errors_do_not_trip(self):
        calls = fresh_calls()
        invalid = [Action.tool("search", {"query": i}) for i in range(8)]
        actions = invalid + [search(0), Action.finish("done")]
        result = run(actions, make_registry(calls))
        self.assertEqual(result.status, "success")
        self.assertEqual(calls["search"], 1)
        kinds = [entry.observation.error_kind for entry in result.history]
        self.assertEqual(kinds[:8], ["validation_error"] * 8)

    def test_unknown_tool_calls_do_not_trip(self):
        calls = fresh_calls()
        actions = [
            Action.tool("missing_tool", {"query": query(i)}) for i in range(6)
        ]
        actions += [search(0), Action.finish("done")]
        result = run(actions, make_registry(calls))
        self.assertEqual(result.status, "success")
        self.assertEqual(calls["search"], 1)

    def test_other_tool_failures_do_not_count_toward_this_tool(self):
        guardrails = Guardrails(GuardrailConfig(circuit_breaker_threshold=3))
        for i, tool in enumerate(("search", "note", "search", "note")):
            arguments = (
                {"query": query(i)} if tool == "search" else {"value": i}
            )
            fingerprint = guardrails.check_before_action(tool, arguments)
            guardrails.record_action(
                fingerprint, ok=False, tool_name=tool,
                arguments={}, failure_kind="tool_error",
            )
        self.assertEqual(guardrails.circuit_state("search"), "closed")
        self.assertEqual(guardrails.circuit_state("note"), "closed")

    def test_cooldown_then_successful_probe_closes(self):
        calls = fresh_calls()
        actions = [search(i) for i in range(5)]
        actions += [Action.tool("note", {"value": i}) for i in range(8)]
        actions += [search(5), search(6), Action.finish("done")]
        result = run(actions, make_registry(calls, fail_first=5))
        self.assertEqual(result.status, "success")
        self.assertEqual(calls["search"], 7)
        self.assertNotIn(
            "circuit_open",
            [entry.observation.error_kind for entry in result.history],
        )

    def test_denied_calls_do_not_advance_cooldown(self):
        calls = fresh_calls()
        # Open the breaker, try twice while open (denied), do the
        # cooldown work, then probe. If denials advanced the
        # cooldown, the probe would be allowed early and the counts
        # below would differ.
        actions = [search(i) for i in range(5)]
        actions += [search(5), search(6)]
        actions += [Action.tool("note", {"value": i}) for i in range(8)]
        actions += [search(7), Action.finish("done")]
        result = run(actions, make_registry(calls, fail_first=5))
        self.assertEqual(result.status, "success")
        self.assertEqual(calls["search"], 6)
        kinds = [entry.observation.error_kind for entry in result.history]
        self.assertEqual(kinds.count("circuit_open"), 2)

    def test_failed_probe_reopens_for_another_cooldown(self):
        calls = fresh_calls()
        actions = [search(i) for i in range(5)]
        actions += [Action.tool("note", {"value": i}) for i in range(8)]
        actions += [search(5)]  # Probe: handler fails, breaker reopens.
        actions += [search(6 + i) for i in range(4)]
        actions.append(Action.finish("done"))
        result = run(actions, make_registry(calls, always_fail=True))
        self.assertEqual(calls["search"], 6)
        self.assertEqual(result.stop_reason, "guardrail")
        self.assertEqual(result.failures[-1].kind, "circuit_open")

    def test_blocked_calls_charge_no_tool_cost(self):
        calls = fresh_calls()
        actions = [search(i) for i in range(7)] + [Action.finish("done")]
        result = run(
            actions,
            make_registry(calls, always_fail=True, cost_per_call=0.01),
            budget=Budget(max_steps=40, max_cost_usd=10.0),
        )
        # Five executed calls at 0.01 each; the two denied calls add
        # model cost only. Model cost per step is small and fixed, so
        # compare against a run with the breaker disabled instead.
        calls_off = fresh_calls()
        result_off = run(
            [search(i) for i in range(7)] + [Action.finish("done")],
            make_registry(calls_off, always_fail=True, cost_per_call=0.01),
            guardrails=GuardrailConfig(circuit_breaker_threshold=0),
            budget=Budget(max_steps=40, max_cost_usd=10.0),
        )
        self.assertEqual(calls["search"], 5)
        self.assertEqual(calls_off["search"], 7)
        self.assertLess(result.usage.cost_usd, result_off.usage.cost_usd)
        self.assertAlmostEqual(
            result_off.usage.cost_usd - result.usage.cost_usd, 0.02, places=6
        )

    def test_disabled_breaker_restores_previous_behaviour(self):
        calls = fresh_calls()
        actions = [search(i) for i in range(10)] + [Action.finish("done")]
        result = run(
            actions,
            make_registry(calls, always_fail=True),
            guardrails=GuardrailConfig(circuit_breaker_threshold=0),
        )
        self.assertEqual(result.status, "success")
        self.assertEqual(calls["search"], 10)

    def test_zero_blocked_attempts_stops_on_first_denial(self):
        calls = fresh_calls()
        actions = [search(i) for i in range(8)] + [Action.finish("done")]
        result = run(
            actions,
            make_registry(calls, always_fail=True),
            guardrails=GuardrailConfig(
                circuit_breaker_max_blocked_attempts=0
            ),
        )
        self.assertEqual(calls["search"], 5)
        self.assertEqual(result.usage.steps, 6)
        self.assertEqual(result.stop_reason, "guardrail")

    def test_zero_cooldown_allows_immediate_probe(self):
        calls = fresh_calls()
        actions = [search(i) for i in range(6)] + [Action.finish("done")]
        result = run(
            actions,
            make_registry(calls, fail_first=5),
            guardrails=GuardrailConfig(circuit_breaker_cooldown_actions=0),
        )
        self.assertEqual(result.status, "success")
        self.assertEqual(calls["search"], 6)

    def test_circuit_state_transitions(self):
        guardrails = Guardrails(
            GuardrailConfig(
                circuit_breaker_threshold=2,
                circuit_breaker_cooldown_actions=2,
            )
        )
        self.assertEqual(guardrails.circuit_state("search"), "closed")
        for i in range(2):
            fingerprint = guardrails.check_before_action(
                "search", {"query": query(i)}
            )
            guardrails.record_action(
                fingerprint, ok=False, tool_name="search",
                arguments={"query": query(i)}, failure_kind="tool_error",
            )
        self.assertEqual(guardrails.circuit_state("search"), "open")
        for i in range(2):
            fingerprint = guardrails.check_before_action(
                "note", {"value": i}
            )
            guardrails.record_action(
                fingerprint, ok=True, tool_name="note",
                arguments={"value": i},
            )
        self.assertEqual(guardrails.circuit_state("search"), "half_open")
        fingerprint = guardrails.check_before_action(
            "search", {"query": query(9)}
        )
        guardrails.record_action(
            fingerprint, ok=True, tool_name="search",
            arguments={"query": query(9)},
        )
        self.assertEqual(guardrails.circuit_state("search"), "closed")

    def test_config_validation_round_trip_and_legacy(self):
        for kwargs in (
            {"circuit_breaker_threshold": -1},
            {"circuit_breaker_cooldown_actions": -1},
            {"circuit_breaker_max_blocked_attempts": -1},
        ):
            with self.assertRaises(ValueError):
                GuardrailConfig(**kwargs)
        config = GuardrailConfig(
            circuit_breaker_threshold=3,
            circuit_breaker_cooldown_actions=4,
            circuit_breaker_max_blocked_attempts=1,
        )
        self.assertEqual(GuardrailConfig.from_dict(config.to_dict()), config)
        legacy = GuardrailConfig.from_dict({"max_retries": 1})
        self.assertEqual(legacy.circuit_breaker_threshold, 5)
        self.assertEqual(legacy.circuit_breaker_cooldown_actions, 8)
        self.assertEqual(legacy.circuit_breaker_max_blocked_attempts, 3)

    def test_state_round_trip_and_legacy(self):
        guardrails = Guardrails(GuardrailConfig(circuit_breaker_threshold=2))
        for i in range(2):
            fingerprint = guardrails.check_before_action(
                "search", {"query": query(i)}
            )
            guardrails.record_action(
                fingerprint, ok=False, tool_name="search",
                arguments={"query": query(i)}, failure_kind="tool_error",
            )
        restored = GuardrailState.from_dict(guardrails.state.to_dict())
        self.assertEqual(restored.circuit_opened_at, {"search": 2})
        self.assertEqual(restored.tool_consecutive_failures, {"search": 2})
        self.assertEqual(restored.recorded_action_count, 2)
        legacy = GuardrailState.from_dict({"action_counts": {"abc": 2}})
        self.assertEqual(legacy.circuit_opened_at, {})
        self.assertEqual(legacy.recorded_action_count, 0)

    def test_open_circuit_survives_checkpoint_resume(self):
        calls = fresh_calls()
        registry = make_registry(calls, always_fail=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            first = run(
                [search(i) for i in range(10)],
                registry,
                budget=Budget(max_steps=5),
                checkpoint_path=path,
            )
            self.assertEqual(first.stop_reason, "budget")
            self.assertEqual(calls["search"], 5)
            actions = [
                search(10),
                Action.tool("fallback_search", {"query": query(0)}),
                Action.finish("answered from fallback"),
            ]
            second = run(
                actions,
                registry,
                budget=Budget(max_steps=40),
                checkpoint_path=path,
                resume_from=path,
            )
        self.assertEqual(second.status, "success")
        # The resumed run inherited the open circuit: the first
        # search call was denied without running the handler.
        self.assertEqual(calls["search"], 5)
        self.assertEqual(
            second.history[5].observation.error_kind, "circuit_open"
        )

    def test_replay_does_not_reexecute_denied_calls(self):
        calls = fresh_calls()
        actions = [search(i) for i in range(6)]
        actions.append(Action.tool("fallback_search", {"query": query(0)}))
        actions.append(Action.finish("answered from fallback"))
        result = run(actions, make_registry(calls, always_fail=True))
        self.assertEqual(result.status, "success")

        replay_calls = fresh_calls()
        report = replay_trace(
            result.trace, make_registry(replay_calls, always_fail=True)
        )
        self.assertTrue(report.ok)
        # Five executed failures replay; the denied call does not run
        # the handler during replay either.
        self.assertEqual(replay_calls["search"], 5)
        self.assertEqual(replay_calls["fallback_search"], 1)

    def test_failure_taxonomy_flags(self):
        record = make_failure_record(
            FailureKind.CIRCUIT_OPEN, "circuit open", step=1,
            tool_name="search",
        )
        self.assertTrue(record.recoverable)
        self.assertFalse(record.retryable)


class CircuitBreakerEvalTests(unittest.TestCase):
    def test_seeded_eval_outcome(self):
        report = run_circuit_breaker_eval(seed=42, per_family=10)
        totals = report["totals"]
        self.assertEqual(
            totals["harm_primary_handler_calls_breaker_on"], 160
        )
        self.assertEqual(
            totals["harm_primary_handler_calls_breaker_off"], 420
        )
        self.assertEqual(totals["legit_circuit_denials_breaker_on"], 0)
        self.assertEqual(totals["legit_success_rate_breaker_on"], 1.0)
        fallback = report["families"]["outage_with_fallback"]
        self.assertEqual(fallback["breaker_on"]["success_rate"], 1.0)
        self.assertEqual(
            fallback["breaker_on"]["mean_primary_handler_calls"], 5.0
        )

    def test_seeded_eval_is_deterministic(self):
        first = run_circuit_breaker_eval(seed=7, per_family=2)
        second = run_circuit_breaker_eval(seed=7, per_family=2)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
