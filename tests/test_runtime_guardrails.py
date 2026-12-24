import unittest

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
from agent_loop_runtime.errors import classify_exception, make_failure_record

EMPTY = {"type": "object", "properties": {}, "additionalProperties": False}
ONE_ARG = {
    "type": "object",
    "properties": {"value": {"type": "integer"}},
    "required": ["value"],
    "additionalProperties": False,
}


def registry_with_echo_and_fail():
    registry = ToolRegistry()
    registry.register(
        ToolSpec("echo", "Echo a value.", ONE_ARG, lambda value: {"value": value})
    )

    def always_fail():
        raise RuntimeError("boom")

    registry.register(ToolSpec("always_fail", "Always fails.", EMPTY, always_fail))
    registry.register(ToolSpec("ping", "Ping.", EMPTY, lambda: "pong"))
    return registry


def run(model, budget=None, guardrails=None, registry=None, **kwargs):
    loop = AgentLoop(
        model=model,
        registry=registry or registry_with_echo_and_fail(),
        budget=budget or Budget(max_steps=20),
        guardrails=guardrails,
        **kwargs,
    )
    return loop.run("test task")


class RuntimeTests(unittest.TestCase):
    def test_finish_action_succeeds_and_charges_usage(self):
        model = ScriptedModel([Action.tool("ping"), Action.finish("done")])
        result = run(model)
        self.assertEqual(result.status, "success")
        self.assertEqual(result.stop_reason, "finished")
        self.assertEqual(result.answer, "done")
        self.assertEqual(result.usage.steps, 2)
        self.assertGreater(result.usage.tokens, 0)
        phases = [event.phase for event in result.trace.events]
        self.assertEqual(
            phases, ["plan", "act", "observe", "reflect", "act", "stop"]
        )

    def test_success_predicate_stops_without_finish(self):
        model = ScriptedModel([Action.tool("ping")] * 5)
        result = run(
            model,
            success_predicate=lambda history: any(
                entry.observation.output == "pong" for entry in history
            ),
        )
        self.assertEqual(result.status, "success")
        self.assertEqual(result.stop_reason, "success_predicate")
        self.assertEqual(result.usage.steps, 1)

    def test_step_budget_stops_run(self):
        model = ScriptedModel([Action.tool("echo", {"value": i}) for i in range(10)])
        result = run(model, budget=Budget(max_steps=3))
        self.assertEqual(result.status, "failure")
        self.assertEqual(result.stop_reason, "budget")
        self.assertEqual(result.failures[-1].kind, FailureKind.BUDGET_STEPS.value)

    def test_token_budget_stops_run(self):
        model = ScriptedModel([Action.tool("ping"), Action.finish("done")])
        # Plan alone charges 50 tokens.
        result = run(model, budget=Budget(max_tokens=60))
        self.assertEqual(result.stop_reason, "budget")
        self.assertEqual(result.failures[-1].kind, FailureKind.BUDGET_TOKENS.value)

    def test_time_budget_with_fake_clock(self):
        ticks = iter([0.0, 0.0, 100.0, 100.0, 100.0])
        model = ScriptedModel([Action.tool("ping"), Action.finish("done")])
        result = run(
            model,
            budget=Budget(max_seconds=10.0),
            time_fn=lambda: next(ticks, 100.0),
        )
        self.assertEqual(result.stop_reason, "budget")
        self.assertEqual(result.failures[-1].kind, FailureKind.BUDGET_TIME.value)

    def test_model_error_is_classified(self):
        class BrokenModel(ScriptedModel):
            def act(self, task, plan, history):
                raise RuntimeError("model exploded")

        result = run(BrokenModel([]))
        self.assertEqual(result.status, "failure")
        self.assertEqual(result.stop_reason, "model_error")
        self.assertEqual(result.failures[-1].kind, FailureKind.MODEL_ERROR.value)

    def test_unknown_tool_is_recoverable_observation(self):
        model = ScriptedModel([Action.tool("missing_tool"), Action.finish("recovered")])
        result = run(model)
        self.assertEqual(result.status, "success")
        self.assertFalse(result.history[0].observation.ok)
        self.assertEqual(
            result.history[0].observation.error_kind,
            FailureKind.TOOL_NOT_FOUND.value,
        )

    def test_validation_error_is_recoverable(self):
        model = ScriptedModel(
            [Action.tool("echo", {"value": "not an int"}), Action.finish("fixed")]
        )
        result = run(model)
        self.assertEqual(result.status, "success")
        self.assertEqual(
            result.history[0].observation.error_kind,
            FailureKind.VALIDATION_ERROR.value,
        )


class GuardrailTests(unittest.TestCase):
    def test_allowlist_denies_but_run_can_recover(self):
        model = ScriptedModel([Action.tool("ping"), Action.finish("ok")])
        result = run(model, guardrails=GuardrailConfig(allowed_tools=frozenset({"echo"})))
        self.assertEqual(result.status, "success")
        self.assertEqual(
            result.history[0].observation.error_kind,
            FailureKind.TOOL_NOT_ALLOWED.value,
        )
        self.assertTrue(result.failures[0].recoverable)

    def test_retry_cap_stops_after_max_retries(self):
        model = ScriptedModel([Action.tool("always_fail")] * 10)
        result = run(model, guardrails=GuardrailConfig(max_retries=2))
        self.assertEqual(result.status, "failure")
        self.assertEqual(result.stop_reason, "guardrail")
        kinds = [failure.kind for failure in result.failures]
        self.assertIn(FailureKind.RETRY_EXHAUSTED.value, kinds)
        # First attempt plus two retries.
        self.assertEqual(result.usage.steps, 3)

    def test_loop_detection_on_repeated_identical_action(self):
        model = ScriptedModel([Action.tool("ping")] * 10)
        result = run(model, guardrails=GuardrailConfig(max_repeated_action=3))
        self.assertEqual(result.stop_reason, "guardrail")
        self.assertEqual(result.failures[-1].kind, FailureKind.LOOP_DETECTED.value)
        self.assertEqual(result.usage.steps, 4)

    def test_loop_detection_on_two_action_cycle(self):
        registry = registry_with_echo_and_fail()
        registry.register(ToolSpec("pong", "Pong.", EMPTY, lambda: "ping"))
        actions = [Action.tool("ping"), Action.tool("pong")] * 5
        result = run(
            ScriptedModel(actions),
            guardrails=GuardrailConfig(max_repeated_action=10),
            registry=registry,
        )
        self.assertEqual(result.failures[-1].kind, FailureKind.LOOP_DETECTED.value)

    def test_no_progress_cap(self):
        actions = [Action.tool("echo", {"value": i}) for i in range(10)]
        model = ScriptedModel(actions, progress=[False])
        result = run(model, guardrails=GuardrailConfig(max_no_progress=3))
        self.assertEqual(result.stop_reason, "guardrail")
        self.assertEqual(result.failures[-1].kind, FailureKind.NO_PROGRESS.value)
        self.assertEqual(result.usage.steps, 3)

    def test_progress_resets_no_progress_counter(self):
        actions = [Action.tool("echo", {"value": i}) for i in range(4)]
        actions.append(Action.finish("done"))
        model = ScriptedModel(actions, progress=[False, False, True, False])
        result = run(model, guardrails=GuardrailConfig(max_no_progress=3))
        self.assertEqual(result.status, "success")

    def test_observation_truncation(self):
        registry = ToolRegistry()
        registry.register(
            ToolSpec("long", "Long output.", EMPTY, lambda: "x" * 500)
        )
        model = ScriptedModel([Action.tool("long"), Action.finish("done")])
        result = run(
            model,
            guardrails=GuardrailConfig(max_observation_chars=100),
            registry=registry,
        )
        observation = result.history[0].observation
        self.assertTrue(observation.truncated)
        self.assertLess(len(observation.output), 130)


class TaxonomyTests(unittest.TestCase):
    def test_classify_plain_exceptions(self):
        self.assertEqual(classify_exception(KeyError("x")), FailureKind.TOOL_NOT_FOUND)
        self.assertEqual(classify_exception(RuntimeError("x")), FailureKind.TOOL_ERROR)
        self.assertEqual(classify_exception(TimeoutError()), FailureKind.BUDGET_TIME)

    def test_retryable_and_recoverable_flags(self):
        tool_error = make_failure_record(FailureKind.TOOL_ERROR, "boom", step=1)
        self.assertTrue(tool_error.retryable)
        self.assertTrue(tool_error.recoverable)
        validation = make_failure_record(
            FailureKind.VALIDATION_ERROR, "bad args", step=1
        )
        self.assertFalse(validation.retryable)
        self.assertTrue(validation.recoverable)
        budget = make_failure_record(FailureKind.BUDGET_STEPS, "cap", step=1)
        self.assertFalse(budget.retryable)
        self.assertFalse(budget.recoverable)


if __name__ == "__main__":
    unittest.main()
