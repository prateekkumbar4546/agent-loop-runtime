import tempfile
import unittest
from pathlib import Path

from agent_loop_runtime import (
    Action,
    AgentLoop,
    Budget,
    BudgetTracker,
    Checkpoint,
    DeadlineExceededError,
    DeadlinePolicy,
    FailureKind,
    GuardrailConfig,
    Observation,
    ScriptedModel,
    ToolRateLimit,
    ToolRegistry,
    ToolSpec,
    replay_trace,
)
from agent_loop_runtime.deadline_eval import run_deadline_eval

VALUE_SCHEMA = {
    "type": "object",
    "properties": {"value": {"type": "integer"}},
    "required": ["value"],
    "additionalProperties": False,
}

POLICY = DeadlinePolicy(
    cleanup_reserve_seconds=2.0,
    default_tool_seconds=3.0,
    min_tool_seconds=0.5,
    cleanup_tools=frozenset({"cleanup"}),
)


class FakeClock:
    def __init__(self, now=100.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def make_registry(clock, calls, work_duration=1.0, cooperative=False):
    registry = ToolRegistry()

    def work(value, deadline_seconds=None):
        calls["work"] += 1
        calls.setdefault("slices", []).append(deadline_seconds)
        done = (
            min(work_duration, deadline_seconds or 0.0)
            if cooperative
            else work_duration
        )
        clock.advance(done)
        return {"done_seconds": done, "value": value}

    def cleanup(value):
        calls["cleanup"] += 1
        clock.advance(0.5)
        return {"cleaned": value}

    registry.register(
        ToolSpec(
            "work", "Do work.", VALUE_SCHEMA, work,
            tokens_per_call=10, cost_usd_per_call=0.001,
            accepts_deadline=True,
        )
    )
    registry.register(
        ToolSpec("cleanup", "Clean up.", VALUE_SCHEMA, cleanup)
    )
    return registry


def run_loop(actions, registry, clock, policy=POLICY, budget=None, **kwargs):
    loop = AgentLoop(
        model=ScriptedModel(actions),
        registry=registry,
        budget=budget or Budget(max_steps=40, max_seconds=10.0),
        deadline=policy,
        time_fn=clock,
        **kwargs,
    )
    return loop.run("deadline test")


class PolicyValidationTests(unittest.TestCase):
    def test_negative_reserve_rejected(self):
        with self.assertRaises(ValueError):
            DeadlinePolicy(cleanup_reserve_seconds=-1.0)

    def test_nonpositive_caps_rejected(self):
        with self.assertRaises(ValueError):
            DeadlinePolicy(default_tool_seconds=0.0)
        with self.assertRaises(ValueError):
            DeadlinePolicy(tool_seconds={"work": -1.0})

    def test_cap_below_minimum_rejected(self):
        with self.assertRaises(ValueError):
            DeadlinePolicy(default_tool_seconds=0.4, min_tool_seconds=0.5)
        with self.assertRaises(ValueError):
            DeadlinePolicy(
                tool_seconds={"work": 0.4}, min_tool_seconds=0.5
            )

    def test_reserve_must_leave_usable_time(self):
        clock = FakeClock()
        registry = make_registry(clock, {"work": 0, "cleanup": 0})
        with self.assertRaises(ValueError):
            AgentLoop(
                model=ScriptedModel([]),
                registry=registry,
                budget=Budget(max_seconds=10.0),
                deadline=DeadlinePolicy(cleanup_reserve_seconds=10.0),
                time_fn=clock,
            )

    def test_policy_dict_round_trip(self):
        policy = DeadlinePolicy.from_dict(POLICY.to_dict())
        self.assertEqual(policy, POLICY)

    def test_cleanup_tools_accepts_any_iterable(self):
        policy = DeadlinePolicy(cleanup_tools=["cleanup", "save"])
        self.assertEqual(policy.cleanup_tools, frozenset({"cleanup", "save"}))


class SliceMathTests(unittest.TestCase):
    def tracker(self):
        return BudgetTracker(Budget(max_seconds=10.0))

    def test_cap_limits_grant(self):
        granted = self.tracker().deadline_slice(POLICY, "work", 0.0)
        self.assertEqual(granted.seconds, 3.0)
        self.assertEqual(granted.usable_remaining_seconds, 8.0)
        self.assertFalse(granted.cleanup)

    def test_per_tool_cap_overrides_default(self):
        policy = DeadlinePolicy(
            default_tool_seconds=3.0, tool_seconds={"work": 1.25}
        )
        granted = self.tracker().deadline_slice(policy, "work", 0.0)
        self.assertEqual(granted.seconds, 1.25)

    def test_usable_remainder_limits_grant(self):
        granted = self.tracker().deadline_slice(POLICY, "work", 6.0)
        self.assertEqual(granted.seconds, 2.0)

    def test_cleanup_tool_may_spend_reserve(self):
        granted = self.tracker().deadline_slice(POLICY, "cleanup", 8.5)
        self.assertEqual(granted.seconds, 1.5)
        self.assertTrue(granted.cleanup)

    def test_spent_usable_time_denies_ordinary_tool(self):
        with self.assertRaises(DeadlineExceededError) as caught:
            self.tracker().deadline_slice(POLICY, "work", 8.0)
        self.assertEqual(caught.exception.kind, FailureKind.DEADLINE_EXCEEDED)
        self.assertEqual(caught.exception.slice_seconds, 0.0)
        self.assertEqual(caught.exception.reserve_seconds, 2.0)

    def test_below_minimum_slice_denied(self):
        with self.assertRaises(DeadlineExceededError) as caught:
            self.tracker().deadline_slice(POLICY, "work", 7.8)
        self.assertAlmostEqual(caught.exception.slice_seconds, 0.2)

    def test_default_policy_grants_whole_remainder(self):
        granted = self.tracker().deadline_slice(
            DeadlinePolicy(), "work", 4.0
        )
        self.assertEqual(granted.seconds, 6.0)

    def test_split_across_remaining_steps(self):
        policy = DeadlinePolicy(split_across_remaining_steps=True)
        granted = self.tracker().deadline_slice(
            policy, "work", 0.0, remaining_steps=5
        )
        self.assertEqual(granted.seconds, 2.0)

    def test_minimum_slice_floors_fair_share(self):
        policy = DeadlinePolicy(
            split_across_remaining_steps=True, min_tool_seconds=0.5
        )
        granted = self.tracker().deadline_slice(
            policy, "work", 0.0, remaining_steps=40
        )
        self.assertEqual(granted.seconds, 0.5)

    def test_cleanup_exempt_from_split(self):
        policy = DeadlinePolicy(
            cleanup_reserve_seconds=2.0,
            cleanup_tools=frozenset({"cleanup"}),
            split_across_remaining_steps=True,
        )
        granted = self.tracker().deadline_slice(
            policy, "cleanup", 8.0, remaining_steps=40
        )
        self.assertEqual(granted.seconds, 2.0)


class RuntimeDeadlineTests(unittest.TestCase):
    def test_cooperative_handler_receives_slice(self):
        clock = FakeClock()
        calls = {"work": 0, "cleanup": 0}
        result = run_loop(
            [
                Action.tool("work", {"value": 1}),
                Action.tool("work", {"value": 2}),
                Action.finish("done"),
            ],
            make_registry(clock, calls, work_duration=4.0, cooperative=True),
            clock,
        )
        self.assertEqual(result.status, "success")
        self.assertEqual(calls["slices"], [3.0, 3.0])
        self.assertEqual(
            [e.observation.deadline_seconds for e in result.history],
            [3.0, 3.0],
        )

    def test_denial_before_execution_and_finish_in_reserve(self):
        clock = FakeClock()
        calls = {"work": 0, "cleanup": 0}
        registry = make_registry(clock, calls, work_duration=8.0)
        result = run_loop(
            [
                Action.tool("work", {"value": 1}),
                Action.tool("work", {"value": 2}),
                Action.finish("done in reserve"),
            ],
            registry,
            clock,
            policy=DeadlinePolicy(
                cleanup_reserve_seconds=2.0, min_tool_seconds=0.5
            ),
        )
        denied = result.history[1].observation
        self.assertFalse(denied.ok)
        self.assertEqual(denied.error_kind, "deadline_exceeded")
        self.assertEqual(calls["work"], 1)
        self.assertEqual(result.status, "success")
        self.assertEqual(result.answer, "done in reserve")
        record = result.failures[-1]
        self.assertEqual(record.kind, "deadline_exceeded")
        self.assertTrue(record.recoverable)
        self.assertFalse(record.retryable)

    def test_denied_call_charges_no_tool_cost(self):
        clock = FakeClock()
        calls = {"work": 0, "cleanup": 0}
        registry = make_registry(clock, calls, work_duration=8.0)
        result = run_loop(
            [
                Action.tool("work", {"value": 1}),
                Action.tool("work", {"value": 2}),
                Action.finish("done"),
            ],
            registry,
            clock,
            policy=DeadlinePolicy(cleanup_reserve_seconds=2.0),
        )
        # One executed work call at 10 tokens; the denial adds no
        # tool tokens. Model charges are the scripted model's own.
        executed = [e for e in result.history if e.observation.ok]
        self.assertEqual(len(executed), 1)

    def test_cleanup_runs_inside_reserve(self):
        clock = FakeClock()
        calls = {"work": 0, "cleanup": 0}
        registry = make_registry(clock, calls, work_duration=8.0)
        result = run_loop(
            [
                Action.tool("work", {"value": 1}),
                Action.tool("work", {"value": 2}),
                Action.tool("cleanup", {"value": 1}),
                Action.finish("done"),
            ],
            registry,
            clock,
            policy=DeadlinePolicy(
                cleanup_reserve_seconds=2.0,
                cleanup_tools=frozenset({"cleanup"}),
            ),
        )
        self.assertEqual(
            result.history[1].observation.error_kind, "deadline_exceeded"
        )
        self.assertTrue(result.history[2].observation.ok)
        self.assertEqual(result.history[2].observation.deadline_seconds, 2.0)
        self.assertEqual(result.status, "success")

    def test_overrun_output_discarded(self):
        clock = FakeClock()
        calls = {"work": 0, "cleanup": 0}
        registry = make_registry(clock, calls, work_duration=4.0)
        result = run_loop(
            [Action.tool("work", {"value": 1}), Action.finish("done")],
            registry,
            clock,
        )
        observation = result.history[0].observation
        self.assertFalse(observation.ok)
        self.assertEqual(observation.error_kind, "deadline_overrun")
        self.assertIsNone(observation.output)
        self.assertEqual(calls["work"], 1)
        self.assertEqual(result.status, "success")
        record = result.failures[-1]
        self.assertTrue(record.recoverable)
        self.assertFalse(record.retryable)

    def test_repeated_overrun_hits_retry_cap(self):
        clock = FakeClock()
        calls = {"work": 0, "cleanup": 0}
        registry = make_registry(clock, calls, work_duration=4.0)
        result = run_loop(
            [Action.tool("work", {"value": 1})] * 6,
            registry,
            clock,
            guardrails=GuardrailConfig(max_retries=1),
        )
        self.assertEqual(result.status, "failure")
        self.assertEqual(result.stop_reason, "guardrail")
        self.assertEqual(result.failures[-1].kind, "retry_exhausted")

    def test_denials_do_not_feed_loop_detection(self):
        clock = FakeClock()
        calls = {"work": 0, "cleanup": 0}
        registry = make_registry(clock, calls, work_duration=8.0)
        actions = [Action.tool("work", {"value": 1})]
        actions += [Action.tool("work", {"value": 2})] * 6
        actions.append(Action.finish("done"))
        result = run_loop(
            actions,
            registry,
            clock,
            policy=DeadlinePolicy(cleanup_reserve_seconds=2.0),
        )
        self.assertEqual(result.status, "success")
        self.assertEqual(calls["work"], 1)

    def test_denial_spends_no_rate_limit_token(self):
        clock = FakeClock()
        calls = {"work": 0, "cleanup": 0}
        registry = make_registry(clock, calls, work_duration=8.0)
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_path = Path(tmp) / "checkpoint.json"
            loop = AgentLoop(
                model=ScriptedModel(
                    [
                        Action.tool("cleanup", {"value": 1}),
                        Action.tool("work", {"value": 1}),
                        Action.finish("done"),
                    ]
                ),
                registry=registry,
                budget=Budget(max_steps=40, max_seconds=10.0),
                guardrails=GuardrailConfig(
                    tool_rate_limits={"work": ToolRateLimit(1.0, 1)}
                ),
                # The first call spends 0.5 of the 1 usable second,
                # leaving work below the 0.75 minimum slice.
                deadline=DeadlinePolicy(
                    cleanup_reserve_seconds=9.0, min_tool_seconds=0.75
                ),
                time_fn=clock,
            )
            result = loop.run(
                "deadline test", checkpoint_path=checkpoint_path
            )
            self.assertEqual(
                result.history[1].observation.error_kind,
                "deadline_exceeded",
            )
            checkpoint = Checkpoint.load(checkpoint_path)
            buckets = checkpoint.guardrail_state.rate_limit_buckets
            self.assertNotIn("work", buckets)

    def test_unknown_tool_in_reserve_stays_unknown(self):
        clock = FakeClock()
        calls = {"work": 0, "cleanup": 0}
        registry = make_registry(clock, calls, work_duration=8.0)
        result = run_loop(
            [
                Action.tool("work", {"value": 1}),
                Action.tool("missing", {"value": 1}),
                Action.finish("done"),
            ],
            registry,
            clock,
            policy=DeadlinePolicy(cleanup_reserve_seconds=2.0),
        )
        self.assertEqual(
            result.history[1].observation.error_kind, "tool_not_found"
        )

    def test_handler_error_keeps_its_kind_past_slice(self):
        clock = FakeClock()
        registry = ToolRegistry()

        def work(value, deadline_seconds=None):
            clock.advance(4.0)
            raise RuntimeError("boom")

        registry.register(
            ToolSpec(
                "work", "Do work.", VALUE_SCHEMA, work,
                accepts_deadline=True,
            )
        )
        result = run_loop(
            [Action.tool("work", {"value": 1}), Action.finish("done")],
            registry,
            clock,
        )
        self.assertEqual(
            result.history[0].observation.error_kind, "tool_error"
        )

    def test_split_policy_in_runtime(self):
        clock = FakeClock()
        calls = {"work": 0, "cleanup": 0}
        result = run_loop(
            [Action.tool("work", {"value": 1}), Action.finish("done")],
            make_registry(clock, calls, cooperative=True),
            clock,
            policy=DeadlinePolicy(split_across_remaining_steps=True),
            budget=Budget(max_steps=5, max_seconds=10.0),
        )
        self.assertEqual(calls["slices"], [2.0])
        self.assertEqual(result.status, "success")

    def test_default_policy_records_no_slice(self):
        clock = FakeClock()
        calls = {"work": 0, "cleanup": 0}
        registry = ToolRegistry()
        registry.register(
            ToolSpec(
                "plain", "Plain.", VALUE_SCHEMA,
                lambda value: {"value": value},
            )
        )
        result = run_loop(
            [Action.tool("plain", {"value": 1}), Action.finish("done")],
            registry,
            clock,
            policy=None,
        )
        self.assertIsNone(result.history[0].observation.deadline_seconds)


class CheckpointAndReplayTests(unittest.TestCase):
    def test_resume_inherits_spent_usable_time(self):
        clock = FakeClock()
        calls = {"work": 0, "cleanup": 0}
        registry = make_registry(
            clock, calls, work_duration=6.0, cooperative=True
        )
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint_path = Path(tmp) / "checkpoint.json"
            first = AgentLoop(
                model=ScriptedModel(
                    [
                        Action.tool("work", {"value": 1}),
                        Action.finish("segment done"),
                    ]
                ),
                registry=registry,
                budget=Budget(max_steps=40, max_seconds=10.0),
                deadline=DeadlinePolicy(
                    cleanup_reserve_seconds=2.0,
                    cleanup_tools=frozenset({"cleanup"}),
                ),
                time_fn=clock,
            )
            # First segment: a cooperative 6 second job inside
            # the 8 usable seconds. Resume under a fresh clock:
            # elapsed time comes from the checkpoint, so the next
            # slice is the 2 usable seconds that remain.
            first.run("deadline test", checkpoint_path=checkpoint_path)
            checkpoint = Checkpoint.load(checkpoint_path)
            self.assertGreaterEqual(checkpoint.usage.elapsed_seconds, 6.0)

            clock2 = FakeClock(now=500.0)
            calls2 = {"work": 0, "cleanup": 0}
            registry2 = make_registry(
                clock2, calls2, work_duration=6.0, cooperative=True
            )
            second = AgentLoop(
                model=ScriptedModel(
                    [
                        Action.tool("work", {"value": 2}),
                        Action.finish("done"),
                    ]
                ),
                registry=registry2,
                budget=Budget(max_steps=40, max_seconds=10.0),
                deadline=DeadlinePolicy(
                    cleanup_reserve_seconds=2.0,
                    cleanup_tools=frozenset({"cleanup"}),
                ),
                time_fn=clock2,
            )
            result = second.run(
                "deadline test", resume_from=checkpoint_path
            )
            work_entries = [
                e for e in result.history if e.action.tool_name == "work"
            ]
            self.assertEqual(
                work_entries[-1].observation.deadline_seconds, 2.0
            )
            self.assertEqual(result.status, "success")

    def test_replay_skips_deadline_denial(self):
        clock = FakeClock()
        calls = {"work": 0, "cleanup": 0}
        registry = make_registry(clock, calls, work_duration=8.0)
        result = run_loop(
            [
                Action.tool("work", {"value": 1}),
                Action.tool("work", {"value": 2}),
                Action.finish("done"),
            ],
            registry,
            clock,
            policy=DeadlinePolicy(cleanup_reserve_seconds=2.0),
        )
        replay_calls = {"work": 0, "cleanup": 0}
        replay_clock = FakeClock()
        report = replay_trace(
            result.trace,
            make_registry(replay_clock, replay_calls, work_duration=8.0),
        )
        self.assertTrue(report.ok)
        self.assertEqual(replay_calls["work"], 1)

    def test_replay_passes_recorded_slice(self):
        clock = FakeClock()
        calls = {"work": 0, "cleanup": 0}
        registry = make_registry(
            clock, calls, work_duration=4.0, cooperative=True
        )
        result = run_loop(
            [Action.tool("work", {"value": 1}), Action.finish("done")],
            registry,
            clock,
        )
        replay_calls = {"work": 0, "cleanup": 0}
        report = replay_trace(
            result.trace,
            make_registry(
                FakeClock(), replay_calls,
                work_duration=4.0, cooperative=True,
            ),
        )
        self.assertTrue(report.ok)
        self.assertEqual(replay_calls["slices"], [3.0])

    def test_old_observation_dict_loads(self):
        observation = Observation.from_dict(
            {"tool_name": "work", "ok": True, "output": 1}
        )
        self.assertIsNone(observation.deadline_seconds)


class ToolSpecDeadlineTests(unittest.TestCase):
    def test_deadline_argument_in_schema_rejected(self):
        schema = {
            "type": "object",
            "properties": {"deadline_seconds": {"type": "number"}},
            "additionalProperties": False,
        }
        with self.assertRaises(ValueError):
            ToolSpec(
                "work", "Do work.", schema,
                lambda deadline_seconds=None: None,
                accepts_deadline=True,
            )

    def test_direct_call_passes_none_deadline(self):
        registry = ToolRegistry()
        registry.register(
            ToolSpec(
                "work", "Do work.", VALUE_SCHEMA,
                lambda value, deadline_seconds=None: deadline_seconds,
                accepts_deadline=True,
            )
        )
        self.assertIsNone(registry.call("work", {"value": 1}))
        self.assertEqual(
            registry.call("work", {"value": 1}, deadline_seconds=2.5), 2.5
        )


class DeadlineEvalTests(unittest.TestCase):
    def test_eval_totals(self):
        report = run_deadline_eval(seed=42, per_family=10)
        totals = report["totals"]
        self.assertEqual(totals["slow_success_rate_policy"], 1.0)
        self.assertEqual(totals["slow_success_rate_no_policy"], 0.0)
        self.assertEqual(totals["slow_work_handler_calls_policy"], 20)
        self.assertEqual(totals["slow_work_handler_calls_no_policy"], 30)
        self.assertEqual(totals["slow_work_successes_policy"], 0.0)
        self.assertEqual(totals["slow_work_successes_no_policy"], 2.0)
        self.assertEqual(totals["cooperative_success_rate_policy"], 1.0)
        self.assertEqual(totals["cooperative_mean_work_calls_policy"], 3.0)
        self.assertEqual(
            totals["cooperative_mean_work_calls_no_policy"], 2.0
        )
        self.assertEqual(totals["short_denials_policy"], 0)
        self.assertEqual(totals["short_success_rate_policy"], 1.0)
        self.assertEqual(totals["late_success_rate_policy"], 0.0)
        self.assertEqual(totals["late_success_rate_no_policy"], 1.0)
        self.assertEqual(totals["late_denials_policy"], 10)
        self.assertEqual(totals["late_work_handler_calls_policy"], 0)


if __name__ == "__main__":
    unittest.main()
