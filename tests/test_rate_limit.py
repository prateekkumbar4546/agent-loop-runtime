import json
import tempfile
import unittest
from pathlib import Path

from agent_loop_runtime import (
    Action,
    AgentLoop,
    Budget,
    FailureKind,
    GuardrailConfig,
    Guardrails,
    RateLimitError,
    ScriptedModel,
    ToolRateLimit,
    ToolRegistry,
    ToolSpec,
    replay_trace,
)
from agent_loop_runtime.errors import GuardrailError, ToolNotAllowedError
from agent_loop_runtime.guardrails import GuardrailState
from agent_loop_runtime.rate_limit_eval import run_rate_limit_eval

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


class FakeClock:
    def __init__(self, now=100.0):
        self.now = now

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def make_guardrails(clock, limits=None, **kwargs):
    if limits is None:
        limits = {"search": ToolRateLimit(1.0, 3)}
    return Guardrails(
        GuardrailConfig(tool_rate_limits=limits, **kwargs),
        time_fn=clock,
    )


def attempt(guardrails, tool, i, ok=True):
    arguments = {"query": query(i)} if tool == "search" else {"value": i}
    fingerprint = guardrails.check_before_action(tool, arguments)
    guardrails.record_action(
        fingerprint,
        ok=ok,
        tool_name=tool,
        arguments=arguments,
        failure_kind=None if ok else "tool_error",
    )
    return fingerprint


def make_registry(calls, search_handler=None):
    registry = ToolRegistry()

    def search(query):
        calls["search"] += 1
        if search_handler is not None:
            return search_handler(query)
        return {"hits": [query]}

    def note(value):
        calls["note"] += 1
        return {"noted": value}

    registry.register(
        ToolSpec(
            "search",
            "Primary search.",
            SEARCH_SCHEMA,
            search,
            tokens_per_call=10,
            cost_usd_per_call=0.001,
        )
    )
    registry.register(
        ToolSpec(
            "note",
            "Record a note.",
            NOTE_SCHEMA,
            note,
            tokens_per_call=5,
            cost_usd_per_call=0.0005,
        )
    )
    return registry


def run_loop(actions, registry, clock, config=None, budget=None, **kwargs):
    loop = AgentLoop(
        model=ScriptedModel(actions),
        registry=registry,
        budget=budget or Budget(max_steps=40),
        guardrails=config
        or GuardrailConfig(
            tool_rate_limits={"search": ToolRateLimit(1.0, 3)}
        ),
        time_fn=clock,
    )
    return loop.run("test task", **kwargs)


def search_action(i):
    return Action.tool("search", {"query": query(i)})


def note_action(i):
    return Action.tool("note", {"value": i})


class TokenBucketTests(unittest.TestCase):
    def test_burst_then_denied_with_retry_after(self):
        clock = FakeClock()
        guardrails = make_guardrails(clock)
        for i in range(3):
            attempt(guardrails, "search", i)
        self.assertEqual(guardrails.rate_limit_tokens("search"), 0.0)
        with self.assertRaises(RateLimitError) as caught:
            guardrails.check_before_action("search", {"query": query(3)})
        self.assertEqual(caught.exception.kind, FailureKind.RATE_LIMITED)
        self.assertEqual(caught.exception.retry_after_seconds, 1.0)
        self.assertIn("retry-after 1 seconds", str(caught.exception))

    def test_refill_is_proportional_to_elapsed_time(self):
        clock = FakeClock()
        guardrails = make_guardrails(
            clock, limits={"search": ToolRateLimit(2.0, 1)}
        )
        attempt(guardrails, "search", 0)
        clock.advance(0.25)
        with self.assertRaises(RateLimitError) as caught:
            guardrails.check_before_action("search", {"query": query(1)})
        self.assertEqual(caught.exception.retry_after_seconds, 0.25)
        clock.advance(0.25)
        attempt(guardrails, "search", 1)
        self.assertEqual(guardrails.rate_limit_tokens("search"), 0.0)

    def test_refill_is_capped_at_burst_after_idle(self):
        clock = FakeClock()
        guardrails = make_guardrails(clock)
        attempt(guardrails, "search", 0)
        clock.advance(3600.0)
        self.assertEqual(guardrails.rate_limit_tokens("search"), 3.0)
        for i in range(1, 4):
            attempt(guardrails, "search", i)
        with self.assertRaises(RateLimitError):
            guardrails.check_before_action("search", {"query": query(4)})

    def test_denied_calls_spend_nothing(self):
        clock = FakeClock()
        guardrails = make_guardrails(clock)
        for i in range(3):
            attempt(guardrails, "search", i)
        for i in range(3, 8):
            with self.assertRaises(RateLimitError) as caught:
                guardrails.check_before_action(
                    "search", {"query": query(i)}
                )
            self.assertEqual(caught.exception.retry_after_seconds, 1.0)
        self.assertEqual(guardrails.rate_limit_tokens("search"), 0.0)
        clock.advance(1.0)
        attempt(guardrails, "search", 8)

    def test_other_tools_are_unaffected(self):
        clock = FakeClock()
        guardrails = make_guardrails(
            clock,
            limits={
                "search": ToolRateLimit(1.0, 1),
                "note": ToolRateLimit(1.0, 2),
            },
        )
        attempt(guardrails, "search", 0)
        with self.assertRaises(RateLimitError):
            guardrails.check_before_action("search", {"query": query(1)})
        # The note bucket is independent and still full.
        attempt(guardrails, "note", 0)
        attempt(guardrails, "note", 1)
        with self.assertRaises(RateLimitError):
            guardrails.check_before_action("note", {"value": 2})
        # A tool with no configured limit is never denied.
        self.assertIsNone(guardrails.rate_limit_tokens("other"))
        self.assertIsNone(guardrails.rate_limit_retry_after("other"))
        attempt(guardrails, "other", 0)

    def test_no_limit_by_default(self):
        clock = FakeClock()
        guardrails = Guardrails(GuardrailConfig(), time_fn=clock)
        for i in range(10):
            attempt(guardrails, "search", i)
        self.assertEqual(guardrails.state.rate_limit_buckets, {})

    def test_clock_moving_backwards_grants_nothing(self):
        clock = FakeClock(now=100.0)
        guardrails = make_guardrails(
            clock, limits={"search": ToolRateLimit(1.0, 1)}
        )
        attempt(guardrails, "search", 0)
        clock.now = 0.0
        with self.assertRaises(RateLimitError) as caught:
            guardrails.check_before_action("search", {"query": query(1)})
        self.assertEqual(caught.exception.retry_after_seconds, 1.0)
        # Returning to the original time must not refill twice:
        # the interval before the checkpoint was already accounted.
        clock.now = 100.0
        with self.assertRaises(RateLimitError):
            guardrails.check_before_action("search", {"query": query(1)})
        clock.advance(1.0)
        attempt(guardrails, "search", 1)

    def test_fractional_rate_retry_after(self):
        clock = FakeClock()
        guardrails = make_guardrails(
            clock, limits={"search": ToolRateLimit(0.5, 1)}
        )
        attempt(guardrails, "search", 0)
        self.assertEqual(guardrails.rate_limit_retry_after("search"), 2.0)
        clock.advance(1.0)
        self.assertEqual(guardrails.rate_limit_tokens("search"), 0.5)
        self.assertEqual(guardrails.rate_limit_retry_after("search"), 1.0)

    def test_inspection_does_not_spend_or_mutate(self):
        clock = FakeClock()
        guardrails = make_guardrails(clock)
        attempt(guardrails, "search", 0)
        before = dict(guardrails.state.rate_limit_buckets["search"])
        clock.advance(0.5)
        self.assertEqual(guardrails.rate_limit_tokens("search"), 2.5)
        self.assertEqual(guardrails.rate_limit_retry_after("search"), 0.0)
        self.assertEqual(
            guardrails.state.rate_limit_buckets["search"], before
        )


class ConfigAndStateTests(unittest.TestCase):
    def test_rate_limit_validation(self):
        for args in (
            (0.0, 1),
            (-1.0, 1),
            (float("inf"), 1),
            (float("nan"), 1),
            (True, 1),
            ("1", 1),
            (1.0, 0),
            (1.0, -1),
            (1.0, 1.5),
            (1.0, True),
        ):
            with self.assertRaises(ValueError, msg=str(args)):
                ToolRateLimit(*args)

    def test_config_validation_and_coercion(self):
        config = GuardrailConfig(
            tool_rate_limits={
                "search": {"rate_per_second": 2.0, "burst": 5},
                "note": (0.5, 1),
            }
        )
        self.assertEqual(
            config.tool_rate_limits["search"], ToolRateLimit(2.0, 5)
        )
        self.assertEqual(
            config.tool_rate_limits["note"], ToolRateLimit(0.5, 1)
        )
        for limits in (
            {"": ToolRateLimit(1.0, 1)},
            {"search": "fast"},
            {"search": {"rate_per_second": 1.0}},
            {"search": (1.0,)},
            {"search": (0.0, 1)},
            [("search", ToolRateLimit(1.0, 1))],
        ):
            with self.assertRaises(ValueError, msg=str(limits)):
                GuardrailConfig(tool_rate_limits=limits)

    def test_config_round_trip_and_legacy(self):
        config = GuardrailConfig(
            tool_rate_limits={"search": ToolRateLimit(2.0, 5)}
        )
        self.assertEqual(GuardrailConfig.from_dict(config.to_dict()), config)
        legacy = GuardrailConfig.from_dict({"max_retries": 1})
        self.assertEqual(legacy.tool_rate_limits, {})

    def test_state_round_trip_and_legacy(self):
        clock = FakeClock()
        guardrails = make_guardrails(clock)
        for i in range(3):
            attempt(guardrails, "search", i)
        restored = Guardrails(
            guardrails.config,
            GuardrailState.from_dict(guardrails.state.to_dict()),
            time_fn=clock,
        )
        # The restored bucket is still drained: no reset loophole.
        self.assertEqual(restored.rate_limit_tokens("search"), 0.0)
        with self.assertRaises(RateLimitError):
            restored.check_before_action("search", {"query": query(3)})
        legacy = GuardrailState.from_dict({"recorded_action_count": 2})
        self.assertEqual(legacy.rate_limit_buckets, {})
        with self.assertRaises(ValueError):
            GuardrailState.from_dict(
                {"rate_limit_buckets": {"search": {"tokens": "many"}}}
            )


class GuardrailInteractionTests(unittest.TestCase):
    def test_allowlist_denial_spends_no_token(self):
        clock = FakeClock()
        guardrails = make_guardrails(clock, allowed_tools=frozenset({"note"}))
        with self.assertRaises(ToolNotAllowedError):
            guardrails.check_before_action("search", {"query": query(0)})
        self.assertEqual(guardrails.rate_limit_tokens("search"), 3.0)
        self.assertEqual(guardrails.state.rate_limit_buckets, {})

    def test_circuit_denial_spends_no_token(self):
        clock = FakeClock()
        guardrails = make_guardrails(
            clock,
            limits={"search": ToolRateLimit(1.0, 10)},
            circuit_breaker_threshold=2,
            circuit_breaker_cooldown_actions=8,
            circuit_breaker_max_blocked_attempts=100,
        )
        attempt(guardrails, "search", 0, ok=False)
        attempt(guardrails, "search", 1, ok=False)
        self.assertEqual(guardrails.rate_limit_tokens("search"), 8.0)
        for i in range(2, 5):
            with self.assertRaises(Exception) as caught:
                guardrails.check_before_action(
                    "search", {"query": query(i)}
                )
            self.assertEqual(
                caught.exception.kind, FailureKind.CIRCUIT_OPEN
            )
        self.assertEqual(guardrails.rate_limit_tokens("search"), 8.0)

    def test_loop_denial_spends_no_token(self):
        clock = FakeClock()
        guardrails = make_guardrails(
            clock, limits={"search": ToolRateLimit(1.0, 10)}
        )
        for _ in range(3):
            fingerprint = guardrails.check_before_action(
                "search", {"query": query(0)}
            )
            guardrails.record_action(
                fingerprint,
                ok=True,
                tool_name="search",
                arguments={"query": query(0)},
            )
        self.assertEqual(guardrails.rate_limit_tokens("search"), 7.0)
        with self.assertRaises(GuardrailError) as caught:
            guardrails.check_before_action("search", {"query": query(0)})
        self.assertEqual(caught.exception.kind, FailureKind.LOOP_DETECTED)
        self.assertEqual(guardrails.rate_limit_tokens("search"), 7.0)


class RuntimeRateLimitTests(unittest.TestCase):
    def test_denied_call_runs_no_handler_and_charges_no_tool_cost(self):
        clock = FakeClock()
        calls = {"search": 0, "note": 0}
        actions = [search_action(i) for i in range(6)]
        actions.append(Action.finish("done"))
        result = run_loop(actions, make_registry(calls), clock)
        self.assertEqual(result.status, "success")
        self.assertEqual(calls["search"], 3)
        kinds = [entry.observation.error_kind for entry in result.history]
        self.assertEqual(kinds.count("rate_limited"), 3)
        for entry in result.history:
            if entry.observation.error_kind == "rate_limited":
                self.assertIn("retry-after", entry.observation.error)
        # Tool tokens and cost are charged for the 3 executed
        # searches only. Model charges: plan 50, act 60 per step
        # (7 steps), reflect 30 per tool step (6 steps).
        self.assertEqual(
            result.usage.tokens, 50 + 7 * 60 + 6 * 30 + 3 * 10
        )
        expected_cost = (
            50 * 0.00001 + 7 * 60 * 0.00001 + 6 * 30 * 0.00001 + 3 * 0.001
        )
        self.assertAlmostEqual(result.usage.cost_usd, expected_cost, places=10)
        failure = result.failures[0]
        self.assertEqual(failure.kind, "rate_limited")
        self.assertTrue(failure.recoverable)
        self.assertFalse(failure.retryable)

    def test_model_can_pivot_to_other_tool_after_denial(self):
        clock = FakeClock()
        calls = {"search": 0, "note": 0}
        actions = [search_action(i) for i in range(4)]
        actions += [note_action(0), note_action(1), Action.finish("done")]
        result = run_loop(actions, make_registry(calls), clock)
        self.assertEqual(result.status, "success")
        self.assertEqual(calls, {"search": 3, "note": 2})

    def test_validation_and_handler_failures_spend_tokens(self):
        clock = FakeClock()
        calls = {"search": 0, "note": 0}

        def flaky(query):
            raise RuntimeError("primary search unavailable")

        registry = make_registry(calls, search_handler=flaky)
        actions = [
            Action.tool("search", {"query": 123}),  # validation error
            search_action(0),  # handler error
            search_action(1),  # handler error, bucket now empty
            search_action(2),  # rate limited
            Action.finish("done"),
        ]
        result = run_loop(actions, registry, clock)
        kinds = [entry.observation.error_kind for entry in result.history]
        self.assertEqual(
            kinds,
            ["validation_error", "tool_error", "tool_error", "rate_limited"],
        )
        self.assertEqual(calls["search"], 2)

    def test_bucket_survives_checkpoint_resume(self):
        clock = FakeClock()
        calls = {"search": 0, "note": 0}
        registry = make_registry(calls)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            first = run_loop(
                [search_action(i) for i in range(3)],
                registry,
                clock,
                budget=Budget(max_steps=3),
                checkpoint_path=path,
            )
            self.assertEqual(first.stop_reason, "budget")
            self.assertEqual(calls["search"], 3)
            saved = json.loads(path.read_text(encoding="utf-8"))
            bucket = saved["guardrail_state"]["rate_limit_buckets"]["search"]
            self.assertEqual(bucket["tokens"], 0.0)
            # Resume at the same instant: the bucket is still
            # drained, so the next search is denied, not reset.
            second = run_loop(
                [search_action(3), Action.finish("done")],
                registry,
                clock,
                checkpoint_path=path,
                resume_from=path,
            )
            kinds = [
                entry.observation.error_kind for entry in second.history
            ]
            self.assertEqual(kinds.count("rate_limited"), 1)
            self.assertEqual(calls["search"], 3)
            # Only elapsed time refills it. After one second on the
            # clock, a further resume lets one search through.
            clock.advance(1.0)
            third = run_loop(
                [search_action(4), Action.finish("done")],
                registry,
                clock,
                checkpoint_path=path,
                resume_from=path,
            )
            self.assertEqual(third.status, "success")
            self.assertEqual(calls["search"], 4)

    def test_replay_does_not_rerun_rate_limited_calls(self):
        clock = FakeClock()
        calls = {"search": 0, "note": 0}
        actions = [search_action(i) for i in range(5)]
        actions.append(Action.finish("done"))
        result = run_loop(actions, make_registry(calls), clock)
        self.assertEqual(calls["search"], 3)
        replay_calls = {"search": 0, "note": 0}
        report = replay_trace(result.trace, make_registry(replay_calls))
        self.assertTrue(report.ok)
        # Only the 3 executed searches re-run; the 2 denied calls
        # match as denials without touching the handler.
        self.assertEqual(replay_calls["search"], 3)


class RateLimitEvalTests(unittest.TestCase):
    def test_seeded_eval_outcome(self):
        report = run_rate_limit_eval(seed=42, per_family=10)
        totals = report["totals"]
        self.assertEqual(totals["burst_handler_calls_limited"], 30)
        self.assertEqual(totals["burst_handler_calls_unlimited"], 209)
        self.assertEqual(totals["burst_denials_limited"], 179)
        self.assertEqual(totals["burst_mean_tool_cost_usd_limited"], 0.003)
        self.assertEqual(
            totals["burst_mean_tool_cost_usd_unlimited"], 0.0209
        )
        self.assertEqual(totals["paced_denials_limited"], 0)
        self.assertEqual(totals["paced_success_rate_limited"], 1.0)
        self.assertEqual(totals["recovery_success_rate_limited"], 1.0)
        # Recovery costs extra steps with the limiter: the honest
        # tradeoff, measured rather than hidden.
        self.assertEqual(totals["recovery_mean_steps_limited"], 8.0)
        self.assertEqual(totals["recovery_mean_steps_unlimited"], 5.0)
        burst = report["families"]["burst"]
        self.assertEqual(burst["limited"]["success_rate"], 0.0)
        self.assertEqual(burst["unlimited"]["success_rate"], 1.0)
        pivot = report["families"]["burst_then_pivot"]
        self.assertEqual(pivot["limited"]["success_rate"], 1.0)
        self.assertEqual(
            pivot["limited"]["mean_primary_handler_calls"], 3.0
        )

    def test_seeded_eval_is_deterministic(self):
        first = run_rate_limit_eval(seed=7, per_family=2)
        second = run_rate_limit_eval(seed=7, per_family=2)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
