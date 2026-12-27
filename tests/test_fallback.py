import tempfile
import unittest
from pathlib import Path

from agent_loop_runtime import (
    Action,
    AgentLoop,
    Budget,
    Checkpoint,
    DeadlinePolicy,
    FailureKind,
    FallbackPolicy,
    FallbackStep,
    GuardrailConfig,
    Observation,
    ScriptedModel,
    ToolRateLimit,
    ToolRegistry,
    ToolSpec,
    replay_trace,
)
from agent_loop_runtime.fallback_eval import run_fallback_eval

QUERY_SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string"}},
    "required": ["query"],
    "additionalProperties": False,
}
TERM_SCHEMA = {
    "type": "object",
    "properties": {
        "term": {"type": "string"},
        "limit": {"type": "integer"},
    },
    "required": ["term", "limit"],
    "additionalProperties": False,
}


def make_registry(calls, primary_ok=False, fallback_ok=True):
    registry = ToolRegistry()

    def search(query):
        calls["search"] += 1
        if not primary_ok:
            raise RuntimeError("search backend unavailable")
        return {"hits": [query], "source": "search"}

    def cached_search(query):
        calls["cached_search"] += 1
        if not fallback_ok:
            raise RuntimeError("cache backend unavailable")
        return {"hits": [query], "source": "cached_search"}

    def archive_search(query):
        calls["archive_search"] += 1
        return {"hits": [query], "source": "archive_search"}

    registry.register(
        ToolSpec("search", "Search.", QUERY_SCHEMA, search,
                 tokens_per_call=100, cost_usd_per_call=0.01)
    )
    registry.register(
        ToolSpec("cached_search", "Cached search.", QUERY_SCHEMA,
                 cached_search, tokens_per_call=40,
                 cost_usd_per_call=0.004)
    )
    registry.register(
        ToolSpec("archive_search", "Archive search.", QUERY_SCHEMA,
                 archive_search)
    )
    return registry


def fresh_calls():
    return {"search": 0, "cached_search": 0, "archive_search": 0}


def run(actions, registry, fallbacks=None, **kwargs):
    loop = AgentLoop(
        model=ScriptedModel(actions),
        registry=registry,
        budget=kwargs.pop("budget", Budget(max_steps=30)),
        fallbacks=fallbacks,
        **kwargs,
    )
    return loop.run("fallback test")


CHAIN = FallbackPolicy(chains={"search": ["cached_search"]})


class ChainExecutionTests(unittest.TestCase):
    def test_primary_failure_degrades_in_same_step(self):
        calls = fresh_calls()
        result = run(
            [Action.tool("search", {"query": "q1"}),
             Action.finish("done")],
            make_registry(calls),
            fallbacks=CHAIN,
        )
        self.assertEqual(result.status, "success")
        observation = result.history[0].observation
        self.assertTrue(observation.ok)
        self.assertEqual(observation.served_by, "cached_search")
        self.assertEqual(observation.tool_name, "cached_search")
        self.assertEqual(observation.output["source"], "cached_search")
        self.assertIsNone(observation.error)
        self.assertIsNone(observation.error_kind)
        self.assertEqual(calls, {"search": 1, "cached_search": 1,
                                 "archive_search": 0})
        self.assertEqual(result.usage.steps, 2)

    def test_attempts_recorded_in_order(self):
        calls = fresh_calls()
        result = run(
            [Action.tool("search", {"query": "q1"}),
             Action.finish("done")],
            make_registry(calls),
            fallbacks=CHAIN,
        )
        attempts = result.history[0].observation.fallback_attempts
        self.assertEqual([a.tool_name for a in attempts],
                         ["search", "cached_search"])
        self.assertEqual([a.ok for a in attempts], [False, True])
        self.assertEqual(attempts[0].error_kind, "tool_error")
        self.assertEqual(attempts[0].arguments, {"query": "q1"})
        self.assertIsNone(attempts[1].error_kind)
        # The primary failure is still in the failure list.
        self.assertEqual([f.kind for f in result.failures], ["tool_error"])
        self.assertEqual(result.failures[0].tool_name, "search")

    def test_primary_success_never_touches_fallback(self):
        calls = fresh_calls()
        result = run(
            [Action.tool("search", {"query": "q1"}),
             Action.finish("done")],
            make_registry(calls, primary_ok=True),
            fallbacks=CHAIN,
        )
        observation = result.history[0].observation
        self.assertTrue(observation.ok)
        self.assertIsNone(observation.served_by)
        self.assertEqual(observation.fallback_attempts, [])
        self.assertEqual(calls["cached_search"], 0)

    def test_no_policy_keeps_old_behaviour(self):
        calls = fresh_calls()
        result = run(
            [Action.tool("search", {"query": "q1"}),
             Action.finish("done")],
            make_registry(calls),
        )
        observation = result.history[0].observation
        self.assertFalse(observation.ok)
        self.assertEqual(observation.error_kind, "tool_error")
        self.assertEqual(observation.fallback_attempts, [])
        self.assertEqual(calls["cached_search"], 0)

    def test_dict_shorthand_policy(self):
        calls = fresh_calls()
        result = run(
            [Action.tool("search", {"query": "q1"}),
             Action.finish("done")],
            make_registry(calls),
            fallbacks={"search": "cached_search"},
        )
        self.assertTrue(result.history[0].observation.ok)
        self.assertEqual(calls["cached_search"], 1)

    def test_chain_tries_steps_in_order_until_success(self):
        calls = fresh_calls()
        result = run(
            [Action.tool("search", {"query": "q1"}),
             Action.finish("done")],
            make_registry(calls, fallback_ok=False),
            fallbacks=FallbackPolicy(
                chains={"search": ["cached_search", "archive_search"]}
            ),
        )
        observation = result.history[0].observation
        self.assertTrue(observation.ok)
        self.assertEqual(observation.served_by, "archive_search")
        self.assertEqual(
            [a.tool_name for a in observation.fallback_attempts],
            ["search", "cached_search", "archive_search"],
        )

    def test_chain_exhausted_reports_last_attempt_and_summary(self):
        calls = fresh_calls()
        result = run(
            [Action.tool("search", {"query": "q1"}),
             Action.finish("done")],
            make_registry(calls, fallback_ok=False),
            fallbacks=CHAIN,
        )
        observation = result.history[0].observation
        self.assertFalse(observation.ok)
        self.assertIsNone(observation.served_by)
        self.assertEqual(observation.tool_name, "cached_search")
        self.assertEqual(observation.error_kind, "tool_error")
        self.assertIn("fallback chain exhausted", observation.error)
        self.assertIn("search failed (tool_error)", observation.error)
        self.assertIn("cached_search failed (tool_error)",
                      observation.error)
        self.assertIn("cache backend unavailable", observation.error)
        self.assertEqual(result.status, "success")

    def test_fallback_chain_does_not_recurse(self):
        # cached_search has its own chain to archive_search. When
        # cached_search runs as a fallback attempt and fails, its
        # chain must not fire: chains are one level deep.
        calls = fresh_calls()
        result = run(
            [Action.tool("search", {"query": "q1"}),
             Action.finish("done")],
            make_registry(calls, fallback_ok=False),
            fallbacks=FallbackPolicy(
                chains={
                    "search": ["cached_search"],
                    "cached_search": ["archive_search"],
                }
            ),
        )
        self.assertFalse(result.history[0].observation.ok)
        self.assertEqual(calls["archive_search"], 0)

    def test_both_attempts_charged_to_budget(self):
        calls = fresh_calls()
        result = run(
            [Action.tool("search", {"query": "q1"}),
             Action.finish("done")],
            make_registry(calls),
            fallbacks=CHAIN,
        )
        # Plan 50 + act 60 + search 100 + cached 40 + reflect 30
        # + finish act 60.
        self.assertEqual(result.usage.tokens, 340)
        self.assertAlmostEqual(
            result.usage.cost_usd,
            50 * 1e-5 + 60 * 1e-5 + 0.01 + 0.004 + 30 * 1e-5 + 60 * 1e-5,
        )

    def test_budget_stop_on_fallback_charge_is_fatal(self):
        calls = fresh_calls()
        # Enough for plan, act, and the primary charge, not the
        # fallback charge.
        result = run(
            [Action.tool("search", {"query": "q1"}),
             Action.finish("done")],
            make_registry(calls),
            fallbacks=CHAIN,
            budget=Budget(max_steps=30, max_tokens=50 + 60 + 100 + 39),
        )
        self.assertEqual(result.status, "failure")
        self.assertEqual(result.stop_reason, "budget")
        self.assertEqual(calls["cached_search"], 0)
        observation = result.history[0].observation
        self.assertEqual(
            [a.tool_name for a in observation.fallback_attempts],
            ["search", "cached_search"],
        )
        self.assertEqual(observation.fallback_attempts[1].error_kind,
                         "budget_tokens")


class TriggerKindTests(unittest.TestCase):
    def test_validation_error_does_not_trigger(self):
        calls = fresh_calls()
        result = run(
            [Action.tool("search", {"query": 123}),
             Action.finish("done")],
            make_registry(calls),
            fallbacks=CHAIN,
        )
        observation = result.history[0].observation
        self.assertFalse(observation.ok)
        self.assertEqual(observation.error_kind, "validation_error")
        self.assertEqual(calls["cached_search"], 0)
        self.assertEqual(observation.fallback_attempts, [])

    def test_allowlist_denial_does_not_trigger(self):
        calls = fresh_calls()
        result = run(
            [Action.tool("search", {"query": "q1"}),
             Action.finish("done")],
            make_registry(calls),
            fallbacks=CHAIN,
            guardrails=GuardrailConfig(
                allowed_tools=frozenset({"cached_search"})
            ),
        )
        observation = result.history[0].observation
        self.assertFalse(observation.ok)
        self.assertEqual(observation.error_kind, "tool_not_allowed")
        self.assertEqual(calls["cached_search"], 0)

    def test_unknown_tool_does_not_trigger(self):
        calls = fresh_calls()
        result = run(
            [Action.tool("missing", {"query": "q1"}),
             Action.finish("done")],
            make_registry(calls),
            fallbacks=CHAIN,
        )
        observation = result.history[0].observation
        self.assertFalse(observation.ok)
        self.assertEqual(observation.error_kind, "tool_not_found")
        self.assertEqual(calls["cached_search"], 0)

    def test_trigger_kinds_can_be_narrowed(self):
        calls = fresh_calls()
        result = run(
            [Action.tool("search", {"query": "q1"}),
             Action.finish("done")],
            make_registry(calls),
            fallbacks=FallbackPolicy(
                chains={"search": ["cached_search"]},
                trigger_kinds=frozenset({FailureKind.CIRCUIT_OPEN}),
            ),
        )
        self.assertFalse(result.history[0].observation.ok)
        self.assertEqual(calls["cached_search"], 0)

    def test_circuit_open_primary_degrades_without_handler(self):
        calls = fresh_calls()
        actions = [
            Action.tool("search", {"query": f"q{i}"}) for i in range(3)
        ] + [Action.finish("done")]
        result = run(
            actions,
            make_registry(calls),
            fallbacks=CHAIN,
            guardrails=GuardrailConfig(
                circuit_breaker_threshold=2,
                circuit_breaker_cooldown_actions=100,
                max_near_duplicate_action=0,
            ),
        )
        # Two handler failures open the circuit; the third call is
        # denied before execution and degrades instead.
        self.assertEqual(calls["search"], 2)
        self.assertEqual(calls["cached_search"], 3)
        third = result.history[2].observation
        self.assertTrue(third.ok)
        self.assertEqual(third.served_by, "cached_search")
        self.assertEqual(third.fallback_attempts[0].error_kind,
                         "circuit_open")

    def test_rate_limited_primary_degrades(self):
        calls = fresh_calls()
        actions = [
            Action.tool("search", {"query": "q1"}),
            Action.tool("search", {"query": "q2"}),
            Action.finish("done"),
        ]
        result = run(
            actions,
            make_registry(calls, primary_ok=True),
            fallbacks=CHAIN,
            guardrails=GuardrailConfig(
                tool_rate_limits={
                    "search": ToolRateLimit(
                        rate_per_second=0.001, burst=1
                    )
                },
                max_near_duplicate_action=0,
            ),
            time_fn=lambda: 1000.0,
        )
        first, second = (entry.observation for entry in result.history)
        self.assertTrue(first.ok)
        self.assertIsNone(first.served_by)
        self.assertTrue(second.ok)
        self.assertEqual(second.served_by, "cached_search")
        self.assertEqual(second.fallback_attempts[0].error_kind,
                         "rate_limited")

    def test_rate_limited_fallback_is_skipped_by_denial(self):
        calls = fresh_calls()
        result = run(
            [Action.tool("search", {"query": "q1"}),
             Action.finish("done")],
            make_registry(calls, fallback_ok=False),
            fallbacks=FallbackPolicy(
                chains={"search": ["cached_search", "archive_search"]}
            ),
            guardrails=GuardrailConfig(
                tool_rate_limits={
                    "cached_search": ToolRateLimit(
                        rate_per_second=0.001, burst=1
                    )
                },
                max_near_duplicate_action=0,
            ),
            time_fn=lambda: 1000.0,
        )
        # Burst of 1 lets the fallback handler run once and fail;
        # the chain then moves to the archive. A second run step
        # would find the bucket empty. Here the point is the
        # archive still serves after a fallback handler failure.
        observation = result.history[0].observation
        self.assertTrue(observation.ok)
        self.assertEqual(observation.served_by, "archive_search")

    def test_deadline_denied_primary_degrades_to_cleanup(self):
        clock = {"now": 0.0}
        calls = {"search": 0, "cleanup": 0}
        registry = ToolRegistry()

        def search(query):
            calls["search"] += 1
            # Inside the first 8s usable slice, but leaves only
            # 0.1s of usable time, below the minimum slice.
            clock["now"] += 7.9
            return {"hits": [query]}

        def cleanup(query):
            calls["cleanup"] += 1
            clock["now"] += 0.5
            return {"cleaned": query}

        registry.register(
            ToolSpec("search", "Search.", QUERY_SCHEMA, search)
        )
        registry.register(
            ToolSpec("cleanup", "Cleanup.", QUERY_SCHEMA, cleanup)
        )
        actions = [
            Action.tool("search", {"query": "q1"}),
            Action.tool("search", {"query": "q2"}),
            Action.finish("done"),
        ]
        loop = AgentLoop(
            model=ScriptedModel(actions),
            registry=registry,
            budget=Budget(max_steps=10, max_seconds=10.0),
            deadline=DeadlinePolicy(
                cleanup_reserve_seconds=2.0,
                min_tool_seconds=0.5,
                cleanup_tools=frozenset({"cleanup"}),
            ),
            fallbacks=FallbackPolicy(chains={"search": ["cleanup"]}),
            time_fn=lambda: clock["now"],
        )
        result = loop.run("deadline fallback")
        second = result.history[1].observation
        self.assertTrue(second.ok)
        self.assertEqual(second.served_by, "cleanup")
        self.assertEqual(second.fallback_attempts[0].error_kind,
                         "deadline_exceeded")
        self.assertEqual(calls, {"search": 1, "cleanup": 1})


class ArgumentMappingTests(unittest.TestCase):
    def make_term_registry(self, calls):
        registry = ToolRegistry()

        def search(query):
            calls["search"] += 1
            raise RuntimeError("search backend unavailable")

        def cached_search(term, limit):
            calls["cached_search"] += 1
            calls["term"] = term
            calls["limit"] = limit
            return {"hits": [term], "limit": limit}

        registry.register(
            ToolSpec("search", "Search.", QUERY_SCHEMA, search)
        )
        registry.register(
            ToolSpec("cached_search", "Cached.", TERM_SCHEMA,
                     cached_search)
        )
        return registry

    def test_argument_map_and_static_arguments(self):
        calls = {"search": 0, "cached_search": 0}
        result = run(
            [Action.tool("search", {"query": "q1"}),
             Action.finish("done")],
            self.make_term_registry(calls),
            fallbacks=FallbackPolicy(
                chains={
                    "search": [
                        FallbackStep(
                            "cached_search",
                            argument_map={"term": "query"},
                            static_arguments={"limit": 5},
                        )
                    ]
                }
            ),
        )
        self.assertTrue(result.history[0].observation.ok)
        self.assertEqual(calls["term"], "q1")
        self.assertEqual(calls["limit"], 5)
        attempt = result.history[0].observation.fallback_attempts[1]
        self.assertEqual(attempt.arguments, {"term": "q1", "limit": 5})

    def test_mapped_value_overlays_static_default(self):
        step = FallbackStep(
            "cached_search",
            argument_map={"term": "query"},
            static_arguments={"term": "default", "limit": 5},
        )
        arguments, missing = step.build_arguments({"query": "q1"})
        self.assertIsNone(missing)
        self.assertEqual(arguments, {"term": "q1", "limit": 5})

    def test_missing_mapped_source_fails_attempt_without_running(self):
        calls = fresh_calls()
        result = run(
            [Action.tool("search", {"query": "q1"}),
             Action.finish("done")],
            make_registry(calls),
            fallbacks=FallbackPolicy(
                chains={
                    "search": [
                        FallbackStep(
                            "cached_search",
                            argument_map={"query": "missing_key"},
                        ),
                        "archive_search",
                    ]
                }
            ),
        )
        observation = result.history[0].observation
        self.assertTrue(observation.ok)
        self.assertEqual(observation.served_by, "archive_search")
        self.assertEqual(calls["cached_search"], 0)
        failed = observation.fallback_attempts[1]
        self.assertEqual(failed.error_kind, "validation_error")
        self.assertIn("missing_key", failed.error)

    def test_fallback_validation_error_moves_to_next_step(self):
        calls = {"search": 0, "cached_search": 0}
        registry = self.make_term_registry(calls)

        def archive_search(query):
            calls["archive_search"] = calls.get("archive_search", 0) + 1
            return {"hits": [query]}

        registry.register(
            ToolSpec("archive_search", "Archive.", QUERY_SCHEMA,
                     archive_search)
        )
        result = run(
            [Action.tool("search", {"query": "q1"}),
             Action.finish("done")],
            registry,
            fallbacks=FallbackPolicy(
                chains={
                    "search": [
                        # No mapping: passes {"query": ...} to a
                        # schema that wants term and limit.
                        "cached_search",
                        "archive_search",
                    ]
                }
            ),
        )
        observation = result.history[0].observation
        self.assertTrue(observation.ok)
        self.assertEqual(observation.served_by, "archive_search")
        self.assertEqual(observation.fallback_attempts[1].error_kind,
                         "validation_error")
        self.assertEqual(calls["cached_search"], 0)


class GuardrailInteractionTests(unittest.TestCase):
    def test_retry_cap_rescued_by_fallback_success(self):
        calls = fresh_calls()
        actions = [
            Action.tool("search", {"query": "same"}),
            Action.tool("search", {"query": "same"}),
            Action.finish("done"),
        ]
        result = run(
            actions,
            make_registry(calls),
            fallbacks=CHAIN,
            guardrails=GuardrailConfig(
                max_retries=0, max_repeated_action=10,
                max_near_duplicate_action=0,
            ),
        )
        # The first failure crosses max_retries=0, but the
        # fallback serves both steps, so the run continues.
        self.assertEqual(result.status, "success")
        self.assertTrue(
            all(entry.observation.ok for entry in result.history)
        )
        self.assertEqual(calls["cached_search"], 2)

    def test_retry_cap_stands_when_chain_exhausted(self):
        calls = fresh_calls()
        result = run(
            [Action.tool("search", {"query": "same"}),
             Action.finish("done")],
            make_registry(calls, fallback_ok=False),
            fallbacks=CHAIN,
            guardrails=GuardrailConfig(max_retries=0),
        )
        self.assertEqual(result.status, "failure")
        self.assertEqual(result.stop_reason, "guardrail")
        self.assertIn(
            "retry_exhausted", [f.kind for f in result.failures]
        )

    def test_loop_detection_still_bounds_rescued_repeats(self):
        calls = fresh_calls()
        actions = [
            Action.tool("search", {"query": "same"}) for _ in range(6)
        ] + [Action.finish("done")]
        result = run(
            actions,
            make_registry(calls),
            fallbacks=CHAIN,
            guardrails=GuardrailConfig(
                max_retries=100, max_repeated_action=3,
                max_near_duplicate_action=0,
                circuit_breaker_threshold=0,
            ),
        )
        self.assertEqual(result.status, "failure")
        self.assertEqual(result.stop_reason, "guardrail")
        self.assertIn(
            "loop_detected", [f.kind for f in result.failures]
        )

    def test_fallback_attempts_feed_circuit_breaker(self):
        calls = fresh_calls()
        actions = [
            Action.tool("search", {"query": f"q{i}"}) for i in range(3)
        ] + [Action.finish("done")]
        result = run(
            actions,
            make_registry(calls, fallback_ok=False),
            fallbacks=FallbackPolicy(
                chains={"search": ["cached_search", "archive_search"]}
            ),
            guardrails=GuardrailConfig(
                circuit_breaker_threshold=2,
                circuit_breaker_cooldown_actions=100,
                max_retries=100,
                max_repeated_action=100,
                max_near_duplicate_action=0,
            ),
        )
        # After two fallback handler failures the cached circuit
        # opens, so the third step skips its handler by denial
        # and the archive serves.
        self.assertEqual(calls["cached_search"], 2)
        third = result.history[2].observation
        self.assertTrue(third.ok)
        self.assertEqual(third.served_by, "archive_search")
        self.assertEqual(third.fallback_attempts[1].error_kind,
                         "circuit_open")


class PolicyValidationTests(unittest.TestCase):
    def test_self_fallback_rejected(self):
        with self.assertRaises(ValueError):
            FallbackPolicy(chains={"search": ["search"]})

    def test_duplicate_step_rejected(self):
        with self.assertRaises(ValueError):
            FallbackPolicy(
                chains={"search": ["cached_search", "cached_search"]}
            )

    def test_empty_chain_rejected(self):
        with self.assertRaises(ValueError):
            FallbackPolicy(chains={"search": []})

    def test_overlong_chain_rejected(self):
        with self.assertRaises(ValueError):
            FallbackPolicy(
                chains={"search": [f"tool_{i}" for i in range(9)]}
            )

    def test_non_trigger_kind_rejected(self):
        for kind in (
            FailureKind.VALIDATION_ERROR,
            FailureKind.TOOL_NOT_ALLOWED,
            FailureKind.LOOP_DETECTED,
            FailureKind.BUDGET_TOKENS,
        ):
            with self.assertRaises(ValueError):
                FallbackPolicy(
                    chains={"search": ["cached_search"]},
                    trigger_kinds=frozenset({kind}),
                )

    def test_unknown_trigger_kind_rejected(self):
        with self.assertRaises(ValueError):
            FallbackPolicy(
                chains={"search": ["cached_search"]},
                trigger_kinds=frozenset({"not_a_kind"}),
            )

    def test_empty_trigger_kinds_with_chains_rejected(self):
        with self.assertRaises(ValueError):
            FallbackPolicy(
                chains={"search": ["cached_search"]},
                trigger_kinds=frozenset(),
            )

    def test_unregistered_tool_rejected_at_construction(self):
        calls = fresh_calls()
        with self.assertRaises(ValueError):
            AgentLoop(
                model=ScriptedModel([]),
                registry=make_registry(calls),
                fallbacks=FallbackPolicy(
                    chains={"search": ["not_registered"]}
                ),
            )
        with self.assertRaises(ValueError):
            AgentLoop(
                model=ScriptedModel([]),
                registry=make_registry(calls),
                fallbacks=FallbackPolicy(
                    chains={"not_registered": ["cached_search"]}
                ),
            )

    def test_policy_dict_round_trip(self):
        policy = FallbackPolicy(
            chains={
                "search": [
                    FallbackStep(
                        "cached_search",
                        argument_map={"term": "query"},
                        static_arguments={"limit": 5},
                    )
                ]
            },
            trigger_kinds=frozenset({FailureKind.TOOL_ERROR}),
        )
        restored = FallbackPolicy.from_dict(policy.to_dict())
        self.assertEqual(restored.to_dict(), policy.to_dict())

    def test_step_copies_caller_dicts(self):
        argument_map = {"term": "query"}
        step = FallbackStep("cached_search", argument_map=argument_map)
        argument_map["term"] = "changed"
        self.assertEqual(step.argument_map, {"term": "query"})


class PersistenceTests(unittest.TestCase):
    def test_observation_round_trip_with_attempts(self):
        calls = fresh_calls()
        result = run(
            [Action.tool("search", {"query": "q1"}),
             Action.finish("done")],
            make_registry(calls),
            fallbacks=CHAIN,
        )
        observation = result.history[0].observation
        restored = Observation.from_dict(observation.to_dict())
        self.assertEqual(restored.to_dict(), observation.to_dict())
        self.assertEqual(restored.served_by, "cached_search")
        self.assertEqual(len(restored.fallback_attempts), 2)

    def test_old_observation_dict_still_loads(self):
        restored = Observation.from_dict(
            {"tool_name": "search", "ok": True, "output": {"hits": []}}
        )
        self.assertIsNone(restored.served_by)
        self.assertEqual(restored.fallback_attempts, [])

    def test_checkpoint_resume_keeps_degrading(self):
        calls = fresh_calls()
        registry = make_registry(calls)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "checkpoint.json"
            first = AgentLoop(
                model=ScriptedModel(
                    [Action.tool("search", {"query": "q1"})]
                ),
                registry=registry,
                budget=Budget(max_steps=30),
                fallbacks=CHAIN,
            )
            first.run("fallback test", checkpoint_path=path)
            checkpoint = Checkpoint.load(path)
            self.assertEqual(
                checkpoint.history[0].observation.served_by,
                "cached_search",
            )
            second = AgentLoop(
                model=ScriptedModel(
                    [Action.tool("search", {"query": "q2"}),
                     Action.finish("done")]
                ),
                registry=registry,
                budget=Budget(max_steps=30),
                fallbacks=CHAIN,
            )
            result = second.run("fallback test", resume_from=path)
        self.assertEqual(result.status, "success")
        self.assertEqual(result.history[1].observation.served_by,
                         "cached_search")
        self.assertEqual(calls["cached_search"], 2)

    def test_replay_reexecutes_serving_attempt(self):
        calls = fresh_calls()
        result = run(
            [Action.tool("search", {"query": "q1"}),
             Action.finish("done")],
            make_registry(calls),
            fallbacks=CHAIN,
        )
        replay_calls = fresh_calls()
        report = replay_trace(
            result.trace, make_registry(replay_calls)
        )
        self.assertTrue(report.ok, report.to_dict())
        self.assertEqual(replay_calls["search"], 0)
        self.assertEqual(replay_calls["cached_search"], 1)

    def test_replay_exhausted_chain_compares_last_attempt(self):
        calls = fresh_calls()
        result = run(
            [Action.tool("search", {"query": "q1"}),
             Action.finish("done")],
            make_registry(calls, fallback_ok=False),
            fallbacks=CHAIN,
        )
        replay_calls = fresh_calls()
        report = replay_trace(
            result.trace, make_registry(replay_calls, fallback_ok=False)
        )
        self.assertTrue(report.ok, report.to_dict())
        self.assertEqual(replay_calls["cached_search"], 1)


class FallbackEvalTests(unittest.TestCase):
    def test_eval_headline_numbers(self):
        report = run_fallback_eval(seed=42, per_family=10)
        totals = report["totals"]
        self.assertEqual(totals["outage_success_rate_policy"], 1.0)
        self.assertEqual(totals["outage_success_rate_no_policy"], 0.0)
        self.assertEqual(totals["outage_mean_steps_policy"], 2.0)
        self.assertEqual(totals["healthy_fallback_calls_policy"], 0.0)
        self.assertEqual(totals["healthy_success_rate_policy"], 1.0)
        self.assertEqual(totals["both_down_success_rate_policy"], 0.0)
        self.assertGreater(
            totals["both_down_mean_tokens_policy"],
            totals["both_down_mean_tokens_no_policy"],
        )
        self.assertEqual(totals["flaky_success_rate_policy"], 1.0)
        self.assertEqual(totals["flaky_success_rate_no_policy"], 1.0)
        self.assertLess(
            totals["flaky_mean_steps_policy"],
            totals["flaky_mean_steps_no_policy"],
        )
        self.assertEqual(totals["flaky_served_by_fallback_policy"], 10)


if __name__ == "__main__":
    unittest.main()
