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
    argument_similarity,
    canonicalize_arguments,
)
from agent_loop_runtime.guardrails import GuardrailState, Guardrails
from agent_loop_runtime.loop_detection_eval import run_loop_detection_eval

SEARCH_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string"},
        "limit": {"type": "integer"},
        "page": {"type": "integer"},
        "request_id": {"type": "string"},
    },
    "required": ["query"],
    "additionalProperties": False,
}
ASSIGN_SCHEMA = {
    "type": "object",
    "properties": {
        "ticket_id": {"type": "string"},
        "team": {"type": "string"},
        "priority": {"type": "string"},
        "notify": {"type": "boolean"},
        "channel": {"type": "string"},
        "region": {"type": "string"},
    },
    "required": ["ticket_id"],
    "additionalProperties": False,
}


def registry():
    reg = ToolRegistry()
    reg.register(
        ToolSpec("search", "Search.", SEARCH_SCHEMA, lambda **kw: {"hits": []})
    )
    reg.register(
        ToolSpec("assign", "Assign.", ASSIGN_SCHEMA, lambda **kw: {"ok": True})
    )
    return reg


def run_actions(actions, guardrails=None):
    loop = AgentLoop(
        model=ScriptedModel(actions),
        registry=registry(),
        budget=Budget(max_steps=30),
        guardrails=guardrails or GuardrailConfig(),
    )
    return loop.run("test task")


def search(query, **extra):
    return Action.tool("search", {"query": query, **extra})


class CanonicalizeTests(unittest.TestCase):
    def test_case_whitespace_punctuation_and_filler(self):
        self.assertEqual(
            canonicalize_arguments({"query": "  Please Cache   Invalidation! "}),
            {"query": "cache invalidation"},
        )

    def test_numeric_forms_unify(self):
        self.assertEqual(canonicalize_arguments({"limit": "10"}), {"limit": 10})
        self.assertEqual(canonicalize_arguments({"limit": 10.0}), {"limit": 10})
        self.assertEqual(canonicalize_arguments({"limit": "2.5"}), {"limit": 2.5})

    def test_bool_stays_distinct_from_number(self):
        self.assertIs(canonicalize_arguments({"flag": True})["flag"], True)
        self.assertNotEqual(
            argument_similarity({"flag": True, "query": "cache invalidation x"},
                                {"flag": 1, "query": "cache invalidation x"}),
            1.0,
        )

    def test_volatile_keys_dropped_only_when_others_remain(self):
        self.assertEqual(
            canonicalize_arguments({"query": "cache", "request_id": "abc"}),
            {"query": "cache"},
        )
        # A lone volatile argument is kept, so such calls do not all
        # collapse into one fingerprint.
        self.assertEqual(
            canonicalize_arguments({"request_id": "abc"}),
            {"request_id": "abc"},
        )

    def test_id_keys_are_not_volatile(self):
        self.assertEqual(
            canonicalize_arguments({"ticket_id": "T-1", "team": "Billing"}),
            {"ticket_id": "t 1", "team": "billing"},
        )

    def test_scalar_list_order_ignored_dict_list_order_kept(self):
        self.assertEqual(
            canonicalize_arguments({"ids": [3, 1, 2]}),
            canonicalize_arguments({"ids": [1, 2, 3]}),
        )
        self.assertNotEqual(
            canonicalize_arguments({"rows": [{"a": 1}, {"a": 2}]}),
            canonicalize_arguments({"rows": [{"a": 2}, {"a": 1}]}),
        )

    def test_nested_arguments(self):
        self.assertEqual(
            canonicalize_arguments({"filter": {"Status": " Open ", "limit": "5"}}),
            {"filter": {"Status": "open", "limit": 5}},
        )


class SimilarityTests(unittest.TestCase):
    def test_identical_and_reordered_score_one(self):
        self.assertEqual(
            argument_similarity({"query": "cache invalidation"},
                                {"query": "Cache  invalidation!"}),
            1.0,
        )
        self.assertEqual(
            argument_similarity({"query": "cache invalidation strategies"},
                                {"query": "strategies cache invalidation"}),
            1.0,
        )

    def test_small_addition_scores_high_distinct_scores_low(self):
        suffix = argument_similarity(
            {"query": "cache invalidation strategies production services"},
            {"query": "cache invalidation strategies production services x7f2"},
        )
        self.assertGreaterEqual(suffix, 0.85)
        distinct = argument_similarity(
            {"query": "redis cluster setup"},
            {"query": "kafka consumer lag"},
        )
        self.assertEqual(distinct, 0.0)

    def test_template_queries_stay_below_default_threshold(self):
        score = argument_similarity(
            {"query": "configure redis cluster settings"},
            {"query": "configure kafka cluster settings"},
        )
        self.assertLess(score, GuardrailConfig().near_duplicate_threshold)


class NearDuplicateGuardrailTests(unittest.TestCase):
    def test_cosmetic_variation_hits_repeated_cap(self):
        actions = [
            search("cache invalidation strategies production", limit=10),
            search("CACHE INVALIDATION STRATEGIES PRODUCTION!", limit=10),
            search("please cache invalidation strategies production", limit=10),
            search("Cache invalidation strategies production.", limit=10),
            Action.finish("done"),
        ]
        result = run_actions(actions)
        self.assertEqual(result.stop_reason, "guardrail")
        self.assertEqual(result.failures[-1].kind, FailureKind.LOOP_DETECTED.value)
        self.assertEqual(result.usage.steps, 4)

    def test_fresh_request_ids_do_not_reset_the_cap(self):
        actions = [
            search(
                "cache invalidation strategies production",
                request_id=f"req-{index}",
            )
            for index in range(6)
        ]
        result = run_actions(actions)
        self.assertEqual(result.stop_reason, "guardrail")
        self.assertEqual(result.usage.steps, 4)

    def test_word_order_rotations_blocked_as_near_duplicates(self):
        orders = [
            "cache invalidation strategies production",
            "production strategies invalidation cache",
            "invalidation strategies production cache",
            "strategies production cache invalidation",
            "cache strategies production invalidation",
            "invalidation cache production strategies",
        ]
        result = run_actions([search(query) for query in orders])
        self.assertEqual(result.stop_reason, "guardrail")
        self.assertEqual(result.failures[-1].kind, FailureKind.LOOP_DETECTED.value)
        self.assertIn("near-duplicate", result.failures[-1].message)
        self.assertEqual(result.usage.steps, 5)

    def test_numeric_jitter_blocked(self):
        query = "cache invalidation strategies production services guide"
        actions = [
            search(query, limit=limit) for limit in (10, 11, 12, 11, 10, 12)
        ]
        result = run_actions(actions)
        self.assertEqual(result.stop_reason, "guardrail")
        self.assertEqual(result.usage.steps, 5)

    def test_pagination_is_not_flagged(self):
        query = "cache invalidation strategies production services guide"
        actions = [search(query, page=page) for page in range(1, 9)]
        actions.append(Action.finish("done"))
        result = run_actions(actions)
        self.assertEqual(result.status, "success")
        self.assertEqual(result.usage.steps, 9)

    def test_widening_limit_is_not_flagged(self):
        query = "cache invalidation strategies production services guide"
        actions = [
            search(query, limit=limit)
            for limit in (5, 10, 20, 40, 80, 160, 320, 640)
        ]
        actions.append(Action.finish("done"))
        self.assertEqual(run_actions(actions).status, "success")

    def test_batch_over_distinct_ids_is_not_flagged(self):
        settings = {
            "team": "billing",
            "priority": "high",
            "notify": True,
            "channel": "email",
            "region": "us",
        }
        actions = [
            Action.tool("assign", {"ticket_id": f"T-{index}", **settings})
            for index in range(1, 9)
        ]
        actions.append(Action.finish("done"))
        self.assertEqual(run_actions(actions).status, "success")

    def test_batch_exemption_breaks_when_an_id_repeats(self):
        settings = {
            "team": "billing",
            "priority": "high",
            "notify": True,
            "channel": "email",
            "region": "us",
        }
        actions = [
            Action.tool("assign", {"ticket_id": f"T-{index}", **settings})
            for index in (1, 2, 3, 4, 1, 2)
        ]
        result = run_actions(actions)
        self.assertEqual(result.stop_reason, "guardrail")
        self.assertEqual(result.usage.steps, 5)

    def test_query_refinement_is_not_flagged(self):
        tokens = (
            "cache invalidation strategies production services "
            "reliability guide overview"
        ).split()
        actions = [
            search(" ".join(tokens[:count])) for count in range(1, 9)
        ]
        actions.append(Action.finish("done"))
        self.assertEqual(run_actions(actions).status, "success")

    def test_distinct_template_queries_are_not_flagged(self):
        actions = [
            search(f"configure {term} cluster settings")
            for term in (
                "redis", "kafka", "postgres", "mysql",
                "mongodb", "cassandra", "elasticsearch", "rabbitmq",
            )
        ]
        actions.append(Action.finish("done"))
        self.assertEqual(run_actions(actions).status, "success")

    def test_short_query_suffix_is_a_known_miss(self):
        # Two shared tokens plus a fresh suffix scores 0.8, below the
        # default threshold. This is the documented tradeoff that
        # keeps distinct template queries unflagged.
        actions = [
            search(f"cache invalidation x{index}f2") for index in range(8)
        ]
        actions.append(Action.finish("done"))
        self.assertEqual(run_actions(actions).status, "success")

    def test_similar_calls_outside_the_window_are_not_flagged(self):
        guardrails = Guardrails(GuardrailConfig())
        orders = [
            "cache invalidation strategies production",
            "production strategies invalidation cache",
            "invalidation strategies production cache",
            "strategies production cache invalidation",
        ]
        for query in orders:
            fingerprint = guardrails.check_before_action(
                "search", {"query": query}
            )
            guardrails.record_action(
                fingerprint, True, tool_name="search",
                arguments={"query": query},
            )
        for index in range(16):
            fingerprint = guardrails.check_before_action(
                "echo", {"value": index}
            )
            guardrails.record_action(
                fingerprint, True, tool_name="echo",
                arguments={"value": index},
            )
        # The four similar searches have left the recent window.
        guardrails.check_before_action(
            "search", {"query": "cache strategies production invalidation"}
        )

    def test_near_duplicate_layer_can_be_disabled(self):
        orders = [
            "cache invalidation strategies production",
            "production strategies invalidation cache",
            "invalidation strategies production cache",
            "strategies production cache invalidation",
            "cache strategies production invalidation",
            "invalidation cache production strategies",
        ]
        actions = [search(query) for query in orders]
        actions.append(Action.finish("done"))
        result = run_actions(
            actions,
            guardrails=GuardrailConfig(max_near_duplicate_action=0),
        )
        self.assertEqual(result.status, "success")

    def test_canonicalize_off_restores_exact_fingerprinting(self):
        actions = [
            search("cache invalidation strategies production", limit=10),
            search("CACHE INVALIDATION STRATEGIES PRODUCTION!", limit=10),
            search("please cache invalidation strategies production", limit=10),
            search("Cache invalidation strategies production.", limit=10),
            Action.finish("done"),
        ]
        result = run_actions(
            actions,
            guardrails=GuardrailConfig(
                canonicalize_arguments=False, max_near_duplicate_action=0
            ),
        )
        self.assertEqual(result.status, "success")

    def test_retry_cap_counts_cosmetic_retries(self):
        reg = ToolRegistry()

        def always_fail(**kwargs):
            raise RuntimeError("boom")

        reg.register(ToolSpec("search", "Search.", SEARCH_SCHEMA, always_fail))
        actions = [
            search("cache invalidation strategies"),
            search("CACHE INVALIDATION STRATEGIES!"),
            search("please cache invalidation strategies"),
            search("cache invalidation strategies"),
        ]
        loop = AgentLoop(
            model=ScriptedModel(actions),
            registry=reg,
            budget=Budget(max_steps=10),
            guardrails=GuardrailConfig(max_retries=2),
        )
        result = loop.run("test task")
        self.assertEqual(result.stop_reason, "guardrail")
        kinds = [failure.kind for failure in result.failures]
        self.assertIn(FailureKind.RETRY_EXHAUSTED.value, kinds)
        self.assertEqual(result.usage.steps, 3)

    def test_config_validation_and_round_trip(self):
        with self.assertRaises(ValueError):
            GuardrailConfig(near_duplicate_threshold=0.0)
        with self.assertRaises(ValueError):
            GuardrailConfig(near_duplicate_threshold=1.5)
        with self.assertRaises(ValueError):
            GuardrailConfig(max_near_duplicate_action=-1)
        config = GuardrailConfig(
            max_near_duplicate_action=6,
            near_duplicate_threshold=0.9,
            volatile_argument_keys=frozenset({"request_id"}),
        )
        restored = GuardrailConfig.from_dict(config.to_dict())
        self.assertEqual(restored, config)
        # Older config dicts without the new keys still load.
        legacy = GuardrailConfig.from_dict({"max_retries": 1})
        self.assertEqual(legacy.max_near_duplicate_action, 4)

    def test_state_round_trip_keeps_recent_actions(self):
        guardrails = Guardrails(GuardrailConfig())
        for query in (
            "cache invalidation strategies production",
            "production strategies invalidation cache",
        ):
            fingerprint = guardrails.check_before_action(
                "search", {"query": query}
            )
            guardrails.record_action(
                fingerprint, True, tool_name="search",
                arguments={"query": query},
            )
        restored = GuardrailState.from_dict(guardrails.state.to_dict())
        self.assertEqual(restored.recent_actions, guardrails.state.recent_actions)
        # Older state dicts without recent_actions still load.
        legacy = GuardrailState.from_dict({"action_counts": {"abc": 2}})
        self.assertEqual(legacy.recent_actions, [])


class LoopDetectionEvalTests(unittest.TestCase):
    def test_seeded_eval_outcome(self):
        report = run_loop_detection_eval(seed=42, per_family=3)
        current = report["current"]
        baseline = report["baseline_exact_only"]
        self.assertEqual(
            current["evasion_standard"]["blocked"],
            current["evasion_standard"]["sequences"],
        )
        self.assertEqual(current["evasion_hard"]["blocked"], 0)
        self.assertEqual(current["legit_false_positives"]["blocked"], 0)
        self.assertEqual(baseline["evasion_standard"]["blocked"], 0)
        self.assertEqual(baseline["legit_false_positives"]["blocked"], 0)

    def test_seeded_eval_is_deterministic(self):
        first = run_loop_detection_eval(seed=7, per_family=2)
        second = run_loop_detection_eval(seed=7, per_family=2)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
