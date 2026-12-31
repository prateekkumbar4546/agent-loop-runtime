import unittest

from agent_loop_runtime import (
    KV_EVICTION_POLICIES,
    KVEvictionContract,
    KVEvictionPlanner,
    KVEvictionRequest,
    verify_eviction,
)
from agent_loop_runtime.kv_eviction_eval import (
    format_report,
    run_kv_eviction_eval,
)


def request(mass, name="seq", kv_bytes=10):
    return KVEvictionRequest(
        name, tuple(mass), kv_bytes_per_token=kv_bytes)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.planner = KVEvictionPlanner(
            budget_tokens=6, sink_tokens=2, window_tokens=2)
        # Sinks heavy, one heavy middle token, recent heavy.
        self.mass = [10, 10, 1, 1, 9, 1, 1, 1, 5, 5]

    def test_policies_listed(self):
        self.assertEqual(
            KV_EVICTION_POLICIES,
            ("full_cache", "sliding_window", "sink_window",
             "heavy_hitter", "sink_heavy_window"))

    def test_full_cache_retains_everything(self):
        plan = self.planner.plan_request(
            request(self.mass), "full_cache")
        self.assertEqual(plan.retained_positions,
                         tuple(range(10)))
        self.assertEqual(plan.retained_mass_fraction, 1.0)
        self.assertEqual(plan.saved_bytes, 0)

    def test_sliding_window_drops_sinks(self):
        plan = self.planner.plan_request(
            request(self.mass), "sliding_window")
        self.assertEqual(plan.retained_positions,
                         (4, 5, 6, 7, 8, 9))
        self.assertEqual(plan.sink_retention_fraction, 0.0)
        self.assertEqual(plan.recent_retention_fraction, 1.0)

    def test_sink_window_keeps_sinks_and_recent(self):
        plan = self.planner.plan_request(
            request(self.mass), "sink_window")
        self.assertEqual(plan.retained_positions,
                         (0, 1, 6, 7, 8, 9))
        self.assertEqual(plan.sink_retention_fraction, 1.0)

    def test_heavy_hitter_keeps_heaviest(self):
        plan = self.planner.plan_request(
            request(self.mass), "heavy_hitter")
        self.assertEqual(plan.retained_positions,
                         (0, 1, 4, 7, 8, 9))

    def test_heavy_hitter_ties_break_toward_recent(self):
        planner = KVEvictionPlanner(
            budget_tokens=2, sink_tokens=0, window_tokens=0)
        plan = planner.plan_request(
            request([1, 1, 1, 1]), "heavy_hitter")
        self.assertEqual(plan.retained_positions, (2, 3))

    def test_hybrid_protects_then_fills_with_heavy(self):
        plan = self.planner.plan_request(
            request(self.mass), "sink_heavy_window")
        # Sinks 0,1 and recent 8,9 protected; two heavy
        # slots take token 4 (mass 9) and the most recent
        # of the mass 1 middle tokens.
        self.assertEqual(plan.retained_positions,
                         (0, 1, 4, 7, 8, 9))
        self.assertEqual(plan.sink_retention_fraction, 1.0)
        self.assertEqual(plan.recent_retention_fraction, 1.0)

    def test_budget_covering_sequence_retains_all(self):
        planner = KVEvictionPlanner(
            budget_tokens=10, sink_tokens=2, window_tokens=2)
        for policy in KV_EVICTION_POLICIES:
            plan = planner.plan_request(
                request(self.mass), policy)
            self.assertEqual(plan.retained_tokens, 10, policy)

    def test_retained_mass_fraction_exact(self):
        plan = self.planner.plan_request(
            request(self.mass), "sink_window")
        # Retained mass 10+10+1+1+5+5 of 44 total.
        self.assertAlmostEqual(
            plan.retained_mass_fraction, 32 / 44)

    def test_largest_evicted_run(self):
        plan = self.planner.plan_request(
            request(self.mass), "sink_window")
        self.assertEqual(plan.largest_evicted_run, 4)
        plan = self.planner.plan_request(
            request(self.mass), "sliding_window")
        self.assertEqual(plan.largest_evicted_run, 4)

    def test_byte_accounting(self):
        plan = self.planner.plan_request(
            request(self.mass, kv_bytes=100), "sink_window")
        self.assertEqual(plan.retained_bytes, 600)
        self.assertEqual(plan.saved_bytes, 400)

    def test_zero_mass_retains_zero_fraction(self):
        plan = self.planner.plan_request(
            request([0, 0, 0, 0, 0, 0, 0, 0]), "sink_window")
        self.assertEqual(plan.retained_mass_fraction, 0.0)

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            self.planner.plan_request(request(self.mass), "lru")


class ValidationTests(unittest.TestCase):
    def test_empty_mass_rejected(self):
        with self.assertRaises(ValueError):
            KVEvictionRequest("seq", ())

    def test_negative_mass_rejected(self):
        with self.assertRaises(ValueError):
            KVEvictionRequest("seq", (1, -1))

    def test_non_finite_mass_rejected(self):
        with self.assertRaises(ValueError):
            KVEvictionRequest("seq", (1, float("inf")))

    def test_empty_name_rejected(self):
        with self.assertRaises(ValueError):
            KVEvictionRequest("", (1, 2))

    def test_non_positive_kv_bytes_rejected(self):
        with self.assertRaises(ValueError):
            KVEvictionRequest(
                "seq", (1, 2), kv_bytes_per_token=0)

    def test_sink_must_be_below_budget(self):
        with self.assertRaises(ValueError):
            KVEvictionPlanner(budget_tokens=4, sink_tokens=4)

    def test_sink_plus_window_must_fit_budget(self):
        with self.assertRaises(ValueError):
            KVEvictionPlanner(
                budget_tokens=8, sink_tokens=4,
                window_tokens=5)

    def test_plan_needs_a_request(self):
        planner = KVEvictionPlanner(budget_tokens=128)
        with self.assertRaises(ValueError):
            planner.plan([], "sink_window")


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.planner = KVEvictionPlanner(
            budget_tokens=6, sink_tokens=2, window_tokens=2)
        self.requests = [
            request([10, 10, 1, 1, 9, 1, 1, 1, 5, 5]),
            request([10, 10, 1, 1, 1, 1, 1, 1, 5, 5],
                    name="other"),
        ]

    def test_empty_contract_rejected(self):
        with self.assertRaises(ValueError):
            KVEvictionContract()

    def test_out_of_range_bound_rejected(self):
        with self.assertRaises(ValueError):
            KVEvictionContract(min_retained_mass_fraction=1.5)

    def test_full_cache_fails_token_fraction(self):
        contract = KVEvictionContract(
            max_retained_token_fraction=0.7)
        plan = self.planner.plan(self.requests, "full_cache")
        report = contract.check(plan)
        self.assertFalse(report.passed)
        self.assertIn(
            "max_retained_token_fraction", report.violations[0])

    def test_sliding_window_fails_sink_bound(self):
        contract = KVEvictionContract(
            min_sink_retention_fraction=1.0)
        plan = self.planner.plan(
            self.requests, "sliding_window")
        report = contract.check(plan)
        self.assertFalse(report.passed)
        self.assertIn(
            "min_sink_retention_fraction", report.violations[0])

    def test_worst_request_bound_named(self):
        contract = KVEvictionContract(
            min_worst_request_retained_fraction=0.99)
        plan = self.planner.plan(self.requests, "sink_window")
        report = contract.check(plan)
        self.assertFalse(report.passed)
        self.assertTrue(any(
            "min_worst_request" in violation
            for violation in report.violations))

    def test_aggregate_is_mass_weighted(self):
        plan = self.planner.plan(self.requests, "sink_window")
        # Request totals 44 and 36, retained 32 and 32.
        self.assertAlmostEqual(
            plan.retained_mass_fraction, 64 / 80)
        self.assertAlmostEqual(
            plan.worst_request_retained_fraction, 32 / 44)

    def test_choose_policy_picks_passing(self):
        contract = KVEvictionContract(
            min_retained_mass_fraction=0.7,
            min_sink_retention_fraction=1.0,
            min_recent_retention_fraction=1.0,
            max_retained_token_fraction=0.7)
        choice = self.planner.choose_policy(
            self.requests, contract=contract)
        self.assertIsNotNone(choice)
        self.assertIn(
            choice.policy,
            ("heavy_hitter", "sink_heavy_window"))
        self.assertTrue(choice.report.passed)

    def test_choose_policy_none_when_none_pass(self):
        contract = KVEvictionContract(
            min_retained_mass_fraction=0.999,
            max_retained_token_fraction=0.7)
        self.assertIsNone(self.planner.choose_policy(
            self.requests, contract=contract))


class VerifyTests(unittest.TestCase):
    def setUp(self):
        self.mass = [10, 10, 1, 1, 9, 1, 1, 1, 5, 5]
        self.kwargs = dict(
            policy="sink_heavy_window", budget_tokens=6,
            sink_tokens=2, window_tokens=2)

    def test_correct_set_passes(self):
        result = verify_eviction(
            self.mass, (0, 1, 4, 7, 8, 9), **self.kwargs)
        self.assertEqual(result.verdict, "pass")
        self.assertEqual(result.violations, ())

    def test_dropped_sink_fails_by_name(self):
        result = verify_eviction(
            self.mass, (1, 4, 5, 7, 8, 9), **self.kwargs)
        self.assertEqual(result.verdict, "fail")
        self.assertTrue(any(
            "sink tokens dropped" in violation
            for violation in result.violations))

    def test_dropped_recent_fails_by_name(self):
        result = verify_eviction(
            self.mass, (0, 1, 4, 6, 7, 8), **self.kwargs)
        self.assertEqual(result.verdict, "fail")
        self.assertTrue(any(
            "recent window tokens dropped" in violation
            for violation in result.violations))

    def test_over_budget_fails(self):
        result = verify_eviction(
            self.mass, (0, 1, 4, 6, 7, 8, 9), **self.kwargs)
        self.assertEqual(result.verdict, "fail")
        self.assertTrue(any(
            "over budget" in violation
            for violation in result.violations))

    def test_duplicate_and_out_of_range_fail(self):
        result = verify_eviction(
            self.mass, (0, 0, 1, 4, 8, 10), **self.kwargs)
        self.assertEqual(result.verdict, "fail")
        text = " ".join(result.violations)
        self.assertIn("duplicate", text)
        self.assertIn("out of range", text)

    def test_unsorted_fails(self):
        result = verify_eviction(
            self.mass, (1, 0, 4, 7, 8, 9), **self.kwargs)
        self.assertEqual(result.verdict, "fail")
        self.assertTrue(any(
            "not sorted" in violation
            for violation in result.violations))

    def test_selection_mismatch_names_missing_and_extra(self):
        result = verify_eviction(
            self.mass, (0, 1, 5, 7, 8, 9), **self.kwargs)
        self.assertEqual(result.verdict, "fail")
        self.assertTrue(any(
            "missing [4], extra [5]" in violation
            for violation in result.violations))

    def test_thin_evidence_unknown(self):
        result = verify_eviction(
            self.mass, (0, 1, 4, 7, 8, 9),
            min_tokens=20, **self.kwargs)
        self.assertEqual(result.verdict, "unknown")

    def test_zero_mass_unknown(self):
        result = verify_eviction(
            [0] * 10, (0, 1, 8, 9), **self.kwargs)
        self.assertEqual(result.verdict, "unknown")


class EvalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run_kv_eviction_eval(
            seed=42, per_family=3)

    def test_families_present(self):
        self.assertEqual(
            set(self.report["families"]),
            {"sink_and_local", "local_only",
             "scattered_heavy", "sink_only", "uniform"})

    def test_uniform_passes_no_policy(self):
        family = self.report["families"]["uniform"]
        self.assertEqual(family["chosen_none"], 1.0)
        for policy in KV_EVICTION_POLICIES:
            self.assertEqual(
                family["policies"][policy]["passed"], 0.0)

    def test_sliding_window_loses_sink_mass(self):
        family = self.report["families"]["sink_only"]
        self.assertLess(
            family["policies"]["sliding_window"]
            ["retained_mass"], 0.1)
        self.assertEqual(
            family["policies"]["sink_window"]["passed"], 1.0)

    def test_sink_window_collapses_on_scattered(self):
        family = self.report["families"]["scattered_heavy"]
        self.assertLess(
            family["policies"]["sink_window"]
            ["retained_mass"], 0.2)
        self.assertEqual(
            family["policies"]["sink_heavy_window"]
            ["passed"], 1.0)

    def test_format_report_mentions_families(self):
        text = format_report(self.report)
        self.assertIn("sink_and_local", text)
        self.assertIn("uniform", text)


if __name__ == "__main__":
    unittest.main()
