import json
import unittest

from agent_loop_runtime import (
    AcceptanceContract,
    AdaptiveDraftLength,
    RoundRecord,
    SpeculativeConfig,
    SpeculativePlanner,
)
from agent_loop_runtime.speculative_eval import run_speculative_eval


class ExpectationTests(unittest.TestCase):
    def test_perfect_acceptance_returns_gamma_plus_one(self):
        config = SpeculativeConfig(5, 1.0, 0.1)
        self.assertEqual(
            SpeculativePlanner.expected_tokens_per_round(config), 6.0)

    def test_zero_acceptance_returns_bonus_token_only(self):
        config = SpeculativeConfig(5, 0.0, 0.1)
        self.assertEqual(
            SpeculativePlanner.expected_tokens_per_round(config), 1.0)

    def test_expected_tokens_matches_closed_form(self):
        config = SpeculativeConfig(4, 0.5, 0.1)
        expected = (1 - 0.5 ** 5) / 0.5
        self.assertAlmostEqual(
            SpeculativePlanner.expected_tokens_per_round(config),
            expected)

    def test_speedup_divides_tokens_by_cost(self):
        config = SpeculativeConfig(5, 0.8, 0.1)
        tokens = (1 - 0.8 ** 6) / 0.2
        self.assertAlmostEqual(
            SpeculativePlanner.expected_speedup(config), tokens / 1.5)

    def test_verify_cost_reduces_speedup(self):
        cheap = SpeculativePlanner.expected_speedup(
            SpeculativeConfig(5, 0.8, 0.1, verify_cost_ratio=1.0))
        bound = SpeculativePlanner.expected_speedup(
            SpeculativeConfig(5, 0.8, 0.1, verify_cost_ratio=2.5))
        self.assertLess(bound, cheap)

    def test_low_acceptance_is_slower_than_plain(self):
        speedup = SpeculativePlanner.expected_speedup(
            SpeculativeConfig(5, 0.25, 0.2))
        self.assertLess(speedup, 1.0)


class BreakEvenTests(unittest.TestCase):
    def test_break_even_crosses_one(self):
        alpha = SpeculativePlanner.break_even_acceptance(5, 0.2)
        self.assertIsNotNone(alpha)
        speedup = SpeculativePlanner.expected_speedup(
            SpeculativeConfig(5, alpha, 0.2))
        self.assertAlmostEqual(speedup, 1.0, places=6)

    def test_below_break_even_loses_above_wins(self):
        alpha = SpeculativePlanner.break_even_acceptance(5, 0.2)
        below = SpeculativePlanner.expected_speedup(
            SpeculativeConfig(5, alpha - 0.05, 0.2))
        above = SpeculativePlanner.expected_speedup(
            SpeculativeConfig(5, alpha + 0.05, 0.2))
        self.assertLess(below, 1.0)
        self.assertGreater(above, 1.0)

    def test_impossible_when_draft_costs_more_than_it_returns(self):
        # Perfect draft returns 6 tokens for 5 * 1.2 + 1 = 7 cost.
        self.assertIsNone(
            SpeculativePlanner.break_even_acceptance(5, 1.2))

    def test_zero_when_verify_cheaper_than_plain_token(self):
        self.assertEqual(
            SpeculativePlanner.break_even_acceptance(
                5, 0.01, verify_cost_ratio=0.5),
            0.0)


class DraftLengthChoiceTests(unittest.TestCase):
    def test_expensive_draft_picks_short_length(self):
        choice = SpeculativePlanner.choose_draft_length(0.7, 0.5)
        self.assertLess(choice.draft_length, 5)
        self.assertTrue(choice.beats_plain_decoding)

    def test_cheap_high_acceptance_picks_longer(self):
        choice = SpeculativePlanner.choose_draft_length(0.9, 0.05)
        self.assertGreaterEqual(choice.draft_length, 5)
        self.assertTrue(choice.beats_plain_decoding)

    def test_hopeless_pairing_reports_no_win(self):
        choice = SpeculativePlanner.choose_draft_length(0.1, 0.5)
        self.assertFalse(choice.beats_plain_decoding)
        self.assertLessEqual(choice.expected_speedup, 1.0)

    def test_scored_covers_range_and_choice_is_max(self):
        choice = SpeculativePlanner.choose_draft_length(
            0.6, 0.2, max_draft_length=8)
        self.assertEqual(len(choice.scored), 8)
        self.assertEqual(choice.expected_speedup,
                         max(speedup for _, speedup in choice.scored))

    def test_choice_serialises(self):
        choice = SpeculativePlanner.choose_draft_length(0.8, 0.1)
        payload = json.loads(json.dumps(choice.to_dict()))
        self.assertEqual(payload["draft_length"], choice.draft_length)


class ContractTests(unittest.TestCase):
    def contract(self):
        return AcceptanceContract(
            min_acceptance_rate=0.5, min_speedup=1.05,
            max_wasted_draft_fraction=0.6, draft_cost_ratio=0.2)

    def test_strong_trace_passes(self):
        trace = [RoundRecord(5, 5), RoundRecord(5, 4),
                 RoundRecord(5, 5), RoundRecord(5, 3)]
        report = self.contract().check(trace)
        self.assertTrue(report.passed)
        self.assertEqual(report.failures, ())
        self.assertGreater(report.realised_speedup, 1.05)

    def test_weak_trace_names_every_failed_clause(self):
        trace = [RoundRecord(5, accepted)
                 for accepted in (1, 0, 2, 0, 1, 0)]
        report = self.contract().check(trace)
        self.assertFalse(report.passed)
        self.assertEqual(len(report.failures), 3)
        self.assertLess(report.realised_speedup, 1.0)

    def test_accounting_counts_bonus_token(self):
        report = self.contract().check([RoundRecord(5, 0)])
        self.assertEqual(report.mean_tokens_per_round, 1.0)
        self.assertEqual(report.wasted_draft_fraction, 1.0)

    def test_contract_acceptance_is_likelihood_estimate(self):
        # Two accepted of six drafted, ten rounds: plain share
        # 0.33 would fail the 0.5 floor, the per-token estimate
        # 20 / 30 passes it. Wasted share still fails its clause.
        trace = [RoundRecord(6, 2)] * 10
        report = self.contract().check(trace)
        self.assertAlmostEqual(report.acceptance_rate, 20 / 30)
        self.assertFalse(any("acceptance" in failure
                             for failure in report.failures))
        self.assertTrue(any("wasted" in failure
                            for failure in report.failures))

    def test_empty_trace_rejected(self):
        with self.assertRaises(ValueError):
            self.contract().check([])

    def test_report_serialises(self):
        report = self.contract().check([RoundRecord(5, 4)])
        payload = json.loads(json.dumps(report.to_dict()))
        self.assertTrue(payload["passed"])


class AdaptiveTests(unittest.TestCase):
    def test_starts_at_initial_length(self):
        controller = AdaptiveDraftLength(
            draft_cost_ratio=0.1, initial_draft_length=4)
        self.assertEqual(controller.draft_length, 4)
        self.assertIsNone(controller.window_acceptance)

    def test_strong_rounds_lengthen_or_hold(self):
        controller = AdaptiveDraftLength(
            draft_cost_ratio=0.05, initial_draft_length=2)
        for _ in range(10):
            controller.observe(RoundRecord(8, 8))
        self.assertGreaterEqual(controller.draft_length, 8)

    def test_weak_rounds_stop_speculation(self):
        controller = AdaptiveDraftLength(
            draft_cost_ratio=0.2, initial_draft_length=5)
        for _ in range(10):
            controller.observe(RoundRecord(5, 0))
        self.assertEqual(controller.draft_length, 0)

    def test_window_forgets_old_rounds(self):
        controller = AdaptiveDraftLength(
            draft_cost_ratio=0.1, window_rounds=4,
            initial_draft_length=5)
        for _ in range(4):
            controller.observe(RoundRecord(5, 5))
        for _ in range(4):
            controller.observe(RoundRecord(5, 0))
        self.assertEqual(controller.window_acceptance, 0.0)
        self.assertEqual(controller.draft_length, 0)

    def test_window_estimate_is_not_the_naive_ratio(self):
        # Ten rounds of five drafted, two accepted each: the naive
        # ratio says 0.4, the likelihood estimate says 20 / 30.
        controller = AdaptiveDraftLength(
            draft_cost_ratio=0.1, initial_draft_length=5)
        for _ in range(10):
            controller.observe(RoundRecord(5, 2))
        self.assertAlmostEqual(controller.window_acceptance, 20 / 30)

    def test_bounds_respected(self):
        controller = AdaptiveDraftLength(
            draft_cost_ratio=0.01, min_draft_length=2,
            max_draft_length=6, initial_draft_length=2)
        for _ in range(10):
            controller.observe(RoundRecord(6, 6))
        self.assertLessEqual(controller.draft_length, 6)
        self.assertGreaterEqual(controller.draft_length, 2)


class ValidationTests(unittest.TestCase):
    def test_acceptance_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            SpeculativeConfig(5, 1.5, 0.1)
        with self.assertRaises(ValueError):
            SpeculativeConfig(5, -0.1, 0.1)

    def test_non_positive_costs_rejected(self):
        with self.assertRaises(ValueError):
            SpeculativeConfig(5, 0.8, 0.0)
        with self.assertRaises(ValueError):
            SpeculativeConfig(5, 0.8, 0.1, verify_cost_ratio=0.0)

    def test_draft_length_must_be_positive_int(self):
        with self.assertRaises(ValueError):
            SpeculativeConfig(0, 0.8, 0.1)
        with self.assertRaises(ValueError):
            SpeculativeConfig(True, 0.8, 0.1)

    def test_accepted_cannot_exceed_drafted(self):
        with self.assertRaises(ValueError):
            RoundRecord(5, 6)

    def test_controller_range_validation(self):
        with self.assertRaises(ValueError):
            AdaptiveDraftLength(
                draft_cost_ratio=0.1, min_draft_length=8,
                max_draft_length=4, initial_draft_length=8)
        with self.assertRaises(ValueError):
            AdaptiveDraftLength(
                draft_cost_ratio=0.1, initial_draft_length=99)


class EvalTests(unittest.TestCase):
    def test_eval_families_show_benefit_and_harm(self):
        report = run_speculative_eval(seed=42, per_family=10)
        families = report["families"]
        self.assertGreater(
            families["high_acceptance"]["fixed_speedup"], 1.5)
        self.assertLess(
            families["low_acceptance"]["fixed_speedup"], 1.0)
        self.assertGreater(
            families["low_acceptance"]["adaptive_speedup"],
            families["low_acceptance"]["fixed_speedup"])
        self.assertGreater(
            families["shifting_acceptance"]["adaptive_speedup"],
            families["shifting_acceptance"]["fixed_speedup"])
        self.assertLess(
            families["expensive_draft"]["fixed_speedup"], 1.0)
        self.assertGreater(
            families["expensive_draft"]["adaptive_speedup"], 1.0)
        self.assertLess(
            families["verify_bound"]["fixed_speedup"],
            families["high_acceptance"]["fixed_speedup"])

    def test_eval_is_deterministic(self):
        first = run_speculative_eval(seed=7, per_family=3)
        second = run_speculative_eval(seed=7, per_family=3)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
