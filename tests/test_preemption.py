import unittest

from agent_loop_runtime import (
    PreemptionPlanner,
    RecoveryContract,
    RecoveryCostModel,
    RunningSequence,
)
from agent_loop_runtime.preemption_eval import (
    format_report,
    run_preemption_eval,
)


def cost_model(**overrides):
    values = dict(
        recompute_seconds_per_token=20e-6,
        swap_bandwidth_bytes_per_second=16e9,
        kv_bytes_per_token=64 * 1024,
    )
    values.update(overrides)
    return RecoveryCostModel(**values)


def planner(capacity=2800, **overrides):
    return PreemptionPlanner(
        cost_model(**overrides),
        capacity_tokens=capacity,
        decode_seconds_per_step=0.0005,
    )


def thrash_requests():
    requests = [RunningSequence("low", 0.0, 800, 1800, priority=0)]
    requests += [
        RunningSequence(f"hi-{i}", 0.12 * i, 1450, 310, priority=1)
        for i in range(10)
    ]
    return requests


class CostModelTests(unittest.TestCase):
    def test_swap_price_is_round_trip(self):
        model = cost_model()
        # 1000 tokens * 64 KiB, out and back, at 16 GB/s.
        self.assertAlmostEqual(
            model.swap_seconds(1000), 2 * 1000 * 65536 / 16e9)
        self.assertAlmostEqual(model.recompute_seconds(1000), 0.02)

    def test_choose_picks_cheaper_side(self):
        model = cost_model(swap_fixed_seconds=0.05)
        self.assertEqual(model.choose(100).mode, "recompute")
        self.assertEqual(model.choose(100000).mode, "swap")
        choice = model.choose(100)
        self.assertAlmostEqual(
            choice.saved_seconds,
            choice.swap_seconds - choice.recompute_seconds)

    def test_break_even_with_fixed_swap_cost(self):
        model = cost_model(swap_fixed_seconds=0.05)
        crossing = model.break_even_context_tokens()
        self.assertIsNotNone(crossing)
        self.assertAlmostEqual(
            model.recompute_seconds(int(crossing)),
            model.swap_seconds(int(crossing)), delta=1e-4)
        self.assertEqual(model.choose(int(crossing) - 10).mode,
                         "recompute")
        self.assertEqual(model.choose(int(crossing) + 10).mode, "swap")

    def test_break_even_none_when_swap_always_wins(self):
        self.assertIsNone(cost_model().break_even_context_tokens())

    def test_break_even_none_when_recompute_always_wins(self):
        model = cost_model(swap_bandwidth_bytes_per_second=0.25e9,
                           swap_fixed_seconds=0.01)
        self.assertIsNone(model.break_even_context_tokens())
        self.assertEqual(model.choose(100000).mode, "recompute")

    def test_break_even_none_when_costs_only_meet_at_origin(self):
        model = cost_model(recompute_fixed_seconds=0.01)
        self.assertIsNone(model.break_even_context_tokens())

    def test_invalid_costs_rejected(self):
        for overrides in (
                {"recompute_seconds_per_token": 0.0},
                {"swap_bandwidth_bytes_per_second": -1.0},
                {"kv_bytes_per_token": 0},
                {"swap_fixed_seconds": -0.1},
                {"recompute_fixed_seconds": float("inf")},
                {"kv_bytes_per_token": True}):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    cost_model(**overrides)

    def test_negative_context_rejected(self):
        with self.assertRaises(ValueError):
            cost_model().recompute_seconds(-1)


class PlannerTests(unittest.TestCase):
    def test_no_pressure_no_preemption(self):
        plan = planner(capacity=100000).plan(
            [RunningSequence("a", 0.0, 1000, 100),
             RunningSequence("b", 0.01, 1000, 100)])
        self.assertEqual(plan.total_preemptions, 0)
        self.assertEqual(plan.total_recovery_seconds, 0.0)
        self.assertAlmostEqual(plan.makespan_slowdown, 1.0)

    def test_growth_forces_preemption_and_recovery_is_charged(self):
        plan = planner().plan(thrash_requests(), policy="swap")
        self.assertGreater(plan.total_preemptions, 0)
        self.assertGreater(plan.total_recovery_seconds, 0.0)
        low = [s for s in plan.sequences
               if s.sequence_id == "low"][0]
        self.assertGreater(low.preemptions, 1)
        self.assertTrue(all(mode == "swap"
                            for mode in low.recovery_modes))

    def test_cheapest_refuses_slow_link_swap(self):
        plan = planner(swap_bandwidth_bytes_per_second=0.25e9).plan(
            thrash_requests(), policy="cheapest")
        modes = [mode for seq in plan.sequences
                 for mode in seq.recovery_modes]
        self.assertTrue(modes)
        self.assertTrue(all(mode == "recompute" for mode in modes))

    def test_cheapest_mixes_modes_across_break_even(self):
        # Fixed swap cost puts break-even near 4200 tokens; the
        # short sequence recomputes, the long one swaps.
        requests = [
            RunningSequence("short", 0.001, 500, 1500, priority=0),
            RunningSequence("long", 0.0, 6000, 1500, priority=0),
            RunningSequence("filler", 0.0, 6000, 1500, priority=1),
        ]
        plan = planner(capacity=13000, swap_fixed_seconds=0.05).plan(
            requests, policy="cheapest")
        modes = {seq.sequence_id: seq.recovery_modes
                 for seq in plan.sequences}
        self.assertIn("recompute", modes["short"])
        self.assertIn("swap", modes["long"])

    def test_thrash_guard_caps_repeat_preemption(self):
        unguarded = planner().plan(thrash_requests(), policy="cheapest")
        guarded = planner().plan(thrash_requests(), policy="cheapest",
                                 thrash_guard_after=2)
        low_unguarded = [s for s in unguarded.sequences
                         if s.sequence_id == "low"][0]
        low_guarded = [s for s in guarded.sequences
                       if s.sequence_id == "low"][0]
        self.assertGreater(low_unguarded.preemptions, 2)
        self.assertEqual(low_guarded.preemptions, 2)
        self.assertLess(guarded.total_preemptions,
                        unguarded.total_preemptions)
        self.assertLess(guarded.thrash_preemptions,
                        unguarded.thrash_preemptions)

    def test_lowest_priority_is_victim_first(self):
        requests = [
            RunningSequence("keep", 0.0, 1000, 500, priority=5),
            RunningSequence("victim", 0.0, 1000, 500, priority=1),
        ]
        plan = planner(capacity=2100).plan(requests)
        by_id = {s.sequence_id: s for s in plan.sequences}
        self.assertEqual(by_id["keep"].preemptions, 0)
        self.assertGreater(by_id["victim"].preemptions, 0)

    def test_final_context_over_capacity_rejected(self):
        with self.assertRaisesRegex(ValueError, "no recovery policy"):
            planner(capacity=1000).plan(
                [RunningSequence("big", 0.0, 900, 200)])

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            planner().plan([RunningSequence("a", 0.0, 100, 10),
                            RunningSequence("a", 0.0, 100, 10)])

    def test_empty_requests_rejected(self):
        with self.assertRaises(ValueError):
            planner().plan([])

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            planner().plan(thrash_requests(), policy="evict")

    def test_invalid_guard_rejected(self):
        with self.assertRaises(ValueError):
            planner().plan(thrash_requests(), thrash_guard_after=0)

    def test_invalid_sequence_rejected(self):
        for kwargs in ({"arrival_seconds": -1.0},
                       {"prompt_tokens": 0},
                       {"output_tokens": 0},
                       {"sequence_id": ""}):
            values = dict(sequence_id="a", arrival_seconds=0.0,
                          prompt_tokens=100, output_tokens=10)
            values.update(kwargs)
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    RunningSequence(**values)

    def test_plan_to_dict_round_trips_shape(self):
        plan = planner().plan(thrash_requests())
        data = plan.to_dict()
        self.assertEqual(data["policy"], "cheapest")
        self.assertEqual(len(data["sequences"]), 11)
        self.assertGreater(data["makespan_slowdown"], 1.0)


class ContractTests(unittest.TestCase):
    def test_empty_contract_rejected(self):
        with self.assertRaises(ValueError):
            RecoveryContract()

    def test_contract_names_violators(self):
        plan = planner().plan(thrash_requests())
        report = RecoveryContract(
            max_preemptions_per_sequence=2).check(plan)
        self.assertFalse(report.passed)
        self.assertTrue(any("low" in failure
                            for failure in report.failures))
        self.assertEqual(report.sequences_checked, 11)

    def test_guarded_plan_passes_preemption_contract(self):
        plan = planner().plan(thrash_requests(), thrash_guard_after=2)
        report = RecoveryContract(
            max_preemptions_per_sequence=2).check(plan)
        self.assertTrue(report.passed, report.failures)

    def test_recovery_and_slowdown_clauses(self):
        plan = planner(swap_bandwidth_bytes_per_second=0.25e9).plan(
            thrash_requests(), policy="swap")
        report = RecoveryContract(
            max_total_recovery_seconds=0.01,
            max_makespan_slowdown=1.1).check(plan)
        self.assertFalse(report.passed)
        self.assertEqual(len(report.failures), 2)

    def test_choose_policy_picks_fastest_passing(self):
        choice = planner(swap_bandwidth_bytes_per_second=0.25e9
                         ).choose_policy(
            thrash_requests(), ["swap", "recompute", "cheapest"],
            contract=RecoveryContract(max_makespan_slowdown=3.0))
        self.assertEqual(choice.policy, "recompute")
        self.assertEqual(len(choice.scored), 3)

    def test_choose_policy_returns_none_when_none_pass(self):
        choice = planner().choose_policy(
            thrash_requests(), ["recompute", "swap"],
            contract=RecoveryContract(max_preemptions_per_sequence=0))
        self.assertIsNone(choice.policy)
        self.assertIsNone(choice.plan)
        self.assertEqual(len(choice.scored), 2)
        self.assertTrue(all(passed is False
                            for _, _, passed in choice.scored))

    def test_choose_policy_validates_candidates(self):
        with self.assertRaises(ValueError):
            planner().choose_policy(thrash_requests(), [])
        with self.assertRaises(ValueError):
            planner().choose_policy(
                thrash_requests(), ["swap", "swap"])


class EvalTests(unittest.TestCase):
    def test_eval_families_show_expected_direction(self):
        report = run_preemption_eval(seed=42, per_family=3)
        families = report["families"]
        long_row = families["long_context_fast_link"]
        self.assertLess(long_row["swap_makespan"],
                        long_row["recompute_makespan"])
        self.assertAlmostEqual(long_row["cheapest_makespan"],
                               long_row["swap_makespan"])
        short_row = families["short_context_fixed_cost"]
        self.assertGreater(short_row["swap_makespan"],
                           short_row["recompute_makespan"])
        self.assertEqual(short_row["cheapest_swap_resumes"], 0.0)
        slow_row = families["slow_link"]
        self.assertEqual(slow_row["cheapest_swap_resumes"], 0.0)
        self.assertGreater(slow_row["swap_makespan"],
                           3 * slow_row["cheapest_makespan"])
        thrash_row = families["thrash_guard"]
        self.assertLess(thrash_row["guarded_preemptions"],
                        thrash_row["preemptions"])
        self.assertGreater(thrash_row["guarded_pass"],
                           thrash_row["cheapest_pass"])
        self.assertIn("thrash_guard", format_report(report))


if __name__ == "__main__":
    unittest.main()
