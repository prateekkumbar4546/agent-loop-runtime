import unittest

from agent_loop_runtime import (
    MOE_ROUTING_POLICIES,
    MoERoutingContract,
    MoERoutingPlanner,
    MoERoutingRequest,
    expert_capacity,
    verify_routing,
)
from agent_loop_runtime.moe_routing_eval import (
    format_report,
    run_moe_routing_eval,
)


def request(scores, name="batch", slot_bytes=10):
    return MoERoutingRequest(
        name, tuple(tuple(row) for row in scores),
        activation_bytes_per_slot=slot_bytes)


# Four tokens, four experts. Three tokens want expert 0
# first; token 3 wants expert 3. With top_k 1 and capacity
# factor 1.0 the capacity is one slot per expert.
HOT = [
    [0.90, 0.05, 0.03, 0.02],
    [0.80, 0.10, 0.05, 0.05],
    [0.70, 0.20, 0.05, 0.05],
    [0.10, 0.10, 0.10, 0.70],
]


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.planner = MoERoutingPlanner(
            top_k=1, capacity_factor=1.0)

    def test_policies_listed(self):
        self.assertEqual(
            MOE_ROUTING_POLICIES,
            ("topk_unbounded", "topk_drop_order",
             "topk_drop_priority", "topk_reroute",
             "expert_choice"))

    def test_capacity_rounds_up(self):
        self.assertEqual(expert_capacity(512, 8, 2, 1.25), 160)
        self.assertEqual(expert_capacity(10, 4, 1, 1.0), 3)
        self.assertEqual(expert_capacity(3, 8, 1, 0.5), 1)

    def test_unbounded_keeps_all_and_concentrates(self):
        plan = self.planner.plan_request(
            request(HOT), "topk_unbounded")
        self.assertEqual(plan.assigned_slots, 4)
        self.assertEqual(plan.dropped_slots, 0)
        self.assertEqual(plan.expert_loads, (3, 0, 0, 1))
        self.assertAlmostEqual(
            plan.gate_mass_retained_fraction, 1.0)
        self.assertEqual(plan.load_imbalance, 3.0)
        self.assertEqual(plan.idle_experts, 2)
        # Buffers pad to the hottest expert: 4 by 3 slots.
        self.assertEqual(plan.padded_slots, 8)
        self.assertEqual(plan.transfer_bytes, 40)
        self.assertEqual(plan.padded_bytes, 80)

    def test_drop_order_punishes_late_tokens(self):
        plan = self.planner.plan_request(
            request(HOT), "topk_drop_order")
        self.assertEqual(
            plan.assignments, ((0, 0), (3, 3)))
        self.assertEqual(plan.dropped_slots, 2)
        self.assertEqual(plan.unserved_tokens, 2)
        self.assertEqual(plan.rerouted_slots, 0)

    def test_drop_priority_protects_confident_tokens(self):
        # Reorder so the most confident token arrives last.
        scores = [HOT[2], HOT[1], HOT[0], HOT[3]]
        order = self.planner.plan_request(
            request(scores), "topk_drop_order")
        priority = self.planner.plan_request(
            request(scores), "topk_drop_priority")
        self.assertIn((0, 0), order.assignments)
        self.assertIn((2, 0), priority.assignments)
        self.assertGreater(
            priority.gate_mass_retained_fraction,
            order.gate_mass_retained_fraction)
        self.assertEqual(
            priority.dropped_slots, order.dropped_slots)

    def test_reroute_serves_everyone_lower_ranked(self):
        plan = self.planner.plan_request(
            request(HOT), "topk_reroute")
        self.assertEqual(plan.assigned_slots, 4)
        self.assertEqual(plan.dropped_slots, 0)
        self.assertEqual(plan.unserved_tokens, 0)
        self.assertEqual(plan.rerouted_slots, 2)
        self.assertEqual(plan.expert_loads, (1, 1, 1, 1))
        self.assertLess(plan.gate_mass_retained_fraction, 1.0)

    def test_expert_choice_balances_and_can_unserve(self):
        uniform = [[1, 1, 1, 1]] * 8
        plan = self.planner.plan_request(
            request(uniform), "expert_choice")
        # Capacity is 2 per expert; every expert picks the
        # first two tokens on ties, so six tokens get none.
        self.assertEqual(plan.expert_loads, (2, 2, 2, 2))
        self.assertEqual(plan.unserved_tokens, 6)
        self.assertEqual(plan.padded_slots, 0)
        self.assertAlmostEqual(plan.aux_load_balancing_loss, 1.0)

    def test_expert_choice_extra_compute_is_priced(self):
        planner = MoERoutingPlanner(
            top_k=2, capacity_factor=1.25)
        scores = [[4, 3, 2, 1]] * 8
        plan = planner.plan_request(
            request(scores), "expert_choice")
        self.assertEqual(plan.assigned_slot_fraction, 1.25)
        # The extra slots are the low ranked experts for a
        # few tokens while the rest get none, so gate mass
        # can fall even as compute rises.
        self.assertLess(plan.gate_mass_retained_fraction, 1.0)
        self.assertEqual(plan.unserved_tokens, 3)

    def test_uniform_ties_reroute_spreads(self):
        uniform = [[1, 1, 1, 1]] * 8
        plan = self.planner.plan_request(
            request(uniform), "topk_reroute")
        self.assertEqual(plan.expert_loads, (2, 2, 2, 2))
        self.assertEqual(plan.unserved_tokens, 0)
        self.assertAlmostEqual(
            plan.gate_mass_retained_fraction, 1.0)
        self.assertEqual(plan.rerouted_slots, 6)

    def test_aux_loss_rises_with_concentration(self):
        hot = self.planner.plan_request(
            request(HOT), "topk_unbounded")
        spread = self.planner.plan_request(
            request(HOT), "topk_reroute")
        self.assertGreater(
            hot.aux_load_balancing_loss,
            spread.aux_load_balancing_loss)
        self.assertGreater(hot.aux_load_balancing_loss, 1.0)

    def test_scores_normalised(self):
        scaled = [[90, 5, 3, 2], [8, 1, 0.5, 0.5],
                  [7, 2, 0.5, 0.5], [1, 1, 1, 7]]
        plain = self.planner.plan_request(
            request(HOT), "topk_unbounded")
        scaled_plan = self.planner.plan_request(
            request(scaled), "topk_unbounded")
        self.assertAlmostEqual(
            plain.aux_load_balancing_loss,
            scaled_plan.aux_load_balancing_loss)

    def test_partial_tokens_counted_apart(self):
        planner = MoERoutingPlanner(
            top_k=2, capacity_factor=0.5)
        plan = planner.plan_request(
            request(HOT), "topk_drop_order")
        self.assertGreater(plan.partial_tokens, 0)
        self.assertEqual(
            plan.dropped_slots,
            plan.desired_slots - plan.assigned_slots)

    def test_aggregate_worst_imbalance(self):
        calm = [[0.7, 0.1, 0.1, 0.1], [0.1, 0.7, 0.1, 0.1],
                [0.1, 0.1, 0.7, 0.1], [0.1, 0.1, 0.1, 0.7]]
        plan = self.planner.plan(
            [request(calm, "calm"), request(HOT, "hot")],
            "topk_unbounded")
        self.assertEqual(plan.total_tokens, 8)
        self.assertEqual(plan.worst_load_imbalance, 3.0)
        self.assertEqual(plan.assigned_slots, 8)

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            self.planner.plan_request(request(HOT), "round_robin")

    def test_top_k_above_experts_rejected(self):
        planner = MoERoutingPlanner(top_k=5)
        with self.assertRaises(ValueError):
            planner.plan_request(request(HOT), "topk_unbounded")

    def test_empty_plan_rejected(self):
        with self.assertRaises(ValueError):
            self.planner.plan([], "topk_unbounded")


class ValidationTests(unittest.TestCase):
    def test_empty_scores_rejected(self):
        with self.assertRaises(ValueError):
            request([])

    def test_ragged_rows_rejected(self):
        with self.assertRaises(ValueError):
            request([[1, 2], [1]])

    def test_negative_score_rejected(self):
        with self.assertRaises(ValueError):
            request([[1, -1]])

    def test_all_zero_row_rejected(self):
        with self.assertRaises(ValueError):
            request([[0, 0]])

    def test_non_finite_rejected(self):
        with self.assertRaises(ValueError):
            request([[float("inf"), 1]])

    def test_bad_planner_rejected(self):
        with self.assertRaises(ValueError):
            MoERoutingPlanner(top_k=0)
        with self.assertRaises(ValueError):
            MoERoutingPlanner(capacity_factor=0)
        with self.assertRaises(ValueError):
            expert_capacity(0, 4, 1, 1.0)


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.planner = MoERoutingPlanner(
            top_k=1, capacity_factor=1.0)
        self.requests = [request(HOT)]

    def test_empty_contract_rejected(self):
        with self.assertRaises(ValueError):
            MoERoutingContract()

    def test_fraction_bounds_checked(self):
        with self.assertRaises(ValueError):
            MoERoutingContract(max_dropped_slot_fraction=1.5)
        with self.assertRaises(ValueError):
            MoERoutingContract(max_load_imbalance=-1)

    def test_violations_named(self):
        contract = MoERoutingContract(
            min_gate_mass_retained_fraction=0.9,
            max_unserved_token_fraction=0.1,
            max_load_imbalance=1.5)
        plan = self.planner.plan(self.requests, "topk_drop_order")
        report = contract.check(plan)
        self.assertFalse(report.passed)
        text = " ".join(report.violations)
        self.assertIn("min_gate_mass_retained_fraction", text)
        self.assertIn("max_unserved_token_fraction", text)

    def test_assigned_fraction_bound_catches_expert_choice(self):
        planner = MoERoutingPlanner(
            top_k=2, capacity_factor=1.25)
        contract = MoERoutingContract(
            max_assigned_slot_fraction=1.05)
        plan = planner.plan(
            [request([[4, 3, 2, 1]] * 8)], "expert_choice")
        report = contract.check(plan)
        self.assertFalse(report.passed)
        self.assertIn(
            "max_assigned_slot_fraction", report.violations[0])

    def test_choose_policy_picks_passing(self):
        contract = MoERoutingContract(
            min_gate_mass_retained_fraction=0.3,
            max_unserved_token_fraction=0.0,
            max_load_imbalance=1.5,
            max_assigned_slot_fraction=1.05)
        choice = self.planner.choose_policy(
            self.requests, contract=contract)
        self.assertIsNotNone(choice)
        self.assertEqual(choice.policy, "topk_reroute")

    def test_choose_policy_none_when_none_pass(self):
        contract = MoERoutingContract(
            min_gate_mass_retained_fraction=1.0,
            max_load_imbalance=1.0)
        self.assertIsNone(self.planner.choose_policy(
            self.requests, contract=contract))


class VerifyTests(unittest.TestCase):
    def test_pass_on_policy_assignment(self):
        planner = MoERoutingPlanner(
            top_k=1, capacity_factor=1.0)
        plan = planner.plan_request(request(HOT), "topk_reroute")
        result = verify_routing(
            HOT, plan.assignments, policy="topk_reroute",
            top_k=1, capacity_factor=1.0)
        self.assertEqual(result.verdict, "pass")
        self.assertEqual(result.violations, ())

    def test_duplicate_and_over_capacity_named(self):
        result = verify_routing(
            HOT, [(0, 0), (0, 0), (1, 0)],
            policy="topk_drop_order", top_k=1,
            capacity_factor=1.0)
        self.assertEqual(result.verdict, "fail")
        text = " ".join(result.violations)
        self.assertIn("duplicate", text)
        self.assertIn("over capacity", text)

    def test_token_over_top_k_named(self):
        result = verify_routing(
            HOT, [(0, 0), (0, 1), (3, 3)],
            policy="topk_unbounded", top_k=1)
        self.assertEqual(result.verdict, "fail")
        self.assertIn(
            "over top_k", " ".join(result.violations))

    def test_out_of_range_named(self):
        result = verify_routing(
            HOT, [(0, 9)], policy="topk_unbounded", top_k=1)
        self.assertEqual(result.verdict, "fail")
        self.assertIn(
            "out of range", " ".join(result.violations))

    def test_mismatch_named(self):
        result = verify_routing(
            HOT, [(0, 1), (3, 3)], policy="topk_drop_order",
            top_k=1, capacity_factor=1.0)
        self.assertEqual(result.verdict, "fail")
        self.assertIn(
            "does not match", " ".join(result.violations))

    def test_unknown_on_thin_evidence(self):
        result = verify_routing(
            HOT, [], policy="topk_unbounded", top_k=1,
            min_tokens=100)
        self.assertEqual(result.verdict, "unknown")


class EvalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run_moe_routing_eval(seed=42, per_family=3)

    def test_deterministic(self):
        again = run_moe_routing_eval(seed=42, per_family=3)
        self.assertEqual(self.report, again)

    def test_hot_expert_separates_policies(self):
        family = self.report["families"]["hot_expert"]["policies"]
        self.assertGreater(
            family["topk_unbounded"]["imbalance"], 3.0)
        self.assertGreater(
            family["topk_drop_order"]["dropped_fraction"], 0.3)
        self.assertEqual(
            family["topk_reroute"]["dropped_fraction"], 0.0)
        self.assertEqual(
            self.report["families"]["hot_expert"]
            ["chosen_none"], 1.0)

    def test_uniform_ties_expert_choice_unserves(self):
        family = self.report["families"]["uniform_ties"]
        self.assertGreater(
            family["policies"]["expert_choice"]
            ["unserved_fraction"], 0.6)
        self.assertEqual(
            family["policies"]["topk_reroute"]["passed"], 1.0)
        self.assertEqual(family["chosen"]["topk_reroute"], 1.0)

    def test_priority_beats_order_on_zipf_unserved(self):
        family = self.report["families"]["zipf_popularity"]
        self.assertLess(
            family["policies"]["topk_drop_priority"]
            ["unserved_fraction"],
            family["policies"]["topk_drop_order"]
            ["unserved_fraction"])

    def test_expert_choice_gate_mass_can_exceed_one(self):
        family = self.report["families"]["balanced"]["policies"]
        self.assertGreater(
            family["expert_choice"]["gate_mass"], 1.0)
        self.assertEqual(
            family["expert_choice"]["assigned_fraction"], 1.25)

    def test_format_report_mentions_families(self):
        text = format_report(self.report)
        for family in self.report["families"]:
            self.assertIn(family, text)


if __name__ == "__main__":
    unittest.main()
