import unittest

from agent_loop_runtime.batch_fairness import (
    BatchFairnessContract,
    BatchFairnessPlanner,
    BatchRequest,
)
from agent_loop_runtime.batch_fairness_eval import (
    format_report,
    run_batch_fairness_eval,
)


def req(rid, tenant="tenant-a", at=0, out=10, priority=0):
    return BatchRequest(rid, tenant, at, out, priority)


def flood():
    requests = [req(f"fill-{i}", at=0, out=20, priority=2)
                for i in range(4)]
    requests.append(req("victim", "tenant-b", at=1, out=40,
                        priority=0))
    requests.extend(
        req(f"high-{i}", at=5 * (i + 1), out=20, priority=2)
        for i in range(80))
    return requests


def by_id(plan, rid):
    return [r for r in plan.requests if r.request_id == rid][0]


class ValidationTests(unittest.TestCase):
    def test_request_validation(self):
        for kwargs in ({"request_id": "", "tenant": "t",
                        "arrival_step": 0, "output_tokens": 10},
                       {"request_id": "r", "tenant": "",
                        "arrival_step": 0, "output_tokens": 10},
                       {"request_id": "r", "tenant": "t",
                        "arrival_step": -1, "output_tokens": 10},
                       {"request_id": "r", "tenant": "t",
                        "arrival_step": 0.5, "output_tokens": 10},
                       {"request_id": "r", "tenant": "t",
                        "arrival_step": 0, "output_tokens": 0},
                       {"request_id": "r", "tenant": "t",
                        "arrival_step": 0, "output_tokens": True},
                       {"request_id": "r", "tenant": "t",
                        "arrival_step": 0, "output_tokens": 10,
                        "priority": 1.5}):
            with self.assertRaises(ValueError):
                BatchRequest(**kwargs)

    def test_planner_validation(self):
        with self.assertRaises(ValueError):
            BatchFairnessPlanner(max_running=0)
        with self.assertRaises(ValueError):
            BatchFairnessPlanner(max_running=2,
                                 aging_interval_steps=0)
        with self.assertRaises(ValueError):
            BatchFairnessPlanner(max_running=2).plan(
                [], policy="whatever")

    def test_duplicate_request_ids_rejected(self):
        planner = BatchFairnessPlanner(max_running=2)
        with self.assertRaises(ValueError):
            planner.plan([req("a"), req("a", at=1)])

    def test_non_request_rejected(self):
        planner = BatchFairnessPlanner(max_running=2)
        with self.assertRaises(ValueError):
            planner.plan([("a", 0, 10)])


class SimulationTests(unittest.TestCase):
    def test_empty_plan(self):
        plan = BatchFairnessPlanner(max_running=2).plan([])
        self.assertEqual(plan.requests, ())
        self.assertEqual(plan.max_wait_steps, 0)
        self.assertEqual(plan.mean_slowdown, 0.0)
        self.assertEqual(plan.jain_index, 1.0)
        self.assertEqual(plan.promotion_bound_steps, 0.0)

    def test_single_request_no_wait(self):
        plan = BatchFairnessPlanner(max_running=1).plan(
            [req("a", at=5, out=10)], policy="fcfs")
        record = plan.requests[0]
        self.assertEqual(record.admission_step, 5)
        self.assertEqual(record.completion_step, 15)
        self.assertEqual(record.wait_steps, 0)
        self.assertEqual(record.slowdown, 1.0)
        self.assertEqual(plan.makespan_steps, 15)

    def test_slot_frees_at_completion_step(self):
        planner = BatchFairnessPlanner(max_running=1)
        plan = planner.plan(
            [req("a", at=0, out=10), req("b", at=3, out=5)],
            policy="fcfs")
        self.assertEqual(by_id(plan, "b").admission_step, 10)
        self.assertEqual(by_id(plan, "b").wait_steps, 7)

    def test_idle_gap_jumps_to_next_arrival(self):
        planner = BatchFairnessPlanner(max_running=2)
        plan = planner.plan(
            [req("a", at=0, out=5), req("b", at=100, out=5)],
            policy="fcfs")
        self.assertEqual(by_id(plan, "b").wait_steps, 0)
        self.assertEqual(plan.makespan_steps, 105)

    def test_fcfs_never_overtakes(self):
        planner = BatchFairnessPlanner(max_running=4)
        plan = planner.plan(flood(), policy="fcfs")
        self.assertEqual(plan.max_overtakes, 0)
        self.assertEqual(by_id(plan, "victim").wait_steps, 19)

    def test_shortest_starves_long_request(self):
        requests = [req(f"fill-{i}", at=0, out=12, priority=1)
                    for i in range(4)]
        requests.append(req("victim", "tenant-b", at=1, out=200,
                            priority=1))
        requests.extend(
            req(f"short-{i}", at=3 * (i + 1), out=12, priority=1)
            for i in range(70))
        planner = BatchFairnessPlanner(max_running=4)
        shortest = planner.plan(requests, policy="shortest")
        fcfs = planner.plan(requests, policy="fcfs")
        self.assertGreater(by_id(shortest, "victim").wait_steps,
                           150)
        self.assertGreater(by_id(shortest, "victim").overtakes, 60)
        self.assertLess(shortest.mean_slowdown, fcfs.mean_slowdown)
        self.assertLess(by_id(fcfs, "victim").wait_steps, 20)

    def test_priority_starves_low_tier(self):
        planner = BatchFairnessPlanner(max_running=4)
        plan = planner.plan(flood(), policy="priority")
        victim = by_id(plan, "victim")
        self.assertEqual(victim.wait_steps, 419)
        self.assertEqual(victim.overtakes, 80)
        self.assertEqual(plan.mean_wait_by_priority[0], 419.0)

    def test_aging_caps_wait_near_promotion_bound(self):
        planner = BatchFairnessPlanner(
            max_running=4, aging_interval_steps=25.0)
        plan = planner.plan(flood(), policy="aging")
        victim = by_id(plan, "victim")
        self.assertEqual(plan.promotion_bound_steps, 50.0)
        self.assertEqual(victim.wait_steps, 59)
        self.assertEqual(victim.overtakes, 8)
        self.assertLess(plan.max_wait_steps, 120)

    def test_promotion_bound_scales_with_tier_gap(self):
        planner = BatchFairnessPlanner(
            max_running=2, aging_interval_steps=10.0)
        requests = [req("low", priority=-1), req("high", at=1,
                                                  priority=3)]
        self.assertEqual(
            planner.promotion_bound_steps(requests), 40.0)
        same = [req("a", priority=2), req("b", at=1, priority=2)]
        self.assertEqual(planner.promotion_bound_steps(same), 0.0)

    def test_aging_harm_urgent_waits_behind_stale_low(self):
        requests = [req(f"low-{i}", at=i % 30, out=60, priority=0)
                    for i in range(60)]
        requests.extend(
            req(f"urgent-{i}", "tenant-b", at=200 + i, out=20,
                priority=3) for i in range(12))
        planner = BatchFairnessPlanner(
            max_running=4, aging_interval_steps=25.0)
        priority = planner.plan(requests, policy="priority")
        aging = planner.plan(requests, policy="aging")
        self.assertGreater(aging.mean_wait_by_priority[3],
                           10 * priority.mean_wait_by_priority[3])

    def test_same_step_admissions_do_not_overtake(self):
        planner = BatchFairnessPlanner(max_running=2)
        plan = planner.plan(
            [req("a", at=0, out=30, priority=0),
             req("b", at=0, out=10, priority=0)],
            policy="shortest")
        self.assertEqual(plan.total_overtakes, 0)

    def test_jain_index_equal_and_unequal(self):
        planner = BatchFairnessPlanner(max_running=1)
        equal = planner.plan(
            [req("a", "tenant-a", at=0, out=10),
             req("b", "tenant-b", at=0, out=10)], policy="fcfs")
        self.assertLess(equal.jain_index, 1.0)
        single = planner.plan([req("a"), req("b", at=1)],
                              policy="fcfs")
        self.assertEqual(single.jain_index, 1.0)

    def test_p95_and_aggregates(self):
        planner = BatchFairnessPlanner(max_running=1)
        requests = [req(f"r{i}", at=0, out=10) for i in range(20)]
        plan = planner.plan(requests, policy="fcfs")
        self.assertEqual(plan.max_wait_steps, 190)
        self.assertEqual(plan.p95_wait_steps, 180)
        self.assertEqual(plan.mean_wait_steps, 95.0)
        self.assertEqual(plan.makespan_steps, 200)

    def test_plan_to_dict_round_trips_keys(self):
        planner = BatchFairnessPlanner(max_running=4)
        data = planner.plan(flood(), policy="aging").to_dict()
        self.assertEqual(data["policy"], "aging")
        self.assertEqual(data["promotion_bound_steps"], 50.0)
        self.assertIn("0", data["mean_wait_by_priority"])
        self.assertEqual(len(data["requests"]), 85)


class ContractTests(unittest.TestCase):
    def test_empty_contract_rejected(self):
        with self.assertRaises(ValueError):
            BatchFairnessContract()

    def test_contract_bound_validation(self):
        for kwargs in ({"max_wait_steps": -1},
                       {"max_overtakes": 1.5},
                       {"min_jain_index": 1.5},
                       {"min_jain_index": -0.1},
                       {"max_mean_slowdown": 0.5}):
            with self.assertRaises(ValueError):
                BatchFairnessContract(**kwargs)

    def test_contract_names_every_broken_bound(self):
        planner = BatchFairnessPlanner(max_running=4)
        plan = planner.plan(flood(), policy="priority")
        contract = BatchFairnessContract(
            max_wait_steps=120, max_overtakes=40,
            min_jain_index=0.70, max_mean_slowdown=1.2)
        report = contract.check(plan)
        self.assertFalse(report.passed)
        self.assertEqual(len(report.violations), 4)
        text = " ".join(report.violations)
        for name in ("max_wait_steps", "max_overtakes",
                     "jain_index", "mean_slowdown"):
            self.assertIn(name, text)

    def test_choose_policy_picks_lowest_slowdown_passing(self):
        planner = BatchFairnessPlanner(
            max_running=4, aging_interval_steps=25.0)
        contract = BatchFairnessContract(
            max_wait_steps=120, max_overtakes=40,
            min_jain_index=0.70, max_mean_slowdown=5.0)
        choice = planner.choose_policy(flood(), contract=contract)
        self.assertEqual(choice.policy, "aging")
        self.assertFalse(choice.reports["priority"].passed)
        self.assertTrue(choice.reports["fcfs"].passed)

    def test_choose_policy_none_when_none_pass(self):
        planner = BatchFairnessPlanner(max_running=4)
        contract = BatchFairnessContract(max_wait_steps=10)
        choice = planner.choose_policy(flood(), contract=contract)
        self.assertIsNone(choice.policy)
        self.assertEqual(len(choice.plans), 4)
        self.assertEqual(len(choice.reports), 4)

    def test_choose_policy_without_contract(self):
        planner = BatchFairnessPlanner(max_running=4)
        choice = planner.choose_policy(flood())
        self.assertIn(choice.policy, ("shortest", "priority"))
        self.assertEqual(choice.reports, {})

    def test_choose_policy_rejects_bad_candidates(self):
        planner = BatchFairnessPlanner(max_running=2)
        with self.assertRaises(ValueError):
            planner.choose_policy([], policies=())
        with self.assertRaises(ValueError):
            planner.choose_policy([], policies=("fcfs", "fcfs"))


class EvalTests(unittest.TestCase):
    def test_eval_faults_isolated_per_family(self):
        report = run_batch_fairness_eval(seed=42, per_family=3)
        families = report["families"]
        self.assertEqual(families["balanced_mix"]["aging_pass"],
                         1.0)
        self.assertGreater(
            families["short_stream"]["shortest_max_overtakes"], 40)
        self.assertEqual(
            families["short_stream"]["fcfs_pass"], 1.0)
        self.assertGreater(
            families["priority_flood"]["priority_max_wait"], 120)
        self.assertEqual(
            families["priority_flood"]["aging_pass"], 1.0)
        self.assertEqual(
            families["tenant_flood"]["chosen_pass"], 0.0)
        self.assertGreater(
            families["urgent_burst"]["aging_top_tier_wait"],
            families["urgent_burst"]["priority_top_tier_wait"])

    def test_eval_report_formats(self):
        text = format_report(run_batch_fairness_eval(per_family=1))
        self.assertIn("priority_flood", text)
        with self.assertRaises(ValueError):
            run_batch_fairness_eval(per_family=0)


if __name__ == "__main__":
    unittest.main()
