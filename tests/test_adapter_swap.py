import unittest

from agent_loop_runtime import (
    Adapter,
    AdapterRequest,
    AdapterSwapContract,
    AdapterSwapPlanner,
)
from agent_loop_runtime.adapter_swap_eval import (
    format_report,
    run_adapter_swap_eval,
)


def planner(names=("a", "b", "c", "d", "e"), capacity=400.0,
            pinned=(), **overrides):
    values = dict(load_bandwidth_mb_per_second=2000.0,
                  load_fixed_seconds=0.01)
    values.update(overrides)
    return AdapterSwapPlanner(
        [Adapter(name, 100.0) for name in names],
        capacity_mb=capacity, pinned=pinned, **values)


def requests(names, spacing=0.04, service=0.02):
    return [AdapterRequest(f"req-{i}", spacing * i, name, service)
            for i, name in enumerate(names)]


class CostTests(unittest.TestCase):
    def test_load_price_is_fixed_plus_size_over_bandwidth(self):
        self.assertAlmostEqual(planner().load_seconds("a"), 0.06)

    def test_unknown_adapter_load_rejected(self):
        with self.assertRaises(ValueError):
            planner().load_seconds("nope")

    def test_invalid_planner_inputs_rejected(self):
        for kwargs in ({"capacity": 0.0},
                       {"load_bandwidth_mb_per_second": -1.0},
                       {"load_fixed_seconds": float("inf")},
                       {"pinned": ("nope",)},
                       {"pinned": ("a", "a")},
                       {"capacity": 150.0, "pinned": ("a", "b")}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    planner(**kwargs)

    def test_duplicate_and_empty_adapters_rejected(self):
        with self.assertRaises(ValueError):
            AdapterSwapPlanner(
                [Adapter("a", 1.0), Adapter("a", 2.0)],
                capacity_mb=10.0, load_bandwidth_mb_per_second=1.0)
        with self.assertRaises(ValueError):
            AdapterSwapPlanner(
                [], capacity_mb=10.0,
                load_bandwidth_mb_per_second=1.0)

    def test_invalid_adapter_and_request_rejected(self):
        with self.assertRaises(ValueError):
            Adapter("", 100.0)
        with self.assertRaises(ValueError):
            Adapter("a", True)
        with self.assertRaises(ValueError):
            AdapterRequest("r", -1.0, "a", 0.02)
        with self.assertRaises(ValueError):
            AdapterRequest("r", 0.0, "a", 0.0)


class PlanTests(unittest.TestCase):
    def test_hot_set_pays_only_cold_loads(self):
        plan = planner().plan(requests(["a", "b", "a", "b", "a"]))
        self.assertEqual(plan.loads, 2)
        self.assertEqual(plan.evictions, 0)
        self.assertAlmostEqual(plan.hit_rate, 0.6)
        self.assertGreater(plan.mean_latency_slowdown, 1.0)

    def test_rotation_thrashes_lru(self):
        names = ["a", "b", "c", "d", "e"] * 4
        plan = planner().plan(requests(names), policy="lru")
        self.assertEqual(plan.load_fraction, 1.0)
        self.assertEqual(plan.hit_rate, 0.0)

    def test_pinned_rotation_bypasses_only_unpinned(self):
        names = ["a", "b", "c", "d", "e"] * 4
        plan = planner(pinned=("a", "b", "c", "d")).plan(
            requests(names), policy="pinned")
        self.assertAlmostEqual(plan.load_fraction, 0.2)
        self.assertEqual(plan.bypasses, 4)
        self.assertEqual(plan.evictions, 0)

    def test_pinned_preload_is_not_charged(self):
        plan = planner(pinned=("a",)).plan(
            requests(["a", "a"]), policy="pinned")
        self.assertEqual(plan.total_load_seconds, 0.0)
        self.assertEqual(plan.hit_rate, 1.0)

    def test_wrong_pins_fill_cache_and_force_bypass(self):
        plan = planner(pinned=("d", "e"), capacity=200.0).plan(
            requests(["a", "a", "a"]), policy="pinned")
        self.assertEqual(plan.bypasses, 3)
        self.assertEqual(plan.loads, 0)

    def test_admission_never_retains_one_hit_adapter(self):
        names = ["a", "b", "c", "a", "b", "c", "x", "a", "b", "c", "y", "a"]
        plan = planner(names=("a", "b", "c", "x", "y"),
                       capacity=300.0).plan(
            requests(names), policy="admission")
        outcomes = {r.request_id: r.outcome for r in plan.requests}
        self.assertEqual(outcomes["req-6"], "bypass")
        self.assertEqual(outcomes["req-10"], "bypass")
        # Hot adapters survive both one-hit adapters.
        self.assertEqual(outcomes["req-7"], "hit")
        self.assertEqual(outcomes["req-11"], "hit")

    def test_admission_second_touch_loads_and_retains(self):
        plan = planner().plan(requests(["a", "a", "a"]),
                              policy="admission")
        self.assertEqual([r.outcome for r in plan.requests],
                         ["bypass", "load", "hit"])

    def test_lru_one_hit_evicts_hot_adapter(self):
        names = ["a", "b", "c", "x", "a"]
        plan = planner(names=("a", "b", "c", "x"),
                       capacity=300.0).plan(requests(names))
        self.assertEqual(plan.requests[-1].outcome, "load")

    def test_oversized_adapter_always_bypasses(self):
        big = AdapterSwapPlanner(
            [Adapter("big", 500.0), Adapter("a", 100.0)],
            capacity_mb=400.0, load_bandwidth_mb_per_second=2000.0)
        plan = big.plan(requests(["big", "a", "big", "a"]))
        self.assertEqual([r.outcome for r in plan.requests],
                         ["bypass", "load", "bypass", "hit"])

    def test_load_stall_delays_queued_requests(self):
        plan = planner().plan(
            requests(["a", "b"], spacing=0.0, service=0.02))
        # First request loads then serves; second waits for both.
        self.assertAlmostEqual(plan.requests[0].completion_seconds,
                               0.08)
        self.assertAlmostEqual(plan.requests[1].start_seconds, 0.08)
        self.assertGreater(plan.p95_latency_seconds,
                           plan.mean_latency_seconds)

    def test_requests_sorted_by_arrival(self):
        shuffled = [AdapterRequest("late", 1.0, "a", 0.02),
                    AdapterRequest("early", 0.0, "a", 0.02)]
        plan = planner().plan(shuffled)
        self.assertEqual([r.request_id for r in plan.requests],
                         ["early", "late"])

    def test_empty_workload_is_a_clean_plan(self):
        plan = planner().plan([])
        self.assertEqual(plan.makespan_seconds, 0.0)
        self.assertEqual(plan.mean_latency_slowdown, 1.0)
        self.assertEqual(plan.hit_rate, 1.0)

    def test_unknown_policy_and_bad_requests_rejected(self):
        with self.assertRaises(ValueError):
            planner().plan(requests(["a"]), policy="random")
        with self.assertRaises(ValueError):
            planner().plan(requests(["nope"]))
        with self.assertRaises(ValueError):
            planner().plan([AdapterRequest("r", 0.0, "a", 0.02),
                            AdapterRequest("r", 0.1, "a", 0.02)])

    def test_plan_to_dict_is_json_shaped(self):
        data = planner().plan(requests(["a", "b"])).to_dict()
        self.assertEqual(data["policy"], "lru")
        self.assertEqual(len(data["requests"]), 2)
        self.assertIn("load_fraction", data)


class ContractTests(unittest.TestCase):
    def test_empty_contract_rejected(self):
        with self.assertRaises(ValueError):
            AdapterSwapContract()

    def test_impossible_bounds_rejected(self):
        with self.assertRaises(ValueError):
            AdapterSwapContract(max_load_fraction=1.5)
        with self.assertRaises(ValueError):
            AdapterSwapContract(max_mean_latency_slowdown=0.5)

    def test_violations_are_named(self):
        plan = planner().plan(requests(["a", "b", "c", "d", "e"] * 2))
        report = AdapterSwapContract(
            max_load_fraction=0.35,
            max_total_load_seconds=0.1,
            max_mean_latency_slowdown=3.0).check(plan)
        self.assertFalse(report.passed)
        self.assertEqual(len(report.violations), 3)

    def test_choose_policy_picks_fastest_passing(self):
        names = ["a", "b", "c", "d", "e"] * 6
        choice = planner(pinned=("a", "b", "c", "d")).choose_policy(
            requests(names),
            contract=AdapterSwapContract(max_load_fraction=0.35))
        self.assertEqual(choice.policy, "pinned")
        self.assertEqual(set(choice.plans),
                         {"lru", "lfu", "admission", "pinned"})

    def test_choose_policy_returns_none_when_none_pass(self):
        names = ["a", "b", "c", "d", "e"] * 6
        choice = planner().choose_policy(
            requests(names), policies=("lru", "lfu"),
            contract=AdapterSwapContract(max_load_fraction=0.35))
        self.assertIsNone(choice.policy)
        self.assertFalse(choice.reports["lru"].passed)

    def test_choose_policy_without_contract_picks_fastest(self):
        choice = planner(pinned=("a",)).choose_policy(
            requests(["a", "a", "a"]))
        self.assertEqual(choice.policy, "pinned")
        self.assertEqual(choice.reports, {})

    def test_choose_policy_rejects_bad_candidates(self):
        with self.assertRaises(ValueError):
            planner().choose_policy(requests(["a"]), policies=())
        with self.assertRaises(ValueError):
            planner().choose_policy(
                requests(["a"]), policies=("lru", "lru"))


class EvalTests(unittest.TestCase):
    def test_eval_is_deterministic(self):
        first = run_adapter_swap_eval(seed=42, per_family=3)
        second = run_adapter_swap_eval(seed=42, per_family=3)
        self.assertEqual(first, second)

    def test_eval_thrash_and_wrong_pin_properties(self):
        report = run_adapter_swap_eval(seed=42, per_family=10)
        thrash = report["families"]["thrash_cycle"]
        self.assertEqual(thrash["lru_load_fraction"], 1.0)
        self.assertEqual(thrash["pinned_pass"], 1.0)
        self.assertEqual(thrash["lru_pass"], 0.0)
        wrong = report["families"]["wrong_pins"]
        self.assertEqual(wrong["pinned_pass"], 0.0)
        self.assertEqual(wrong["lru_pass"], 1.0)
        one_hit = report["families"]["one_hit_wonders"]
        self.assertLess(one_hit["admission_load_fraction"],
                        one_hit["lru_load_fraction"])
        self.assertIn("thrash_cycle", format_report(report))

    def test_eval_rejects_empty_run(self):
        with self.assertRaises(ValueError):
            run_adapter_swap_eval(per_family=0)


if __name__ == "__main__":
    unittest.main()
