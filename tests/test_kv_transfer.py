import unittest

from agent_loop_runtime.kv_transfer import (
    KVTransferContract,
    KVTransferPlanner,
    TransferRequest,
)
from agent_loop_runtime.kv_transfer_eval import (
    format_report,
    run_kv_transfer_eval,
)


def planner(**overrides):
    settings = {
        "prefill_tokens_per_second": 100_000,
        "link_bytes_per_second": 1_000_000_000,
        "bytes_per_token": 100_000,
        "transfer_fixed_seconds": 0.001,
        "recompute_tokens_per_second": 20_000,
        "recompute_fixed_seconds": 0.05,
    }
    settings.update(overrides)
    return KVTransferPlanner(**settings)


def req(rid, tenant="tenant-a", at=0.0, tokens=1000, budget=None):
    return TransferRequest(rid, tenant, at, tokens, budget)


def bulk_flood():
    requests = [req(f"bulk-{i}", "tenant-bulk", 0.0, 8000, 10.0)
                for i in range(6)]
    requests.extend(
        req(f"interactive-{i}", "tenant-interactive",
            0.2 + 0.5 * i, 500, 1.0)
        for i in range(12))
    return requests


def by_id(plan, rid):
    return [r for r in plan.requests if r.request_id == rid][0]


class ValidationTests(unittest.TestCase):
    def test_request_validation(self):
        for kwargs in ({"request_id": "", "tenant": "t",
                        "arrival_seconds": 0.0, "prompt_tokens": 10},
                       {"request_id": "r", "tenant": "",
                        "arrival_seconds": 0.0, "prompt_tokens": 10},
                       {"request_id": "r", "tenant": "t",
                        "arrival_seconds": -1.0, "prompt_tokens": 10},
                       {"request_id": "r", "tenant": "t",
                        "arrival_seconds": 0.0, "prompt_tokens": 0},
                       {"request_id": "r", "tenant": "t",
                        "arrival_seconds": 0.0, "prompt_tokens": True},
                       {"request_id": "r", "tenant": "t",
                        "arrival_seconds": 0.0, "prompt_tokens": 10,
                        "ttft_budget_seconds": 0.0}):
            with self.assertRaises(ValueError):
                TransferRequest(**kwargs)

    def test_planner_validation(self):
        for overrides in (
                {"prefill_tokens_per_second": 0},
                {"link_bytes_per_second": -1},
                {"bytes_per_token": 0},
                {"overlap_fraction": 1.0},
                {"overlap_fraction": -0.1},
                {"transfer_fixed_seconds": -0.1},
                {"recompute_tokens_per_second": 0},
                {"recompute_fixed_seconds": -1}):
            with self.assertRaises(ValueError):
                planner(**overrides)

    def test_plan_validation(self):
        with self.assertRaises(ValueError):
            planner().plan([req("a")], policy="random")
        with self.assertRaises(ValueError):
            planner().plan([req("a"), req("a")])
        with self.assertRaises(ValueError):
            planner().plan([object()])

    def test_contract_validation(self):
        with self.assertRaises(ValueError):
            KVTransferContract()
        with self.assertRaises(ValueError):
            KVTransferContract(max_deadline_miss_fraction=1.5)
        with self.assertRaises(ValueError):
            KVTransferContract(max_mean_slowdown=0.5)
        with self.assertRaises(ValueError):
            KVTransferContract(max_mean_ttft_seconds=0)


class AccountingTests(unittest.TestCase):
    def test_lone_request_ttft(self):
        plan = planner().plan([req("a", tokens=4000, budget=1.0)])
        record = plan.requests[0]
        self.assertAlmostEqual(record.prefill_end_seconds, 0.04)
        self.assertAlmostEqual(record.transfer_end_seconds, 0.441)
        self.assertAlmostEqual(plan.mean_ttft_seconds, 0.441)
        self.assertAlmostEqual(plan.mean_slowdown, 1.0)
        self.assertFalse(record.deadline_missed)

    def test_kv_bytes_and_transfer_seconds(self):
        self.assertEqual(planner().kv_bytes(4000), 400_000_000)
        self.assertAlmostEqual(
            planner().transfer_seconds(4000), 0.401)

    def test_prefill_is_serial_fcfs(self):
        plan = planner().plan(
            [req("a", tokens=10000), req("b", tokens=10000)])
        self.assertAlmostEqual(
            by_id(plan, "b").prefill_start_seconds, 0.1)

    def test_overlap_releases_transfer_early(self):
        plan = planner(overlap_fraction=0.5).plan(
            [req("a", tokens=4000)])
        record = plan.requests[0]
        self.assertAlmostEqual(record.transfer_ready_seconds, 0.02)
        self.assertAlmostEqual(record.ttft_seconds, 0.421)
        self.assertGreaterEqual(record.decode_start_seconds,
                                record.prefill_end_seconds)

    def test_unbudgeted_cannot_miss(self):
        plan = planner().plan([req("a", tokens=4000)])
        self.assertIsNone(plan.requests[0].deadline_missed)
        self.assertEqual(plan.budgeted_requests, 0)
        self.assertEqual(plan.deadline_miss_fraction, 0.0)

    def test_empty_plan(self):
        plan = planner().plan([])
        self.assertEqual(plan.mean_ttft_seconds, 0.0)
        self.assertEqual(plan.requests, ())
        self.assertEqual(plan.link_utilization, 0.0)

    def test_link_load_ratio(self):
        requests = [req(f"r{i}", tokens=4000) for i in range(10)]
        ratio = planner().link_load_ratio(
            requests, window_seconds=2.0)
        self.assertAlmostEqual(ratio, 10 * 0.401 / 2.0)
        with self.assertRaises(ValueError):
            planner().link_load_ratio(requests, window_seconds=0)

    def test_to_dict_round_trip_shape(self):
        plan = planner().plan([req("a", budget=1.0)])
        data = plan.to_dict()
        self.assertEqual(data["policy"], "deadline")
        self.assertEqual(data["requests"][0]["request_id"], "a")
        self.assertIn("mean_ttft_by_tenant", data)


class PolicyTests(unittest.TestCase):
    def test_fcfs_starves_interactive_behind_bulk(self):
        contract = KVTransferContract(
            max_mean_ttft_seconds=2.0,
            max_deadline_miss_fraction=0.01)
        choice = planner().choose_policy(
            bulk_flood(), contract=contract)
        fcfs = choice.plans["fcfs"]
        self.assertAlmostEqual(fcfs.deadline_miss_fraction, 0.5)
        self.assertFalse(choice.reports["fcfs"].passed)
        for policy in ("smallest", "deadline", "fair_share"):
            self.assertEqual(
                choice.plans[policy].deadline_miss_fraction, 0.0)
            self.assertTrue(choice.reports[policy].passed)
        self.assertEqual(choice.policy, "smallest")

    def test_deadline_protects_large_tight_budget(self):
        requests = [req("fill", "tenant-a", 0.0, 6000, 5.0)]
        requests.extend(
            req(f"small-{i}", "tenant-b", 0.0, 400, 5.0)
            for i in range(30))
        requests.append(req("large", "tenant-a", 0.1, 6000, 1.4))
        smallest = planner().plan(requests, policy="smallest")
        deadline = planner().plan(requests, policy="deadline")
        self.assertTrue(by_id(smallest, "large").deadline_missed)
        self.assertFalse(by_id(deadline, "large").deadline_missed)
        self.assertGreater(deadline.mean_ttft_seconds,
                           smallest.mean_ttft_seconds)

    def test_fair_share_harm_tiny_tenant(self):
        requests = [req("fill", "tenant-urgent", 0.0, 5000, 5.0)]
        requests.extend(
            req(f"tiny-{i}", "tenant-tiny", 0.0, 300, 5.0)
            for i in range(40))
        requests.append(
            req("urgent", "tenant-urgent", 0.1, 5000, 1.15))
        fair = planner().plan(requests, policy="fair_share")
        deadline = planner().plan(requests, policy="deadline")
        self.assertTrue(by_id(fair, "urgent").deadline_missed)
        self.assertFalse(by_id(deadline, "urgent").deadline_missed)

    def test_unbudgeted_goes_last_under_deadline(self):
        requests = [req("fill", "tenant-a", 0.0, 6000, 5.0),
                    req("loose", "tenant-b", 0.0, 400),
                    req("tight", "tenant-b", 0.0, 400, 1.0)]
        plan = planner().plan(requests, policy="deadline")
        self.assertLess(
            by_id(plan, "tight").transfer_start_seconds,
            by_id(plan, "loose").transfer_start_seconds)

    def test_link_never_idles_for_future_request(self):
        requests = [req("bulk", "tenant-a", 0.0, 8000, 10.0),
                    req("small", "tenant-b", 0.1, 100, 0.2)]
        plan = planner().plan(requests, policy="smallest")
        self.assertAlmostEqual(
            by_id(plan, "bulk").transfer_start_seconds, 0.08)
        self.assertTrue(by_id(plan, "small").deadline_missed)

    def test_choose_policy_none_when_none_pass(self):
        contract = KVTransferContract(
            max_deadline_miss_fraction=0.0)
        slow = planner(link_bytes_per_second=100_000_000)
        choice = slow.choose_policy(
            [req("a", tokens=4000, budget=1.0)], contract=contract)
        self.assertIsNone(choice.policy)
        self.assertEqual(len(choice.plans), 4)
        self.assertEqual(len(choice.reports), 4)

    def test_choose_policy_validation(self):
        with self.assertRaises(ValueError):
            planner().choose_policy([req("a")], policies=())
        with self.assertRaises(ValueError):
            planner().choose_policy(
                [req("a")], policies=("fcfs", "fcfs"))

    def test_contract_names_violations(self):
        contract = KVTransferContract(
            max_mean_ttft_seconds=0.1, max_p95_ttft_seconds=0.1,
            max_deadline_miss_fraction=0.0, max_mean_slowdown=1.0)
        plan = planner().plan(
            bulk_flood(), policy="fcfs")
        report = contract.check(plan)
        self.assertFalse(report.passed)
        self.assertEqual(len(report.violations), 4)


class BreakEvenTests(unittest.TestCase):
    def test_break_even_length(self):
        self.assertAlmostEqual(
            planner().break_even_prompt_tokens(), 980.0)
        self.assertEqual(planner().cheaper_mode(100), "transfer")
        self.assertEqual(planner().cheaper_mode(4000), "recompute")

    def test_slow_link_break_even_is_short(self):
        slow = planner(link_bytes_per_second=100_000_000)
        self.assertLess(slow.break_even_prompt_tokens(), 100)
        self.assertEqual(slow.cheaper_mode(4000), "recompute")

    def test_no_break_even_when_transfer_always_cheaper(self):
        fast = planner(link_bytes_per_second=100_000_000_000)
        self.assertIsNone(fast.break_even_prompt_tokens())
        self.assertEqual(fast.cheaper_mode(4000), "transfer")

    def test_break_even_needs_recompute_rate(self):
        bare = planner(recompute_tokens_per_second=None)
        with self.assertRaises(ValueError):
            bare.break_even_prompt_tokens()
        with self.assertRaises(ValueError):
            bare.cheaper_mode(100)


class EvalTests(unittest.TestCase):
    def test_eval_families(self):
        report = run_kv_transfer_eval(seed=42, per_family=10)
        families = report["families"]
        self.assertEqual(families["balanced_mix"]["chosen_pass"], 1.0)
        self.assertEqual(families["bulk_flood"]["fcfs_pass"], 0.0)
        self.assertEqual(families["bulk_flood"]["chosen_pass"], 1.0)
        self.assertEqual(
            families["deadline_mix"]["deadline_pass"], 1.0)
        self.assertEqual(
            families["deadline_mix"]["smallest_pass"], 0.0)
        self.assertEqual(
            families["link_saturation"]["chosen_pass"], 0.0)
        self.assertLess(
            families["link_saturation"]["smallest_miss"],
            families["link_saturation"]["fcfs_miss"])
        self.assertGreater(
            families["fair_share_harm"]["fair_share_worst_tenant_miss"],
            families["fair_share_harm"]["deadline_worst_tenant_miss"])
        self.assertEqual(families["slow_link"]["fcfs_miss"], 1.0)
        self.assertEqual(families["slow_link"]["chosen_pass"], 0.0)
        self.assertLess(families["slow_link"]["break_even_tokens"], 100)

    def test_eval_report_and_validation(self):
        text = format_report(run_kv_transfer_eval(per_family=2))
        self.assertIn("bulk_flood", text)
        self.assertIn("slow_link", text)
        with self.assertRaises(ValueError):
            run_kv_transfer_eval(per_family=0)


if __name__ == "__main__":
    unittest.main()
