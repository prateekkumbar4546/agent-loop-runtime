import json
import unittest

from agent_loop_runtime import (
    ChunkedPrefillPlanner,
    LatencyContract,
    ServeRequest,
    StepCostModel,
)
from agent_loop_runtime.chunked_prefill_eval import (
    format_report,
    run_chunked_prefill_eval,
)

# Round numbers for hand checking: one prefill token costs 1ms,
# one decoding sequence costs 10ms per step, no overheads unless
# a test states them.
COST = StepCostModel(
    prefill_seconds_per_token=0.001,
    decode_seconds_per_sequence=0.01,
)


def planner(max_running=4, cost=COST):
    return ChunkedPrefillPlanner(cost, max_running)


def by_id(plan):
    return {request.id: request for request in plan.requests}


class TestValidation(unittest.TestCase):
    def test_request_fields(self):
        with self.assertRaises(ValueError):
            ServeRequest("", 0.0, 10, 2)
        with self.assertRaises(ValueError):
            ServeRequest("a", -1.0, 10, 2)
        with self.assertRaises(ValueError):
            ServeRequest("a", 0.0, 0, 2)
        with self.assertRaises(ValueError):
            ServeRequest("a", 0.0, 10, 0)
        with self.assertRaises(ValueError):
            ServeRequest("a", 0.0, True, 2)
        with self.assertRaises(ValueError):
            ServeRequest("a", float("inf"), 10, 2)
        with self.assertRaises(ValueError):
            ServeRequest("a", 0.0, 10, 2, priority=1.5)

    def test_cost_model_fields(self):
        with self.assertRaises(ValueError):
            StepCostModel(0.0, 0.01)
        with self.assertRaises(ValueError):
            StepCostModel(0.001, -0.01)
        with self.assertRaises(ValueError):
            StepCostModel(0.001, 0.01, chunk_overhead_seconds=-1.0)
        with self.assertRaises(ValueError):
            StepCostModel(0.001, float("nan"))

    def test_planner_fields(self):
        with self.assertRaises(ValueError):
            ChunkedPrefillPlanner(COST, 0)
        with self.assertRaises(ValueError):
            ChunkedPrefillPlanner("cheap", 4)

    def test_plan_arguments(self):
        requests = [ServeRequest("a", 0.0, 10, 2)]
        with self.assertRaises(ValueError):
            planner().plan(requests, policy="decode_first")
        with self.assertRaises(ValueError):
            planner().plan(requests, policy="chunked")
        with self.assertRaises(ValueError):
            planner().plan(requests, policy="chunked",
                           token_budget_per_step=0)
        with self.assertRaises(ValueError):
            planner().plan(requests, policy="unchunked",
                           token_budget_per_step=512)
        with self.assertRaises(ValueError):
            planner().plan([])
        with self.assertRaises(ValueError):
            planner().plan(requests + requests)
        with self.assertRaises(ValueError):
            planner().plan(["a"])

    def test_contract_needs_a_bound(self):
        with self.assertRaises(ValueError):
            LatencyContract()
        with self.assertRaises(ValueError):
            LatencyContract(max_inter_token_seconds=0.0)

    def test_budget_choice_arguments(self):
        requests = [ServeRequest("a", 0.0, 10, 2)]
        with self.assertRaises(ValueError):
            planner().choose_token_budget(requests, [])
        with self.assertRaises(ValueError):
            planner().choose_token_budget(requests, [64, 64])
        with self.assertRaises(ValueError):
            planner().choose_token_budget(requests, [0])
        with self.assertRaises(ValueError):
            planner().choose_token_budget(requests, [64],
                                          contract="tight")


class TestStepMath(unittest.TestCase):
    def test_step_seconds(self):
        cost = StepCostModel(0.001, 0.01, step_overhead_seconds=0.005,
                             chunk_overhead_seconds=0.002)
        # 5ms overhead + 100 prefill ms + 30 decode ms + 2 chunk ms.
        self.assertAlmostEqual(cost.step_seconds(100, 3), 0.137)
        # No prefill, no chunk overhead.
        self.assertAlmostEqual(cost.step_seconds(0, 3), 0.035)

    def test_single_request_unchunked(self):
        plan = planner().plan([ServeRequest("a", 2.0, 100, 3)],
                              policy="unchunked")
        request = plan.requests[0]
        # Prefill step 100ms emits token one at 2.1, then two
        # decode steps of 10ms each.
        self.assertAlmostEqual(request.first_token_seconds, 2.1)
        self.assertAlmostEqual(request.time_to_first_token_seconds, 0.1)
        self.assertAlmostEqual(request.completion_seconds, 2.12)
        self.assertAlmostEqual(request.max_inter_token_seconds, 0.01)
        self.assertAlmostEqual(request.mean_inter_token_seconds, 0.01)
        self.assertEqual(request.prefill_chunks, 1)
        self.assertEqual(plan.steps, 3)
        self.assertAlmostEqual(plan.makespan_seconds, 0.12)
        self.assertAlmostEqual(plan.output_tokens_per_second, 25.0)

    def test_single_output_token_finishes_in_prefill(self):
        plan = planner().plan([ServeRequest("a", 0.0, 50, 1)],
                              policy="unchunked")
        request = plan.requests[0]
        self.assertAlmostEqual(request.completion_seconds, 0.05)
        self.assertIsNone(request.max_inter_token_seconds)
        self.assertIsNone(plan.max_inter_token_seconds)
        self.assertEqual(plan.steps, 1)

    def test_chunked_single_request_counts_chunks(self):
        plan = planner().plan([ServeRequest("a", 0.0, 100, 1)],
                              policy="chunked", token_budget_per_step=30)
        # Chunks of 30, 30, 30, 10 with no decode beside them.
        self.assertEqual(plan.requests[0].prefill_chunks, 4)
        self.assertAlmostEqual(
            plan.requests[0].time_to_first_token_seconds, 0.1)
        self.assertEqual(plan.steps, 4)

    def test_chunk_overhead_is_paid_per_chunk(self):
        cost = StepCostModel(0.001, 0.01, chunk_overhead_seconds=0.005)
        plan = planner(cost=cost).plan(
            [ServeRequest("a", 0.0, 100, 1)], policy="chunked",
            token_budget_per_step=30)
        # 100ms of prefill plus four 5ms chunk overheads.
        self.assertAlmostEqual(
            plan.requests[0].time_to_first_token_seconds, 0.12)

    def test_decode_tokens_count_against_budget(self):
        # One sequence decoding, budget 11: each step reserves
        # one token for decode, leaving 10 for the prompt.
        requests = [
            ServeRequest("running", 0.0, 1, 100),
            ServeRequest("waiting", 0.0, 100, 1),
        ]
        plan = planner().plan(requests, policy="chunked",
                              token_budget_per_step=11)
        waiting = by_id(plan)["waiting"]
        self.assertEqual(waiting.prefill_chunks, 10)
        # First step prefills "running" alone (1ms). Then ten
        # steps of 10 prefill ms plus 10 decode ms each.
        self.assertAlmostEqual(waiting.first_token_seconds, 0.201)

    def test_unchunked_stalls_the_stream(self):
        requests = [
            ServeRequest("a-running", 0.0, 1, 100),
            ServeRequest("b-long", 0.0, 500, 1),
        ]
        unchunked = planner().plan(requests, policy="unchunked")
        chunked = planner().plan(requests, policy="chunked",
                                 token_budget_per_step=51)
        # Unchunked, the running sequence waits out a 510ms step.
        self.assertAlmostEqual(
            by_id(unchunked)["a-running"].max_inter_token_seconds, 0.51)
        # Chunked at 51, the worst step is 50 prefill ms plus
        # 10 decode ms, and the long prompt lands later.
        self.assertAlmostEqual(
            by_id(chunked)["a-running"].max_inter_token_seconds, 0.06)
        self.assertGreater(
            by_id(chunked)["b-long"].time_to_first_token_seconds,
            by_id(unchunked)["b-long"].time_to_first_token_seconds)

    def test_short_prompt_chunking_changes_nothing(self):
        requests = [
            ServeRequest(f"r{i}", 0.01 * i, 20, 10) for i in range(4)
        ]
        unchunked = planner().plan(requests, policy="unchunked")
        chunked = planner().plan(requests, policy="chunked",
                                 token_budget_per_step=512)
        self.assertEqual(unchunked.steps, chunked.steps)
        self.assertAlmostEqual(unchunked.makespan_seconds,
                               chunked.makespan_seconds)
        self.assertAlmostEqual(unchunked.max_inter_token_seconds,
                               chunked.max_inter_token_seconds)


class TestAdmissionAndOrder(unittest.TestCase):
    def test_max_running_blocks_admission(self):
        requests = [
            ServeRequest("a", 0.0, 10, 5),
            ServeRequest("b", 0.0, 10, 5),
        ]
        plan = planner(max_running=1).plan(requests, policy="unchunked")
        # "a" prefills in 10ms and decodes four 10ms steps, so
        # "b" cannot start prefill until 50ms and lands at 60ms.
        self.assertAlmostEqual(by_id(plan)["b"].first_token_seconds, 0.06)

    def test_priority_orders_waiting_requests(self):
        requests = [
            ServeRequest("first", 0.0, 10, 50),
            ServeRequest("low", 0.0, 10, 1, priority=0),
            ServeRequest("high", 0.0, 10, 1, priority=5),
        ]
        plan = planner().plan(requests, policy="unchunked")
        self.assertLess(by_id(plan)["high"].first_token_seconds,
                        by_id(plan)["low"].first_token_seconds)

    def test_started_prefill_is_not_preempted(self):
        requests = [
            ServeRequest("slow", 0.0, 100, 1, priority=0),
            ServeRequest("urgent", 0.01, 10, 1, priority=99),
        ]
        plan = planner().plan(requests, policy="chunked",
                              token_budget_per_step=10)
        # "slow" needs ten 10ms chunk steps and keeps the
        # prefill slot through all of them despite the urgent
        # arrival at 10ms.
        self.assertAlmostEqual(by_id(plan)["slow"].first_token_seconds,
                               0.1)
        self.assertAlmostEqual(by_id(plan)["urgent"].first_token_seconds,
                               0.11)

    def test_idle_time_before_arrival(self):
        requests = [
            ServeRequest("a", 0.0, 10, 1),
            ServeRequest("b", 5.0, 10, 1),
        ]
        plan = planner().plan(requests, policy="unchunked")
        self.assertAlmostEqual(plan.idle_seconds, 4.99)
        self.assertAlmostEqual(by_id(plan)["b"].first_token_seconds, 5.01)
        self.assertAlmostEqual(
            by_id(plan)["b"].time_to_first_token_seconds, 0.01)

    def test_starved_steps_are_counted(self):
        # Three decoding sequences against a budget of three:
        # no room for prefill until one of them finishes.
        requests = [
            ServeRequest(f"d{i}", 0.0, 1, 20) for i in range(3)
        ] + [ServeRequest("waiting", 0.0, 10, 1)]
        plan = planner(max_running=8).plan(
            requests, policy="chunked", token_budget_per_step=3)
        self.assertGreater(plan.starved_steps, 0)
        # The waiting request still completes once room opens.
        self.assertIsNotNone(by_id(plan)["waiting"].completion_seconds)

    def test_max_steps_guard(self):
        requests = [ServeRequest("a", 0.0, 100, 100)]
        with self.assertRaises(RuntimeError):
            planner().plan(requests, policy="chunked",
                           token_budget_per_step=1, max_steps=10)

    def test_plan_is_deterministic_and_json_ready(self):
        requests = [
            ServeRequest("b", 0.05, 200, 20),
            ServeRequest("a", 0.0, 50, 30),
        ]
        first = planner().plan(requests, policy="chunked",
                               token_budget_per_step=64)
        second = planner().plan(requests, policy="chunked",
                                token_budget_per_step=64)
        self.assertEqual(first.to_dict(), second.to_dict())
        json.dumps(first.to_dict())
        # Requests come back in arrival order, not input order.
        self.assertEqual([r.id for r in first.requests], ["a", "b"])


class TestContractAndChoice(unittest.TestCase):
    def setUp(self):
        self.requests = [
            ServeRequest(f"decode-{i}", 0.0, 256, 128)
            for i in range(8)
        ] + [
            ServeRequest(f"long-{i}", 0.05 * i, 8192, 64)
            for i in range(4)
        ]
        self.planner = ChunkedPrefillPlanner(
            StepCostModel(0.00002, 0.0005, chunk_overhead_seconds=0.001),
            max_running_sequences=16)
        self.contract = LatencyContract(
            max_time_to_first_token_seconds=1.0,
            max_inter_token_seconds=0.02)

    def test_contract_names_failed_clauses(self):
        plan = self.planner.plan(self.requests, policy="unchunked")
        report = self.contract.check(plan)
        self.assertFalse(report.passed)
        self.assertEqual(report.requests_checked, 12)
        self.assertEqual(report.gap_samples, 12)
        self.assertTrue(any("inter-token gap" in failure
                            for failure in report.failures))

    def test_contract_passes_at_the_middle_budget(self):
        plan = self.planner.plan(self.requests, policy="chunked",
                                 token_budget_per_step=512)
        report = self.contract.check(plan)
        self.assertTrue(report.passed, report.failures)

    def test_throughput_clause(self):
        plan = self.planner.plan(self.requests, policy="chunked",
                                 token_budget_per_step=512)
        contract = LatencyContract(min_output_tokens_per_second=100000.0)
        report = contract.check(plan)
        self.assertFalse(report.passed)
        self.assertTrue(any("throughput" in failure
                            for failure in report.failures))

    def test_gap_clause_skips_single_token_replies(self):
        plan = planner().plan([ServeRequest("a", 0.0, 10, 1)],
                              policy="unchunked")
        report = LatencyContract(
            max_inter_token_seconds=0.001).check(plan)
        self.assertTrue(report.passed)
        self.assertEqual(report.gap_samples, 0)

    def test_choose_token_budget_finds_the_middle(self):
        choice = self.planner.choose_token_budget(
            self.requests, [64, 128, 256, 512, 1024, 2048],
            contract=self.contract)
        self.assertEqual(choice.token_budget_per_step, 512)
        self.assertIsNotNone(choice.plan)
        self.assertEqual(len(choice.scored), 6)
        passed = [budget for budget, _, ok in choice.scored if ok]
        self.assertEqual(passed, [512])

    def test_choose_token_budget_reports_none(self):
        impossible = LatencyContract(
            max_time_to_first_token_seconds=0.01,
            max_inter_token_seconds=0.001)
        choice = self.planner.choose_token_budget(
            self.requests, [64, 512, 2048], contract=impossible)
        self.assertIsNone(choice.token_budget_per_step)
        self.assertIsNone(choice.plan)
        self.assertEqual(len(choice.scored), 3)
        self.assertTrue(all(not ok for _, _, ok in choice.scored))

    def test_choose_without_contract_picks_fastest(self):
        choice = self.planner.choose_token_budget(
            self.requests, [64, 512, 2048])
        self.assertEqual(choice.token_budget_per_step, 2048)


class TestEval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = run_chunked_prefill_eval(seed=42, per_family=10)
        cls.families = cls.report["families"]

    def test_benefit_family(self):
        row = self.families["long_prompt_burst"]
        self.assertLess(row["chunked_max_inter_token_seconds"],
                        row["unchunked_max_inter_token_seconds"] / 5)
        self.assertGreater(row["chunked_max_ttft_seconds"],
                           row["unchunked_max_ttft_seconds"])
        self.assertEqual(row["unchunked_contract_pass_rate"], 0.0)
        self.assertGreaterEqual(row["chunked_contract_pass_rate"], 0.8)

    def test_no_benefit_family_is_identical(self):
        row = self.families["short_prompts"]
        self.assertEqual(row["chunked_max_inter_token_seconds"],
                         row["unchunked_max_inter_token_seconds"])
        self.assertEqual(row["chunked_makespan_seconds"],
                         row["unchunked_makespan_seconds"])
        self.assertEqual(row["chunked_contract_pass_rate"], 1.0)

    def test_harm_family(self):
        row = self.families["tiny_budget"]
        self.assertEqual(row["chunked_contract_pass_rate"], 0.0)
        self.assertGreater(row["chunked_makespan_seconds"],
                           row["unchunked_makespan_seconds"] * 1.2)
        self.assertGreater(row["chunked_max_ttft_seconds"], 1.0)

    def test_starvation_family(self):
        row = self.families["decode_saturated"]
        self.assertGreater(row["chunked_starved_steps"], 50)
        self.assertGreater(row["chunked_max_ttft_seconds"],
                           row["unchunked_max_ttft_seconds"] * 3)
        self.assertEqual(row["chunked_contract_pass_rate"], 0.0)

    def test_budget_choice_family(self):
        row = self.families["budget_choice"]
        self.assertEqual(row["choice_found_rate"], 1.0)
        self.assertEqual(row["chosen_budget_mean"], 512.0)
        self.assertEqual(row["chunked_contract_pass_rate"], 1.0)
        self.assertEqual(row["unchunked_contract_pass_rate"], 0.0)

    def test_report_is_deterministic_and_formats(self):
        again = run_chunked_prefill_eval(seed=42, per_family=10)
        self.assertEqual(self.report, again)
        text = format_report(self.report)
        self.assertIn("long_prompt_burst", text)
        self.assertIn("Nothing ran on a GPU", text)
        json.dumps(self.report)


if __name__ == "__main__":
    unittest.main()
