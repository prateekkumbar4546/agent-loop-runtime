import unittest

from agent_loop_runtime.prefix_reuse import (
    PrefixReuseContract,
    PrefixReusePlan,
    PrefixReusePlanner,
    ReuseRequest,
    ReuseSegment,
)
from agent_loop_runtime.prefix_reuse_eval import (
    format_report,
    run_prefix_reuse_eval,
)


def req(rid, tenant, at, *segments):
    return ReuseRequest(rid, tenant, at, segments)


def planner(capacity=512, ttl=3600.0):
    return PrefixReusePlanner(
        capacity_blocks=capacity, block_tokens=16,
        ttl_seconds=ttl)


class ValidationTests(unittest.TestCase):
    def test_segment_validation(self):
        for kwargs in ({"key": "", "tokens": 16},
                       {"key": "a", "tokens": 0},
                       {"key": "a", "tokens": 16.5},
                       {"key": "a", "tokens": True},
                       {"key": "a", "tokens": 16, "scope": "shared"},
                       {"key": "a", "tokens": 16, "version": -1}):
            with self.assertRaises(ValueError):
                ReuseSegment(**kwargs)

    def test_request_validation(self):
        seg = ReuseSegment("a", 16)
        with self.assertRaises(ValueError):
            ReuseRequest("", "t", 0.0, (seg,))
        with self.assertRaises(ValueError):
            ReuseRequest("r", "", 0.0, (seg,))
        with self.assertRaises(ValueError):
            ReuseRequest("r", "t", -1.0, (seg,))
        with self.assertRaises(ValueError):
            ReuseRequest("r", "t", 0.0, ())
        with self.assertRaises(ValueError):
            ReuseRequest("r", "t", 0.0, ("nope",))

    def test_planner_validation(self):
        with self.assertRaises(ValueError):
            PrefixReusePlanner(capacity_blocks=-1)
        with self.assertRaises(ValueError):
            PrefixReusePlanner(capacity_blocks=1, block_tokens=0)
        with self.assertRaises(ValueError):
            PrefixReusePlanner(capacity_blocks=1, ttl_seconds=0)
        with self.assertRaises(ValueError):
            planner().plan([], policy="whatever")

    def test_duplicate_request_ids_rejected(self):
        seg = ReuseSegment("a", 16)
        with self.assertRaises(ValueError):
            planner().plan([req("r", "t", 0.0, seg),
                            req("r", "t", 1.0, seg)])

    def test_empty_workload_plans_to_zero(self):
        plan = planner().plan([])
        self.assertEqual(plan.prompt_tokens, 0)
        self.assertEqual(plan.reuse_rate, 0.0)
        self.assertEqual(plan.fault_rate, 0.0)


class PolicyFaultTests(unittest.TestCase):
    def setUp(self):
        self.private = [
            req(f"r{i}", f"tenant-{i % 2}", float(i),
                ReuseSegment("system", 256),
                ReuseSegment("account", 256, "private"))
            for i in range(10)]

    def test_naive_serves_private_across_tenants(self):
        plan = planner().plan(self.private, policy="naive")
        self.assertGreater(plan.cross_tenant_blocks, 0)
        self.assertEqual(plan.fault_blocks,
                         plan.cross_tenant_blocks)

    def test_scoped_policies_never_cross_tenants(self):
        for policy in ("tenant", "versioned", "guarded"):
            plan = planner().plan(self.private, policy=policy)
            self.assertEqual(plan.cross_tenant_blocks, 0, policy)
            self.assertEqual(plan.fault_blocks, 0, policy)

    def test_public_sharing_beats_blanket_isolation(self):
        tenant = planner().plan(self.private, policy="tenant")
        versioned = planner().plan(self.private,
                                   policy="versioned")
        self.assertGreater(versioned.reuse_rate,
                           tenant.reuse_rate)

    def test_version_bump_stale_under_naive_and_tenant(self):
        requests = [
            req(f"r{i}", "t", float(i),
                ReuseSegment("policy", 512, "public",
                             1 if i < 5 else 2))
            for i in range(10)]
        for policy in ("naive", "tenant"):
            plan = planner().plan(requests, policy=policy)
            self.assertEqual(plan.stale_blocks, 5 * 32, policy)
        for policy in ("versioned", "guarded"):
            plan = planner().plan(requests, policy=policy)
            self.assertEqual(plan.stale_blocks, 0, policy)
            self.assertEqual(plan.fault_blocks, 0, policy)

    def test_expired_reuse_counted_until_guarded(self):
        requests = [
            req(f"r{i}", "t", 90.0 * i,
                ReuseSegment("system", 512))
            for i in range(5)]
        for policy in ("naive", "tenant", "versioned"):
            plan = planner(ttl=60.0).plan(requests, policy=policy)
            self.assertEqual(plan.expired_blocks, 4 * 32, policy)
            self.assertEqual(plan.reuse_rate, 0.8, policy)
        guarded = planner(ttl=60.0).plan(requests,
                                         policy="guarded")
        self.assertEqual(guarded.fault_blocks, 0)
        self.assertEqual(guarded.reuse_rate, 0.0)
        self.assertGreater(guarded.expirations, 0)

    def test_no_ttl_means_no_expiry_faults(self):
        requests = [
            req(f"r{i}", "t", 10000.0 * i,
                ReuseSegment("system", 512))
            for i in range(3)]
        plan = PrefixReusePlanner(
            capacity_blocks=512, ttl_seconds=None).plan(
                requests, policy="guarded")
        self.assertEqual(plan.fault_blocks, 0)
        self.assertGreater(plan.reuse_rate, 0.6)

    def test_block_can_carry_two_fault_kinds(self):
        requests = [
            req("r0", "a", 0.0,
                ReuseSegment("account", 256, "private", 1)),
            req("r1", "b", 100.0,
                ReuseSegment("account", 256, "private", 2)),
        ]
        plan = planner(ttl=60.0).plan(requests, policy="naive")
        self.assertEqual(plan.cross_tenant_blocks, 16)
        self.assertEqual(plan.stale_blocks, 16)
        self.assertEqual(plan.expired_blocks, 16)
        self.assertEqual(plan.fault_blocks, 16)

    def test_reuse_does_not_refresh_block_age(self):
        requests = [
            req(f"r{i}", "t", 50.0 * i,
                ReuseSegment("system", 256))
            for i in range(4)]
        plan = planner(ttl=60.0).plan(requests, policy="versioned")
        # Written at t=0; the t=50 reuse is fresh, t=100 and
        # t=150 reuse the same written block and are expired.
        self.assertEqual(plan.expired_blocks, 2 * 16)


class CacheMechanicsTests(unittest.TestCase):
    def test_segment_tail_never_reused(self):
        requests = [
            req(f"r{i}", "t", float(i), ReuseSegment("a", 100))
            for i in range(3)]
        plan = planner().plan(requests, policy="guarded")
        # Six whole blocks per request; the 4 token tail computes.
        self.assertEqual(plan.requests[1].reused_tokens, 96)
        self.assertEqual(plan.requests[1].computed_tokens, 4)

    def test_first_miss_ends_contiguous_reuse(self):
        first = req("r0", "t", 0.0, ReuseSegment("a", 256),
                    ReuseSegment("b", 256))
        second = req("r1", "t", 1.0, ReuseSegment("c", 256),
                     ReuseSegment("b", 256))
        plan = planner().plan([first, second], policy="guarded")
        self.assertEqual(plan.requests[1].reused_tokens, 0)

    def test_arrival_order_not_input_order(self):
        late = req("late", "t", 10.0, ReuseSegment("a", 256))
        early = req("early", "t", 0.0, ReuseSegment("a", 256))
        plan = planner().plan([late, early], policy="guarded")
        self.assertEqual(plan.requests[0].request_id, "early")
        self.assertEqual(plan.requests[1].reused_tokens, 256)

    def test_zero_capacity_reuses_nothing(self):
        requests = [
            req(f"r{i}", "t", float(i), ReuseSegment("a", 256))
            for i in range(3)]
        plan = planner(capacity=0).plan(requests, policy="naive")
        self.assertEqual(plan.reuse_rate, 0.0)
        self.assertEqual(plan.evictions, 0)

    def test_evictions_attributed_to_writer_tenant(self):
        requests = [
            req("r0", "victim", 0.0, ReuseSegment("a", 256)),
            req("r1", "flooder", 1.0, ReuseSegment("b", 256)),
            req("r2", "flooder", 2.0, ReuseSegment("c", 256)),
        ]
        plan = planner(capacity=16).plan(requests,
                                         policy="guarded")
        self.assertGreater(plan.evictions, 0)
        self.assertEqual(
            sum(plan.evictions_by_tenant.values()),
            plan.evictions)
        self.assertGreater(
            plan.evictions_by_tenant.get("victim", 0), 0)

    def test_reused_tokens_by_tenant_sums_to_total(self):
        requests = [
            req(f"r{i}", f"t{i % 3}", float(i),
                ReuseSegment("system", 256))
            for i in range(9)]
        plan = planner().plan(requests, policy="guarded")
        self.assertEqual(
            sum(plan.reused_tokens_by_tenant.values()),
            plan.reused_tokens)

    def test_to_dict_round_trips_counts(self):
        plan = planner().plan(
            [req("r", "t", 0.0, ReuseSegment("a", 256))])
        data = plan.to_dict()
        self.assertEqual(data["policy"], "guarded")
        self.assertEqual(data["prompt_tokens"], 256)
        self.assertEqual(len(data["requests"]), 1)


class ContractTests(unittest.TestCase):
    def test_empty_contract_rejected(self):
        with self.assertRaises(ValueError):
            PrefixReuseContract()

    def test_contract_bounds_validated(self):
        with self.assertRaises(ValueError):
            PrefixReuseContract(max_fault_blocks=-1)
        with self.assertRaises(ValueError):
            PrefixReuseContract(min_reuse_rate=1.5)
        with self.assertRaises(ValueError):
            PrefixReuseContract(max_evictions_per_block=-0.1)

    def test_contract_names_every_broken_bound(self):
        plan = PrefixReusePlan(
            policy="naive", requests=(), prompt_tokens=1600,
            reused_tokens=160, computed_tokens=1440,
            requested_blocks=100, reused_blocks=10,
            fault_blocks=10, cross_tenant_blocks=10,
            stale_blocks=0, expired_blocks=0, evictions=50,
            expirations=0)
        report = PrefixReuseContract(
            max_fault_blocks=0, min_reuse_rate=0.99,
            max_evictions_per_block=0.0).check(plan)
        self.assertFalse(report.passed)
        self.assertEqual(len(report.violations), 3)

    def test_choose_policy_picks_safe_highest_reuse(self):
        requests = [
            req(f"r{i}", f"t{i % 8}", float(i),
                ReuseSegment("system", 512),
                ReuseSegment("account", 256, "private"))
            for i in range(64)]
        choice = planner().choose_policy(
            requests,
            contract=PrefixReuseContract(
                max_fault_blocks=0, min_reuse_rate=0.4))
        self.assertIn(choice.policy, ("versioned", "guarded"))
        self.assertFalse(choice.reports["naive"].passed)

    def test_choose_policy_returns_none_when_none_pass(self):
        requests = [
            req(f"r{i}", "t", 90.0 * i,
                ReuseSegment("system", 512))
            for i in range(5)]
        choice = planner(ttl=60.0).choose_policy(
            requests,
            contract=PrefixReuseContract(
                max_fault_blocks=0, min_reuse_rate=0.4))
        self.assertIsNone(choice.policy)
        self.assertEqual(len(choice.plans), 4)

    def test_choose_policy_rejects_bad_candidates(self):
        with self.assertRaises(ValueError):
            planner().choose_policy([], policies=())
        with self.assertRaises(ValueError):
            planner().choose_policy(
                [], policies=("naive", "naive"))


class EvalTests(unittest.TestCase):
    def test_eval_faults_isolated_per_family(self):
        report = run_prefix_reuse_eval(seed=42, per_family=3)
        families = report["families"]
        self.assertEqual(
            families["shared_public"]["guarded_fault_blocks"], 0.0)
        self.assertGreater(
            families["private_collision"]["naive_fault_blocks"], 0)
        self.assertEqual(
            families["private_collision"]["guarded_fault_blocks"],
            0.0)
        self.assertGreater(
            families["version_bump"]["tenant_fault_blocks"], 0)
        self.assertEqual(
            families["ttl_expiry"]["guarded_reuse_rate"], 0.0)
        self.assertEqual(
            families["capacity_pressure"]["chosen_pass"], 0.0)

    def test_eval_report_formats(self):
        text = format_report(run_prefix_reuse_eval(per_family=1))
        self.assertIn("private_collision", text)
        with self.assertRaises(ValueError):
            run_prefix_reuse_eval(per_family=0)


if __name__ == "__main__":
    unittest.main()
