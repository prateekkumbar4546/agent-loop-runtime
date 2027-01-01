import unittest
from dataclasses import replace

from agent_loop_runtime.ddp_buckets import (
    DDP_BUCKET_POLICIES,
    DDP_FINDING_KINDS,
    BucketLaunchRecord,
    DdpBucketContract,
    DdpBucketPlanner,
    DdpBucketRequest,
    DdpParameter,
    audit_bucket_launches,
)
from agent_loop_runtime.ddp_buckets_eval import (
    FAULTS,
    format_report,
    run_ddp_buckets_eval,
)

MIB = 1024 * 1024


def request(parameters=None, **overrides):
    if parameters is None:
        parameters = tuple(
            DdpParameter(
                name=f"layer{index}",
                size_bytes=4 * MIB,
                ready_times=(0.04 * (4 - index),) * 2)
            for index in range(4))
    values = dict(
        parameters=parameters,
        world_size=2,
        bucket_cap_bytes=8 * MIB,
        bandwidth_bytes_per_second=1.0e9,
        latency_seconds=10e-6,
    )
    values.update(overrides)
    return DdpBucketRequest(**values)


def clean_records(req, policy="ready_order"):
    plan = DdpBucketPlanner(req).plan(policy)
    order = sorted(
        range(plan.bucket_count),
        key=lambda i: (
            plan.collective_ready_times[i]
            if plan.collective_ready_times[i] is not None
            else float("inf"), i))
    sequence = {bucket: position
                for position, bucket in enumerate(order)}
    records = []
    for bucket in range(plan.bucket_count):
        for rank in range(req.world_size):
            ready = plan.per_rank_ready_times[bucket][rank]
            if ready is None:
                continue
            records.append(BucketLaunchRecord(
                rank=rank, bucket=bucket,
                sequence=sequence[bucket],
                launched_at_seconds=ready,
                bytes=plan.bucket_bytes[bucket]))
    return plan, records


class ValidationTests(unittest.TestCase):
    def test_parameter_validation(self):
        with self.assertRaises(ValueError):
            DdpParameter("", MIB, (0.1,))
        with self.assertRaises(ValueError):
            DdpParameter("a", 0, (0.1,))
        with self.assertRaises(ValueError):
            DdpParameter("a", MIB, ())
        with self.assertRaises(ValueError):
            DdpParameter("a", MIB, (-0.1,))
        with self.assertRaises(ValueError):
            DdpParameter("a", MIB, (0.1,), dtype="")

    def test_request_validation(self):
        with self.assertRaises(ValueError):
            request(parameters=())
        with self.assertRaises(ValueError):
            request(parameters=(
                DdpParameter("a", MIB, (0.1, 0.1)),
                DdpParameter("a", MIB, (0.1, 0.1))))
        with self.assertRaises(ValueError):
            request(parameters=(
                DdpParameter("a", MIB, (0.1,)),))
        with self.assertRaises(ValueError):
            request(parameters=(
                DdpParameter("a", MIB, (0.1, 0.1),
                             requires_grad=False),))
        with self.assertRaises(ValueError):
            request(bucket_cap_bytes=0)
        with self.assertRaises(ValueError):
            request(bandwidth_bytes_per_second=0.0)
        with self.assertRaises(ValueError):
            request(latency_seconds=-1.0)
        with self.assertRaises(ValueError):
            request(find_unused_parameters="yes")

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            DdpBucketPlanner(request()).plan("nope")

    def test_empty_contract_rejected(self):
        with self.assertRaises(ValueError):
            DdpBucketContract()

    def test_record_validation(self):
        with self.assertRaises(ValueError):
            BucketLaunchRecord(-1, 0, 0, 0.0, 1)
        with self.assertRaises(ValueError):
            BucketLaunchRecord(0, 0, 0, -0.1, 1)


class PlannerTests(unittest.TestCase):
    def test_reverse_registration_order(self):
        plan = DdpBucketPlanner(request()).plan(
            "reverse_registration")
        self.assertEqual(
            plan.buckets,
            (("layer3", "layer2"), ("layer1", "layer0")))

    def test_ready_order_groups_early_gradients(self):
        parameters = (
            DdpParameter("late_small", 2 * MIB, (0.19, 0.19)),
            DdpParameter("early_big", 6 * MIB, (0.02, 0.02)),
            DdpParameter("late_small_2", 2 * MIB,
                         (0.19, 0.19)),
            DdpParameter("early_big_2", 6 * MIB,
                         (0.03, 0.03)),
        )
        planner = DdpBucketPlanner(request(parameters))
        reverse = planner.plan("reverse_registration")
        ready = planner.plan("ready_order")
        self.assertLess(ready.exposed_seconds,
                        reverse.exposed_seconds)
        self.assertEqual(ready.collective_ready_times[0],
                         0.02)

    def test_cap_and_oversize_parameter(self):
        parameters = (
            DdpParameter("huge", 64 * MIB, (0.1, 0.1)),
            DdpParameter("small", MIB, (0.1, 0.1)),
        )
        plan = DdpBucketPlanner(request(parameters)).plan(
            "reverse_registration")
        self.assertEqual(plan.buckets,
                         (("small",), ("huge",)))
        self.assertEqual(plan.bucket_bytes,
                         (MIB, 64 * MIB))

    def test_buckets_never_mix_dtypes(self):
        parameters = (
            DdpParameter("a", MIB, (0.1, 0.1),
                         dtype="float32"),
            DdpParameter("b", MIB, (0.1, 0.1),
                         dtype="float16"),
            DdpParameter("c", MIB, (0.1, 0.1),
                         dtype="float32"),
        )
        plan = DdpBucketPlanner(request(parameters)).plan(
            "single_bucket")
        self.assertEqual(plan.bucket_count, 3)
        self.assertEqual(
            plan.bucket_dtypes,
            ("float32", "float16", "float32"))

    def test_frozen_parameters_excluded(self):
        parameters = (
            DdpParameter("frozen", MIB, (None, None),
                         requires_grad=False),
            DdpParameter("live", MIB, (0.1, 0.1)),
        )
        plan = DdpBucketPlanner(request(parameters)).plan(
            "ready_order")
        self.assertEqual(plan.buckets, (("live",),))
        self.assertEqual(plan.unused_parameters, ())
        self.assertEqual(plan.blocked_buckets, ())

    def test_per_parameter_and_single_bucket(self):
        planner = DdpBucketPlanner(request())
        self.assertEqual(
            planner.plan("per_parameter").bucket_count, 4)
        single = planner.plan("single_bucket")
        self.assertEqual(single.bucket_count, 1)
        self.assertEqual(single.collective_ready_times,
                         (0.16,))

    def test_collective_ready_is_slowest_rank(self):
        parameters = (
            DdpParameter("a", MIB, (0.05, 0.12)),
            DdpParameter("b", MIB, (0.09, 0.03)),
        )
        plan = DdpBucketPlanner(request(parameters)).plan(
            "single_bucket")
        self.assertEqual(plan.per_rank_ready_times,
                         ((0.09, 0.12),))
        self.assertEqual(plan.collective_ready_times,
                         (0.12,))

    def test_ring_comm_term_and_latency(self):
        plan = DdpBucketPlanner(request()).plan(
            "single_bucket")
        # World 2 ring factor is 1.0.
        expected = 10e-6 + 16 * MIB / 1.0e9
        self.assertAlmostEqual(plan.comm_seconds[0],
                               expected)

    def test_world_one_has_no_comm(self):
        parameters = (DdpParameter("a", MIB, (0.1,)),)
        plan = DdpBucketPlanner(request(
            parameters, world_size=1)).plan("ready_order")
        self.assertEqual(plan.total_comm_seconds, 0.0)
        self.assertEqual(plan.exposed_seconds, 0.0)
        self.assertEqual(plan.overlap_fraction, 1.0)

    def test_unused_blocks_bucket_without_detection(self):
        parameters = (
            DdpParameter("branch", MIB, (0.05, None)),
            DdpParameter("main", MIB, (0.10, 0.10)),
        )
        plan = DdpBucketPlanner(request(parameters)).plan(
            "per_parameter")
        self.assertEqual(plan.unused_parameters, ("branch",))
        self.assertEqual(plan.unused_rank_slots, 1)
        self.assertEqual(len(plan.blocked_buckets), 1)
        self.assertIsNone(plan.exposed_seconds)
        self.assertIsNone(plan.finish_seconds)

    def test_unused_marked_ready_with_detection(self):
        parameters = (
            DdpParameter("branch", MIB, (0.05, None)),
            DdpParameter("main", MIB, (0.10, 0.10)),
        )
        plan = DdpBucketPlanner(request(
            parameters,
            find_unused_parameters=True)).plan(
            "per_parameter")
        self.assertEqual(plan.blocked_buckets, ())
        # Default marking time is the end of backward.
        branch = plan.buckets.index(("branch",))
        self.assertEqual(
            plan.per_rank_ready_times[branch], (0.05, 0.10))

    def test_declared_unused_ready_time(self):
        parameters = (
            DdpParameter("branch", MIB, (0.05, None)),
            DdpParameter("main", MIB, (0.10, 0.10)),
        )
        plan = DdpBucketPlanner(request(
            parameters, find_unused_parameters=True,
            unused_ready_seconds=0.07)).plan("per_parameter")
        branch = plan.buckets.index(("branch",))
        self.assertEqual(
            plan.per_rank_ready_times[branch][1], 0.07)

    def test_exposed_and_overlap_accounting(self):
        plan = DdpBucketPlanner(request()).plan(
            "single_bucket")
        self.assertAlmostEqual(
            plan.exposed_seconds, plan.total_comm_seconds)
        self.assertAlmostEqual(plan.overlap_seconds, 0.0)
        ready = DdpBucketPlanner(request()).plan(
            "ready_order")
        self.assertLess(ready.exposed_seconds,
                        ready.total_comm_seconds)
        self.assertGreater(ready.overlap_fraction, 0.49)

    def test_total_bytes_preserved(self):
        planner = DdpBucketPlanner(request())
        for policy in DDP_BUCKET_POLICIES:
            plan = planner.plan(policy)
            self.assertEqual(plan.total_bytes, 16 * MIB)
            self.assertEqual(sum(plan.bucket_bytes),
                             16 * MIB)


class ContractTests(unittest.TestCase):
    def test_bounds_named(self):
        plan = DdpBucketPlanner(request()).plan(
            "single_bucket")
        report = DdpBucketContract(
            max_exposed_seconds=0.001,
            max_bucket_count=0).evaluate(plan)
        self.assertFalse(report.passes)
        self.assertEqual(len(report.violations), 2)

    def test_blocked_plan_fails_exposed_bound(self):
        parameters = (
            DdpParameter("branch", MIB, (0.05, None)),)
        plan = DdpBucketPlanner(request(parameters)).plan(
            "ready_order")
        report = DdpBucketContract(
            max_exposed_seconds=1.0,
            max_blocked_buckets=0).evaluate(plan)
        self.assertFalse(report.passes)
        self.assertTrue(any("blocked" in v
                            for v in report.violations))

    def test_compare_picks_lowest_exposed_passing(self):
        choice = DdpBucketPlanner(request()).compare(
            DdpBucketContract(max_exposed_seconds=0.010,
                              max_blocked_buckets=0,
                              max_bucket_count=3))
        self.assertIn(choice.chosen,
                      ("reverse_registration", "ready_order"))

    def test_compare_returns_none_when_nothing_passes(self):
        choice = DdpBucketPlanner(request()).compare(
            DdpBucketContract(max_exposed_seconds=0.0))
        self.assertIsNone(choice.chosen)


class AuditTests(unittest.TestCase):
    def test_clean_records_pass(self):
        req = request()
        _, records = clean_records(req)
        audit = audit_bucket_launches(
            req, "ready_order", records)
        self.assertEqual(audit.verdict, "pass")
        self.assertEqual(audit.findings, ())
        self.assertEqual(audit.expected_launches,
                         len(records))

    def test_thin_evidence_is_unknown(self):
        req = request()
        _, records = clean_records(req)
        audit = audit_bucket_launches(
            req, "ready_order", records, min_records=999)
        # Missing nothing, but below the stated minimum.
        self.assertEqual(audit.verdict, "unknown")

    def test_missing_and_duplicate_launch(self):
        req = request()
        _, records = clean_records(req)
        audit = audit_bucket_launches(
            req, "ready_order", records[1:] + [records[1]])
        self.assertEqual(audit.verdict, "fail")
        self.assertIn("missing_launch", audit.kinds())
        self.assertIn("duplicate_launch", audit.kinds())

    def test_premature_launch(self):
        req = request()
        _, records = clean_records(req)
        target = max(records,
                     key=lambda r: r.launched_at_seconds)
        broken = [replace(target, launched_at_seconds=0.0)
                  if r is target else r for r in records]
        audit = audit_bucket_launches(
            req, "ready_order", broken)
        self.assertIn("premature_launch", audit.kinds())

    def test_wrong_bytes_unknown_rank_and_bucket(self):
        req = request()
        plan, records = clean_records(req)
        broken = list(records)
        broken[0] = replace(broken[0],
                            bytes=broken[0].bytes + 1)
        broken.append(BucketLaunchRecord(
            99, 0, 0, 0.0, plan.bucket_bytes[0]))
        broken.append(BucketLaunchRecord(
            0, 999, 99, 0.0, 1))
        audit = audit_bucket_launches(
            req, "ready_order", broken)
        for kind in ("wrong_bytes", "unknown_rank",
                     "unknown_bucket"):
            self.assertIn(kind, audit.kinds())

    def test_order_mismatch_across_ranks(self):
        req = request()
        _, records = clean_records(req)
        broken = []
        for record in records:
            if record.rank == 1:
                record = replace(
                    record,
                    sequence=1 - record.sequence)
            broken.append(record)
        audit = audit_bucket_launches(
            req, "ready_order", broken)
        self.assertIn("order_mismatch", audit.kinds())

    def test_duplicate_sequence_and_gap(self):
        req = request()
        _, records = clean_records(req)
        broken = [replace(r, sequence=0)
                  if r.rank == 1 and r.sequence == 1 else r
                  for r in records]
        audit = audit_bucket_launches(
            req, "ready_order", broken)
        self.assertIn("duplicate_sequence", audit.kinds())
        broken = [replace(r, sequence=99)
                  if r.rank == 1 and r.sequence == 1 else r
                  for r in records]
        audit = audit_bucket_launches(
            req, "ready_order", broken)
        self.assertIn("sequence_gap", audit.kinds())

    def test_launched_blocked_bucket(self):
        parameters = (
            DdpParameter("branch", MIB, (0.05, None)),
            DdpParameter("main", MIB, (0.10, 0.10)),
        )
        req = request(parameters)
        plan, records = clean_records(req, "per_parameter")
        blocked = plan.blocked_buckets[0]
        records.append(BucketLaunchRecord(
            rank=1, bucket=blocked,
            sequence=plan.bucket_count,
            launched_at_seconds=0.10,
            bytes=plan.bucket_bytes[blocked]))
        audit = audit_bucket_launches(
            req, "per_parameter", records)
        self.assertIn("launched_blocked_bucket",
                      audit.kinds())

    def test_blocked_bucket_not_expected_to_launch(self):
        parameters = (
            DdpParameter("branch", MIB, (0.05, None)),
            DdpParameter("main", MIB, (0.10, 0.10)),
        )
        req = request(parameters)
        _, records = clean_records(req, "per_parameter")
        audit = audit_bucket_launches(
            req, "per_parameter", records)
        self.assertEqual(audit.verdict, "pass")

    def test_finding_kinds_are_declared(self):
        self.assertEqual(len(DDP_FINDING_KINDS), 10)


class EvalTests(unittest.TestCase):
    def test_seeded_eval_faults_and_clean(self):
        report = run_ddp_buckets_eval(seed=42, per_family=5)
        self.assertEqual(
            report["faults"]["clean"]["failed_fraction"],
            0.0)
        for fault in FAULTS:
            if fault == "clean":
                continue
            self.assertEqual(
                report["faults"][fault]["failed_fraction"],
                1.0, fault)
            self.assertEqual(
                report["faults"][fault]["named_fraction"],
                1.0, fault)

    def test_seeded_eval_skewed_ready_wins(self):
        report = run_ddp_buckets_eval(seed=42, per_family=10)
        skewed = report["families"]["skewed_ready"]
        exposed = skewed["mean_exposed_seconds"]
        self.assertLess(exposed["ready_order"],
                        exposed["reverse_registration"] / 2)
        uniform = report["families"]["uniform_layers"]
        self.assertAlmostEqual(
            uniform["mean_exposed_seconds"]["ready_order"],
            uniform["mean_exposed_seconds"]
            ["reverse_registration"],
            places=3)

    def test_format_report(self):
        text = format_report(
            run_ddp_buckets_eval(seed=1, per_family=2))
        self.assertIn("skewed_ready", text)
        self.assertIn("premature_launch", text)


if __name__ == "__main__":
    unittest.main()
