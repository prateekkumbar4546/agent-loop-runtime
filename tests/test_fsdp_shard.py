import unittest
from dataclasses import replace

from agent_loop_runtime.fsdp_shard import (
    FSDP_FINDING_KINDS,
    FSDP_POLICIES,
    FsdpContract,
    FsdpEventRecord,
    FsdpPlanner,
    FsdpRequest,
    FsdpUnit,
    audit_fsdp_events,
)
from agent_loop_runtime.fsdp_shard_eval import (
    _clean_records,
    run_fsdp_shard_eval,
)

MIB = 1024 * 1024


def make_request(**overrides):
    units = tuple(
        FsdpUnit(f"layer{index}", 8_000_000, 0.004, 0.008,
                 activation_bytes=4 * MIB)
        for index in range(24))
    values = dict(
        units=units,
        world_size=8,
        bandwidth_bytes_per_second=10.0e9,
        latency_seconds=20e-6,
        hybrid_group_size=4,
    )
    values.update(overrides)
    return FsdpRequest(**values)


class ValidationTests(unittest.TestCase):
    def test_unit_validation(self):
        with self.assertRaises(ValueError):
            FsdpUnit("", 10, 0.1, 0.1)
        with self.assertRaises(ValueError):
            FsdpUnit("u", 0, 0.1, 0.1)
        with self.assertRaises(ValueError):
            FsdpUnit("u", 10, -0.1, 0.1)
        with self.assertRaises(ValueError):
            FsdpUnit("u", 10, 0.1, 0.1,
                     param_bytes_per_element=0)
        with self.assertRaises(ValueError):
            FsdpUnit("u", 10, 0.1, 0.1, activation_bytes=-1)
        with self.assertRaises(ValueError):
            FsdpUnit("u", 10, 0.1, 0.1, requires_grad="yes")

    def test_request_validation(self):
        with self.assertRaises(ValueError):
            make_request(units=())
        with self.assertRaises(ValueError):
            make_request(units=(FsdpUnit("a", 10, 0.1, 0.1),
                                FsdpUnit("a", 10, 0.1, 0.1)))
        with self.assertRaises(ValueError):
            make_request(world_size=0)
        with self.assertRaises(ValueError):
            make_request(bandwidth_bytes_per_second=0)
        with self.assertRaises(ValueError):
            make_request(prefetch_depth=-1)
        with self.assertRaises(ValueError):
            make_request(reshard_after_forward="yes")

    def test_hybrid_group_must_divide_world(self):
        with self.assertRaises(ValueError):
            make_request(hybrid_group_size=3)
        with self.assertRaises(ValueError):
            make_request(hybrid_group_size=16)
        request = make_request(hybrid_group_size=None)
        self.assertEqual(request.group_size, 8)
        self.assertEqual(request.replica_groups, 1)

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            FsdpPlanner(make_request()).plan("zero3")
        with self.assertRaises(ValueError):
            FsdpPlanner("not a request")

    def test_event_record_validation(self):
        with self.assertRaises(ValueError):
            FsdpEventRecord(0, "layer0", "broadcast", 0, 0.0, 1)
        with self.assertRaises(ValueError):
            FsdpEventRecord(-1, "layer0", "allreduce", 0, 0.0, 1)
        with self.assertRaises(ValueError):
            FsdpEventRecord(0, "layer0", "allreduce", 0, -1.0, 1)


class MemoryTests(unittest.TestCase):
    def test_persistent_bytes_by_policy(self):
        planner = FsdpPlanner(make_request())
        no_shard = planner.plan("no_shard")
        # 24 units, 8M elements, 2 + 2 + 12 bytes each.
        self.assertEqual(no_shard.persistent_bytes_per_rank,
                         24 * 8_000_000 * 16)
        full = planner.plan("full_shard")
        self.assertEqual(full.persistent_bytes_per_rank,
                         24 * 1_000_000 * 16)
        grad_op = planner.plan("shard_grad_op")
        self.assertEqual(
            grad_op.param_shard_bytes_per_rank,
            24 * 8_000_000 * 2)
        self.assertEqual(
            grad_op.grad_shard_bytes_per_rank,
            24 * 1_000_000 * 2)
        self.assertEqual(
            grad_op.optimizer_shard_bytes_per_rank,
            24 * 1_000_000 * 12)
        hybrid = planner.plan("hybrid_shard")
        self.assertEqual(hybrid.persistent_bytes_per_rank,
                         24 * 2_000_000 * 16)
        self.assertEqual(hybrid.shard_divisor, 4)
        self.assertEqual(hybrid.replica_groups, 2)

    def test_peak_ordering_and_saved_fraction(self):
        planner = FsdpPlanner(make_request())
        peaks = {policy: planner.plan(policy)
                 .peak_bytes_per_rank
                 for policy in FSDP_POLICIES}
        self.assertLess(peaks["full_shard"],
                        peaks["shard_grad_op"])
        self.assertLess(peaks["shard_grad_op"],
                        peaks["hybrid_shard"])
        self.assertLess(peaks["hybrid_shard"],
                        peaks["no_shard"])
        full = planner.plan("full_shard")
        self.assertGreater(full.memory_saved_fraction, 0.8)
        self.assertEqual(
            planner.plan("no_shard").memory_saved_fraction,
            0.0)

    def test_padding_rounds_shard_up(self):
        unit = FsdpUnit("odd", 100, 0.1, 0.1)
        request = FsdpRequest((unit,), world_size=8,
                              bandwidth_bytes_per_second=1e9)
        plan = FsdpPlanner(request).plan("full_shard")
        self.assertEqual(plan.units[0].shard_numel, 13)
        self.assertEqual(plan.units[0].padded_numel, 104)
        self.assertEqual(plan.units[0].padding_numel, 4)
        self.assertEqual(plan.padding_numel, 4)
        self.assertEqual(plan.units[0].gathered_bytes, 208)

    def test_transient_window_follows_prefetch_depth(self):
        gathered = 8_000_000 * 2
        for depth, window in ((0, 1), (1, 2), (3, 4)):
            plan = FsdpPlanner(make_request(
                prefetch_depth=depth)).plan("full_shard")
            self.assertEqual(plan.transient_peak_bytes,
                             window * gathered)

    def test_no_reshard_holds_every_gathered_unit(self):
        request = make_request(reshard_after_forward=False)
        plan = FsdpPlanner(request).plan("full_shard")
        self.assertEqual(plan.transient_peak_bytes,
                         24 * 8_000_000 * 2)
        resharded = FsdpPlanner(make_request()).plan(
            "full_shard")
        self.assertGreater(plan.peak_bytes_per_rank,
                           resharded.peak_bytes_per_rank)
        self.assertLess(plan.step_seconds,
                        resharded.step_seconds)
        self.assertLess(plan.collective_count,
                        resharded.collective_count)

    def test_activation_peak_counts_saved_bytes(self):
        plan = FsdpPlanner(make_request()).plan("no_shard")
        self.assertEqual(plan.activation_peak_bytes, 24 * 4 * MIB)
        self.assertEqual(
            plan.peak_bytes_per_rank,
            plan.persistent_bytes_per_rank
            + plan.activation_peak_bytes)
        heavy = FsdpPlanner(make_request(units=tuple(
            FsdpUnit(f"layer{index}", 8_000_000, 0.004, 0.008,
                     activation_bytes=64 * MIB)
            for index in range(24)))).plan("full_shard")
        # Activations dominate, so sharding saves less.
        self.assertLess(heavy.memory_saved_fraction, 0.6)

    def test_frozen_unit_has_no_grad_or_optimizer(self):
        units = (FsdpUnit("frozen", 8_000_000, 0.004, 0.0,
                          requires_grad=False),
                 FsdpUnit("trainable", 8_000_000, 0.004, 0.008))
        request = FsdpRequest(units, world_size=8,
                              bandwidth_bytes_per_second=10e9)
        plan = FsdpPlanner(request).plan("full_shard")
        self.assertEqual(plan.units[0].grad_shard_bytes, 0)
        self.assertEqual(
            plan.units[0].optimizer_shard_bytes, 0)
        self.assertEqual(plan.units[0].grad_comm_finish_seconds,
                         ())
        # Two gathers per unit plus one reduce-scatter.
        self.assertEqual(plan.collective_count, 5)


class ScheduleTests(unittest.TestCase):
    def test_step_is_compute_plus_exposed(self):
        planner = FsdpPlanner(make_request())
        for policy in FSDP_POLICIES:
            plan = planner.plan(policy)
            self.assertAlmostEqual(
                plan.step_seconds,
                plan.compute_seconds + plan.exposed_seconds,
                places=9)
            self.assertGreaterEqual(plan.overlap_fraction, 0.0)
            self.assertLessEqual(plan.overlap_fraction, 1.0)

    def test_prefetch_hides_gather_until_stream_saturates(self):
        units = tuple(
            FsdpUnit(f"layer{index}", 8_000_000, 0.0005, 0.001)
            for index in range(24))
        base = dict(units=units, world_size=8,
                    bandwidth_bytes_per_second=10e9,
                    latency_seconds=20e-6)
        depth0 = FsdpPlanner(FsdpRequest(
            prefetch_depth=0, **base)).plan("full_shard")
        depth1 = FsdpPlanner(FsdpRequest(
            prefetch_depth=1, **base)).plan("full_shard")
        depth3 = FsdpPlanner(FsdpRequest(
            prefetch_depth=3, **base)).plan("full_shard")
        self.assertLess(depth1.exposed_seconds,
                        depth0.exposed_seconds)
        # Gather time exceeds compute per unit, so deeper
        # prefetch buys no time and only costs memory.
        self.assertAlmostEqual(depth3.step_seconds,
                               depth1.step_seconds, places=9)
        self.assertGreater(depth3.peak_bytes_per_rank,
                           depth1.peak_bytes_per_rank)

    def test_compute_light_full_shard_exposes_more(self):
        units = tuple(
            FsdpUnit(f"layer{index}", 8_000_000, 0.0005, 0.001)
            for index in range(24))
        planner = FsdpPlanner(FsdpRequest(
            units, world_size=8,
            bandwidth_bytes_per_second=10e9,
            latency_seconds=20e-6, hybrid_group_size=4))
        self.assertGreater(
            planner.plan("full_shard").exposed_seconds,
            planner.plan("shard_grad_op").exposed_seconds)
        self.assertGreater(
            planner.plan("full_shard").step_seconds,
            planner.plan("no_shard").step_seconds)

    def test_moved_bytes_by_policy(self):
        planner = FsdpPlanner(make_request())
        # Ring allreduce moves 2 * 7/8 of 16 MB per unit.
        self.assertAlmostEqual(
            planner.plan("no_shard").comm_bytes_per_rank,
            24 * 1.75 * 16_000_000)
        # Reduce-scatter moves 7/8 of the padded gradient.
        self.assertAlmostEqual(
            planner.plan("shard_grad_op").comm_bytes_per_rank,
            24 * 14_000_000)
        # Full shard adds two gathers of 14 MB per unit.
        self.assertAlmostEqual(
            planner.plan("full_shard").comm_bytes_per_rank,
            24 * (14_000_000 + 14_000_000 + 14_000_000))
        self.assertEqual(
            planner.plan("full_shard").collective_count, 72)
        self.assertEqual(
            planner.plan("hybrid_shard").collective_count, 96)

    def test_single_rank_moves_nothing(self):
        request = make_request(world_size=1,
                               hybrid_group_size=1)
        planner = FsdpPlanner(request)
        for policy in FSDP_POLICIES:
            plan = planner.plan(policy)
            self.assertEqual(plan.comm_bytes_per_rank, 0)
            self.assertEqual(plan.exposed_seconds, 0.0)
            self.assertEqual(plan.overlap_fraction, 1.0)

    def test_gather_finishes_before_compute_starts(self):
        plan = FsdpPlanner(make_request()).plan("full_shard")
        for unit in plan.units:
            self.assertLessEqual(
                unit.gather_forward_finish_seconds,
                unit.forward_start_seconds + 1e-9)
            self.assertLessEqual(
                unit.gather_backward_finish_seconds,
                unit.backward_start_seconds + 1e-9)
            for finish in unit.grad_comm_finish_seconds:
                self.assertGreaterEqual(
                    finish, unit.backward_end_seconds - 1e-9)


class ContractTests(unittest.TestCase):
    def test_empty_contract_rejected(self):
        with self.assertRaises(ValueError):
            FsdpContract()
        with self.assertRaises(ValueError):
            FsdpContract(min_overlap_fraction=1.5)
        with self.assertRaises(ValueError):
            FsdpContract(max_peak_bytes_per_rank=-1)

    def test_contract_names_every_broken_bound(self):
        plan = FsdpPlanner(make_request()).plan("no_shard")
        contract = FsdpContract(
            max_peak_bytes_per_rank=1,
            max_exposed_seconds=0.0,
            max_step_seconds=0.0,
            max_comm_bytes_per_rank=1,
            min_overlap_fraction=1.0)
        report = contract.evaluate(plan)
        self.assertFalse(report.passes)
        self.assertEqual(len(report.violations), 5)

    def test_compare_picks_fastest_that_fits(self):
        planner = FsdpPlanner(make_request())
        contract = FsdpContract(
            max_peak_bytes_per_rank=600 * MIB,
            max_exposed_seconds=0.010)
        choice = planner.compare(contract)
        self.assertEqual(choice.chosen, "full_shard")
        loose = FsdpContract(
            max_peak_bytes_per_rank=10 * 1024 * MIB)
        self.assertEqual(planner.compare(loose).chosen,
                         "shard_grad_op")

    def test_compare_returns_none_when_nothing_passes(self):
        planner = FsdpPlanner(make_request())
        contract = FsdpContract(max_peak_bytes_per_rank=1)
        self.assertIsNone(planner.compare(contract).chosen)


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.request = make_request()
        self.plan, self.records = _clean_records(self.request)

    def audit(self, records, policy="full_shard",
              request=None, **kwargs):
        return audit_fsdp_events(
            request or self.request, policy, records, **kwargs)

    def test_clean_records_pass(self):
        audit = self.audit(self.records)
        self.assertEqual(audit.verdict, "pass")
        self.assertEqual(audit.findings, ())
        self.assertEqual(audit.expected_events,
                         len(self.records))
        self.assertEqual(audit.ranks_seen, 8)

    def test_clean_hybrid_records_pass(self):
        _plan, records = _clean_records(
            self.request, "hybrid_shard")
        audit = self.audit(records, policy="hybrid_shard")
        self.assertEqual(audit.verdict, "pass")

    def test_thin_evidence_reads_unknown(self):
        audit = self.audit(
            self.records, min_records=len(self.records) + 1)
        self.assertEqual(audit.verdict, "unknown")

    def test_duplicate_and_missing(self):
        audit = self.audit(self.records + [self.records[0]])
        self.assertIn("duplicate_event", audit.kinds())
        audit = self.audit(self.records[1:])
        self.assertIn("missing_event", audit.kinds())
        self.assertEqual(audit.verdict, "fail")

    def test_late_gather_and_premature_grad_comm(self):
        planned = self.plan.units[5]
        records = [
            replace(r, completed_at_seconds=(
                planned.forward_start_seconds + 0.01))
            if r.rank == 0 and r.unit == "layer5"
            and r.phase == "all_gather_forward" else r
            for r in self.records]
        self.assertIn("late_gather",
                      self.audit(records).kinds())
        records = [
            replace(r, completed_at_seconds=(
                r.completed_at_seconds / 2.0))
            if r.rank == 0 and r.phase == "reduce_scatter"
            and r.unit == "layer0" else r
            for r in self.records]
        self.assertIn("premature_grad_comm",
                      self.audit(records).kinds())

    def test_unexpected_phase_and_unknowns(self):
        per_rank = len(self.records) // 8
        records = self.records + [FsdpEventRecord(
            0, "layer0", "allreduce", per_rank, 1.0, 1)]
        self.assertIn("unexpected_phase",
                      self.audit(records).kinds())
        records = self.records + [FsdpEventRecord(
            99, "layer0", "all_gather_forward", 0, 0.0, 1)]
        self.assertIn("unknown_rank",
                      self.audit(records).kinds())
        records = self.records + [FsdpEventRecord(
            0, "never_declared", "all_gather_forward",
            per_rank, 0.0, 1)]
        self.assertIn("unknown_unit",
                      self.audit(records).kinds())

    def test_wrong_bytes(self):
        records = [replace(self.records[0],
                           bytes=self.records[0].bytes + 1)]
        records += self.records[1:]
        self.assertIn("wrong_bytes", self.audit(records).kinds())

    def test_sequence_and_order_faults(self):
        records = [
            replace(r, sequence=0)
            if r.rank == 1 and r.sequence == 1 else r
            for r in self.records]
        self.assertIn("duplicate_sequence",
                      self.audit(records).kinds())
        per_rank = len(self.records) // 8
        records = [
            replace(r, sequence=999)
            if r.rank == 2 and r.sequence == per_rank - 1
            else r for r in self.records]
        self.assertIn("sequence_gap",
                      self.audit(records).kinds())
        records = []
        for record in self.records:
            if record.rank == 1 and record.sequence == 0:
                records.append(replace(record, sequence=1))
            elif record.rank == 1 and record.sequence == 1:
                records.append(replace(record, sequence=0))
            else:
                records.append(record)
        self.assertIn("order_mismatch",
                      self.audit(records).kinds())

    def test_hybrid_allreduce_before_scatter(self):
        plan, records = _clean_records(
            self.request, "hybrid_shard")
        target = next(r for r in records
                      if r.rank == 0
                      and r.phase == "allreduce")
        planned = next(u for u in plan.units
                       if u.name == target.unit)
        records = [
            replace(r, completed_at_seconds=(
                planned.backward_end_seconds))
            if r is target else r for r in records]
        audit = self.audit(records, policy="hybrid_shard")
        self.assertIn("out_of_order_phase", audit.kinds())
        self.assertNotIn("premature_grad_comm", audit.kinds())

    def test_backward_gather_unexpected_without_reshard(self):
        request = make_request(reshard_after_forward=False)
        _plan, records = _clean_records(request)
        audit = self.audit(records, request=request)
        self.assertEqual(audit.verdict, "pass")
        per_rank = len(records) // 8
        records = records + [FsdpEventRecord(
            0, "layer0", "all_gather_backward",
            per_rank, 1.0, 1)]
        audit = self.audit(records, request=request)
        self.assertIn("unexpected_phase", audit.kinds())

    def test_finding_kinds_cover_module_tuple(self):
        self.assertEqual(len(FSDP_FINDING_KINDS), 12)


class EvalTests(unittest.TestCase):
    def test_seeded_eval_faults_all_named(self):
        report = run_fsdp_shard_eval(seed=42, per_family=3)
        for fault, row in report["faults"].items():
            if fault == "clean":
                self.assertEqual(row["failed_fraction"], 0.0)
            else:
                self.assertEqual(row["failed_fraction"], 1.0)
                self.assertEqual(row["named_fraction"], 1.0)

    def test_seeded_eval_choice_shape(self):
        report = run_fsdp_shard_eval(seed=42, per_family=10)
        families = report["families"]
        self.assertEqual(
            families["uniform_layers"]
            ["chosen_fraction"]["full_shard"], 1.0)
        self.assertEqual(
            families["param_heavy"]
            ["chosen_fraction"]["hybrid_shard"], 1.0)
        self.assertEqual(
            families["many_small_units"]
            ["chosen_fraction"]["shard_grad_op"], 1.0)
        self.assertEqual(
            families["compute_light"]
            ["chosen_none_fraction"], 1.0)
        self.assertEqual(
            families["large_embedding"]
            ["chosen_none_fraction"], 1.0)


if __name__ == "__main__":
    unittest.main()
