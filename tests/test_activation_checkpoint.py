import unittest
from dataclasses import replace

from agent_loop_runtime.activation_checkpoint import (
    ACTIVATION_CHECKPOINT_FINDING_KINDS,
    ACTIVATION_CHECKPOINT_POLICIES,
    ActivationCheckpointContract,
    ActivationCheckpointPlanner,
    ActivationCheckpointRequest,
    CheckpointLayer,
    audit_activation_checkpoint_layers,
)
from agent_loop_runtime.activation_checkpoint_eval import (
    _clean_records,
    _inject,
    run_activation_checkpoint_eval,
)


def make_layer(**overrides):
    values = dict(
        saved_bytes=100,
        boundary_bytes=10,
        forward_flops=100.0,
        selective_drop_bytes=60,
        selective_recompute_flops=10.0,
        stochastic=True,
    )
    values.update(overrides)
    return CheckpointLayer(**values)


def make_request(count=4, **overrides):
    values = dict(
        layers=tuple(make_layer() for _ in range(count)),
        flops_per_second=1000.0,
    )
    values.update(overrides)
    return ActivationCheckpointRequest(**values)


def big_request(count=80, **layer_overrides):
    layer_values = dict(
        saved_bytes=400_000_000,
        boundary_bytes=50_000_000,
        forward_flops=3e13,
        selective_drop_bytes=250_000_000,
        selective_recompute_flops=0.15 * 3e13,
    )
    layer_values.update(layer_overrides)
    return ActivationCheckpointRequest(
        layers=tuple(
            make_layer(**layer_values) for _ in range(count)),
        flops_per_second=5.0e14,
        fixed_bytes=40_000_000_000,
        checkpoint_overhead_seconds=0.002,
        recompute_overhead_seconds=0.001,
    )


class ValidationTests(unittest.TestCase):
    def test_layer_validation(self):
        with self.assertRaises(ValueError):
            make_layer(saved_bytes=0)
        with self.assertRaises(ValueError):
            make_layer(boundary_bytes=-1)
        with self.assertRaises(ValueError):
            make_layer(saved_bytes=True)
        with self.assertRaises(ValueError):
            make_layer(selective_drop_bytes=101)
        with self.assertRaises(ValueError):
            make_layer(selective_recompute_flops=101.0)
        with self.assertRaises(ValueError):
            make_layer(forward_flops=0)
        with self.assertRaises(ValueError):
            make_layer(backward_flops=-1)
        with self.assertRaises(ValueError):
            make_layer(stochastic="yes")

    def test_backward_defaults_to_twice_forward(self):
        self.assertEqual(make_layer().backward_flops, 200.0)
        layer = make_layer(backward_flops=50.0)
        self.assertEqual(layer.backward_flops, 50.0)

    def test_request_validation(self):
        with self.assertRaises(ValueError):
            ActivationCheckpointRequest(
                layers=(), flops_per_second=1000.0)
        with self.assertRaises(ValueError):
            ActivationCheckpointRequest(
                layers=("layer",), flops_per_second=1000.0)
        with self.assertRaises(ValueError):
            make_request(flops_per_second=0)
        with self.assertRaises(ValueError):
            make_request(fixed_bytes=-1)
        with self.assertRaises(ValueError):
            make_request(segment_layers=0)
        with self.assertRaises(ValueError):
            make_request(segment_layers=5)
        with self.assertRaises(ValueError):
            make_request(checkpoint_overhead_seconds=-0.1)

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            ActivationCheckpointPlanner(
                make_request()).plan("offload")

    def test_empty_contract_rejected(self):
        with self.assertRaises(ValueError):
            ActivationCheckpointContract()

    def test_contract_bounds_validated(self):
        with self.assertRaises(ValueError):
            ActivationCheckpointContract(max_peak_bytes=-1)
        with self.assertRaises(ValueError):
            ActivationCheckpointContract(
                max_recompute_fraction=-0.1)
        with self.assertRaises(ValueError):
            ActivationCheckpointContract(
                min_memory_saved_fraction=1.5)
        with self.assertRaises(ValueError):
            ActivationCheckpointContract(
                max_step_seconds=float("inf"))


class PlanTests(unittest.TestCase):
    def test_none_plan(self):
        plan = ActivationCheckpointPlanner(
            make_request()).plan("none")
        self.assertEqual(plan.peak_activation_bytes, 400)
        self.assertEqual(plan.kept_bytes, 400)
        self.assertEqual(plan.boundary_count, 0)
        self.assertEqual(plan.recompute_flops, 0.0)
        self.assertEqual(plan.base_flops, 1200.0)
        self.assertAlmostEqual(plan.step_seconds, 1.2)
        self.assertEqual(plan.memory_saved_fraction, 0.0)

    def test_selective_plan(self):
        plan = ActivationCheckpointPlanner(
            make_request()).plan("selective")
        self.assertEqual(plan.kept_bytes, 160)
        self.assertEqual(plan.rematerialised_peak_bytes, 60)
        self.assertEqual(plan.peak_activation_bytes, 220)
        self.assertEqual(plan.recompute_flops, 40.0)
        self.assertAlmostEqual(
            plan.recompute_fraction, 40.0 / 1200.0)
        self.assertAlmostEqual(plan.memory_saved_fraction, 0.45)

    def test_full_plan(self):
        plan = ActivationCheckpointPlanner(
            make_request()).plan("full")
        self.assertEqual(plan.segment_layers, 1)
        self.assertEqual(plan.boundary_count, 4)
        self.assertEqual(plan.boundary_bytes, 40)
        self.assertEqual(plan.peak_activation_bytes, 140)
        self.assertEqual(plan.recompute_flops, 400.0)
        self.assertAlmostEqual(plan.recompute_fraction, 1 / 3)

    def test_uniform_plan_uses_square_root(self):
        request = make_request()
        self.assertEqual(request.sqrt_segment_layers, 2)
        plan = ActivationCheckpointPlanner(
            request).plan("uniform")
        self.assertEqual(plan.segment_layers, 2)
        self.assertEqual(
            [(s.start_layer, s.end_layer)
             for s in plan.segments],
            [(0, 2), (2, 4)])
        self.assertEqual(plan.peak_activation_bytes, 220)

    def test_uniform_declared_segment_length(self):
        plan = ActivationCheckpointPlanner(
            make_request(segment_layers=4)).plan("uniform")
        self.assertEqual(plan.boundary_count, 1)
        self.assertEqual(plan.peak_activation_bytes, 410)
        self.assertLess(plan.memory_saved_bytes, 0)

    def test_uniform_selective_plan(self):
        plan = ActivationCheckpointPlanner(
            make_request()).plan("uniform_selective")
        self.assertEqual(plan.boundary_bytes, 20)
        self.assertEqual(plan.rematerialised_peak_bytes, 140)
        self.assertEqual(plan.peak_activation_bytes, 160)
        self.assertEqual(plan.recompute_flops, 400.0)

    def test_fixed_bytes_add_to_peak(self):
        plan = ActivationCheckpointPlanner(
            make_request(fixed_bytes=1000)).plan("full")
        self.assertEqual(plan.peak_bytes, 1140)
        self.assertEqual(plan.peak_activation_bytes, 140)

    def test_overheads_price_boundaries(self):
        request = make_request(
            checkpoint_overhead_seconds=0.01,
            recompute_overhead_seconds=0.005)
        planner = ActivationCheckpointPlanner(request)
        full = planner.plan("full")
        uniform = planner.plan("uniform")
        self.assertAlmostEqual(full.overhead_seconds, 0.06)
        self.assertAlmostEqual(uniform.overhead_seconds, 0.03)
        self.assertGreater(
            full.step_seconds, uniform.step_seconds)

    def test_optimal_segment_beats_square_root(self):
        request = big_request()
        planner = ActivationCheckpointPlanner(request)
        self.assertEqual(request.sqrt_segment_layers, 9)
        self.assertEqual(planner.optimal_segment_layers(), 3)
        optimal = planner.plan("uniform_optimal")
        uniform = planner.plan("uniform")
        self.assertLess(
            optimal.peak_activation_bytes,
            uniform.peak_activation_bytes)
        self.assertEqual(
            optimal.peak_activation_bytes, 2_550_000_000)

    def test_optimal_segment_small_stack(self):
        planner = ActivationCheckpointPlanner(make_request())
        self.assertEqual(planner.optimal_segment_layers(), 1)
        plan = planner.plan("uniform_optimal")
        self.assertEqual(plan.peak_activation_bytes, 140)

    def test_expensive_boundaries_save_little_when_full(self):
        planner = ActivationCheckpointPlanner(big_request(
            boundary_bytes=380_000_000,
            selective_drop_bytes=0,
            selective_recompute_flops=0.0))
        full = planner.plan("full")
        uniform = planner.plan("uniform")
        self.assertLess(full.memory_saved_fraction, 0.05)
        self.assertGreater(uniform.memory_saved_fraction, 0.7)

    def test_segment_recompute_flops_sum_to_forward(self):
        planner = ActivationCheckpointPlanner(big_request())
        for policy in ACTIVATION_CHECKPOINT_POLICIES:
            plan = planner.plan(policy)
            if policy in ("full", "uniform",
                          "uniform_optimal",
                          "uniform_selective"):
                self.assertEqual(
                    sum(s.recompute_flops
                        for s in plan.segments),
                    plan.recompute_flops)


class ContractTests(unittest.TestCase):
    def test_contract_names_every_violation(self):
        planner = ActivationCheckpointPlanner(make_request())
        contract = ActivationCheckpointContract(
            max_peak_bytes=100,
            max_step_seconds=1.0,
            max_recompute_fraction=0.1,
            min_memory_saved_fraction=0.9,
            max_boundary_count=2)
        report = planner.check("full", contract)
        self.assertFalse(report.passes)
        self.assertEqual(len(report.violations), 5)

    def test_compare_picks_none_when_it_fits(self):
        planner = ActivationCheckpointPlanner(make_request())
        contract = ActivationCheckpointContract(
            max_peak_bytes=400,
            max_recompute_fraction=0.1)
        choice = planner.compare(contract)
        self.assertEqual(choice.chosen, "none")
        self.assertEqual(len(choice.reports), 6)

    def test_compare_picks_selective_under_recompute_cap(self):
        planner = ActivationCheckpointPlanner(big_request(
            selective_drop_bytes=320_000_000,
            selective_recompute_flops=0.05 * 3e13))
        contract = ActivationCheckpointContract(
            max_peak_bytes=48_000_000_000,
            max_recompute_fraction=0.1)
        self.assertEqual(
            planner.compare(contract).chosen, "selective")

    def test_compare_returns_none_when_nothing_passes(self):
        planner = ActivationCheckpointPlanner(make_request())
        contract = ActivationCheckpointContract(
            max_peak_bytes=10)
        self.assertIsNone(planner.compare(contract).chosen)

    def test_compare_subset_of_policies(self):
        planner = ActivationCheckpointPlanner(make_request())
        contract = ActivationCheckpointContract(
            max_peak_bytes=1000)
        choice = planner.compare(
            contract, policies=("full", "uniform"))
        self.assertEqual(
            [r.plan.policy for r in choice.reports],
            ["full", "uniform"])


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.request = make_request(count=24)
        _, self.records = _clean_records(self.request)

    def audit(self, records, policy="uniform", **kwargs):
        return audit_activation_checkpoint_layers(
            self.request, policy, records, **kwargs)

    def test_clean_records_pass(self):
        audit = self.audit(self.records)
        self.assertEqual(audit.verdict, "pass")
        self.assertEqual(audit.findings, ())
        self.assertEqual(audit.records_checked, 24)

    def test_clean_none_and_selective_pass(self):
        for policy in ("none", "selective", "full",
                       "uniform_optimal",
                       "uniform_selective"):
            _, records = _clean_records(self.request, policy)
            audit = self.audit(records, policy)
            self.assertEqual(audit.verdict, "pass", policy)

    def test_thin_evidence_is_unknown(self):
        _, records = _clean_records(self.request, "none")
        audit = audit_activation_checkpoint_layers(
            self.request, "none", records, min_records=25)
        self.assertEqual(audit.verdict, "unknown")

    def test_each_fault_names_its_kind(self):
        faults = [
            name for name in ACTIVATION_CHECKPOINT_FINDING_KINDS]
        for fault in faults:
            records, policy = _inject(
                fault, self.request, self.records)
            audit = self.audit(records, policy)
            self.assertEqual(audit.verdict, "fail", fault)
            self.assertIn(
                fault,
                [finding.kind for finding in audit.findings],
                fault)

    def test_rng_not_required_when_saving_everything(self):
        _, records = _clean_records(self.request, "none")
        records = tuple(
            replace(record, rng_state_saved=False)
            for record in records)
        self.assertEqual(
            self.audit(records, "none").verdict, "pass")

    def test_missing_layer_also_fails_thin_evidence(self):
        records, _ = _inject(
            "missing_layer", self.request, self.records)
        audit = self.audit(records, min_records=100)
        self.assertEqual(audit.verdict, "fail")

    def test_record_type_checked(self):
        with self.assertRaises(ValueError):
            self.audit(("record",))


class EvalTests(unittest.TestCase):
    def test_eval_families_and_faults(self):
        report = run_activation_checkpoint_eval(
            seed=42, per_family=10)
        families = report["families"]
        self.assertEqual(
            families["memory_bound_large"]["chosen_counts"],
            {"uniform_selective": 10})
        self.assertEqual(
            families["compute_bound_small"]["chosen_counts"],
            {"none": 10})
        self.assertEqual(
            families["selective_attention_heavy"]
            ["chosen_counts"],
            {"selective": 10})
        self.assertEqual(
            families["heterogeneous_layers"]["chosen_counts"],
            {"uniform_optimal": 10})
        self.assertEqual(
            families["boundary_expensive"]["chosen_counts"],
            {"uniform": 10})
        self.assertEqual(report["fault_trials"], 130)
        self.assertEqual(report["fault_detected"], 130)
        self.assertEqual(report["fault_rate"], 1.0)

    def test_eval_is_deterministic(self):
        first = run_activation_checkpoint_eval(
            seed=7, per_family=3)
        second = run_activation_checkpoint_eval(
            seed=7, per_family=3)
        self.assertEqual(first, second)

    def test_eval_rejects_empty_families(self):
        with self.assertRaises(ValueError):
            run_activation_checkpoint_eval(per_family=0)


if __name__ == "__main__":
    unittest.main()
