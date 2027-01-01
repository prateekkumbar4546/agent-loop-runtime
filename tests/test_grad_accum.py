import unittest

from agent_loop_runtime.grad_accum import (
    GRAD_ACCUM_POLICIES,
    DeclaredStep,
    GradAccumContract,
    GradAccumPlanner,
    GradAccumRequest,
    GradStepRecord,
    LossScalerConfig,
    Microbatch,
    audit_grad_steps,
    simulate_scaler,
)
from agent_loop_runtime.grad_accum_eval import (
    FAULTS,
    run_grad_accum_eval,
)


def request(tokens=(4096, 4096, 4096, 512), **kwargs):
    microbatches = tuple(
        Microbatch(tokens=t, samples=max(1, t // 256),
                   mean_loss=1.0 + 1024.0 / t,
                   grad_norm=1.0)
        for t in tokens)
    return GradAccumRequest(
        microbatches=microbatches, nominal_tokens=4096,
        **kwargs)


SCALER = LossScalerConfig(
    initial_scale=1024.0, growth_interval=3,
    min_scale=1.0, max_scale=8192.0)


def clean_case():
    declared = tuple(
        DeclaredStep(4, 12800, step == 2)
        for step in range(6))
    states = simulate_scaler(
        SCALER, tuple(s.overflow for s in declared))
    records = [
        GradStepRecord(
            s.step, 4, 12800, s.overflow, s.applied,
            s.scale_before, s.scale_after, 1.0)
        for s in states]
    return declared, records


class WeightingTest(unittest.TestCase):
    def test_policies_listed(self):
        self.assertEqual(len(GRAD_ACCUM_POLICIES), 4)

    def test_token_weighted_has_no_distortion(self):
        plan = GradAccumPlanner(request()).plan(
            "token_weighted")
        self.assertAlmostEqual(
            plan.token_weight_distortion, 1.0)
        self.assertAlmostEqual(plan.loss_bias, 0.0)
        self.assertAlmostEqual(plan.total_weight, 1.0)

    def test_equal_microbatch_distorts_short_tail(self):
        plan = GradAccumPlanner(request()).plan(
            "equal_microbatch")
        self.assertAlmostEqual(
            plan.token_weight_distortion, 8.0)
        self.assertGreater(plan.loss_bias, 0.0)

    def test_uniform_tokens_all_policies_agree(self):
        planner = GradAccumPlanner(
            request(tokens=(4096, 4096, 4096, 4096)))
        for policy in GRAD_ACCUM_POLICIES:
            plan = planner.plan(policy)
            self.assertAlmostEqual(
                plan.token_weight_distortion, 1.0)
            self.assertAlmostEqual(plan.total_weight, 1.0)

    def test_nominal_token_total_weight_drifts(self):
        plan = GradAccumPlanner(request()).plan(
            "nominal_token")
        self.assertAlmostEqual(
            plan.total_weight, 12800 / (4 * 4096))
        self.assertAlmostEqual(
            plan.token_weight_distortion, 1.0)
        self.assertGreater(
            plan.total_weight_deviation, 0.2)

    def test_sample_weighted_weights(self):
        plan = GradAccumPlanner(request()).plan(
            "sample_weighted")
        self.assertAlmostEqual(sum(plan.weights), 1.0)
        self.assertAlmostEqual(plan.weights[-1], 2 / 50)

    def test_weighted_loss_matches_hand_math(self):
        req = GradAccumRequest(
            microbatches=(
                Microbatch(100, 1, 2.0),
                Microbatch(300, 1, 1.0)),
            nominal_tokens=200)
        plan = GradAccumPlanner(req).plan("token_weighted")
        self.assertAlmostEqual(plan.weighted_loss, 1.25)
        equal = GradAccumPlanner(req).plan(
            "equal_microbatch")
        self.assertAlmostEqual(equal.weighted_loss, 1.5)
        self.assertAlmostEqual(equal.loss_bias, 0.25)

    def test_grad_norm_bound(self):
        plan = GradAccumPlanner(request()).plan(
            "token_weighted")
        self.assertAlmostEqual(
            plan.grad_norm_upper_bound, 1.0)

    def test_grad_norm_bound_absent_without_norms(self):
        req = GradAccumRequest(
            microbatches=(Microbatch(100, 1, 2.0),),
            nominal_tokens=100)
        plan = GradAccumPlanner(req).plan("token_weighted")
        self.assertIsNone(plan.grad_norm_upper_bound)

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            GradAccumPlanner(request()).plan("nope")

    def test_empty_microbatches_rejected(self):
        with self.assertRaises(ValueError):
            GradAccumRequest(
                microbatches=(), nominal_tokens=1)

    def test_zero_tokens_rejected(self):
        with self.assertRaises(ValueError):
            Microbatch(0, 1, 1.0)

    def test_negative_loss_rejected(self):
        with self.assertRaises(ValueError):
            Microbatch(10, 1, -1.0)

    def test_bool_tokens_rejected(self):
        with self.assertRaises(ValueError):
            Microbatch(True, 1, 1.0)


class ScalerTest(unittest.TestCase):
    def test_overflow_skips_and_backs_off(self):
        steps = simulate_scaler(SCALER, (False, True))
        self.assertTrue(steps[0].applied)
        self.assertFalse(steps[1].applied)
        self.assertEqual(steps[1].scale_after, 512.0)

    def test_growth_after_clean_run(self):
        steps = simulate_scaler(
            SCALER, (False, False, False))
        self.assertEqual(steps[-1].scale_after, 2048.0)

    def test_overflow_resets_growth_tracker(self):
        steps = simulate_scaler(
            SCALER, (False, False, True, False, False))
        self.assertEqual(steps[-1].scale_after, 512.0)

    def test_scale_floor(self):
        config = LossScalerConfig(
            initial_scale=2.0, min_scale=1.0)
        steps = simulate_scaler(config, (True, True, True))
        self.assertEqual(steps[-1].scale_after, 1.0)

    def test_scale_ceiling(self):
        steps = simulate_scaler(SCALER, (False,) * 30)
        self.assertEqual(steps[-1].scale_after, 8192.0)

    def test_bad_backoff_rejected(self):
        with self.assertRaises(ValueError):
            LossScalerConfig(backoff_factor=1.0)

    def test_initial_scale_out_of_bounds_rejected(self):
        with self.assertRaises(ValueError):
            LossScalerConfig(
                initial_scale=10.0, min_scale=100.0)

    def test_plan_scaler_summary(self):
        req = request(scaler=SCALER,
                      overflow_flags=(False, True, False))
        plan = GradAccumPlanner(req).plan("token_weighted")
        self.assertEqual(plan.applied_steps, 2)
        self.assertEqual(plan.skipped_steps, 1)
        self.assertAlmostEqual(
            plan.skipped_fraction, 1 / 3)


class ContractTest(unittest.TestCase):
    def test_empty_contract_rejected(self):
        with self.assertRaises(ValueError):
            GradAccumContract()

    def test_violations_named(self):
        contract = GradAccumContract(
            max_token_weight_distortion=2.0)
        report = contract.evaluate(
            GradAccumPlanner(request()).plan(
                "equal_microbatch"))
        self.assertFalse(report.passes)
        self.assertIn("token_weight_distortion",
                      report.violations[0])

    def test_choice_picks_token_weighted(self):
        contract = GradAccumContract(
            max_token_weight_distortion=1.25,
            max_total_weight_deviation=0.05)
        choice = GradAccumPlanner(request()).compare(
            contract)
        self.assertEqual(choice.chosen, "token_weighted")

    def test_choice_none_when_nothing_passes(self):
        contract = GradAccumContract(max_loss_bias=0.0,
                                     max_skipped_fraction=0.0)
        req = request(scaler=SCALER,
                      overflow_flags=(True,))
        choice = GradAccumPlanner(req).compare(contract)
        self.assertIsNone(choice.chosen)


class AuditTest(unittest.TestCase):
    def test_clean_records_pass(self):
        declared, records = clean_case()
        audit = audit_grad_steps(SCALER, declared, records)
        self.assertEqual(audit.verdict, "pass")
        self.assertEqual(audit.applied_steps, 5)
        self.assertEqual(audit.skipped_steps, 1)

    def test_thin_evidence_unknown(self):
        declared, records = clean_case()
        audit = audit_grad_steps(
            SCALER, declared[:0], [], min_records=1)
        self.assertEqual(audit.verdict, "unknown")

    def test_applied_on_overflow(self):
        declared, records = clean_case()
        r = records[2]
        records[2] = GradStepRecord(
            r.step, 4, 12800, True, True,
            r.scale_before, r.scale_after, 1.0)
        audit = audit_grad_steps(SCALER, declared, records)
        self.assertIn("applied_on_overflow", audit.kinds())

    def test_skipped_without_overflow(self):
        declared, records = clean_case()
        r = records[0]
        records[0] = GradStepRecord(
            0, 4, 12800, False, False,
            r.scale_before, r.scale_after, 1.0)
        audit = audit_grad_steps(SCALER, declared, records)
        self.assertIn(
            "skipped_without_overflow", audit.kinds())

    def test_wrong_scale_after(self):
        declared, records = clean_case()
        r = records[0]
        records[0] = GradStepRecord(
            0, 4, 12800, False, True,
            r.scale_before, r.scale_after * 2, 1.0)
        audit = audit_grad_steps(SCALER, declared, records)
        self.assertIn("wrong_scale_after", audit.kinds())

    def test_scale_out_of_bounds(self):
        declared, records = clean_case()
        r = records[0]
        records[0] = GradStepRecord(
            0, 4, 12800, False, True,
            r.scale_before, 10 ** 9, 1.0)
        audit = audit_grad_steps(SCALER, declared, records)
        self.assertIn("scale_out_of_bounds", audit.kinds())

    def test_missing_and_duplicate_and_unknown(self):
        declared, records = clean_case()
        records = records[1:] + [records[1],
                                 GradStepRecord(
                                     99, 4, 12800, False,
                                     True, 1024.0, 1024.0,
                                     1.0)]
        audit = audit_grad_steps(SCALER, declared, records)
        self.assertIn("missing_step", audit.kinds())
        self.assertIn("duplicate_step", audit.kinds())
        self.assertIn("unknown_step", audit.kinds())

    def test_wrong_weight_total(self):
        declared, records = clean_case()
        r = records[0]
        records[0] = GradStepRecord(
            0, 4, 12800, False, True,
            r.scale_before, r.scale_after, 0.5)
        audit = audit_grad_steps(SCALER, declared, records)
        self.assertIn("wrong_weight_total", audit.kinds())

    def test_wrong_counts_and_overflow(self):
        declared, records = clean_case()
        r = records[0]
        records[0] = GradStepRecord(
            0, 3, 1, True, True,
            r.scale_before, r.scale_after, 1.0)
        audit = audit_grad_steps(SCALER, declared, records)
        self.assertIn(
            "wrong_microbatch_count", audit.kinds())
        self.assertIn("wrong_token_total", audit.kinds())
        self.assertIn("overflow_mismatch", audit.kinds())


class EvalTest(unittest.TestCase):
    def test_eval_shape_and_faults(self):
        report = run_grad_accum_eval(seed=42, per_family=3)
        self.assertIn("variable_length",
                      report["families"])
        for fault in FAULTS:
            entry = report["faults"][fault]
            if fault == "clean":
                self.assertEqual(entry["failed"], 0.0)
            else:
                self.assertEqual(entry["failed"], 1.0)
                self.assertEqual(
                    entry["named_expected"], 1.0)

    def test_eval_rejects_empty(self):
        with self.assertRaises(ValueError):
            run_grad_accum_eval(per_family=0)


if __name__ == "__main__":
    unittest.main()
