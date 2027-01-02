import math
import unittest
from dataclasses import replace

from agent_loop_runtime.lr_schedule import (
    LR_SCHEDULE_FINDING_KINDS,
    LR_SCHEDULE_POLICIES,
    LrScheduleContract,
    LrSchedulePlanner,
    LrScheduleRequest,
    LrStepRecord,
    audit_lr_records,
    lr_at,
    phase_at,
)
from agent_loop_runtime.lr_schedule_eval import (
    FAULTS,
    _clean_records,
    _inject,
    run_lr_schedule_eval,
)


def make_request(**overrides):
    values = dict(
        total_steps=2000,
        peak_lr=3e-4,
        min_lr=3e-5,
        warmup_steps=100,
        tokens_per_step=500_000,
    )
    values.update(overrides)
    return LrScheduleRequest(**values)


class RequestValidationTests(unittest.TestCase):
    def test_warmup_must_leave_decay_steps(self):
        with self.assertRaises(ValueError):
            make_request(warmup_steps=2000)

    def test_min_must_not_exceed_peak(self):
        with self.assertRaises(ValueError):
            make_request(min_lr=4e-4)

    def test_peak_must_be_positive(self):
        with self.assertRaises(ValueError):
            make_request(peak_lr=0.0)

    def test_bool_steps_rejected(self):
        with self.assertRaises(ValueError):
            make_request(total_steps=True)

    def test_non_finite_peak_rejected(self):
        with self.assertRaises(ValueError):
            make_request(peak_lr=math.inf)

    def test_decay_fraction_bounds(self):
        with self.assertRaises(ValueError):
            make_request(decay_fraction=0.0)
        with self.assertRaises(ValueError):
            make_request(decay_fraction=1.5)

    def test_empty_contract_rejected(self):
        with self.assertRaises(ValueError):
            LrScheduleContract()

    def test_unknown_policy_rejected(self):
        planner = LrSchedulePlanner(make_request())
        with self.assertRaises(ValueError):
            planner.plan("triangle")
        with self.assertRaises(ValueError):
            lr_at(make_request(), "cosine", 0)
        with self.assertRaises(ValueError):
            lr_at(make_request(), "cosine", 2001)


class ScheduleShapeTests(unittest.TestCase):
    def test_warmup_reaches_peak_on_last_warmup_step(self):
        request = make_request()
        for policy in LR_SCHEDULE_POLICIES:
            self.assertAlmostEqual(
                lr_at(request, policy, 50), 1.5e-4)
            self.assertAlmostEqual(
                lr_at(request, policy, 100), 3e-4)
            self.assertEqual(
                phase_at(request, policy, 100), "warmup")

    def test_warmup_start_rate(self):
        request = make_request(warmup_start_lr=1e-4)
        self.assertAlmostEqual(
            lr_at(request, "cosine", 50), 2e-4)

    def test_zero_warmup_starts_at_peak(self):
        request = make_request(warmup_steps=0)
        self.assertAlmostEqual(
            lr_at(request, "cosine", 1),
            3e-5 + 2.7e-4 * 0.5 * (
                1 + math.cos(math.pi / 2000)))
        self.assertAlmostEqual(
            lr_at(request, "constant", 1), 3e-4)

    def test_decay_policies_end_on_floor(self):
        request = make_request()
        for policy in ("cosine", "linear", "wsd",
                       "exponential"):
            self.assertAlmostEqual(
                lr_at(request, policy, 2000), 3e-5,
                places=12)

    def test_constant_never_anneals(self):
        plan = LrSchedulePlanner(make_request()).plan(
            "constant")
        self.assertAlmostEqual(plan.final_lr, 3e-4)
        self.assertEqual(plan.steps_at_peak, 1901)
        self.assertIsNone(plan.half_peak_step)

    def test_inverse_sqrt_need_not_reach_floor(self):
        request = make_request(min_lr=0.0)
        plan = LrSchedulePlanner(request).plan(
            "inverse_sqrt")
        self.assertAlmostEqual(
            plan.final_lr, 3e-4 * math.sqrt(100 / 2000))
        self.assertGreater(plan.final_lr, 0.0)

    def test_inverse_sqrt_floor_binds(self):
        request = make_request(min_lr=2e-4)
        self.assertAlmostEqual(
            lr_at(request, "inverse_sqrt", 2000), 2e-4)

    def test_wsd_plateau_then_decay(self):
        request = make_request()
        self.assertEqual(request.decay_steps, 380)
        self.assertEqual(request.decay_start_step, 1620)
        self.assertAlmostEqual(
            lr_at(request, "wsd", 1620), 3e-4)
        self.assertLess(lr_at(request, "wsd", 1621), 3e-4)
        self.assertEqual(
            phase_at(request, "wsd", 1620), "stable")
        self.assertEqual(
            phase_at(request, "wsd", 1621), "decay")
        plan = LrSchedulePlanner(request).plan("wsd")
        self.assertEqual(plan.steps_at_peak, 1521)
        self.assertEqual(plan.decay_start_step, 1620)

    def test_cosine_and_linear_share_discrete_area(self):
        planner = LrSchedulePlanner(make_request())
        cosine = planner.plan("cosine")
        linear = planner.plan("linear")
        self.assertAlmostEqual(
            cosine.area_fraction_of_peak,
            linear.area_fraction_of_peak, places=12)
        self.assertGreater(
            cosine.fraction_above_ninety_percent,
            linear.fraction_above_ninety_percent)

    def test_plan_accounting(self):
        plan = LrSchedulePlanner(make_request()).plan(
            "cosine")
        self.assertEqual(plan.total_tokens, 1_000_000_000)
        self.assertAlmostEqual(
            plan.mean_lr, plan.lr_sum / 2000)
        self.assertAlmostEqual(
            plan.lr_token_area, plan.lr_sum * 500_000)
        self.assertEqual(plan.samples[-1][0], 2000)
        self.assertIsNotNone(plan.half_peak_step)

    def test_no_tokens_declared(self):
        plan = LrSchedulePlanner(
            make_request(tokens_per_step=None)).plan(
                "cosine")
        self.assertIsNone(plan.total_tokens)
        self.assertIsNone(plan.lr_token_area)

    def test_single_step_run(self):
        request = LrScheduleRequest(
            total_steps=1, peak_lr=1e-3, warmup_steps=0)
        plan = LrSchedulePlanner(request).plan("cosine")
        self.assertAlmostEqual(plan.final_lr, 0.0)
        self.assertAlmostEqual(plan.first_lr, 0.0)

    def test_min_equal_peak_is_flat(self):
        request = make_request(min_lr=3e-4)
        plan = LrSchedulePlanner(request).plan("cosine")
        self.assertAlmostEqual(plan.final_lr, 3e-4)
        self.assertEqual(plan.steps_at_peak, 1901)


class ContractTests(unittest.TestCase):
    def test_violations_are_named(self):
        planner = LrSchedulePlanner(make_request())
        report = planner.check(
            "constant",
            LrScheduleContract(require_final_at_min=True))
        self.assertFalse(report.passes)
        self.assertTrue(any(
            "floor" in item for item in report.violations))

    def test_area_target_picks_closest_passing(self):
        planner = LrSchedulePlanner(make_request())
        choice = planner.compare(LrScheduleContract(
            require_final_at_min=True,
            max_area_fraction=0.60,
            target_area_fraction=0.55,
            min_fraction_above_ninety_percent=0.15))
        self.assertEqual(choice.chosen, "cosine")

    def test_plateau_contract_picks_wsd(self):
        planner = LrSchedulePlanner(make_request())
        choice = planner.compare(LrScheduleContract(
            require_final_at_min=True,
            min_steps_at_peak=1000))
        self.assertEqual(choice.chosen, "wsd")

    def test_no_passing_policy_returns_none(self):
        planner = LrSchedulePlanner(make_request())
        choice = planner.compare(LrScheduleContract(
            max_area_fraction=0.10))
        self.assertIsNone(choice.chosen)
        self.assertEqual(len(choice.reports), 6)


class AuditTests(unittest.TestCase):
    def test_clean_records_pass_every_policy(self):
        request = make_request()
        for policy in LR_SCHEDULE_POLICIES:
            audit = audit_lr_records(
                request, policy,
                _clean_records(request, policy))
            self.assertEqual(audit.verdict, "pass", policy)
            self.assertEqual(audit.findings, ())
            self.assertEqual(audit.steps_covered, 2000)

    def test_rounded_rates_within_tolerance_pass(self):
        request = make_request()
        records = tuple(
            replace(
                record,
                learning_rate=record.learning_rate
                * (1 + 5e-7))
            for record in _clean_records(request))
        audit = audit_lr_records(request, "cosine", records)
        self.assertEqual(audit.verdict, "pass")

    def test_boundary_rates_exact_pass(self):
        request = make_request()
        records = list(_clean_records(request))
        records[99] = replace(
            records[99], learning_rate=request.peak_lr)
        records[-1] = replace(
            records[-1], learning_rate=request.min_lr)
        audit = audit_lr_records(
            request, "cosine", tuple(records))
        self.assertEqual(audit.verdict, "pass")

    def test_partial_records_read_unknown(self):
        request = make_request()
        records = _clean_records(request)[:500]
        audit = audit_lr_records(
            request, "cosine", records,
            require_complete=False)
        self.assertEqual(audit.verdict, "unknown")
        self.assertEqual(audit.findings, ())

    def test_thin_evidence_reads_unknown(self):
        request = make_request(total_steps=10,
                               warmup_steps=2)
        records = _clean_records(request)
        audit = audit_lr_records(
            request, "cosine", records, min_records=100)
        self.assertEqual(audit.verdict, "unknown")

    def test_many_missing_steps_summarised(self):
        request = make_request()
        audit = audit_lr_records(request, "cosine", ())
        self.assertEqual(audit.verdict, "fail")
        self.assertEqual(len(audit.findings), 1)
        self.assertEqual(
            audit.findings[0].kind, "missing_step")
        self.assertIsNone(audit.findings[0].step)

    def test_each_fault_names_expected_kind(self):
        request = make_request()
        clean = _clean_records(request)
        for fault in FAULTS:
            if fault == "clean":
                continue
            records, policy = _inject(
                fault, request, clean)
            audit = audit_lr_records(
                request, policy, records)
            kinds = {item.kind for item in audit.findings}
            self.assertEqual(audit.verdict, "fail", fault)
            self.assertIn(fault, kinds, fault)
            self.assertTrue(
                kinds <= set(LR_SCHEDULE_FINDING_KINDS))

    def test_record_validation(self):
        with self.assertRaises(ValueError):
            LrStepRecord(step=1, learning_rate=-1.0)
        with self.assertRaises(ValueError):
            LrStepRecord(
                step=1, learning_rate=1e-4, phase="peak")
        with self.assertRaises(ValueError):
            audit_lr_records(
                make_request(), "cosine", (object(),))


class EvalTests(unittest.TestCase):
    def test_seeded_eval(self):
        report = run_lr_schedule_eval(seed=42, per_family=10)
        expected = {
            "long_pretrain_cosine": "cosine",
            "short_finetune_linear": "linear",
            "wsd_continual_pretrain": "wsd",
            "inverse_sqrt_transformer": "inverse_sqrt",
            "exponential_decay_finetune": "exponential",
            "constant_no_anneal": "constant",
        }
        for family, policy in expected.items():
            self.assertEqual(
                report["families"][family]["chosen_counts"],
                {policy: 10}, family)
        self.assertEqual(report["fault_trials"], 150)
        self.assertEqual(report["fault_detected"], 150)

    def test_eval_rejects_empty_families(self):
        with self.assertRaises(ValueError):
            run_lr_schedule_eval(per_family=0)


if __name__ == "__main__":
    unittest.main()
