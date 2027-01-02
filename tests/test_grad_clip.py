import math
import unittest
from dataclasses import replace

from agent_loop_runtime.grad_clip import (
    GRAD_CLIP_POLICIES,
    GradClipContract,
    GradClipPlanner,
    GradClipRequest,
    GradClipStepRecord,
    GradClipTensorRecord,
    GradTensor,
    audit_grad_clip_records,
)
from agent_loop_runtime.grad_clip_eval import (
    _clean_record,
    run_grad_clip_eval,
)


def uniform(name, norm, weight_norm=10.0, excluded=False):
    numel = 10000
    element = norm / math.sqrt(numel)
    return GradTensor(
        name=name, numel=numel, grad_norm=norm,
        max_abs=element, weight_norm=weight_norm,
        excluded=excluded,
        abs_histogram=((element, numel),))


def spike_request(**overrides):
    tensors = [uniform("spike", 10.0)]
    tensors += [uniform(f"layer-{i}", 1.5) for i in range(5)]
    tensors.append(uniform("bias", 3.0, excluded=True))
    settings = dict(
        max_norm=1.0, clip_value=0.05, agc_lambda=0.01,
        learning_rate=0.1)
    settings.update(overrides)
    return GradClipRequest(tuple(tensors), **settings)


class DeclarationTests(unittest.TestCase):
    def test_empty_tensors_rejected(self):
        with self.assertRaises(ValueError):
            GradClipRequest(())

    def test_duplicate_names_rejected(self):
        with self.assertRaises(ValueError):
            GradClipRequest(
                (uniform("a", 1.0), uniform("a", 2.0)))

    def test_max_abs_above_norm_rejected(self):
        with self.assertRaises(ValueError):
            GradTensor("a", 100, 1.0, 2.0)

    def test_norm_above_max_abs_bound_rejected(self):
        with self.assertRaises(ValueError):
            GradTensor("a", 4, 10.0, 1.0)

    def test_histogram_count_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            GradTensor(
                "a", 100, 1.0, 0.1,
                abs_histogram=((0.1, 50),))

    def test_histogram_norm_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            GradTensor(
                "a", 100, 2.0, 0.1,
                abs_histogram=((0.1, 100),))

    def test_histogram_max_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            GradTensor(
                "a", 100, 1.0, 0.2,
                abs_histogram=((0.1, 100),))

    def test_nonpositive_cap_rejected(self):
        with self.assertRaises(ValueError):
            spike_request(max_norm=0.0)

    def test_empty_contract_rejected(self):
        with self.assertRaises(ValueError):
            GradClipContract()

    def test_target_alone_is_not_a_bound(self):
        with self.assertRaises(ValueError):
            GradClipContract(target_total_norm_after=1.0)

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            GradClipPlanner(spike_request()).plan("nope")


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.request = spike_request()
        self.planner = GradClipPlanner(self.request)

    def test_no_clip_retains_everything(self):
        plan = self.planner.plan("no_clip")
        self.assertEqual(plan.retained_fraction, 1.0)
        self.assertEqual(plan.direction_cosine, 1.0)
        self.assertEqual(plan.clipped_tensors, 0)
        self.assertAlmostEqual(
            plan.total_norm_after, plan.total_norm_before)

    def test_global_norm_caps_pool_not_total(self):
        plan = self.planner.plan("global_norm")
        self.assertAlmostEqual(plan.pool_norm_after, 1.0, places=5)
        # The excluded bias keeps its norm of 3, so the
        # total sits above the cap.
        self.assertGreater(plan.total_norm_after, 3.0)
        self.assertAlmostEqual(
            plan.total_norm_after, math.sqrt(10.0), places=5)

    def test_global_coefficient_is_uniform_on_pool(self):
        plan = self.planner.plan("global_norm")
        coeffs = {
            row.coefficient for row in plan.per_tensor
            if not row.excluded}
        self.assertEqual(len(coeffs), 1)

    def test_global_preserves_pool_direction(self):
        request = GradClipRequest(
            (uniform("spike", 10.0), uniform("layer", 1.5)),
            max_norm=1.0)
        plan = GradClipPlanner(request).plan("global_norm")
        self.assertAlmostEqual(
            plan.direction_cosine, 1.0, places=12)

    def test_excluded_tensor_never_scaled(self):
        for policy in GRAD_CLIP_POLICIES:
            plan = self.planner.plan(policy)
            bias = plan.per_tensor[-1]
            self.assertEqual(bias.coefficient, 1.0, policy)
            self.assertEqual(bias.norm_after, 3.0, policy)

    def test_per_tensor_total_grows_with_tensor_count(self):
        plan = self.planner.plan("per_tensor_norm")
        self.assertAlmostEqual(
            plan.pool_norm_after, math.sqrt(6.0), places=5)
        self.assertLess(plan.direction_cosine, 1.0)

    def test_per_tensor_below_cap_untouched(self):
        request = GradClipRequest(
            (uniform("small", 0.5),), max_norm=1.0)
        plan = GradClipPlanner(request).plan("per_tensor_norm")
        self.assertEqual(plan.clipped_tensors, 0)
        self.assertEqual(plan.per_tensor[0].coefficient, 1.0)

    def test_value_clamp_counts_elements(self):
        request = GradClipRequest(
            (GradTensor(
                "a", 10001, math.sqrt(4.0 + 10000 * 0.0004),
                2.0, abs_histogram=((2.0, 1), (0.02, 10000))),),
            clip_value=0.1)
        plan = GradClipPlanner(request).plan("value")
        self.assertEqual(plan.elements_clipped, 1)
        self.assertAlmostEqual(plan.max_abs_after, 0.1)
        self.assertAlmostEqual(
            plan.total_norm_after, math.sqrt(4.01), places=6)
        self.assertLess(plan.direction_cosine, 1.0)

    def test_value_without_histogram_not_runnable(self):
        request = GradClipRequest(
            (GradTensor("a", 100, 1.0, 0.1),))
        planner = GradClipPlanner(request)
        with self.assertRaises(ValueError):
            planner.plan("value")
        report = planner.check(
            "value", GradClipContract(max_abs_after=0.05))
        self.assertFalse(report.passes)
        self.assertIsNone(report.plan)
        self.assertIn("abs_histogram", report.violations[0])

    def test_adaptive_caps_by_weight_norm(self):
        request = GradClipRequest(
            (uniform("small", 1.0, weight_norm=0.1),
             uniform("large", 5.0, weight_norm=100.0)),
            agc_lambda=0.01)
        plan = GradClipPlanner(request).plan("adaptive")
        self.assertAlmostEqual(
            plan.per_tensor[0].norm_after, 0.001, places=6)
        self.assertAlmostEqual(
            plan.per_tensor[1].norm_after, 1.0, places=6)

    def test_adaptive_weight_floor_applies(self):
        request = GradClipRequest(
            (uniform("zero-weight", 1.0, weight_norm=0.0),),
            agc_lambda=0.01, agc_weight_floor=0.5)
        plan = GradClipPlanner(request).plan("adaptive")
        self.assertAlmostEqual(
            plan.per_tensor[0].norm_after, 0.005, places=6)

    def test_update_ratio_uses_learning_rate(self):
        plan = self.planner.plan("adaptive")
        # Included tensors cap at lambda times weight norm,
        # so their update to weight ratio is lr times
        # lambda. The excluded bias is not capped and its
        # ratio is larger, which the plan reports honestly.
        self.assertAlmostEqual(
            plan.max_update_to_weight_ratio, 0.03, places=6)
        self.assertAlmostEqual(
            plan.update_norm_after,
            0.1 * plan.total_norm_after)

    def test_no_learning_rate_no_update_quantities(self):
        request = spike_request(learning_rate=None)
        plan = GradClipPlanner(request).plan("global_norm")
        self.assertIsNone(plan.update_norm_after)
        self.assertIsNone(plan.max_update_to_weight_ratio)

    def test_excluded_norm_fraction_reported(self):
        plan = self.planner.plan("no_clip")
        self.assertAlmostEqual(
            plan.excluded_norm_fraction,
            3.0 / plan.total_norm_before)

    def test_zero_gradient_retains_and_aligns(self):
        request = GradClipRequest(
            (GradTensor(
                "dead", 100, 0.0, 0.0,
                abs_histogram=((0.0, 100),)),),
            max_norm=1.0)
        for policy in GRAD_CLIP_POLICIES:
            plan = GradClipPlanner(request).plan(policy)
            self.assertEqual(plan.retained_fraction, 1.0)
            self.assertEqual(plan.direction_cosine, 1.0)


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.planner = GradClipPlanner(spike_request())

    def test_violations_name_every_broken_bound(self):
        report = self.planner.check(
            "no_clip",
            GradClipContract(
                max_pool_norm_after=1.0,
                max_clipped_tensors=0,
                min_retained_fraction=0.5))
        self.assertFalse(report.passes)
        self.assertEqual(len(report.violations), 1)
        self.assertIn("pool_norm_after", report.violations[0])

    def test_require_direction_preserved(self):
        contract = GradClipContract(
            max_pool_norm_after=20.0,
            require_direction_preserved=True)
        self.assertFalse(
            self.planner.check(
                "per_tensor_norm", contract).passes)
        self.assertTrue(
            self.planner.check("no_clip", contract).passes)

    def test_ratio_bound_without_learning_rate_fails(self):
        planner = GradClipPlanner(
            spike_request(learning_rate=None))
        report = planner.check(
            "adaptive",
            GradClipContract(max_update_to_weight_ratio=0.01))
        self.assertFalse(report.passes)
        self.assertIn("learning rate", report.violations[0])

    def test_compare_picks_closest_to_target(self):
        contract = GradClipContract(
            max_pool_norm_after=3.0,
            target_total_norm_after=3.0)
        choice = self.planner.compare(contract)
        self.assertEqual(choice.chosen, "adaptive")

    def test_compare_none_when_nothing_passes(self):
        contract = GradClipContract(
            max_total_norm_after=0.1,
            min_retained_fraction=0.99)
        choice = self.planner.compare(contract)
        self.assertIsNone(choice.chosen)
        self.assertEqual(len(choice.reports), 5)

    def test_compare_subset_of_policies(self):
        contract = GradClipContract(
            min_retained_fraction=0.99)
        choice = self.planner.compare(
            contract, policies=("global_norm", "no_clip"))
        self.assertEqual(choice.chosen, "no_clip")
        self.assertEqual(len(choice.reports), 2)


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.request = spike_request()
        self.record = _clean_record(self.request)

    def kinds(self, record, request=None):
        audit = audit_grad_clip_records(
            request or self.request, record)
        return audit, {f.kind for f in audit.findings}

    def test_clean_record_passes(self):
        audit, kinds = self.kinds(self.record)
        self.assertEqual(audit.verdict, "pass")
        self.assertEqual(kinds, set())

    def test_clean_value_record_passes(self):
        record = _clean_record(self.request, "value")
        audit, _ = self.kinds(record)
        self.assertEqual(audit.verdict, "pass")

    def test_empty_record_is_unknown(self):
        audit, _ = self.kinds(
            GradClipStepRecord("global_norm", ()))
        self.assertEqual(audit.verdict, "unknown")

    def test_unrecorded_norm_after_is_unknown(self):
        entries = list(self.record.tensors)
        entries[1] = replace(entries[1], norm_after=None)
        audit, kinds = self.kinds(
            replace(self.record, tensors=tuple(entries)))
        self.assertEqual(audit.verdict, "unknown")
        self.assertEqual(kinds, set())

    def test_missing_and_unknown_tensors_named(self):
        entries = list(self.record.tensors[:-1])
        entries.append(
            GradClipTensorRecord("ghost", norm_after=0.5))
        audit, kinds = self.kinds(
            replace(self.record, tensors=tuple(entries)))
        self.assertEqual(audit.verdict, "fail")
        self.assertIn("missing_tensor", kinds)
        self.assertIn("unknown_tensor", kinds)

    def test_duplicate_tensor_named(self):
        entries = self.record.tensors + (
            self.record.tensors[0],)
        _, kinds = self.kinds(
            replace(self.record, tensors=entries))
        self.assertIn("duplicate_tensor", kinds)

    def test_excluded_tensor_scaled_named(self):
        entries = list(self.record.tensors)
        entries[-1] = replace(
            entries[-1],
            norm_after=entries[-1].norm_after * 0.5)
        _, kinds = self.kinds(
            replace(self.record, tensors=tuple(entries)))
        self.assertIn("excluded_tensor_clipped", kinds)

    def test_scaled_up_named(self):
        entries = list(self.record.tensors)
        entries[1] = replace(entries[1], coefficient=1.5)
        _, kinds = self.kinds(
            replace(self.record, tensors=tuple(entries)))
        self.assertIn("scaled_up", kinds)

    def test_unclipped_pool_above_cap_named(self):
        entries = tuple(
            replace(
                entry, norm_after=entry.norm_before,
                coefficient=1.0, clipped=False)
            if entry.name != "bias" else entry
            for entry in self.record.tensors)
        _, kinds = self.kinds(
            replace(self.record, tensors=entries))
        self.assertIn("norm_above_cap", kinds)

    def test_per_tensor_above_cap_named(self):
        record = _clean_record(self.request, "per_tensor_norm")
        entries = list(record.tensors)
        entries[0] = replace(entries[0], norm_after=5.0)
        _, kinds = self.kinds(
            replace(record, tensors=tuple(entries)))
        self.assertIn("norm_above_cap", kinds)

    def test_max_abs_above_clamp_named(self):
        record = _clean_record(self.request, "value")
        entries = list(record.tensors)
        entries[0] = replace(entries[0], max_abs_after=0.2)
        _, kinds = self.kinds(
            replace(record, tensors=tuple(entries)))
        self.assertIn("max_abs_above_clamp", kinds)

    def test_claimed_totals_and_cosine_checked(self):
        record = replace(
            self.record,
            claimed_total_norm_after=99.0,
            claimed_direction_cosine=0.5)
        _, kinds = self.kinds(record)
        self.assertIn("total_mismatch", kinds)
        self.assertIn("cosine_mismatch", kinds)

    def test_value_audit_without_histograms_unknown(self):
        request = GradClipRequest(
            (GradTensor("a", 100, 1.0, 0.1),))
        record = GradClipStepRecord(
            "value",
            (GradClipTensorRecord("a", norm_after=0.5),))
        audit = audit_grad_clip_records(request, record)
        self.assertEqual(audit.verdict, "unknown")
        self.assertEqual(
            audit.findings[0].kind, "invalid_record")


class EvalTests(unittest.TestCase):
    def test_seeded_eval_is_clean(self):
        report = run_grad_clip_eval(seed=42, per_family=3)
        self.assertEqual(report["fault_rate"], 1.0)
        self.assertEqual(report["near_miss_rate"], 1.0)
        for family in report["families"].values():
            self.assertEqual(
                list(family["chosen_counts"].values()), [3])


if __name__ == "__main__":
    unittest.main()
