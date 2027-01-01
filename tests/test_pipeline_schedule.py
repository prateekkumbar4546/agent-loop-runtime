import unittest

from agent_loop_runtime.pipeline_schedule import (
    PIPELINE_POLICIES,
    PipelineContract,
    PipelineEvent,
    PipelinePlanner,
    PipelineRequest,
    audit_pipeline_trace,
)
from agent_loop_runtime.pipeline_schedule_eval import (
    FAULTS,
    run_pipeline_schedule_eval,
)


def request(**kw):
    base = dict(stages=4, microbatches=8, forward_seconds=1.0,
                backward_seconds=2.0,
                activation_bytes_per_microbatch=100)
    base.update(kw)
    return PipelineRequest(**base)


def events_of(plan):
    return [PipelineEvent(t.stage, t.microbatch, t.kind,
                          t.start, t.end) for t in plan.tasks]


class RequestValidationTests(unittest.TestCase):
    def test_zero_stages_rejected(self):
        with self.assertRaises(ValueError):
            request(stages=0)

    def test_zero_microbatches_rejected(self):
        with self.assertRaises(ValueError):
            request(microbatches=0)

    def test_bool_stage_rejected(self):
        with self.assertRaises(ValueError):
            request(stages=True)

    def test_negative_activation_bytes_rejected(self):
        with self.assertRaises(ValueError):
            request(activation_bytes_per_microbatch=-1)

    def test_zero_forward_seconds_rejected(self):
        with self.assertRaises(ValueError):
            request(forward_seconds=0)

    def test_stage_seconds_wrong_length_rejected(self):
        with self.assertRaises(ValueError):
            request(forward_seconds=(1.0, 1.0))

    def test_stage_seconds_negative_entry_rejected(self):
        with self.assertRaises(ValueError):
            request(backward_seconds=(2.0, 2.0, -1.0, 2.0))

    def test_scalar_seconds_expand_per_stage(self):
        req = request()
        self.assertEqual(req.forward_seconds, (1.0,) * 4)
        self.assertEqual(req.backward_seconds, (2.0,) * 4)

    def test_inflight_cap_counts_down_by_stage(self):
        req = request()
        self.assertEqual([req.inflight_cap(s) for s in range(4)],
                         [4, 3, 2, 1])


class PlannerTests(unittest.TestCase):
    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            PipelinePlanner(request()).plan("interleaved")

    def test_planner_requires_request(self):
        with self.assertRaises(ValueError):
            PipelinePlanner(object())

    def test_gpipe_peak_is_every_microbatch(self):
        plan = PipelinePlanner(request()).plan("gpipe")
        self.assertEqual(plan.peak_inflight, (8, 8, 8, 8))

    def test_one_f_one_b_peak_is_capped(self):
        plan = PipelinePlanner(request()).plan("one_f_one_b")
        self.assertEqual(plan.peak_inflight, (4, 3, 2, 1))

    def test_uniform_schedules_share_makespan(self):
        planner = PipelinePlanner(request())
        self.assertEqual(planner.plan("gpipe").makespan_seconds,
                         planner.plan("one_f_one_b").makespan_seconds)
        self.assertEqual(planner.plan("gpipe").makespan_seconds, 33.0)

    def test_bubble_fraction_matches_busy_share(self):
        plan = PipelinePlanner(request()).plan("gpipe")
        self.assertAlmostEqual(plan.bubble_fraction, 0.2727, places=4)
        self.assertEqual(plan.busy_seconds, 96.0)

    def test_peak_activation_bytes_scale_with_peak(self):
        plan = PipelinePlanner(request()).plan("one_f_one_b")
        self.assertEqual(plan.peak_activation_bytes,
                         (400, 300, 200, 100))
        self.assertEqual(plan.total_peak_activation_bytes, 1000)

    def test_every_task_scheduled_once(self):
        for policy in PIPELINE_POLICIES:
            plan = PipelinePlanner(request()).plan(policy)
            keys = {(t.stage, t.microbatch, t.kind)
                    for t in plan.tasks}
            self.assertEqual(len(keys), 64)
            self.assertEqual(len(plan.tasks), 64)

    def test_single_stage_has_no_bubble(self):
        req = request(stages=1, microbatches=4)
        for policy in PIPELINE_POLICIES:
            plan = PipelinePlanner(req).plan(policy)
            self.assertEqual(plan.bubble_fraction, 0.0)
            self.assertEqual(plan.makespan_seconds, 12.0)

    def test_single_microbatch_bubble_is_high(self):
        plan = PipelinePlanner(
            request(microbatches=1)).plan("one_f_one_b")
        self.assertEqual(plan.makespan_seconds, 12.0)
        self.assertAlmostEqual(plan.bubble_fraction, 0.75)

    def test_more_microbatches_shrink_bubble(self):
        small = PipelinePlanner(request()).plan("gpipe")
        large = PipelinePlanner(
            request(microbatches=64)).plan("gpipe")
        self.assertLess(large.bubble_fraction,
                        small.bubble_fraction)

    def test_straggler_stage_costs_one_f_one_b_makespan(self):
        req = request(forward_seconds=(1.0, 1.0, 2.0, 1.0),
                      backward_seconds=(2.0, 2.0, 4.0, 2.0),
                      microbatches=16)
        planner = PipelinePlanner(req)
        self.assertGreater(
            planner.plan("one_f_one_b").makespan_seconds,
            planner.plan("gpipe").makespan_seconds)

    def test_idle_seconds_sum_to_bubble(self):
        plan = PipelinePlanner(request()).plan("gpipe")
        self.assertAlmostEqual(
            sum(plan.idle_seconds),
            plan.bubble_fraction * 4 * plan.makespan_seconds)

    def test_plans_pass_their_own_audit(self):
        req = request()
        planner = PipelinePlanner(req)
        for policy in PIPELINE_POLICIES:
            audit = audit_pipeline_trace(
                req, events_of(planner.plan(policy)),
                policy=policy)
            self.assertEqual(audit.verdict, "pass", policy)
            self.assertEqual(audit.findings, ())


class ContractTests(unittest.TestCase):
    def test_empty_contract_rejected(self):
        with self.assertRaises(ValueError):
            PipelineContract()

    def test_bubble_bound_above_one_rejected(self):
        with self.assertRaises(ValueError):
            PipelineContract(max_bubble_fraction=1.5)

    def test_peak_bound_below_one_rejected(self):
        with self.assertRaises(ValueError):
            PipelineContract(max_peak_inflight=0)

    def test_contract_names_each_broken_bound(self):
        plan = PipelinePlanner(request()).plan("gpipe")
        report = PipelineContract(
            max_bubble_fraction=0.10,
            max_peak_inflight=4,
            max_total_peak_activation_bytes=100,
            max_makespan_seconds=10.0).evaluate(plan)
        self.assertFalse(report.passes)
        self.assertEqual(len(report.violations), 4)

    def test_compare_picks_cheaper_peak(self):
        choice = PipelinePlanner(request()).compare(
            PipelineContract(max_bubble_fraction=0.30,
                             max_peak_inflight=8))
        self.assertEqual(choice.chosen, "one_f_one_b")
        self.assertEqual(len(choice.reports), 2)

    def test_compare_returns_none_when_nothing_passes(self):
        req = request(stages=8, microbatches=4)
        choice = PipelinePlanner(req).compare(
            PipelineContract(max_bubble_fraction=0.30))
        self.assertIsNone(choice.chosen)

    def test_peak_bound_can_exclude_gpipe_only(self):
        choice = PipelinePlanner(request()).compare(
            PipelineContract(max_peak_inflight=4))
        by_policy = {r.plan.policy: r.passes
                     for r in choice.reports}
        self.assertEqual(by_policy,
                         {"gpipe": False, "one_f_one_b": True})


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.req = request()
        self.planner = PipelinePlanner(self.req)
        self.events = events_of(self.planner.plan("one_f_one_b"))

    def audit(self, events, policy="one_f_one_b", **kw):
        return audit_pipeline_trace(
            self.req, events, policy=policy, **kw)

    def replace(self, stage, mb, kind, start, end):
        out = []
        for e in self.events:
            if (e.stage, e.microbatch, e.kind) == (stage, mb, kind):
                out.append(PipelineEvent(stage, mb, kind,
                                         start, end))
            else:
                out.append(e)
        return out

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            self.audit(self.events, policy="zero_bubble")

    def test_event_kind_validated(self):
        with self.assertRaises(ValueError):
            PipelineEvent(0, 0, "optimizer", 0.0, 1.0)

    def test_thin_evidence_reads_unknown(self):
        audit = self.audit(self.events[:2], min_tasks=10)
        self.assertEqual(audit.verdict, "fail")  # missing tasks
        clean = self.audit(self.events, min_tasks=100)
        self.assertEqual(clean.verdict, "unknown")

    def test_stage_overlap_named(self):
        e = next(e for e in self.events
                 if e.stage == 0 and e.kind == "forward"
                 and e.microbatch == 2)
        audit = self.audit(self.replace(
            0, 2, "forward", e.start - 0.5, e.end - 0.5))
        self.assertIn("stage_overlap", audit.kinds())

    def test_forward_dependency_named(self):
        audit = self.audit(self.replace(3, 0, "forward", 0.0, 1.0))
        self.assertIn("forward_dependency", audit.kinds())

    def test_backward_dependency_named(self):
        e = next(e for e in self.events
                 if e.stage == 0 and e.kind == "backward"
                 and e.microbatch == 0)
        audit = self.audit(self.replace(
            0, 0, "backward", e.start - 4.0, e.end - 4.0))
        self.assertIn("backward_dependency", audit.kinds())

    def test_duplicate_task_named(self):
        audit = self.audit(self.events + [self.events[0]])
        self.assertIn("duplicate_task", audit.kinds())

    def test_missing_task_named(self):
        audit = self.audit(self.events[:-1])
        self.assertIn("missing_task", audit.kinds())

    def test_unknown_stage_named(self):
        audit = self.audit(
            self.events + [PipelineEvent(9, 0, "forward", 0.0, 1.0)])
        self.assertIn("unknown_stage", audit.kinds())

    def test_unknown_microbatch_named(self):
        audit = self.audit(
            self.events + [PipelineEvent(0, 99, "forward", 0.0, 1.0)])
        self.assertIn("unknown_microbatch", audit.kinds())

    def test_duration_mismatch_named(self):
        e = next(e for e in self.events
                 if e.stage == 3 and e.kind == "backward"
                 and e.microbatch == 7)
        audit = self.audit(self.replace(
            3, 7, "backward", e.start, e.end + 1.0))
        self.assertIn("duration_mismatch", audit.kinds())

    def test_invalid_interval_named(self):
        e = next(e for e in self.events
                 if e.stage == 3 and e.kind == "backward"
                 and e.microbatch == 7)
        audit = self.audit(self.replace(
            3, 7, "backward", e.end, e.start))
        self.assertIn("invalid_interval", audit.kinds())

    def test_gpipe_trace_breaks_inflight_cap(self):
        audit = self.audit(events_of(self.planner.plan("gpipe")))
        self.assertEqual(audit.verdict, "fail")
        self.assertIn("inflight_cap_exceeded", audit.kinds())

    def test_one_f_one_b_trace_breaks_gpipe_order(self):
        audit = self.audit(self.events, policy="gpipe")
        self.assertIn("gpipe_order", audit.kinds())

    def test_no_policy_skips_schedule_specific_rules(self):
        audit = self.audit(
            events_of(self.planner.plan("gpipe")), policy=None)
        self.assertEqual(audit.verdict, "pass")

    def test_audit_reports_makespan_and_peak(self):
        audit = self.audit(self.events)
        self.assertEqual(audit.makespan_seconds, 33.0)
        self.assertEqual(audit.peak_inflight, (4, 3, 2, 1))
        self.assertEqual(audit.tasks_seen, 64)


class EvalTests(unittest.TestCase):
    def test_eval_faults_all_named_and_clean_passes(self):
        report = run_pipeline_schedule_eval(seed=42, per_family=3)
        self.assertEqual(report["faults"]["clean"]["failed"], 0.0)
        for fault in FAULTS:
            if fault == "clean":
                continue
            self.assertEqual(
                report["faults"][fault]["named_expected"], 1.0,
                fault)

    def test_eval_few_microbatches_choose_none(self):
        report = run_pipeline_schedule_eval(seed=42, per_family=10)
        self.assertEqual(
            report["families"]["few_microbatches"]["chosen_none"],
            1.0)
        self.assertEqual(
            report["families"]["many_microbatches"]["chosen"]
            ["one_f_one_b"], 1.0)

    def test_eval_rejects_empty_run(self):
        with self.assertRaises(ValueError):
            run_pipeline_schedule_eval(per_family=0)


if __name__ == "__main__":
    unittest.main()
