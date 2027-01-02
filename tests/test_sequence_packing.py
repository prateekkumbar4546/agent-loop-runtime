import unittest
from dataclasses import replace

from agent_loop_runtime.sequence_packing import (
    PACKING_FINDING_KINDS,
    PACKING_POLICIES,
    PackDocument,
    PackedSegmentRecord,
    PackedSequenceRecord,
    SequencePackingContract,
    SequencePackingPlanner,
    SequencePackingRequest,
    audit_packed_sequences,
)
from agent_loop_runtime.sequence_packing_eval import (
    FAULTS,
    NEAR_MISSES,
    _clean_records,
    _inject,
    run_sequence_packing_eval,
)


def make_request(lengths=(30, 30, 30, 70, 70, 70),
                 sequence_length=100, separator_tokens=1,
                 allow_split=True):
    return SequencePackingRequest(
        documents=tuple(
            PackDocument(f"doc-{index}", length)
            for index, length in enumerate(lengths)),
        sequence_length=sequence_length,
        separator_tokens=separator_tokens,
        allow_split=allow_split,
    )


def kinds(audit):
    return {finding.kind for finding in audit.findings}


class RequestValidationTests(unittest.TestCase):
    def test_empty_documents_rejected(self):
        with self.assertRaises(ValueError):
            SequencePackingRequest((), 100)

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            SequencePackingRequest(
                (PackDocument("a", 10), PackDocument("a", 20)),
                100)

    def test_non_positive_tokens_rejected(self):
        with self.assertRaises(ValueError):
            PackDocument("a", 0)
        with self.assertRaises(ValueError):
            PackDocument("a", True)

    def test_separator_must_leave_room(self):
        with self.assertRaises(ValueError):
            make_request(separator_tokens=100)

    def test_oversize_document_rejected_without_split(self):
        with self.assertRaises(ValueError):
            make_request(lengths=(150,), allow_split=False)

    def test_document_exactly_fitting_with_separator(self):
        request = make_request(
            lengths=(99,), allow_split=False)
        plan = SequencePackingPlanner(request).plan("next_fit")
        self.assertEqual(plan.sequences, 1)
        self.assertEqual(plan.padding_tokens, 0)

    def test_empty_contract_rejected(self):
        with self.assertRaises(ValueError):
            SequencePackingContract()

    def test_contract_fraction_bounds(self):
        with self.assertRaises(ValueError):
            SequencePackingContract(max_padding_fraction=1.5)
        with self.assertRaises(ValueError):
            SequencePackingContract(max_sequences=-1)

    def test_unknown_policy_rejected(self):
        planner = SequencePackingPlanner(make_request())
        with self.assertRaises(ValueError):
            planner.plan("shuffle_pack")
        with self.assertRaises(ValueError):
            planner.check(
                "shuffle_pack",
                SequencePackingContract(max_sequences=10))


class PolicyShapeTests(unittest.TestCase):
    def test_one_per_sequence_is_padded_baseline(self):
        plan = SequencePackingPlanner(make_request()).plan(
            "one_per_sequence")
        self.assertEqual(plan.sequences, 6)
        self.assertEqual(plan.contaminated_tokens, 0)
        self.assertEqual(plan.split_documents, 0)
        self.assertTrue(plan.order_preserved)

    def test_next_fit_streams_with_one_open_sequence(self):
        plan = SequencePackingPlanner(make_request()).plan(
            "next_fit")
        self.assertEqual(plan.peak_open_sequences, 1)
        self.assertTrue(plan.order_preserved)
        self.assertTrue(plan.placement_order_preserved)

    def test_first_fit_reopens_earlier_sequences(self):
        planner = SequencePackingPlanner(make_request(
            lengths=(60, 60, 30)))
        first = planner.plan("first_fit")
        self.assertGreater(first.peak_open_sequences, 1)
        self.assertFalse(first.order_preserved)
        self.assertTrue(first.placement_order_preserved)

    def test_best_fit_examines_more_than_first_fit(self):
        lengths = [290] * 20 + [190] * 20
        planner = SequencePackingPlanner(make_request(
            lengths=lengths, sequence_length=512))
        first = planner.plan("first_fit")
        best = planner.plan("best_fit")
        self.assertEqual(first.sequences, best.sequences)
        self.assertLess(
            first.mean_bin_probes, best.mean_bin_probes)

    def test_decreasing_breaks_placement_order(self):
        plan = SequencePackingPlanner(make_request()).plan(
            "first_fit_decreasing")
        self.assertFalse(plan.placement_order_preserved)

    def test_concatenate_splits_and_barely_pads(self):
        planner = SequencePackingPlanner(make_request(
            lengths=[30] * 30 + [70] * 10))
        plan = planner.plan("concatenate_split")
        self.assertEqual(plan.sequences,
                         plan.lower_bound_sequences)
        self.assertGreater(plan.split_documents, 0)
        self.assertLess(plan.padding_fraction, 0.05)
        self.assertGreater(plan.contaminated_fraction, 0.5)

    def test_concatenate_requires_split_allowed(self):
        planner = SequencePackingPlanner(make_request(
            allow_split=False))
        with self.assertRaises(ValueError):
            planner.plan("concatenate_split")
        report = planner.check(
            "concatenate_split",
            SequencePackingContract(max_padding_fraction=0.1))
        self.assertFalse(report.passes)
        self.assertIsNone(report.plan)
        self.assertIn("splitting", report.violations[0])

    def test_oversize_document_split_into_chunks(self):
        request = make_request(lengths=(250,))
        for policy in PACKING_POLICIES:
            plan = SequencePackingPlanner(request).plan(policy)
            covered = sum(
                segment.length
                for sequence in plan.packed
                for segment in sequence.segments)
            self.assertEqual(covered, 250, policy)
            self.assertEqual(plan.split_documents, 1, policy)

    def test_separator_only_where_document_ends(self):
        request = make_request(lengths=(250, 40))
        plan = SequencePackingPlanner(request).plan(
            "concatenate_split")
        endings = [
            segment.ends_document
            for sequence in plan.packed
            for segment in sequence.segments]
        self.assertEqual(endings.count(True), 2)
        self.assertEqual(plan.separator_tokens, 2)

    def test_padding_and_utilization_accounting(self):
        request = make_request()
        for policy in PACKING_POLICIES:
            plan = SequencePackingPlanner(request).plan(policy)
            self.assertEqual(
                plan.capacity_tokens,
                plan.sequences * plan.sequence_length)
            self.assertAlmostEqual(
                plan.padding_fraction + plan.utilization,
                1.0, places=12)
            self.assertEqual(
                plan.excess_sequences,
                plan.sequences - plan.lower_bound_sequences)

    def test_lower_bound_uses_document_plus_separator(self):
        request = make_request(lengths=(99, 99))
        self.assertEqual(request.lower_bound_sequences, 2)
        request = make_request(lengths=(49, 49))
        self.assertEqual(request.lower_bound_sequences, 1)

    def test_zero_separator_packing(self):
        request = make_request(
            lengths=(50, 50), separator_tokens=0)
        plan = SequencePackingPlanner(request).plan("next_fit")
        self.assertEqual(plan.sequences, 1)
        self.assertEqual(plan.padding_tokens, 0)
        self.assertEqual(plan.separator_tokens, 0)


class ContractTests(unittest.TestCase):
    def test_contract_names_every_broken_bound(self):
        planner = SequencePackingPlanner(make_request())
        report = planner.check(
            "one_per_sequence",
            SequencePackingContract(
                max_padding_fraction=0.1,
                max_sequences=2,
                min_utilization=0.9))
        self.assertFalse(report.passes)
        self.assertEqual(len(report.violations), 3)

    def test_contamination_cap_isolates_baseline(self):
        planner = SequencePackingPlanner(make_request())
        choice = planner.compare(SequencePackingContract(
            max_contaminated_fraction=0.0))
        self.assertEqual(choice.chosen, "one_per_sequence")

    def test_streaming_contract_chooses_next_fit(self):
        lengths = [30] * 30 + [70] * 5
        planner = SequencePackingPlanner(make_request(
            lengths=lengths))
        choice = planner.compare(SequencePackingContract(
            require_order_preserved=True,
            max_peak_open_sequences=1,
            max_split_documents=0,
            max_padding_fraction=0.4))
        self.assertEqual(choice.chosen, "next_fit")

    def test_padding_target_chooses_concatenate(self):
        planner = SequencePackingPlanner(make_request(
            lengths=[30] * 30 + [70] * 10))
        choice = planner.compare(SequencePackingContract(
            max_padding_fraction=0.05,
            target_padding_fraction=0.0))
        self.assertEqual(choice.chosen, "concatenate_split")

    def test_no_passing_policy_chooses_none(self):
        planner = SequencePackingPlanner(make_request())
        choice = planner.compare(SequencePackingContract(
            max_padding_fraction=0.0,
            max_split_documents=0,
            max_contaminated_fraction=0.0))
        self.assertIsNone(choice.chosen)
        self.assertEqual(len(choice.reports), 6)


class AuditTests(unittest.TestCase):
    def test_clean_records_pass_for_every_policy(self):
        request = make_request(
            lengths=(30, 55, 70, 12, 90, 45, 45))
        for policy in PACKING_POLICIES:
            records = _clean_records(request, policy)
            audit = audit_packed_sequences(request, records)
            self.assertEqual(audit.verdict, "pass", policy)
            self.assertEqual(
                audit.documents_covered, 7, policy)
            self.assertEqual(
                audit.tokens_covered,
                request.document_tokens, policy)

    def test_single_document_flags_may_be_false(self):
        request = make_request(lengths=(40, 50))
        records = tuple(
            replace(r, position_ids_reset=False,
                    attention_isolated=False)
            for r in _clean_records(request, "one_per_sequence"))
        audit = audit_packed_sequences(request, records)
        self.assertEqual(audit.verdict, "pass")

    def test_full_sequence_padding_flag_may_be_false(self):
        request = make_request(lengths=(49, 49))
        records = tuple(
            replace(r, padding_labels_masked=False)
            for r in _clean_records(request, "next_fit"))
        audit = audit_packed_sequences(request, records)
        self.assertEqual(audit.verdict, "pass")

    def test_unrecorded_flags_read_unknown(self):
        request = make_request(lengths=(30, 30))
        records = tuple(
            replace(r, position_ids_reset=None)
            for r in _clean_records(request, "next_fit"))
        audit = audit_packed_sequences(request, records)
        self.assertEqual(audit.verdict, "unknown")
        self.assertEqual(audit.findings, ())

    def test_partial_records_read_unknown(self):
        request = make_request()
        records = _clean_records(request, "best_fit")[:1]
        audit = audit_packed_sequences(
            request, records, require_complete=False)
        self.assertEqual(audit.verdict, "unknown")

    def test_thin_evidence_reads_unknown(self):
        request = make_request(lengths=(40,))
        records = _clean_records(request, "next_fit")
        audit = audit_packed_sequences(
            request, records, min_records=5)
        self.assertEqual(audit.verdict, "unknown")

    def test_truncated_document_named(self):
        request = make_request(lengths=(80,))
        records = _clean_records(request, "next_fit")
        segment = replace(
            records[0].segments[0], length=60,
            separator_after=False)
        records = (replace(
            records[0], segments=(segment,),
            padding_tokens=40),)
        audit = audit_packed_sequences(request, records)
        self.assertEqual(audit.verdict, "fail")
        self.assertIn("truncated_document", kinds(audit))

    def test_missing_middle_named(self):
        request = make_request(lengths=(80,))
        records = _clean_records(request, "next_fit")
        segment = replace(
            records[0].segments[0], start_token=20,
            length=60)
        records = (replace(
            records[0], segments=(segment,),
            padding_tokens=39),)
        audit = audit_packed_sequences(request, records)
        self.assertIn("missing_tokens", kinds(audit))

    def test_duplicate_tokens_named(self):
        request = make_request(lengths=(40,))
        records = _clean_records(request, "next_fit")
        audit = audit_packed_sequences(
            request, records + (replace(records[0], index=1),))
        self.assertIn("duplicate_tokens", kinds(audit))

    def test_separator_faults_named(self):
        request = make_request(lengths=(30, 30))
        records = _clean_records(request, "next_fit")
        segment = replace(
            records[0].segments[0], separator_after=False)
        broken = (replace(
            records[0],
            segments=(segment, records[0].segments[1])),)
        audit = audit_packed_sequences(request, broken)
        self.assertIn("separator_missing", kinds(audit))

    def test_flag_faults_named(self):
        request = make_request(lengths=(30, 30))
        records = _clean_records(request, "next_fit")
        for changes, kind in (
                ({"position_ids_reset": False},
                 "position_not_reset"),
                ({"attention_isolated": False},
                 "cross_document_attention"),
                ({"padding_labels_masked": False},
                 "padding_labels_unmasked")):
            broken = (replace(records[0], **changes),)
            audit = audit_packed_sequences(request, broken)
            self.assertIn(kind, kinds(audit))

    def test_split_not_allowed_named(self):
        request = make_request(lengths=(60, 60))
        records = _clean_records(request, "concatenate_split")
        strict = replace(request, allow_split=False)
        audit = audit_packed_sequences(strict, records)
        self.assertIn("split_not_allowed", kinds(audit))

    def test_every_fault_kind_is_declared(self):
        for fault in FAULTS:
            if fault != "clean":
                self.assertIn(fault, PACKING_FINDING_KINDS)

    def test_injected_faults_detected(self):
        import random
        from agent_loop_runtime.sequence_packing_eval import (
            _fault_request,
        )
        rng = random.Random(3)
        for fault in FAULTS:
            request = _fault_request(rng)
            records = _clean_records(request)
            if fault == "clean":
                audit = audit_packed_sequences(request, records)
                self.assertEqual(audit.verdict, "pass")
                continue
            records, request, overrides = _inject(
                fault, request, records)
            audit = audit_packed_sequences(
                request, records, **overrides)
            self.assertEqual(audit.verdict, "fail", fault)
            self.assertIn(fault, kinds(audit), fault)


class EvalTests(unittest.TestCase):
    def test_seeded_eval_families_and_faults(self):
        report = run_sequence_packing_eval(seed=42,
                                           per_family=10)
        expected = {
            "isolated_padded_baseline": "one_per_sequence",
            "streaming_next_fit": "next_fit",
            "first_fit_probe_budget": "first_fit",
            "best_fit_tight_packing": "best_fit",
            "decreasing_offline_packing":
                "first_fit_decreasing",
            "concatenate_zero_padding": "concatenate_split",
        }
        for family, policy in expected.items():
            self.assertEqual(
                report["families"][family]["chosen_counts"],
                {policy: 10}, family)
        self.assertEqual(report["fault_detected"], 200)
        self.assertEqual(report["fault_trials"], 200)
        self.assertEqual(report["fault_rate"], 1.0)
        self.assertEqual(report["near_miss_passed"], 60)
        self.assertEqual(report["near_miss_trials"], 60)
        self.assertEqual(len(NEAR_MISSES), 6)

    def test_eval_is_deterministic(self):
        first = run_sequence_packing_eval(seed=11, per_family=3)
        second = run_sequence_packing_eval(seed=11, per_family=3)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
