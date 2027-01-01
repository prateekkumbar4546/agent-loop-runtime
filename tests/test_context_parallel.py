import math
import unittest
from dataclasses import replace

from agent_loop_runtime.context_parallel import (
    CONTEXT_PARALLEL_FINDING_KINDS,
    CONTEXT_PARALLEL_POLICIES,
    AttentionPartial,
    ContextParallelContract,
    ContextParallelMergeRecord,
    ContextParallelPlanner,
    ContextParallelRequest,
    ContextParallelStepRecord,
    audit_context_parallel_steps,
    merge_attention_partials,
    partial_from_logits,
)
from agent_loop_runtime.context_parallel_eval import (
    _clean_records,
    run_context_parallel_eval,
)


def make_request(**overrides):
    values = dict(
        seq_len=131072,
        cp_size=8,
        num_layers=32,
        kv_heads=8,
        head_dim=128,
        compute_pairs_per_second=5.0e11,
        bandwidth_bytes_per_second=200.0e9,
        activation_bytes_per_token_per_layer=4096,
        range_overhead_seconds=2e-6,
    )
    values.update(overrides)
    return ContextParallelRequest(**values)


class ValidationTests(unittest.TestCase):
    def test_request_validation(self):
        with self.assertRaises(ValueError):
            make_request(seq_len=0)
        with self.assertRaises(ValueError):
            make_request(cp_size=0)
        with self.assertRaises(ValueError):
            make_request(seq_len=4, cp_size=8)
        with self.assertRaises(ValueError):
            make_request(num_layers=0)
        with self.assertRaises(ValueError):
            make_request(kv_heads=True)
        with self.assertRaises(ValueError):
            make_request(compute_pairs_per_second=0)
        with self.assertRaises(ValueError):
            make_request(bandwidth_bytes_per_second=-1)
        with self.assertRaises(ValueError):
            make_request(causal="yes")
        with self.assertRaises(ValueError):
            make_request(latency_seconds=float("inf"))
        with self.assertRaises(ValueError):
            make_request(striped_block_tokens=0)

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            ContextParallelPlanner(make_request()).plan(
                "ulysses")

    def test_striped_needs_enough_blocks(self):
        request = make_request(
            seq_len=4096, striped_block_tokens=1024)
        with self.assertRaises(ValueError):
            ContextParallelPlanner(request).plan("striped")

    def test_empty_contract_rejected(self):
        with self.assertRaises(ValueError):
            ContextParallelContract()

    def test_contract_bounds_validated(self):
        with self.assertRaises(ValueError):
            ContextParallelContract(max_imbalance_ratio=0.5)
        with self.assertRaises(ValueError):
            ContextParallelContract(min_utilisation=1.5)
        with self.assertRaises(ValueError):
            ContextParallelContract(max_masked_steps=-1)
        with self.assertRaises(ValueError):
            ContextParallelContract(max_step_seconds=0)


class PartitionTests(unittest.TestCase):
    def test_ranges_partition_sequence_every_policy(self):
        request = make_request(seq_len=100003)
        planner = ContextParallelPlanner(request)
        for policy in CONTEXT_PARALLEL_POLICIES:
            plan = planner.plan(policy)
            covered = sorted(
                position
                for rank in plan.ranks
                for start, end in rank.ranges
                for position in (start, end))
            spans = sorted(
                span for rank in plan.ranks
                for span in rank.ranges)
            self.assertEqual(spans[0][0], 0, policy)
            self.assertEqual(spans[-1][1], 100003, policy)
            for (_, end), (next_start, _) in zip(
                    spans, spans[1:]):
                self.assertEqual(end, next_start, policy)
            self.assertEqual(
                sum(rank.tokens for rank in plan.ranks),
                100003, policy)
            self.assertTrue(covered)

    def test_contiguous_ranges_in_order(self):
        plan = ContextParallelPlanner(
            make_request(seq_len=800, cp_size=8)).plan(
                "contiguous")
        self.assertEqual(
            [rank.ranges for rank in plan.ranks],
            [((index * 100, index * 100 + 100),)
             for index in range(8)])
        self.assertEqual(
            [rank.first_position for rank in plan.ranks],
            [index * 100 for index in range(8)])

    def test_zigzag_pairs_early_with_late(self):
        plan = ContextParallelPlanner(
            make_request(seq_len=1600, cp_size=8)).plan(
                "zigzag")
        self.assertEqual(plan.ranks[0].ranges,
                         ((0, 100), (1500, 1600)))
        self.assertEqual(plan.ranks[7].ranges,
                         ((700, 800), (800, 900)))

    def test_striped_deals_blocks_round_robin(self):
        plan = ContextParallelPlanner(make_request(
            seq_len=800, cp_size=4,
            striped_block_tokens=100)).plan("striped")
        self.assertEqual(plan.ranks[1].ranges,
                         ((100, 200), (500, 600)))


class PairAccountingTests(unittest.TestCase):
    def test_causal_total_pairs_policy_independent(self):
        request = make_request(seq_len=100003)
        expected = 100003 * 100004 // 2
        planner = ContextParallelPlanner(request)
        for policy in CONTEXT_PARALLEL_POLICIES:
            self.assertEqual(
                planner.plan(policy).total_pairs, expected,
                policy)

    def test_noncausal_total_pairs(self):
        request = make_request(seq_len=8192, causal=False)
        planner = ContextParallelPlanner(request)
        for policy in CONTEXT_PARALLEL_POLICIES:
            self.assertEqual(
                planner.plan(policy).total_pairs,
                8192 * 8192, policy)

    def test_contiguous_causal_imbalance(self):
        plan = ContextParallelPlanner(
            make_request()).plan("contiguous")
        self.assertAlmostEqual(plan.imbalance_ratio, 1.875, places=3)
        self.assertAlmostEqual(plan.utilisation, 1 / 1.875, places=3)
        self.assertLess(plan.ranks[0].pairs,
                        plan.ranks[-1].pairs)

    def test_zigzag_balances_causal_pairs_exactly(self):
        plan = ContextParallelPlanner(
            make_request()).plan("zigzag")
        self.assertEqual(
            len({rank.pairs for rank in plan.ranks}), 1)
        self.assertAlmostEqual(plan.imbalance_ratio, 1.0)
        self.assertEqual(plan.masked_steps, 0)

    def test_contiguous_masked_steps_counted(self):
        plan = ContextParallelPlanner(
            make_request()).plan("contiguous")
        # Rank r is fully masked by shards after its own:
        # 7 + 6 + ... + 0 steps across ranks.
        self.assertEqual(plan.masked_steps, 28)
        self.assertEqual(plan.ranks[0].masked_steps, 7)
        self.assertEqual(plan.ranks[-1].masked_steps, 0)
        self.assertGreater(plan.masked_forward_bytes, 0)

    def test_noncausal_has_no_masked_steps(self):
        plan = ContextParallelPlanner(
            make_request(causal=False)).plan("contiguous")
        self.assertEqual(plan.masked_steps, 0)
        self.assertAlmostEqual(plan.imbalance_ratio, 1.0)

    def test_step_pairs_sum_to_rank_pairs(self):
        planner = ContextParallelPlanner(make_request())
        for policy in CONTEXT_PARALLEL_POLICIES:
            for rank in planner.plan(policy).ranks:
                self.assertEqual(
                    sum(rank.step_pairs), rank.pairs)
                self.assertEqual(
                    len(rank.step_pairs), 8)
                self.assertEqual(
                    sorted(rank.step_kv_ranks),
                    list(range(8)))

    def test_small_case_pairs_by_hand(self):
        # Four positions, two ranks, contiguous. Rank 0
        # queries 0,1 attend 1 then 2 keys in its own
        # shard and none in shard 1. Rank 1 queries 2,3
        # attend both keys of shard 0 and 1 then 2 of
        # its own.
        plan = ContextParallelPlanner(make_request(
            seq_len=4, cp_size=2, num_layers=1)).plan(
                "contiguous")
        self.assertEqual(plan.ranks[0].step_pairs, (3, 0))
        self.assertEqual(plan.ranks[1].step_pairs, (3, 4))
        self.assertEqual(plan.total_pairs, 10)


class CommunicationAndMemoryTests(unittest.TestCase):
    def test_sent_bytes_recompute(self):
        request = make_request()
        plan = ContextParallelPlanner(request).plan("zigzag")
        shard_tokens = 131072 // 8
        expected = (
            7 * shard_tokens
            * request.kv_bytes_per_token_per_layer
            * request.num_layers)
        self.assertEqual(plan.max_sent_bytes_per_rank,
                         expected)
        self.assertEqual(plan.exchanges_per_rank, 7)
        for rank in plan.ranks:
            self.assertEqual(rank.sent_bytes, expected)

    def test_single_rank_sends_nothing(self):
        plan = ContextParallelPlanner(
            make_request(cp_size=1)).plan("contiguous")
        self.assertEqual(plan.max_sent_bytes_per_rank, 0)
        self.assertEqual(plan.exchanges_per_rank, 0)
        self.assertEqual(plan.masked_steps, 0)
        self.assertAlmostEqual(plan.imbalance_ratio, 1.0)

    def test_peak_bytes_split(self):
        request = make_request()
        plan = ContextParallelPlanner(request).plan("zigzag")
        tokens = 131072 // 8
        resident = (tokens
                    * request.kv_bytes_per_token_per_layer
                    * request.num_layers)
        ring_buffer = (
            2 * tokens
            * request.kv_bytes_per_token_per_layer)
        activations = tokens * request.num_layers * 4096
        self.assertEqual(
            plan.peak_bytes_per_rank,
            resident + ring_buffer + activations)

    def test_slow_link_exposes_communication(self):
        fast = ContextParallelPlanner(
            make_request()).plan("zigzag")
        slow = ContextParallelPlanner(make_request(
            bandwidth_bytes_per_second=10.0e9)).plan(
                "zigzag")
        self.assertGreater(slow.exposed_seconds,
                           fast.exposed_seconds)
        self.assertGreater(slow.step_seconds,
                           fast.step_seconds)

    def test_zigzag_step_beats_contiguous_causal(self):
        planner = ContextParallelPlanner(make_request())
        self.assertLess(
            planner.plan("zigzag").step_seconds,
            planner.plan("contiguous").step_seconds)
        self.assertGreater(
            planner.plan("contiguous").barrier_idle_seconds,
            0)

    def test_range_overhead_prices_fragmentation(self):
        planner = ContextParallelPlanner(make_request())
        striped = planner.plan("striped")
        zigzag = planner.plan("zigzag")
        self.assertGreater(
            striped.ranks[0].range_overhead_seconds,
            zigzag.ranks[0].range_overhead_seconds)
        free = ContextParallelPlanner(make_request(
            range_overhead_seconds=0.0)).plan("striped")
        self.assertLess(free.step_seconds,
                        striped.step_seconds)


class ContractTests(unittest.TestCase):
    def test_imbalance_contract_rejects_contiguous(self):
        planner = ContextParallelPlanner(make_request())
        contract = ContextParallelContract(
            max_imbalance_ratio=1.35, max_masked_steps=0)
        self.assertFalse(
            planner.check("contiguous", contract).passes)
        self.assertTrue(
            planner.check("zigzag", contract).passes)
        violations = planner.check(
            "contiguous", contract).violations
        self.assertEqual(len(violations), 2)

    def test_compare_picks_zigzag_causal(self):
        choice = ContextParallelPlanner(
            make_request()).compare(
                ContextParallelContract(
                    max_imbalance_ratio=1.35,
                    max_masked_steps=0))
        self.assertEqual(choice.chosen, "zigzag")
        self.assertEqual(len(choice.reports), 3)

    def test_compare_picks_contiguous_noncausal(self):
        # Every cut balances non causal pairs, so the
        # range overhead makes one range per rank win.
        choice = ContextParallelPlanner(
            make_request(causal=False)).compare(
                ContextParallelContract(
                    max_imbalance_ratio=1.35,
                    max_masked_steps=0))
        self.assertEqual(choice.chosen, "contiguous")

    def test_compare_none_when_nothing_passes(self):
        choice = ContextParallelPlanner(
            make_request()).compare(
                ContextParallelContract(
                    max_step_seconds=1e-9))
        self.assertIsNone(choice.chosen)

    def test_each_bound_names_a_violation(self):
        planner = ContextParallelPlanner(make_request())
        contract = ContextParallelContract(
            min_utilisation=0.99,
            max_sent_bytes_per_rank=1,
            max_peak_bytes_per_rank=1)
        report = planner.check("contiguous", contract)
        self.assertFalse(report.passes)
        self.assertEqual(len(report.violations), 3)


class MergeTests(unittest.TestCase):
    def test_merge_matches_direct_softmax(self):
        logits = (1.0, 3.0, -1.0, 2.0)
        values = ((1.0, 0.0), (0.0, 2.0),
                  (3.0, 1.0), (-1.0, 1.0))
        whole = merge_attention_partials(
            [partial_from_logits(logits, values)])
        split = merge_attention_partials([
            partial_from_logits(logits[:2], values[:2]),
            partial_from_logits(logits[2:], values[2:]),
        ])
        for left, right in zip(whole.output, split.output):
            self.assertAlmostEqual(left, right, places=12)
        self.assertAlmostEqual(
            whole.logsumexp, split.logsumexp, places=12)

    def test_merge_is_not_output_average(self):
        partials = [
            partial_from_logits((5.0,), ((10.0,),)),
            partial_from_logits((-5.0,), ((0.0,),)),
        ]
        merged = merge_attention_partials(partials)
        self.assertGreater(merged.output[0], 9.9)
        self.assertNotAlmostEqual(merged.output[0], 5.0,
                                  places=3)

    def test_masked_partial_merges_as_identity(self):
        live = partial_from_logits((1.0, 2.0),
                                   ((1.0,), (3.0,)))
        merged = merge_attention_partials([
            partial_from_logits((), (), width=1), live])
        alone = merge_attention_partials([live])
        self.assertAlmostEqual(
            merged.output[0], alone.output[0], places=12)
        self.assertAlmostEqual(
            merged.logsumexp, alone.logsumexp, places=12)

    def test_all_masked_merge(self):
        merged = merge_attention_partials([
            partial_from_logits((), (), width=2),
            partial_from_logits((), (), width=2)])
        self.assertEqual(merged.output, (0.0, 0.0))
        self.assertEqual(merged.logsumexp, -math.inf)
        self.assertEqual(merged.sum_exp, 0.0)

    def test_partial_validation(self):
        with self.assertRaises(ValueError):
            AttentionPartial(1.0, 0.0, (0.0,))
        with self.assertRaises(ValueError):
            AttentionPartial(-math.inf, 1.0, (0.0,))
        with self.assertRaises(ValueError):
            AttentionPartial(-math.inf, 0.0, (1.0,))
        with self.assertRaises(ValueError):
            AttentionPartial(1.0, -1.0, (0.0,))
        with self.assertRaises(ValueError):
            partial_from_logits((), ())
        with self.assertRaises(ValueError):
            partial_from_logits((1.0,), ((1.0,), (2.0,)))
        with self.assertRaises(ValueError):
            merge_attention_partials([])
        with self.assertRaises(ValueError):
            merge_attention_partials([
                partial_from_logits((1.0,), ((1.0, 2.0),)),
                partial_from_logits((1.0,), ((1.0,),)),
            ])


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.request = make_request()
        _, self.records, self.merges = _clean_records(
            self.request)

    def audit(self, records=None, merges=None, **kwargs):
        return audit_context_parallel_steps(
            self.request, "contiguous",
            self.records if records is None else records,
            self.merges if merges is None else merges,
            **kwargs)

    def kinds(self, audit):
        return {finding.kind for finding in audit.findings}

    def test_clean_records_pass(self):
        audit = self.audit()
        self.assertEqual(audit.verdict, "pass")
        self.assertEqual(audit.findings, ())
        self.assertEqual(audit.records_checked, 64)
        self.assertEqual(audit.merges_checked, 8)

    def test_clean_zigzag_records_pass(self):
        _, records, merges = _clean_records(
            self.request, policy="zigzag")
        audit = audit_context_parallel_steps(
            self.request, "zigzag", records, merges)
        self.assertEqual(audit.verdict, "pass")

    def test_thin_evidence_is_unknown(self):
        # Clean records, but fewer than the caller stated
        # minimum, read unknown rather than pass.
        audit = self.audit(min_records=1000)
        self.assertEqual(audit.verdict, "unknown")
        self.assertEqual(audit.findings, ())

    def test_missing_and_duplicate_steps(self):
        records = list(self.records)
        records.append(records[0])
        del records[5]
        audit = self.audit(records=records)
        self.assertEqual(audit.verdict, "fail")
        self.assertIn("duplicate_step", self.kinds(audit))
        self.assertIn("missing_step", self.kinds(audit))

    def test_wrong_kv_rank_and_pairs_and_bytes(self):
        records = list(self.records)
        index = next(
            i for i, record in enumerate(records)
            if record.rank == 3 and record.step == 2)
        records[index] = replace(
            records[index], kv_rank=0,
            claimed_pairs=records[index].claimed_pairs + 1,
            claimed_sent_bytes=(
                records[index].claimed_sent_bytes + 1))
        audit = self.audit(records=records)
        self.assertTrue(
            {"wrong_kv_rank", "wrong_pairs",
             "wrong_sent_bytes"} <= self.kinds(audit))

    def test_masked_step_claiming_pairs(self):
        records = list(self.records)
        index = next(
            i for i, record in enumerate(records)
            if record.rank == 0 and record.step == 1)
        records[index] = replace(records[index],
                                 claimed_pairs=5)
        audit = self.audit(records=records)
        self.assertIn("masked_step_pairs",
                      self.kinds(audit))
        self.assertNotIn("wrong_pairs", self.kinds(audit))

    def test_position_offset_reset_named(self):
        records = list(self.records)
        index = next(
            i for i, record in enumerate(records)
            if record.rank == 3 and record.step == 0)
        records[index] = replace(
            records[index], claimed_first_position=0)
        audit = self.audit(records=records)
        self.assertIn("position_offset_reset",
                      self.kinds(audit))

    def test_unknown_rank_and_step(self):
        records = list(self.records)
        records[0] = replace(records[0], rank=99)
        records[1] = replace(records[1], step=99)
        audit = self.audit(records=records)
        self.assertIn("unknown_rank", self.kinds(audit))
        self.assertIn("unknown_step", self.kinds(audit))

    def test_averaged_merge_caught(self):
        merges = list(self.merges)
        live = [partial for partial in merges[1].partials
                if partial.sum_exp > 0.0]
        averaged = tuple(
            sum(partial.weighted_value[col]
                / partial.sum_exp for partial in live)
            / len(live) for col in range(2))
        merges[1] = replace(merges[1],
                            claimed_output=averaged)
        audit = self.audit(merges=merges)
        self.assertIn("merge_output_mismatch",
                      self.kinds(audit))

    def test_merge_logsumexp_and_empty_and_duplicate(self):
        merges = list(self.merges)
        merges[0] = replace(
            merges[0],
            claimed_logsumexp=merges[0].claimed_logsumexp
            + 1.0)
        merges[1] = replace(merges[1], partials=())
        merges.append(merges[2])
        audit = self.audit(merges=merges)
        self.assertTrue(
            {"merge_logsumexp_mismatch",
             "empty_merge_partials",
             "duplicate_merge"} <= self.kinds(audit))

    def test_record_validation(self):
        with self.assertRaises(ValueError):
            ContextParallelStepRecord(0, 0, 0, -1, 0, 0)
        with self.assertRaises(ValueError):
            ContextParallelMergeRecord(
                0, (), (0.0,), float("nan"))

    def test_finding_kinds_are_declared(self):
        self.assertEqual(
            len(CONTEXT_PARALLEL_FINDING_KINDS),
            len(set(CONTEXT_PARALLEL_FINDING_KINDS)))


class EvalTests(unittest.TestCase):
    def test_seeded_eval(self):
        report = run_context_parallel_eval(
            seed=42, per_family=10)
        self.assertEqual(report["fault_rate"], 1.0)
        self.assertEqual(report["fault_trials"], 160)
        families = report["families"]
        self.assertEqual(
            families["long_causal"]["chosen_counts"],
            {"zigzag": 10})
        self.assertEqual(
            families["noncausal_encoder"]["chosen_counts"],
            {"contiguous": 10})
        self.assertAlmostEqual(
            families["long_causal"]["mean_imbalance"]
            ["contiguous"], 1.875, places=3)
        self.assertLess(
            families["long_causal"]
            ["mean_step_seconds_chosen"],
            families["long_causal"]
            ["mean_step_seconds_contiguous"])

    def test_eval_rejects_empty(self):
        with self.assertRaises(ValueError):
            run_context_parallel_eval(per_family=0)


if __name__ == "__main__":
    unittest.main()
