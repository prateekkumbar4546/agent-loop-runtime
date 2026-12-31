import unittest
from dataclasses import replace

from agent_loop_runtime import (
    RankReport,
    TPShardContract,
    TPShardPlanner,
    TPShardRequest,
    verify_rank_reports,
)
from agent_loop_runtime.tp_shard_eval import run_tp_shard_eval


def req(heads=32, degree=4, **kw):
    return TPShardRequest(kv_heads=heads, tp_degree=degree, **kw)


def clean_reports(plan, epoch=3):
    return [
        RankReport(
            rank=s.rank, epoch=epoch,
            head_ids=tuple(s.head_ids),
            checksums={h: f"head{h}-v1" for h in s.head_ids},
            seq_lens={"seq0": 4096, "seq1": 1024})
        for s in plan.ranks
    ]


class TestPlanning(unittest.TestCase):
    def setUp(self):
        self.planner = TPShardPlanner()

    def test_divisible_uneven_is_even(self):
        plan = self.planner.plan(req(), "uneven")
        self.assertEqual([r.slots for r in plan.ranks],
                         [8, 8, 8, 8])
        self.assertEqual(plan.load_imbalance, 1.0)
        self.assertEqual(plan.idle_ranks, 0)

    def test_contiguous_head_ranges(self):
        plan = self.planner.plan(req(17, 4), "uneven")
        self.assertEqual(plan.ranks[0].head_ids,
                         (0, 1, 2, 3, 4))
        self.assertEqual(plan.ranks[3].head_ids, (13, 14, 15, 16))

    def test_uneven_sizes_differ_by_at_most_one(self):
        for heads in range(1, 40):
            for degree in (2, 3, 4, 6, 8):
                plan = self.planner.plan(
                    req(heads, degree), "uneven")
                sizes = [r.slots for r in plan.ranks]
                self.assertLessEqual(max(sizes) - min(sizes), 1)
                self.assertEqual(sum(sizes), heads)

    def test_interleaved_placement(self):
        plan = self.planner.plan(
            req(8, 4, placement="interleaved"), "uneven")
        self.assertEqual(plan.ranks[1].head_ids, (1, 5))

    def test_gqa_uneven_leaves_idle_ranks(self):
        plan = self.planner.plan(req(4, 8), "uneven")
        self.assertEqual(plan.idle_ranks, 4)
        self.assertEqual(plan.load_imbalance, 2.0)

    def test_pad_adds_dummy_slots(self):
        plan = self.planner.plan(req(17, 4), "pad")
        self.assertEqual(plan.dummy_slots, 3)
        self.assertEqual([r.slots for r in plan.ranks],
                         [5, 5, 5, 5])
        self.assertAlmostEqual(plan.wasted_slot_fraction,
                               3 / 20)
        self.assertEqual(plan.load_imbalance, 1.0)

    def test_pad_dummy_only_rank_is_idle(self):
        plan = self.planner.plan(req(4, 8), "pad")
        self.assertEqual(plan.idle_ranks, 4)
        self.assertEqual(plan.wasted_slot_fraction, 0.5)

    def test_replicate_fills_with_copies(self):
        plan = self.planner.plan(req(4, 8), "replicate")
        self.assertEqual(plan.replicated_copies, 4)
        self.assertEqual(plan.replication_overhead_fraction,
                         1.0)
        self.assertEqual(plan.idle_ranks, 0)
        self.assertEqual(plan.planned_copies(),
                         {0: 2, 1: 2, 2: 2, 3: 2})

    def test_replicate_lowest_heads_first(self):
        plan = self.planner.plan(req(6, 4), "replicate")
        self.assertEqual(plan.ranks[2].head_ids, (4, 5))
        self.assertEqual(plan.ranks[3].head_ids, (0, 1))
        self.assertEqual(plan.ranks[3].replicated_head_ids, (0, 1))
        self.assertEqual(
            sum(len(r.replicated_head_ids) for r in plan.ranks),
            2)
        self.assertEqual(plan.planned_copies()[0], 2)
        self.assertEqual(plan.planned_copies()[5], 1)

    def test_replicate_single_head(self):
        plan = self.planner.plan(req(1, 4), "replicate")
        self.assertEqual(plan.replicated_copies, 3)
        self.assertEqual(plan.replication_overhead_fraction,
                         3.0)

    def test_no_extra_when_divisible(self):
        for policy in ("pad", "replicate"):
            plan = self.planner.plan(req(), policy)
            self.assertEqual(plan.dummy_slots, 0)
            self.assertEqual(plan.replicated_copies, 0)
            self.assertEqual(plan.total_bytes_ratio, 1.0)

    def test_kv_bytes_accounting(self):
        plan = self.planner.plan(
            req(4, 8, layers=32, head_dim=128, dtype_bytes=2,
                tokens=16384), "replicate")
        per_head = 2 * 32 * 128 * 2 * 16384
        self.assertEqual(plan.max_rank_kv_bytes, per_head)
        self.assertEqual(plan.total_kv_bytes, 8 * per_head)
        self.assertEqual(plan.ideal_total_kv_bytes,
                         4 * per_head)
        self.assertEqual(plan.total_bytes_ratio, 2.0)

    def test_zero_tokens_ratio_still_prices_copies(self):
        plan = self.planner.plan(req(4, 8), "replicate")
        self.assertEqual(plan.total_kv_bytes, 0)
        self.assertEqual(plan.total_bytes_ratio, 2.0)

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            self.planner.plan(req(), "scatter")

    def test_bad_request_rejected(self):
        for kw in ({"kv_heads": 0, "tp_degree": 4},
                   {"kv_heads": 4, "tp_degree": 0},
                   {"kv_heads": 4.5, "tp_degree": 4},
                   {"kv_heads": True, "tp_degree": 4},
                   {"kv_heads": 4, "tp_degree": 4,
                    "placement": "random"},
                   {"kv_heads": 4, "tp_degree": 4,
                    "tokens": -1}):
            with self.assertRaises(ValueError):
                TPShardRequest(**kw)


class TestContractAndChoice(unittest.TestCase):
    def test_empty_contract_rejected(self):
        with self.assertRaises(ValueError):
            TPShardContract()

    def test_bad_bound_rejected(self):
        with self.assertRaises(ValueError):
            TPShardContract(max_load_imbalance=-1.0)
        with self.assertRaises(ValueError):
            TPShardContract(max_idle_ranks=-1)

    def test_broken_bounds_named(self):
        planner = TPShardPlanner(contract=TPShardContract(
            max_load_imbalance=1.10, max_idle_ranks=0))
        report = planner.evaluate(req(4, 8))
        self.assertEqual(
            report.by_policy("uneven").broken_bounds,
            ("max_load_imbalance", "max_idle_ranks"))
        self.assertTrue(report.by_policy("replicate").passed)

    def test_choose_none_when_none_pass(self):
        planner = TPShardPlanner(contract=TPShardContract(
            max_load_imbalance=1.25,
            max_wasted_slot_fraction=0.10,
            max_replication_overhead_fraction=0.50,
            max_idle_ranks=0))
        choice = planner.choose_policy(req(4, 8))
        self.assertIsNone(choice.policy)

    def test_choose_prefers_balanced_then_less_waste(self):
        planner = TPShardPlanner(contract=TPShardContract(
            max_load_imbalance=1.10,
            max_wasted_slot_fraction=0.50,
            max_replication_overhead_fraction=0.50,
            max_idle_ranks=0))
        choice = planner.choose_policy(req(17, 4))
        self.assertEqual(choice.policy, "replicate")

    def test_choose_uneven_when_it_passes_clean(self):
        planner = TPShardPlanner(contract=TPShardContract(
            max_load_imbalance=1.25, max_idle_ranks=0))
        choice = planner.choose_policy(req(40, 6))
        self.assertEqual(choice.policy, "uneven")


class TestVerify(unittest.TestCase):
    def setUp(self):
        self.planner = TPShardPlanner()
        self.plan = self.planner.plan(req(6, 4), "replicate")
        self.reports = clean_reports(self.plan)

    def verify(self, reports, **kw):
        return verify_rank_reports(
            self.plan, reports, expected_epoch=3, **kw)

    def test_clean_passes(self):
        result = self.verify(self.reports)
        self.assertEqual(result.verdict, "pass")
        self.assertEqual(result.violations, ())
        self.assertEqual(result.replicated_heads_checked, 2)
        self.assertEqual(result.sequences_checked, 2)

    def test_thin_evidence_unknown(self):
        reports = [replace(r, seq_lens={})
                   for r in self.reports]
        result = self.verify(reports, min_sequences=2)
        self.assertEqual(result.verdict, "unknown")

    def test_violation_beats_thin_evidence(self):
        reports = [replace(r, seq_lens={})
                   for r in self.reports]
        reports[0] = replace(reports[0], epoch=2)
        result = self.verify(reports, min_sequences=2)
        self.assertEqual(result.verdict, "fail")

    def test_stale_epoch_named(self):
        reports = list(self.reports)
        reports[1] = replace(reports[1], epoch=2)
        result = self.verify(reports)
        self.assertEqual(result.verdict, "fail")
        self.assertTrue(any(
            v.startswith("stale_epoch:rank1")
            for v in result.violations))

    def test_missing_rank_named(self):
        result = self.verify(self.reports[:3])
        self.assertIn("missing_rank_report:3",
                      result.violations)

    def test_duplicate_rank_named(self):
        result = self.verify(self.reports + [self.reports[0]])
        self.assertIn("duplicate_rank_report:0",
                      result.violations)

    def test_unknown_rank_named(self):
        extra = replace(self.reports[0], rank=9)
        result = self.verify(self.reports + [extra])
        self.assertIn("unknown_rank:9", result.violations)

    def test_head_dropped_is_gap_and_mismatch(self):
        reports = list(self.reports)
        target = reports[2]
        dropped = target.head_ids[0]
        checksums = dict(target.checksums)
        checksums.pop(dropped)
        reports[2] = replace(
            target,
            head_ids=tuple(
                h for h in target.head_ids if h != dropped),
            checksums=checksums)
        result = self.verify(reports)
        self.assertEqual(result.verdict, "fail")
        self.assertTrue(any(
            v.startswith("head_set_mismatch:rank2")
            for v in result.violations))

    def test_head_gap_when_only_copy_dropped(self):
        plan = self.planner.plan(req(8, 4), "uneven")
        reports = clean_reports(plan)
        target = reports[0]
        checksums = dict(target.checksums)
        checksums.pop(0)
        reports[0] = replace(
            target, head_ids=(1,), checksums=checksums)
        result = verify_rank_reports(
            plan, reports, expected_epoch=3)
        self.assertIn("head_gap:0", result.violations)

    def test_replica_checksum_mismatch_named(self):
        reports = list(self.reports)
        holder = next(
            i for i, r in enumerate(reports) if 0 in r.head_ids)
        checksums = dict(reports[holder].checksums)
        checksums[0] = "stale-copy"
        reports[holder] = replace(
            reports[holder], checksums=checksums)
        result = self.verify(reports)
        self.assertIn("replica_checksum_mismatch:head0",
                      result.violations)

    def test_unique_head_checksum_not_compared(self):
        # Stated limit: a unique head has no second copy to
        # disagree with, so its checksum is not audited.
        reports = list(self.reports)
        holder = next(
            i for i, r in enumerate(reports) if 5 in r.head_ids)
        checksums = dict(reports[holder].checksums)
        checksums[5] = "anything"
        reports[holder] = replace(
            reports[holder], checksums=checksums)
        self.assertEqual(self.verify(reports).verdict, "pass")

    def test_missing_checksum_named(self):
        reports = list(self.reports)
        checksums = dict(reports[0].checksums)
        checksums.pop(reports[0].head_ids[0])
        reports[0] = replace(reports[0], checksums=checksums)
        result = self.verify(reports)
        self.assertTrue(any(
            v.startswith("missing_checksum:rank0")
            for v in result.violations))

    def test_seq_len_divergence_named(self):
        reports = list(self.reports)
        seq_lens = dict(reports[1].seq_lens)
        seq_lens["seq0"] += 1
        reports[1] = replace(reports[1], seq_lens=seq_lens)
        result = self.verify(reports)
        self.assertTrue(any(
            v.startswith("seq_len_divergence:seq0")
            for v in result.violations))

    def test_seq_missing_on_rank_named(self):
        reports = list(self.reports)
        seq_lens = dict(reports[1].seq_lens)
        seq_lens.pop("seq1")
        reports[1] = replace(reports[1], seq_lens=seq_lens)
        result = self.verify(reports)
        self.assertTrue(any(
            v.startswith("seq_missing_on_ranks:seq1")
            for v in result.violations))

    def test_duplicate_head_on_rank_named(self):
        reports = list(self.reports)
        reports[0] = replace(
            reports[0],
            head_ids=reports[0].head_ids
            + (reports[0].head_ids[0],))
        result = self.verify(reports)
        self.assertIn("duplicate_head_on_rank:0",
                      result.violations)

    def test_unknown_head_named(self):
        reports = list(self.reports)
        checksums = dict(reports[0].checksums)
        checksums[99] = "x"
        reports[0] = replace(
            reports[0],
            head_ids=reports[0].head_ids + (99,),
            checksums=checksums)
        result = self.verify(reports)
        self.assertIn("unknown_head:99", result.violations)

    def test_bad_report_rejected(self):
        with self.assertRaises(ValueError):
            RankReport(rank=-1, epoch=1)
        with self.assertRaises(ValueError):
            RankReport(rank=0, epoch=1,
                       seq_lens={"seq0": -5})


class TestEval(unittest.TestCase):
    def test_seeded_eval_shapes(self):
        report = run_tp_shard_eval(seed=42, per_family=10)
        families = report["families"]
        self.assertEqual(
            families["divisible_mha"]["chosen_none_fraction"],
            0.0)
        self.assertEqual(
            families["gqa_few_kv_heads"]
            ["chosen_none_fraction"], 1.0)
        self.assertEqual(
            families["mqa_single_head"]
            ["chosen_none_fraction"], 1.0)
        self.assertEqual(
            families["gqa_few_kv_heads"]["policies"]["uneven"]
            ["mean_idle_ranks"], 4.0)
        faults = report["fault_injection"]
        self.assertEqual(faults["clean"]["failed_fraction"],
                         0.0)
        for fault, data in faults.items():
            if fault != "clean":
                self.assertEqual(data["failed_fraction"], 1.0,
                                 fault)

    def test_eval_deterministic(self):
        self.assertEqual(run_tp_shard_eval(seed=7, per_family=3),
                         run_tp_shard_eval(seed=7, per_family=3))


if __name__ == "__main__":
    unittest.main()
