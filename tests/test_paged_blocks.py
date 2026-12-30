import unittest

from agent_loop_runtime.paged_blocks import (
    BlockAllocationError,
    BlockOperation,
    PagedBlockContract,
    PagedBlockManager,
    PagedBlockPlanner,
)
from agent_loop_runtime.paged_blocks_eval import (
    format_report,
    run_paged_blocks_eval,
)


def manager(mode="copy_on_write", total_blocks=64, block_tokens=16):
    return PagedBlockManager(
        total_blocks=total_blocks, block_tokens=block_tokens, mode=mode)


class ManagerValidationTests(unittest.TestCase):
    def test_rejects_bad_pool_and_mode(self):
        with self.assertRaises(ValueError):
            PagedBlockManager(total_blocks=0)
        with self.assertRaises(ValueError):
            PagedBlockManager(total_blocks=8, block_tokens=0)
        with self.assertRaises(ValueError):
            PagedBlockManager(total_blocks=8, mode="share_everything")
        with self.assertRaises(ValueError):
            PagedBlockManager(total_blocks=True)

    def test_rejects_bad_tokens(self):
        m = manager()
        with self.assertRaises(ValueError):
            m.create("a", [1, -1])
        with self.assertRaises(ValueError):
            m.create("a", "abc")
        with self.assertRaises(ValueError):
            m.create("a", [True])
        with self.assertRaises(ValueError):
            m.create("", [1])

    def test_duplicate_and_unknown_sequences(self):
        m = manager()
        m.create("a", [1, 2, 3])
        with self.assertRaises(ValueError):
            m.create("a", [4])
        with self.assertRaises(ValueError):
            m.fork("missing", "b")
        with self.assertRaises(ValueError):
            m.fork("a", "a")
        with self.assertRaises(ValueError):
            m.append("missing", [1])
        with self.assertRaises(ValueError):
            m.free("missing")
        with self.assertRaises(ValueError):
            m.tokens("missing")

    def test_double_free_rejected(self):
        m = manager()
        m.create("a", [1])
        m.free("a")
        with self.assertRaises(ValueError):
            m.free("a")
        self.assertEqual(m.used_blocks, 0)


class CopyOnWriteTests(unittest.TestCase):
    def test_fork_shares_blocks_and_bumps_refcounts(self):
        m = manager()
        m.create("parent", range(40))
        m.fork("parent", "child")
        self.assertEqual(m.block_table("parent"), m.block_table("child"))
        for block in m.block_table("parent"):
            self.assertEqual(m.refcount(block), 2)
        self.assertEqual(m.stats().shared_blocks, 3)
        self.assertEqual(m.stats().tokens_copied, 0)

    def test_append_to_shared_partial_tail_copies_only_tail(self):
        m = manager()
        m.create("parent", range(40))  # tail holds 8 tokens
        m.fork("parent", "child")
        m.append("child", [1000, 1001])
        self.assertEqual(m.tokens("parent"), tuple(range(40)))
        self.assertEqual(m.tokens("child"),
                         tuple(range(40)) + (1000, 1001))
        self.assertEqual(m.stats().copies, 1)
        self.assertEqual(m.stats().tokens_copied, 8)
        parent_table = m.block_table("parent")
        child_table = m.block_table("child")
        self.assertEqual(parent_table[:2], child_table[:2])
        self.assertNotEqual(parent_table[2], child_table[2])
        self.assertEqual(m.refcount(parent_table[2]), 1)
        self.assertEqual(m.audit(), ())

    def test_parent_append_after_fork_also_copies(self):
        m = manager()
        m.create("parent", range(20))
        m.fork("parent", "child")
        m.append("parent", [500])
        m.append("child", [600])
        self.assertEqual(m.tokens("parent")[-1], 500)
        self.assertEqual(m.tokens("child")[-1], 600)
        # The parent copy drops the shared tail to one
        # reference, so the child append writes in place.
        self.assertEqual(m.stats().copies, 1)

    def test_full_tail_fork_copies_nothing(self):
        m = manager()
        m.create("parent", range(32))
        m.fork("parent", "child")
        m.append("child", [100])
        m.append("parent", [200])
        self.assertEqual(m.stats().copies, 0)
        self.assertEqual(m.tokens("parent")[-1], 200)
        self.assertEqual(m.tokens("child")[-1], 100)
        self.assertEqual(m.audit(), ())

    def test_append_spanning_blocks_after_copy(self):
        m = manager()
        m.create("parent", range(40))
        m.fork("parent", "child")
        m.append("child", range(1000, 1100))
        self.assertEqual(m.tokens("parent"), tuple(range(40)))
        self.assertEqual(m.tokens("child"),
                         tuple(range(40)) + tuple(range(1000, 1100)))
        self.assertEqual(m.stats().copies, 1)
        self.assertEqual(m.audit(), ())

    def test_second_append_to_copied_tail_does_not_copy_again(self):
        m = manager()
        m.create("parent", range(40))
        m.fork("parent", "child")
        m.append("child", [1000])
        m.append("child", [1001])
        self.assertEqual(m.stats().copies, 1)

    def test_free_of_one_sharer_keeps_other_intact(self):
        m = manager()
        m.create("parent", range(40))
        m.fork("parent", "child")
        m.free("parent")
        self.assertEqual(m.tokens("child"), tuple(range(40)))
        m.append("child", [1000])
        self.assertEqual(m.stats().copies, 0)
        self.assertEqual(m.audit(), ())

    def test_empty_sequence_fork_and_append(self):
        m = manager()
        m.create("parent")
        m.fork("parent", "child")
        m.append("child", [7, 8])
        self.assertEqual(m.tokens("parent"), ())
        self.assertEqual(m.tokens("child"), (7, 8))
        self.assertEqual(m.audit(), ())

    def test_append_empty_is_noop(self):
        m = manager()
        m.create("a", range(20))
        m.append("a", [])
        self.assertEqual(m.tokens("a"), tuple(range(20)))
        self.assertEqual(m.stats().allocations, 2)

    def test_max_copy_bound_is_one_block_minus_one(self):
        self.assertEqual(manager().max_copy_on_write_tokens(), 15)
        self.assertEqual(
            manager(block_tokens=4).max_copy_on_write_tokens(), 3)


class EagerAndMutableTests(unittest.TestCase):
    def test_eager_copy_copies_whole_prefix(self):
        m = manager(mode="eager_copy")
        m.create("parent", range(40))
        m.fork("parent", "child")
        self.assertEqual(m.stats().copies, 3)
        self.assertEqual(m.stats().tokens_copied, 40)
        self.assertEqual(m.stats().shared_blocks, 0)
        m.append("child", [1000])
        self.assertEqual(m.tokens("parent"), tuple(range(40)))

    def test_shared_mutable_corrupts_sibling(self):
        m = manager(mode="shared_mutable")
        m.create("parent", range(40))
        m.fork("parent", "child-a")
        m.fork("parent", "child-b")
        m.append("child-a", [1000])
        m.append("child-b", [2000])
        # The second writer overwrote the shared tail slot, so
        # child-a now reads child-b token. No error was raised.
        self.assertEqual(m.tokens("child-a")[-1], 2000)
        self.assertEqual(m.stats().copies, 0)
        self.assertEqual(m.audit(), ())

    def test_shared_mutable_hides_when_tail_full(self):
        m = manager(mode="shared_mutable")
        m.create("parent", range(32))
        m.fork("parent", "child")
        m.append("child", [1000])
        m.append("parent", [2000])
        self.assertEqual(m.tokens("parent")[-1], 2000)
        self.assertEqual(m.tokens("child")[-1], 1000)


class AtomicAllocationTests(unittest.TestCase):
    def test_create_failure_leaves_pool_unchanged(self):
        m = manager(total_blocks=2)
        with self.assertRaises(BlockAllocationError):
            m.create("a", range(100))
        self.assertEqual(m.used_blocks, 0)
        self.assertEqual(m.live_sequences, ())
        self.assertEqual(m.stats().failed_allocations, 1)
        self.assertEqual(m.audit(), ())

    def test_append_failure_is_atomic(self):
        m = manager(total_blocks=4)
        m.create("parent", range(40))  # 3 blocks
        m.fork("parent", "child")
        before_parent = m.tokens("parent")
        before_child = m.tokens("child")
        before_table = m.block_table("child")
        # Needs a tail copy plus two fresh blocks; only one free.
        with self.assertRaises(BlockAllocationError):
            m.append("child", range(1000, 1040))
        self.assertEqual(m.tokens("parent"), before_parent)
        self.assertEqual(m.tokens("child"), before_child)
        self.assertEqual(m.block_table("child"), before_table)
        for block in before_table:
            self.assertEqual(m.refcount(block), 2)
        self.assertEqual(m.audit(), ())

    def test_eager_fork_failure_bumps_no_refcounts(self):
        m = manager(mode="eager_copy", total_blocks=4)
        m.create("parent", range(40))
        with self.assertRaises(BlockAllocationError):
            m.fork("parent", "child")
        self.assertEqual(m.live_sequences, ("parent",))
        for block in m.block_table("parent"):
            self.assertEqual(m.refcount(block), 1)
        self.assertEqual(m.audit(), ())

    def test_freed_block_is_reused_lowest_first(self):
        m = manager(total_blocks=4)
        m.create("a", range(16))
        m.create("b", range(16, 32))
        first = m.block_table("a")[0]
        m.free("a")
        m.create("c", [99])
        self.assertEqual(m.block_table("c")[0], first)
        self.assertEqual(m.tokens("c"), (99,))
        self.assertEqual(m.tokens("b"), tuple(range(16, 32)))

    def test_churn_returns_every_block(self):
        m = manager(total_blocks=32)
        for cycle in range(50):
            m.create(f"p{cycle}", range(40))
            m.fork(f"p{cycle}", f"c{cycle}")
            m.append(f"c{cycle}", [1000 + cycle])
            m.free(f"c{cycle}")
            m.free(f"p{cycle}")
        self.assertEqual(m.used_blocks, 0)
        self.assertEqual(m.free_blocks, 32)
        self.assertEqual(m.leaked_blocks(), 0)
        self.assertEqual(m.audit(), ())

    def test_stats_and_dict_shape(self):
        m = manager()
        m.create("a", range(20))
        stats = m.stats()
        self.assertEqual(stats.used_blocks, 2)
        self.assertEqual(stats.free_blocks, 62)
        self.assertEqual(stats.to_dict()["mode"], "copy_on_write")


class PlannerTests(unittest.TestCase):
    def ops(self):
        return [
            BlockOperation("create", "parent", tokens=tuple(range(40))),
            BlockOperation("fork", "a", source_id="parent"),
            BlockOperation("fork", "b", source_id="parent"),
            BlockOperation("append", "a", tokens=(1000,)),
            BlockOperation("append", "b", tokens=(2000,)),
        ]

    def test_plan_counts_corruption_only_for_mutable(self):
        planner = PagedBlockPlanner(total_blocks=64)
        cow = planner.plan(self.ops(), mode="copy_on_write")
        mutable = planner.plan(self.ops(), mode="shared_mutable")
        self.assertEqual(cow.corrupted_sequences, 0)
        self.assertEqual(mutable.corrupted_sequences, 1)
        self.assertGreater(mutable.corruption_events, 0)
        self.assertEqual(cow.leaked_blocks, 0)
        self.assertEqual(cow.audit_violations, ())

    def test_corruption_counted_even_if_sequence_freed(self):
        operations = self.ops() + [
            BlockOperation("free", "a"),
            BlockOperation("free", "b"),
            BlockOperation("free", "parent"),
        ]
        planner = PagedBlockPlanner(total_blocks=64)
        plan = planner.plan(operations, mode="shared_mutable")
        self.assertEqual(plan.corrupted_sequences, 1)
        self.assertEqual(plan.final_used_blocks, 0)

    def test_allocation_failures_cascade_to_dependents(self):
        operations = [
            BlockOperation("create", "big", tokens=tuple(range(200))),
            BlockOperation("fork", "child", source_id="big"),
            BlockOperation("append", "child", tokens=(1,)),
        ]
        planner = PagedBlockPlanner(total_blocks=4)
        plan = planner.plan(operations, mode="copy_on_write")
        self.assertEqual(plan.allocation_failures, 3)
        self.assertEqual(plan.succeeded, 0)
        self.assertEqual(plan.corrupted_sequences, 0)

    def test_plan_rejects_invalid_operation_lists(self):
        planner = PagedBlockPlanner(total_blocks=64)
        with self.assertRaises(ValueError):
            planner.plan([BlockOperation("append", "ghost",
                                         tokens=(1,))])
        with self.assertRaises(ValueError):
            planner.plan([
                BlockOperation("create", "a", tokens=(1,)),
                BlockOperation("create", "a", tokens=(2,)),
            ])
        with self.assertRaises(ValueError):
            planner.plan(self.ops(), mode="nope")
        with self.assertRaises(ValueError):
            planner.plan(["create a"])

    def test_operation_validation(self):
        with self.assertRaises(ValueError):
            BlockOperation("merge", "a")
        with self.assertRaises(ValueError):
            BlockOperation("fork", "a")
        with self.assertRaises(ValueError):
            BlockOperation("append", "a")
        with self.assertRaises(ValueError):
            BlockOperation("free", "a", tokens=(1,))

    def test_empty_plan(self):
        plan = PagedBlockPlanner(total_blocks=8).plan([])
        self.assertEqual(plan.operations, 0)
        self.assertEqual(plan.allocation_failure_fraction, 0.0)
        self.assertEqual(plan.peak_block_fraction, 0.0)


class ContractTests(unittest.TestCase):
    def test_empty_contract_rejected(self):
        with self.assertRaises(ValueError):
            PagedBlockContract()

    def test_contract_bounds_validated(self):
        with self.assertRaises(ValueError):
            PagedBlockContract(max_corrupted_sequences=-1)
        with self.assertRaises(ValueError):
            PagedBlockContract(max_peak_block_fraction=1.5)

    def test_contract_names_broken_bounds(self):
        planner = PagedBlockPlanner(total_blocks=64)
        operations = [
            BlockOperation("create", "parent", tokens=tuple(range(40))),
            BlockOperation("fork", "a", source_id="parent"),
            BlockOperation("fork", "b", source_id="parent"),
            BlockOperation("append", "a", tokens=(1000,)),
            BlockOperation("append", "b", tokens=(2000,)),
        ]
        contract = PagedBlockContract(
            max_corrupted_sequences=0, max_tokens_copied=4)
        report = contract.check(
            planner.plan(operations, mode="shared_mutable"))
        self.assertFalse(report.passed)
        self.assertTrue(any("corrupted_sequences" in v
                            for v in report.violations))
        eager = contract.check(
            planner.plan(operations, mode="eager_copy"))
        self.assertTrue(any("tokens_copied" in v
                            for v in eager.violations))

    def test_choose_mode_picks_copy_on_write_under_contract(self):
        planner = PagedBlockPlanner(total_blocks=256)
        operations = [
            BlockOperation("create", "parent",
                           tokens=tuple(range(500))),
        ]
        for branch in range(4):
            operations.append(BlockOperation(
                "fork", f"b{branch}", source_id="parent"))
            operations.append(BlockOperation(
                "append", f"b{branch}", tokens=(9000 + branch,)))
        contract = PagedBlockContract(
            max_corrupted_sequences=0, max_leaked_blocks=0,
            max_tokens_copied=4096)
        choice = planner.choose_mode(operations, contract=contract)
        self.assertEqual(choice.mode, "copy_on_write")
        self.assertEqual(set(choice.plans),
                         {"copy_on_write", "eager_copy",
                          "shared_mutable"})
        self.assertEqual(choice.to_dict()["mode"], "copy_on_write")

    def test_choose_mode_returns_none_when_none_pass(self):
        planner = PagedBlockPlanner(total_blocks=8)
        operations = [
            BlockOperation("create", "parent",
                           tokens=tuple(range(100))),
            BlockOperation("append", "parent",
                           tokens=tuple(range(100))),
        ]
        contract = PagedBlockContract(
            max_allocation_failure_fraction=0.0)
        choice = planner.choose_mode(operations, contract=contract)
        self.assertIsNone(choice.mode)

    def test_choose_mode_validates_candidates(self):
        planner = PagedBlockPlanner(total_blocks=8)
        with self.assertRaises(ValueError):
            planner.choose_mode([], modes=())
        with self.assertRaises(ValueError):
            planner.choose_mode(
                [], modes=("copy_on_write", "copy_on_write"))


class EvalTests(unittest.TestCase):
    def test_eval_is_deterministic_and_shaped(self):
        first = run_paged_blocks_eval(seed=42, per_family=3)
        second = run_paged_blocks_eval(seed=42, per_family=3)
        self.assertEqual(first, second)
        self.assertEqual(
            set(first["families"]),
            {"beam_divergence", "prefix_fanout", "append_heavy",
             "churn_cycles", "pool_exhaustion", "tail_full_fork"})
        text = format_report(first)
        self.assertIn("beam_divergence", text)

    def test_eval_headline_results(self):
        report = run_paged_blocks_eval(seed=42, per_family=10)
        families = report["families"]
        beam = families["beam_divergence"]
        self.assertEqual(beam["copy_on_write_corrupted"], 0.0)
        self.assertGreater(beam["shared_mutable_corrupted"], 0.0)
        self.assertLess(beam["copy_on_write_copied"],
                        beam["eager_copy_copied"] / 10)
        fanout = families["prefix_fanout"]
        self.assertGreater(fanout["eager_copy_copied"], 50_000)
        self.assertLess(fanout["copy_on_write_copied"], 1_000)
        churn = families["churn_cycles"]
        self.assertEqual(churn["copy_on_write_leaked"], 0.0)
        exhaustion = families["pool_exhaustion"]
        self.assertEqual(exhaustion["chosen_pass"], 0.0)
        self.assertGreater(exhaustion["copy_on_write_failure"], 0.05)
        self.assertEqual(exhaustion["copy_on_write_corrupted"], 0.0)
        tail = families["tail_full_fork"]
        self.assertEqual(tail["shared_mutable_corrupted"], 0.0)
        self.assertEqual(tail["copy_on_write_copied"], 0.0)

    def test_eval_rejects_bad_per_family(self):
        with self.assertRaises(ValueError):
            run_paged_blocks_eval(per_family=0)


if __name__ == "__main__":
    unittest.main()
