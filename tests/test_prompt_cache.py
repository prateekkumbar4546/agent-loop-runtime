import json
import unittest

from agent_loop_runtime import (
    CacheCostModel,
    CacheRequest,
    PrefixCachePlanner,
    PromptSegment,
)
from agent_loop_runtime.prompt_cache_eval import run_prompt_cache_eval

COST = CacheCostModel(miss_per_token=1.0, hit_per_token=0.1, write_per_token=0.25)


def planner(capacity=768, block=16):
    return PrefixCachePlanner(
        capacity_tokens=capacity, cost_model=COST, block_tokens=block
    )


def request(request_id, prefix_key="system", prefix=512, suffix=128, priority=0):
    return CacheRequest(
        request_id=request_id,
        segments=(
            PromptSegment(prefix_key, prefix),
            PromptSegment(f"suffix-{request_id}", suffix),
        ),
        priority=priority,
    )


class ValidationTests(unittest.TestCase):
    def test_segment_validation(self):
        with self.assertRaises(ValueError):
            PromptSegment("", 10)
        with self.assertRaises(ValueError):
            PromptSegment("x", 0)
        with self.assertRaises(ValueError):
            PromptSegment("x", True)
        with self.assertRaises(ValueError):
            PromptSegment("x", 1.5)

    def test_request_validation(self):
        with self.assertRaises(ValueError):
            CacheRequest("", (PromptSegment("x", 10),))
        with self.assertRaises(ValueError):
            CacheRequest("r", ())
        with self.assertRaises(ValueError):
            CacheRequest("r", ("not a segment",))
        with self.assertRaises(ValueError):
            CacheRequest("r", (PromptSegment("x", 10),), priority=1.5)

    def test_cost_model_validation(self):
        with self.assertRaises(ValueError):
            CacheCostModel(miss_per_token=-1.0, hit_per_token=0.1)
        with self.assertRaises(ValueError):
            CacheCostModel(miss_per_token=float("inf"), hit_per_token=0.1)
        with self.assertRaises(ValueError):
            CacheCostModel(miss_per_token=1.0, hit_per_token=float("nan"))

    def test_planner_validation(self):
        with self.assertRaises(ValueError):
            planner(capacity=8, block=16)
        with self.assertRaises(ValueError):
            planner(block=0)
        with self.assertRaises(ValueError):
            PrefixCachePlanner(capacity_tokens=768, cost_model="cheap")

    def test_plan_argument_validation(self):
        plan = planner()
        with self.assertRaises(ValueError):
            plan.plan([request("a")], order="random")
        with self.assertRaises(ValueError):
            plan.plan([request("a")], admission="sometimes")
        with self.assertRaises(ValueError):
            plan.plan([request("a"), request("a")])
        with self.assertRaises(ValueError):
            plan.plan(["not a request"])


class AccountingTests(unittest.TestCase):
    def test_first_request_misses_second_reuses_prefix(self):
        plan = planner().plan([request("a"), request("b")])
        first, second = plan.entries
        self.assertEqual(first.cached_tokens, 0)
        self.assertEqual(first.computed_tokens, 640)
        self.assertEqual(second.cached_tokens, 512)
        self.assertEqual(second.computed_tokens, 128)
        self.assertEqual(plan.cache_hit_rate, 512 / 1280)

    def test_reuse_is_block_aligned(self):
        # A 100 token shared prefix with 16 token blocks reuses 96.
        requests = [
            request("a", prefix=100, suffix=28),
            request("b", prefix=100, suffix=28),
        ]
        plan = planner().plan(requests)
        self.assertEqual(plan.entries[1].cached_tokens, 96)

    def test_tail_below_one_block_is_never_cached(self):
        requests = [
            CacheRequest("a", (PromptSegment("tiny", 12),)),
            CacheRequest("b", (PromptSegment("tiny", 12),)),
        ]
        plan = planner().plan(requests)
        self.assertEqual(plan.cached_tokens, 0)
        self.assertEqual(plan.written_tokens, 0)

    def test_same_key_at_different_offset_is_a_different_block(self):
        shifted = CacheRequest(
            "b",
            (PromptSegment("intro", 16), PromptSegment("system", 512)),
        )
        plan = planner().plan([request("a"), shifted], order="arrival")
        self.assertEqual(plan.entries[1].cached_tokens, 0)

    def test_cost_uses_caller_rates(self):
        plan = planner().plan([request("a"), request("b")])
        first, second = plan.entries
        # Shared admission writes only the 512 token prefix.
        self.assertEqual(first.written_tokens, 512)
        self.assertAlmostEqual(first.estimated_cost, 640 + 512 * 0.25)
        self.assertEqual(second.written_tokens, 0)
        self.assertAlmostEqual(second.estimated_cost, 128 + 512 * 0.1)

    def test_admission_all_writes_unique_suffixes(self):
        plan = planner().plan(
            [request("a"), request("b")], order="arrival", admission="all"
        )
        self.assertEqual(plan.entries[0].written_tokens, 640)

    def test_shared_admission_protects_prefix_from_suffix(self):
        # The suffix alone is larger than the space left beside the
        # prefix. Admitting it evicts the start of the prefix;
        # shared admission never lets it in.
        requests = [request(f"r{index}", suffix=512) for index in range(4)]
        naive = planner(capacity=768).plan(
            requests, order="arrival", admission="all"
        )
        shared = planner(capacity=768).plan(
            requests, order="arrival", admission="shared"
        )
        self.assertGreater(shared.cached_tokens, naive.cached_tokens)
        self.assertEqual(shared.cached_tokens, 3 * 512)

    def test_eviction_breaks_contiguous_prefix(self):
        # A prefix larger than the cache evicts its own start, so
        # the next identical request reuses nothing.
        requests = [
            request("a", prefix=1024, suffix=16),
            request("b", prefix=1024, suffix=16),
        ]
        plan = planner(capacity=512).plan(requests, order="arrival")
        self.assertEqual(plan.entries[1].cached_tokens, 0)
        self.assertGreater(plan.evictions, 0)

    def test_peak_occupancy_never_exceeds_capacity(self):
        requests = [request(f"r{index}") for index in range(6)]
        plan = planner(capacity=768).plan(requests)
        self.assertLessEqual(plan.peak_occupancy_tokens, 768)

    def test_empty_batch_plans_to_zero(self):
        plan = planner().plan([])
        self.assertEqual(plan.entries, ())
        self.assertEqual(plan.estimated_cost, 0)
        self.assertEqual(plan.cache_hit_rate, 0.0)

    def test_plan_is_json_serializable(self):
        plan = planner().plan([request("a"), request("b")])
        payload = json.loads(json.dumps(plan.to_dict()))
        self.assertEqual(payload["cached_tokens"], 512)
        self.assertEqual(len(payload["entries"]), 2)


class OrderingTests(unittest.TestCase):
    def test_cache_aware_groups_interleaved_prefixes(self):
        requests = []
        for index in range(3):
            requests.append(request(f"alpha-{index}", prefix_key="alpha"))
            requests.append(request(f"beta-{index}", prefix_key="beta"))
        naive = planner().plan(requests, order="arrival", admission="all")
        planned = planner().plan(requests)
        self.assertEqual(
            planned.request_ids,
            ("alpha-0", "alpha-1", "alpha-2", "beta-0", "beta-1", "beta-2"),
        )
        self.assertLess(planned.computed_tokens, naive.computed_tokens)
        self.assertLess(planned.estimated_cost, naive.estimated_cost)

    def test_priority_tiers_are_never_crossed(self):
        requests = [
            request("batch-0", prefix_key="alpha", priority=1),
            request("urgent", prefix_key="beta", priority=0),
            request("batch-1", prefix_key="alpha", priority=1),
        ]
        plan = planner().plan(requests)
        self.assertEqual(plan.request_ids[0], "urgent")
        self.assertEqual(set(plan.request_ids[1:]), {"batch-0", "batch-1"})

    def test_arrival_order_is_preserved_when_asked(self):
        requests = [request("b", prefix_key="beta"), request("a")]
        plan = planner().plan(requests, order="arrival")
        self.assertEqual(plan.request_ids, ("b", "a"))

    def test_unique_prompts_gain_no_reuse_from_ordering(self):
        requests = [
            CacheRequest(f"u{index}", (PromptSegment(f"only-{index}", 384),))
            for index in range(5)
        ]
        naive = planner().plan(requests, order="arrival", admission="all")
        planned = planner().plan(requests)
        self.assertEqual(planned.cached_tokens, 0)
        self.assertEqual(planned.computed_tokens, naive.computed_tokens)
        self.assertEqual(planned.written_tokens, 0)


class EvalTests(unittest.TestCase):
    def test_seeded_eval_families(self):
        report = run_prompt_cache_eval(seed=42, per_family=10)
        families = report["families"]
        interleaved = families["interleaved_groups"]
        self.assertLess(
            interleaved["mean_computed_planned"],
            interleaved["mean_computed_naive"],
        )
        self.assertLess(
            interleaved["mean_cost_planned"], interleaved["mean_cost_naive"]
        )
        single = families["single_shared_prefix"]
        self.assertEqual(
            single["mean_computed_planned"], single["mean_computed_naive"]
        )
        unique = families["unique_prompts"]
        self.assertEqual(unique["mean_cached_planned"], 0)
        self.assertEqual(
            unique["mean_computed_planned"], unique["mean_computed_naive"]
        )
        oversized = families["oversized_prefixes"]
        self.assertEqual(oversized["mean_cached_planned"], 0)

    def test_eval_is_deterministic(self):
        self.assertEqual(
            run_prompt_cache_eval(seed=7, per_family=3),
            run_prompt_cache_eval(seed=7, per_family=3),
        )


if __name__ == "__main__":
    unittest.main()
