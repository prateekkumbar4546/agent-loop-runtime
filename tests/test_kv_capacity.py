import json
import unittest

from agent_loop_runtime import (
    DeviceBudget,
    KVCachePlanner,
    KVPrecision,
    ModelShape,
    SequenceRequest,
)
from agent_loop_runtime.kv_capacity_eval import run_kv_capacity_eval

FP16 = KVPrecision("fp16", bytes_per_element=2.0, quality_penalty=0.0)
INT8 = KVPrecision("int8", bytes_per_element=1.0, quality_penalty=0.3)
INT4 = KVPrecision("int4", bytes_per_element=0.5, quality_penalty=1.2,
                   overhead_fraction=0.05)


def planner(capacity_tokens=4096, block=16, window=None):
    shape = ModelShape(layers=32, kv_heads=8, head_dim=128)
    bytes_per_token = shape.elements_per_token() * 2
    budget = DeviceBudget(
        total_bytes=capacity_tokens * bytes_per_token + 1000,
        weights_bytes=1000,
    )
    return KVCachePlanner(shape, budget, block_tokens=block,
                          sliding_window_tokens=window)


def request(request_id, prompt=512, output=512, priority=0, expected=None):
    return SequenceRequest(
        request_id=request_id,
        prompt_tokens=prompt,
        max_output_tokens=output,
        expected_output_tokens=expected,
        priority=priority,
    )


class SizingTests(unittest.TestCase):
    def test_bytes_per_token_uses_kv_heads(self):
        plan = planner()
        # 2 * 32 layers * 8 kv heads * 128 dim * 2 bytes.
        self.assertEqual(plan.bytes_per_token(FP16), 131072)
        self.assertEqual(plan.bytes_per_token(INT8), 65536)

    def test_capacity_tokens(self):
        plan = planner()
        self.assertEqual(plan.capacity_tokens(FP16), 4096)
        self.assertEqual(plan.capacity_tokens(INT8), 8192)

    def test_quantized_overhead_reduces_capacity(self):
        plan = planner()
        self.assertLess(plan.capacity_tokens(INT4), 16384)
        self.assertGreater(plan.capacity_tokens(INT4), 8192)

    def test_max_concurrent_rounds_to_blocks(self):
        plan = planner(capacity_tokens=1024, block=16)
        self.assertEqual(plan.max_concurrent(FP16, 512), 2)
        self.assertEqual(plan.max_concurrent(FP16, 513), 1)

    def test_sliding_window_caps_resident(self):
        plan = planner(window=1024)
        big = request("big", prompt=4096, output=4096)
        self.assertEqual(plan.resident_tokens(big), 1024)
        self.assertEqual(plan.max_concurrent(FP16, 8192), 4)

    def test_budget_from_gib(self):
        budget = DeviceBudget.from_gib(24, 16, reserve_gib=2)
        self.assertEqual(budget.cache_bytes, 6 * 1024 ** 3)


class AdmissionTests(unittest.TestCase):
    def test_reserves_full_decode(self):
        plan = planner(capacity_tokens=1024)
        result = plan.plan([request("a"), request("b")], FP16)
        self.assertEqual(result.admitted_ids, ("a",))
        self.assertEqual(result.deferred, ("b",))

    def test_priority_tier_first_then_arrival(self):
        plan = planner(capacity_tokens=1024)
        result = plan.plan(
            [request("low", priority=1), request("high", priority=0)],
            FP16,
        )
        self.assertEqual(result.admitted_ids, ("high",))
        self.assertEqual(result.deferred, ("low",))

    def test_smaller_later_request_still_admitted(self):
        plan = planner(capacity_tokens=1536)
        result = plan.plan(
            [request("a"), request("b"), request("c", prompt=256,
                                                   output=256)],
            FP16,
        )
        self.assertEqual(result.admitted_ids, ("a", "c"))
        self.assertEqual(result.deferred, ("b",))

    def test_oversized_named_not_deferred(self):
        plan = planner(capacity_tokens=1024)
        result = plan.plan([request("huge", prompt=2048, output=0)], FP16)
        self.assertEqual(result.oversized, ("huge",))
        self.assertEqual(result.deferred, ())

    def test_block_rounding_waste_reported(self):
        plan = planner(capacity_tokens=1024, block=16)
        result = plan.plan([request("a", prompt=100, output=0)], FP16)
        self.assertEqual(result.admitted[0].allocated_tokens, 112)
        self.assertEqual(result.rounding_waste_tokens, 12)

    def test_unused_reservation_reported(self):
        plan = planner()
        result = plan.plan([request("a", expected=128)], FP16)
        self.assertEqual(result.unused_reservation_tokens, 384)

    def test_utilisation_and_free(self):
        plan = planner(capacity_tokens=1024)
        result = plan.plan([request("a")], FP16)
        self.assertEqual(result.used_tokens, 1024)
        self.assertEqual(result.free_tokens, 0)
        self.assertEqual(result.utilisation, 1.0)

    def test_to_dict_is_json(self):
        result = planner().plan([request("a")], FP16)
        decoded = json.loads(json.dumps(result.to_dict()))
        self.assertEqual(decoded["precision"], "fp16")
        self.assertEqual(decoded["admitted"][0]["request_id"], "a")


class PrecisionChoiceTests(unittest.TestCase):
    def test_zero_budget_forces_full_precision(self):
        plan = planner(capacity_tokens=1024)
        requests = [request(f"r{i}") for i in range(4)]
        chosen = plan.choose_precision(
            requests, [FP16, INT8, INT4], max_quality_penalty=0.0)
        self.assertEqual(chosen.precision, "fp16")
        self.assertEqual(len(chosen.admitted), 1)

    def test_budget_allows_int8_not_int4(self):
        plan = planner(capacity_tokens=1024)
        requests = [request(f"r{i}") for i in range(4)]
        chosen = plan.choose_precision(
            requests, [FP16, INT8, INT4], max_quality_penalty=0.5)
        self.assertEqual(chosen.precision, "int8")
        self.assertEqual(len(chosen.admitted), 2)

    def test_tie_prefers_smaller_penalty(self):
        plan = planner(capacity_tokens=8192)
        chosen = plan.choose_precision(
            [request("a")], [INT8, FP16], max_quality_penalty=1.0)
        self.assertEqual(chosen.precision, "fp16")

    def test_no_precision_in_budget_raises(self):
        plan = planner()
        with self.assertRaises(ValueError):
            plan.choose_precision([request("a")], [INT8],
                                  max_quality_penalty=0.0)


class ValidationTests(unittest.TestCase):
    def test_shape_validation(self):
        with self.assertRaises(ValueError):
            ModelShape(layers=0, kv_heads=8, head_dim=128)
        with self.assertRaises(ValueError):
            ModelShape(layers=32, kv_heads=True, head_dim=128)

    def test_precision_requires_stated_penalty(self):
        with self.assertRaises(TypeError):
            KVPrecision("int8", bytes_per_element=1.0)
        with self.assertRaises(ValueError):
            KVPrecision("int8", bytes_per_element=0, quality_penalty=0.1)
        with self.assertRaises(ValueError):
            KVPrecision("int8", bytes_per_element=1.0,
                        quality_penalty=float("nan"))

    def test_budget_must_leave_cache_room(self):
        with self.assertRaises(ValueError):
            DeviceBudget(total_bytes=100, weights_bytes=90,
                         reserve_bytes=10)

    def test_request_validation(self):
        with self.assertRaises(ValueError):
            request("a", prompt=0)
        with self.assertRaises(ValueError):
            request("a", expected=9999)

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            planner().plan([request("a"), request("a")], FP16)

    def test_duplicate_precision_names_rejected(self):
        with self.assertRaises(ValueError):
            planner().choose_precision(
                [request("a")], [FP16, FP16], max_quality_penalty=1.0)


class EvalTests(unittest.TestCase):
    def test_seeded_eval_families(self):
        report = run_kv_capacity_eval(seed=42, per_family=10)
        families = report["families"]
        long_decode = families["long_decode"]
        self.assertEqual(long_decode["mean_completed_planned"],
                         long_decode["mean_requests"])
        self.assertGreater(long_decode["mean_preemptions_naive"], 10)
        self.assertGreater(long_decode["mean_recomputed_naive"], 1000)
        short = families["short_output"]
        self.assertEqual(short["mean_completed_planned"],
                         short["mean_requests"])
        self.assertLess(short["mean_preemptions_naive"], 2)
        oversized = families["oversized_sequence"]
        self.assertLess(oversized["mean_completed_planned"],
                        oversized["mean_requests"])
        self.assertGreater(oversized["mean_unfinished_planned"], 0)
        self.assertEqual(oversized["mean_completed_naive"], 0)
        quant = families["quantized_capacity"]
        self.assertEqual(quant["mean_completed_planned"],
                         quant["mean_requests"])
        self.assertLess(quant["mean_steps_planned"],
                        quant["mean_steps_naive"])


if __name__ == "__main__":
    unittest.main()
