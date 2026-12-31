import json
import random
import unittest
from fractions import Fraction

from agent_loop_runtime import (
    KV_QUANT_POLICIES,
    KV_QUANT_SCHEMES,
    KVQuantContract,
    KVQuantPlanner,
    KVQuantRequest,
    QuantizedMatrix,
    quantize_matrix,
    verify_quantized,
)
from agent_loop_runtime.kv_quant_eval import run_kv_quant_eval


def block(request_id, keys, values):
    return KVQuantRequest(
        request_id,
        tuple(tuple(row) for row in keys),
        tuple(tuple(row) for row in values))


def seeded_block(rng, request_id, tokens=32, channels=16,
                 key_channel=None, value_tokens=()):
    def matrix():
        return [[round(rng.gauss(0.0, 1.0), 4)
                 for _ in range(channels)]
                for _ in range(tokens)]
    keys = matrix()
    values = matrix()
    if key_channel is not None:
        for row in keys:
            row[key_channel] = round(
                row[key_channel] * 20.0, 4)
    for token in value_tokens:
        values[token] = [round(v * 20.0, 4)
                         for v in values[token]]
    return block(request_id, keys, values)


class ExactArithmeticTests(unittest.TestCase):
    def test_scale_and_codes_exact(self):
        # Peak 7 at 4 bits gives scale exactly 1, so codes
        # are the values rounded half away from zero.
        quantized = quantize_matrix(
            ((7, 2.5, -2.5, 0.4),), scheme="per_token",
            bits=4)
        self.assertEqual(quantized.scales, (Fraction(1),))
        self.assertEqual(quantized.codes, ((7, 3, -3, 0),))

    def test_round_half_away_from_zero_at_ties(self):
        quantized = quantize_matrix(
            ((14, 1, -1, 3, -3),), scheme="per_token",
            bits=4)
        # Scale is 2, so 1 and 3 sit exactly on ties.
        self.assertEqual(quantized.scales, (Fraction(2),))
        self.assertEqual(
            quantized.codes, ((7, 1, -1, 2, -2),))

    def test_float_inputs_convert_through_decimal(self):
        quantized = quantize_matrix(
            ((0.1, 0.7),), scheme="per_token", bits=4)
        self.assertEqual(
            quantized.scales, (Fraction(1, 10),))
        self.assertEqual(quantized.codes, ((1, 7),))
        self.assertEqual(
            quantized.dequantize(),
            ((Fraction(1, 10), Fraction(7, 10)),))

    def test_zero_maps_to_zero_code(self):
        quantized = quantize_matrix(
            ((0, 5, -5), (0, 0, 1)), scheme="per_channel",
            bits=4)
        self.assertEqual(quantized.codes[0][0], 0)
        self.assertEqual(quantized.codes[1][0], 0)
        self.assertEqual(quantized.scales[0], Fraction(0))

    def test_all_zero_matrix_is_exact(self):
        quantized = quantize_matrix(
            ((0, 0), (0, 0)), scheme="per_group", bits=4,
            group_size=1)
        self.assertTrue(
            all(scale == 0 for scale in quantized.scales))
        self.assertEqual(
            quantized.dequantize(),
            ((Fraction(0), Fraction(0)),
             (Fraction(0), Fraction(0))))

    def test_error_bound_holds_exactly_all_schemes(self):
        rng = random.Random(7)
        matrix = tuple(
            tuple(round(rng.gauss(0.0, 3.0), 4)
                  for _ in range(24))
            for _ in range(40))
        for scheme in KV_QUANT_SCHEMES:
            quantized = quantize_matrix(
                matrix, scheme=scheme, bits=4, group_size=8)
            dequantized = quantized.dequantize()
            for token in range(40):
                for channel in range(24):
                    error = abs(
                        Fraction(str(matrix[token][channel]))
                        - dequantized[token][channel])
                    scale = quantized.scale_for(
                        token, channel)
                    self.assertLessEqual(error, scale / 2)

    def test_codes_stay_in_symmetric_range(self):
        rng = random.Random(11)
        matrix = tuple(
            tuple(round(rng.gauss(0.0, 10.0), 3)
                  for _ in range(16))
            for _ in range(16))
        for bits in (2, 3, 4, 8):
            quantized = quantize_matrix(
                matrix, scheme="per_group", bits=bits,
                group_size=4, clip_ratio=0.5)
            qmax = 2 ** (bits - 1) - 1
            for row in quantized.codes:
                for code in row:
                    self.assertGreaterEqual(code, -qmax)
                    self.assertLessEqual(code, qmax)

    def test_clipping_accounting_exact(self):
        # Bulk inside [-2, 2), one element at 40, per
        # tensor at 4 bits with clip ratio 0.05: clip bound
        # is exactly 2, scale exactly 2/7, and the extreme
        # element dequantizes to 2 for an error of 38.
        matrix = [[((t * 37 + c * 17) % 200 - 100) / 50.0
                   for c in range(16)] for t in range(16)]
        matrix[3][5] = 40.0
        request = block("clip", matrix, matrix)
        planner = KVQuantPlanner(bits=4, clip_ratio=0.05)
        plan = planner.plan([request], policy="per_tensor")
        self.assertEqual(plan.clipped_elements, 2)
        self.assertEqual(plan.clipped_max_error, 38.0)
        self.assertEqual(plan.max_abs_error, 38.0)
        self.assertEqual(plan.bound_violations, 0)
        unclipped = KVQuantPlanner(bits=4).plan(
            [request], policy="per_tensor")
        self.assertEqual(unclipped.clipped_elements, 0)
        self.assertGreater(
            unclipped.mean_abs_error, plan.mean_abs_error)

    def test_group_size_covering_row_matches_per_token(self):
        rng = random.Random(3)
        matrix = tuple(
            tuple(round(rng.gauss(0.0, 1.0), 4)
                  for _ in range(16))
            for _ in range(8))
        per_token = quantize_matrix(
            matrix, scheme="per_token", bits=4)
        per_group = quantize_matrix(
            matrix, scheme="per_group", bits=4,
            group_size=64)
        self.assertEqual(per_token.codes, per_group.codes)
        self.assertEqual(per_token.scales, per_group.scales)

    def test_awkward_fraction_denominators(self):
        # Denominators with large coprime factors exercise
        # the per element fraction fallback path.
        matrix = ((Fraction(1, 999983),
                   Fraction(2, 999979),
                   Fraction(-3, 999961)),)
        quantized = quantize_matrix(
            matrix, scheme="per_token", bits=8)
        report = verify_quantized(matrix, quantized)
        self.assertEqual(report.verdict, "pass")


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.planner = KVQuantPlanner(bits=4, group_size=8)

    def test_key_channel_outlier_hurts_per_token(self):
        rng = random.Random(42)
        requests = [seeded_block(rng, f"b{i}", key_channel=3)
                    for i in range(4)]
        per_token = self.planner.plan(
            requests, policy="per_token")
        hybrid = self.planner.plan(
            requests, policy="k_channel_v_token")
        self.assertGreater(
            per_token.key_mean_abs_error,
            2 * hybrid.key_mean_abs_error)
        self.assertEqual(per_token.bound_violations, 0)
        self.assertEqual(hybrid.bound_violations, 0)

    def test_value_token_outlier_hurts_per_channel(self):
        rng = random.Random(42)
        requests = [seeded_block(
            rng, f"b{i}", value_tokens=(5, 20))
            for i in range(4)]
        per_channel = self.planner.plan(
            requests, policy="per_channel")
        hybrid = self.planner.plan(
            requests, policy="k_channel_v_token")
        self.assertGreater(
            per_channel.value_mean_abs_error,
            2 * hybrid.value_mean_abs_error)

    def test_both_outliers_only_hybrid_passes(self):
        rng = random.Random(42)
        requests = [seeded_block(
            rng, f"b{i}", tokens=64, channels=32,
            key_channel=3, value_tokens=(5, 41))
            for i in range(4)]
        contract = KVQuantContract(
            max_mean_abs_error=0.15,
            max_clipped_fraction=0.0,
            max_bound_violations=0,
            min_compression_ratio=3.0)
        choice = self.planner.choose_policy(
            requests, contract=contract)
        self.assertEqual(choice.policy, "k_channel_v_token")
        for policy in KV_QUANT_POLICIES:
            if policy != "k_channel_v_token":
                self.assertFalse(
                    choice.reports[policy].passed, policy)

    def test_per_group_wins_error_loses_compression(self):
        rng = random.Random(42)
        requests = [seeded_block(
            rng, f"b{i}", tokens=64, channels=32)
            for i in range(4)]
        per_group = self.planner.plan(
            requests, policy="per_group")
        hybrid = self.planner.plan(
            requests, policy="k_channel_v_token")
        self.assertLess(
            per_group.mean_abs_error,
            hybrid.mean_abs_error)
        self.assertLess(
            per_group.compression_ratio,
            hybrid.compression_ratio)
        self.assertGreater(per_group.scale_count,
                           hybrid.scale_count)

    def test_byte_accounting_exact(self):
        # 64 tokens by 32 channels, keys and values: 4096
        # elements. At 4 bits codes take 2048 bytes. Per
        # tensor stores 2 scales at 2 bytes. Baseline is
        # 8192 bytes.
        rng = random.Random(1)
        requests = [seeded_block(
            rng, "b0", tokens=64, channels=32)]
        plan = self.planner.plan(
            requests, policy="per_tensor")
        self.assertEqual(plan.elements, 4096)
        self.assertEqual(plan.code_bytes, 2048)
        self.assertEqual(plan.scale_count, 2)
        self.assertEqual(plan.scale_bytes, 4)
        self.assertEqual(plan.total_bytes, 2052)
        self.assertEqual(plan.baseline_bytes, 8192)
        self.assertAlmostEqual(
            plan.compression_ratio, 8192 / 2052)
        hybrid = self.planner.plan(
            requests, policy="k_channel_v_token")
        # 32 key channel scales plus 64 value token scales.
        self.assertEqual(hybrid.scale_count, 96)
        self.assertEqual(hybrid.total_bytes, 2048 + 192)

    def test_zero_elements_preserved_in_plan(self):
        keys = [[0, 1, -1, 2]] * 4
        values = [[0, 0, 3, -3]] * 4
        plan = self.planner.plan(
            [block("z", keys, values)], policy="per_token")
        self.assertEqual(plan.zero_elements, 12)
        self.assertEqual(plan.zero_preserved, 12)

    def test_choose_policy_none_when_none_pass(self):
        rng = random.Random(42)
        requests = [seeded_block(rng, "b0")]
        contract = KVQuantContract(
            max_mean_abs_error=0.0001)
        choice = self.planner.choose_policy(
            requests, contract=contract)
        self.assertIsNone(choice.policy)
        self.assertEqual(
            set(choice.plans), set(KV_QUANT_POLICIES))

    def test_choose_policy_without_contract_picks_lowest(
            self):
        rng = random.Random(42)
        requests = [seeded_block(rng, "b0")]
        choice = self.planner.choose_policy(
            requests, policies=("per_tensor", "per_group"))
        self.assertEqual(choice.policy, "per_group")
        self.assertEqual(choice.reports, {})

    def test_plan_to_dict_is_json(self):
        rng = random.Random(42)
        requests = [seeded_block(rng, "b0")]
        plan = self.planner.plan(requests)
        payload = json.loads(json.dumps(plan.to_dict()))
        self.assertEqual(payload["policy"],
                         "k_channel_v_token")
        self.assertEqual(len(payload["blocks"]), 1)


class ContractTests(unittest.TestCase):
    def test_empty_contract_rejected(self):
        with self.assertRaises(ValueError):
            KVQuantContract()

    def test_violations_named(self):
        rng = random.Random(42)
        requests = [seeded_block(
            rng, "b0", tokens=64, channels=32,
            key_channel=3, value_tokens=(5, 41))]
        planner = KVQuantPlanner(bits=4, group_size=8)
        plan = planner.plan(requests, policy="per_tensor")
        contract = KVQuantContract(
            max_mean_abs_error=0.15,
            max_max_abs_error=0.5,
            min_compression_ratio=4.0)
        report = contract.check(plan)
        self.assertFalse(report.passed)
        joined = " ".join(report.violations)
        self.assertIn("mean_abs_error", joined)
        self.assertIn("max_abs_error", joined)
        self.assertIn("compression_ratio", joined)

    def test_contract_bounds_validated(self):
        with self.assertRaises(ValueError):
            KVQuantContract(max_mean_abs_error=-1)
        with self.assertRaises(ValueError):
            KVQuantContract(max_clipped_fraction=1.5)
        with self.assertRaises(ValueError):
            KVQuantContract(max_bound_violations=-1)
        with self.assertRaises(ValueError):
            KVQuantContract(max_mean_abs_error=float("inf"))


class VerifyTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(9)
        self.matrix = tuple(
            tuple(round(rng.gauss(0.0, 2.0), 4)
                  for _ in range(16))
            for _ in range(16))
        self.quantized = quantize_matrix(
            self.matrix, scheme="per_channel", bits=4)

    def test_clean_quantization_passes(self):
        report = verify_quantized(self.matrix, self.quantized)
        self.assertEqual(report.verdict, "pass")
        self.assertEqual(report.checked_elements, 256)
        self.assertEqual(report.bound_violations, 0)
        self.assertEqual(report.violations, ())

    def test_tampered_code_detected(self):
        codes = [list(row) for row in self.quantized.codes]
        codes[0][0] += 1 if codes[0][0] < 7 else -1
        tampered = QuantizedMatrix(
            scheme=self.quantized.scheme, bits=4,
            group_size=32, clip_ratio=1,
            codes=tuple(tuple(r) for r in codes),
            scales=self.quantized.scales)
        report = verify_quantized(self.matrix, tampered)
        self.assertEqual(report.verdict, "fail")
        self.assertIn("codes do not match",
                      " ".join(report.violations))

    def test_scale_from_another_block_detected(self):
        other = quantize_matrix(
            tuple(tuple(v * 3 for v in row)
                  for row in self.matrix),
            scheme="per_channel", bits=4)
        tampered = QuantizedMatrix(
            scheme="per_channel", bits=4, group_size=32,
            clip_ratio=1, codes=self.quantized.codes,
            scales=other.scales)
        report = verify_quantized(self.matrix, tampered)
        self.assertEqual(report.verdict, "fail")
        self.assertIn("scales do not match",
                      " ".join(report.violations))

    def test_out_of_range_code_detected(self):
        codes = [list(row) for row in self.quantized.codes]
        codes[1][1] = 8
        tampered = QuantizedMatrix(
            scheme="per_channel", bits=4, group_size=32,
            clip_ratio=1,
            codes=tuple(tuple(r) for r in codes),
            scales=self.quantized.scales)
        report = verify_quantized(self.matrix, tampered)
        self.assertEqual(report.verdict, "fail")
        self.assertIn("outside the symmetric range",
                      " ".join(report.violations))

    def test_undeclared_clipping_detected(self):
        clipped = quantize_matrix(
            self.matrix, scheme="per_channel", bits=4,
            clip_ratio=0.5)
        undeclared = QuantizedMatrix(
            scheme="per_channel", bits=4, group_size=32,
            clip_ratio=1, codes=clipped.codes,
            scales=clipped.scales)
        report = verify_quantized(self.matrix, undeclared)
        self.assertEqual(report.verdict, "fail")
        declared = verify_quantized(self.matrix, clipped)
        self.assertEqual(declared.verdict, "pass")
        self.assertGreater(declared.clipped_elements, 0)

    def test_shape_mismatch_fails(self):
        smaller = quantize_matrix(
            self.matrix[:8], scheme="per_channel", bits=4)
        report = verify_quantized(self.matrix, smaller)
        self.assertEqual(report.verdict, "fail")
        self.assertIn("shape", " ".join(report.violations))

    def test_empty_matrix_reads_unknown(self):
        empty = QuantizedMatrix(
            scheme="per_token", bits=4, group_size=32,
            clip_ratio=1, codes=(), scales=())
        report = verify_quantized((), empty)
        self.assertEqual(report.verdict, "unknown")
        self.assertEqual(report.checked_elements, 0)

    def test_thin_evidence_reads_unknown(self):
        report = verify_quantized(
            self.matrix, self.quantized, min_elements=1000)
        self.assertEqual(report.verdict, "unknown")
        self.assertEqual(report.checked_elements, 256)


class ValidationTests(unittest.TestCase):
    def test_request_shape_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            block("x", [[1, 2]], [[1], [2]])
        with self.assertRaises(ValueError):
            block("x", [[1], [2, 3]], [[1], [2]])
        with self.assertRaises(ValueError):
            block("x", [], [])
        with self.assertRaises(ValueError):
            block("", [[1]], [[1]])

    def test_non_finite_and_bool_rejected(self):
        with self.assertRaises(ValueError):
            block("x", [[float("nan")]], [[1]])
        with self.assertRaises(ValueError):
            block("x", [[float("inf")]], [[1]])
        with self.assertRaises(ValueError):
            block("x", [[True]], [[1]])

    def test_planner_parameters_validated(self):
        with self.assertRaises(ValueError):
            KVQuantPlanner(bits=1)
        with self.assertRaises(ValueError):
            KVQuantPlanner(bits=17)
        with self.assertRaises(ValueError):
            KVQuantPlanner(group_size=0)
        with self.assertRaises(ValueError):
            KVQuantPlanner(clip_ratio=0)
        with self.assertRaises(ValueError):
            KVQuantPlanner(clip_ratio=1.5)
        with self.assertRaises(ValueError):
            KVQuantPlanner(scale_bytes=0)

    def test_plan_requests_validated(self):
        planner = KVQuantPlanner()
        with self.assertRaises(ValueError):
            planner.plan([])
        with self.assertRaises(ValueError):
            planner.plan([object()])
        request = block("dup", [[1]], [[1]])
        with self.assertRaises(ValueError):
            planner.plan([request, request])
        with self.assertRaises(ValueError):
            planner.plan([request], policy="per_head")
        with self.assertRaises(ValueError):
            planner.choose_policy([request], policies=())
        with self.assertRaises(ValueError):
            planner.choose_policy(
                [request],
                policies=("per_token", "per_token"))

    def test_quantize_matrix_validated(self):
        with self.assertRaises(ValueError):
            quantize_matrix(((1,),), scheme="per_head")
        with self.assertRaises(ValueError):
            quantize_matrix((), scheme="per_token")
        with self.assertRaises(ValueError):
            quantize_matrix(((1, 2), (3,)),
                            scheme="per_token")


class EvalTests(unittest.TestCase):
    def test_seeded_eval_shape_and_outcomes(self):
        report = run_kv_quant_eval(seed=42, per_family=2)
        families = report["families"]
        self.assertEqual(
            set(families),
            {"clean", "key_channel_outlier",
             "value_token_outlier", "both_outliers",
             "scattered_extremes"})
        both = families["both_outliers"]
        self.assertEqual(
            both["k_channel_v_token"]["chosen"], 2)
        scattered = families["scattered_extremes"]
        for policy in KV_QUANT_POLICIES:
            self.assertEqual(scattered[policy]["passed"], 0)
            self.assertEqual(scattered[policy]["chosen"], 0)


if __name__ == "__main__":
    unittest.main()
