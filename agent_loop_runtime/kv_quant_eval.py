"""Seeded evaluation for KV cache quantization contracts.

Five block families replayed under per tensor, per token,
per channel, asymmetric key channel value token, and per
group quantization at 4 bits with channel groups of 8.
Values are scenario inputs with seeded jitter, not
measurements: base entries are standard normal draws
rounded to four decimals, and the outlier families scale
one key channel or a few value tokens by a fixed factor.
The contract bounds mean absolute error, clipped
fraction, bound violations, and compression ratio
together, because a policy can win any one of them by
losing another: per group scales win mean error in
every family and fail compression in every family.
Maximum absolute error is reported but not bounded,
because in the outlier families it is set by the
outlier element rounding on its own coarse grid, which
every scheme shares; mean error is where damage to the
quiet elements shows. Nothing here touches a GPU.

- ``clean``: keys and values are plain normal draws. No
  channel or token dominates, so every scheme should
  land near the same error and the cheapest scale
  storage should win on compression. This is the false
  positive check: an asymmetric scheme that only looks
  good because the families are rigged for it would show
  up here as a loss against per tensor.
- ``key_channel_outlier``: one key channel is scaled by
  20 for every token, values stay clean. Per token key
  scales are set by the outlier channel, so every quiet
  key channel rounds on a grid 20 times too coarse. Per
  channel key scales isolate the outlier in its own
  column.
- ``value_token_outlier``: two value tokens are scaled
  by 20 across all channels, keys stay clean. Per
  channel value scales are set by the outlier tokens, so
  every quiet value token rounds on a grid sized for
  them. Per token value scales isolate the outliers in
  their own rows.
- ``both_outliers``: the key channel outlier and the
  value token outliers together. Each uniform scheme
  inherits one of the two failures; the asymmetric
  scheme inherits neither.
- ``scattered_extremes``: roughly one element in sixteen
  in both keys and values is scaled by 50, scattered so
  nearly every row, column, and channel group contains
  one. Scale placement cannot isolate outliers that are
  everywhere; that needs clipping or a rotation before
  quantizing, neither of which this planner does. The
  family keeps the result honest: the contract should
  reject every policy on mean error rather than crown
  the least bad grid.
"""

from __future__ import annotations

import random

from .kv_quant import (
    KV_QUANT_POLICIES,
    KVQuantContract,
    KVQuantPlanner,
    KVQuantRequest,
)

__all__ = [
    "format_report",
    "run_kv_quant_eval",
]

_TOKENS = 64
_CHANNELS = 32
_BLOCKS_PER_SCENARIO = 4
_OUTLIER_FACTOR = 20.0
_EXTREME_FACTOR = 50.0

_CONTRACT = KVQuantContract(
    max_mean_abs_error=0.15,
    max_clipped_fraction=0.0,
    max_bound_violations=0,
    min_compression_ratio=3.0,
)


def _matrix(rng: random.Random):
    return [[round(rng.gauss(0.0, 1.0), 4)
             for _ in range(_CHANNELS)]
            for _ in range(_TOKENS)]


def _requests(rng: random.Random, mutate):
    requests = []
    for index in range(_BLOCKS_PER_SCENARIO):
        keys = _matrix(rng)
        values = _matrix(rng)
        mutate(keys, values)
        requests.append(KVQuantRequest(
            f"block-{index}",
            tuple(tuple(row) for row in keys),
            tuple(tuple(row) for row in values)))
    return requests


def _family_clean(rng: random.Random):
    return _requests(rng, lambda keys, values: None)


def _scale_key_channel(keys, values):
    for row in keys:
        row[3] = round(row[3] * _OUTLIER_FACTOR, 4)


def _scale_value_tokens(keys, values):
    for token in (5, 41):
        values[token] = [
            round(value * _OUTLIER_FACTOR, 4)
            for value in values[token]]


def _family_key_channel_outlier(rng: random.Random):
    return _requests(rng, _scale_key_channel)


def _family_value_token_outlier(rng: random.Random):
    return _requests(rng, _scale_value_tokens)


def _family_both_outliers(rng: random.Random):
    def mutate(keys, values):
        _scale_key_channel(keys, values)
        _scale_value_tokens(keys, values)
    return _requests(rng, mutate)


def _family_scattered_extremes(rng: random.Random):
    def mutate(keys, values):
        for matrix in (keys, values):
            for token in range(_TOKENS):
                for channel in range(_CHANNELS):
                    if rng.random() < 1 / 16:
                        matrix[token][channel] = round(
                            matrix[token][channel]
                            * _EXTREME_FACTOR, 4)
    return _requests(rng, mutate)


_FAMILIES = {
    "clean": _family_clean,
    "key_channel_outlier": _family_key_channel_outlier,
    "value_token_outlier": _family_value_token_outlier,
    "both_outliers": _family_both_outliers,
    "scattered_extremes": _family_scattered_extremes,
}


def run_kv_quant_eval(seed: int = 42,
                      per_family: int = 10) -> dict:
    """Replay every family under every policy.

    Each scenario is a fresh set of blocks from the seeded
    generator. Reported figures are means across scenarios
    for error and compression, and the count of scenarios
    in which each policy passed the contract and was
    chosen.
    """
    planner = KVQuantPlanner(bits=4, group_size=8)
    families = {}
    for name, build in _FAMILIES.items():
        policy_rows = {
            policy: {
                "mean_abs_error": 0.0,
                "max_abs_error": 0.0,
                "key_mean_abs_error": 0.0,
                "value_mean_abs_error": 0.0,
                "compression_ratio": 0.0,
                "passed": 0,
                "chosen": 0,
            }
            for policy in KV_QUANT_POLICIES
        }
        for scenario in range(per_family):
            rng = random.Random(
                f"{seed}:{name}:{scenario}")
            requests = build(rng)
            choice = planner.choose_policy(
                requests, contract=_CONTRACT)
            for policy in KV_QUANT_POLICIES:
                plan = choice.plans[policy]
                row = policy_rows[policy]
                row["mean_abs_error"] += (
                    plan.mean_abs_error / per_family)
                row["max_abs_error"] += (
                    plan.max_abs_error / per_family)
                row["key_mean_abs_error"] += (
                    plan.key_mean_abs_error / per_family)
                row["value_mean_abs_error"] += (
                    plan.value_mean_abs_error / per_family)
                row["compression_ratio"] += (
                    plan.compression_ratio / per_family)
                if choice.reports[policy].passed:
                    row["passed"] += 1
                if choice.policy == policy:
                    row["chosen"] += 1
        families[name] = policy_rows
    return {
        "seed": seed,
        "per_family": per_family,
        "blocks_per_scenario": _BLOCKS_PER_SCENARIO,
        "tokens": _TOKENS,
        "channels": _CHANNELS,
        "bits": planner.bits,
        "group_size": planner.group_size,
        "contract": {
            "max_mean_abs_error":
                _CONTRACT.max_mean_abs_error,
            "max_clipped_fraction":
                _CONTRACT.max_clipped_fraction,
            "max_bound_violations":
                _CONTRACT.max_bound_violations,
            "min_compression_ratio":
                _CONTRACT.min_compression_ratio,
        },
        "families": families,
    }


def format_report(report: dict) -> str:
    lines = [
        f"seed {report['seed']}, "
        f"{report['per_family']} scenarios per family, "
        f"{report['blocks_per_scenario']} blocks of "
        f"{report['tokens']} tokens by "
        f"{report['channels']} channels, "
        f"{report['bits']} bits, group size "
        f"{report['group_size']}",
        "policy | mean err | max err | key err | "
        "value err | compression | passed | chosen",
    ]
    for name, policy_rows in report["families"].items():
        lines.append(f"family: {name}")
        for policy in KV_QUANT_POLICIES:
            row = policy_rows[policy]
            lines.append(
                f"{policy} | {row['mean_abs_error']:.4f} | "
                f"{row['max_abs_error']:.4f} | "
                f"{row['key_mean_abs_error']:.4f} | "
                f"{row['value_mean_abs_error']:.4f} | "
                f"{row['compression_ratio']:.3f} | "
                f"{row['passed']}/{report['per_family']} | "
                f"{row['chosen']}/{report['per_family']}")
    return "\n".join(lines)
