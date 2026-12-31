#!/usr/bin/env python3
"""KV cache quantization contracts, end to end.

Four blocks of keys and values carry both outlier shapes
at once: one key channel runs 20 times large for every
token, and two value tokens run 20 times large across
all channels. Per token scales inherit the key failure,
per channel scales inherit the value failure, per group
scales buy the finest grid and pay for it in scale
storage, and the asymmetric scheme, per channel keys
with per token values, inherits neither failure. A
second batch prices clipping on constructed blocks
whose bulk sits inside [-2, 2) with one element at 40:
per tensor scales with and without a clip ratio, so the
finer grid for the bulk and the sacrificed outlier both
show in the accounting. Values are seeded
scenario inputs, not measurements. Nothing here touches
a GPU.

Usage: python3 examples/run_kv_quant_example.py
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime import (
    KV_QUANT_POLICIES,
    KVQuantContract,
    KVQuantPlanner,
    KVQuantRequest,
)

TOKENS = 64
CHANNELS = 32


def matrix(rng):
    return [[round(rng.gauss(0.0, 1.0), 4)
             for _ in range(CHANNELS)]
            for _ in range(TOKENS)]


def build_blocks():
    rng = random.Random("kv-quant-example")
    requests = []
    for index in range(4):
        keys = matrix(rng)
        values = matrix(rng)
        for row in keys:
            row[3] = round(row[3] * 20.0, 4)
        for token in (5, 41):
            values[token] = [
                round(value * 20.0, 4)
                for value in values[token]]
        requests.append(KVQuantRequest(
            f"block-{index}",
            tuple(tuple(row) for row in keys),
            tuple(tuple(row) for row in values)))
    return requests


def build_extreme_blocks():
    requests = []
    for index in range(4):
        def bulk(seed):
            return [[((token * 37 + channel * 17 + seed)
                      % 200 - 100) / 50.0
                     for channel in range(CHANNELS)]
                    for token in range(TOKENS)]
        keys = bulk(index)
        values = bulk(index + 50)
        keys[7][11] = 40.0
        values[19][2] = -40.0
        requests.append(KVQuantRequest(
            f"block-{index}",
            tuple(tuple(row) for row in keys),
            tuple(tuple(row) for row in values)))
    return requests


def main() -> int:
    planner = KVQuantPlanner(bits=4, group_size=8)
    contract = KVQuantContract(
        max_mean_abs_error=0.15,
        max_clipped_fraction=0.0,
        max_bound_violations=0,
        min_compression_ratio=3.0)
    requests = build_blocks()
    print("batch: key channel outlier and value token "
          "outliers, 4 bits")
    print("policy | mean err | key err | value err | "
          "compression | contract passed")
    for policy in KV_QUANT_POLICIES:
        plan = planner.plan(requests, policy=policy)
        print(
            f"{policy} | {plan.mean_abs_error:.4f} | "
            f"{plan.key_mean_abs_error:.4f} | "
            f"{plan.value_mean_abs_error:.4f} | "
            f"{plan.compression_ratio:.3f} | "
            f"{contract.check(plan).passed}")
    choice = planner.choose_policy(requests, contract=contract)
    print(f"chosen policy under contract: {choice.policy}")

    extreme = build_extreme_blocks()
    print("batch: bulk inside [-2, 2), one element at "
          "40, per tensor, 4 bits")
    print("clip ratio | mean err | max err | clipped | "
          "clipped max err")
    for clip_ratio in (1, 0.1, 0.05):
        clipping = KVQuantPlanner(
            bits=4, group_size=8, clip_ratio=clip_ratio)
        plan = clipping.plan(extreme, policy="per_tensor")
        print(
            f"{clip_ratio} | {plan.mean_abs_error:.4f} | "
            f"{plan.max_abs_error:.4f} | "
            f"{plan.clipped_elements} | "
            f"{plan.clipped_max_error:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
