"""Seeded eval for attention sink KV eviction contracts.

Each family builds sequences whose cumulative attention
mass has one shape, then replays every policy under the
same budget. Mass shapes are scenario inputs with seeded
jitter, not measurements from a model: sink and local
mass, local mass only, heavy hitters scattered through
the middle, sink mass only, and uniform mass, which is
the shape no eviction policy can compress. The contract
bounds retained mass at least 0.80, worst request at
least 0.75, sink and recent retention at 1.0, and
retained token fraction at most 0.20, so keeping
everything fails on memory and dropping the sinks fails
even when the mass looks fine.
"""

from __future__ import annotations

import random

from .kv_eviction import (
    KV_EVICTION_POLICIES,
    KVEvictionContract,
    KVEvictionPlanner,
    KVEvictionRequest,
)

TOKENS = 1024
BUDGET_TOKENS = 128
SINK_TOKENS = 4
WINDOW_TOKENS = 64
# 2 (keys and values) x 32 layers x 8 KV heads x 128 head
# dimension x 2 bytes. A stated shape for byte accounting,
# not a claim about any particular model.
KV_BYTES_PER_TOKEN = 2 * 32 * 8 * 128 * 2
FAMILIES = (
    "sink_and_local",
    "local_only",
    "scattered_heavy",
    "sink_only",
    "uniform",
)


def _normalised(weights):
    total = sum(weights)
    return tuple(round(weight / total, 8) for weight in weights)


def _family_mass(family: str, rng: random.Random) -> tuple:
    weights = [rng.uniform(0.5, 1.5) for _ in range(TOKENS)]
    if family == "uniform":
        return _normalised(weights)
    if family in ("sink_and_local", "sink_only"):
        for pos in range(SINK_TOKENS):
            weights[pos] += TOKENS * rng.uniform(0.80, 1.00)
    if family in ("sink_and_local", "local_only"):
        for pos in range(TOKENS - WINDOW_TOKENS, TOKENS):
            weights[pos] += TOKENS * rng.uniform(0.048, 0.064)
    if family == "local_only":
        for pos in range(TOKENS - 2 * WINDOW_TOKENS,
                         TOKENS - WINDOW_TOKENS):
            weights[pos] += TOKENS * rng.uniform(0.008, 0.012)
    if family == "scattered_heavy":
        for pos in rng.sample(
                range(SINK_TOKENS, TOKENS - WINDOW_TOKENS), 40):
            weights[pos] += TOKENS * rng.uniform(0.16, 0.24)
        for pos in range(SINK_TOKENS):
            weights[pos] += TOKENS * rng.uniform(0.016, 0.024)
        for pos in range(TOKENS - WINDOW_TOKENS, TOKENS):
            weights[pos] += TOKENS * rng.uniform(0.004, 0.008)
    return _normalised(weights)


def run_kv_eviction_eval(seed: int = 42,
                         per_family: int = 10) -> dict:
    planner = KVEvictionPlanner(
        budget_tokens=BUDGET_TOKENS,
        sink_tokens=SINK_TOKENS,
        window_tokens=WINDOW_TOKENS)
    contract = KVEvictionContract(
        min_retained_mass_fraction=0.80,
        min_worst_request_retained_fraction=0.75,
        min_sink_retention_fraction=1.0,
        min_recent_retention_fraction=1.0,
        max_retained_token_fraction=0.20)
    families = {}
    for family in FAMILIES:
        totals = {
            policy: {
                "retained_mass": 0.0,
                "sink_retention": 0.0,
                "recent_retention": 0.0,
                "largest_evicted_run": 0.0,
                "passed": 0.0,
            }
            for policy in KV_EVICTION_POLICIES
        }
        chosen = {policy: 0.0 for policy in KV_EVICTION_POLICIES}
        chosen_none = 0.0
        saved_bytes = 0.0
        for scenario in range(per_family):
            rng = random.Random(
                f"kv-eviction-{seed}-{family}-{scenario}")
            requests = [
                KVEvictionRequest(
                    f"{family}-{scenario}-{index}",
                    _family_mass(family, rng),
                    kv_bytes_per_token=KV_BYTES_PER_TOKEN)
                for index in range(4)
            ]
            for policy in KV_EVICTION_POLICIES:
                plan = planner.plan(requests, policy)
                totals[policy]["retained_mass"] += (
                    plan.retained_mass_fraction)
                totals[policy]["sink_retention"] += (
                    plan.sink_retention_fraction)
                totals[policy]["recent_retention"] += (
                    plan.recent_retention_fraction)
                totals[policy]["largest_evicted_run"] += (
                    plan.largest_evicted_run)
                if contract.check(plan).passed:
                    totals[policy]["passed"] += 1
            choice = planner.choose_policy(
                requests, contract=contract)
            if choice is None:
                chosen_none += 1
            else:
                chosen[choice.policy] += 1
                saved_bytes += choice.plan.saved_bytes
        families[family] = {
            "policies": {
                policy: {
                    key: value / per_family
                    for key, value in totals[policy].items()
                }
                for policy in KV_EVICTION_POLICIES
            },
            "chosen": {
                policy: count / per_family
                for policy, count in chosen.items()
            },
            "chosen_none": chosen_none / per_family,
            "mean_saved_bytes_chosen": saved_bytes / per_family,
        }
    return {
        "seed": seed,
        "per_family": per_family,
        "tokens": TOKENS,
        "budget_tokens": BUDGET_TOKENS,
        "sink_tokens": SINK_TOKENS,
        "window_tokens": WINDOW_TOKENS,
        "kv_bytes_per_token": KV_BYTES_PER_TOKEN,
        "families": families,
    }


def format_report(report: dict) -> str:
    lines = [
        "family | policy | retained mass | sink kept | "
        "recent kept | largest evicted run | pass rate | "
        "chosen rate",
    ]
    for family, data in report["families"].items():
        for policy in KV_EVICTION_POLICIES:
            stats = data["policies"][policy]
            lines.append(
                f"{family} | {policy} | "
                f"{stats['retained_mass']:.4f} | "
                f"{stats['sink_retention']:.2f} | "
                f"{stats['recent_retention']:.2f} | "
                f"{stats['largest_evicted_run']:.1f} | "
                f"{stats['passed']:.2f} | "
                f"{data['chosen'][policy]:.2f}")
        lines.append(
            f"{family} | chosen none | "
            f"{data['chosen_none']:.2f} | mean saved bytes "
            f"when chosen "
            f"{data['mean_saved_bytes_chosen']:.0f}")
    return "\n".join(lines)
