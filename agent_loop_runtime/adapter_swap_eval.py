"""Seeded evaluation for LoRA adapter swap contracts.

Four workload families, each planned under lru, lfu,
admission, and pinned residency. Costs are scenario inputs
with seeded jitter, not measurements: 100 MB adapters, a
400 MB resident capacity (four adapters), loads at 2 GB/s
plus a 10 millisecond fixed term, 20 millisecond service, and
arrivals every 40 milliseconds on one serial server, so a
load stall queues behind it. Nothing here touches a GPU.

- ``hot_set_fits``: three adapters share the traffic and all
  fit. Every policy should pay only cold loads; admission
  pays one extra load per adapter for its second-touch rule,
  which is the honest price of the filter.
- ``thrash_cycle``: five adapters in strict rotation against
  room for four. LRU, LFU, and admission evict exactly the
  adapter needed next and load on every request. Pinning four
  of the five leaves one bypass per cycle and is the only
  policy that can pass the contract.
- ``one_hit_wonders``: three hot adapters exactly fill the cache and carry most traffic
  while a stream of never-repeated adapters passes through.
  LRU lets each one-hit adapter evict a hot one and the
  reload cascades; LFU does no better here, because the
  incoming one-hit adapter still evicts someone. The
  admission filter never retains a one-hit adapter, so only
  the one-hit requests themselves pay.
- ``wrong_pins``: the pin set names two cold adapters and
  fills half the cache, while traffic wants three others.
  Pinned is the harm case; the contract must refuse it while
  an unpinned policy passes.
"""

from __future__ import annotations

import random

from .adapter_swap import (
    Adapter,
    AdapterRequest,
    AdapterSwapContract,
    AdapterSwapPlanner,
)

__all__ = ["format_report", "run_adapter_swap_eval"]

_POLICIES = ("lru", "lfu", "admission", "pinned")
_CONTRACT = AdapterSwapContract(
    max_load_fraction=0.35,
    max_mean_latency_slowdown=3.0,
)


def _requests(rng: random.Random, names: list[str]) -> list:
    return [
        AdapterRequest(
            f"req-{i}", 0.04 * i, name,
            rng.uniform(0.018, 0.022))
        for i, name in enumerate(names)
    ]


def _planner(names: list[str], pinned=(),
             capacity_mb: float = 400.0) -> AdapterSwapPlanner:
    return AdapterSwapPlanner(
        [Adapter(name, 100.0) for name in names],
        capacity_mb=capacity_mb,
        load_bandwidth_mb_per_second=2000.0,
        load_fixed_seconds=0.01,
        pinned=pinned,
    )


def _family_hot_set(rng: random.Random):
    names = ["alpha", "beta", "gamma"]
    picks = [rng.choices(names, weights=[5, 3, 2])[0]
             for _ in range(120)]
    return _planner(names, pinned=("alpha", "beta")), \
        _requests(rng, picks)


def _family_thrash(rng: random.Random):
    names = ["a", "b", "c", "d", "e"]
    picks = [names[i % len(names)] for i in range(120)]
    return _planner(names, pinned=("a", "b", "c", "d")), \
        _requests(rng, picks)


def _family_one_hit(rng: random.Random):
    hot = ["alpha", "beta", "gamma"]
    picks = []
    unique = []
    for i in range(120):
        if i % 5 == 4:
            name = f"one-{i}"
            unique.append(name)
            picks.append(name)
        else:
            picks.append(hot[i % 3])
    return _planner(hot + unique, pinned=tuple(hot),
                    capacity_mb=300.0), _requests(rng, picks)


def _family_wrong_pins(rng: random.Random):
    names = ["alpha", "beta", "gamma", "cold-a", "cold-b"]
    picks = [rng.choices(names[:3], weights=[4, 3, 3])[0]
             for _ in range(120)]
    return _planner(names, pinned=("cold-a", "cold-b")), \
        _requests(rng, picks)


_FAMILIES = {
    "hot_set_fits": _family_hot_set,
    "thrash_cycle": _family_thrash,
    "one_hit_wonders": _family_one_hit,
    "wrong_pins": _family_wrong_pins,
}


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def run_adapter_swap_eval(seed: int = 42, per_family: int = 10) -> dict:
    if per_family < 1:
        raise ValueError("per_family must be at least 1")
    families: dict[str, dict] = {}
    for name, build in _FAMILIES.items():
        rng = random.Random(f"{seed}:{name}")
        rows = {key: [] for key in (
            f"{p}_{metric}" for p in _POLICIES for metric in (
                "load_fraction", "mean_latency", "slowdown",
                "pass"))}
        rows["chosen_pass"] = []
        for _ in range(per_family):
            planner, requests = build(rng)
            choice = planner.choose_policy(
                requests, _POLICIES, contract=_CONTRACT)
            rows["chosen_pass"].append(
                1.0 if choice.policy is not None else 0.0)
            for policy in _POLICIES:
                plan = choice.plans[policy]
                rows[f"{policy}_load_fraction"].append(
                    plan.load_fraction)
                rows[f"{policy}_mean_latency"].append(
                    plan.mean_latency_seconds)
                rows[f"{policy}_slowdown"].append(
                    plan.mean_latency_slowdown)
                rows[f"{policy}_pass"].append(
                    1.0 if choice.reports[policy].passed else 0.0)
        families[name] = {key: _mean(values)
                          for key, values in rows.items()}
    return {"seed": seed, "per_family": per_family,
            "families": families}


def format_report(report: dict) -> str:
    lines = [
        f"adapter swap eval: seed {report['seed']}, "
        f"{report['per_family']} scenarios per family",
        "family | load fraction lru | lfu | admission | pinned | "
        "mean latency lru | admission | pinned | "
        "pass lru | admission | pinned | chosen",
    ]
    for name, row in report["families"].items():
        lines.append(
            f"{name} | {row['lru_load_fraction']:.3f} | "
            f"{row['lfu_load_fraction']:.3f} | "
            f"{row['admission_load_fraction']:.3f} | "
            f"{row['pinned_load_fraction']:.3f} | "
            f"{row['lru_mean_latency']:.3f} | "
            f"{row['admission_mean_latency']:.3f} | "
            f"{row['pinned_mean_latency']:.3f} | "
            f"{row['lru_pass']:.2f} | {row['admission_pass']:.2f} | "
            f"{row['pinned_pass']:.2f} | {row['chosen_pass']:.2f}")
    return "\n".join(lines)
