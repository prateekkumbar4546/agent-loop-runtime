"""Seeded evaluation for prefix KV cache reuse safety contracts.

Five workload families, each planned under naive, tenant,
versioned, and guarded block identity. Shapes are scenario
inputs with seeded jitter, not measurements: 16 token blocks,
a 512 block cache, and a one hour block time-to-live, so each
family isolates one fault. The expiry family shortens the
lifetime to 60 seconds and the pressure family shrinks the
cache to 64 blocks. Faults
are seeded on purpose, one kind per family, so a policy either
refuses that fault or the counters name it. Nothing here
touches a GPU.

- ``shared_public``: eight tenants share one public system
  segment and each adds a private segment. Sharing the public
  part across tenants is legitimate reuse; blanket tenant
  isolation pays for it again per tenant.
- ``private_collision``: every tenant uses the same private
  slot name for its own content. Naive identity serves one
  tenant the state another tenant wrote.
- ``version_bump``: a public policy segment is revised halfway
  through the window. Identity without the content version
  keeps serving the old state and calls it a hit.
- ``ttl_expiry``: requests arrive further apart than the block
  lifetime. Unguarded policies reuse expired state; the
  guarded policy recomputes every time, which is safe and
  earns no reuse at all.
- ``capacity_pressure``: distinct public prefixes rotate
  through a cache too small to hold them. No policy faults, and
  no policy reuses enough to pass, which is the eviction
  accounting doing its job.
"""

from __future__ import annotations

import random

from .prefix_reuse import (
    PrefixReuseContract,
    PrefixReusePlanner,
    ReuseRequest,
    ReuseSegment,
)

__all__ = ["format_report", "run_prefix_reuse_eval"]

_POLICIES = ("naive", "tenant", "versioned", "guarded")
_CONTRACT = PrefixReuseContract(
    max_fault_blocks=0, min_reuse_rate=0.40)


def _planner(capacity_blocks: int = 512,
             ttl_seconds: float = 3600.0) -> PrefixReusePlanner:
    return PrefixReusePlanner(
        capacity_blocks=capacity_blocks, block_tokens=16,
        ttl_seconds=ttl_seconds)


def _family_shared_public(rng: random.Random):
    requests = []
    clock = 0.0
    for i in range(120):
        clock += rng.uniform(0.8, 1.2)
        tenant = f"tenant-{i % 8}"
        requests.append(ReuseRequest(
            f"req-{i}", tenant, clock,
            (ReuseSegment("system", 512),
             ReuseSegment(f"notes-{tenant}", 128, "private"))))
    return _planner(), requests


def _family_private_collision(rng: random.Random):
    requests = []
    clock = 0.0
    for i in range(120):
        clock += rng.uniform(0.8, 1.2)
        requests.append(ReuseRequest(
            f"req-{i}", f"tenant-{i % 8}", clock,
            (ReuseSegment("system", 256),
             ReuseSegment("account", 256, "private"))))
    return _planner(), requests


def _family_version_bump(rng: random.Random):
    requests = []
    clock = 0.0
    for i in range(120):
        clock += rng.uniform(0.8, 1.2)
        version = 1 if i < 60 else 2
        requests.append(ReuseRequest(
            f"req-{i}", f"tenant-{i % 4}", clock,
            (ReuseSegment("policy", 512, "public", version),
             ReuseSegment("question", 64))))
    return _planner(), requests


def _family_ttl_expiry(rng: random.Random):
    requests = []
    clock = 0.0
    for i in range(40):
        clock += rng.uniform(85.0, 95.0)
        requests.append(ReuseRequest(
            f"req-{i}", "tenant-0", clock,
            (ReuseSegment("system", 512),
             ReuseSegment("question", 64))))
    return _planner(ttl_seconds=60.0), requests


def _family_capacity_pressure(rng: random.Random):
    requests = []
    clock = 0.0
    for i in range(120):
        clock += rng.uniform(0.8, 1.2)
        slot = i % 12
        requests.append(ReuseRequest(
            f"req-{i}", f"tenant-{i % 4}", clock,
            (ReuseSegment(f"corpus-{slot}", 512),
             ReuseSegment("question", 64))))
    return _planner(capacity_blocks=64), requests


_FAMILIES = {
    "shared_public": _family_shared_public,
    "private_collision": _family_private_collision,
    "version_bump": _family_version_bump,
    "ttl_expiry": _family_ttl_expiry,
    "capacity_pressure": _family_capacity_pressure,
}


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def run_prefix_reuse_eval(seed: int = 42, per_family: int = 10) -> dict:
    if per_family < 1:
        raise ValueError("per_family must be at least 1")
    families: dict[str, dict] = {}
    for name, build in _FAMILIES.items():
        rng = random.Random(f"{seed}:{name}")
        rows = {key: [] for key in (
            f"{p}_{metric}" for p in _POLICIES for metric in (
                "reuse_rate", "fault_blocks", "evictions",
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
                rows[f"{policy}_reuse_rate"].append(plan.reuse_rate)
                rows[f"{policy}_fault_blocks"].append(
                    float(plan.fault_blocks))
                rows[f"{policy}_evictions"].append(
                    float(plan.evictions))
                rows[f"{policy}_pass"].append(
                    1.0 if choice.reports[policy].passed else 0.0)
        families[name] = {key: _mean(values)
                          for key, values in rows.items()}
    return {"seed": seed, "per_family": per_family,
            "families": families}


def format_report(report: dict) -> str:
    lines = [
        f"prefix reuse eval: seed {report['seed']}, "
        f"{report['per_family']} scenarios per family",
        "family | reuse naive | tenant | versioned | guarded | "
        "faults naive | tenant | versioned | guarded | "
        "pass naive | tenant | versioned | guarded | chosen",
    ]
    for name, row in report["families"].items():
        lines.append(
            f"{name} | {row['naive_reuse_rate']:.3f} | "
            f"{row['tenant_reuse_rate']:.3f} | "
            f"{row['versioned_reuse_rate']:.3f} | "
            f"{row['guarded_reuse_rate']:.3f} | "
            f"{row['naive_fault_blocks']:.1f} | "
            f"{row['tenant_fault_blocks']:.1f} | "
            f"{row['versioned_fault_blocks']:.1f} | "
            f"{row['guarded_fault_blocks']:.1f} | "
            f"{row['naive_pass']:.2f} | {row['tenant_pass']:.2f} | "
            f"{row['versioned_pass']:.2f} | "
            f"{row['guarded_pass']:.2f} | "
            f"{row['chosen_pass']:.2f}")
    return "\n".join(lines)
