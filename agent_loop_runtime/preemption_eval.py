"""Seeded evaluation for KV cache preemption recovery contracts.

Four workload families, each planned under recompute, swap,
and cheapest recovery, plus a guarded variant where the family
is about thrash. Costs are scenario inputs with seeded jitter,
not measurements: 20 microseconds per recomputed token, 0.5
milliseconds per decode step, 64 KiB of key-value state per
token, and a swap link whose speed is the variable under
test. Nothing here touches a GPU.

- ``long_context_fast_link``: long prompts, fast swap link.
  Swap should beat recompute by a wide margin and cheapest
  should track swap.
- ``short_context_fixed_cost``: short prompts, a swap fixed
  cost that dwarfs the transfer. Swap is the harm case and
  cheapest should track recompute.
- ``slow_link``: long prompts, a link so slow that swap is
  catastrophic. Cheapest must refuse swap entirely; that
  refusal is the safety property.
- ``thrash_guard``: many sequences against a tight capacity.
  Unguarded cheapest resumes victims into the same pressure
  and preempts them again; the guard holds a twice-preempted
  sequence out until its full final context fits.
"""

from __future__ import annotations

import random

from .preemption import (
    PreemptionPlanner,
    RecoveryContract,
    RecoveryCostModel,
    RunningSequence,
)

__all__ = ["format_report", "run_preemption_eval"]

_RECOMPUTE_PER_TOKEN = 20e-6
_DECODE_STEP = 0.0005
_KV_BYTES_PER_TOKEN = 64 * 1024


def _planner(*, capacity: int, bandwidth: float,
             swap_fixed: float = 0.0) -> PreemptionPlanner:
    return PreemptionPlanner(
        RecoveryCostModel(
            recompute_seconds_per_token=_RECOMPUTE_PER_TOKEN,
            swap_bandwidth_bytes_per_second=bandwidth,
            kv_bytes_per_token=_KV_BYTES_PER_TOKEN,
            swap_fixed_seconds=swap_fixed,
        ),
        capacity_tokens=capacity,
        decode_seconds_per_step=_DECODE_STEP,
    )


def _family_long_context(rng: random.Random):
    requests = [
        RunningSequence(f"seq-{i}", 0.01 * i,
                        rng.randint(3500, 4500), rng.randint(1500, 2500))
        for i in range(8)
    ]
    return _planner(capacity=20000, bandwidth=16e9), requests


def _family_short_context(rng: random.Random):
    requests = [
        RunningSequence(f"seq-{i}", 0.005 * i,
                        rng.randint(256, 512), rng.randint(400, 700))
        for i in range(10)
    ]
    return (_planner(capacity=3500, bandwidth=16e9, swap_fixed=0.05),
            requests)


def _family_slow_link(rng: random.Random):
    requests = [
        RunningSequence(f"seq-{i}", 0.01 * i,
                        rng.randint(3500, 4500), rng.randint(1500, 2500))
        for i in range(8)
    ]
    return _planner(capacity=20000, bandwidth=0.25e9), requests


def _family_thrash(rng: random.Random):
    requests = [RunningSequence("low", 0.0, 800, 1800, priority=0)]
    requests += [
        RunningSequence(f"hi-{i}", 0.12 * i,
                        rng.randint(1300, 1600), rng.randint(280, 340),
                        priority=1)
        for i in range(10)
    ]
    return _planner(capacity=2800, bandwidth=16e9), requests


_FAMILIES = {
    "long_context_fast_link": _family_long_context,
    "short_context_fixed_cost": _family_short_context,
    "slow_link": _family_slow_link,
    "thrash_guard": _family_thrash,
}

_CONTRACT = RecoveryContract(
    max_preemptions_per_sequence=3,
    max_makespan_slowdown=2.5,
)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def run_preemption_eval(seed: int = 42, per_family: int = 10) -> dict:
    if per_family < 1:
        raise ValueError("per_family must be at least 1")
    families: dict[str, dict] = {}
    for name, build in _FAMILIES.items():
        rng = random.Random(f"{seed}:{name}")
        rows = {key: [] for key in (
            "recompute_makespan", "swap_makespan", "cheapest_makespan",
            "guarded_makespan", "recompute_recovery", "swap_recovery",
            "cheapest_recovery", "preemptions", "guarded_preemptions",
            "thrash", "guarded_thrash", "cheapest_swap_resumes",
            "cheapest_pass", "recompute_pass", "swap_pass",
            "guarded_pass", "guarded_recovery",
        )}
        for _ in range(per_family):
            planner, requests = build(rng)
            plans = {
                policy: planner.plan(requests, policy=policy)
                for policy in ("recompute", "swap", "cheapest")
            }
            guarded = planner.plan(requests, policy="cheapest",
                                   thrash_guard_after=2)
            for policy, plan in plans.items():
                rows[f"{policy}_makespan"].append(plan.makespan_seconds)
                rows[f"{policy}_recovery"].append(
                    plan.total_recovery_seconds)
                rows[f"{policy}_pass"].append(
                    1.0 if _CONTRACT.check(plan).passed else 0.0)
            rows["guarded_makespan"].append(guarded.makespan_seconds)
            rows["guarded_pass"].append(
                1.0 if _CONTRACT.check(guarded).passed else 0.0)
            rows["preemptions"].append(
                float(plans["cheapest"].total_preemptions))
            rows["guarded_preemptions"].append(
                float(guarded.total_preemptions))
            rows["thrash"].append(
                float(plans["cheapest"].thrash_preemptions))
            rows["guarded_thrash"].append(
                float(guarded.thrash_preemptions))
            rows["cheapest_swap_resumes"].append(float(sum(
                seq.recovery_modes.count("swap")
                for seq in plans["cheapest"].sequences)))
            rows["guarded_recovery"].append(
                guarded.total_recovery_seconds)
        families[name] = {key: _mean(values)
                          for key, values in rows.items()}
    return {"seed": seed, "per_family": per_family, "families": families}


def format_report(report: dict) -> str:
    lines = [
        f"preemption recovery eval: seed {report['seed']}, "
        f"{report['per_family']} scenarios per family",
        "family | makespan recompute | swap | cheapest | guarded | "
        "recovery recompute | swap | cheapest | preemptions | "
        "guarded preemptions | pass cheapest",
    ]
    for name, row in report["families"].items():
        lines.append(
            f"{name} | {row['recompute_makespan']:.3f} | "
            f"{row['swap_makespan']:.3f} | "
            f"{row['cheapest_makespan']:.3f} | "
            f"{row['guarded_makespan']:.3f} | "
            f"{row['recompute_recovery']:.3f} | "
            f"{row['swap_recovery']:.3f} | "
            f"{row['cheapest_recovery']:.3f} | "
            f"{row['preemptions']:.1f} | "
            f"{row['guarded_preemptions']:.1f} | "
            f"{row['cheapest_pass']:.2f}")
    return "\n".join(lines)
