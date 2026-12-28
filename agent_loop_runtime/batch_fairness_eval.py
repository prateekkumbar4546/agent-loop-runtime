"""Seeded evaluation for continuous batching admission fairness.

Five workload families, each planned under fcfs, shortest,
priority, and aging admission. Shapes are scenario inputs with
seeded jitter, not measurements: decode steps are the clock,
slots are the only resource, and each family isolates one way
a waiting request gets left behind. The contract bounds
maximum wait at 120 steps, maximum overtakes at 40, Jain index
over per-tenant mean slowdown at least 0.70, and mean slowdown
at most 5. Nothing here touches a GPU.

- ``balanced_mix``: moderate load, mixed tiers and lengths
  across four tenants. Every policy should pass, and the
  choice is about mean slowdown, not survival.
- ``short_stream``: one long request arrives just after the
  batch fills, then short requests keep arriving. Shortest
  admission passes it until the stream ends; arrival order and
  aging do not.
- ``priority_flood``: one low tier request under a sustained
  higher tier stream that saturates the batch. Strict
  priority and shortest both starve it; aging caps the wait
  near the promotion bound.
- ``tenant_flood``: one tenant offers most of the work and
  every policy here is tenant blind. No candidate passes,
  which is the honest result: this failure needs a quota, not
  a better ordering among these four.
- ``urgent_burst``: low tier requests queue long enough to age
  past a fresh urgent tier. Aging is the harm case here, and
  the top tier mean wait column is where it shows.
"""

from __future__ import annotations

import random

from .batch_fairness import (
    BatchFairnessContract,
    BatchFairnessPlanner,
    BatchRequest,
)

__all__ = ["format_report", "run_batch_fairness_eval"]

_POLICIES = ("fcfs", "shortest", "priority", "aging")
_CONTRACT = BatchFairnessContract(
    max_wait_steps=120, max_overtakes=40,
    min_jain_index=0.70, max_mean_slowdown=5.0)


def _family_balanced_mix(rng: random.Random):
    requests = []
    step = 0
    for i in range(160):
        step += rng.randint(6, 7)
        requests.append(BatchRequest(
            f"req-{i}", f"tenant-{i % 4}", step,
            rng.randint(30, 70), rng.randint(0, 2)))
    planner = BatchFairnessPlanner(
        max_running=8, aging_interval_steps=25.0)
    return planner, requests


def _family_short_stream(rng: random.Random):
    requests = [
        BatchRequest(f"fill-{i}", "tenant-a", 0, 12, 1)
        for i in range(4)]
    requests.append(BatchRequest("victim", "tenant-b", 1, 200, 1))
    step = 0
    for i in range(70):
        step += rng.randint(2, 4)
        requests.append(BatchRequest(
            f"short-{i}", "tenant-a", step,
            rng.randint(10, 14), 1))
    planner = BatchFairnessPlanner(
        max_running=4, aging_interval_steps=25.0)
    return planner, requests


def _family_priority_flood(rng: random.Random):
    requests = [
        BatchRequest(f"fill-{i}", "tenant-a", 0, 20, 2)
        for i in range(4)]
    requests.append(BatchRequest("victim", "tenant-b", 1, 40, 0))
    step = 0
    for i in range(80):
        step += rng.randint(4, 6)
        requests.append(BatchRequest(
            f"high-{i}", "tenant-a", step,
            rng.randint(18, 22), 2))
    planner = BatchFairnessPlanner(
        max_running=4, aging_interval_steps=25.0)
    return planner, requests


def _family_tenant_flood(rng: random.Random):
    requests = []
    step = 0
    for i in range(140):
        step += rng.randint(0, 2)
        requests.append(BatchRequest(
            f"flood-{i}", "tenant-flood", step,
            rng.randint(25, 35), 1))
    for i in range(12):
        requests.append(BatchRequest(
            f"victim-{i}", "tenant-victim", 10 * i,
            rng.randint(25, 35), 1))
    planner = BatchFairnessPlanner(
        max_running=6, aging_interval_steps=25.0)
    return planner, requests


def _family_urgent_burst(rng: random.Random):
    requests = []
    for i in range(60):
        requests.append(BatchRequest(
            f"low-{i}", "tenant-a", rng.randint(0, 30),
            rng.randint(50, 70), 0))
    for i in range(12):
        requests.append(BatchRequest(
            f"urgent-{i}", "tenant-b", 200 + rng.randint(0, 20),
            rng.randint(15, 25), 3))
    planner = BatchFairnessPlanner(
        max_running=4, aging_interval_steps=25.0)
    return planner, requests


_FAMILIES = {
    "balanced_mix": _family_balanced_mix,
    "short_stream": _family_short_stream,
    "priority_flood": _family_priority_flood,
    "tenant_flood": _family_tenant_flood,
    "urgent_burst": _family_urgent_burst,
}


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def run_batch_fairness_eval(seed: int = 42,
                            per_family: int = 10) -> dict:
    if per_family < 1:
        raise ValueError("per_family must be at least 1")
    families: dict[str, dict] = {}
    for name, build in _FAMILIES.items():
        rng = random.Random(f"{seed}:{name}")
        rows = {key: [] for key in (
            f"{p}_{metric}" for p in _POLICIES for metric in (
                "max_wait", "max_overtakes", "mean_slowdown",
                "jain", "top_tier_wait", "pass"))}
        rows["chosen_pass"] = []
        for _ in range(per_family):
            planner, requests = build(rng)
            choice = planner.choose_policy(
                requests, _POLICIES, contract=_CONTRACT)
            rows["chosen_pass"].append(
                1.0 if choice.policy is not None else 0.0)
            top_tier = max(r.priority for r in requests)
            for policy in _POLICIES:
                plan = choice.plans[policy]
                rows[f"{policy}_max_wait"].append(
                    float(plan.max_wait_steps))
                rows[f"{policy}_max_overtakes"].append(
                    float(plan.max_overtakes))
                rows[f"{policy}_mean_slowdown"].append(
                    plan.mean_slowdown)
                rows[f"{policy}_jain"].append(plan.jain_index)
                rows[f"{policy}_top_tier_wait"].append(
                    plan.mean_wait_by_priority.get(top_tier, 0.0))
                rows[f"{policy}_pass"].append(
                    1.0 if choice.reports[policy].passed else 0.0)
        families[name] = {key: _mean(values)
                          for key, values in rows.items()}
    return {"seed": seed, "per_family": per_family,
            "families": families}


def format_report(report: dict) -> str:
    lines = [
        f"batch fairness eval: seed {report['seed']}, "
        f"{report['per_family']} scenarios per family",
        "family | max wait fcfs | shortest | priority | aging | "
        "overtakes shortest | priority | aging | "
        "slowdown fcfs | shortest | aging | "
        "jain aging | top wait priority | aging | "
        "pass fcfs | shortest | priority | aging | chosen",
    ]
    for name, row in report["families"].items():
        lines.append(
            f"{name} | {row['fcfs_max_wait']:.0f} | "
            f"{row['shortest_max_wait']:.0f} | "
            f"{row['priority_max_wait']:.0f} | "
            f"{row['aging_max_wait']:.0f} | "
            f"{row['shortest_max_overtakes']:.0f} | "
            f"{row['priority_max_overtakes']:.0f} | "
            f"{row['aging_max_overtakes']:.0f} | "
            f"{row['fcfs_mean_slowdown']:.2f} | "
            f"{row['shortest_mean_slowdown']:.2f} | "
            f"{row['aging_mean_slowdown']:.2f} | "
            f"{row['aging_jain']:.2f} | "
            f"{row['priority_top_tier_wait']:.0f} | "
            f"{row['aging_top_tier_wait']:.0f} | "
            f"{row['fcfs_pass']:.2f} | "
            f"{row['shortest_pass']:.2f} | "
            f"{row['priority_pass']:.2f} | "
            f"{row['aging_pass']:.2f} | "
            f"{row['chosen_pass']:.2f}")
    return "\n".join(lines)
