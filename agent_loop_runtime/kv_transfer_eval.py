"""Seeded evaluation for KV transfer contracts.

Six workload families, each planned under fcfs, smallest,
deadline, and fair_share transfer ordering. Shapes are
scenario inputs with seeded jitter, not measurements: one
prefill engine at 100,000 tokens per second, 100,000
key-value bytes per prompt token, and one shared link at
1,000,000,000 bytes per second unless a family says
otherwise, so a transfer takes ten times as long per token
as prefill and the link queue is where time to first token
is decided. The contract bounds mean time to first token at
2.0 seconds and deadline miss fraction at 0.01. Nothing
here touches a GPU.

- ``balanced_mix``: moderate load, mixed sizes across four
  tenants. The queue stays shallow, every policy passes,
  and ordering barely matters.
- ``bulk_flood``: six bulk prompts from one tenant arrive
  together, then interactive requests stream in behind
  them. Arrival order leaves the interactive tenant queued
  behind bulk state; the other three policies move it
  ahead.
- ``deadline_mix``: each wave queues many small loose
  budget transfers ahead of one large tight budget
  transfer. Smallest-first and arrival order both serve
  the small queue first and the large request misses;
  deadline ordering is the only policy that protects it,
  at the highest mean time to first token on the row.
- ``link_saturation``: offered transfer work far exceeds
  the link. Smallest-first improves the mean and still
  misses most deadlines. No policy passes, which is the
  honest result: this failure needs bandwidth, fewer
  bytes, or recompute, not a better queue order.
- ``fair_share_harm``: one tenant sends many tiny loose
  budget requests while another sends large urgent ones.
  Fairness by bytes moved keeps the tiny tenant ahead
  because its byte count stays low, and about a fifth of
  the urgent requests miss. Deadline ordering passes.
- ``slow_link``: the link drops to a tenth of the bandwidth
  and requests arrive far enough apart that nothing queues.
  Every request still misses, at slowdown 1.0, because the
  transfer alone exceeds the budget. Recompute on the
  decode worker is cheaper at these prompt lengths, past
  the break-even the row reports.
"""

from __future__ import annotations

import random

from .kv_transfer import (
    KVTransferContract,
    KVTransferPlanner,
    TransferRequest,
)

__all__ = ["format_report", "run_kv_transfer_eval"]

_POLICIES = ("fcfs", "smallest", "deadline", "fair_share")
_CONTRACT = KVTransferContract(
    max_mean_ttft_seconds=2.0, max_deadline_miss_fraction=0.01)


def _planner(**overrides) -> KVTransferPlanner:
    settings = {
        "prefill_tokens_per_second": 100_000,
        "link_bytes_per_second": 1_000_000_000,
        "bytes_per_token": 100_000,
        "transfer_fixed_seconds": 0.001,
        "recompute_tokens_per_second": 20_000,
        "recompute_fixed_seconds": 0.05,
    }
    settings.update(overrides)
    return KVTransferPlanner(**settings)


def _jitter(rng: random.Random, tokens: int) -> int:
    return max(1, round(tokens * rng.uniform(0.9, 1.1)))


def _family_balanced_mix(rng: random.Random):
    requests = []
    arrival = 0.0
    for i in range(80):
        arrival += rng.uniform(0.12, 0.18)
        requests.append(TransferRequest(
            f"req-{i}", f"tenant-{i % 4}", arrival,
            rng.randint(500, 1500), 1.0))
    return _planner(), requests


def _family_bulk_flood(rng: random.Random):
    requests = [
        TransferRequest(f"bulk-{i}", "tenant-bulk", 0.0,
                        _jitter(rng, 8000), 10.0)
        for i in range(6)]
    requests.extend(
        TransferRequest(f"interactive-{i}", "tenant-interactive",
                        0.2 + 0.5 * i, _jitter(rng, 500), 1.0)
        for i in range(12))
    return _planner(), requests


def _family_deadline_mix(rng: random.Random):
    requests = []
    for wave in range(6):
        base = 3.0 * wave
        requests.append(TransferRequest(
            f"fill-{wave}", "tenant-a", base,
            _jitter(rng, 6000), 5.0))
        requests.extend(
            TransferRequest(f"small-{wave}-{i}", "tenant-b", base,
                            _jitter(rng, 400), 5.0)
            for i in range(30))
        requests.append(TransferRequest(
            f"large-{wave}", "tenant-a", base + 0.1,
            _jitter(rng, 6000), 1.4))
    return _planner(), requests


def _family_link_saturation(rng: random.Random):
    requests = [
        TransferRequest(f"req-{i}", f"tenant-{i % 3}", 0.05 * i,
                        rng.randint(2000, 6000), 1.0)
        for i in range(60)]
    return _planner(), requests


def _family_fair_share_harm(rng: random.Random):
    requests = []
    for wave in range(6):
        base = 4.0 * wave
        requests.append(TransferRequest(
            f"fill-{wave}", "tenant-urgent", base,
            _jitter(rng, 5000), 5.0))
        requests.extend(
            TransferRequest(f"tiny-{wave}-{i}", "tenant-tiny", base,
                            _jitter(rng, 300), 5.0)
            for i in range(40))
        requests.append(TransferRequest(
            f"urgent-{wave}", "tenant-urgent", base + 0.1,
            _jitter(rng, 5000), 1.15))
    return _planner(), requests


def _family_slow_link(rng: random.Random):
    requests = [
        TransferRequest(f"req-{i}", f"tenant-{i % 2}", 5.0 * i,
                        rng.randint(3000, 5000), 1.0)
        for i in range(20)]
    planner = _planner(link_bytes_per_second=100_000_000)
    return planner, requests


_FAMILIES = {
    "balanced_mix": _family_balanced_mix,
    "bulk_flood": _family_bulk_flood,
    "deadline_mix": _family_deadline_mix,
    "link_saturation": _family_link_saturation,
    "fair_share_harm": _family_fair_share_harm,
    "slow_link": _family_slow_link,
}


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def run_kv_transfer_eval(seed: int = 42,
                         per_family: int = 10) -> dict:
    if per_family < 1:
        raise ValueError("per_family must be at least 1")
    families: dict[str, dict] = {}
    for name, build in _FAMILIES.items():
        rng = random.Random(f"{seed}:{name}")
        rows = {key: [] for key in (
            f"{p}_{metric}" for p in _POLICIES for metric in (
                "mean_ttft", "p95_ttft", "miss",
                "worst_tenant_miss", "pass"))}
        rows["chosen_pass"] = []
        rows["break_even_tokens"] = []
        for _ in range(per_family):
            planner, requests = build(rng)
            choice = planner.choose_policy(
                requests, _POLICIES, contract=_CONTRACT)
            rows["chosen_pass"].append(
                1.0 if choice.policy is not None else 0.0)
            break_even = planner.break_even_prompt_tokens()
            rows["break_even_tokens"].append(
                -1.0 if break_even is None else break_even)
            for policy in _POLICIES:
                plan = choice.plans[policy]
                rows[f"{policy}_mean_ttft"].append(
                    plan.mean_ttft_seconds)
                rows[f"{policy}_p95_ttft"].append(
                    plan.p95_ttft_seconds)
                rows[f"{policy}_miss"].append(
                    plan.deadline_miss_fraction)
                rows[f"{policy}_worst_tenant_miss"].append(
                    max(plan.miss_fraction_by_tenant.values(),
                        default=0.0))
                rows[f"{policy}_pass"].append(
                    1.0 if choice.reports[policy].passed else 0.0)
        families[name] = {key: _mean(values)
                          for key, values in rows.items()}
    return {"seed": seed, "per_family": per_family,
            "families": families}


def format_report(report: dict) -> str:
    lines = [
        f"kv transfer eval: seed {report['seed']}, "
        f"{report['per_family']} scenarios per family",
        "family | mean ttft fcfs | smallest | deadline | "
        "fair_share | miss fcfs | smallest | deadline | "
        "fair_share | worst tenant miss fcfs | deadline | "
        "fair_share | break-even tokens | "
        "pass fcfs | smallest | deadline | fair_share | chosen",
    ]
    for name, row in report["families"].items():
        break_even = (
            "none" if row["break_even_tokens"] < 0
            else f"{row['break_even_tokens']:.0f}")
        lines.append(
            f"{name} | {row['fcfs_mean_ttft']:.3f} | "
            f"{row['smallest_mean_ttft']:.3f} | "
            f"{row['deadline_mean_ttft']:.3f} | "
            f"{row['fair_share_mean_ttft']:.3f} | "
            f"{row['fcfs_miss']:.3f} | "
            f"{row['smallest_miss']:.3f} | "
            f"{row['deadline_miss']:.3f} | "
            f"{row['fair_share_miss']:.3f} | "
            f"{row['fcfs_worst_tenant_miss']:.2f} | "
            f"{row['deadline_worst_tenant_miss']:.2f} | "
            f"{row['fair_share_worst_tenant_miss']:.2f} | "
            f"{break_even} | "
            f"{row['fcfs_pass']:.2f} | "
            f"{row['smallest_pass']:.2f} | "
            f"{row['deadline_pass']:.2f} | "
            f"{row['fair_share_pass']:.2f} | "
            f"{row['chosen_pass']:.2f}")
    return "\n".join(lines)
