"""Seeded eval for tensor parallel KV shard contracts.

Each family is a stated model shape, not a measurement:
divisible multi head attention, grouped query attention
with fewer KV heads than ranks, a prime KV head count,
multi query attention with one KV head, and a large uneven
split. Seeded jitter varies the token count and, within a
stated set, the tensor parallel degree, then every policy
replays the same shape. The contract bounds load imbalance
at 1.25, wasted slots at 0.10, replication overhead at
0.50, idle ranks at 0, and total KV bytes at 1.50 of the
single copy ideal, so uneven shards answer for idle ranks,
padding answers for dummy slots, and replication answers
for the extra copies it creates.

A second seeded pass injects one named fault at a time
into otherwise clean rank reports for a replicated plan
and counts how often the verifier fails by name, with
clean reports as the false positive check. Faults are
synthetic corruptions of the report, not observations
from a running server.
"""

from __future__ import annotations

import random
from dataclasses import replace

from .tp_shard import (
    TP_SHARD_POLICIES,
    RankReport,
    TPShardContract,
    TPShardPlanner,
    TPShardRequest,
    verify_rank_reports,
)

FAMILIES = (
    "divisible_mha",
    "gqa_few_kv_heads",
    "prime_heads",
    "mqa_single_head",
    "large_uneven",
)
# family -> (kv_heads, candidate tp degrees, layers, head_dim)
SHAPES = {
    "divisible_mha": (32, (4, 8), 32, 128),
    "gqa_few_kv_heads": (4, (8,), 32, 128),
    "prime_heads": (17, (4, 8), 28, 128),
    "mqa_single_head": (1, (4, 8), 32, 128),
    "large_uneven": (40, (6, 12), 40, 128),
}
FAULTS = (
    "clean",
    "stale_epoch",
    "missing_rank",
    "duplicate_report",
    "head_dropped",
    "replica_checksum",
    "seq_len_divergence",
    "seq_missing",
)
EPOCH = 7
SEQUENCES = 16


def _contract() -> TPShardContract:
    return TPShardContract(
        max_load_imbalance=1.25,
        max_wasted_slot_fraction=0.10,
        max_replication_overhead_fraction=0.50,
        max_idle_ranks=0,
        max_total_bytes_ratio=1.50,
    )


def _clean_reports(plan, rng: random.Random) -> list:
    seq_lens = {
        f"seq{i}": rng.randrange(128, 8192)
        for i in range(SEQUENCES)
    }
    reports = []
    for shard in plan.ranks:
        reports.append(RankReport(
            rank=shard.rank,
            epoch=EPOCH,
            head_ids=tuple(shard.head_ids),
            checksums={
                head: f"head{head}-v1"
                for head in shard.head_ids
            },
            seq_lens=dict(seq_lens),
        ))
    return reports


def _inject(reports: list, fault: str,
            rng: random.Random) -> list:
    reports = list(reports)
    if fault == "clean":
        return reports
    if fault == "missing_rank":
        reports.pop(rng.randrange(len(reports)))
        return reports
    if fault == "duplicate_report":
        reports.append(reports[rng.randrange(len(reports))])
        return reports
    idx = rng.randrange(len(reports))
    target = reports[idx]
    if fault == "stale_epoch":
        reports[idx] = replace(target, epoch=EPOCH - 1)
    elif fault == "head_dropped":
        holders = [i for i, r in enumerate(reports)
                   if r.head_ids]
        idx = holders[rng.randrange(len(holders))]
        target = reports[idx]
        dropped = target.head_ids[0]
        checksums = dict(target.checksums)
        checksums.pop(dropped, None)
        reports[idx] = replace(
            target,
            head_ids=tuple(
                h for h in target.head_ids if h != dropped),
            checksums=checksums)
    elif fault == "replica_checksum":
        # Heads 0 and 1 are the replicated copies in the
        # fault plan; corrupting a unique head checksum has
        # no second copy to disagree with and is a stated
        # limit of the verifier, not this fault.
        holders = [i for i, r in enumerate(reports)
                   if any(h in (0, 1) for h in r.head_ids)]
        idx = holders[rng.randrange(len(holders))]
        target = reports[idx]
        head = next(h for h in target.head_ids if h in (0, 1))
        checksums = dict(target.checksums)
        checksums[head] = "corrupted-copy"
        reports[idx] = replace(target, checksums=checksums)
    elif fault == "seq_len_divergence":
        seq_lens = dict(target.seq_lens)
        seq_lens["seq0"] = seq_lens["seq0"] + 1
        reports[idx] = replace(target, seq_lens=seq_lens)
    elif fault == "seq_missing":
        seq_lens = dict(target.seq_lens)
        seq_lens.pop("seq0", None)
        reports[idx] = replace(target, seq_lens=seq_lens)
    return reports


def run_tp_shard_eval(seed: int = 42,
                      per_family: int = 10) -> dict:
    rng = random.Random(seed)
    planner = TPShardPlanner(contract=_contract())
    families = {}
    for family in FAMILIES:
        heads, degrees, layers, head_dim = SHAPES[family]
        totals = {
            policy: {
                "imbalance": 0.0, "wasted": 0.0,
                "replication": 0.0, "idle": 0.0,
                "passed": 0,
            }
            for policy in TP_SHARD_POLICIES
        }
        chosen_none = 0
        for _ in range(per_family):
            request = TPShardRequest(
                kv_heads=heads,
                tp_degree=rng.choice(degrees),
                layers=layers,
                head_dim=head_dim,
                dtype_bytes=2,
                tokens=rng.randrange(4096, 65537, 4096),
            )
            choice = planner.choose_policy(request)
            if choice.policy is None:
                chosen_none += 1
            for entry in choice.report.planned:
                bucket = totals[entry.plan.policy]
                bucket["imbalance"] += entry.plan.load_imbalance
                bucket["wasted"] += (
                    entry.plan.wasted_slot_fraction)
                bucket["replication"] += (
                    entry.plan.replication_overhead_fraction)
                bucket["idle"] += entry.plan.idle_ranks
                bucket["passed"] += 1 if entry.passed else 0
        families[family] = {
            "kv_heads": heads,
            "policies": {
                policy: {
                    "mean_load_imbalance": round(
                        b["imbalance"] / per_family, 4),
                    "mean_wasted_slot_fraction": round(
                        b["wasted"] / per_family, 4),
                    "mean_replication_overhead": round(
                        b["replication"] / per_family, 4),
                    "mean_idle_ranks": round(
                        b["idle"] / per_family, 4),
                    "passed_fraction": round(
                        b["passed"] / per_family, 4),
                }
                for policy, b in totals.items()
            },
            "chosen_none_fraction": round(
                chosen_none / per_family, 4),
        }
    # Fault injection on a replicated grouped query plan:
    # 6 KV heads on 4 ranks replicates heads 0 and 1.
    fault_plan = planner.plan(
        TPShardRequest(kv_heads=6, tp_degree=4, layers=32,
                       tokens=8192),
        "replicate")
    faults = {}
    for fault in FAULTS:
        detected = 0
        for _ in range(per_family):
            reports = _inject(
                _clean_reports(fault_plan, rng), fault, rng)
            verdict = verify_rank_reports(
                fault_plan, reports, expected_epoch=EPOCH,
                min_sequences=8)
            if verdict.verdict == "fail":
                detected += 1
        faults[fault] = {
            "scenarios": per_family,
            "failed_fraction": round(detected / per_family, 4),
        }
    return {
        "seed": seed,
        "per_family": per_family,
        "families": families,
        "fault_injection": faults,
    }


def format_report(report: dict) -> str:
    lines = [
        "Tensor parallel KV shard contracts, "
        f"seed {report['seed']}, "
        f"{report['per_family']} scenarios per family",
        "",
        "| Family | KV heads | Imbalance uneven | "
        "Imbalance pad | Wasted pad | Replication "
        "replicate | Idle uneven | Chosen none |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for family, data in report["families"].items():
        p = data["policies"]
        lines.append(
            f"| {family} | {data['kv_heads']} | "
            f"{p['uneven']['mean_load_imbalance']:.4f} | "
            f"{p['pad']['mean_load_imbalance']:.4f} | "
            f"{p['pad']['mean_wasted_slot_fraction']:.4f} | "
            f"{p['replicate']['mean_replication_overhead']:.4f} | "
            f"{p['uneven']['mean_idle_ranks']:.4f} | "
            f"{data['chosen_none_fraction']:.4f} |")
    lines += [
        "",
        "Seeded fault injection, fraction of reports the "
        "verifier failed:",
        "",
        "| Fault | Failed fraction |",
        "|---|---|",
    ]
    for fault, data in report["fault_injection"].items():
        lines.append(
            f"| {fault} | {data['failed_fraction']:.4f} |")
    return "\n".join(lines)
