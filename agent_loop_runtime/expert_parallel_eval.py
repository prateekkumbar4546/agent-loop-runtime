"""Seeded eval for expert parallel all to all contracts.

Each family is a stated routing shape, not a measurement
from a serving run: balanced routing across ranks, one hot
expert, routing concentrated on the experts of one rank, a
tight capacity factor under balanced routing, and a wider
rank and expert count. Seeded routing draws each token's
two chosen experts from the family distribution while home
ranks rotate evenly, so concentration is the variable under
test. The contract bounds dropped fraction and rank
imbalance, and policy choice picks the passing policy with
the fewest dropped slots.

A second seeded pass injects one named fault at a time
into clean dispatch, combine, and drop records from a hot
expert snapshot and counts how often the audit fails with
the expected finding kind. Faults are synthetic corruptions
of the record, not observations from a cluster.
"""

from __future__ import annotations

import random

from .expert_parallel import (
    EXPERT_PARALLEL_POLICIES,
    AllToAllRecord,
    ExpertParallelContract,
    ExpertParallelPlanner,
    ExpertParallelRequest,
    TokenRoute,
    audit_all_to_all,
)

FAMILIES = (
    "balanced",
    "hot_expert",
    "hot_rank",
    "tight_capacity",
    "wide",
)
# family -> (ranks, experts, tokens, capacity factor)
SHAPES = {
    "balanced": (4, 16, 256, 1.25),
    "hot_expert": (4, 16, 256, 1.25),
    "hot_rank": (4, 16, 256, 1.25),
    "tight_capacity": (4, 16, 256, 0.75),
    "wide": (8, 64, 512, 1.25),
}
SLOT_BYTES = 4096
CONTRACT = ExpertParallelContract(
    max_dropped_fraction=0.10,
    max_rank_imbalance=1.60,
)
FAULTS = (
    "clean",
    "capacity_exceeded",
    "duplicate_combine",
    "duplicate_dispatch",
    "duplicate_drop",
    "false_drop",
    "missing_combine",
    "missing_dispatch",
    "send_recv_asymmetry",
    "silent_drop",
    "unexpected_combine",
    "unexpected_dispatch",
    "unknown_expert",
    "unknown_rank",
    "unknown_token",
    "wrong_destination",
    "wrong_source",
)
EXPECTED_KIND = {name: name for name in FAULTS if name != "clean"}


def _pick(family, rng, experts):
    if family == "hot_expert" and rng.random() < 0.60:
        return 0
    if family == "hot_rank" and rng.random() < 0.70:
        return rng.randrange(experts // 4)
    return rng.randrange(experts)


def _request(family, rng):
    ranks, experts, tokens, factor = SHAPES[family]
    routes = []
    for token in range(tokens):
        first = _pick(family, rng, experts)
        second = _pick(family, rng, experts)
        while second == first:
            second = rng.randrange(experts)
        routes.append(TokenRoute(
            token_id=token, home_rank=token % ranks,
            experts=(first, second)))
    return ExpertParallelRequest(
        ranks=ranks, experts=experts, routes=tuple(routes),
        capacity_factor=factor, slot_bytes=SLOT_BYTES)


def _clean_records(request, policy="capacity_drop"):
    plan = ExpertParallelPlanner(request).plan(policy)
    records = []
    for slot in plan.dispatched:
        records.append(AllToAllRecord(
            "dispatch", slot.token_id, slot.expert,
            slot.home_rank, slot.expert_rank))
        records.append(AllToAllRecord(
            "combine", slot.token_id, slot.expert,
            slot.expert_rank, slot.home_rank))
    routes = request.route_by_token()
    for token_id, expert in plan.dropped:
        records.append(AllToAllRecord(
            "drop", token_id, expert,
            routes[token_id].home_rank,
            request.expert_rank(expert)))
    send = plan.send_counts
    recv = tuple(
        tuple(send[src][dst] for src in range(request.ranks))
        for dst in range(request.ranks))
    return plan, records, send, recv


def _fault_case(fault, rng):
    routes = []
    for token in range(64):
        routes.append(TokenRoute(
            token_id=token, home_rank=token % 4,
            experts=(0, 1 + token % 7)))
    request = ExpertParallelRequest(
        ranks=4, experts=8, routes=tuple(routes),
        capacity_factor=1.0, slot_bytes=SLOT_BYTES)
    plan, records, send, recv = _clean_records(request)
    routes_by_token = request.route_by_token()

    def replace(record, **changes):
        values = {
            "phase": record.phase,
            "token_id": record.token_id,
            "expert": record.expert,
            "source_rank": record.source_rank,
            "destination_rank": record.destination_rank,
        }
        values.update(changes)
        return AllToAllRecord(**values)

    if fault == "clean":
        pass
    elif fault == "capacity_exceeded":
        token_id, expert = plan.dropped[0]
        records.append(AllToAllRecord(
            "dispatch", token_id, expert,
            routes_by_token[token_id].home_rank,
            request.expert_rank(expert)))
    elif fault in ("duplicate_combine", "duplicate_dispatch",
                   "duplicate_drop"):
        phase = fault.split("_", 1)[1]
        records.append(next(
            r for r in records if r.phase == phase))
    elif fault == "false_drop":
        slot = plan.dispatched[0]
        records.append(AllToAllRecord(
            "drop", slot.token_id, slot.expert,
            slot.home_rank, slot.expert_rank))
    elif fault in ("missing_combine", "missing_dispatch"):
        phase = fault.split("_", 1)[1]
        idx = next(i for i, r in enumerate(records)
                   if r.phase == phase)
        records.pop(idx)
    elif fault == "send_recv_asymmetry":
        recv = [list(row) for row in recv]
        recv[0][1] += 1
        recv = tuple(tuple(row) for row in recv)
    elif fault == "silent_drop":
        idx = next(i for i, r in enumerate(records)
                   if r.phase == "drop")
        records.pop(idx)
    elif fault == "unexpected_combine":
        token_id, expert = plan.dropped[0]
        records.append(AllToAllRecord(
            "combine", token_id, expert,
            request.expert_rank(expert),
            routes_by_token[token_id].home_rank))
    elif fault == "unexpected_dispatch":
        slot = plan.dispatched[0]
        spare = next(
            e for e in range(request.experts)
            if e not in routes_by_token[slot.token_id].experts
            and plan.expert_load[e]
            < plan.capacity_per_expert)
        records.append(AllToAllRecord(
            "dispatch", slot.token_id, spare, slot.home_rank,
            request.expert_rank(spare)))
    elif fault == "unknown_expert":
        records.append(AllToAllRecord(
            "dispatch", 0, 99, 0, 0))
    elif fault == "unknown_rank":
        records.append(AllToAllRecord(
            "dispatch", 0, 1, 0, 99))
    elif fault == "unknown_token":
        records.append(AllToAllRecord(
            "dispatch", 9999, 1, 0, 0))
    elif fault == "wrong_destination":
        idx = next(i for i, r in enumerate(records)
                   if r.phase == "dispatch")
        record = records[idx]
        records[idx] = replace(
            record,
            destination_rank=(
                record.destination_rank + 1) % request.ranks)
    elif fault == "wrong_source":
        idx = next(i for i, r in enumerate(records)
                   if r.phase == "dispatch")
        record = records[idx]
        records[idx] = replace(
            record,
            source_rank=(
                record.source_rank + 1) % request.ranks)
    else:
        raise ValueError(f"unknown fault {fault!r}")
    return request, records, send, recv


def run_expert_parallel_eval(seed=42, per_family=10):
    if per_family < 1:
        raise ValueError("per_family must be at least 1")
    families = {}
    for family in FAMILIES:
        rng = random.Random(f"{seed}:{family}")
        rows = {policy: [] for policy
                in EXPERT_PARALLEL_POLICIES}
        chosen_none = 0
        chosen_counts = {policy: 0 for policy
                         in EXPERT_PARALLEL_POLICIES}
        for _ in range(per_family):
            request = _request(family, rng)
            choice = ExpertParallelPlanner(request).compare(
                CONTRACT)
            if choice.chosen is None:
                chosen_none += 1
            else:
                chosen_counts[choice.chosen] += 1
            for report in choice.reports:
                rows[report.plan.policy].append(report.plan)
        entry = {
            "ranks": SHAPES[family][0],
            "experts": SHAPES[family][1],
            "chosen_none": chosen_none / per_family,
            "chosen": {k: v / per_family
                       for k, v in chosen_counts.items()},
        }
        for policy, plans in rows.items():
            entry[policy] = {
                "mean_dropped_fraction": sum(
                    p.dropped_fraction for p in plans)
                / len(plans),
                "mean_rank_imbalance": sum(
                    p.rank_imbalance for p in plans)
                / len(plans),
                "mean_expert_imbalance": sum(
                    p.expert_imbalance for p in plans)
                / len(plans),
                "mean_remote_fraction": sum(
                    p.remote_fraction for p in plans)
                / len(plans),
                "mean_rerouted_slots": sum(
                    p.rerouted_slots for p in plans)
                / len(plans),
                "mean_unserved_tokens": sum(
                    p.unserved_tokens for p in plans)
                / len(plans),
            }
        families[family] = entry

    faults = {}
    for fault in FAULTS:
        rng = random.Random(f"{seed}:fault:{fault}")
        failed = 0
        named = 0
        for _ in range(per_family):
            request, records, send, recv = _fault_case(
                fault, rng)
            audit = audit_all_to_all(
                request, records, policy="capacity_drop",
                declared_send_counts=send,
                declared_recv_counts=recv)
            if audit.verdict == "fail":
                failed += 1
            if fault != "clean" and EXPECTED_KIND[fault] \
                    in audit.kinds():
                named += 1
        faults[fault] = {
            "failed": failed / per_family,
            "named_expected": (
                named / per_family if fault != "clean"
                else 0.0),
        }
    return {"seed": seed, "per_family": per_family,
            "families": families, "faults": faults}


def format_report(report):
    lines = [
        "Expert parallel all to all contract eval "
        f"(seed {report['seed']}, "
        f"{report['per_family']} scenarios per family)",
        "",
        "| Family | Ranks | Experts | Dropped drop "
        "| Dropped reroute | Rank imbalance unbounded "
        "| Rank imbalance drop | Rank imbalance reroute "
        "| Remote reroute | Chosen reroute | Chosen none |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for family in FAMILIES:
        e = report["families"][family]
        u = e["unbounded"]
        d = e["capacity_drop"]
        r = e["capacity_reroute"]
        lines.append(
            f"| {family} | {e['ranks']} | {e['experts']} "
            f"| {d['mean_dropped_fraction']:.4f} "
            f"| {r['mean_dropped_fraction']:.4f} "
            f"| {u['mean_rank_imbalance']:.4f} "
            f"| {d['mean_rank_imbalance']:.4f} "
            f"| {r['mean_rank_imbalance']:.4f} "
            f"| {r['mean_remote_fraction']:.4f} "
            f"| {e['chosen']['capacity_reroute']:.4f} "
            f"| {e['chosen_none']:.4f} |")
    lines += ["", "Seeded fault injection "
              "(fraction failed / fraction naming expected "
              "kind):"]
    for fault in FAULTS:
        f = report["faults"][fault]
        lines.append(
            f"  {fault}: {f['failed']:.4f} / "
            f"{f['named_expected']:.4f}")
    return "\n".join(lines)
