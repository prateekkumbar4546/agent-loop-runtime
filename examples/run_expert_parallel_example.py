#!/usr/bin/env python3
"""Expert parallel all to all example.

Sixty four tokens on four ranks mostly choose expert 0.
Unbounded dispatch keeps every slot and overloads the rank
holding expert 0, the capacity cap drops the overflow, and
rerouting keeps the slots by sending them to experts the
router did not choose. A second pass audits clean records,
then the same records with one combine removed.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime.expert_parallel import (
    AllToAllRecord,
    ExpertParallelContract,
    ExpertParallelPlanner,
    ExpertParallelRequest,
    TokenRoute,
    audit_all_to_all,
)


def main() -> int:
    routes = tuple(
        TokenRoute(token_id=token, home_rank=token % 4,
                   experts=(0, 1 + token % 7))
        for token in range(64))
    request = ExpertParallelRequest(
        ranks=4, experts=8, routes=routes,
        capacity_factor=1.0, slot_bytes=4096)
    planner = ExpertParallelPlanner(request)
    contract = ExpertParallelContract(
        max_dropped_fraction=0.10, max_rank_imbalance=1.60)
    choice = planner.compare(contract)
    for report in choice.reports:
        plan = report.plan
        print(f"{plan.policy}: dispatched "
              f"{plan.dispatched_slots} of "
              f"{plan.desired_slots}, dropped "
              f"{plan.dropped_slots}, rerouted "
              f"{plan.rerouted_slots}, rank imbalance "
              f"{plan.rank_imbalance:.4f}, remote "
              f"{plan.remote_slots} slots, passes "
              f"{report.passes}")
    print(f"chosen: {choice.chosen}")

    plan = planner.plan("capacity_drop")
    records = []
    for slot in plan.dispatched:
        records.append(AllToAllRecord(
            "dispatch", slot.token_id, slot.expert,
            slot.home_rank, slot.expert_rank))
        records.append(AllToAllRecord(
            "combine", slot.token_id, slot.expert,
            slot.expert_rank, slot.home_rank))
    for token_id, expert in plan.dropped:
        records.append(AllToAllRecord(
            "drop", token_id, expert,
            routes[token_id].home_rank,
            request.expert_rank(expert)))
    send = plan.send_counts
    recv = tuple(
        tuple(send[src][dst] for src in range(request.ranks))
        for dst in range(request.ranks))
    audit = audit_all_to_all(
        request, records, declared_send_counts=send,
        declared_recv_counts=recv)
    print(f"clean records: {audit.verdict}")
    broken = list(records)
    broken.pop(next(
        i for i, r in enumerate(broken)
        if r.phase == "combine"))
    audit = audit_all_to_all(
        request, broken, declared_send_counts=send,
        declared_recv_counts=recv)
    print(f"one combine removed: {audit.verdict}")
    for finding in audit.findings[:3]:
        print(f"  token {finding.token_id} expert "
              f"{finding.expert} {finding.kind}: "
              f"{finding.detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
