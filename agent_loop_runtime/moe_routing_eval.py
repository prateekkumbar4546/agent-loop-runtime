"""Seeded eval for mixture of experts routing contracts.

Each family builds router score batches with one shape,
then replays every policy under the same top k and
capacity factor. Score shapes are scenario inputs with
seeded jitter, not measurements from a model: balanced
preferences, one hot expert most tokens want first, topic
clusters that spread tokens evenly over expert pairs, a
Zipf popularity gradient across experts, and uniform
scores, where every tie breaks toward the lowest expert
indices and only rerouting or expert choice spreads the
load at all. The contract bounds gate mass retained at
least 0.80, dropped slots at most 0.05, unserved tokens
at most 0.02, load imbalance at most 1.40, padded slots
at most 0.30, assigned slots at most 1.05 of desired,
and auxiliary loss at most 1.50, so an unbounded hot
expert fails on imbalance, dropping fails on unserved
tokens, and expert choice has to answer both for the
tokens nobody picked and for filling the whole capacity
buffer with extra expert compute.
"""

from __future__ import annotations

import math
import random

from .moe_routing import (
    MOE_ROUTING_POLICIES,
    MoERoutingContract,
    MoERoutingPlanner,
    MoERoutingRequest,
)

TOKENS = 512
EXPERTS = 8
TOP_K = 2
CAPACITY_FACTOR = 1.25
# 4096 hidden size by 2 bytes by 2 for dispatch plus
# combine. A stated shape for byte accounting, not a
# claim about any particular model.
ACTIVATION_BYTES_PER_SLOT = 4096 * 2 * 2
FAMILIES = (
    "balanced",
    "hot_expert",
    "topic_clusters",
    "zipf_popularity",
    "uniform_ties",
)


def _family_scores(family: str, rng: random.Random) -> tuple:
    rows = []
    for _ in range(TOKENS):
        weights = [math.exp(rng.gauss(0.0, 0.5))
                   for _ in range(EXPERTS)]
        if family == "uniform_ties":
            weights = [1.0] * EXPERTS
        elif family == "hot_expert":
            weights[0] *= 24.0
        elif family == "topic_clusters":
            cluster = rng.randrange(EXPERTS // 2)
            weights[2 * cluster] *= 12.0
            weights[2 * cluster + 1] *= 8.0
        elif family == "zipf_popularity":
            for expert in range(EXPERTS):
                weights[expert] *= 6.0 / (expert + 1) ** 1.2
        rows.append(tuple(round(w, 8) for w in weights))
    return tuple(rows)


def run_moe_routing_eval(seed: int = 42,
                         per_family: int = 10) -> dict:
    planner = MoERoutingPlanner(
        top_k=TOP_K, capacity_factor=CAPACITY_FACTOR)
    contract = MoERoutingContract(
        min_gate_mass_retained_fraction=0.80,
        max_dropped_slot_fraction=0.05,
        max_unserved_token_fraction=0.02,
        max_load_imbalance=1.40,
        max_padded_slot_fraction=0.30,
        max_assigned_slot_fraction=1.05,
        max_aux_load_balancing_loss=1.50)
    families = {}
    for family in FAMILIES:
        totals = {
            policy: {
                "gate_mass": 0.0,
                "dropped_fraction": 0.0,
                "unserved_fraction": 0.0,
                "rerouted_fraction": 0.0,
                "imbalance": 0.0,
                "assigned_fraction": 0.0,
                "padded_fraction": 0.0,
                "aux_loss": 0.0,
                "passed": 0.0,
            }
            for policy in MOE_ROUTING_POLICIES
        }
        chosen = {policy: 0.0 for policy in MOE_ROUTING_POLICIES}
        chosen_none = 0.0
        for scenario in range(per_family):
            rng = random.Random(
                f"moe-routing-{seed}-{family}-{scenario}")
            requests = [
                MoERoutingRequest(
                    f"{family}-{scenario}-{index}",
                    _family_scores(family, rng),
                    activation_bytes_per_slot=(
                        ACTIVATION_BYTES_PER_SLOT))
                for index in range(2)
            ]
            for policy in MOE_ROUTING_POLICIES:
                plan = planner.plan(requests, policy)
                stats = totals[policy]
                stats["gate_mass"] += (
                    plan.gate_mass_retained_fraction)
                stats["dropped_fraction"] += (
                    plan.dropped_slot_fraction)
                stats["unserved_fraction"] += (
                    plan.unserved_token_fraction)
                stats["rerouted_fraction"] += (
                    plan.rerouted_slots / plan.desired_slots)
                stats["imbalance"] += plan.worst_load_imbalance
                stats["assigned_fraction"] += (
                    plan.assigned_slot_fraction)
                stats["padded_fraction"] += (
                    plan.padded_slot_fraction)
                stats["aux_loss"] += plan.aux_load_balancing_loss
                if contract.check(plan).passed:
                    stats["passed"] += 1
            choice = planner.choose_policy(
                requests, contract=contract)
            if choice is None:
                chosen_none += 1
            else:
                chosen[choice.policy] += 1
        families[family] = {
            "policies": {
                policy: {
                    key: value / per_family
                    for key, value in totals[policy].items()
                }
                for policy in MOE_ROUTING_POLICIES
            },
            "chosen": {
                policy: count / per_family
                for policy, count in chosen.items()
            },
            "chosen_none": chosen_none / per_family,
        }
    return {
        "seed": seed,
        "per_family": per_family,
        "tokens": TOKENS,
        "experts": EXPERTS,
        "top_k": TOP_K,
        "capacity_factor": CAPACITY_FACTOR,
        "activation_bytes_per_slot": ACTIVATION_BYTES_PER_SLOT,
        "families": families,
    }


def format_report(report: dict) -> str:
    lines = [
        "family | policy | gate mass | dropped | unserved | "
        "rerouted | imbalance | assigned | padded | "
        "aux loss | "
        "pass rate | chosen rate",
    ]
    for family, data in report["families"].items():
        for policy in MOE_ROUTING_POLICIES:
            stats = data["policies"][policy]
            lines.append(
                f"{family} | {policy} | "
                f"{stats['gate_mass']:.4f} | "
                f"{stats['dropped_fraction']:.4f} | "
                f"{stats['unserved_fraction']:.4f} | "
                f"{stats['rerouted_fraction']:.4f} | "
                f"{stats['imbalance']:.2f} | "
                f"{stats['assigned_fraction']:.4f} | "
                f"{stats['padded_fraction']:.4f} | "
                f"{stats['aux_loss']:.4f} | "
                f"{stats['passed']:.2f} | "
                f"{data['chosen'][policy]:.2f}")
        lines.append(
            f"{family} | chosen none | "
            f"{data['chosen_none']:.2f}")
    return "\n".join(lines)
