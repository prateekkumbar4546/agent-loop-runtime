"""Seeded evaluation for prefix-aware routing contracts.

Five workload families, each replayed under round_robin,
least_loaded, cache_affinity, and bounded_affinity
routing. Shapes are scenario inputs with seeded jitter,
not measurements: four replicas at 20000 tokens per
second, bounded affinity slack of 1024 queued tokens,
and prefixes of 1024 tokens unless a family says
otherwise. The contract bounds hit token fraction at
least 0.80, p95 latency at most 0.25 seconds, replica
share at most 0.50, and stale route fraction at most
0.05. Nothing here touches a GPU.

- ``uniform_prefixes``: sixteen prefixes seeded four to
  a replica, requests uniform over them. Affinity
  routes every request to its holder and hits
  everything, by construction of the seeding. Round
  robin and least loaded recompute most prefixes and
  thrash an 8192 token cache that holds eight.
- ``hot_shared_prefix``: about 70 percent of requests
  share one 2048 token prefix seeded on one replica
  only, arriving fast enough to queue. Pure affinity
  keeps a perfect hit rate and pins the load, so p95
  latency and replica share fail the contract. Bounded
  affinity gives up about a point of hit rate planting
  the hot prefix on other replicas and passes. Round
  robin and least loaded also plant it everywhere, but
  recompute the colder prefixes often enough to queue
  on misses.
- ``cold_start``: empty caches, eight prefixes. Affinity
  consolidates each prefix on the first replica that
  computed it and wins on hits and p95. Bounded affinity
  is honestly worse on both here, because early
  diversions plant duplicates before any queue worth
  avoiding exists; its only win is a flatter share.
- ``small_cache_churn``: capacity for two prefixes per
  replica against twenty-four in rotation. Affinity
  still triples the hit rate of load-only routing, and
  no policy comes near the hit bound. That failure
  needs capacity or admission control, not a router.
- ``stale_routing_view``: two seeded prefixes per
  replica in a two-prefix cache, churn traffic evicting
  them, and a router view refreshed only every 25
  requests. Affinity routes on phantom entries and pays
  recomputes it thought it was avoiding, counted as
  stale routes, and its hit rate falls well below the
  same stream under a fresh view, reported alongside.
  Round robin and least loaded record no stale routes
  because they never route on a belief, and still hit
  least of all.
"""

from __future__ import annotations

import random

from .prefix_routing import (
    ROUTING_POLICIES,
    PrefixRoutingContract,
    PrefixRoutingPlanner,
    Replica,
    RoutingRequest,
)

__all__ = ["format_report", "run_prefix_routing_eval"]

_CONTRACT = PrefixRoutingContract(
    min_hit_token_fraction=0.80,
    max_p95_latency_seconds=0.25,
    max_replica_share=0.50,
    max_stale_route_fraction=0.05)
_RATE = 20_000
_REPLICAS = 4


def _planner(capacity: int, seeds=None, *, refresh: int = 1
             ) -> PrefixRoutingPlanner:
    replicas = []
    for index in range(_REPLICAS):
        initial = tuple(seeds[index]) if seeds else ()
        replicas.append(Replica(
            f"replica-{index}", capacity, _RATE,
            initial_prefixes=initial))
    return PrefixRoutingPlanner(
        replicas, bounded_affinity_slack_tokens=1024,
        router_view_refresh_requests=refresh,
        latency_slo_seconds=0.25)


def _requests(rng: random.Random, count: int, spacing: float,
              pick) -> list[RoutingRequest]:
    requests = []
    for index in range(count):
        prefix_id, prefix_tokens, new_tokens = pick(rng)
        requests.append(RoutingRequest(
            f"request-{index}", index * spacing, prefix_id,
            prefix_tokens, new_tokens))
    return requests


def _family_uniform_prefixes(rng: random.Random):
    seeds = [[(f"prefix-{j}", 1024)
              for j in range(i * 4, (i + 1) * 4)]
             for i in range(_REPLICAS)]
    count = rng.randint(220, 260)
    requests = _requests(
        rng, count, 0.01,
        lambda r: (f"prefix-{r.randrange(16)}", 1024, 128))
    return _planner(8192, seeds), requests


def _family_hot_shared_prefix(rng: random.Random):
    seeds = [[("hot", 2048)]
             + [(f"prefix-{j}", 1024) for j in range(3)],
             [(f"prefix-{j}", 1024) for j in range(3, 7)],
             [(f"prefix-{j}", 1024) for j in range(7, 11)],
             [(f"prefix-{j}", 1024) for j in range(11, 14)]]
    hot_share = rng.uniform(0.65, 0.75)

    def pick(r: random.Random):
        if r.random() < hot_share:
            return "hot", 2048, 256
        return f"prefix-{r.randrange(14)}", 1024, 256

    requests = _requests(rng, rng.randint(280, 320), 0.004, pick)
    return _planner(8192, seeds), requests


def _family_cold_start(rng: random.Random):
    requests = _requests(
        rng, rng.randint(220, 260), 0.005,
        lambda r: (f"prefix-{r.randrange(8)}", 1024, 128))
    return _planner(8192), requests


def _family_small_cache_churn(rng: random.Random):
    requests = _requests(
        rng, rng.randint(220, 260), 0.01,
        lambda r: (f"prefix-{r.randrange(24)}", 1024, 128))
    return _planner(2048), requests


def _family_stale_routing_view(rng: random.Random):
    seeds = [[(f"seeded-{i * 2}", 1024),
              (f"seeded-{i * 2 + 1}", 1024)]
             for i in range(_REPLICAS)]

    def pick(r: random.Random):
        if r.random() < 0.35:
            return f"seeded-{r.randrange(8)}", 1024, 128
        return f"churn-{r.randrange(40)}", 1024, 128

    requests = _requests(rng, rng.randint(220, 260), 0.02, pick)
    return _planner(2048, seeds, refresh=25), requests


_FAMILIES = {
    "uniform_prefixes": _family_uniform_prefixes,
    "hot_shared_prefix": _family_hot_shared_prefix,
    "cold_start": _family_cold_start,
    "small_cache_churn": _family_small_cache_churn,
    "stale_routing_view": _family_stale_routing_view,
}


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def run_prefix_routing_eval(seed: int = 42,
                            per_family: int = 10) -> dict:
    if per_family < 1:
        raise ValueError("per_family must be at least 1")
    families: dict[str, dict] = {}
    for name, build in _FAMILIES.items():
        rng = random.Random(f"{seed}:{name}")
        rows = {key: [] for key in (
            f"{p}_{metric}" for p in ROUTING_POLICIES for metric in (
                "hit", "prefill", "p95", "share", "stale",
                "evictions", "pass"))}
        rows["chosen_pass"] = []
        rows["chosen_bounded_affinity"] = []
        rows["chosen_cache_affinity"] = []
        rows["fresh_affinity_hit"] = []
        for _ in range(per_family):
            planner, requests = build(rng)
            choice = planner.choose_policy(
                requests, ROUTING_POLICIES, contract=_CONTRACT)
            rows["chosen_pass"].append(
                1.0 if choice.policy is not None else 0.0)
            rows["chosen_bounded_affinity"].append(
                1.0 if choice.policy == "bounded_affinity" else 0.0)
            rows["chosen_cache_affinity"].append(
                1.0 if choice.policy == "cache_affinity" else 0.0)
            fresh = PrefixRoutingPlanner(
                planner.replicas,
                bounded_affinity_slack_tokens=(
                    planner.bounded_affinity_slack_tokens),
                latency_slo_seconds=planner.latency_slo_seconds)
            rows["fresh_affinity_hit"].append(
                fresh.plan(requests,
                           policy="cache_affinity"
                           ).hit_token_fraction)
            for policy in ROUTING_POLICIES:
                plan = choice.plans[policy]
                rows[f"{policy}_hit"].append(plan.hit_token_fraction)
                rows[f"{policy}_prefill"].append(
                    float(plan.prefill_tokens_computed))
                rows[f"{policy}_p95"].append(
                    plan.p95_latency_seconds)
                rows[f"{policy}_share"].append(plan.max_replica_share)
                rows[f"{policy}_stale"].append(float(plan.stale_routes))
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
        f"prefix routing eval: seed {report['seed']}, "
        f"{report['per_family']} scenarios per family",
        "family | hit rr | least | affinity | bounded | "
        "hit affinity fresh view | prefill rr | least | "
        "affinity | bounded | p95 rr | least | affinity | "
        "bounded | share affinity | bounded | stale affinity | "
        "bounded | evictions affinity | pass rr | least | "
        "affinity | bounded | chosen | chosen bounded | "
        "chosen affinity",
    ]
    for name, row in report["families"].items():
        lines.append(
            f"{name} | {row['round_robin_hit']:.3f} | "
            f"{row['least_loaded_hit']:.3f} | "
            f"{row['cache_affinity_hit']:.3f} | "
            f"{row['bounded_affinity_hit']:.3f} | "
            f"{row['fresh_affinity_hit']:.3f} | "
            f"{row['round_robin_prefill']:.0f} | "
            f"{row['least_loaded_prefill']:.0f} | "
            f"{row['cache_affinity_prefill']:.0f} | "
            f"{row['bounded_affinity_prefill']:.0f} | "
            f"{row['round_robin_p95']:.3f} | "
            f"{row['least_loaded_p95']:.3f} | "
            f"{row['cache_affinity_p95']:.3f} | "
            f"{row['bounded_affinity_p95']:.3f} | "
            f"{row['cache_affinity_share']:.3f} | "
            f"{row['bounded_affinity_share']:.3f} | "
            f"{row['cache_affinity_stale']:.1f} | "
            f"{row['bounded_affinity_stale']:.1f} | "
            f"{row['cache_affinity_evictions']:.0f} | "
            f"{row['round_robin_pass']:.2f} | "
            f"{row['least_loaded_pass']:.2f} | "
            f"{row['cache_affinity_pass']:.2f} | "
            f"{row['bounded_affinity_pass']:.2f} | "
            f"{row['chosen_pass']:.2f} | "
            f"{row['chosen_bounded_affinity']:.2f} | "
            f"{row['chosen_cache_affinity']:.2f}")
    return "\n".join(lines)
