"""Seeded evaluation of prompt prefix cache planning.

Each scenario is a batch of synthetic prompts described as ordered
segments. The same batch is accounted twice with the same cache
capacity, block size, and rates: once in arrival order admitting
every computed block, which is the naive baseline, and once with
cache-aware ordering and shared-block admission. The only
difference between the sides is order and admission, so any gap in
computed tokens or estimated cost is the planner, not the prompts.

Families:

- ``interleaved_groups`` (benefit): requests alternate between
  two groups, each sharing a long system prefix, with unique
  suffixes. The cache holds one group prefix plus a suffix or
  two, not both prefixes. In arrival order each group evicts the
  other before its next request. Grouping same-prefix requests
  together reuses the prefix for every request after the first
  in each group.
- ``single_shared_prefix`` (legitimate): every request shares one
  prefix and arrival order is already grouped. Ordering should
  change nothing about computed tokens. Shared admission still
  avoids writing unique suffixes, so written tokens and cost can
  differ while reuse does not.
- ``unique_prompts`` (no benefit): nothing is shared. No ordering
  can manufacture reuse, so cached tokens stay at zero on both
  sides and computed tokens are identical. The planned side only
  avoids cache writes nobody will read.
- ``oversized_prefixes`` (limit): each group prefix is larger
  than the whole cache. A prefix evicts its own early blocks
  before it finishes, so the next request in the group finds the
  start of its prefix gone and reuses nothing contiguous.
  Planning cannot fix a cache that cannot hold one prefix.

Rates are unit costs per token (miss 1.0, hit 0.1, write 0.25),
chosen to make the arithmetic readable, not copied from any
provider price list. Scenarios are synthetic templates with
seeded variation in request counts and suffix lengths, so this
measures the planning mechanics under the stated cache model, not
a real server, tokenizer, or workload.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass

from .prompt_cache import (
    CacheCostModel,
    CacheRequest,
    PrefixCachePlanner,
    PromptSegment,
)

_BLOCK_TOKENS = 16
_COST = CacheCostModel(miss_per_token=1.0, hit_per_token=0.1, write_per_token=0.25)


@dataclass
class _Scenario:
    family: str
    kind: str
    capacity_tokens: int
    requests: list


def _request(request_id, prefix_key, prefix_tokens, suffix_tokens, index):
    return CacheRequest(
        request_id=request_id,
        segments=(
            PromptSegment(prefix_key, prefix_tokens),
            PromptSegment(f"{request_id}-suffix-{index}", suffix_tokens),
        ),
    )


def _scenarios(seed: int, per_family: int) -> list[_Scenario]:
    rng = random.Random(seed)
    scenarios = []

    for scenario_index in range(per_family):
        per_group = rng.randint(5, 7)
        requests = []
        for index in range(per_group):
            for group in ("alpha", "beta"):
                requests.append(
                    _request(
                        f"{group}-{index}",
                        f"system-{group}",
                        512,
                        rng.choice((96, 128, 160)),
                        scenario_index,
                    )
                )
        scenarios.append(
            _Scenario("interleaved_groups", "benefit", 768, requests)
        )

    for scenario_index in range(per_family):
        count = rng.randint(8, 12)
        requests = [
            _request(
                f"solo-{index}", "system-solo", 512,
                rng.choice((96, 128, 160)), scenario_index,
            )
            for index in range(count)
        ]
        scenarios.append(
            _Scenario("single_shared_prefix", "legitimate", 768, requests)
        )

    for scenario_index in range(per_family):
        count = rng.randint(8, 12)
        requests = [
            CacheRequest(
                request_id=f"unique-{index}",
                segments=(
                    PromptSegment(
                        f"unique-prompt-{scenario_index}-{index}",
                        rng.choice((320, 384, 448)),
                    ),
                ),
            )
            for index in range(count)
        ]
        scenarios.append(
            _Scenario("unique_prompts", "no benefit", 768, requests)
        )

    for scenario_index in range(per_family):
        per_group = rng.randint(4, 6)
        requests = []
        for index in range(per_group):
            for group in ("alpha", "beta"):
                requests.append(
                    _request(
                        f"big-{group}-{index}",
                        f"system-big-{group}",
                        1024,
                        rng.choice((96, 128)),
                        scenario_index,
                    )
                )
        scenarios.append(
            _Scenario("oversized_prefixes", "limit", 512, requests)
        )

    return scenarios


def run_prompt_cache_eval(seed: int = 42, per_family: int = 10) -> dict:
    families: dict[str, dict] = {}
    for scenario in _scenarios(seed, per_family):
        planner = PrefixCachePlanner(
            capacity_tokens=scenario.capacity_tokens,
            cost_model=_COST,
            block_tokens=_BLOCK_TOKENS,
        )
        naive = planner.plan(
            scenario.requests, order="arrival", admission="all"
        )
        planned = planner.plan(
            scenario.requests, order="cache_aware", admission="shared"
        )
        bucket = families.setdefault(
            scenario.family,
            {
                "kind": scenario.kind,
                "scenarios": 0,
                "requests": [],
                "computed_naive": [],
                "computed_planned": [],
                "cached_naive": [],
                "cached_planned": [],
                "written_naive": [],
                "written_planned": [],
                "evictions_naive": [],
                "evictions_planned": [],
                "cost_naive": [],
                "cost_planned": [],
            },
        )
        bucket["scenarios"] += 1
        bucket["requests"].append(len(scenario.requests))
        bucket["computed_naive"].append(naive.computed_tokens)
        bucket["computed_planned"].append(planned.computed_tokens)
        bucket["cached_naive"].append(naive.cached_tokens)
        bucket["cached_planned"].append(planned.cached_tokens)
        bucket["written_naive"].append(naive.written_tokens)
        bucket["written_planned"].append(planned.written_tokens)
        bucket["evictions_naive"].append(naive.evictions)
        bucket["evictions_planned"].append(planned.evictions)
        bucket["cost_naive"].append(naive.estimated_cost)
        bucket["cost_planned"].append(planned.estimated_cost)

    report_families = {}
    for name, bucket in families.items():
        report_families[name] = {
            "kind": bucket["kind"],
            "scenarios": bucket["scenarios"],
            "mean_requests": statistics.fmean(bucket["requests"]),
            "mean_computed_naive": statistics.fmean(bucket["computed_naive"]),
            "mean_computed_planned": statistics.fmean(
                bucket["computed_planned"]
            ),
            "mean_cached_naive": statistics.fmean(bucket["cached_naive"]),
            "mean_cached_planned": statistics.fmean(bucket["cached_planned"]),
            "mean_written_naive": statistics.fmean(bucket["written_naive"]),
            "mean_written_planned": statistics.fmean(
                bucket["written_planned"]
            ),
            "mean_evictions_naive": statistics.fmean(
                bucket["evictions_naive"]
            ),
            "mean_evictions_planned": statistics.fmean(
                bucket["evictions_planned"]
            ),
            "mean_cost_naive": statistics.fmean(bucket["cost_naive"]),
            "mean_cost_planned": statistics.fmean(bucket["cost_planned"]),
        }
    return {
        "seed": seed,
        "per_family": per_family,
        "block_tokens": _BLOCK_TOKENS,
        "rates": {
            "miss_per_token": _COST.miss_per_token,
            "hit_per_token": _COST.hit_per_token,
            "write_per_token": _COST.write_per_token,
        },
        "families": report_families,
    }


def format_report(report: dict) -> str:
    lines = [
        "Prompt prefix cache planning eval "
        f"(seed {report['seed']}, {report['per_family']} scenarios per family, "
        f"block {report['block_tokens']} tokens, unit rates "
        f"miss {report['rates']['miss_per_token']}, "
        f"hit {report['rates']['hit_per_token']}, "
        f"write {report['rates']['write_per_token']})",
        "",
        "| Family | Kind | Requests | Computed naive | Computed planned | "
        "Cached naive | Cached planned | Written naive | Written planned | "
        "Evictions naive | Evictions planned | Cost naive | Cost planned |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, family in report["families"].items():
        lines.append(
            f"| {name} | {family['kind']} | {family['mean_requests']:.2f} | "
            f"{family['mean_computed_naive']:.0f} | "
            f"{family['mean_computed_planned']:.0f} | "
            f"{family['mean_cached_naive']:.0f} | "
            f"{family['mean_cached_planned']:.0f} | "
            f"{family['mean_written_naive']:.0f} | "
            f"{family['mean_written_planned']:.0f} | "
            f"{family['mean_evictions_naive']:.1f} | "
            f"{family['mean_evictions_planned']:.1f} | "
            f"{family['mean_cost_naive']:.0f} | "
            f"{family['mean_cost_planned']:.0f} |"
        )
    return "\n".join(lines)
