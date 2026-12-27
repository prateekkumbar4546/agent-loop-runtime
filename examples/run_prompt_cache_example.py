#!/usr/bin/env python3
"""Prompt prefix cache planning, end to end.

Six requests alternate between two shared system prefixes. The
cache holds one prefix at a time, so arrival order evicts each
prefix before its next request, while the planned order groups
same-prefix requests together. Both sides are accounted with the
same capacity and unit rates; the planner sends nothing anywhere,
it only estimates what each ordering would cost.

Usage: python3 examples/run_prompt_cache_example.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime import (
    CacheCostModel,
    CacheRequest,
    PrefixCachePlanner,
    PromptSegment,
)


def main() -> int:
    requests = []
    for index in range(3):
        for group in ("support", "billing"):
            requests.append(
                CacheRequest(
                    request_id=f"{group}-{index}",
                    segments=(
                        PromptSegment(f"system-{group}", 512),
                        PromptSegment(f"question-{group}-{index}", 128),
                    ),
                )
            )
    planner = PrefixCachePlanner(
        capacity_tokens=768,
        cost_model=CacheCostModel(
            miss_per_token=1.0, hit_per_token=0.1, write_per_token=0.25
        ),
        block_tokens=16,
    )
    naive = planner.plan(requests, order="arrival", admission="all")
    planned = planner.plan(requests, order="cache_aware", admission="shared")
    for label, plan in (("arrival", naive), ("planned", planned)):
        print(f"{label} order: {', '.join(plan.request_ids)}")
        for entry in plan.entries:
            print(
                f"  {entry.request_id}: cached={entry.cached_tokens} "
                f"computed={entry.computed_tokens} "
                f"written={entry.written_tokens} "
                f"evictions={entry.evictions} "
                f"cost={entry.estimated_cost:.1f}"
            )
        print(
            f"  totals: cached={plan.cached_tokens} "
            f"computed={plan.computed_tokens} "
            f"hit_rate={plan.cache_hit_rate:.2f} "
            f"cost={plan.estimated_cost:.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
