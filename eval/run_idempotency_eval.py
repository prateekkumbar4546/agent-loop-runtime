#!/usr/bin/env python3
"""Seeded eval: idempotency policies across five families.

Usage: python3 eval/run_idempotency_eval.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime.idempotency_eval import (
    FAMILIES,
    POLICIES,
    run_idempotency_eval,
)


def main() -> int:
    results = run_idempotency_eval()
    print("family | policy | attempts | executions | duplicates | "
          "wrong replays | conflicts | replays | expired re-executions")
    for family in FAMILIES:
        for policy in POLICIES:
            row = results[family][policy]
            print(
                f"{family} | {policy} | {row['attempts']} | "
                f"{row['executions']} | {row['duplicates']} | "
                f"{row['wrong_replays']} | {row['conflicts']} | "
                f"{row['replays']} | {row['expired_reexecutions']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
