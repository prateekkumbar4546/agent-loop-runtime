#!/usr/bin/env python3
"""Run the seeded activation checkpointing eval.

Usage: python3 eval/run_activation_checkpoint_eval.py
       [--seed 42] [--per-family 10] [--json]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime.activation_checkpoint_eval import (
    format_report,
    run_activation_checkpoint_eval,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-family", type=int, default=10)
    parser.add_argument(
        "--json", action="store_true",
        help="print JSON instead of a table")
    args = parser.parse_args()
    report = run_activation_checkpoint_eval(
        seed=args.seed, per_family=args.per_family)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
