#!/usr/bin/env python3
"""Tool call idempotency ledger, end to end.

A charge is attempted, the response is lost, and the loop
retries with the same key: the retry replays the stored
receipt instead of charging twice. The same key with a
different amount is a conflict, not a replay. A fresh key
for a similar charge executes normally. A claim abandoned
by a crash is taken over after its lease. Nothing here
touches a network or a payment system; the handler is a
counter so the number of real executions is visible.

Usage: python3 examples/run_idempotency_example.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime import IdempotencyLedger

executions = 0


def charge(account: str, amount_cents: int) -> dict:
    global executions
    executions += 1
    return {"receipt": f"rcpt-{executions}", "account": account,
            "amount_cents": amount_cents}


def attempt(ledger, key, args, now):
    decision = ledger.begin(key, "charge", args, now)
    if decision.kind == "execute":
        result = charge(**args)
        ledger.complete(key, result, now)
        print(f"{key} amount={args['amount_cents']}: executed, "
              f"receipt {result['receipt']}")
    elif decision.kind == "replay":
        print(f"{key} amount={args['amount_cents']}: replayed, "
              f"receipt {decision.result['receipt']}, handler not run")
    else:
        print(f"{key} amount={args['amount_cents']}: {decision.kind}, "
              f"handler not run")
    return decision


def main() -> int:
    ledger = IdempotencyLedger(ttl_seconds=3600.0, lease_seconds=60.0)
    args = {"account": "acct-1", "amount_cents": 4200}
    attempt(ledger, "order-7", args, now=1000.0)
    attempt(ledger, "order-7", args, now=1005.0)  # lost response, retry
    attempt(ledger, "order-7", dict(args, amount_cents=4300), now=1010.0)
    attempt(ledger, "order-8", dict(args, amount_cents=4300), now=1015.0)

    # Crash between begin and complete, then resume after lease.
    ledger.begin("order-9", "charge", args, now=1020.0)
    early = ledger.begin("order-9", "charge", args, now=1030.0)
    print(f"order-9 retry inside lease: {early.kind}, handler not run")
    attempt(ledger, "order-9", args, now=1090.0)  # lease takeover
    attempt(ledger, "order-9", args, now=1095.0)  # now replays

    stats = ledger.stats()
    print(f"handler executions: {executions}")
    print(f"ledger: begins={stats.begins} executions={stats.executions} "
          f"replays={stats.replays} conflicts={stats.conflicts} "
          f"takeovers={stats.takeovers}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
