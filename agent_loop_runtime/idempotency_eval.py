"""Seeded eval for tool call idempotency and replay guard.

Five workload families replay the same attempts under three
policies. ``no_guard`` executes every attempt, the retry
behaviour of a loop with no ledger. ``key_only`` replays by
key alone and never checks the call fingerprint, the
common half-fix. ``ledger`` is ``IdempotencyLedger`` with a
60 second lease and a 3600 second retention window.

Families: a retry storm (each logical call attempted five
times), key reuse (a second, different call under a used
key), distinct near-misses (similar calls under fresh keys,
which must all execute: replaying any of them is a false
positive), crash and resume (first attempt dies in flight,
retry takes over after the lease, a third attempt must
replay), and expiry (a retry after the retention window
legitimately executes again, counted separately from
duplicates). Amounts and ids carry seeded jitter; the
attempt shapes are scenario inputs, not traffic traces.
"""

from __future__ import annotations

import random

from .idempotency import IdempotencyLedger, fingerprint_call

POLICIES = ("no_guard", "key_only", "ledger")
FAMILIES = (
    "retry_storm",
    "key_reuse",
    "distinct_near_miss",
    "crash_resume",
    "expiry",
)
LEASE_SECONDS = 60.0
TTL_SECONDS = 3600.0


def _attempts(family: str, rng: random.Random, logical: int):
    """Yield (key, tool, arguments, now, crash) attempts."""
    attempts = []
    now = 1000.0
    for i in range(logical):
        amount = rng.randint(100, 9999)
        args = {"account": f"acct-{i}", "amount_cents": amount}
        key = f"call-{i}"
        if family == "retry_storm":
            for _ in range(5):
                attempts.append((key, "charge", dict(args), now, False))
                now += 1.0
        elif family == "key_reuse":
            attempts.append((key, "charge", dict(args), now, False))
            changed = dict(args, amount_cents=amount + 1)
            attempts.append((key, "charge", changed, now + 1.0, False))
            now += 2.0
        elif family == "distinct_near_miss":
            attempts.append((key, "charge", dict(args), now, False))
            near = {"account": f"acct-{i}", "amount_cents": amount + 1}
            attempts.append((f"call-{i}-b", "charge", near, now + 1.0,
                             False))
            now += 2.0
        elif family == "crash_resume":
            attempts.append((key, "charge", dict(args), now, True))
            attempts.append((key, "charge", dict(args),
                             now + LEASE_SECONDS + 1.0, False))
            attempts.append((key, "charge", dict(args),
                             now + LEASE_SECONDS + 2.0, False))
            now += LEASE_SECONDS + 3.0
        elif family == "expiry":
            attempts.append((key, "charge", dict(args), now, False))
            attempts.append((key, "charge", dict(args),
                             now + TTL_SECONDS + 1.0, False))
            now += 1.0
        else:  # pragma: no cover - guarded by FAMILIES
            raise ValueError(family)
    return attempts


def _run_policy(policy: str, attempts) -> dict:
    executions = 0
    duplicates = 0
    wrong_replays = 0
    conflicts = 0
    replays = 0
    expired_reexecutions = 0
    seen = {}  # key -> (fingerprint, settled_at)
    ledger = IdempotencyLedger(ttl_seconds=TTL_SECONDS,
                               lease_seconds=LEASE_SECONDS)
    for key, tool, args, now, crash in attempts:
        fingerprint = fingerprint_call(tool, args)
        prior = seen.get(key)
        within_window = (prior is not None
                         and now - prior[1] < TTL_SECONDS)
        if policy == "ledger":
            decision = ledger.begin(key, tool, args, now)
            if decision.kind == "execute":
                executions += 1
                if prior is not None and prior[0] == fingerprint:
                    if within_window and not crash:
                        duplicates += 1
                    elif not within_window:
                        expired_reexecutions += 1
                if not crash:
                    ledger.complete(
                        key, {"receipt": key, "amount": args["amount_cents"]},
                        now)
                    seen[key] = (fingerprint, now)
            elif decision.kind == "replay":
                replays += 1
            elif decision.kind == "conflict":
                conflicts += 1
            # in_flight never occurs in these families: crash
            # retries arrive after the lease by construction.
        elif policy == "no_guard":
            executions += 1
            if prior is not None and prior[0] == fingerprint:
                if within_window:
                    duplicates += 1
                else:
                    expired_reexecutions += 1
            if not crash:
                seen[key] = (fingerprint, now)
        else:  # key_only
            if prior is not None and within_window:
                replays += 1
                if prior[0] != fingerprint:
                    wrong_replays += 1
            else:
                executions += 1
                if prior is not None and not within_window:
                    expired_reexecutions += 1
                if not crash:
                    seen[key] = (fingerprint, now)
    return {
        "attempts": len(attempts),
        "executions": executions,
        "duplicates": duplicates,
        "wrong_replays": wrong_replays,
        "conflicts": conflicts,
        "replays": replays,
        "expired_reexecutions": expired_reexecutions,
    }


def run_idempotency_eval(seed: int = 42, scenarios: int = 10,
                         logical_calls: int = 20) -> dict:
    results = {}
    for family in FAMILIES:
        totals = {policy: None for policy in POLICIES}
        for scenario in range(scenarios):
            rng = random.Random(f"{seed}-{family}-{scenario}")
            attempts = _attempts(family, rng, logical_calls)
            for policy in POLICIES:
                outcome = _run_policy(policy, attempts)
                if totals[policy] is None:
                    totals[policy] = dict(outcome)
                else:
                    for name, value in outcome.items():
                        totals[policy][name] += value
        results[family] = totals
    return results
