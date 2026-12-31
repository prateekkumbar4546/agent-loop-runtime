"""Seeded-fault and near-miss tests for the idempotency ledger."""

import json
import unittest

from agent_loop_runtime.idempotency import (
    ExecutionRecord,
    IdempotencyContract,
    IdempotencyLedger,
    LedgerFullError,
    fingerprint_call,
    verify_execution_log,
)
from agent_loop_runtime.idempotency_eval import run_idempotency_eval

ARGS = {"account": "acct-1", "amount_cents": 4200}


def settled_ledger(**kwargs):
    ledger = IdempotencyLedger(**kwargs)
    decision = ledger.begin("k1", "charge", ARGS, now=100.0)
    assert decision.kind == "execute"
    ledger.complete("k1", {"receipt": "r1"}, now=101.0)
    return ledger


class FingerprintTests(unittest.TestCase):
    def test_key_order_does_not_matter(self):
        a = fingerprint_call("charge", {"a": 1, "b": 2})
        b = fingerprint_call("charge", {"b": 2, "a": 1})
        self.assertEqual(a, b)

    def test_int_and_integral_float_match(self):
        self.assertEqual(fingerprint_call("t", {"n": 10}),
                         fingerprint_call("t", {"n": 10.0}))

    def test_near_misses_differ(self):
        base = fingerprint_call("charge", ARGS)
        variants = [
            ("charge", dict(ARGS, amount_cents=4201)),
            ("charge", dict(ARGS, account="acct-2")),
            ("refund", ARGS),
            ("charge", {"account": "acct-1", "amount_cents": "4200"}),
            ("Charge", ARGS),
        ]
        for tool, args in variants:
            self.assertNotEqual(base, fingerprint_call(tool, args))

    def test_rejects_non_finite_and_unsupported(self):
        with self.assertRaises(ValueError):
            fingerprint_call("t", {"n": float("nan")})
        with self.assertRaises(ValueError):
            fingerprint_call("t", {"n": object()})
        with self.assertRaises(ValueError):
            fingerprint_call("", {})


class LedgerDecisionTests(unittest.TestCase):
    def test_first_begin_executes_retry_replays(self):
        ledger = settled_ledger()
        retry = ledger.begin("k1", "charge", ARGS, now=200.0)
        self.assertEqual(retry.kind, "replay")
        self.assertEqual(retry.result, {"receipt": "r1"})
        self.assertEqual(retry.stored_outcome, "success")

    def test_replayed_result_is_a_copy(self):
        ledger = settled_ledger()
        ledger.begin("k1", "charge", ARGS, now=200.0).result["x"] = 1
        again = ledger.begin("k1", "charge", ARGS, now=201.0)
        self.assertEqual(again.result, {"receipt": "r1"})

    def test_key_reuse_with_different_args_conflicts(self):
        ledger = settled_ledger()
        decision = ledger.begin(
            "k1", "charge", dict(ARGS, amount_cents=1), now=200.0)
        self.assertEqual(decision.kind, "conflict")
        self.assertEqual(ledger.stats().conflicts, 1)

    def test_distinct_key_similar_args_executes(self):
        ledger = settled_ledger()
        decision = ledger.begin(
            "k2", "charge", dict(ARGS, amount_cents=4201), now=200.0)
        self.assertEqual(decision.kind, "execute")

    def test_in_flight_blocks_second_begin(self):
        ledger = IdempotencyLedger()
        ledger.begin("k1", "charge", ARGS, now=100.0)
        decision = ledger.begin("k1", "charge", ARGS, now=101.0)
        self.assertEqual(decision.kind, "in_flight")

    def test_no_lease_means_in_flight_forever(self):
        ledger = IdempotencyLedger()
        ledger.begin("k1", "charge", ARGS, now=100.0)
        decision = ledger.begin("k1", "charge", ARGS, now=10**9)
        self.assertEqual(decision.kind, "in_flight")

    def test_lease_takeover_after_expiry_only(self):
        ledger = IdempotencyLedger(lease_seconds=60.0)
        ledger.begin("k1", "charge", ARGS, now=100.0)
        early = ledger.begin("k1", "charge", ARGS, now=159.0)
        self.assertEqual(early.kind, "in_flight")
        takeover = ledger.begin("k1", "charge", ARGS, now=160.0)
        self.assertEqual(takeover.kind, "execute")
        self.assertEqual(takeover.attempt, 2)
        self.assertEqual(ledger.stats().takeovers, 1)

    def test_retryable_failure_releases_claim(self):
        ledger = IdempotencyLedger()
        ledger.begin("k1", "charge", ARGS, now=100.0)
        ledger.fail("k1", "gateway timeout", now=101.0, retryable=True)
        retry = ledger.begin("k1", "charge", ARGS, now=102.0)
        self.assertEqual(retry.kind, "execute")
        self.assertEqual(retry.attempt, 2)

    def test_retryable_failure_still_conflicts_on_new_args(self):
        ledger = IdempotencyLedger()
        ledger.begin("k1", "charge", ARGS, now=100.0)
        ledger.fail("k1", "timeout", now=101.0, retryable=True)
        decision = ledger.begin(
            "k1", "charge", dict(ARGS, amount_cents=1), now=102.0)
        self.assertEqual(decision.kind, "conflict")

    def test_non_retryable_failure_replays(self):
        ledger = IdempotencyLedger()
        ledger.begin("k1", "charge", ARGS, now=100.0)
        ledger.fail("k1", "card declined", now=101.0)
        retry = ledger.begin("k1", "charge", ARGS, now=102.0)
        self.assertEqual(retry.kind, "replay")
        self.assertEqual(retry.stored_outcome, "failure")
        self.assertEqual(retry.error, "card declined")

    def test_ttl_expiry_allows_fresh_execution(self):
        ledger = settled_ledger(ttl_seconds=3600.0)
        inside = ledger.begin("k1", "charge", ARGS, now=101.0 + 3599.0)
        self.assertEqual(inside.kind, "replay")
        after = ledger.begin("k1", "charge", ARGS, now=101.0 + 3600.0)
        self.assertEqual(after.kind, "execute")
        self.assertEqual(after.attempt, 1)
        self.assertEqual(ledger.stats().expired, 1)

    def test_eviction_drops_oldest_settled_never_in_flight(self):
        ledger = IdempotencyLedger(max_entries=2)
        ledger.begin("old", "charge", ARGS, now=100.0)
        ledger.complete("old", {"r": 1}, now=101.0)
        ledger.begin("busy", "charge", ARGS, now=102.0)
        ledger.begin("new", "charge", ARGS, now=103.0)
        self.assertEqual(ledger.stats().evicted, 1)
        # The evicted key can execute again; the in-flight
        # claim still blocks.
        self.assertEqual(
            ledger.begin("busy", "charge", ARGS, now=104.0).kind,
            "in_flight")

    def test_full_of_in_flight_raises(self):
        ledger = IdempotencyLedger(max_entries=1)
        ledger.begin("k1", "charge", ARGS, now=100.0)
        with self.assertRaises(LedgerFullError):
            ledger.begin("k2", "charge", ARGS, now=101.0)

    def test_settle_errors_are_named(self):
        ledger = IdempotencyLedger()
        with self.assertRaises(KeyError):
            ledger.complete("nope", {}, now=100.0)
        ledger.begin("k1", "charge", ARGS, now=100.0)
        with self.assertRaises(ValueError):
            ledger.complete("k1", {}, now=99.0)
        ledger.complete("k1", {"r": 1}, now=101.0)
        with self.assertRaises(ValueError):
            ledger.complete("k1", {"r": 2}, now=102.0)

    def test_checkpoint_round_trip_keeps_replay_protection(self):
        ledger = settled_ledger(ttl_seconds=3600.0, lease_seconds=60.0)
        restored = IdempotencyLedger.from_dict(
            json.loads(json.dumps(ledger.to_dict())))
        retry = restored.begin("k1", "charge", ARGS, now=200.0)
        self.assertEqual(retry.kind, "replay")
        self.assertEqual(retry.result, {"receipt": "r1"})
        self.assertEqual(restored.stats().completions, 1)

    def test_invalid_configuration_rejected(self):
        with self.assertRaises(ValueError):
            IdempotencyLedger(max_entries=0)
        with self.assertRaises(ValueError):
            IdempotencyLedger(ttl_seconds=0)
        with self.assertRaises(ValueError):
            IdempotencyLedger(lease_seconds=-1)


class ContractTests(unittest.TestCase):
    def test_empty_contract_rejected(self):
        with self.assertRaises(ValueError):
            IdempotencyContract()

    def test_contract_names_broken_bounds(self):
        ledger = settled_ledger()
        ledger.begin("k1", "charge", dict(ARGS, amount_cents=1), now=200.0)
        report = IdempotencyContract(max_conflict_rate=0.1).check(
            ledger.stats())
        self.assertFalse(report.passed)
        self.assertIn("conflict_rate", report.broken[0])

    def test_contract_passes_clean_stats(self):
        ledger = settled_ledger()
        ledger.begin("k1", "charge", ARGS, now=200.0)
        report = IdempotencyContract(
            max_conflict_rate=0.0, min_replay_hit_rate=0.5,
            max_takeovers=0).check(ledger.stats())
        self.assertTrue(report.passed)


class VerifyLogTests(unittest.TestCase):
    def record(self, action, fingerprint="fp1", digest="d1", key="k1"):
        return ExecutionRecord(key, fingerprint, action, digest)

    def test_clean_log_passes(self):
        log = [self.record("executed"), self.record("replayed"),
               self.record("conflict_rejected", fingerprint="fp2"),
               self.record("in_flight_rejected")]
        verdict = verify_execution_log(log, min_records=4)
        self.assertEqual(verdict.verdict, "pass")

    def test_duplicate_execution_caught(self):
        log = [self.record("executed"), self.record("executed")]
        verdict = verify_execution_log(log)
        self.assertEqual(verdict.verdict, "fail")
        self.assertIn("duplicate execution", verdict.violations[0])

    def test_key_reuse_execution_caught(self):
        log = [self.record("executed"),
               self.record("executed", fingerprint="fp2")]
        verdict = verify_execution_log(log)
        self.assertEqual(verdict.verdict, "fail")
        self.assertIn("different fingerprint", verdict.violations[0])

    def test_replay_without_execution_caught(self):
        verdict = verify_execution_log([self.record("replayed")])
        self.assertEqual(verdict.verdict, "fail")

    def test_replay_result_mismatch_caught(self):
        log = [self.record("executed"),
               self.record("replayed", digest="d2")]
        verdict = verify_execution_log(log)
        self.assertEqual(verdict.verdict, "fail")
        self.assertIn("differs", verdict.violations[0])

    def test_expiry_and_retryable_failure_reset(self):
        log = [self.record("executed"), self.record("expired"),
               self.record("executed"),
               self.record("failed_retryable"),
               self.record("executed")]
        self.assertEqual(verify_execution_log(log).verdict, "pass")

    def test_takeover_execution_not_flagged(self):
        log = [self.record("executed"),
               self.record("takeover_executed")]
        self.assertEqual(verify_execution_log(log).verdict, "pass")

    def test_thin_evidence_is_unknown(self):
        verdict = verify_execution_log([self.record("executed")],
                                       min_records=10)
        self.assertEqual(verdict.verdict, "unknown")

    def test_unknown_action_caught(self):
        verdict = verify_execution_log([self.record("teleported")])
        self.assertEqual(verdict.verdict, "fail")


class SeededEvalTests(unittest.TestCase):
    def test_ledger_never_duplicates_or_wrong_replays(self):
        for seed in (1, 42, 777):
            results = run_idempotency_eval(seed=seed, scenarios=5)
            for family, policies in results.items():
                ledger = policies["ledger"]
                self.assertEqual(ledger["duplicates"], 0, (seed, family))
                self.assertEqual(ledger["wrong_replays"], 0, (seed, family))

    def test_baselines_fail_where_expected(self):
        results = run_idempotency_eval(seed=42, scenarios=10)
        storm = results["retry_storm"]
        self.assertGreater(storm["no_guard"]["duplicates"], 0)
        self.assertEqual(storm["ledger"]["duplicates"], 0)
        reuse = results["key_reuse"]
        self.assertGreater(reuse["key_only"]["wrong_replays"], 0)
        self.assertEqual(reuse["ledger"]["conflicts"],
                         reuse["key_only"]["wrong_replays"])
        distinct = results["distinct_near_miss"]
        for policy in distinct.values():
            self.assertEqual(policy["executions"], policy["attempts"])
            self.assertEqual(policy["replays"], 0)

    def test_expiry_reexecution_counted_separately(self):
        results = run_idempotency_eval(seed=42, scenarios=10)
        ledger = results["expiry"]["ledger"]
        self.assertGreater(ledger["expired_reexecutions"], 0)
        self.assertEqual(ledger["duplicates"], 0)


if __name__ == "__main__":
    unittest.main()
