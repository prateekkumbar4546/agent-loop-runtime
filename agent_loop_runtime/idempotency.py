"""Tool call idempotency and replay guard contracts.

An agent loop retries. A tool call times out after the
downstream system already applied it, a checkpoint resumes
and replays the last step, or the model reissues the same
call because the observation never arrived. Without a
guard, each retry of a side-effecting call (charge a card,
send a message, create a ticket) applies the effect again.
Loop detection does not fix this: it counts repeats after
the fact and cannot tell a safe retry from a second charge.

This module is the ledger that makes retries safe. The
caller assigns each logical call an idempotency key and
asks the ledger before executing:

- ``execute``: this key has not completed. Run the handler,
  then report the outcome with ``complete`` or ``fail``.
- ``replay``: this key already completed with the same
  call fingerprint. Do not run the handler. The stored
  result (or stored non-retryable failure) is returned.
- ``in_flight``: this key began but has not completed, and
  its lease has not expired. Do not run the handler; the
  first attempt may still be applying its effect.
- ``conflict``: this key was already used for a different
  call fingerprint. Key reuse with different arguments is
  a caller bug, and replaying the first result would
  silently answer a question nobody asked.

The fingerprint is exact: tool name plus arguments as
canonical JSON, hashed. Letter case, whitespace, and
``"10"`` versus ``10`` all change the fingerprint, because
for a side effect the safe direction is to treat a
near-miss as a different call and surface the conflict,
never to replay a result for a call that only looks
similar. The one normalisation is numeric: ``10`` and
``10.0`` fingerprint alike, since JSON round trips through
checkpoints routinely turn one into the other.

Crash recovery is explicit. If a process dies between
``begin`` and ``complete``, the entry stays in flight. With
``lease_seconds`` set, a later ``begin`` after the lease
takes the claim over and returns ``execute`` with an
incremented attempt count; without a lease it stays
``in_flight`` forever, which is the safe default when a
duplicate effect is worse than a stuck call. A retryable
failure releases the claim for a fresh attempt under the
same key and fingerprint; a non-retryable failure is
stored and replayed like a result.

Time is caller supplied on every call, never read from a
wall clock, so replaying a recorded run reproduces the
same decisions. Ledger state is plain JSON-serializable
data: ``to_dict`` rides inside a checkpoint and a resumed
run keeps replay protection instead of re-executing the
calls it already completed.

``verify_execution_log`` checks a recorded log of what a
runtime actually did, for auditing a system that claims
exactly-once behaviour. It names duplicate executions,
key reuse executed with a different fingerprint, replays
with no prior execution, and replayed results that differ
from the executed result. Thin evidence reads ``unknown``,
not ``pass``.

Model limits, stated plainly:

- Exactly-once holds only inside the retention window.
  After ``ttl_seconds`` a completed entry expires, and
  after eviction under ``max_entries`` pressure the oldest
  completed entry is dropped; a retry that arrives after
  either point executes again. Size the window to the
  longest retry horizon, not to average traffic.
- The ledger cannot make a non-atomic downstream atomic.
  If the handler applies its effect and the process dies
  before ``complete``, a lease takeover executes the call
  a second time. Closing that hole needs the downstream
  system to accept the same idempotency key; this ledger
  is the client half of that contract, not a substitute
  for it.
- One ledger instance is one process. Two workers sharing
  a key need shared storage with atomic claim semantics;
  ``to_dict`` is a checkpoint format, not a concurrency
  protocol, and no locking is attempted here.
- Results must be JSON-serializable to be stored and
  replayed. A handler returning live objects needs the
  caller to store a serializable receipt instead.
- The fingerprint covers tool and arguments only. If the
  same arguments mean different things under different
  tenants or credentials, the caller must fold that scope
  into the key.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

DECISIONS = ("execute", "replay", "in_flight", "conflict")
LOG_ACTIONS = (
    "executed",
    "replayed",
    "conflict_rejected",
    "in_flight_rejected",
    "expired",
    "failed_retryable",
    "takeover_executed",
)


class LedgerFullError(RuntimeError):
    """Raised when no completed entry can be evicted."""


def _canonical(value: Any, path: str) -> Any:
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite number at {path}")
        if value == int(value) and abs(value) < 1e15:
            return int(value)
        return value
    if isinstance(value, (list, tuple)):
        return [_canonical(item, f"{path}[{i}]")
                for i, item in enumerate(value)]
    if isinstance(value, dict):
        out = {}
        for key in sorted(value, key=str):
            if not isinstance(key, str):
                raise ValueError(f"non-string key at {path}: {key!r}")
            out[key] = _canonical(value[key], f"{path}.{key}")
        return out
    raise ValueError(
        f"unsupported argument type at {path}: {type(value).__name__}")


def fingerprint_call(tool: str, arguments: Any) -> str:
    """Exact fingerprint of one logical tool call."""
    if not isinstance(tool, str) or not tool.strip():
        raise ValueError("tool must be a non-empty string")
    payload = {"tool": tool, "arguments": _canonical(arguments, "arguments")}
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ClaimDecision:
    kind: str
    key: str
    fingerprint: str
    attempt: int
    result: Any = None
    stored_outcome: Optional[str] = None  # "success" or "failure"
    error: Optional[str] = None


@dataclass(frozen=True)
class LedgerStats:
    begins: int = 0
    executions: int = 0
    replays: int = 0
    conflicts: int = 0
    in_flight_rejections: int = 0
    takeovers: int = 0
    expired: int = 0
    evicted: int = 0
    completions: int = 0
    failures: int = 0
    entries: int = 0

    @property
    def replay_hit_rate(self) -> float:
        settled = self.executions + self.replays
        return self.replays / settled if settled else 0.0

    @property
    def conflict_rate(self) -> float:
        return self.conflicts / self.begins if self.begins else 0.0


@dataclass(frozen=True)
class IdempotencyContract:
    """Bounds a ledger's behaviour must stay inside."""

    max_conflict_rate: Optional[float] = None
    min_replay_hit_rate: Optional[float] = None
    max_takeovers: Optional[int] = None

    def __post_init__(self) -> None:
        if (self.max_conflict_rate is None
                and self.min_replay_hit_rate is None
                and self.max_takeovers is None):
            raise ValueError("empty contract bounds nothing")
        for name in ("max_conflict_rate", "min_replay_hit_rate"):
            value = getattr(self, name)
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be within [0, 1]")

    def check(self, stats: LedgerStats) -> "IdempotencyReport":
        broken = []
        if (self.max_conflict_rate is not None
                and stats.conflict_rate > self.max_conflict_rate):
            broken.append(
                f"conflict_rate {stats.conflict_rate:.4f} above "
                f"{self.max_conflict_rate:.4f}")
        if (self.min_replay_hit_rate is not None
                and stats.replay_hit_rate < self.min_replay_hit_rate):
            broken.append(
                f"replay_hit_rate {stats.replay_hit_rate:.4f} below "
                f"{self.min_replay_hit_rate:.4f}")
        if (self.max_takeovers is not None
                and stats.takeovers > self.max_takeovers):
            broken.append(
                f"takeovers {stats.takeovers} above {self.max_takeovers}")
        return IdempotencyReport(passed=not broken, broken=tuple(broken))


@dataclass(frozen=True)
class IdempotencyReport:
    passed: bool
    broken: tuple = ()


@dataclass
class _Entry:
    key: str
    fingerprint: str
    status: str  # in_flight, completed, failed, failed_retryable
    attempt: int
    begun_at: float
    settled_at: Optional[float] = None
    result: Any = None
    error: Optional[str] = None


class IdempotencyLedger:
    def __init__(self, max_entries: int = 1024,
                 ttl_seconds: Optional[float] = None,
                 lease_seconds: Optional[float] = None) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        if ttl_seconds is not None and ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        if lease_seconds is not None and lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        self.lease_seconds = lease_seconds
        self._entries: dict = {}
        self._counters = {name: 0 for name in (
            "begins", "executions", "replays", "conflicts",
            "in_flight_rejections", "takeovers", "expired",
            "evicted", "completions", "failures")}

    # -- claim lifecycle -------------------------------------------

    def begin(self, key: str, tool: str, arguments: Any,
              now: float) -> ClaimDecision:
        if not isinstance(key, str) or not key.strip():
            raise ValueError("key must be a non-empty string")
        self._check_now(now)
        fingerprint = fingerprint_call(tool, arguments)
        self._counters["begins"] += 1
        entry = self._entries.get(key)
        if entry is not None and self._expired(entry, now):
            del self._entries[key]
            self._counters["expired"] += 1
            entry = None
        if entry is None:
            self._make_room()
            entry = _Entry(key=key, fingerprint=fingerprint,
                           status="in_flight", attempt=1, begun_at=now)
            self._entries[key] = entry
            self._counters["executions"] += 1
            return ClaimDecision("execute", key, fingerprint, 1)
        if entry.fingerprint != fingerprint:
            self._counters["conflicts"] += 1
            return ClaimDecision("conflict", key, fingerprint,
                                 entry.attempt)
        if entry.status in ("completed", "failed"):
            self._counters["replays"] += 1
            outcome = "success" if entry.status == "completed" else "failure"
            return ClaimDecision(
                "replay", key, fingerprint, entry.attempt,
                result=_copy(entry.result), stored_outcome=outcome,
                error=entry.error)
        if entry.status == "failed_retryable":
            entry.status = "in_flight"
            entry.attempt += 1
            entry.begun_at = now
            entry.settled_at = None
            entry.error = None
            self._counters["executions"] += 1
            return ClaimDecision("execute", key, fingerprint, entry.attempt)
        # in_flight
        if (self.lease_seconds is not None
                and now - entry.begun_at >= self.lease_seconds):
            entry.attempt += 1
            entry.begun_at = now
            self._counters["takeovers"] += 1
            self._counters["executions"] += 1
            return ClaimDecision("execute", key, fingerprint, entry.attempt)
        self._counters["in_flight_rejections"] += 1
        return ClaimDecision("in_flight", key, fingerprint, entry.attempt)

    def complete(self, key: str, result: Any, now: float) -> None:
        entry = self._settleable(key, now)
        entry.result = _copy(_canonical(result, "result"))
        entry.status = "completed"
        entry.settled_at = now
        self._counters["completions"] += 1

    def fail(self, key: str, error: str, now: float,
             retryable: bool = False) -> None:
        entry = self._settleable(key, now)
        entry.error = str(error)
        entry.status = "failed_retryable" if retryable else "failed"
        entry.settled_at = now
        self._counters["failures"] += 1

    # -- state ------------------------------------------------------

    def stats(self) -> LedgerStats:
        return LedgerStats(entries=len(self._entries), **self._counters)

    def to_dict(self) -> dict:
        return {
            "max_entries": self.max_entries,
            "ttl_seconds": self.ttl_seconds,
            "lease_seconds": self.lease_seconds,
            "counters": dict(self._counters),
            "entries": [
                {"key": e.key, "fingerprint": e.fingerprint,
                 "status": e.status, "attempt": e.attempt,
                 "begun_at": e.begun_at, "settled_at": e.settled_at,
                 "result": _copy(e.result), "error": e.error}
                for e in self._entries.values()],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "IdempotencyLedger":
        ledger = cls(max_entries=data["max_entries"],
                     ttl_seconds=data.get("ttl_seconds"),
                     lease_seconds=data.get("lease_seconds"))
        ledger._counters.update(data.get("counters", {}))
        for raw in data.get("entries", []):
            entry = _Entry(**raw)
            ledger._entries[entry.key] = entry
        return ledger

    # -- internals --------------------------------------------------

    @staticmethod
    def _check_now(now: float) -> None:
        if not isinstance(now, (int, float)) or not math.isfinite(now):
            raise ValueError("now must be a finite number")

    def _expired(self, entry: _Entry, now: float) -> bool:
        return (self.ttl_seconds is not None
                and entry.settled_at is not None
                and now - entry.settled_at >= self.ttl_seconds)

    def _make_room(self) -> None:
        while len(self._entries) >= self.max_entries:
            settled = [e for e in self._entries.values()
                       if e.status != "in_flight"]
            if not settled:
                raise LedgerFullError(
                    "ledger full of in-flight claims; refusing to "
                    "evict a claim that may still apply its effect")
            oldest = min(settled, key=lambda e: e.settled_at)
            del self._entries[oldest.key]
            self._counters["evicted"] += 1

    def _settleable(self, key: str, now: float) -> _Entry:
        self._check_now(now)
        entry = self._entries.get(key)
        if entry is None:
            raise KeyError(f"no claim for key {key!r}")
        if entry.status != "in_flight":
            raise ValueError(
                f"key {key!r} already settled as {entry.status}")
        if now < entry.begun_at:
            raise ValueError("now precedes begin time for this claim")
        return entry


def _copy(value: Any) -> Any:
    if value is None:
        return None
    return json.loads(json.dumps(value, allow_nan=False))


# -- execution log verification -------------------------------------


@dataclass(frozen=True)
class ExecutionRecord:
    key: str
    fingerprint: str
    action: str
    result_digest: Optional[str] = None


@dataclass(frozen=True)
class ExecutionVerification:
    verdict: str  # "pass", "fail", or "unknown"
    violations: tuple = ()


def verify_execution_log(records: Iterable[ExecutionRecord],
                         min_records: int = 1) -> ExecutionVerification:
    """Audit a recorded log for exactly-once violations."""
    records = list(records)
    if len(records) < min_records:
        return ExecutionVerification("unknown", ())
    violations = []
    executed: dict = {}  # key -> (fingerprint, result_digest)
    for index, record in enumerate(records):
        if record.action not in LOG_ACTIONS:
            violations.append(
                f"record {index}: unknown action {record.action!r}")
            continue
        prior = executed.get(record.key)
        if record.action == "expired":
            executed.pop(record.key, None)
        elif record.action == "failed_retryable":
            executed.pop(record.key, None)
        elif record.action in ("executed", "takeover_executed"):
            if prior is not None:
                if prior[0] != record.fingerprint:
                    violations.append(
                        f"record {index}: key {record.key!r} executed "
                        f"with a different fingerprint than its first "
                        f"execution, with no expiry between")
                elif record.action == "executed":
                    violations.append(
                        f"record {index}: duplicate execution of key "
                        f"{record.key!r}")
                # A takeover after a crash is ambiguous by design:
                # the first attempt may or may not have applied its
                # effect, so it is recorded, not flagged.
            executed[record.key] = (record.fingerprint,
                                    record.result_digest)
        elif record.action == "replayed":
            if prior is None:
                violations.append(
                    f"record {index}: replay of key {record.key!r} "
                    f"with no prior execution")
            elif prior[0] != record.fingerprint:
                violations.append(
                    f"record {index}: replay of key {record.key!r} "
                    f"for a different fingerprint than executed")
            elif (record.result_digest is not None
                    and prior[1] is not None
                    and record.result_digest != prior[1]):
                violations.append(
                    f"record {index}: replayed result for key "
                    f"{record.key!r} differs from executed result")
        # conflict_rejected and in_flight_rejected are the guard
        # working as intended; they never count as violations.
    verdict = "fail" if violations else "pass"
    return ExecutionVerification(verdict, tuple(violations))
