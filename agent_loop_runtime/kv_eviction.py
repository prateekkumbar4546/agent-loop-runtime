"""Attention sink and sliding window KV eviction contracts.

A long generation cannot keep every key and value forever.
The cache grows one token at a time, and at some point an
engine must evict. The naive rule, keep the most recent
tokens and drop the rest, has a known failure: many models
park a large share of attention mass on the first few
tokens, the attention sinks, whether or not those tokens
carry content. Evict the sinks and the softmax renormalises
over what is left, so every later step attends to a
different distribution than the one the model produced.
Keeping the sinks plus a recent window fixes that failure
and creates another: a token in the middle that later
queries keep returning to, a heavy hitter, falls out of
the window and is gone. Keeping only heavy hitters fixes
that one and drops the sinks and the recent tokens the
next step is most likely to need.

This module makes the trade executable before deployment.
It is accounting, not serving: no model, no GPU, and no
network. The caller supplies, per request, the cumulative
attention mass each token received over the steps observed
so far, in token order, plus the KV bytes one token costs.
Mass is a caller measurement or a scenario input, never
something this module invents. Five policies replay the
same requests under one token budget:

- ``full_cache``: retain everything. The quality baseline
  and the memory failure the other policies exist to fix.
- ``sliding_window``: retain the most recent budget of
  tokens. Drops the sinks by construction once the
  sequence outgrows the budget.
- ``sink_window``: retain the first ``sink_tokens`` tokens
  and the most recent tokens that fill the rest of the
  budget. The streaming shape.
- ``heavy_hitter``: retain the budget of tokens with the
  largest cumulative mass, ties broken toward the more
  recent token. No position is protected.
- ``sink_heavy_window``: retain the sinks, the most recent
  ``window_tokens`` tokens, and fill the remaining budget
  with the heaviest tokens in between. Each protected
  class is paid for out of the same budget, so the heavy
  slots are what is left after sinks and window, not an
  addition to them.

Plans report retained attention mass as a fraction of the
total, overall and for the worst request, sink retention
and recent window retention as separate fractions (a
policy can retain most of the mass and still drop every
sink, and the split is where that shows), retained and
evicted token counts, retained and saved KV bytes against
the full cache, and the largest run of consecutive evicted
tokens, which is the longest stretch of history no later
query can see at all. ``KVEvictionContract`` bounds retained mass, worst
request retained mass, sink retention, and recent
retention from below and retained token fraction from
above, names every bound that broke, and rejects an empty
contract. ``choose_policy`` keeps policies passing the
contract and picks the highest retained mass, then the
lowest retained token fraction, then the earlier
candidate, returning no policy when none pass.

``verify_eviction`` checks one retained set at a time. It
recomputes the set the stated policy should have kept and
compares, so a duplicated position, an out of range
position, a set over budget, a dropped sink under a sink
policy, a dropped recent token under a window policy, or
any other mismatch with the policy selection shows up as
a named violation instead of a silent quality drop. The
verdict is ``pass``, ``fail``, or ``unknown``: fewer
tokens than a caller stated minimum, or zero total mass,
is thin evidence and reads ``unknown`` rather than
passing by vacuity.

Model limits, stated plainly:

- Retained mass is a proxy, not task quality and not
  perplexity. Mass records where past queries looked. A
  token no past query needed can be the token a future
  query needs, and no policy here can see that coming.
  A contract on retained mass is a deployment gate, not
  a quality measurement.
- Mass is cumulative over the whole sequence as supplied.
  How it was aggregated across layers, heads, and steps,
  and whether early steps should count as much as late
  ones, is the caller's choice and changes which tokens
  count as heavy.
- Position handling after eviction is not modelled. Real
  engines differ on whether retained tokens keep their
  original positions or are renumbered, and that choice
  interacts with rotary embeddings in ways mass accounting
  cannot price.
- Eviction is one shot over a finished sequence. A
  streaming engine evicts as it goes, cannot know future
  mass when it drops a token, and pays recompute or
  offload costs if an evicted token is needed again.
  None of that is priced here.
- One budget for every request. Per layer or per head
  budgets, where sensitive heads keep more, are a
  deployment choice outside this module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "KV_EVICTION_POLICIES",
    "EvictionVerification",
    "KVEvictionContract",
    "KVEvictionPlan",
    "KVEvictionPlanner",
    "KVEvictionPolicyChoice",
    "KVEvictionReport",
    "KVEvictionRequest",
    "PlannedEviction",
    "verify_eviction",
]

KV_EVICTION_POLICIES = (
    "full_cache",
    "sliding_window",
    "sink_window",
    "heavy_hitter",
    "sink_heavy_window",
)

_SINK_POLICIES = ("sink_window", "sink_heavy_window")
_WINDOW_POLICIES = (
    "sliding_window", "sink_window", "sink_heavy_window")


def _check_name(name: str, value) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")


def _check_int(name: str, value, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if not positive and value < 0:
        raise ValueError(f"{name} must not be negative")


def _to_fraction(name: str, value) -> Fraction:
    if isinstance(value, bool) or not isinstance(
            value, (int, float, Fraction)):
        raise ValueError(f"{name} must be a number")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    # Floats convert through their decimal spelling, so a
    # caller who wrote 0.1 gets one tenth exactly rather
    # than the binary expansion of the nearest double.
    return Fraction(str(value))


def _validate_mass(name: str, mass) -> tuple:
    try:
        values = tuple(mass)
    except TypeError:
        raise ValueError(
            f"{name} must be a sequence of numbers") from None
    if not values:
        raise ValueError(f"{name} must have at least one token")
    converted = []
    for value in values:
        fraction = _to_fraction(f"{name} element", value)
        if fraction < 0:
            raise ValueError(
                f"{name} elements must not be negative")
        converted.append(fraction)
    return tuple(converted)


def _check_policy(policy) -> str:
    if policy not in KV_EVICTION_POLICIES:
        raise ValueError(
            "policy must be one of "
            + ", ".join(KV_EVICTION_POLICIES))
    return policy


def _select(mass: tuple, policy: str, *, budget_tokens: int,
            sink_tokens: int, window_tokens: int) -> tuple:
    """Return the sorted retained positions for one request."""
    count = len(mass)
    if policy == "full_cache" or budget_tokens >= count:
        return tuple(range(count))
    if policy == "sliding_window":
        return tuple(range(count - budget_tokens, count))
    sinks = tuple(range(min(sink_tokens, count)))
    if policy == "sink_window":
        recent_count = budget_tokens - len(sinks)
        recent = tuple(range(count - recent_count, count))
        return tuple(sorted(set(sinks) | set(recent)))
    if policy == "heavy_hitter":
        ranked = sorted(
            range(count),
            key=lambda pos: (mass[pos], pos), reverse=True)
        return tuple(sorted(ranked[:budget_tokens]))
    # sink_heavy_window: sinks and the recent window are
    # protected, heavy tokens fill what budget is left.
    recent = tuple(range(count - window_tokens, count))
    protected = set(sinks) | set(recent)
    middle = [pos for pos in range(count)
              if pos not in protected]
    ranked = sorted(
        middle, key=lambda pos: (mass[pos], pos), reverse=True)
    heavy_slots = budget_tokens - len(protected)
    return tuple(sorted(protected | set(ranked[:heavy_slots])))


@dataclass(frozen=True)
class KVEvictionRequest:
    """One sequence: cumulative attention mass per token."""

    name: str
    attention_mass: tuple
    kv_bytes_per_token: int = 1

    def __post_init__(self) -> None:
        _check_name("name", self.name)
        object.__setattr__(
            self, "attention_mass",
            _validate_mass("attention_mass", self.attention_mass))
        _check_int(
            "kv_bytes_per_token", self.kv_bytes_per_token,
            positive=True)

    @property
    def token_count(self) -> int:
        return len(self.attention_mass)

    @property
    def total_mass(self) -> Fraction:
        return sum(self.attention_mass, Fraction(0))


@dataclass(frozen=True)
class PlannedEviction:
    """The retained set and its accounting for one request."""

    name: str
    policy: str
    retained_positions: tuple
    token_count: int
    retained_mass_fraction: float
    sink_retention_fraction: float
    recent_retention_fraction: float
    largest_evicted_run: int
    retained_bytes: int
    saved_bytes: int

    @property
    def retained_tokens(self) -> int:
        return len(self.retained_positions)

    @property
    def evicted_tokens(self) -> int:
        return self.token_count - self.retained_tokens


@dataclass(frozen=True)
class KVEvictionPlan:
    """Aggregate accounting for one policy over requests."""

    policy: str
    requests: tuple
    total_tokens: int
    retained_tokens: int
    retained_mass_fraction: float
    worst_request_retained_fraction: float
    sink_retention_fraction: float
    recent_retention_fraction: float
    retained_token_fraction: float
    largest_evicted_run: int
    retained_bytes: int
    saved_bytes: int

    @property
    def evicted_tokens(self) -> int:
        return self.total_tokens - self.retained_tokens


@dataclass(frozen=True)
class KVEvictionReport:
    passed: bool
    violations: tuple


@dataclass(frozen=True)
class KVEvictionContract:
    """Bounds a policy plan must satisfy, all optional."""

    min_retained_mass_fraction: float = None
    min_worst_request_retained_fraction: float = None
    min_sink_retention_fraction: float = None
    min_recent_retention_fraction: float = None
    max_retained_token_fraction: float = None

    def __post_init__(self) -> None:
        bounds = (
            "min_retained_mass_fraction",
            "min_worst_request_retained_fraction",
            "min_sink_retention_fraction",
            "min_recent_retention_fraction",
            "max_retained_token_fraction",
        )
        if all(getattr(self, name) is None for name in bounds):
            raise ValueError(
                "contract must bound at least one quantity")
        for name in bounds:
            value = getattr(self, name)
            if value is None:
                continue
            fraction = _to_fraction(name, value)
            if fraction < 0 or fraction > 1:
                raise ValueError(
                    f"{name} must be between 0 and 1")
            object.__setattr__(self, name, float(fraction))

    def check(self, plan: KVEvictionPlan) -> KVEvictionReport:
        violations = []
        lower = (
            ("min_retained_mass_fraction",
             plan.retained_mass_fraction),
            ("min_worst_request_retained_fraction",
             plan.worst_request_retained_fraction),
            ("min_sink_retention_fraction",
             plan.sink_retention_fraction),
            ("min_recent_retention_fraction",
             plan.recent_retention_fraction),
        )
        for name, actual in lower:
            bound = getattr(self, name)
            if bound is not None and actual < bound:
                violations.append(
                    f"{name}: {actual:.4f} below {bound:.4f}")
        bound = self.max_retained_token_fraction
        if (bound is not None
                and plan.retained_token_fraction > bound):
            violations.append(
                "max_retained_token_fraction: "
                f"{plan.retained_token_fraction:.4f} "
                f"above {bound:.4f}")
        return KVEvictionReport(
            passed=not violations,
            violations=tuple(violations))


@dataclass(frozen=True)
class KVEvictionPolicyChoice:
    policy: str
    plan: KVEvictionPlan
    report: KVEvictionReport


@dataclass(frozen=True)
class EvictionVerification:
    verdict: str
    violations: tuple
    expected_positions: tuple


def verify_eviction(attention_mass, retained_positions, *,
                    policy: str, budget_tokens: int,
                    sink_tokens: int = 4,
                    window_tokens: int = 64,
                    min_tokens: int = 1) -> EvictionVerification:
    """Check one retained set against the stated policy.

    The verdict is ``unknown`` when the sequence is shorter
    than ``min_tokens`` or carries zero total mass, because
    either way the evidence cannot distinguish policies.
    """
    _check_policy(policy)
    _check_int("budget_tokens", budget_tokens, positive=True)
    _check_int("sink_tokens", sink_tokens)
    _check_int("window_tokens", window_tokens)
    _check_int("min_tokens", min_tokens)
    mass = _validate_mass("attention_mass", attention_mass)
    try:
        supplied = tuple(retained_positions)
    except TypeError:
        raise ValueError(
            "retained_positions must be a sequence") from None
    expected = _select(
        mass, policy, budget_tokens=budget_tokens,
        sink_tokens=sink_tokens, window_tokens=window_tokens)
    if len(mass) < min_tokens or sum(mass, Fraction(0)) == 0:
        return EvictionVerification(
            verdict="unknown", violations=(),
            expected_positions=expected)
    violations = []
    for pos in supplied:
        if isinstance(pos, bool) or not isinstance(pos, int):
            violations.append(
                f"position {pos!r} is not an integer")
    positions = [pos for pos in supplied
                 if isinstance(pos, int)
                 and not isinstance(pos, bool)]
    if len(set(positions)) != len(positions):
        violations.append("duplicate retained positions")
    out_of_range = [pos for pos in positions
                    if pos < 0 or pos >= len(mass)]
    if out_of_range:
        violations.append(
            f"positions out of range: {sorted(out_of_range)}")
    if positions != sorted(positions):
        violations.append("retained positions not sorted")
    if policy != "full_cache" and len(positions) > budget_tokens:
        violations.append(
            f"retained {len(positions)} tokens over budget "
            f"{budget_tokens}")
    kept = set(positions)
    if policy in _SINK_POLICIES:
        dropped = [pos for pos in range(
            min(sink_tokens, len(mass))) if pos not in kept]
        if dropped:
            violations.append(
                f"sink tokens dropped: {dropped}")
    if policy in _WINDOW_POLICIES and len(mass) > budget_tokens:
        if policy == "sliding_window":
            recent = range(len(mass) - budget_tokens, len(mass))
        elif policy == "sink_window":
            recent_count = budget_tokens - sink_tokens
            recent = range(len(mass) - recent_count, len(mass))
        else:
            recent = range(len(mass) - window_tokens, len(mass))
        dropped = [pos for pos in recent if pos not in kept]
        if dropped:
            violations.append(
                f"recent window tokens dropped: {dropped}")
    if kept != set(expected):
        missing = sorted(set(expected) - kept)
        extra = sorted(kept - set(expected))
        violations.append(
            "selection does not match policy: "
            f"missing {missing}, extra {extra}")
    return EvictionVerification(
        verdict="fail" if violations else "pass",
        violations=tuple(violations),
        expected_positions=expected)


class KVEvictionPlanner:
    """Replay eviction policies over the same requests."""

    def __init__(self, *, budget_tokens: int,
                 sink_tokens: int = 4,
                 window_tokens: int = 64) -> None:
        _check_int("budget_tokens", budget_tokens, positive=True)
        _check_int("sink_tokens", sink_tokens)
        _check_int("window_tokens", window_tokens)
        if sink_tokens >= budget_tokens:
            raise ValueError(
                "sink_tokens must be below budget_tokens")
        if sink_tokens + window_tokens > budget_tokens:
            raise ValueError(
                "sink_tokens plus window_tokens must not "
                "exceed budget_tokens")
        self.budget_tokens = budget_tokens
        self.sink_tokens = sink_tokens
        self.window_tokens = window_tokens

    def plan_request(self, request: KVEvictionRequest,
                     policy: str) -> PlannedEviction:
        _check_policy(policy)
        mass = request.attention_mass
        count = len(mass)
        retained = _select(
            mass, policy, budget_tokens=self.budget_tokens,
            sink_tokens=self.sink_tokens,
            window_tokens=self.window_tokens)
        kept = set(retained)
        total = sum(mass, Fraction(0))
        retained_mass = sum(
            (mass[pos] for pos in retained), Fraction(0))
        sink_count = min(self.sink_tokens, count)
        sinks_kept = sum(
            1 for pos in range(sink_count) if pos in kept)
        recent_count = min(self.window_tokens, count)
        recent_kept = sum(
            1 for pos in range(count - recent_count, count)
            if pos in kept)
        largest_run = 0
        run = 0
        for pos in range(count):
            if pos in kept:
                run = 0
            else:
                run += 1
                largest_run = max(largest_run, run)
        retained_bytes = (
            len(retained) * request.kv_bytes_per_token)
        return PlannedEviction(
            name=request.name,
            policy=policy,
            retained_positions=retained,
            token_count=count,
            retained_mass_fraction=(
                float(retained_mass / total) if total else 0.0),
            sink_retention_fraction=(
                sinks_kept / sink_count if sink_count else 1.0),
            recent_retention_fraction=(
                recent_kept / recent_count
                if recent_count else 1.0),
            largest_evicted_run=largest_run,
            retained_bytes=retained_bytes,
            saved_bytes=(
                count * request.kv_bytes_per_token
                - retained_bytes))

    def plan(self, requests, policy: str) -> KVEvictionPlan:
        _check_policy(policy)
        requests = tuple(requests)
        if not requests:
            raise ValueError("at least one request is required")
        planned = tuple(
            self.plan_request(request, policy)
            for request in requests)
        total_mass = sum(
            (request.total_mass for request in requests),
            Fraction(0))
        retained_mass = sum(
            (sum((request.attention_mass[pos]
                  for pos in item.retained_positions),
                 Fraction(0))
             for request, item in zip(requests, planned)),
            Fraction(0))
        total_tokens = sum(item.token_count for item in planned)
        retained_tokens = sum(
            item.retained_tokens for item in planned)
        sink_total = sum(
            min(self.sink_tokens, item.token_count)
            for item in planned)
        sink_kept = sum(
            item.sink_retention_fraction
            * min(self.sink_tokens, item.token_count)
            for item in planned)
        recent_total = sum(
            min(self.window_tokens, item.token_count)
            for item in planned)
        recent_kept = sum(
            item.recent_retention_fraction
            * min(self.window_tokens, item.token_count)
            for item in planned)
        return KVEvictionPlan(
            policy=policy,
            requests=planned,
            total_tokens=total_tokens,
            retained_tokens=retained_tokens,
            retained_mass_fraction=(
                float(retained_mass / total_mass)
                if total_mass else 0.0),
            worst_request_retained_fraction=min(
                item.retained_mass_fraction for item in planned),
            sink_retention_fraction=(
                sink_kept / sink_total if sink_total else 1.0),
            recent_retention_fraction=(
                recent_kept / recent_total
                if recent_total else 1.0),
            retained_token_fraction=(
                retained_tokens / total_tokens),
            largest_evicted_run=max(
                item.largest_evicted_run for item in planned),
            retained_bytes=sum(
                item.retained_bytes for item in planned),
            saved_bytes=sum(item.saved_bytes for item in planned))

    def choose_policy(self, requests, *,
                      contract: KVEvictionContract,
                      policies=KV_EVICTION_POLICIES):
        """Return the best passing policy, or None.

        Highest retained mass wins, then lowest retained
        token fraction, then the earlier candidate.
        """
        best = None
        for policy in policies:
            plan = self.plan(requests, policy)
            report = contract.check(plan)
            if not report.passed:
                continue
            key = (plan.retained_mass_fraction,
                   -plan.retained_token_fraction)
            if best is None or key > best[0]:
                best = (key, KVEvictionPolicyChoice(
                    policy=policy, plan=plan, report=report))
        return best[1] if best is not None else None
