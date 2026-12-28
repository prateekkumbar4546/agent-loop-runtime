"""Prefix KV cache reuse safety contracts for multi-tenant serving.

Prompt prefix planning prices how much reuse an ordering gets.
It does not ask whether a given reuse was allowed. In a shared
serving cache that question has three sharp edges. A private
segment cached under a slot name another tenant also uses can be
served across the tenant boundary. A segment whose content was
revised can keep serving the old key-value state under the same
slot name. And a block kept past its stated lifetime can be
reused long after the caller meant it to expire. Each failure
looks like a cache hit in a hit-rate dashboard, which is why
they survive review.

This module audits reuse policies against those faults before
deployment. It is accounting, not serving: no model, no GPU,
and no network. The caller describes each request as ordered
segments. A segment has a slot ``key``, a token count, a
``scope`` (``public`` segments may be shared across tenants,
``private`` segments may not), and a content ``version`` that
changes when the underlying content changes. The planner
simulates a block cache under four identity policies and counts
reused tokens next to fault blocks, split by fault kind, so a
policy that buys reuse with leakage reads differently from one
that earns it.

Four policies share one simulation:

- ``naive`` identifies a block by slot key and block index only.
  It gets the most reuse and every fault the workload contains.
- ``tenant`` adds the tenant to the identity. Private segments
  stop crossing tenants, but a version bump under the same slot
  still serves stale state, and public segments stop being
  shared, which is the honest price of blanket isolation.
- ``versioned`` adds the content version, scopes private
  segments to their tenant, and lets public segments share
  across tenants. Stale and cross-tenant reuse are gone;
  expired reuse is not checked.
- ``guarded`` is ``versioned`` plus a caller time-to-live: a
  block older than the limit is treated as a miss, removed, and
  counted as an expiration. When request gaps exceed the limit
  this costs all reuse, and the plan says so instead of hiding
  it behind a hit rate.

Model of the cache, stated plainly:

- Reuse is block aligned and segment aligned. Only whole blocks
  of ``block_tokens`` inside one segment can be reused, so a
  segment tail that does not fill a block is always computed.
  This is more conservative than a tokenizer-level cache and
  never invents reuse.
- Reuse is a contiguous prefix. The first block that cannot be
  reused ends reuse for the request; later blocks are computed
  even when resident, because their state was built on top of
  the missing part. Computed blocks are admitted to the cache.
- Eviction is least recently used over blocks, with capacity in
  blocks. Evictions are attributed to the tenant that wrote the
  evicted block, so one tenant flooding the cache shows up as
  evictions charged to the tenants it displaced, next to the
  reuse each tenant actually got.
- Block age runs from when the block was written. Reuse does
  not refresh age, so a popular stale block stays stale instead
  of renewing itself by being served.
- A reused block can carry more than one fault kind at once.
  Fault blocks count distinct reused blocks with at least one
  fault; the per-kind counters can sum to more.

``PrefixReuseContract`` bounds fault blocks, reuse rate, and
evictions per requested block, and names every bound that
broke. ``choose_policy`` keeps candidates passing the contract
and picks the highest reuse rate, returning no policy at all
when none pass, with every candidate scored.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field

__all__ = [
    "PlannedReuseRequest",
    "PrefixReuseContract",
    "PrefixReusePlan",
    "PrefixReusePlanner",
    "ReusePolicyChoice",
    "ReuseReport",
    "ReuseRequest",
    "ReuseSegment",
]

POLICIES = ("naive", "tenant", "versioned", "guarded")
_SCOPES = ("public", "private")


def _check_number(name: str, value, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if not positive and value < 0:
        raise ValueError(f"{name} must not be negative")


def _check_name(name: str, value) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")


@dataclass(frozen=True)
class ReuseSegment:
    """One ordered piece of a prompt prefix.

    ``key`` is the cache slot name, not a content hash: two
    tenants can use the same slot name for different private
    content, and one slot can hold revised content over time.
    ``version`` is the caller content revision for the slot, and
    ``scope`` says whether the segment may cross tenants.
    """

    key: str
    tokens: int
    scope: str = "public"
    version: int = 1

    def __post_init__(self) -> None:
        _check_name("segment key", self.key)
        if isinstance(self.tokens, bool) or not isinstance(
                self.tokens, int):
            raise ValueError("segment tokens must be an integer")
        if self.tokens <= 0:
            raise ValueError("segment tokens must be positive")
        if self.scope not in _SCOPES:
            raise ValueError(
                f"segment scope must be one of {_SCOPES}, "
                f"got {self.scope!r}")
        if isinstance(self.version, bool) or not isinstance(
                self.version, int):
            raise ValueError("segment version must be an integer")
        if self.version < 0:
            raise ValueError("segment version must not be negative")


@dataclass(frozen=True)
class ReuseRequest:
    """One request arriving at the shared cache."""

    request_id: str
    tenant: str
    arrival_seconds: float
    segments: tuple[ReuseSegment, ...]

    def __post_init__(self) -> None:
        _check_name("request_id", self.request_id)
        _check_name("tenant", self.tenant)
        _check_number("arrival_seconds", self.arrival_seconds)
        segments = tuple(self.segments)
        if not segments:
            raise ValueError("a request needs at least one segment")
        for segment in segments:
            if not isinstance(segment, ReuseSegment):
                raise ValueError(
                    "segments must be ReuseSegment values")
        object.__setattr__(self, "segments", segments)

    @property
    def prompt_tokens(self) -> int:
        return sum(s.tokens for s in self.segments)


@dataclass(frozen=True)
class PlannedReuseRequest:
    request_id: str
    tenant: str
    prompt_tokens: int
    reused_tokens: int
    computed_tokens: int
    fault_blocks: int
    cross_tenant_blocks: int
    stale_blocks: int
    expired_blocks: int

    def to_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "tenant": self.tenant,
            "prompt_tokens": self.prompt_tokens,
            "reused_tokens": self.reused_tokens,
            "computed_tokens": self.computed_tokens,
            "fault_blocks": self.fault_blocks,
            "cross_tenant_blocks": self.cross_tenant_blocks,
            "stale_blocks": self.stale_blocks,
            "expired_blocks": self.expired_blocks,
        }


@dataclass(frozen=True)
class PrefixReusePlan:
    policy: str
    requests: tuple[PlannedReuseRequest, ...]
    prompt_tokens: int
    reused_tokens: int
    computed_tokens: int
    requested_blocks: int
    reused_blocks: int
    fault_blocks: int
    cross_tenant_blocks: int
    stale_blocks: int
    expired_blocks: int
    evictions: int
    expirations: int
    evictions_by_tenant: dict = field(default_factory=dict)
    reused_tokens_by_tenant: dict = field(default_factory=dict)

    @property
    def reuse_rate(self) -> float:
        if not self.prompt_tokens:
            return 0.0
        return self.reused_tokens / self.prompt_tokens

    @property
    def fault_rate(self) -> float:
        """Fault blocks per reused block; 0 when nothing reused."""
        if not self.reused_blocks:
            return 0.0
        return self.fault_blocks / self.reused_blocks

    @property
    def evictions_per_block(self) -> float:
        if not self.requested_blocks:
            return 0.0
        return self.evictions / self.requested_blocks

    def to_dict(self) -> dict:
        return {
            "policy": self.policy,
            "requests": [r.to_dict() for r in self.requests],
            "prompt_tokens": self.prompt_tokens,
            "reused_tokens": self.reused_tokens,
            "computed_tokens": self.computed_tokens,
            "requested_blocks": self.requested_blocks,
            "reused_blocks": self.reused_blocks,
            "fault_blocks": self.fault_blocks,
            "cross_tenant_blocks": self.cross_tenant_blocks,
            "stale_blocks": self.stale_blocks,
            "expired_blocks": self.expired_blocks,
            "evictions": self.evictions,
            "expirations": self.expirations,
            "evictions_by_tenant": dict(self.evictions_by_tenant),
            "reused_tokens_by_tenant": dict(
                self.reused_tokens_by_tenant),
            "reuse_rate": self.reuse_rate,
            "fault_rate": self.fault_rate,
            "evictions_per_block": self.evictions_per_block,
        }


@dataclass(frozen=True)
class ReuseReport:
    passed: bool
    violations: tuple[str, ...]

    def to_dict(self) -> dict:
        return {"passed": self.passed,
                "violations": list(self.violations)}


@dataclass(frozen=True)
class PrefixReuseContract:
    """Caller bounds a reuse policy must meet to ship."""

    max_fault_blocks: int | None = None
    min_reuse_rate: float | None = None
    max_evictions_per_block: float | None = None

    def __post_init__(self) -> None:
        if (self.max_fault_blocks is None
                and self.min_reuse_rate is None
                and self.max_evictions_per_block is None):
            raise ValueError(
                "contract needs at least one bound; a gate that "
                "cannot fail is decoration")
        if self.max_fault_blocks is not None:
            if isinstance(self.max_fault_blocks, bool) or not \
                    isinstance(self.max_fault_blocks, int):
                raise ValueError(
                    "max_fault_blocks must be an integer")
            if self.max_fault_blocks < 0:
                raise ValueError(
                    "max_fault_blocks must not be negative")
        if self.min_reuse_rate is not None:
            _check_number("min_reuse_rate", self.min_reuse_rate)
            if self.min_reuse_rate > 1.0:
                raise ValueError("min_reuse_rate must be at most 1")
        if self.max_evictions_per_block is not None:
            _check_number("max_evictions_per_block",
                          self.max_evictions_per_block)

    def check(self, plan: PrefixReusePlan) -> ReuseReport:
        violations = []
        if (self.max_fault_blocks is not None
                and plan.fault_blocks > self.max_fault_blocks):
            violations.append(
                f"fault_blocks {plan.fault_blocks} exceeds "
                f"{self.max_fault_blocks} (cross_tenant "
                f"{plan.cross_tenant_blocks}, stale "
                f"{plan.stale_blocks}, expired "
                f"{plan.expired_blocks})")
        if (self.min_reuse_rate is not None
                and plan.reuse_rate < self.min_reuse_rate):
            violations.append(
                f"reuse_rate {plan.reuse_rate:.3f} below "
                f"{self.min_reuse_rate:.3f}")
        if (self.max_evictions_per_block is not None
                and plan.evictions_per_block
                > self.max_evictions_per_block):
            violations.append(
                f"evictions_per_block "
                f"{plan.evictions_per_block:.3f} exceeds "
                f"{self.max_evictions_per_block:.3f}")
        return ReuseReport(passed=not violations,
                           violations=tuple(violations))


@dataclass(frozen=True)
class ReusePolicyChoice:
    policy: str | None
    plans: dict = field(default_factory=dict)
    reports: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "policy": self.policy,
            "plans": {k: v.to_dict() for k, v in self.plans.items()},
            "reports": {k: v.to_dict()
                        for k, v in self.reports.items()},
        }


@dataclass
class _Entry:
    tenant: str
    version: int
    stored_at: float


class PrefixReusePlanner:
    """Simulate a shared prefix cache under reuse identity policies."""

    def __init__(self, *, capacity_blocks: int,
                 block_tokens: int = 16,
                 ttl_seconds: float | None = None) -> None:
        if isinstance(capacity_blocks, bool) or not isinstance(
                capacity_blocks, int):
            raise ValueError("capacity_blocks must be an integer")
        if capacity_blocks < 0:
            raise ValueError("capacity_blocks must not be negative")
        if isinstance(block_tokens, bool) or not isinstance(
                block_tokens, int):
            raise ValueError("block_tokens must be an integer")
        if block_tokens <= 0:
            raise ValueError("block_tokens must be positive")
        if ttl_seconds is not None:
            _check_number("ttl_seconds", ttl_seconds, positive=True)
        self.capacity_blocks = capacity_blocks
        self.block_tokens = block_tokens
        self.ttl_seconds = ttl_seconds

    def plan(self, requests, *, policy: str = "guarded"
             ) -> PrefixReusePlan:
        if policy not in POLICIES:
            raise ValueError(
                f"policy must be one of {POLICIES}, got {policy!r}")
        ordered = self._validate(requests)
        cache: OrderedDict[tuple, _Entry] = OrderedDict()
        planned = []
        evictions = 0
        expirations = 0
        evictions_by_tenant: dict[str, int] = {}
        reused_by_tenant: dict[str, int] = {}
        total_requested_blocks = 0

        for request in ordered:
            reused = cross = stale = expired = faults = 0
            requested_blocks = 0
            still_reusing = True
            for segment in request.segments:
                blocks = segment.tokens // self.block_tokens
                for index in range(blocks):
                    requested_blocks += 1
                    identity = self._identity(
                        policy, request, segment, index)
                    entry = cache.get(identity)
                    if still_reusing and entry is not None:
                        age = (request.arrival_seconds
                               - entry.stored_at)
                        if (policy == "guarded"
                                and self.ttl_seconds is not None
                                and age > self.ttl_seconds):
                            del cache[identity]
                            expirations += 1
                            entry = None
                        else:
                            cache.move_to_end(identity)
                            reused += 1
                            fault = False
                            if (segment.scope == "private"
                                    and entry.tenant
                                    != request.tenant):
                                cross += 1
                                fault = True
                            if entry.version != segment.version:
                                stale += 1
                                fault = True
                            if (self.ttl_seconds is not None
                                    and age > self.ttl_seconds):
                                expired += 1
                                fault = True
                            if fault:
                                faults += 1
                            continue
                    still_reusing = False
                    if self.capacity_blocks > 0:
                        cache[identity] = _Entry(
                            tenant=request.tenant,
                            version=segment.version,
                            stored_at=request.arrival_seconds)
                        cache.move_to_end(identity)
                        while len(cache) > self.capacity_blocks:
                            _, victim = cache.popitem(last=False)
                            evictions += 1
                            evictions_by_tenant[victim.tenant] = (
                                evictions_by_tenant.get(
                                    victim.tenant, 0) + 1)
            reused_tokens = reused * self.block_tokens
            reused_by_tenant[request.tenant] = (
                reused_by_tenant.get(request.tenant, 0)
                + reused_tokens)
            planned.append(PlannedReuseRequest(
                request_id=request.request_id,
                tenant=request.tenant,
                prompt_tokens=request.prompt_tokens,
                reused_tokens=reused_tokens,
                computed_tokens=(request.prompt_tokens
                                 - reused_tokens),
                fault_blocks=faults,
                cross_tenant_blocks=cross,
                stale_blocks=stale,
                expired_blocks=expired,
            ))
            total_requested_blocks += requested_blocks

        return PrefixReusePlan(
            policy=policy,
            requests=tuple(planned),
            prompt_tokens=sum(r.prompt_tokens for r in planned),
            reused_tokens=sum(r.reused_tokens for r in planned),
            computed_tokens=sum(
                r.computed_tokens for r in planned),
            requested_blocks=total_requested_blocks,
            reused_blocks=sum(
                r.reused_tokens // self.block_tokens
                for r in planned),
            fault_blocks=sum(r.fault_blocks for r in planned),
            cross_tenant_blocks=sum(
                r.cross_tenant_blocks for r in planned),
            stale_blocks=sum(r.stale_blocks for r in planned),
            expired_blocks=sum(r.expired_blocks for r in planned),
            evictions=evictions,
            expirations=expirations,
            evictions_by_tenant=evictions_by_tenant,
            reused_tokens_by_tenant=reused_by_tenant,
        )

    def choose_policy(self, requests, policies=POLICIES, *,
                      contract: PrefixReuseContract | None = None
                      ) -> ReusePolicyChoice:
        policies = tuple(policies)
        if not policies:
            raise ValueError("choose_policy needs a candidate")
        if len(set(policies)) != len(policies):
            raise ValueError("candidate policies must be unique")
        plans = {p: self.plan(requests, policy=p) for p in policies}
        reports = {}
        if contract is not None:
            reports = {p: contract.check(plans[p]) for p in policies}
            passing = [p for p in policies if reports[p].passed]
        else:
            passing = list(policies)
        chosen = None
        for policy in passing:
            if chosen is None:
                chosen = policy
                continue
            plan, best = plans[policy], plans[chosen]
            if (plan.reuse_rate, -plan.evictions) > (
                    best.reuse_rate, -best.evictions):
                chosen = policy
        return ReusePolicyChoice(policy=chosen, plans=plans,
                                 reports=reports)

    @staticmethod
    def _identity(policy, request, segment, index) -> tuple:
        if policy == "naive":
            return (segment.key, index)
        if policy == "tenant":
            return (request.tenant, segment.key, index)
        owner = (request.tenant if segment.scope == "private"
                 else "*public*")
        return (owner, segment.key, segment.version, index)

    @staticmethod
    def _validate(requests) -> list[ReuseRequest]:
        requests = list(requests)
        seen = set()
        for request in requests:
            if not isinstance(request, ReuseRequest):
                raise ValueError(
                    "requests must be ReuseRequest values")
            if request.request_id in seen:
                raise ValueError(
                    f"duplicate request_id {request.request_id!r}")
            seen.add(request.request_id)
        return sorted(requests,
                      key=lambda r: r.arrival_seconds)
