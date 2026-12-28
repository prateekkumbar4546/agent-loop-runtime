"""Prefill and decode disaggregation KV transfer contracts.

Splitting prefill and decode onto different workers trades a
compute problem for a data movement problem. The key-value
state built during prefill has to cross an interconnect before
decode can start, and that link is shared. A bulk request with
a long prompt moves a large block of state, and every
interactive request whose state is ready behind it waits for
the whole block, because a transfer in flight is not
preempted. Time to first token then fails on the link, while
both worker pools look healthy in their own dashboards:
prefill finished on time and decode was idle, waiting.

This module audits transfer scheduling policies against that
failure before deployment. It is accounting, not serving: no
model, no GPU, and no network. The caller states a prefill
rate, key-value bytes per prompt token, and a link bandwidth.
Prefill runs first come first served on one prefill engine.
Each finished, or partly finished, prefill releases one
transfer onto one shared serial link. Decode for a request
starts when both its prefill and its transfer are done, so
time to first token is arrival to that moment. Plans report
per-request prefill, transfer wait, and time to first token,
plus mean, p95, and maximum time to first token, deadline
miss fraction over requests that carry a budget, slowdown
against the same request alone on an empty system, link busy
time and utilisation, and mean time to first token by tenant,
so the tenant that paid for the queue is named.

Four transfer policies share one simulation:

- ``fcfs`` moves state in the order transfers become ready.
  Nobody is overtaken, and one bulk transfer at the head of
  the queue delays every interactive transfer behind it.
- ``smallest`` moves the fewest key-value bytes first. Mean
  time to first token drops, and a large transfer under a
  steady stream of small ones waits until the stream ends,
  deadline or not.
- ``deadline`` moves the earliest stated time to first token
  deadline first, with unbudgeted requests last. It protects
  the requests that named a budget and charges the wait to
  the ones that did not, or named a loose one.
- ``fair_share`` moves state for the tenant that has moved
  the fewest bytes so far. One tenant flooding the link with
  bulk prompts cannot hold it, and the honest cost is that a
  tenant sending many tiny requests keeps a low byte count
  and can stay ahead of another tenant large urgent transfer.

Layerwise overlap is a caller fraction: with
``overlap_fraction`` set, a transfer becomes ready that
fraction of the way through prefill instead of at the end, as
when early layers move while later layers still compute.
Overlap hides transfer time behind prefill only when the link
is free; under a queued link it just joins the queue earlier.

``break_even_prompt_tokens`` prices the alternative to moving
state at all: recomputing the prompt on the decode worker at
a caller rate. Below or above the break-even length, one mode
is cheaper at every length and the method returns ``None``,
so transfer never pays on this link is a stated answer rather
than a tuning problem. ``link_load_ratio`` states offered
transfer work over a window; a ratio above 1 means the queue
grows without bound in that window and no ordering policy
fixes it.

Model limits, stated plainly:

- One prefill engine and one link, both serial and
  nonpreemptive. Real deployments shard both, and sharding
  changes who waits, though not the total bytes.
- The link is work conserving: it never idles waiting for a
  future small or urgent transfer, so a policy only orders
  transfers that are already ready.
- Bytes per token and both rates are caller constants.
  Attention cost growth, compression, sparsity, and prefix
  reuse shortening the state are not modelled.
- Decode capacity is not modelled. A plan can meet its time
  to first token contract and still have nowhere to decode.
- Deadlines are caller labels. A request that understates
  its budget buys priority under ``deadline``; nothing here
  audits the honesty of the label.

``KVTransferContract`` bounds mean and p95 time to first
token, deadline miss fraction, and mean slowdown, and names
every bound that broke. ``choose_policy`` keeps candidates
passing the contract, picks the lowest mean time to first
token, and returns no policy at all when none pass, with
every candidate scored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

__all__ = [
    "KVTransferContract",
    "KVTransferPlan",
    "KVTransferPlanner",
    "PlannedTransfer",
    "TransferPolicyChoice",
    "TransferReport",
    "TransferRequest",
]

POLICIES = ("fcfs", "smallest", "deadline", "fair_share")


def _check_number(name: str, value, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if not positive and value < 0:
        raise ValueError(f"{name} must not be negative")


def _check_int(name: str, value, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if not positive and value < 0:
        raise ValueError(f"{name} must not be negative")


def _check_name(name: str, value) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")


@dataclass(frozen=True)
class TransferRequest:
    """One request whose key-value state crosses the link.

    ``arrival_seconds`` is when the request reaches prefill.
    ``ttft_budget_seconds`` is an optional caller deadline on
    time to first token, measured from arrival; requests
    without one cannot miss a deadline and go last under the
    ``deadline`` policy.
    """

    request_id: str
    tenant: str
    arrival_seconds: float
    prompt_tokens: int
    ttft_budget_seconds: float | None = None

    def __post_init__(self) -> None:
        _check_name("request_id", self.request_id)
        _check_name("tenant", self.tenant)
        _check_number("arrival_seconds", self.arrival_seconds)
        _check_int("prompt_tokens", self.prompt_tokens, positive=True)
        if self.ttft_budget_seconds is not None:
            _check_number("ttft_budget_seconds",
                          self.ttft_budget_seconds, positive=True)


@dataclass(frozen=True)
class PlannedTransfer:
    request_id: str
    tenant: str
    arrival_seconds: float
    prompt_tokens: int
    kv_bytes: float
    prefill_start_seconds: float
    prefill_end_seconds: float
    transfer_ready_seconds: float
    transfer_start_seconds: float
    transfer_end_seconds: float
    decode_start_seconds: float
    ttft_seconds: float
    transfer_wait_seconds: float
    slowdown: float
    deadline_missed: bool | None

    def to_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "tenant": self.tenant,
            "arrival_seconds": self.arrival_seconds,
            "prompt_tokens": self.prompt_tokens,
            "kv_bytes": self.kv_bytes,
            "prefill_start_seconds": self.prefill_start_seconds,
            "prefill_end_seconds": self.prefill_end_seconds,
            "transfer_ready_seconds": self.transfer_ready_seconds,
            "transfer_start_seconds": self.transfer_start_seconds,
            "transfer_end_seconds": self.transfer_end_seconds,
            "decode_start_seconds": self.decode_start_seconds,
            "ttft_seconds": self.ttft_seconds,
            "transfer_wait_seconds": self.transfer_wait_seconds,
            "slowdown": self.slowdown,
            "deadline_missed": self.deadline_missed,
        }


@dataclass(frozen=True)
class KVTransferPlan:
    policy: str
    requests: tuple[PlannedTransfer, ...]
    mean_ttft_seconds: float
    p95_ttft_seconds: float
    max_ttft_seconds: float
    mean_slowdown: float
    max_slowdown: float
    deadline_miss_fraction: float
    budgeted_requests: int
    mean_transfer_wait_seconds: float
    link_busy_seconds: float
    link_utilization: float
    total_kv_bytes: float
    mean_ttft_by_tenant: dict = field(default_factory=dict)
    miss_fraction_by_tenant: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "policy": self.policy,
            "requests": [r.to_dict() for r in self.requests],
            "mean_ttft_seconds": self.mean_ttft_seconds,
            "p95_ttft_seconds": self.p95_ttft_seconds,
            "max_ttft_seconds": self.max_ttft_seconds,
            "mean_slowdown": self.mean_slowdown,
            "max_slowdown": self.max_slowdown,
            "deadline_miss_fraction": self.deadline_miss_fraction,
            "budgeted_requests": self.budgeted_requests,
            "mean_transfer_wait_seconds":
                self.mean_transfer_wait_seconds,
            "link_busy_seconds": self.link_busy_seconds,
            "link_utilization": self.link_utilization,
            "total_kv_bytes": self.total_kv_bytes,
            "mean_ttft_by_tenant": dict(self.mean_ttft_by_tenant),
            "miss_fraction_by_tenant":
                dict(self.miss_fraction_by_tenant),
        }


@dataclass(frozen=True)
class TransferReport:
    passed: bool
    violations: tuple[str, ...]

    def to_dict(self) -> dict:
        return {"passed": self.passed,
                "violations": list(self.violations)}


@dataclass(frozen=True)
class KVTransferContract:
    """Caller bounds a transfer policy must meet to ship."""

    max_mean_ttft_seconds: float | None = None
    max_p95_ttft_seconds: float | None = None
    max_deadline_miss_fraction: float | None = None
    max_mean_slowdown: float | None = None

    def __post_init__(self) -> None:
        bounds = (self.max_mean_ttft_seconds,
                  self.max_p95_ttft_seconds,
                  self.max_deadline_miss_fraction,
                  self.max_mean_slowdown)
        if all(bound is None for bound in bounds):
            raise ValueError(
                "contract needs at least one bound; a gate that "
                "cannot fail is decoration")
        if self.max_mean_ttft_seconds is not None:
            _check_number("max_mean_ttft_seconds",
                          self.max_mean_ttft_seconds, positive=True)
        if self.max_p95_ttft_seconds is not None:
            _check_number("max_p95_ttft_seconds",
                          self.max_p95_ttft_seconds, positive=True)
        if self.max_deadline_miss_fraction is not None:
            _check_number("max_deadline_miss_fraction",
                          self.max_deadline_miss_fraction)
            if self.max_deadline_miss_fraction > 1.0:
                raise ValueError(
                    "max_deadline_miss_fraction must be at most 1")
        if self.max_mean_slowdown is not None:
            _check_number("max_mean_slowdown",
                          self.max_mean_slowdown)
            if self.max_mean_slowdown < 1.0:
                raise ValueError(
                    "max_mean_slowdown must be at least 1; "
                    "slowdown cannot go below 1")

    def check(self, plan: KVTransferPlan) -> TransferReport:
        violations = []
        if (self.max_mean_ttft_seconds is not None
                and plan.mean_ttft_seconds
                > self.max_mean_ttft_seconds):
            violations.append(
                f"mean_ttft_seconds {plan.mean_ttft_seconds:.3f} "
                f"exceeds {self.max_mean_ttft_seconds:.3f}")
        if (self.max_p95_ttft_seconds is not None
                and plan.p95_ttft_seconds
                > self.max_p95_ttft_seconds):
            violations.append(
                f"p95_ttft_seconds {plan.p95_ttft_seconds:.3f} "
                f"exceeds {self.max_p95_ttft_seconds:.3f}")
        if (self.max_deadline_miss_fraction is not None
                and plan.deadline_miss_fraction
                > self.max_deadline_miss_fraction):
            violations.append(
                f"deadline_miss_fraction "
                f"{plan.deadline_miss_fraction:.3f} exceeds "
                f"{self.max_deadline_miss_fraction:.3f}")
        if (self.max_mean_slowdown is not None
                and plan.mean_slowdown > self.max_mean_slowdown):
            violations.append(
                f"mean_slowdown {plan.mean_slowdown:.3f} exceeds "
                f"{self.max_mean_slowdown:.3f}")
        return TransferReport(passed=not violations,
                              violations=tuple(violations))


@dataclass(frozen=True)
class TransferPolicyChoice:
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


class KVTransferPlanner:
    """Simulate key-value transfer over one shared link."""

    def __init__(self, *, prefill_tokens_per_second: float,
                 link_bytes_per_second: float,
                 bytes_per_token: float,
                 overlap_fraction: float = 0.0,
                 transfer_fixed_seconds: float = 0.0,
                 recompute_tokens_per_second: float | None = None,
                 recompute_fixed_seconds: float = 0.0) -> None:
        _check_number("prefill_tokens_per_second",
                      prefill_tokens_per_second, positive=True)
        _check_number("link_bytes_per_second",
                      link_bytes_per_second, positive=True)
        _check_number("bytes_per_token", bytes_per_token,
                      positive=True)
        _check_number("overlap_fraction", overlap_fraction)
        if overlap_fraction >= 1.0:
            raise ValueError(
                "overlap_fraction must be below 1; the last "
                "layer state cannot move before it exists")
        _check_number("transfer_fixed_seconds",
                      transfer_fixed_seconds)
        if recompute_tokens_per_second is not None:
            _check_number("recompute_tokens_per_second",
                          recompute_tokens_per_second, positive=True)
        _check_number("recompute_fixed_seconds",
                      recompute_fixed_seconds)
        self.prefill_tokens_per_second = float(
            prefill_tokens_per_second)
        self.link_bytes_per_second = float(link_bytes_per_second)
        self.bytes_per_token = float(bytes_per_token)
        self.overlap_fraction = float(overlap_fraction)
        self.transfer_fixed_seconds = float(transfer_fixed_seconds)
        self.recompute_tokens_per_second = (
            None if recompute_tokens_per_second is None
            else float(recompute_tokens_per_second))
        self.recompute_fixed_seconds = float(
            recompute_fixed_seconds)

    def kv_bytes(self, prompt_tokens: int) -> float:
        _check_int("prompt_tokens", prompt_tokens, positive=True)
        return prompt_tokens * self.bytes_per_token

    def transfer_seconds(self, prompt_tokens: int) -> float:
        """Link time for one transfer, fixed term included."""
        return (self.transfer_fixed_seconds
                + self.kv_bytes(prompt_tokens)
                / self.link_bytes_per_second)

    def uncontended_ttft_seconds(self, prompt_tokens: int) -> float:
        """Time to first token alone on an empty system."""
        _check_int("prompt_tokens", prompt_tokens, positive=True)
        prefill = prompt_tokens / self.prefill_tokens_per_second
        ready = (1.0 - self.overlap_fraction) * prefill
        return max(prefill,
                   ready + self.transfer_seconds(prompt_tokens))

    def break_even_prompt_tokens(self) -> float | None:
        """Prompt length where transfer and recompute cost the same.

        Transfer cost is the fixed term plus state bytes at
        link bandwidth. Recompute cost is its fixed term plus
        prompt tokens at the decode worker rate. Returns
        ``None`` when one mode is cheaper at every positive
        length, which is the answer when the link is too slow
        for state movement to pay at all.
        """
        if self.recompute_tokens_per_second is None:
            raise ValueError(
                "break-even needs recompute_tokens_per_second")
        slope = (self.bytes_per_token / self.link_bytes_per_second
                 - 1.0 / self.recompute_tokens_per_second)
        intercept = (self.transfer_fixed_seconds
                     - self.recompute_fixed_seconds)
        if slope == 0.0:
            return None
        root = -intercept / slope
        return root if root > 0 else None

    def cheaper_mode(self, prompt_tokens: int) -> str:
        """Which way of getting state to decode is cheaper."""
        if self.recompute_tokens_per_second is None:
            raise ValueError(
                "cheaper_mode needs recompute_tokens_per_second")
        _check_int("prompt_tokens", prompt_tokens, positive=True)
        transfer = self.transfer_seconds(prompt_tokens)
        recompute = (self.recompute_fixed_seconds
                     + prompt_tokens
                     / self.recompute_tokens_per_second)
        if math.isclose(transfer, recompute):
            return "equal"
        return "transfer" if transfer < recompute else "recompute"

    def link_load_ratio(self, requests, *,
                        window_seconds: float) -> float:
        """Offered transfer work over a window, as a ratio.

        Above 1 the link cannot drain the window work inside
        the window, so the queue grows and ordering policies
        only choose who waits. The fix is bandwidth, fewer
        bytes, or recompute, not a better queue order.
        """
        _check_number("window_seconds", window_seconds,
                      positive=True)
        ordered = self._validate(requests)
        busy = sum(self.transfer_seconds(r.prompt_tokens)
                   for _, r in ordered)
        return busy / window_seconds

    def plan(self, requests, *, policy: str = "deadline"
             ) -> KVTransferPlan:
        if policy not in POLICIES:
            raise ValueError(
                f"policy must be one of {POLICIES}, got {policy!r}")
        ordered = self._validate(requests)

        prefill: dict[str, tuple[float, float, float]] = {}
        engine_free = 0.0
        for _, request in ordered:
            start = max(request.arrival_seconds, engine_free)
            duration = (request.prompt_tokens
                        / self.prefill_tokens_per_second)
            end = start + duration
            ready = start + (1.0 - self.overlap_fraction) * duration
            prefill[request.request_id] = (start, end, ready)
            engine_free = end

        pending = sorted(
            ordered,
            key=lambda item: (prefill[item[1].request_id][2],
                              item[0]))
        waiting: list[tuple[int, TransferRequest]] = []
        moved_by_tenant: dict[str, float] = {}
        transfer: dict[str, tuple[float, float]] = {}
        link_free = 0.0
        while pending or waiting:
            if not waiting:
                link_free = max(
                    link_free,
                    prefill[pending[0][1].request_id][2])
            while (pending
                   and prefill[pending[0][1].request_id][2]
                   <= link_free):
                waiting.append(pending.pop(0))
            pick = min(
                range(len(waiting)),
                key=lambda i: self._key(
                    policy, waiting[i], prefill, moved_by_tenant))
            _, request = waiting.pop(pick)
            start = link_free
            end = start + self.transfer_seconds(
                request.prompt_tokens)
            transfer[request.request_id] = (start, end)
            moved_by_tenant[request.tenant] = (
                moved_by_tenant.get(request.tenant, 0.0)
                + self.kv_bytes(request.prompt_tokens))
            link_free = end

        planned = []
        for _, request in ordered:
            p_start, p_end, ready = prefill[request.request_id]
            t_start, t_end = transfer[request.request_id]
            decode_start = max(p_end, t_end)
            ttft = decode_start - request.arrival_seconds
            baseline = self.uncontended_ttft_seconds(
                request.prompt_tokens)
            planned.append(PlannedTransfer(
                request_id=request.request_id,
                tenant=request.tenant,
                arrival_seconds=float(request.arrival_seconds),
                prompt_tokens=request.prompt_tokens,
                kv_bytes=self.kv_bytes(request.prompt_tokens),
                prefill_start_seconds=p_start,
                prefill_end_seconds=p_end,
                transfer_ready_seconds=ready,
                transfer_start_seconds=t_start,
                transfer_end_seconds=t_end,
                decode_start_seconds=decode_start,
                ttft_seconds=ttft,
                transfer_wait_seconds=t_start - ready,
                slowdown=ttft / baseline,
                deadline_missed=(
                    None if request.ttft_budget_seconds is None
                    else ttft > request.ttft_budget_seconds),
            ))

        ttfts = sorted(r.ttft_seconds for r in planned)
        budgeted = [r for r in planned
                    if r.deadline_missed is not None]
        busy = sum(self.transfer_seconds(r.prompt_tokens)
                   for r in planned)
        window = (
            max((r.decode_start_seconds for r in planned),
                default=0.0)
            - min((r.arrival_seconds for r in planned),
                  default=0.0))
        return KVTransferPlan(
            policy=policy,
            requests=tuple(planned),
            mean_ttft_seconds=(sum(ttfts) / len(ttfts)
                               if ttfts else 0.0),
            p95_ttft_seconds=self._percentile95(ttfts),
            max_ttft_seconds=ttfts[-1] if ttfts else 0.0,
            mean_slowdown=(sum(r.slowdown for r in planned)
                           / len(planned) if planned else 0.0),
            max_slowdown=max((r.slowdown for r in planned),
                             default=0.0),
            deadline_miss_fraction=(
                sum(1 for r in budgeted if r.deadline_missed)
                / len(budgeted) if budgeted else 0.0),
            budgeted_requests=len(budgeted),
            mean_transfer_wait_seconds=(
                sum(r.transfer_wait_seconds for r in planned)
                / len(planned) if planned else 0.0),
            link_busy_seconds=busy,
            link_utilization=(busy / window if window > 0 else 0.0),
            total_kv_bytes=sum(r.kv_bytes for r in planned),
            mean_ttft_by_tenant=self._group_mean(
                planned, value=lambda r: r.ttft_seconds),
            miss_fraction_by_tenant=self._miss_by_tenant(planned),
        )

    def choose_policy(self, requests, policies=POLICIES, *,
                      contract: KVTransferContract | None = None
                      ) -> TransferPolicyChoice:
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
            if (plan.mean_ttft_seconds, plan.p95_ttft_seconds) < (
                    best.mean_ttft_seconds, best.p95_ttft_seconds):
                chosen = policy
        return TransferPolicyChoice(policy=chosen, plans=plans,
                                    reports=reports)

    def _key(self, policy: str, item, prefill,
             moved_by_tenant) -> tuple:
        seq, request = item
        ready = prefill[request.request_id][2]
        if policy == "fcfs":
            return (ready, seq)
        if policy == "smallest":
            return (self.kv_bytes(request.prompt_tokens), ready, seq)
        if policy == "deadline":
            deadline = (
                math.inf if request.ttft_budget_seconds is None
                else request.arrival_seconds
                + request.ttft_budget_seconds)
            return (deadline, ready, seq)
        return (moved_by_tenant.get(request.tenant, 0.0),
                ready, seq)

    @staticmethod
    def _percentile95(sorted_values: list[float]) -> float:
        if not sorted_values:
            return 0.0
        rank = math.ceil(0.95 * len(sorted_values))
        return sorted_values[max(rank - 1, 0)]

    @staticmethod
    def _group_mean(planned, *, value) -> dict:
        groups: dict[str, list[float]] = {}
        for record in planned:
            groups.setdefault(record.tenant, []).append(
                value(record))
        return {name: sum(values) / len(values)
                for name, values in sorted(groups.items())}

    @staticmethod
    def _miss_by_tenant(planned) -> dict:
        groups: dict[str, list[bool]] = {}
        for record in planned:
            if record.deadline_missed is not None:
                groups.setdefault(record.tenant, []).append(
                    record.deadline_missed)
        return {name: sum(values) / len(values)
                for name, values in sorted(groups.items())}

    @staticmethod
    def _validate(requests) -> list[tuple[int, TransferRequest]]:
        requests = list(requests)
        seen = set()
        for request in requests:
            if not isinstance(request, TransferRequest):
                raise ValueError(
                    "requests must be TransferRequest values")
            if request.request_id in seen:
                raise ValueError(
                    f"duplicate request_id {request.request_id!r}")
            seen.add(request.request_id)
        indexed = list(enumerate(requests))
        indexed.sort(key=lambda item: (item[1].arrival_seconds,
                                       item[0]))
        return [(seq, request) for seq, (_, request)
                in enumerate(indexed)]
