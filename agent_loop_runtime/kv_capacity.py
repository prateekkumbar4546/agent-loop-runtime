"""KV cache capacity planning for inference serving.

Prefix reuse decides how much prompt work can be skipped. Capacity
decides how many sequences can decode at once before the key-value
cache runs out of device memory and the server starts preempting
sequences, discarding their cache state, and recomputing it later.
That failure is usually discovered in production, under load, as a
latency cliff. The arithmetic behind it is simple enough to do
before deploying:

    bytes per token = 2 (keys and values) * layers * kv_heads
                      * head_dim * bytes per element

Grouped-query attention stores fewer key-value heads than query
heads, so ``kv_heads`` is the number that matters, not the query
head count. Halving the element size with a quantized cache halves
the bytes per token, at a quality cost only the caller can measure
on their own evals. A sliding window caps how many tokens of one
sequence stay resident, which bounds long sequences but also bounds
what the model can attend to.

This module is accounting, not serving. There is no model, no GPU,
and no network here, and nothing in it measures a real device. The
caller supplies the model shape, the memory budget left after
weights and activations, and any quality penalty they measured for
a quantized cache. The planner returns how many tokens fit, which
requests can be admitted together, and what block rounding wastes.

Two mechanisms do the work:

- Reserve-for-decode admission. A sequence admitted on its prompt
  length alone keeps growing by one token per decode step. Servers
  that admit on prompt size overcommit, then preempt. This planner
  reserves prompt plus maximum output tokens up front, so an
  admitted sequence can always finish. The cost is visible too:
  sequences that would have finished early hold a reservation they
  never use, and the plan reports reserved-but-unused tokens so the
  trade can be judged instead of assumed.
- Precision choice under a quality budget. Given candidate cache
  precisions with caller-measured quality penalties, the planner
  picks the one that admits the most requests while staying inside
  the penalty budget, preferring the smaller penalty on ties. A
  penalty of zero budget means full precision only, however many
  more requests a quantized cache would fit. The planner never
  invents a penalty: an unmeasured precision is the caller's risk
  to state, not a number to guess here.

Admission order is priority tier first, then arrival order inside a
tier. That is deliberately not shortest-first: maximising the count
by starving long sequences is a scheduling policy with fairness
consequences, and this planner leaves that choice to the caller by
making priority explicit. A request that can never fit, even alone
in an empty cache, is named as oversized rather than deferred
forever. Block rounding follows paged allocation: each sequence
occupies whole blocks, and the rounding waste is reported per plan.

Limits, stated plainly. The model assumes every layer caches the
same shape, no tensor or pipeline parallelism splitting the cache
across devices, no prefix sharing between admitted sequences, and a
single memory pool with no fragmentation beyond block rounding and
the caller's reserve. Real servers differ in all of these. Read the
numbers as a comparison between configurations under one stated
model, and as a lower bound on memory pressure, not as a prediction
of a specific server's throughput or latency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "AdmissionPlan",
    "AdmittedSequence",
    "DeviceBudget",
    "KVCachePlanner",
    "KVPrecision",
    "ModelShape",
    "SequenceRequest",
]

_GIB = 1024 ** 3


def _check_int(name: str, value: int, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")


def _check_number(name: str, value: float, *, minimum: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")


@dataclass(frozen=True)
class ModelShape:
    """The part of a model shape that sizes the key-value cache.

    ``kv_heads`` is the stored key-value head count. Under
    grouped-query or multi-query attention it is smaller than the
    query head count, and using the query count would overstate
    cache size by the group factor.
    """

    layers: int
    kv_heads: int
    head_dim: int

    def __post_init__(self) -> None:
        _check_int("layers", self.layers, minimum=1)
        _check_int("kv_heads", self.kv_heads, minimum=1)
        _check_int("head_dim", self.head_dim, minimum=1)

    def elements_per_token(self) -> int:
        """Stored key plus value elements for one token, all layers."""
        return 2 * self.layers * self.kv_heads * self.head_dim


@dataclass(frozen=True)
class KVPrecision:
    """One cache storage precision and its measured quality cost.

    ``bytes_per_element`` may be fractional for sub-byte formats
    (0.5 for 4-bit). ``quality_penalty`` is in whatever units the
    caller measured, for example eval score points lost against the
    full-precision cache on their own suite. It is required, with
    no default, so a quantized option cannot enter a comparison
    with an unstated cost. ``overhead_fraction`` covers per-block
    scales and zero points that quantized formats store alongside
    the data.
    """

    name: str
    bytes_per_element: float
    quality_penalty: float
    overhead_fraction: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("precision name must be a non-empty string")
        _check_number("bytes_per_element", self.bytes_per_element, minimum=0.0)
        if self.bytes_per_element == 0:
            raise ValueError("bytes_per_element must be positive")
        _check_number("quality_penalty", self.quality_penalty, minimum=0.0)
        _check_number("overhead_fraction", self.overhead_fraction, minimum=0.0)
        if self.overhead_fraction >= 1.0:
            raise ValueError("overhead_fraction must be below 1.0")


@dataclass(frozen=True)
class DeviceBudget:
    """Device memory split into weights, reserve, and cache.

    The cache gets what is left. ``reserve_bytes`` is the caller's
    allowance for activations, workspace, fragmentation, and
    anything else the arithmetic here does not model. Sizing it at
    zero is allowed and usually wrong; the plan reports the split
    so the assumption stays visible.
    """

    total_bytes: int
    weights_bytes: int
    reserve_bytes: int = 0

    def __post_init__(self) -> None:
        _check_int("total_bytes", self.total_bytes, minimum=1)
        _check_int("weights_bytes", self.weights_bytes, minimum=0)
        _check_int("reserve_bytes", self.reserve_bytes, minimum=0)
        if self.weights_bytes + self.reserve_bytes >= self.total_bytes:
            raise ValueError(
                "weights plus reserve leave no room for a cache: "
                f"{self.weights_bytes} + {self.reserve_bytes} "
                f">= {self.total_bytes}"
            )

    @property
    def cache_bytes(self) -> int:
        return self.total_bytes - self.weights_bytes - self.reserve_bytes

    @classmethod
    def from_gib(cls, total_gib: float, weights_gib: float,
                 reserve_gib: float = 0.0) -> "DeviceBudget":
        for name, value in (("total_gib", total_gib),
                            ("weights_gib", weights_gib),
                            ("reserve_gib", reserve_gib)):
            _check_number(name, value, minimum=0.0)
        return cls(
            total_bytes=int(total_gib * _GIB),
            weights_bytes=int(weights_gib * _GIB),
            reserve_bytes=int(reserve_gib * _GIB),
        )


@dataclass(frozen=True)
class SequenceRequest:
    """One sequence asking for cache space.

    ``max_output_tokens`` is the decode reservation. Set it to the
    generation cap the caller will enforce; a reservation against a
    cap nobody enforces protects nothing. ``expected_output_tokens``
    is optional and only feeds the reserved-but-unused accounting.
    Lower ``priority`` numbers are admitted first.
    """

    request_id: str
    prompt_tokens: int
    max_output_tokens: int
    expected_output_tokens: int | None = None
    priority: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("request_id must be a non-empty string")
        _check_int("prompt_tokens", self.prompt_tokens, minimum=1)
        _check_int("max_output_tokens", self.max_output_tokens, minimum=0)
        if self.expected_output_tokens is not None:
            _check_int("expected_output_tokens",
                       self.expected_output_tokens, minimum=0)
            if self.expected_output_tokens > self.max_output_tokens:
                raise ValueError(
                    "expected_output_tokens cannot exceed max_output_tokens"
                )
        _check_int("priority", self.priority, minimum=-(10 ** 9))

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.max_output_tokens


@dataclass(frozen=True)
class AdmittedSequence:
    request_id: str
    resident_tokens: int
    blocks: int
    allocated_tokens: int
    rounding_waste_tokens: int
    unused_reservation_tokens: int

    def to_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "resident_tokens": self.resident_tokens,
            "blocks": self.blocks,
            "allocated_tokens": self.allocated_tokens,
            "rounding_waste_tokens": self.rounding_waste_tokens,
            "unused_reservation_tokens": self.unused_reservation_tokens,
        }


@dataclass(frozen=True)
class AdmissionPlan:
    """Which sequences can decode together, and at what cost."""

    precision: str
    quality_penalty: float
    bytes_per_token: float
    cache_bytes: int
    capacity_tokens: int
    admitted: tuple[AdmittedSequence, ...]
    deferred: tuple[str, ...]
    oversized: tuple[str, ...]
    used_tokens: int
    free_tokens: int

    @property
    def admitted_ids(self) -> tuple[str, ...]:
        return tuple(item.request_id for item in self.admitted)

    @property
    def rounding_waste_tokens(self) -> int:
        return sum(item.rounding_waste_tokens for item in self.admitted)

    @property
    def unused_reservation_tokens(self) -> int:
        return sum(item.unused_reservation_tokens for item in self.admitted)

    @property
    def utilisation(self) -> float:
        if self.capacity_tokens == 0:
            return 0.0
        return self.used_tokens / self.capacity_tokens

    def to_dict(self) -> dict:
        return {
            "precision": self.precision,
            "quality_penalty": self.quality_penalty,
            "bytes_per_token": self.bytes_per_token,
            "cache_bytes": self.cache_bytes,
            "capacity_tokens": self.capacity_tokens,
            "admitted": [item.to_dict() for item in self.admitted],
            "deferred": list(self.deferred),
            "oversized": list(self.oversized),
            "used_tokens": self.used_tokens,
            "free_tokens": self.free_tokens,
            "rounding_waste_tokens": self.rounding_waste_tokens,
            "unused_reservation_tokens": self.unused_reservation_tokens,
            "utilisation": self.utilisation,
        }


class KVCachePlanner:
    """Plan cache capacity and admission for one model and device.

    ``block_tokens`` is the allocation block size, as in paged
    attention. ``sliding_window_tokens`` caps resident tokens per
    sequence when the model uses a sliding window; sequences longer
    than the window occupy the window, and the plan still admits
    them, because the window is an architecture property, not a
    rejection rule. Leave it unset for full attention.
    """

    def __init__(
        self,
        shape: ModelShape,
        budget: DeviceBudget,
        *,
        block_tokens: int = 16,
        sliding_window_tokens: int | None = None,
    ) -> None:
        if not isinstance(shape, ModelShape):
            raise ValueError(f"shape must be a ModelShape, got {shape!r}")
        if not isinstance(budget, DeviceBudget):
            raise ValueError(f"budget must be a DeviceBudget, got {budget!r}")
        _check_int("block_tokens", block_tokens, minimum=1)
        if sliding_window_tokens is not None:
            _check_int("sliding_window_tokens", sliding_window_tokens,
                       minimum=1)
        self.shape = shape
        self.budget = budget
        self.block_tokens = block_tokens
        self.sliding_window_tokens = sliding_window_tokens

    def bytes_per_token(self, precision: KVPrecision) -> float:
        return (
            self.shape.elements_per_token()
            * precision.bytes_per_element
            * (1.0 + precision.overhead_fraction)
        )

    def capacity_tokens(self, precision: KVPrecision) -> int:
        """Whole tokens that fit in the cache at this precision."""
        return int(self.budget.cache_bytes // self.bytes_per_token(precision))

    def resident_tokens(self, request: SequenceRequest) -> int:
        total = request.total_tokens
        if self.sliding_window_tokens is not None:
            total = min(total, self.sliding_window_tokens)
        return total

    def allocated_tokens(self, request: SequenceRequest) -> int:
        resident = self.resident_tokens(request)
        blocks = math.ceil(resident / self.block_tokens)
        return blocks * self.block_tokens

    def max_concurrent(self, precision: KVPrecision,
                       sequence_tokens: int) -> int:
        """Sequences of one fixed total length that fit together."""
        _check_int("sequence_tokens", sequence_tokens, minimum=1)
        resident = sequence_tokens
        if self.sliding_window_tokens is not None:
            resident = min(resident, self.sliding_window_tokens)
        allocated = math.ceil(resident / self.block_tokens) * self.block_tokens
        return self.capacity_tokens(precision) // allocated

    def plan(self, requests, precision: KVPrecision) -> AdmissionPlan:
        """Admit requests in priority, then arrival, order.

        A request is admitted only when its full decode reservation,
        rounded up to whole blocks, fits in the remaining capacity.
        Requests that do not fit now are deferred; later, smaller
        requests in the same or a lower tier are still considered,
        so one long sequence does not block the whole batch. A
        request larger than the entire cache is oversized and will
        never fit at this precision, however long it waits.
        """
        requests = list(requests)
        seen = set()
        for request in requests:
            if not isinstance(request, SequenceRequest):
                raise ValueError(
                    f"requests must be SequenceRequest values, got {request!r}"
                )
            if request.request_id in seen:
                raise ValueError(f"duplicate request id {request.request_id!r}")
            seen.add(request.request_id)
        capacity = self.capacity_tokens(precision)
        ordered = sorted(
            range(len(requests)),
            key=lambda index: (requests[index].priority, index),
        )
        admitted: list[AdmittedSequence] = []
        deferred: list[str] = []
        oversized: list[str] = []
        used = 0
        for index in ordered:
            request = requests[index]
            resident = self.resident_tokens(request)
            allocated = self.allocated_tokens(request)
            if allocated > capacity:
                oversized.append(request.request_id)
                continue
            if used + allocated > capacity:
                deferred.append(request.request_id)
                continue
            used += allocated
            expected = request.expected_output_tokens
            unused = 0
            if expected is not None:
                expected_resident = request.prompt_tokens + expected
                if self.sliding_window_tokens is not None:
                    expected_resident = min(
                        expected_resident, self.sliding_window_tokens
                    )
                unused = max(0, resident - expected_resident)
            admitted.append(AdmittedSequence(
                request_id=request.request_id,
                resident_tokens=resident,
                blocks=allocated // self.block_tokens,
                allocated_tokens=allocated,
                rounding_waste_tokens=allocated - resident,
                unused_reservation_tokens=unused,
            ))
        return AdmissionPlan(
            precision=precision.name,
            quality_penalty=precision.quality_penalty,
            bytes_per_token=self.bytes_per_token(precision),
            cache_bytes=self.budget.cache_bytes,
            capacity_tokens=capacity,
            admitted=tuple(admitted),
            deferred=tuple(deferred),
            oversized=tuple(oversized),
            used_tokens=used,
            free_tokens=capacity - used,
        )

    def choose_precision(
        self,
        requests,
        precisions,
        *,
        max_quality_penalty: float,
    ) -> AdmissionPlan:
        """Best admission plan inside a measured quality budget.

        Precisions whose penalty exceeds the budget are excluded
        before any counting, so extra capacity can never argue its
        way past a quality limit. Among the rest, the plan admitting
        the most requests wins; ties go to the smaller penalty, then
        to fewer deferred, then to the order given. Raises when no
        precision fits the budget, because silently exceeding it is
        the failure this method exists to prevent.
        """
        _check_number("max_quality_penalty", max_quality_penalty, minimum=0.0)
        precisions = list(precisions)
        if not precisions:
            raise ValueError("at least one precision is required")
        names = [precision.name for precision in precisions]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate precision names in {names!r}")
        requests = list(requests)
        eligible = [
            precision for precision in precisions
            if precision.quality_penalty <= max_quality_penalty
        ]
        if not eligible:
            raise ValueError(
                "no precision fits the quality budget "
                f"{max_quality_penalty}: penalties are "
                + ", ".join(
                    f"{p.name}={p.quality_penalty}" for p in precisions
                )
            )
        best: AdmissionPlan | None = None
        for precision in eligible:
            plan = self.plan(requests, precision)
            if best is None or (
                len(plan.admitted), -plan.quality_penalty, -len(plan.deferred)
            ) > (
                len(best.admitted), -best.quality_penalty, -len(best.deferred)
            ):
                best = plan
        assert best is not None
        return best
