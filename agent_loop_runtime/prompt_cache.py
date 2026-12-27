"""Prompt prefix cache planning and cost accounting.

Many model servers reuse the key-value state of a prompt prefix
when a later request starts with the same tokens, and charge less
for the reused part. Whether that reuse happens depends on things
the caller controls before any request is sent: how the prompt is
split into a shared prefix and a unique suffix, the order requests
are sent in, and whether unique suffixes are allowed to push shared
prefixes out of a finite cache.

This module plans a batch of requests against a simulated prefix
cache so those choices can be measured before spending anything.
It is accounting, not serving. There is no model, no GPU, and no
network here. The caller describes each prompt as ordered segments
with token counts, supplies the cache capacity and the per-token
rates, and gets back an ordering plus per-request estimates of
reused tokens, computed tokens, cache writes, evictions, and cost.

Model of the cache, stated plainly:

- Reuse is block aligned. Only whole blocks of ``block_tokens``
  tokens can be reused, so a shared prefix of 100 tokens with a
  16 token block reuses 96. The tail of a prompt that does not
  fill a block is never cached.
- Reuse is a contiguous prefix. If an early block was evicted,
  later blocks do not count as reused even when they are still
  resident, because their state was computed on top of the
  missing part.
- Block identity comes from the segment keys and offsets covering
  the block. Two prompts share a block only when the same segment
  content sits at the same position. Same text under a different
  key, or at a different offset, is a different block. That is
  conservative: it can undercount reuse a real tokenizer would
  find, and it never invents reuse that is not there.
- Eviction is least recently used over blocks, with capacity in
  tokens. Real servers differ in eviction policy, block size, and
  whether they share a cache across tenants, so treat the numbers
  as a comparison between orderings under one stated model, not
  as a prediction of a specific server bill.
- Admission decides which computed blocks enter the cache.
  ``all`` admits everything, which lets a long unique suffix evict
  a shared prefix. ``shared`` admits only blocks that appear in
  at least two requests in the batch, so unique suffixes never
  pollute the cache. Admission needs the batch up front; a
  streaming caller that cannot see future requests should use
  ``all`` and read the shared numbers as an upper bound.

Ordering is greedy: at each step, among the requests in the
highest remaining priority tier, pick the one with the most
currently reusable prefix tokens, breaking ties toward the
request whose blocks are shared with the most remaining work,
then arrival order. Requests never move across priority tiers,
so a caller can pin urgent work ahead of batch work and still get
cache-aware ordering inside each tier. Greedy is not optimal. It
is deterministic, explainable per pick, and measured against
arrival order in the seeded eval.
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass, field

__all__ = [
    "CacheCostModel",
    "CachePlan",
    "CacheRequest",
    "PlannedRequest",
    "PrefixCachePlanner",
    "PromptSegment",
]

_ORDERS = ("cache_aware", "arrival")
_ADMISSIONS = ("shared", "all")


def _check_number(name: str, value: float, *, minimum: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value!r}")


@dataclass(frozen=True)
class PromptSegment:
    """One ordered piece of a prompt.

    ``key`` identifies the content. Two segments with the same key
    are the same tokens; the planner trusts the caller on that and
    never sees the text itself, which keeps prompt content out of
    plans and logs. ``tokens`` is the segment length under whatever
    tokenizer the caller uses.
    """

    key: str
    tokens: int

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("segment key must be a non-empty string")
        if isinstance(self.tokens, bool) or not isinstance(self.tokens, int):
            raise ValueError(f"segment tokens must be an int, got {self.tokens!r}")
        if self.tokens <= 0:
            raise ValueError(f"segment tokens must be positive, got {self.tokens}")


@dataclass(frozen=True)
class CacheRequest:
    """One prompt to plan: ordered segments plus a priority tier.

    Lower ``priority`` numbers are planned first. Ordering never
    moves a request ahead of a higher priority tier, so priority
    is the caller's hard constraint and cache reuse is optimised
    only inside it.
    """

    request_id: str
    segments: tuple[PromptSegment, ...]
    priority: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise ValueError("request_id must be a non-empty string")
        segments = tuple(self.segments)
        if not segments:
            raise ValueError(f"request {self.request_id!r} has no segments")
        for segment in segments:
            if not isinstance(segment, PromptSegment):
                raise ValueError(
                    "segments must be PromptSegment values, "
                    f"got {segment!r}"
                )
        object.__setattr__(self, "segments", segments)
        if isinstance(self.priority, bool) or not isinstance(self.priority, int):
            raise ValueError(f"priority must be an int, got {self.priority!r}")

    @property
    def prompt_tokens(self) -> int:
        return sum(segment.tokens for segment in self.segments)


@dataclass(frozen=True)
class CacheCostModel:
    """Per-token rates, in whatever currency the caller uses.

    ``miss`` is charged per computed token, ``hit`` per reused
    token, and ``write`` per token of a block newly admitted to
    the cache. Some providers charge a premium to write a cache
    entry and a discount to read it; others fold both into one
    input rate, in which case set ``write`` to 0 and ``hit`` to
    the discounted rate. Rates are inputs, never built-in prices,
    so the estimates stay honest as pricing changes.
    """

    miss_per_token: float
    hit_per_token: float
    write_per_token: float = 0.0

    def __post_init__(self) -> None:
        _check_number("miss_per_token", self.miss_per_token, minimum=0.0)
        _check_number("hit_per_token", self.hit_per_token, minimum=0.0)
        _check_number("write_per_token", self.write_per_token, minimum=0.0)


@dataclass(frozen=True)
class PlannedRequest:
    """Accounting for one request at its planned position."""

    request_id: str
    position: int
    priority: int
    prompt_tokens: int
    cached_tokens: int
    computed_tokens: int
    written_tokens: int
    evictions: int
    estimated_cost: float

    @property
    def cache_hit_rate(self) -> float:
        if self.prompt_tokens == 0:
            return 0.0
        return self.cached_tokens / self.prompt_tokens

    def to_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "position": self.position,
            "priority": self.priority,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "computed_tokens": self.computed_tokens,
            "written_tokens": self.written_tokens,
            "evictions": self.evictions,
            "estimated_cost": self.estimated_cost,
            "cache_hit_rate": self.cache_hit_rate,
        }


@dataclass(frozen=True)
class CachePlan:
    """A planned ordering with totals over the batch."""

    entries: tuple[PlannedRequest, ...]
    order: str
    admission: str
    capacity_tokens: int
    block_tokens: int
    peak_occupancy_tokens: int

    @property
    def request_ids(self) -> tuple[str, ...]:
        return tuple(entry.request_id for entry in self.entries)

    @property
    def prompt_tokens(self) -> int:
        return sum(entry.prompt_tokens for entry in self.entries)

    @property
    def cached_tokens(self) -> int:
        return sum(entry.cached_tokens for entry in self.entries)

    @property
    def computed_tokens(self) -> int:
        return sum(entry.computed_tokens for entry in self.entries)

    @property
    def written_tokens(self) -> int:
        return sum(entry.written_tokens for entry in self.entries)

    @property
    def evictions(self) -> int:
        return sum(entry.evictions for entry in self.entries)

    @property
    def estimated_cost(self) -> float:
        return sum(entry.estimated_cost for entry in self.entries)

    @property
    def cache_hit_rate(self) -> float:
        if self.prompt_tokens == 0:
            return 0.0
        return self.cached_tokens / self.prompt_tokens

    def to_dict(self) -> dict:
        return {
            "order": self.order,
            "admission": self.admission,
            "capacity_tokens": self.capacity_tokens,
            "block_tokens": self.block_tokens,
            "peak_occupancy_tokens": self.peak_occupancy_tokens,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "computed_tokens": self.computed_tokens,
            "written_tokens": self.written_tokens,
            "evictions": self.evictions,
            "estimated_cost": self.estimated_cost,
            "cache_hit_rate": self.cache_hit_rate,
            "entries": [entry.to_dict() for entry in self.entries],
        }


# A block identity: the (segment key, start offset, end offset)
# pieces covering the block, in order. Hashable and content free.
_Block = tuple


def _blocks_for(request: CacheRequest, block_tokens: int) -> tuple[_Block, ...]:
    spans = []
    start = 0
    for segment in request.segments:
        spans.append((segment.key, start, start + segment.tokens))
        start += segment.tokens
    blocks = []
    block_start = 0
    while block_start + block_tokens <= start:
        block_end = block_start + block_tokens
        pieces = tuple(
            (key, max(block_start, seg_start) - seg_start,
             min(block_end, seg_end) - seg_start)
            for key, seg_start, seg_end in spans
            if seg_start < block_end and seg_end > block_start
        )
        blocks.append(pieces)
        block_start = block_end
    return tuple(blocks)


@dataclass
class _CacheSim:
    """Least recently used block cache with contiguous prefix hits."""

    capacity_blocks: int
    _resident: OrderedDict = field(default_factory=OrderedDict)
    peak_blocks: int = 0

    def reusable_blocks(self, blocks: tuple[_Block, ...]) -> int:
        count = 0
        for block in blocks:
            if block not in self._resident:
                break
            count += 1
        return count

    def process(
        self, blocks: tuple[_Block, ...], admitted: frozenset | None
    ) -> tuple[int, int, int]:
        """Run one request. Returns (hit blocks, written blocks, evictions)."""
        hits = self.reusable_blocks(blocks)
        for block in blocks[:hits]:
            self._resident.move_to_end(block)
        written = 0
        evictions = 0
        for block in blocks[hits:]:
            if admitted is not None and block not in admitted:
                continue
            if block in self._resident:
                self._resident.move_to_end(block)
                continue
            self._resident[block] = None
            written += 1
            while len(self._resident) > self.capacity_blocks:
                self._resident.popitem(last=False)
                evictions += 1
        self.peak_blocks = max(self.peak_blocks, len(self._resident))
        return hits, written, evictions


class PrefixCachePlanner:
    """Plan request order and admission against a simulated cache.

    ``capacity_tokens`` is the usable prefix cache size and
    ``block_tokens`` the reuse granularity. A capacity that does
    not hold one whole block is rejected at construction instead
    of silently planning around a cache that can hold nothing.
    """

    def __init__(
        self,
        capacity_tokens: int,
        cost_model: CacheCostModel,
        block_tokens: int = 16,
    ) -> None:
        if isinstance(block_tokens, bool) or not isinstance(block_tokens, int):
            raise ValueError(f"block_tokens must be an int, got {block_tokens!r}")
        if block_tokens <= 0:
            raise ValueError(f"block_tokens must be positive, got {block_tokens}")
        if isinstance(capacity_tokens, bool) or not isinstance(
            capacity_tokens, int
        ):
            raise ValueError(
                f"capacity_tokens must be an int, got {capacity_tokens!r}"
            )
        if capacity_tokens < block_tokens:
            raise ValueError(
                "capacity_tokens must hold at least one block: "
                f"{capacity_tokens} < {block_tokens}"
            )
        if not isinstance(cost_model, CacheCostModel):
            raise ValueError(f"cost_model must be a CacheCostModel, got {cost_model!r}")
        self.capacity_tokens = capacity_tokens
        self.block_tokens = block_tokens
        self.cost_model = cost_model

    @property
    def capacity_blocks(self) -> int:
        return self.capacity_tokens // self.block_tokens

    def plan(
        self,
        requests,
        order: str = "cache_aware",
        admission: str = "shared",
    ) -> CachePlan:
        """Return an ordering and its estimated accounting.

        ``order`` is ``cache_aware`` for the greedy ordering or
        ``arrival`` to account for the order given, which is the
        baseline a caller compares against. ``admission`` is
        ``shared`` (only blocks used by at least two requests in
        the batch enter the cache) or ``all``. The naive baseline
        is ``order="arrival", admission="all"``.
        """
        if order not in _ORDERS:
            raise ValueError(f"order must be one of {_ORDERS}, got {order!r}")
        if admission not in _ADMISSIONS:
            raise ValueError(
                f"admission must be one of {_ADMISSIONS}, got {admission!r}"
            )
        requests = list(requests)
        seen = set()
        for request in requests:
            if not isinstance(request, CacheRequest):
                raise ValueError(f"requests must be CacheRequest values, got {request!r}")
            if request.request_id in seen:
                raise ValueError(f"duplicate request_id {request.request_id!r}")
            seen.add(request.request_id)

        blocks_by_id = {
            request.request_id: _blocks_for(request, self.block_tokens)
            for request in requests
        }
        admitted = None
        if admission == "shared":
            frequency = Counter()
            for blocks in blocks_by_id.values():
                frequency.update(set(blocks))
            admitted = frozenset(
                block for block, count in frequency.items() if count >= 2
            )

        sim = _CacheSim(capacity_blocks=self.capacity_blocks)
        entries = []
        if order == "arrival":
            sequence = list(requests)
        else:
            sequence = self._greedy_order(requests, blocks_by_id, admitted, sim)
            # The greedy pass already advanced the simulation while
            # choosing; replay from a clean cache for accounting so
            # both orders share one accounting path.
            sim = _CacheSim(capacity_blocks=self.capacity_blocks)

        for position, request in enumerate(sequence):
            blocks = blocks_by_id[request.request_id]
            hits, written, evictions = sim.process(blocks, admitted)
            cached = hits * self.block_tokens
            computed = request.prompt_tokens - cached
            written_tokens = written * self.block_tokens
            cost = (
                computed * self.cost_model.miss_per_token
                + cached * self.cost_model.hit_per_token
                + written_tokens * self.cost_model.write_per_token
            )
            entries.append(
                PlannedRequest(
                    request_id=request.request_id,
                    position=position,
                    priority=request.priority,
                    prompt_tokens=request.prompt_tokens,
                    cached_tokens=cached,
                    computed_tokens=computed,
                    written_tokens=written_tokens,
                    evictions=evictions,
                    estimated_cost=cost,
                )
            )
        return CachePlan(
            entries=tuple(entries),
            order=order,
            admission=admission,
            capacity_tokens=self.capacity_tokens,
            block_tokens=self.block_tokens,
            peak_occupancy_tokens=sim.peak_blocks * self.block_tokens,
        )

    def _greedy_order(self, requests, blocks_by_id, admitted, sim):
        remaining = list(requests)
        sequence = []
        while remaining:
            tier = min(request.priority for request in remaining)
            candidates = [r for r in remaining if r.priority == tier]
            # Shared potential: blocks of this request that other
            # remaining requests also carry. It only breaks ties
            # between equal immediate hits, favouring the request
            # that warms the cache for the most remaining work.
            frequency = Counter()
            for request in remaining:
                frequency.update(set(blocks_by_id[request.request_id]))

            def score(request):
                blocks = blocks_by_id[request.request_id]
                hits = sim.reusable_blocks(blocks)
                shared = sum(
                    1 for block in set(blocks) if frequency[block] >= 2
                )
                return (hits, shared)

            best = max(candidates, key=score)
            # max keeps the first candidate on ties, which is
            # arrival order because candidates preserve input order.
            sequence.append(best)
            remaining.remove(best)
            sim.process(blocks_by_id[best.request_id], admitted)
        return sequence
