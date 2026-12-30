"""Paged attention block table and copy-on-write fork contracts.

Paged key-value cache allocation stores a sequence as a
block table: a list of fixed size physical blocks, shared
between sequences when one sequence forks from another, as
in beam search, parallel sampling, and speculative
branches. Sharing is where the savings are, and also where
a quiet correctness bug lives. If a fork shares the parent
tail block and both sequences then append different tokens
into that same block, the second writer overwrites the
first writer tokens. Neither sequence errors. Each one
simply reads back a history that is partly the other
sequence history, and generation continues from corrupted
state. The standard guard is reference counting plus
copy-on-write: a shared block is copied before the first
write into it, and a block returns to the free pool only
when its last reference goes away.

This module makes that contract executable and auditable
before deployment. It is accounting, not serving: no
model, no GPU, and no kernel. Physical blocks hold caller
token ids so corruption is observable as a read-back
mismatch instead of a claim. Three fork modes share one
manager:

- ``copy_on_write`` shares every block at fork, increments
  reference counts, and copies only a shared partial tail
  block before appending into it. A fork whose tail block
  is already full copies nothing, because the next token
  lands in a fresh block.
- ``eager_copy`` copies every block at fork. It is safe
  under any later write pattern and pays the full prefix
  copy for every branch, including branches that never
  write.
- ``shared_mutable`` shares blocks and writes in place.
  It is the unsafe baseline, kept so the eval can show
  the corruption a missing copy-on-write guard produces,
  and so a workload where it happens not to corrupt is
  visible as luck rather than proof.

Allocation is atomic. A create, fork, or append that
cannot get every block it needs raises
``BlockAllocationError`` and leaves sequence contents,
block tables, and reference counts exactly as they were;
only the failed allocation counter moves. A half appended
sequence or a reference count bumped for a fork that never
happened would be a leak or a double free waiting for a
later step. Freed blocks return to the pool only at
reference count zero, and allocation reuses the lowest
free block id first, so reuse after free is deterministic
and testable. ``audit`` re-derives every reference count
from the live block tables and names any mismatch, any
block both free and referenced, and any block referenced
twice by one sequence.

``PagedBlockPlanner`` replays a caller operation list
under each mode, tracking the expected logical tokens of
every live sequence independently of the manager. After
each operation it reads every live sequence back and
counts corrupted sequences and corruption events, so a
sequence corrupted and then freed is still counted. Plans
report copies and tokens copied, peak and final block
use, shared blocks, allocation failures and their
fraction, leaked blocks, and mean logical tail waste.
``PagedBlockContract`` bounds corrupted sequences, leaked
blocks, tokens copied, allocation failure fraction, and
peak block fraction, and names every bound that broke.
``choose_mode`` keeps modes passing the contract and
picks the fewest tokens copied, then the lowest peak
block use, then the earlier candidate. A contract that
does not bound corruption can pick ``shared_mutable`` on
copy cost alone, which is why the eval contract bounds
corruption at zero.

Model limits, stated plainly:

- One block pool, one block size, append only sequences.
  Truncation, sliding window eviction, and block swapping
  to host memory are not modelled.
- Token ids stand in for key-value state. Copy cost is
  counted in tokens copied, not bytes, bandwidth, or
  kernel time, and a real copy moves every layer and head.
- Reference counts are exact integers updated in one
  thread. Races between a finishing sequence and a fork
  on another worker are not modelled.
- Prefix sharing is by fork only. Two unrelated sequences
  with the same prompt do not share blocks here, and hash
  based prefix lookup is a separate mechanism.
- Corruption detection compares token ids. A real cache
  holds floats, where a partial overwrite could corrupt
  some heads and not others; token equality is the
  stricter, simpler check.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

__all__ = [
    "BlockAllocationError",
    "BlockOperation",
    "BlockStats",
    "PagedBlockContract",
    "PagedBlockManager",
    "PagedBlockPlan",
    "PagedBlockPlanner",
    "PagedBlockReport",
    "PagedModeChoice",
]

MODES = ("copy_on_write", "eager_copy", "shared_mutable")
_KINDS = ("create", "fork", "append", "free")


class BlockAllocationError(RuntimeError):
    """The block pool cannot satisfy an operation atomically."""


def _check_int(name: str, value, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if not positive and value < 0:
        raise ValueError(f"{name} must not be negative")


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


def _check_tokens(tokens) -> tuple[int, ...]:
    if isinstance(tokens, (str, bytes)):
        raise ValueError("tokens must be an iterable of token ids")
    try:
        values = tuple(tokens)
    except TypeError:
        raise ValueError(
            "tokens must be an iterable of token ids") from None
    for value in values:
        _check_int("token id", value)
    return values


@dataclass(frozen=True)
class BlockStats:
    mode: str
    total_blocks: int
    block_tokens: int
    used_blocks: int
    free_blocks: int
    live_sequences: int
    shared_blocks: int
    copies: int
    tokens_copied: int
    allocations: int
    blocks_freed: int
    failed_allocations: int

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "total_blocks": self.total_blocks,
            "block_tokens": self.block_tokens,
            "used_blocks": self.used_blocks,
            "free_blocks": self.free_blocks,
            "live_sequences": self.live_sequences,
            "shared_blocks": self.shared_blocks,
            "copies": self.copies,
            "tokens_copied": self.tokens_copied,
            "allocations": self.allocations,
            "blocks_freed": self.blocks_freed,
            "failed_allocations": self.failed_allocations,
        }


class PagedBlockManager:
    """One paged block pool with reference counted sharing."""

    def __init__(self, *, total_blocks: int, block_tokens: int = 16,
                 mode: str = "copy_on_write") -> None:
        _check_int("total_blocks", total_blocks, positive=True)
        _check_int("block_tokens", block_tokens, positive=True)
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.total_blocks = total_blocks
        self.block_tokens = block_tokens
        self.mode = mode
        self._free: list[int] = list(range(total_blocks))
        heapq.heapify(self._free)
        self._contents: dict[int, list[int]] = {}
        self._refcounts: dict[int, int] = {}
        self._tables: dict[str, list[int]] = {}
        self._lengths: dict[str, int] = {}
        self._copies = 0
        self._tokens_copied = 0
        self._allocations = 0
        self._blocks_freed = 0
        self._failed_allocations = 0

    @property
    def used_blocks(self) -> int:
        return len(self._contents)

    @property
    def free_blocks(self) -> int:
        return len(self._free)

    @property
    def live_sequences(self) -> tuple[str, ...]:
        return tuple(sorted(self._tables))

    def stats(self) -> BlockStats:
        return BlockStats(
            mode=self.mode,
            total_blocks=self.total_blocks,
            block_tokens=self.block_tokens,
            used_blocks=self.used_blocks,
            free_blocks=self.free_blocks,
            live_sequences=len(self._tables),
            shared_blocks=sum(
                1 for count in self._refcounts.values() if count > 1),
            copies=self._copies,
            tokens_copied=self._tokens_copied,
            allocations=self._allocations,
            blocks_freed=self._blocks_freed,
            failed_allocations=self._failed_allocations,
        )

    def blocks_for_tokens(self, token_count: int) -> int:
        _check_int("token_count", token_count)
        return -(-token_count // self.block_tokens)

    def max_copy_on_write_tokens(self) -> int:
        """Most tokens one copy-on-write append can copy.

        Only a shared partial tail block is copied, so the
        bound is one block minus one token, independent of
        prefix length. An eager fork copies the whole
        prefix, which is the gap the eval measures.
        """
        return self.block_tokens - 1

    def create(self, sequence_id: str, tokens=()) -> None:
        _check_name("sequence_id", sequence_id)
        values = _check_tokens(tokens)
        if sequence_id in self._tables:
            raise ValueError(f"sequence {sequence_id!r} already exists")
        needed = self.blocks_for_tokens(len(values))
        self._require(needed, f"create {sequence_id!r}")
        table = []
        for start in range(0, len(values), self.block_tokens):
            block = self._allocate()
            self._contents[block] = list(
                values[start:start + self.block_tokens])
            table.append(block)
        self._tables[sequence_id] = table
        self._lengths[sequence_id] = len(values)

    def fork(self, source_id: str, sequence_id: str) -> None:
        _check_name("source_id", source_id)
        _check_name("sequence_id", sequence_id)
        source = self._table(source_id)
        if sequence_id in self._tables:
            raise ValueError(f"sequence {sequence_id!r} already exists")
        if self.mode == "eager_copy":
            self._require(len(source), f"fork {sequence_id!r}")
            table = []
            for block in source:
                clone = self._allocate()
                self._contents[clone] = list(self._contents[block])
                self._copies += 1
                self._tokens_copied += len(self._contents[block])
                table.append(clone)
        else:
            table = list(source)
            for block in table:
                self._refcounts[block] += 1
        self._tables[sequence_id] = table
        self._lengths[sequence_id] = self._lengths[source_id]

    def append(self, sequence_id: str, tokens) -> None:
        values = _check_tokens(tokens)
        table = self._table(sequence_id)
        if not values:
            return
        length = self._lengths[sequence_id]
        tail_fill = length % self.block_tokens
        copy_tail = (
            self.mode == "copy_on_write"
            and bool(table)
            and tail_fill != 0
            and self._refcounts[table[-1]] > 1)
        room_in_tail = (
            self.block_tokens - tail_fill if tail_fill else 0)
        overflow = max(0, len(values) - room_in_tail)
        needed = (1 if copy_tail else 0) + self.blocks_for_tokens(overflow)
        self._require(needed, f"append to {sequence_id!r}")

        position = 0
        if tail_fill:
            if copy_tail:
                old = table[-1]
                clone = self._allocate()
                self._contents[clone] = list(self._contents[old])
                self._copies += 1
                self._tokens_copied += len(self._contents[old])
                self._release(old)
                table[-1] = clone
            take = min(room_in_tail, len(values))
            tail = self._contents[table[-1]]
            for offset in range(take):
                index = tail_fill + offset
                if index < len(tail):
                    tail[index] = values[offset]
                else:
                    tail.append(values[offset])
            position = take
        while position < len(values):
            block = self._allocate()
            chunk = values[position:position + self.block_tokens]
            self._contents[block] = list(chunk)
            table.append(block)
            position += len(chunk)
        self._lengths[sequence_id] = length + len(values)

    def free(self, sequence_id: str) -> None:
        table = self._table(sequence_id)
        del self._tables[sequence_id]
        del self._lengths[sequence_id]
        for block in table:
            self._release(block)

    def tokens(self, sequence_id: str) -> tuple[int, ...]:
        table = self._table(sequence_id)
        values: list[int] = []
        for block in table:
            values.extend(self._contents[block])
        return tuple(values[:self._lengths[sequence_id]])

    def block_table(self, sequence_id: str) -> tuple[int, ...]:
        return tuple(self._table(sequence_id))

    def sequence_length(self, sequence_id: str) -> int:
        self._table(sequence_id)
        return self._lengths[sequence_id]

    def refcount(self, block_id: int) -> int:
        _check_int("block_id", block_id)
        if block_id >= self.total_blocks:
            raise ValueError(f"block_id {block_id} out of range")
        return self._refcounts.get(block_id, 0)

    def audit(self) -> tuple[str, ...]:
        """Re-derive reference counts from the live tables."""
        violations = []
        derived: dict[int, int] = {}
        for sequence_id, table in sorted(self._tables.items()):
            if len(set(table)) != len(table):
                violations.append(
                    f"sequence {sequence_id!r} references a block "
                    "more than once")
            expected = self.blocks_for_tokens(self._lengths[sequence_id])
            if len(table) != expected:
                violations.append(
                    f"sequence {sequence_id!r} table has "
                    f"{len(table)} blocks for "
                    f"{self._lengths[sequence_id]} tokens, "
                    f"expected {expected}")
            for block in table:
                derived[block] = derived.get(block, 0) + 1
        for block in sorted(set(derived) | set(self._refcounts)):
            if derived.get(block, 0) != self._refcounts.get(block, 0):
                violations.append(
                    f"block {block} refcount "
                    f"{self._refcounts.get(block, 0)} does not match "
                    f"{derived.get(block, 0)} table references")
        free_set = set(self._free)
        if len(free_set) != len(self._free):
            violations.append("free pool lists a block more than once")
        for block in sorted(free_set & set(derived)):
            violations.append(
                f"block {block} is both free and referenced")
        for block in sorted(set(self._contents) - set(derived)):
            violations.append(
                f"block {block} is allocated but unreferenced")
        if self.used_blocks + self.free_blocks != self.total_blocks:
            violations.append(
                f"used {self.used_blocks} plus free "
                f"{self.free_blocks} is not total "
                f"{self.total_blocks}")
        return tuple(violations)

    def leaked_blocks(self) -> int:
        referenced = set()
        for table in self._tables.values():
            referenced.update(table)
        return len(set(self._contents) - referenced)

    def _table(self, sequence_id: str) -> list[int]:
        _check_name("sequence_id", sequence_id)
        try:
            return self._tables[sequence_id]
        except KeyError:
            raise ValueError(
                f"unknown sequence {sequence_id!r}") from None

    def _require(self, needed: int, action: str) -> None:
        if needed > len(self._free):
            self._failed_allocations += 1
            raise BlockAllocationError(
                f"{action} needs {needed} blocks, "
                f"{len(self._free)} free of {self.total_blocks}")

    def _allocate(self) -> int:
        block = heapq.heappop(self._free)
        self._contents[block] = []
        self._refcounts[block] = 1
        self._allocations += 1
        return block

    def _release(self, block: int) -> None:
        self._refcounts[block] -= 1
        if self._refcounts[block] == 0:
            del self._refcounts[block]
            del self._contents[block]
            heapq.heappush(self._free, block)
            self._blocks_freed += 1


@dataclass(frozen=True)
class BlockOperation:
    """One step in a replayed fork workload.

    ``kind`` is create, fork, append, or free. Fork reads
    ``source_id`` and creates ``sequence_id``. Tokens are
    token ids for create and append, empty otherwise.
    """

    kind: str
    sequence_id: str
    source_id: str | None = None
    tokens: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in _KINDS:
            raise ValueError(
                f"kind must be one of {_KINDS}, got {self.kind!r}")
        _check_name("sequence_id", self.sequence_id)
        object.__setattr__(self, "tokens", _check_tokens(self.tokens))
        if self.kind == "fork":
            _check_name("source_id", self.source_id)
            if self.tokens:
                raise ValueError("fork takes no tokens")
        elif self.source_id is not None:
            raise ValueError(f"{self.kind} takes no source_id")
        if self.kind == "free" and self.tokens:
            raise ValueError("free takes no tokens")
        if self.kind == "append" and not self.tokens:
            raise ValueError("append needs at least one token")


@dataclass(frozen=True)
class PagedBlockPlan:
    mode: str
    operations: int
    succeeded: int
    allocation_failures: int
    allocation_failure_fraction: float
    corrupted_sequences: int
    corruption_events: int
    copies: int
    tokens_copied: int
    peak_used_blocks: int
    peak_block_fraction: float
    final_used_blocks: int
    final_shared_blocks: int
    leaked_blocks: int
    audit_violations: tuple[str, ...]
    mean_tail_waste_tokens: float

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "operations": self.operations,
            "succeeded": self.succeeded,
            "allocation_failures": self.allocation_failures,
            "allocation_failure_fraction":
                self.allocation_failure_fraction,
            "corrupted_sequences": self.corrupted_sequences,
            "corruption_events": self.corruption_events,
            "copies": self.copies,
            "tokens_copied": self.tokens_copied,
            "peak_used_blocks": self.peak_used_blocks,
            "peak_block_fraction": self.peak_block_fraction,
            "final_used_blocks": self.final_used_blocks,
            "final_shared_blocks": self.final_shared_blocks,
            "leaked_blocks": self.leaked_blocks,
            "audit_violations": list(self.audit_violations),
            "mean_tail_waste_tokens": self.mean_tail_waste_tokens,
        }


@dataclass(frozen=True)
class PagedBlockReport:
    passed: bool
    violations: tuple[str, ...]

    def to_dict(self) -> dict:
        return {"passed": self.passed,
                "violations": list(self.violations)}


@dataclass(frozen=True)
class PagedBlockContract:
    """Caller bounds a fork mode must meet to ship."""

    max_corrupted_sequences: int | None = None
    max_leaked_blocks: int | None = None
    max_tokens_copied: int | None = None
    max_allocation_failure_fraction: float | None = None
    max_peak_block_fraction: float | None = None

    def __post_init__(self) -> None:
        bounds = (self.max_corrupted_sequences,
                  self.max_leaked_blocks,
                  self.max_tokens_copied,
                  self.max_allocation_failure_fraction,
                  self.max_peak_block_fraction)
        if all(bound is None for bound in bounds):
            raise ValueError(
                "contract needs at least one bound; a gate that "
                "cannot fail is decoration")
        for name in ("max_corrupted_sequences", "max_leaked_blocks",
                     "max_tokens_copied"):
            value = getattr(self, name)
            if value is not None:
                _check_int(name, value)
        for name in ("max_allocation_failure_fraction",
                     "max_peak_block_fraction"):
            value = getattr(self, name)
            if value is not None:
                _check_number(name, value)
                if value > 1.0:
                    raise ValueError(f"{name} must be at most 1")

    def check(self, plan: PagedBlockPlan) -> PagedBlockReport:
        violations = []
        pairs = (
            ("corrupted_sequences", plan.corrupted_sequences,
             self.max_corrupted_sequences),
            ("leaked_blocks", plan.leaked_blocks,
             self.max_leaked_blocks),
            ("tokens_copied", plan.tokens_copied,
             self.max_tokens_copied),
        )
        for name, value, bound in pairs:
            if bound is not None and value > bound:
                violations.append(f"{name} {value} exceeds {bound}")
        if (self.max_allocation_failure_fraction is not None
                and plan.allocation_failure_fraction
                > self.max_allocation_failure_fraction):
            violations.append(
                "allocation_failure_fraction "
                f"{plan.allocation_failure_fraction:.3f} exceeds "
                f"{self.max_allocation_failure_fraction:.3f}")
        if (self.max_peak_block_fraction is not None
                and plan.peak_block_fraction
                > self.max_peak_block_fraction):
            violations.append(
                f"peak_block_fraction {plan.peak_block_fraction:.3f} "
                f"exceeds {self.max_peak_block_fraction:.3f}")
        if plan.audit_violations:
            violations.append(
                f"audit_violations {len(plan.audit_violations)} "
                "present, first: " + plan.audit_violations[0])
        return PagedBlockReport(passed=not violations,
                                violations=tuple(violations))


@dataclass(frozen=True)
class PagedModeChoice:
    mode: str | None
    plans: dict = field(default_factory=dict)
    reports: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "plans": {k: v.to_dict() for k, v in self.plans.items()},
            "reports": {k: v.to_dict()
                        for k, v in self.reports.items()},
        }


class PagedBlockPlanner:
    """Replay one operation list under each fork mode."""

    def __init__(self, *, total_blocks: int,
                 block_tokens: int = 16) -> None:
        _check_int("total_blocks", total_blocks, positive=True)
        _check_int("block_tokens", block_tokens, positive=True)
        self.total_blocks = total_blocks
        self.block_tokens = block_tokens

    def plan(self, operations, *, mode: str = "copy_on_write"
             ) -> PagedBlockPlan:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        operations = self._validate(operations)
        manager = PagedBlockManager(
            total_blocks=self.total_blocks,
            block_tokens=self.block_tokens, mode=mode)
        expected: dict[str, list[int]] = {}
        corrupted: set[str] = set()
        corruption_events = 0
        succeeded = 0
        failures = 0
        peak = 0
        for operation in operations:
            missing = (
                (operation.kind == "fork"
                 and operation.source_id not in expected)
                or (operation.kind in ("append", "free")
                    and operation.sequence_id not in expected))
            if missing:
                # The create or fork that would have made this
                # sequence live already failed on allocation, so
                # the dependent step is lost work too. It counts
                # as an allocation failure and changes nothing.
                failures += 1
            else:
                try:
                    self._apply(manager, expected, operation)
                except BlockAllocationError:
                    failures += 1
                else:
                    succeeded += 1
            peak = max(peak, manager.used_blocks)
            for sequence_id, want in expected.items():
                if manager.tokens(sequence_id) != tuple(want):
                    corrupted.add(sequence_id)
                    corruption_events += 1
        stats = manager.stats()
        tail_waste = [
            len(manager.block_table(sequence_id)) * self.block_tokens
            - manager.sequence_length(sequence_id)
            for sequence_id in manager.live_sequences]
        return PagedBlockPlan(
            mode=mode,
            operations=len(operations),
            succeeded=succeeded,
            allocation_failures=failures,
            allocation_failure_fraction=(
                failures / len(operations) if operations else 0.0),
            corrupted_sequences=len(corrupted),
            corruption_events=corruption_events,
            copies=stats.copies,
            tokens_copied=stats.tokens_copied,
            peak_used_blocks=peak,
            peak_block_fraction=peak / self.total_blocks,
            final_used_blocks=stats.used_blocks,
            final_shared_blocks=stats.shared_blocks,
            leaked_blocks=manager.leaked_blocks(),
            audit_violations=manager.audit(),
            mean_tail_waste_tokens=(
                sum(tail_waste) / len(tail_waste) if tail_waste else 0.0),
        )

    def choose_mode(self, operations, modes=MODES, *,
                    contract: PagedBlockContract | None = None
                    ) -> PagedModeChoice:
        modes = tuple(modes)
        if not modes:
            raise ValueError("choose_mode needs a candidate")
        if len(set(modes)) != len(modes):
            raise ValueError("candidate modes must be unique")
        plans = {m: self.plan(operations, mode=m) for m in modes}
        reports = {}
        if contract is not None:
            reports = {m: contract.check(plans[m]) for m in modes}
            passing = [m for m in modes if reports[m].passed]
        else:
            passing = list(modes)
        chosen = None
        for mode in passing:
            if chosen is None:
                chosen = mode
                continue
            plan, best = plans[mode], plans[chosen]
            if (plan.tokens_copied, plan.peak_used_blocks) < (
                    best.tokens_copied, best.peak_used_blocks):
                chosen = mode
        return PagedModeChoice(mode=chosen, plans=plans, reports=reports)

    @staticmethod
    def _apply(manager: PagedBlockManager, expected: dict,
               operation: BlockOperation) -> None:
        if operation.kind == "create":
            manager.create(operation.sequence_id, operation.tokens)
            expected[operation.sequence_id] = list(operation.tokens)
        elif operation.kind == "fork":
            manager.fork(operation.source_id, operation.sequence_id)
            expected[operation.sequence_id] = list(
                expected[operation.source_id])
        elif operation.kind == "append":
            manager.append(operation.sequence_id, operation.tokens)
            expected[operation.sequence_id].extend(operation.tokens)
        else:
            manager.free(operation.sequence_id)
            del expected[operation.sequence_id]

    @staticmethod
    def _validate(operations) -> list[BlockOperation]:
        operations = list(operations)
        live: set[str] = set()
        for operation in operations:
            if not isinstance(operation, BlockOperation):
                raise ValueError(
                    "operations must be BlockOperation values")
            if operation.kind in ("create", "fork"):
                if operation.sequence_id in live:
                    raise ValueError(
                        f"sequence {operation.sequence_id!r} "
                        "created twice without a free")
                if (operation.kind == "fork"
                        and operation.source_id not in live):
                    raise ValueError(
                        f"fork source {operation.source_id!r} "
                        "is not live")
                live.add(operation.sequence_id)
            else:
                if operation.sequence_id not in live:
                    raise ValueError(
                        f"{operation.kind} on sequence "
                        f"{operation.sequence_id!r} that is not live")
                if operation.kind == "free":
                    live.discard(operation.sequence_id)
        return operations
