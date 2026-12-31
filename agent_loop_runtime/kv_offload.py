"""KV cache tiered offloading contracts.

A serving stack with more prefix than GPU memory moves KV
blocks down a tier ladder: GPU memory is the hot tier, CPU
memory is the warm tier, and disk is the cold tier. The
move buys capacity and creates a set of ways to be wrong
that shapes cannot catch. A block served while it is still
in flight, or after it landed on CPU, reads whatever bytes
happen to be in the GPU slot. A block restored from disk
with a stale version or a checksum that does not match the
recorded one serves attention from a prefix nobody wrote.
Two tiers both claiming one block means one of the claims
is a leak or a double free waiting to happen. Evicting from
GPU while cold blocks sit on disk throws away the hottest
copy first. And a step that starts more transfers than the
link budget allows stalls decode behind bulk copies.

This module makes those rules executable over a recorded
trace. It is an audit, not a serving engine: no model, no
GPU, no CPU copies, and no disk. The caller declares the
tier capacities in blocks, the block size in bytes, the
transfer byte budget per step, and the eviction order, then
supplies events in the order they were recorded. Event
kinds are ``admit``, ``offload_start``,
``offload_complete``, ``restore_start``,
``restore_complete``, ``serve``, ``evict``, and ``claim``,
where a claim is a tier asserting that it holds a block,
the way a residency snapshot would. Each block moves
through a residency state machine: ``resident`` on GPU,
``offloading`` while a demotion is in flight,
``offloaded`` on CPU or disk, ``restoring`` while a
promotion is in flight, and ``evicted`` once dropped.

The rules the audit enforces:

- Capacity is never exceeded in any tier. A transfer
  reserves its destination slot when it starts and frees
  the source slot when it completes, so a block in flight
  counts against both tiers. An admit or a transfer start
  that would pass a declared capacity is a finding, and
  the move does not happen in the replay.
- Promotion and demotion move one tier at a time. Demotion
  goes GPU to CPU or CPU to disk, promotion goes disk to
  CPU or CPU to GPU, and a skip such as GPU straight to
  disk is a finding. A block already in flight cannot
  start another transfer, be evicted, or be served.
- A block is served only while resident on GPU. Serving
  an offloaded, in flight, evicted, or unknown block is a
  finding of its own kind for each case.
- A restore completes only when the version and checksum
  presented with the completion match the values recorded
  at admit. A mismatch is a finding, the block stays
  offloaded in its source tier, and it cannot be served
  until a later restore completes with matching values.
  The same check applies to an offload completion that
  presents a checksum.
- Transfer starts charge the declared block size, or a
  smaller stated byte count, against the budget of their
  step. A step whose charges pass the budget is a finding,
  reported once per step.
- Eviction follows the declared tier order, coldest first
  by default. Evicting from a tier while an earlier tier
  in the order still holds blocks is a finding. The
  eviction still happens in the replay, since the trace
  says it did.
- One block, one tier. Admitting a block that already
  exists, or a claim from a tier other than the one the
  replay tracks, is a duplicate residency finding.
- An evicted block cannot be restored. Restore of an
  evicted block is refused as its own finding; the only
  way back is a fresh admit, which records a new version
  and checksum, the way recompute would.

Findings are structured, with a kind, the block, the step,
and a plain detail string, so a caller can count by kind
instead of parsing text. The verdict is ``pass``,
``fail``, or ``unknown``: fewer serves than a caller stated
minimum is thin evidence and reads ``unknown`` rather than
passing by vacuity, unless a finding already failed it.

Model limits, stated plainly:

- This grades a recorded trace, not a real serving
  engine. A trace that omits an event cannot be caught
  for it, and a clean verdict means the record obeys the
  contract, not that the server did.
- Checksum equality is declared, not computed. Versions
  and checksums are caller supplied values compared for
  equality; nothing here hashes real tensors, so a copy
  corrupted in a way its checksum does not reflect, or a
  checksum recorded after corruption, passes.
- One block size and one version per admission. Partial
  blocks, appends that grow a block in place, copy on
  write sharing between sequences, and compression in the
  cold tier are not modelled.
- The byte budget is per step accounting, not a link
  model. Latency, queueing, and the decode stall a
  transfer causes are out of scope, as are the policies
  that choose which block moves: the audit grades the
  moves a policy made, it does not pick them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

TIERS = ("gpu", "cpu", "disk")
EVENT_KINDS = (
    "admit",
    "offload_start",
    "offload_complete",
    "restore_start",
    "restore_complete",
    "serve",
    "evict",
    "claim",
)
STATES = (
    "resident",
    "offloading",
    "offloaded",
    "restoring",
    "evicted",
)
FINDING_KINDS = (
    "capacity_exceeded",
    "duplicate_residency",
    "eviction_order",
    "evict_mid_transfer",
    "illegal_transition",
    "out_of_order_step",
    "promotion_skip",
    "demotion_skip",
    "restore_checksum_mismatch",
    "restore_evicted",
    "restore_version_mismatch",
    "serve_evicted",
    "serve_mid_transfer",
    "serve_offloaded",
    "serve_unknown",
    "transfer_budget_exceeded",
    "transfer_checksum_mismatch",
    "unknown_block",
)


def _check_int(name: str, value, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


@dataclass(frozen=True)
class TieredOffloadConfig:
    gpu_capacity_blocks: int
    cpu_capacity_blocks: int = 0
    disk_capacity_blocks: int = 0
    block_bytes: int = 1
    transfer_budget_bytes_per_step: int = 1
    eviction_order: tuple = ("disk", "cpu", "gpu")

    def __post_init__(self) -> None:
        _check_int("gpu_capacity_blocks",
                   self.gpu_capacity_blocks, 1)
        _check_int("cpu_capacity_blocks",
                   self.cpu_capacity_blocks, 0)
        _check_int("disk_capacity_blocks",
                   self.disk_capacity_blocks, 0)
        _check_int("block_bytes", self.block_bytes, 1)
        _check_int("transfer_budget_bytes_per_step",
                   self.transfer_budget_bytes_per_step, 1)
        if tuple(sorted(self.eviction_order)) != tuple(
                sorted(TIERS)):
            raise ValueError(
                "eviction_order must be a permutation of "
                f"{TIERS}")

    def capacity(self, tier: str) -> int:
        return {
            "gpu": self.gpu_capacity_blocks,
            "cpu": self.cpu_capacity_blocks,
            "disk": self.disk_capacity_blocks,
        }[tier]

    @property
    def total_capacity_blocks(self) -> int:
        return (self.gpu_capacity_blocks
                + self.cpu_capacity_blocks
                + self.disk_capacity_blocks)


@dataclass(frozen=True)
class OffloadEvent:
    step: int
    kind: str
    block_id: str
    tier: str | None = None
    to_tier: str | None = None
    version: int | None = None
    checksum: str | None = None
    bytes_transferred: int | None = None

    def __post_init__(self) -> None:
        _check_int("step", self.step, 0)
        if self.kind not in EVENT_KINDS:
            raise ValueError(
                f"kind must be one of {EVENT_KINDS}")
        if not isinstance(self.block_id, str) \
                or not self.block_id:
            raise ValueError("block_id must be a non-empty string")
        for name, tier in (("tier", self.tier),
                           ("to_tier", self.to_tier)):
            if tier is not None and tier not in TIERS:
                raise ValueError(f"{name} must be one of {TIERS}")
        if self.version is not None:
            _check_int("version", self.version, 0)
        if self.bytes_transferred is not None:
            _check_int("bytes_transferred",
                       self.bytes_transferred, 0)


@dataclass(frozen=True)
class OffloadFinding:
    kind: str
    block_id: str
    step: int
    detail: str = ""


@dataclass(frozen=True)
class OffloadAudit:
    verdict: str
    findings: tuple = ()
    blocks_seen: int = 0
    serves: int = 0
    transfers_started: int = 0
    transfers_completed: int = 0
    evictions: int = 0
    peak_occupancy: dict = field(default_factory=dict)
    final_occupancy: dict = field(default_factory=dict)
    final_states: dict = field(default_factory=dict)

    def kinds(self) -> tuple:
        return tuple(f.kind for f in self.findings)

    def count(self, kind: str) -> int:
        return sum(1 for f in self.findings if f.kind == kind)


@dataclass
class _Block:
    state: str
    tier: str
    version: int | None
    checksum: str | None
    to_tier: str | None = None


def audit_offload_trace(config: TieredOffloadConfig, events,
                        min_serves: int = 1) -> OffloadAudit:
    _check_int("min_serves", min_serves, 0)
    events = list(events)
    findings: list = []
    blocks: dict = {}
    serves = 0
    transfers_started = 0
    transfers_completed = 0
    evictions = 0
    charged_by_step: dict = {}
    budget_reported: set = set()
    last_step = None
    peak = {tier: 0 for tier in TIERS}

    def occupancy() -> dict:
        occ = {tier: 0 for tier in TIERS}
        for block in blocks.values():
            if block.state == "evicted":
                continue
            occ[block.tier] += 1
            if block.to_tier is not None:
                occ[block.to_tier] += 1
        return occ

    def note_peak() -> None:
        occ = occupancy()
        for tier in TIERS:
            peak[tier] = max(peak[tier], occ[tier])

    def add(kind: str, event: OffloadEvent, detail: str) -> None:
        findings.append(OffloadFinding(
            kind=kind, block_id=event.block_id,
            step=event.step, detail=detail))

    def charge(event: OffloadEvent) -> None:
        amount = (event.bytes_transferred
                  if event.bytes_transferred is not None
                  else config.block_bytes)
        total = charged_by_step.get(event.step, 0) + amount
        charged_by_step[event.step] = total
        if (total > config.transfer_budget_bytes_per_step
                and event.step not in budget_reported):
            budget_reported.add(event.step)
            add("transfer_budget_exceeded", event,
                f"step {event.step} charged {total} bytes "
                f"against a budget of "
                f"{config.transfer_budget_bytes_per_step}")

    for event in events:
        if last_step is not None and event.step < last_step:
            add("out_of_order_step", event,
                f"step {event.step} follows step {last_step}")
        last_step = max(last_step or event.step, event.step)
        block = blocks.get(event.block_id)

        if event.kind == "admit":
            if block is not None and block.state != "evicted":
                add("duplicate_residency", event,
                    f"block already {block.state} in "
                    f"{block.tier}")
            elif event.version is None or not event.checksum:
                add("illegal_transition", event,
                    "admit needs a version and a checksum")
            elif occupancy()["gpu"] >= config.capacity("gpu"):
                add("capacity_exceeded", event,
                    f"gpu holds {occupancy()['gpu']} of "
                    f"{config.capacity('gpu')} blocks")
            else:
                blocks[event.block_id] = _Block(
                    state="resident", tier="gpu",
                    version=event.version,
                    checksum=event.checksum)

        elif event.kind in ("offload_start", "restore_start"):
            demoting = event.kind == "offload_start"
            if block is None:
                add("unknown_block", event,
                    "transfer of a block never admitted")
                continue
            if block.state == "evicted":
                if demoting:
                    add("illegal_transition", event,
                        "offload of an evicted block")
                else:
                    add("restore_evicted", event,
                        "restore of an evicted block refused")
                continue
            if block.state in ("offloading", "restoring"):
                add("illegal_transition", event,
                    f"transfer start while {block.state}")
                continue
            index = TIERS.index(block.tier)
            target_index = index + 1 if demoting else index - 1
            expected = (TIERS[target_index]
                        if 0 <= target_index < len(TIERS)
                        else None)
            stated = event.to_tier or expected
            if expected is None:
                add("illegal_transition", event,
                    f"no {'colder' if demoting else 'hotter'} "
                    f"tier from {block.tier}")
                continue
            if stated != expected:
                add("demotion_skip" if demoting
                    else "promotion_skip", event,
                    f"{block.tier} to {stated} skips a tier, "
                    f"one step is {expected}")
                continue
            if demoting and block.state not in (
                    "resident", "offloaded"):
                add("illegal_transition", event,
                    f"offload start while {block.state}")
                continue
            if not demoting and block.state != "offloaded":
                add("illegal_transition", event,
                    f"restore start while {block.state}")
                continue
            if occupancy()[expected] >= config.capacity(expected):
                add("capacity_exceeded", event,
                    f"{expected} holds "
                    f"{occupancy()[expected]} of "
                    f"{config.capacity(expected)} blocks")
                continue
            block.state = "offloading" if demoting else "restoring"
            block.to_tier = expected
            transfers_started += 1
            charge(event)

        elif event.kind in ("offload_complete",
                            "restore_complete"):
            demoting = event.kind == "offload_complete"
            wanted = "offloading" if demoting else "restoring"
            if block is None:
                add("unknown_block", event,
                    "completion for a block never admitted")
                continue
            if block.state != wanted:
                add("illegal_transition", event,
                    f"{event.kind} while {block.state}")
                continue
            if (event.version is not None
                    and event.version != block.version):
                kind = ("restore_version_mismatch"
                        if not demoting
                        else "transfer_checksum_mismatch")
                add(kind, event,
                    f"presented version {event.version} "
                    f"against recorded {block.version}")
                if not demoting:
                    block.state = "offloaded"
                    block.to_tier = None
                continue
            if (event.checksum is not None
                    and event.checksum != block.checksum):
                kind = ("restore_checksum_mismatch"
                        if not demoting
                        else "transfer_checksum_mismatch")
                add(kind, event,
                    "presented checksum does not match the "
                    "recorded checksum")
                if not demoting:
                    block.state = "offloaded"
                    block.to_tier = None
                continue
            if not demoting and (event.version is None
                                 or not event.checksum):
                add("restore_checksum_mismatch", event,
                    "restore completion presented no version "
                    "or checksum to verify")
                block.state = "offloaded"
                block.to_tier = None
                continue
            block.tier = block.to_tier
            block.to_tier = None
            block.state = ("resident" if block.tier == "gpu"
                           else "offloaded")
            transfers_completed += 1

        elif event.kind == "serve":
            if block is None:
                add("serve_unknown", event,
                    "serve of a block never admitted")
            elif block.state == "resident":
                serves += 1
            elif block.state == "offloaded":
                add("serve_offloaded", event,
                    f"served while offloaded in {block.tier}")
            elif block.state in ("offloading", "restoring"):
                add("serve_mid_transfer", event,
                    f"served while {block.state} from "
                    f"{block.tier} to {block.to_tier}")
            else:
                add("serve_evicted", event,
                    "served after eviction")

        elif event.kind == "evict":
            if block is None:
                add("unknown_block", event,
                    "evict of a block never admitted")
                continue
            if block.state == "evicted":
                add("illegal_transition", event,
                    "evict of an evicted block")
                continue
            if block.state in ("offloading", "restoring"):
                add("evict_mid_transfer", event,
                    f"evicted while {block.state}")
                continue
            stated = event.tier or block.tier
            if stated != block.tier:
                add("duplicate_residency", event,
                    f"evict claims {stated}, block is in "
                    f"{block.tier}")
                continue
            occ = occupancy()
            order = config.eviction_order
            earlier = order[:order.index(block.tier)]
            holding = [t for t in earlier if occ[t] > 0]
            if holding:
                add("eviction_order", event,
                    f"evicted from {block.tier} while "
                    f"{holding} earlier in the eviction "
                    f"order still hold blocks")
            block.state = "evicted"
            block.to_tier = None
            evictions += 1

        elif event.kind == "claim":
            if block is None:
                add("unknown_block", event,
                    "claim for a block never admitted")
            elif block.state == "evicted":
                add("duplicate_residency", event,
                    f"{event.tier} claims an evicted block")
            elif event.tier is None:
                add("illegal_transition", event,
                    "claim names no tier")
            elif event.tier != block.tier:
                add("duplicate_residency", event,
                    f"{event.tier} claims a block tracked in "
                    f"{block.tier}")
        note_peak()

    if findings:
        verdict = "fail"
    elif serves < min_serves:
        verdict = "unknown"
    else:
        verdict = "pass"
    return OffloadAudit(
        verdict=verdict,
        findings=tuple(findings),
        blocks_seen=len(blocks),
        serves=serves,
        transfers_started=transfers_started,
        transfers_completed=transfers_completed,
        evictions=evictions,
        peak_occupancy=peak,
        final_occupancy=occupancy(),
        final_states={
            block_id: (block.state, block.tier)
            for block_id, block in sorted(blocks.items())
        },
    )
