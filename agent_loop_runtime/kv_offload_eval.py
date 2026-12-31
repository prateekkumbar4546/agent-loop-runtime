"""Seeded eval for KV cache tiered offloading contracts.

Each family is a stated tier shape and a synthetic trace
built to obey the contract, not a measurement from a
server: steady tiering with a few blocks parked on CPU and
disk, promotion heavy churn through a small GPU tier,
eviction pressure that empties the tiers in declared
order, and a wide disk tier behind a narrow CPU tier.
Seeded jitter varies block counts and which blocks move,
while every trace keeps capacities, one tier steps, the
per step byte budget, and checksum verified restores, so
clean traces are the false positive check.

A second seeded pass injects one named fault at a time
into a clean trace and counts how often the audit fails
with the expected finding kind. Faults are synthetic
corruptions of the record, not observations from a
running server.
"""

from __future__ import annotations

import random

from .kv_offload import (
    OffloadEvent,
    TieredOffloadConfig,
    audit_offload_trace,
)

FAMILIES = (
    "steady_tiering",
    "promotion_churn",
    "eviction_pressure",
    "wide_disk",
)
# family -> (gpu, cpu, disk) capacities in blocks
SHAPES = {
    "steady_tiering": (8, 16, 32),
    "promotion_churn": (4, 8, 16),
    "eviction_pressure": (4, 4, 4),
    "wide_disk": (6, 4, 64),
}
BLOCK_BYTES = 1024
FAULTS = (
    "clean",
    "serve_offloaded",
    "serve_mid_transfer",
    "restore_checksum_mismatch",
    "restore_version_mismatch",
    "capacity_exceeded",
    "duplicate_residency",
    "eviction_order",
    "restore_evicted",
    "transfer_budget_exceeded",
    "demotion_skip",
    "promotion_skip",
    "illegal_transition",
    "serve_unknown",
    "evict_mid_transfer",
)
EXPECTED_KIND = {
    "serve_offloaded": "serve_offloaded",
    "serve_mid_transfer": "serve_mid_transfer",
    "restore_checksum_mismatch": "restore_checksum_mismatch",
    "restore_version_mismatch": "restore_version_mismatch",
    "capacity_exceeded": "capacity_exceeded",
    "duplicate_residency": "duplicate_residency",
    "eviction_order": "eviction_order",
    "restore_evicted": "restore_evicted",
    "transfer_budget_exceeded": "transfer_budget_exceeded",
    "demotion_skip": "demotion_skip",
    "promotion_skip": "promotion_skip",
    "illegal_transition": "illegal_transition",
    "serve_unknown": "serve_unknown",
    "evict_mid_transfer": "evict_mid_transfer",
}


def _config(family: str) -> TieredOffloadConfig:
    gpu, cpu, disk = SHAPES[family]
    return TieredOffloadConfig(
        gpu_capacity_blocks=gpu,
        cpu_capacity_blocks=cpu,
        disk_capacity_blocks=disk,
        block_bytes=BLOCK_BYTES,
        transfer_budget_bytes_per_step=2 * BLOCK_BYTES,
    )


class _Trace:
    def __init__(self):
        self.events = []
        self.step = 0

    def add(self, kind, block_id, **kw):
        self.events.append(OffloadEvent(
            step=self.step, kind=kind, block_id=block_id, **kw))

    def advance(self):
        self.step += 1

    def admit(self, block_id, version=1):
        self.add("admit", block_id, version=version,
                 checksum=f"{block_id}-v{version}")

    def demote(self, block_id, to_tier, version=1):
        self.add("offload_start", block_id, to_tier=to_tier)
        self.advance()
        self.add("offload_complete", block_id,
                 version=version,
                 checksum=f"{block_id}-v{version}")
        self.advance()

    def promote(self, block_id, to_tier, version=1):
        self.add("restore_start", block_id, to_tier=to_tier)
        self.advance()
        self.add("restore_complete", block_id,
                 version=version,
                 checksum=f"{block_id}-v{version}")
        self.advance()


def _clean_trace(family: str, rng: random.Random) -> list:
    gpu, cpu, disk = SHAPES[family]
    trace = _Trace()
    count = gpu
    ids = [f"b{i}" for i in range(count)]
    rng.shuffle(ids)
    for block_id in ids:
        trace.admit(block_id)
    trace.advance()
    for block_id in ids[: max(1, count // 2)]:
        trace.add("serve", block_id)
    trace.advance()
    parked = ids[count // 2:]
    for block_id in parked:
        trace.demote(block_id, "cpu")
    deep = parked[: max(1, len(parked) // 2)]
    for block_id in deep:
        trace.demote(block_id, "disk")
    # Bring the deep blocks back one tier at a time and
    # serve them, which is the verified restore path.
    for block_id in deep:
        trace.promote(block_id, "cpu")
    for block_id in deep:
        trace.promote(block_id, "gpu")
        trace.add("serve", block_id)
        trace.advance()
    if family == "promotion_churn":
        for block_id in deep:
            trace.demote(block_id, "cpu")
            trace.promote(block_id, "gpu")
            trace.add("serve", block_id)
            trace.advance()
    if family == "eviction_pressure":
        # Empty the tiers in declared order: disk, cpu, gpu.
        still_cpu = [b for b in parked if b not in deep]
        for block_id in still_cpu:
            trace.demote(block_id, "disk")
        for block_id in still_cpu:
            trace.add("evict", block_id, tier="disk")
            trace.advance()
        for block_id in ids[: count // 2]:
            trace.demote(block_id, "cpu")
        for block_id in ids[: count // 2]:
            trace.add("evict", block_id, tier="cpu")
            trace.advance()
        for block_id in deep:
            trace.add("evict", block_id, tier="gpu")
            trace.advance()
    return trace.events


def _fault_trace(fault: str, rng: random.Random):
    """Return (config, events) for one injected fault."""
    config = TieredOffloadConfig(
        gpu_capacity_blocks=4,
        cpu_capacity_blocks=4,
        disk_capacity_blocks=4,
        block_bytes=BLOCK_BYTES,
        transfer_budget_bytes_per_step=2 * BLOCK_BYTES,
    )
    trace = _Trace()
    target = rng.choice(("b1", "b2", "b3"))
    for i in range(4):
        trace.admit(f"b{i}")
    trace.advance()
    trace.add("serve", "b0")
    trace.advance()
    if fault == "clean":
        trace.demote(target, "cpu")
        trace.promote(target, "gpu")
        trace.add("serve", target)
    elif fault == "serve_offloaded":
        trace.demote(target, "cpu")
        trace.add("serve", target)
    elif fault == "serve_mid_transfer":
        trace.add("offload_start", target, to_tier="cpu")
        trace.add("serve", target)
    elif fault == "restore_checksum_mismatch":
        trace.demote(target, "cpu")
        trace.add("restore_start", target, to_tier="gpu")
        trace.advance()
        trace.add("restore_complete", target, version=1,
                  checksum="stale-copy")
        trace.advance()
        trace.add("serve", target)
    elif fault == "restore_version_mismatch":
        trace.demote(target, "cpu")
        trace.add("restore_start", target, to_tier="gpu")
        trace.advance()
        trace.add("restore_complete", target, version=2,
                  checksum=f"{target}-v1")
    elif fault == "capacity_exceeded":
        trace.admit("b4")
    elif fault == "duplicate_residency":
        trace.add("claim", "b1", tier="cpu")
    elif fault == "eviction_order":
        trace.demote(target, "cpu")
        trace.demote(target, "disk")
        trace.add("evict", "b0", tier="gpu")
    elif fault == "restore_evicted":
        trace.demote(target, "cpu")
        trace.demote(target, "disk")
        trace.add("evict", target, tier="disk")
        trace.advance()
        trace.add("restore_start", target, to_tier="cpu")
    elif fault == "transfer_budget_exceeded":
        # Three starts in one step against a two block
        # budget. Destinations fit, the budget does not.
        for block_id in ("b1", "b2", "b3"):
            trace.add("offload_start", block_id, to_tier="cpu")
    elif fault == "demotion_skip":
        trace.add("offload_start", target, to_tier="disk")
    elif fault == "promotion_skip":
        trace.demote(target, "cpu")
        trace.demote(target, "disk")
        trace.add("restore_start", target, to_tier="gpu")
    elif fault == "illegal_transition":
        trace.add("offload_complete", target, version=1,
                  checksum=f"{target}-v1")
    elif fault == "serve_unknown":
        trace.add("serve", "never-admitted")
    elif fault == "evict_mid_transfer":
        trace.add("offload_start", target, to_tier="cpu")
        trace.advance()
        trace.add("evict", target, tier="gpu")
    else:
        raise ValueError(fault)
    return config, trace.events


def run_kv_offload_eval(seed: int = 42,
                        per_family: int = 10) -> dict:
    rng = random.Random(seed)
    families = {}
    for family in FAMILIES:
        config = _config(family)
        passed = 0
        serves = 0.0
        transfers = 0.0
        evictions = 0.0
        peak_gpu = 0.0
        for _ in range(per_family):
            events = _clean_trace(family, rng)
            audit = audit_offload_trace(config, events)
            passed += 1 if audit.verdict == "pass" else 0
            serves += audit.serves
            transfers += audit.transfers_completed
            evictions += audit.evictions
            peak_gpu += (audit.peak_occupancy["gpu"]
                         / config.gpu_capacity_blocks)
        families[family] = {
            "gpu_capacity_blocks": config.gpu_capacity_blocks,
            "cpu_capacity_blocks": config.cpu_capacity_blocks,
            "disk_capacity_blocks": config.disk_capacity_blocks,
            "clean_pass_fraction": round(passed / per_family, 4),
            "mean_serves": round(serves / per_family, 4),
            "mean_transfers_completed": round(
                transfers / per_family, 4),
            "mean_evictions": round(evictions / per_family, 4),
            "mean_peak_gpu_occupancy_fraction": round(
                peak_gpu / per_family, 4),
        }
    faults = {}
    for fault in FAULTS:
        detected = 0
        named = 0
        for _ in range(per_family):
            config, events = _fault_trace(fault, rng)
            audit = audit_offload_trace(config, events)
            if audit.verdict == "fail":
                detected += 1
            if fault == "clean":
                if audit.verdict == "pass":
                    named += 1
            elif EXPECTED_KIND[fault] in audit.kinds():
                named += 1
        faults[fault] = {
            "scenarios": per_family,
            "failed_fraction": round(detected / per_family, 4),
            "expected_kind_fraction": round(
                named / per_family, 4),
        }
    return {
        "seed": seed,
        "per_family": per_family,
        "families": families,
        "fault_injection": faults,
    }


def format_report(report: dict) -> str:
    lines = [
        "KV cache tiered offloading contracts, "
        f"seed {report['seed']}, "
        f"{report['per_family']} scenarios per family",
        "",
        "| Family | GPU blocks | CPU blocks | Disk blocks | "
        "Clean pass | Mean serves | Mean transfers | "
        "Mean evictions | Peak GPU occupancy |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for family, data in report["families"].items():
        lines.append(
            f"| {family} | {data['gpu_capacity_blocks']} | "
            f"{data['cpu_capacity_blocks']} | "
            f"{data['disk_capacity_blocks']} | "
            f"{data['clean_pass_fraction']:.4f} | "
            f"{data['mean_serves']:.4f} | "
            f"{data['mean_transfers_completed']:.4f} | "
            f"{data['mean_evictions']:.4f} | "
            f"{data['mean_peak_gpu_occupancy_fraction']:.4f} |")
    lines += [
        "",
        "Seeded fault injection, fraction of traces the "
        "audit failed and fraction naming the expected kind:",
        "",
        "| Fault | Failed fraction | Expected kind fraction |",
        "|---|---|---|",
    ]
    for fault, data in report["fault_injection"].items():
        lines.append(
            f"| {fault} | {data['failed_fraction']:.4f} | "
            f"{data['expected_kind_fraction']:.4f} |")
    return "\n".join(lines)
