#!/usr/bin/env python3
"""KV cache tiered offloading example.

Four blocks fill a small GPU tier, two park on CPU, one
goes to disk and comes back through a checksum verified
restore, and a second trace shows what the audit names
when a block is served off CPU and a restore presents a
stale checksum.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime.kv_offload import (
    OffloadEvent,
    TieredOffloadConfig,
    audit_offload_trace,
)


def ev(step, kind, block, **kw):
    return OffloadEvent(step=step, kind=kind, block_id=block,
                        **kw)


def main() -> int:
    config = TieredOffloadConfig(
        gpu_capacity_blocks=4,
        cpu_capacity_blocks=8,
        disk_capacity_blocks=32,
        block_bytes=1024,
        transfer_budget_bytes_per_step=2048,
    )
    events = []
    for i in range(4):
        events.append(ev(0, "admit", f"b{i}", version=1,
                         checksum=f"b{i}-v1"))
    events.append(ev(1, "serve", "b0"))
    events.append(ev(1, "serve", "b1"))
    # Park two blocks on CPU, one transfer step at a time
    # pair, inside the two block byte budget.
    events.append(ev(2, "offload_start", "b2", to_tier="cpu"))
    events.append(ev(2, "offload_start", "b3", to_tier="cpu"))
    events.append(ev(3, "offload_complete", "b2", version=1,
                     checksum="b2-v1"))
    events.append(ev(3, "offload_complete", "b3", version=1,
                     checksum="b3-v1"))
    # One block goes colder, then returns one tier at a
    # time with its recorded checksum verified on restore.
    events.append(ev(4, "offload_start", "b3", to_tier="disk"))
    events.append(ev(5, "offload_complete", "b3", version=1,
                     checksum="b3-v1"))
    events.append(ev(6, "restore_start", "b3", to_tier="cpu"))
    events.append(ev(7, "restore_complete", "b3", version=1,
                     checksum="b3-v1"))
    events.append(ev(8, "restore_start", "b3", to_tier="gpu"))
    events.append(ev(9, "restore_complete", "b3", version=1,
                     checksum="b3-v1"))
    events.append(ev(10, "serve", "b3"))
    audit = audit_offload_trace(config, events)
    print(f"clean trace: {audit.verdict}, serves "
          f"{audit.serves}, transfers completed "
          f"{audit.transfers_completed}, peak occupancy "
          f"{audit.peak_occupancy}, final occupancy "
          f"{audit.final_occupancy}")

    bad = list(events)
    bad.append(ev(11, "serve", "b2"))
    bad.append(ev(12, "restore_start", "b2", to_tier="gpu"))
    bad.append(ev(13, "restore_complete", "b2", version=1,
                  checksum="stale-copy"))
    bad.append(ev(14, "serve", "b2"))
    audit = audit_offload_trace(config, bad)
    print(f"faulty trace: {audit.verdict}")
    for finding in audit.findings:
        print(f"  step {finding.step} {finding.kind}: "
              f"{finding.detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
