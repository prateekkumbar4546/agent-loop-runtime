#!/usr/bin/env python3
"""KV cache capacity planning, end to end.

A 32 layer model with 8 key-value heads on a 24 GiB device. The
example sizes the cache at three precisions, then asks which
precision admits the most of a small batch inside a stated quality
budget. The penalties are placeholders for numbers measured on a
real eval suite; the planner does the arithmetic, not the measuring.
Nothing here touches a GPU.

Usage: python3 examples/run_kv_capacity_example.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime import (
    DeviceBudget,
    KVCachePlanner,
    KVPrecision,
    ModelShape,
    SequenceRequest,
)


def main() -> int:
    planner = KVCachePlanner(
        shape=ModelShape(layers=32, kv_heads=8, head_dim=128),
        budget=DeviceBudget.from_gib(24, weights_gib=16, reserve_gib=2),
        block_tokens=16,
    )
    precisions = [
        KVPrecision("fp16", bytes_per_element=2.0, quality_penalty=0.0),
        KVPrecision("int8", bytes_per_element=1.0, quality_penalty=0.3),
        KVPrecision("int4", bytes_per_element=0.5, quality_penalty=1.2,
                    overhead_fraction=0.05),
    ]
    for precision in precisions:
        print(
            f"{precision.name}: "
            f"{planner.bytes_per_token(precision):.0f} bytes/token, "
            f"capacity {planner.capacity_tokens(precision)} tokens, "
            f"max concurrent 4k sequences "
            f"{planner.max_concurrent(precision, 4096)}"
        )
    requests = [
        SequenceRequest(
            request_id=f"req-{index}",
            prompt_tokens=1024,
            max_output_tokens=1024,
            expected_output_tokens=256,
        )
        for index in range(40)
    ]
    for budget in (0.0, 0.5, 2.0):
        plan = planner.choose_precision(
            requests, precisions, max_quality_penalty=budget)
        print(
            f"quality budget {budget}: chose {plan.precision}, "
            f"admitted {len(plan.admitted)} of {len(requests)}, "
            f"deferred {len(plan.deferred)}, "
            f"utilisation {plan.utilisation:.2f}, "
            f"unused reservation {plan.unused_reservation_tokens} tokens"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
