"""Seeded evaluation of KV cache admission planning.

Each scenario is a batch of synthetic sequences with prompt and
output lengths. The same batch runs twice against the same cache
capacity in tokens. The naive side is continuous batching that
admits a sequence whenever its prompt fits in the currently free
space, with no reservation for decode growth. Sequences then grow
one token per step, and when resident tokens exceed capacity the
youngest sequence is preempted: its cache state is discarded, its
generated tokens are lost, and it rejoins the front of the queue to
be recomputed later. The planned side is continuous batching with
reserve-for-decode admission, so every admitted sequence holds space
for its full output and none can be preempted.

Families:

- ``long_decode`` (benefit): prompts and outputs are comparable in
  size. Prompt-only admission overcommits by roughly the output
  length, so preemptions and recomputed tokens pile up. Reserved
  admission admits fewer at once and finishes everything with none.
- ``short_output`` (legitimate): outputs are a small fraction of
  prompts. Reservation costs almost nothing and the naive side
  rarely preempts, so both sides finish with similar step counts.
  Planning should not claim a win it did not earn.
- ``oversized_sequence`` (limit): some sequences are longer than
  the whole cache. No admission policy can run them at this
  capacity and precision. The planner names them oversized; the
  naive side admits one, grows into the wall, preempts it, and
  retries until the step cap. Completed counts stay honest on both
  sides.
- ``quantized_capacity`` (trade): the planned side may use an
  8-bit cache whose quality penalty the scenario states as 0.3
  units against a budget of 0.5, doubling token capacity. It admits
  more at once. The penalty is a scenario input, not a measurement:
  this eval shows the capacity side of the trade and says nothing
  about whether 0.3 is the right price on any real model.

The shape is a 32 layer model with 8 key-value heads of dimension
128, so one token costs 128 KiB at 16-bit precision, and the cache
budget holds 4096 tokens. Those are round numbers chosen for
readable arithmetic. Scenarios are synthetic templates with seeded
variation in request counts and lengths, decode is one token per
sequence per step with no prefill cost, batching efficiency, or
kernel time, and nothing here ran on a GPU. This measures admission
mechanics under the stated model, not a real server's throughput.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass

from .kv_capacity import (
    DeviceBudget,
    KVCachePlanner,
    KVPrecision,
    ModelShape,
    SequenceRequest,
)

_SHAPE = ModelShape(layers=32, kv_heads=8, head_dim=128)
_FP16 = KVPrecision("fp16", bytes_per_element=2.0, quality_penalty=0.0)
_INT8 = KVPrecision("int8", bytes_per_element=1.0, quality_penalty=0.3)
_CAPACITY_TOKENS = 4096
_STEP_CAP = 20000


def _planner() -> KVCachePlanner:
    bytes_per_token = _SHAPE.elements_per_token() * 2
    cache_bytes = _CAPACITY_TOKENS * bytes_per_token
    budget = DeviceBudget(
        total_bytes=cache_bytes + 8 * 1024 ** 3,
        weights_bytes=8 * 1024 ** 3,
        reserve_bytes=0,
    )
    return KVCachePlanner(_SHAPE, budget, block_tokens=16)


@dataclass
class _Scenario:
    family: str
    kind: str
    requests: list
    planned_precision: KVPrecision


def _requests(rng, count, prompt_choices, output_choices, prefix):
    return [
        SequenceRequest(
            request_id=f"{prefix}-{index}",
            prompt_tokens=rng.choice(prompt_choices),
            max_output_tokens=rng.choice(output_choices),
        )
        for index in range(count)
    ]


def _scenarios(seed: int, per_family: int) -> list[_Scenario]:
    rng = random.Random(seed)
    scenarios = []
    for _ in range(per_family):
        scenarios.append(_Scenario(
            "long_decode", "benefit",
            _requests(rng, rng.randint(10, 14), (448, 512, 576),
                      (512, 640, 768), "long"),
            _FP16,
        ))
    for _ in range(per_family):
        scenarios.append(_Scenario(
            "short_output", "legitimate",
            _requests(rng, rng.randint(10, 14), (448, 512, 576),
                      (16, 32, 48), "short"),
            _FP16,
        ))
    for _ in range(per_family):
        requests = _requests(rng, rng.randint(3, 5), (3200, 3584),
                             (1536, 2048), "huge")
        requests += _requests(rng, rng.randint(4, 6), (448, 512),
                              (128, 192), "small")
        scenarios.append(_Scenario(
            "oversized_sequence", "limit", requests, _FP16,
        ))
    for _ in range(per_family):
        scenarios.append(_Scenario(
            "quantized_capacity", "trade",
            _requests(rng, rng.randint(14, 18), (448, 512, 576),
                      (384, 512, 640), "quant"),
            _INT8,
        ))
    return scenarios


def _run_naive(requests, capacity_tokens: int) -> dict:
    """Prompt-only continuous batching with preemption."""
    waiting = list(requests)
    active: list[dict] = []
    completed = 0
    preemptions = 0
    recomputed = 0
    steps = 0

    def resident() -> int:
        return sum(item["prompt"] + item["generated"] for item in active)

    while (waiting or active) and steps < _STEP_CAP:
        while waiting and resident() + waiting[0].prompt_tokens <= capacity_tokens:
            request = waiting.pop(0)
            active.append({
                "request": request,
                "prompt": request.prompt_tokens,
                "generated": 0,
            })
        if not active:
            break
        steps += 1
        for item in active:
            item["generated"] += 1
        while resident() > capacity_tokens and active:
            victim = active.pop()  # youngest admitted
            preemptions += 1
            recomputed += victim["prompt"] + victim["generated"]
            waiting.insert(0, victim["request"])
        still_active = []
        for item in active:
            if item["generated"] >= item["request"].max_output_tokens:
                completed += 1
            else:
                still_active.append(item)
        active = still_active
    return {
        "completed": completed,
        "preemptions": preemptions,
        "recomputed_tokens": recomputed,
        "steps": steps,
        "unfinished": len(waiting) + len(active),
    }


def _run_planned(planner: KVCachePlanner, requests,
                 precision: KVPrecision) -> dict:
    """Continuous batching with a full decode reservation per sequence.

    Admission uses the planner on the waiting queue against the
    space not already reserved, so a new sequence starts as soon as
    a completion frees its reservation, and no admitted sequence
    can ever be preempted.
    """
    capacity = planner.capacity_tokens(precision)
    waiting = list(requests)
    active: list[dict] = []
    completed = 0
    steps = 0
    oversized = 0
    while waiting or active:
        reserved = sum(item["allocated"] for item in active)
        still_waiting = []
        for request in waiting:
            allocated = planner.allocated_tokens(request)
            if allocated > capacity:
                oversized += 1
                continue
            if reserved + allocated <= capacity:
                reserved += allocated
                active.append({
                    "request": request,
                    "allocated": allocated,
                    "remaining": request.max_output_tokens,
                })
            else:
                still_waiting.append(request)
        waiting = still_waiting
        if not active:
            break
        steps += 1
        still_active = []
        for item in active:
            item["remaining"] -= 1
            if item["remaining"] <= 0:
                completed += 1
            else:
                still_active.append(item)
        active = still_active
    return {
        "completed": completed,
        "preemptions": 0,
        "recomputed_tokens": 0,
        "steps": steps,
        "oversized": oversized,
        "unfinished": oversized + len(waiting) + len(active),
    }


def run_kv_capacity_eval(seed: int = 42, per_family: int = 10) -> dict:
    planner = _planner()
    capacity = planner.capacity_tokens(_FP16)
    families: dict[str, dict] = {}
    for scenario in _scenarios(seed, per_family):
        naive = _run_naive(scenario.requests, capacity)
        planned = _run_planned(planner, scenario.requests,
                               scenario.planned_precision)
        bucket = families.setdefault(scenario.family, {
            "kind": scenario.kind,
            "scenarios": 0,
            "requests": [],
            "completed_naive": [],
            "completed_planned": [],
            "preemptions_naive": [],
            "recomputed_naive": [],
            "steps_naive": [],
            "steps_planned": [],
            "unfinished_naive": [],
            "unfinished_planned": [],
        })
        bucket["scenarios"] += 1
        bucket["requests"].append(len(scenario.requests))
        bucket["completed_naive"].append(naive["completed"])
        bucket["completed_planned"].append(planned["completed"])
        bucket["preemptions_naive"].append(naive["preemptions"])
        bucket["recomputed_naive"].append(naive["recomputed_tokens"])
        bucket["steps_naive"].append(naive["steps"])
        bucket["steps_planned"].append(planned["steps"])
        bucket["unfinished_naive"].append(naive["unfinished"])
        bucket["unfinished_planned"].append(planned["unfinished"])

    report_families = {}
    for name, bucket in families.items():
        entry = {"kind": bucket["kind"], "scenarios": bucket["scenarios"]}
        for key, values in bucket.items():
            if key in ("kind", "scenarios"):
                continue
            entry[f"mean_{key}"] = statistics.fmean(values)
        report_families[name] = entry
    return {
        "seed": seed,
        "per_family": per_family,
        "capacity_tokens_fp16": capacity,
        "bytes_per_token_fp16": planner.bytes_per_token(_FP16),
        "families": report_families,
    }


def format_report(report: dict) -> str:
    lines = [
        "KV cache admission planning eval "
        f"(seed {report['seed']}, {report['per_family']} scenarios "
        f"per family, capacity {report['capacity_tokens_fp16']} tokens "
        f"at fp16, {report['bytes_per_token_fp16']:.0f} bytes per token)",
        "",
        "| Family | Kind | Requests | Completed naive | "
        "Completed planned | Preemptions naive | Recomputed naive | "
        "Steps naive | Steps planned | Unfinished naive | "
        "Unfinished planned |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, family in report["families"].items():
        lines.append(
            f"| {name} | {family['kind']} | "
            f"{family['mean_requests']:.2f} | "
            f"{family['mean_completed_naive']:.2f} | "
            f"{family['mean_completed_planned']:.2f} | "
            f"{family['mean_preemptions_naive']:.1f} | "
            f"{family['mean_recomputed_naive']:.0f} | "
            f"{family['mean_steps_naive']:.0f} | "
            f"{family['mean_steps_planned']:.0f} | "
            f"{family['mean_unfinished_naive']:.2f} | "
            f"{family['mean_unfinished_planned']:.2f} |"
        )
    return "\n".join(lines)
