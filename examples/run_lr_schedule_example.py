#!/usr/bin/env python3
"""Learning rate schedule example.

A 10000 step pretrain warming up over 500 steps to a
peak of 3e-4 and decaying to a floor of ten percent of
peak. Cosine and linear decay spend the same total area
under this step convention, so a contract that also
bounds time near peak is what separates them. The audit
then grades clean recorded steps, and the same records
with decay progress measured from step one instead of
the end of warmup, the classic silent shift.
"""

import math
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime.lr_schedule import (
    LrScheduleContract,
    LrSchedulePlanner,
    LrScheduleRequest,
    audit_lr_records,
)
from agent_loop_runtime.lr_schedule_eval import (
    _clean_records,
)


def make_request():
    return LrScheduleRequest(
        total_steps=10000,
        peak_lr=3e-4,
        min_lr=3e-5,
        warmup_steps=500,
        tokens_per_step=500_000,
    )


def main() -> int:
    request = make_request()
    planner = LrSchedulePlanner(request)
    contract = LrScheduleContract(
        require_final_at_min=True,
        max_area_fraction=0.60,
        target_area_fraction=0.55,
        min_fraction_above_ninety_percent=0.15)
    choice = planner.compare(contract)
    for report in choice.reports:
        plan = report.plan
        print(f"{plan.policy}: area "
              f"{plan.area_fraction_of_peak:.3f}, final "
              f"{plan.final_lr:.3g}, steps at peak "
              f"{plan.steps_at_peak}, above ninety "
              f"{plan.fraction_above_ninety_percent:.3f}, "
              f"passes {report.passes}")
    print(f"chosen: {choice.chosen}")

    records = _clean_records(request, "cosine")
    audit = audit_lr_records(request, "cosine", records)
    print(f"clean records: {audit.verdict}")
    broken = []
    for record in records:
        if record.step > request.warmup_steps:
            progress = record.step / request.total_steps
            shape = 0.5 * (1.0 + math.cos(
                math.pi * progress))
            rate = request.min_lr + (
                request.peak_lr - request.min_lr) * shape
            broken.append(replace(
                record, learning_rate=rate))
        else:
            broken.append(record)
    audit = audit_lr_records(request, "cosine", broken)
    print(f"decay measured from step one: {audit.verdict}")
    for finding in audit.findings[:3]:
        print(f"  step {finding.step} {finding.kind}: "
              f"{finding.detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
