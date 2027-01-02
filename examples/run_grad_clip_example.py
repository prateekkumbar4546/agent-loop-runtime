#!/usr/bin/env python3
"""Gradient clipping example.

One tensor spikes while the rest sit at a moderate norm,
and a bias tensor is excluded from clipping. A global
cap preserves the direction over the included pool but
shrinks every tensor with the spike, a per tensor cap
contains the spike in its own tensor while rotating the
direction, and the excluded tensor keeps its full norm
under every policy, so the total norm after a global cap
is not the cap. The audit then grades clean recorded
steps, and the same records with the excluded tensor
scaled anyway, the silent failure that clips parameters
the configuration said to leave alone. Declared records
only: no model, optimizer, or GPU ran.
"""

import math
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime.grad_clip import (
    GradClipContract,
    GradClipPlanner,
    GradClipRequest,
    GradTensor,
    audit_grad_clip_records,
)
from agent_loop_runtime.grad_clip_eval import _clean_record


def _uniform(name, norm, excluded=False):
    numel = 10000
    element = norm / math.sqrt(numel)
    return GradTensor(
        name=name, numel=numel, grad_norm=norm,
        max_abs=element, weight_norm=10.0,
        excluded=excluded,
        abs_histogram=((element, numel),))


def make_request():
    tensors = [_uniform("spike", 10.0)]
    tensors += [
        _uniform(f"layer-{index}", 1.5)
        for index in range(5)]
    tensors.append(_uniform("bias", 3.0, excluded=True))
    return GradClipRequest(
        tuple(tensors), max_norm=1.0, clip_value=0.05,
        agc_lambda=0.01, learning_rate=0.1)


def main() -> int:
    request = make_request()
    planner = GradClipPlanner(request)
    contract = GradClipContract(
        max_pool_norm_after=1.0,
        min_direction_cosine=0.5,
        target_total_norm_after=3.0)
    choice = planner.compare(contract)
    for report in choice.reports:
        if report.plan is None:
            print(f"{report.policy}: not runnable, "
                  f"{report.violations[0]}")
            continue
        plan = report.plan
        print(f"{report.policy}: total after "
              f"{plan.total_norm_after:.3f}, pool after "
              f"{plan.pool_norm_after:.3f}, retained "
              f"{plan.retained_fraction:.3f}, cosine "
              f"{plan.direction_cosine:.3f}, passes "
              f"{report.passes}")
    print(f"chosen: {choice.chosen}")

    record = _clean_record(request, "global_norm")
    audit = audit_grad_clip_records(request, record)
    print(f"clean records: {audit.verdict}")
    entries = list(record.tensors)
    entries[-1] = replace(
        entries[-1],
        norm_after=entries[-1].norm_after * 0.5)
    broken = replace(record, tensors=tuple(entries))
    audit = audit_grad_clip_records(request, broken)
    print(f"excluded tensor scaled: {audit.verdict}")
    for finding in audit.findings[:3]:
        print(f"  {finding.tensor} {finding.kind}: "
              f"{finding.detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
