#!/usr/bin/env python3
"""Gradient accumulation and loss scale example.

Three full microbatches and one short tail. Dividing by
the accumulation step count gives each tail token eight
times the weight of a full microbatch token, token
weighting keeps per token weight flat, and the fixed
nominal divisor keeps it flat while the total weight, and
with it the effective learning rate, drifts below one. A
second pass audits clean recorded steps, then the same
records with the overflow step applied anyway.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime.grad_accum import (
    DeclaredStep,
    GradAccumContract,
    GradAccumPlanner,
    GradAccumRequest,
    GradStepRecord,
    LossScalerConfig,
    Microbatch,
    audit_grad_steps,
    simulate_scaler,
)


def main() -> int:
    scaler = LossScalerConfig(
        initial_scale=1024.0, growth_interval=3,
        min_scale=1.0, max_scale=8192.0)
    request = GradAccumRequest(
        microbatches=tuple(
            Microbatch(tokens=t, samples=max(1, t // 256),
                       mean_loss=1.0 + 1024.0 / t)
            for t in (4096, 4096, 4096, 512)),
        nominal_tokens=4096, scaler=scaler,
        overflow_flags=(False, False, True, False))
    planner = GradAccumPlanner(request)
    contract = GradAccumContract(
        max_token_weight_distortion=1.25,
        max_total_weight_deviation=0.05)
    choice = planner.compare(contract)
    for report in choice.reports:
        plan = report.plan
        print(f"{plan.policy}: distortion "
              f"{plan.token_weight_distortion:.4f}, "
              f"total weight {plan.total_weight:.4f}, "
              f"loss bias {plan.loss_bias:.4f}, "
              f"passes {report.passes}")
    print(f"chosen: {choice.chosen}")

    declared = tuple(
        DeclaredStep(4, 12800, step == 2)
        for step in range(4))
    states = simulate_scaler(
        scaler, tuple(s.overflow for s in declared))
    records = [
        GradStepRecord(s.step, 4, 12800, s.overflow,
                       s.applied, s.scale_before,
                       s.scale_after, 1.0)
        for s in states]
    audit = audit_grad_steps(scaler, declared, records)
    print(f"clean records: {audit.verdict}")
    broken = list(records)
    r = broken[2]
    broken[2] = GradStepRecord(
        r.step, 4, 12800, True, True,
        r.scale_before, r.scale_after, 1.0)
    audit = audit_grad_steps(scaler, declared, broken)
    print(f"overflow step applied: {audit.verdict}")
    for finding in audit.findings[:3]:
        print(f"  step {finding.step} {finding.kind}: "
              f"{finding.detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
