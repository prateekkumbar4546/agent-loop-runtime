#!/usr/bin/env python3
"""Activation checkpointing example.

An 80 layer stack where each layer saves 400 MB for
backward and its boundary input is 50 MB. Saving
everything peaks at 72 GB including 40 GB of fixed
resident bytes. The square root segment length is 9, but
boundaries are cheap next to saved tensors, so the peak
optimal segment length is 3. A contract that caps peak
bytes and recompute fraction picks uniform segments with
selective recompute inside them. The audit then grades
clean recorded layers, and the same records with one
stochastic layer recomputed without saved random state.
"""

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime.activation_checkpoint import (
    ActivationCheckpointContract,
    ActivationCheckpointPlanner,
    ActivationCheckpointRequest,
    CheckpointLayer,
    audit_activation_checkpoint_layers,
)
from agent_loop_runtime.activation_checkpoint_eval import (
    _clean_records,
)


def make_request():
    layers = tuple(
        CheckpointLayer(
            saved_bytes=400_000_000,
            boundary_bytes=50_000_000,
            forward_flops=3e13,
            selective_drop_bytes=250_000_000,
            selective_recompute_flops=0.15 * 3e13,
            stochastic=True,
        )
        for _ in range(80))
    return ActivationCheckpointRequest(
        layers=layers,
        flops_per_second=5.0e14,
        fixed_bytes=40_000_000_000,
        checkpoint_overhead_seconds=0.002,
        recompute_overhead_seconds=0.001,
    )


def main() -> int:
    request = make_request()
    planner = ActivationCheckpointPlanner(request)
    print(f"square root segment length: "
          f"{request.sqrt_segment_layers}, peak optimal: "
          f"{planner.optimal_segment_layers()}")
    contract = ActivationCheckpointContract(
        max_peak_bytes=45_000_000_000,
        max_recompute_fraction=0.4)
    choice = planner.compare(contract)
    for report in choice.reports:
        plan = report.plan
        print(f"{plan.policy}: peak "
              f"{plan.peak_bytes / 1e9:.2f} GB, step "
              f"{plan.step_seconds:.4f}s, recompute "
              f"{plan.recompute_fraction:.3f}, memory saved "
              f"{plan.memory_saved_fraction:.3f}, "
              f"passes {report.passes}")
    print(f"chosen: {choice.chosen}")

    _, records = _clean_records(request, "uniform")
    audit = audit_activation_checkpoint_layers(
        request, "uniform", records)
    print(f"clean records: {audit.verdict}")
    broken = [
        replace(record, rng_state_saved=False)
        if record.layer == 7 else record
        for record in records]
    audit = audit_activation_checkpoint_layers(
        request, "uniform", broken)
    print(f"layer 7 recomputed without saved random "
          f"state: {audit.verdict}")
    for finding in audit.findings[:3]:
        print(f"  layer {finding.layer} {finding.kind}: "
              f"{finding.detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
