"""Seeded eval for activation checkpointing contracts.

Each family is a stated shape, not a measurement from a
training run: a large stack that only fits under a peak
budget with checkpointing, a small stack where saving
everything already fits and recompute is pure cost, an
attention heavy stack where selective recompute drops
most saved bytes for a twentieth of the forward flops, a
heterogeneous stack where the square root segment length
misses the peak budget and the searched optimum meets
it, and a stack whose boundary tensors are nearly as
large as everything a layer saves, where checkpointing
every layer saves almost nothing. Each family carries
its own contract, and policy choice picks the passing
policy with the lowest step time.

A second seeded pass injects one named fault at a time
into clean recorded layers and counts how often the
audit fails with the expected finding kind. Faults are
synthetic corruptions of the record, not observations
from a training cluster.
"""

from __future__ import annotations

import random
from dataclasses import replace

from .activation_checkpoint import (
    ActivationCheckpointContract,
    ActivationCheckpointLayerRecord,
    ActivationCheckpointPlanner,
    ActivationCheckpointRequest,
    CheckpointLayer,
    audit_activation_checkpoint_layers,
)

FAMILIES = (
    "memory_bound_large",
    "compute_bound_small",
    "selective_attention_heavy",
    "heterogeneous_layers",
    "boundary_expensive",
)
FAULTS = (
    "clean",
    "double_recompute",
    "duplicate_layer",
    "missing_boundary",
    "missing_layer",
    "missing_recompute",
    "rng_not_saved",
    "saved_interior_activations",
    "unexpected_boundary",
    "unexpected_recompute",
    "unknown_layer",
    "wrong_recompute_flops",
    "wrong_saved_bytes",
)
EXPECTED_KIND = {name: name for name in FAULTS
                 if name != "clean"}


def _uniform_layers(count, saved, boundary, drop,
                    selective_fraction, forward=3e13):
    return tuple(
        CheckpointLayer(
            saved_bytes=saved,
            boundary_bytes=boundary,
            forward_flops=forward,
            selective_drop_bytes=drop,
            selective_recompute_flops=(
                selective_fraction * forward),
            stochastic=True,
        )
        for _ in range(count))


def _family(family, rng):
    """One jittered request and its contract."""
    scale = rng.uniform(0.95, 1.05)
    rate = 5.0e14 * rng.uniform(0.95, 1.05)

    def scaled(value):
        return int(value * scale)

    if family == "memory_bound_large":
        layers = _uniform_layers(
            80, scaled(400_000_000), scaled(50_000_000),
            scaled(250_000_000), 0.15)
        fixed = 40_000_000_000
        contract = ActivationCheckpointContract(
            max_peak_bytes=45_000_000_000,
            max_recompute_fraction=0.4)
    elif family == "compute_bound_small":
        layers = _uniform_layers(
            12, scaled(100_000_000), scaled(20_000_000),
            scaled(60_000_000), 0.15, forward=5e12)
        fixed = 10_000_000_000
        contract = ActivationCheckpointContract(
            max_peak_bytes=12_000_000_000,
            max_recompute_fraction=0.1)
    elif family == "selective_attention_heavy":
        layers = _uniform_layers(
            80, scaled(400_000_000), scaled(50_000_000),
            scaled(320_000_000), 0.05)
        fixed = 40_000_000_000
        contract = ActivationCheckpointContract(
            max_peak_bytes=48_000_000_000,
            max_recompute_fraction=0.1)
    elif family == "heterogeneous_layers":
        layers = []
        for index in range(64):
            if index % 4 == 0:
                layers.append(CheckpointLayer(
                    saved_bytes=scaled(900_000_000),
                    boundary_bytes=scaled(200_000_000),
                    forward_flops=6e13,
                    stochastic=True))
            else:
                layers.append(CheckpointLayer(
                    saved_bytes=scaled(100_000_000),
                    boundary_bytes=scaled(20_000_000),
                    forward_flops=1e13,
                    stochastic=True))
        layers = tuple(layers)
        fixed = 30_000_000_000
        contract = ActivationCheckpointContract(
            max_peak_bytes=33_500_000_000,
            max_recompute_fraction=0.4)
    else:  # boundary_expensive
        layers = _uniform_layers(
            80, scaled(400_000_000), scaled(380_000_000),
            0, 0.0)
        fixed = 40_000_000_000
        contract = ActivationCheckpointContract(
            min_memory_saved_fraction=0.5,
            max_recompute_fraction=0.4)
    request = ActivationCheckpointRequest(
        layers=layers,
        flops_per_second=rate,
        fixed_bytes=fixed,
        checkpoint_overhead_seconds=0.002,
        recompute_overhead_seconds=0.001,
    )
    return request, contract


def _clean_records(request, policy="uniform"):
    """Records a correct step under the policy would leave."""
    plan = ActivationCheckpointPlanner(request).plan(policy)
    starts = {segment.start_layer
              for segment in plan.segments}
    records = []
    for index, layer in enumerate(request.layers):
        if policy == "none":
            saved, boundary, count, flops = (
                layer.saved_bytes, False, 0, 0.0)
        elif policy == "selective":
            saved, boundary = layer.kept_bytes, False
            count = 1 if layer.selective_drop_bytes else 0
            flops = layer.selective_recompute_flops
        else:
            boundary = index in starts
            saved = layer.boundary_bytes if boundary else 0
            count, flops = 1, layer.forward_flops
        records.append(ActivationCheckpointLayerRecord(
            layer=index,
            claimed_saved_bytes=saved,
            boundary_saved=boundary,
            recompute_count=count,
            claimed_recompute_flops=flops,
            rng_state_saved=True,
        ))
    return plan, tuple(records)


def _inject(fault, request, records):
    """Return records, and the policy to audit them under."""
    records = list(records)
    policy = "uniform"
    # Layer 5 starts the second segment of five and
    # layer 7 is interior to it, under the square root
    # segment length for 24 layers.
    if fault == "duplicate_layer":
        records.append(records[7])
    elif fault == "missing_layer":
        del records[7]
    elif fault == "unknown_layer":
        records[7] = replace(
            records[7], layer=request.num_layers + 3)
    elif fault == "wrong_saved_bytes":
        records[5] = replace(
            records[5],
            claimed_saved_bytes=(
                records[5].claimed_saved_bytes + 12345))
    elif fault == "saved_interior_activations":
        records[7] = replace(
            records[7],
            claimed_saved_bytes=(
                request.layers[7].saved_bytes))
    elif fault == "missing_boundary":
        records[5] = replace(records[5], boundary_saved=False)
    elif fault == "unexpected_boundary":
        records[7] = replace(records[7], boundary_saved=True)
    elif fault == "missing_recompute":
        records[7] = replace(records[7], recompute_count=0)
    elif fault == "double_recompute":
        records[7] = replace(records[7], recompute_count=2)
    elif fault == "wrong_recompute_flops":
        records[7] = replace(
            records[7],
            claimed_recompute_flops=(
                records[7].claimed_recompute_flops + 1e12))
    elif fault == "rng_not_saved":
        records[7] = replace(
            records[7], rng_state_saved=False)
    elif fault == "unexpected_recompute":
        # Recompute claimed where the policy saves
        # everything, audited against that policy.
        _, clean = _clean_records(request, "none")
        records = list(clean)
        records[7] = replace(records[7], recompute_count=1)
        policy = "none"
    return tuple(records), policy


def run_activation_checkpoint_eval(seed=42, per_family=10):
    if per_family < 1:
        raise ValueError("per_family must be at least 1")
    rng = random.Random(seed)
    families = {}
    for family in FAMILIES:
        chosen_counts = {}
        peak_chosen = []
        peak_none = []
        step_chosen = []
        step_none = []
        recompute_chosen = []
        saved_chosen = []
        for _ in range(per_family):
            request, contract = _family(family, rng)
            planner = ActivationCheckpointPlanner(request)
            choice = planner.compare(contract)
            chosen_counts[choice.chosen] = (
                chosen_counts.get(choice.chosen, 0) + 1)
            for report in choice.reports:
                if report.plan.policy == "none":
                    peak_none.append(report.plan.peak_bytes)
                    step_none.append(
                        report.plan.step_seconds)
                if report.plan.policy == choice.chosen:
                    peak_chosen.append(
                        report.plan.peak_bytes)
                    step_chosen.append(
                        report.plan.step_seconds)
                    recompute_chosen.append(
                        report.plan.recompute_fraction)
                    saved_chosen.append(
                        report.plan.memory_saved_fraction)
        mean = lambda values: (
            sum(values) / len(values) if values else None)
        families[family] = {
            "trials": per_family,
            "chosen_counts": {
                str(key): value
                for key, value in sorted(
                    chosen_counts.items(),
                    key=lambda item: str(item[0]))},
            "mean_peak_bytes_chosen": mean(peak_chosen),
            "mean_peak_bytes_none": mean(peak_none),
            "mean_step_seconds_chosen": mean(step_chosen),
            "mean_step_seconds_none": mean(step_none),
            "mean_recompute_fraction_chosen": mean(
                recompute_chosen),
            "mean_memory_saved_fraction_chosen": mean(
                saved_chosen),
        }

    faults = {}
    for fault in FAULTS:
        detected = 0
        for _ in range(per_family):
            layers = _uniform_layers(
                24, 400_000_000, 50_000_000,
                250_000_000, 0.15)
            request = ActivationCheckpointRequest(
                layers=layers,
                flops_per_second=5.0e14 * rng.uniform(
                    0.95, 1.05),
                fixed_bytes=20_000_000_000,
            )
            _, records = _clean_records(request)
            policy = "uniform"
            if fault != "clean":
                records, policy = _inject(
                    fault, request, records)
            audit = audit_activation_checkpoint_layers(
                request, policy, records)
            if fault == "clean":
                if audit.verdict == "pass":
                    detected += 1
            elif audit.verdict == "fail" and any(
                    finding.kind == EXPECTED_KIND[fault]
                    for finding in audit.findings):
                detected += 1
        faults[fault] = {
            "trials": per_family,
            "detected": detected,
            "rate": detected / per_family,
        }
    total_trials = sum(item["trials"]
                       for item in faults.values())
    total_detected = sum(item["detected"]
                         for item in faults.values())
    return {
        "seed": seed,
        "per_family": per_family,
        "families": families,
        "faults": faults,
        "fault_trials": total_trials,
        "fault_detected": total_detected,
        "fault_rate": total_detected / total_trials,
    }


def format_report(report):
    lines = [
        "activation checkpoint eval "
        f"(seed {report['seed']}, "
        f"{report['per_family']} per family)",
    ]
    for family, item in report["families"].items():
        lines.append(
            f"{family}: chosen {item['chosen_counts']}, "
            f"peak chosen "
            f"{item['mean_peak_bytes_chosen'] / 1e9:.2f} GB "
            f"vs none "
            f"{item['mean_peak_bytes_none'] / 1e9:.2f} GB, "
            f"step chosen "
            f"{item['mean_step_seconds_chosen']:.4f}s vs "
            f"none {item['mean_step_seconds_none']:.4f}s, "
            f"recompute "
            f"{item['mean_recompute_fraction_chosen']:.3f}, "
            f"memory saved "
            f"{item['mean_memory_saved_fraction_chosen']:.3f}")
    lines.append(
        f"fault injection: {report['fault_detected']}/"
        f"{report['fault_trials']} detected "
        f"({report['fault_rate']:.3f})")
    for fault, item in report["faults"].items():
        if item["rate"] < 1.0:
            lines.append(
                f"  {fault}: {item['detected']}/"
                f"{item['trials']}")
    return "\n".join(lines)
