"""Seeded eval for learning rate schedule contracts.

Each family is a stated shape, not a measurement from a
training run: a long pretrain that wants a cosine decay
spending a fifth of its steps near peak, a short fine
tune that wants a linear decay to zero without lingering
near peak, a continual pretrain that wants a wsd plateau
a later decay can branch from, a transformer style run
whose inverse square root decay is still well above zero
at the end, a fine tune that wants the low area of an
exponential decay to its floor, and a short run that
deliberately never anneals. Each family carries its own
contract, and policy choice picks the passing policy
closest to the contract area target where one is set.

A second seeded pass injects one named fault at a time
into clean recorded steps and counts how often the audit
fails with the expected finding kind. Faults are
synthetic corruptions of the record, not observations
from a training cluster.
"""

from __future__ import annotations

import math
import random
from dataclasses import replace

from .lr_schedule import (
    LrScheduleContract,
    LrSchedulePlanner,
    LrScheduleRequest,
    LrStepRecord,
    audit_lr_records,
    lr_at,
    phase_at,
)

FAMILIES = (
    "long_pretrain_cosine",
    "short_finetune_linear",
    "wsd_continual_pretrain",
    "inverse_sqrt_transformer",
    "exponential_decay_finetune",
    "constant_no_anneal",
)
FAULTS = (
    "clean",
    "decay_without_warmup_offset",
    "duplicate_step",
    "final_not_at_min",
    "lr_above_peak",
    "lr_below_min",
    "missing_step",
    "off_by_one_step",
    "phase_mismatch",
    "stable_phase_drift",
    "tokens_mismatch",
    "unknown_step",
    "warmup_peak_early",
    "wrong_lr",
    "zero_floor_instead_of_min",
)
EXPECTED_KIND = {name: name for name in FAULTS
                 if name != "clean"}


def _family(family, rng):
    """One jittered request and its contract."""
    peak_scale = rng.uniform(0.95, 1.05)
    warmup_scale = rng.uniform(0.95, 1.05)

    def warmup(steps):
        return max(1, round(steps * warmup_scale))

    if family == "long_pretrain_cosine":
        peak = 3e-4 * peak_scale
        request = LrScheduleRequest(
            total_steps=10000, peak_lr=peak,
            min_lr=0.1 * peak, warmup_steps=warmup(500),
            tokens_per_step=500_000)
        contract = LrScheduleContract(
            require_final_at_min=True,
            max_area_fraction=0.60,
            target_area_fraction=0.55,
            min_fraction_above_ninety_percent=0.15)
    elif family == "short_finetune_linear":
        peak = 2e-5 * peak_scale
        request = LrScheduleRequest(
            total_steps=2000, peak_lr=peak, min_lr=0.0,
            warmup_steps=warmup(100),
            tokens_per_step=64_000)
        contract = LrScheduleContract(
            require_final_at_min=True,
            max_area_fraction=0.55,
            max_fraction_above_ninety_percent=0.15)
    elif family == "wsd_continual_pretrain":
        peak = 3e-4 * peak_scale
        request = LrScheduleRequest(
            total_steps=10000, peak_lr=peak,
            min_lr=0.05 * peak, warmup_steps=warmup(500),
            decay_fraction=0.2, tokens_per_step=500_000)
        contract = LrScheduleContract(
            require_final_at_min=True,
            min_steps_at_peak=4000,
            max_area_fraction=0.95,
            target_area_fraction=0.85)
    elif family == "inverse_sqrt_transformer":
        peak = 1e-3 * peak_scale
        request = LrScheduleRequest(
            total_steps=10000, peak_lr=peak, min_lr=0.0,
            warmup_steps=warmup(500),
            tokens_per_step=128_000)
        contract = LrScheduleContract(
            min_final_lr=0.15 * peak,
            max_final_lr=0.30 * peak,
            max_area_fraction=0.45)
    elif family == "exponential_decay_finetune":
        peak = 1e-4 * peak_scale
        request = LrScheduleRequest(
            total_steps=5000, peak_lr=peak,
            min_lr=0.1 * peak, warmup_steps=warmup(250),
            tokens_per_step=32_000)
        contract = LrScheduleContract(
            require_final_at_min=True,
            max_area_fraction=0.45,
            target_area_fraction=0.40)
    else:  # constant_no_anneal
        peak = 1e-5 * peak_scale
        request = LrScheduleRequest(
            total_steps=1000, peak_lr=peak,
            min_lr=0.1 * peak, warmup_steps=warmup(50),
            tokens_per_step=16_000)
        contract = LrScheduleContract(
            min_final_lr=0.9 * peak,
            min_area_fraction=0.90)
    return request, contract


def _clean_records(request, policy="cosine"):
    """Records a correct run under the policy would leave."""
    records = []
    for step in range(1, request.total_steps + 1):
        tokens = None
        if request.tokens_per_step is not None:
            tokens = step * request.tokens_per_step
        records.append(LrStepRecord(
            step=step,
            learning_rate=lr_at(request, policy, step),
            phase=phase_at(request, policy, step),
            tokens_seen=tokens,
        ))
    return tuple(records)


def _fault_request(rng):
    peak = 3e-4 * rng.uniform(0.95, 1.05)
    return LrScheduleRequest(
        total_steps=2000, peak_lr=peak, min_lr=0.1 * peak,
        warmup_steps=100, decay_fraction=0.2,
        tokens_per_step=500_000)


def _inject(fault, request, records):
    """Return records, and the policy to audit them under."""
    records = list(records)
    policy = "cosine"
    # Step 1000 sits mid decay, step 1800 near the floor,
    # and step 10 is early warmup.
    if fault == "duplicate_step":
        records.append(records[499])
    elif fault == "missing_step":
        del records[499]
    elif fault == "unknown_step":
        records.append(LrStepRecord(
            step=request.total_steps + 1,
            learning_rate=request.min_lr))
    elif fault == "wrong_lr":
        records[999] = replace(
            records[999],
            learning_rate=records[999].learning_rate * 1.5)
    elif fault == "off_by_one_step":
        records[999] = replace(
            records[999],
            learning_rate=lr_at(request, policy, 999))
    elif fault == "decay_without_warmup_offset":
        progress = 1000 / request.total_steps
        shape = 0.5 * (1.0 + math.cos(math.pi * progress))
        rate = request.min_lr + (
            request.peak_lr - request.min_lr) * shape
        records[999] = replace(
            records[999], learning_rate=rate)
    elif fault == "zero_floor_instead_of_min":
        progress = (1800 - request.warmup_steps) / (
            request.post_warmup_steps)
        shape = 0.5 * (1.0 + math.cos(math.pi * progress))
        records[1799] = replace(
            records[1799],
            learning_rate=request.peak_lr * shape)
    elif fault == "lr_above_peak":
        records[999] = replace(
            records[999],
            learning_rate=1.2 * request.peak_lr)
    elif fault == "lr_below_min":
        records[999] = replace(
            records[999],
            learning_rate=0.5 * request.min_lr)
    elif fault == "warmup_peak_early":
        records[9] = replace(
            records[9], learning_rate=request.peak_lr)
    elif fault == "phase_mismatch":
        records[999] = replace(records[999], phase="stable")
    elif fault == "tokens_mismatch":
        records[999] = replace(
            records[999],
            tokens_seen=(
                records[999].tokens_seen
                + request.tokens_per_step))
    elif fault == "final_not_at_min":
        records[-1] = replace(
            records[-1],
            learning_rate=request.min_lr + 0.05 * (
                request.peak_lr - request.min_lr))
    elif fault == "stable_phase_drift":
        records = list(_clean_records(request, "wsd"))
        records[999] = replace(
            records[999],
            learning_rate=0.9 * request.peak_lr)
        policy = "wsd"
    return tuple(records), policy


def run_lr_schedule_eval(seed=42, per_family=10):
    if per_family < 1:
        raise ValueError("per_family must be at least 1")
    rng = random.Random(seed)
    families = {}
    for family in FAMILIES:
        chosen_counts = {}
        area_chosen = []
        final_ratio_chosen = []
        steps_at_peak_chosen = []
        above_ninety_chosen = []
        for _ in range(per_family):
            request, contract = _family(family, rng)
            planner = LrSchedulePlanner(request)
            choice = planner.compare(contract)
            chosen_counts[choice.chosen] = (
                chosen_counts.get(choice.chosen, 0) + 1)
            for report in choice.reports:
                if report.plan.policy == choice.chosen:
                    area_chosen.append(
                        report.plan.area_fraction_of_peak)
                    final_ratio_chosen.append(
                        report.plan.final_lr
                        / request.peak_lr)
                    steps_at_peak_chosen.append(
                        report.plan.steps_at_peak)
                    above_ninety_chosen.append(
                        report.plan
                        .fraction_above_ninety_percent)
        mean = lambda values: (
            sum(values) / len(values) if values else None)
        families[family] = {
            "trials": per_family,
            "chosen_counts": {
                str(key): value
                for key, value in sorted(
                    chosen_counts.items(),
                    key=lambda item: str(item[0]))},
            "mean_area_fraction_chosen": mean(area_chosen),
            "mean_final_ratio_chosen": mean(
                final_ratio_chosen),
            "mean_steps_at_peak_chosen": mean(
                steps_at_peak_chosen),
            "mean_fraction_above_ninety_chosen": mean(
                above_ninety_chosen),
        }

    faults = {}
    for fault in FAULTS:
        detected = 0
        for _ in range(per_family):
            request = _fault_request(rng)
            records = _clean_records(request)
            policy = "cosine"
            if fault != "clean":
                records, policy = _inject(
                    fault, request, records)
            audit = audit_lr_records(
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
        "learning rate schedule eval "
        f"(seed {report['seed']}, "
        f"{report['per_family']} per family)",
    ]
    for family, item in report["families"].items():
        lines.append(
            f"{family}: chosen {item['chosen_counts']}, "
            f"area {item['mean_area_fraction_chosen']:.3f}, "
            f"final ratio "
            f"{item['mean_final_ratio_chosen']:.3f}, "
            f"steps at peak "
            f"{item['mean_steps_at_peak_chosen']:.0f}, "
            f"above ninety "
            f"{item['mean_fraction_above_ninety_chosen']:.3f}")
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
