"""Seeded eval for gradient accumulation contracts.

Each family is a stated microbatch shape, not a
measurement from a training run: uniform token counts,
variable packed lengths, a short final microbatch, actual
tokens far below the nominal divisor, and an overflow
burst under the loss scaler. Mean loss falls as token
count rises in the variable families, so weighting bias
has a direction to measure. The contract bounds token
weight distortion, loss bias, and total weight deviation,
and policy choice picks the passing policy with the
lowest distortion.

A second seeded pass injects one named fault at a time
into clean recorded optimizer steps and counts how often
the audit fails with the expected finding kind. Faults
are synthetic corruptions of the record, not observations
from a training cluster.
"""

from __future__ import annotations

import random

from .grad_accum import (
    GRAD_ACCUM_POLICIES,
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

FAMILIES = (
    "uniform",
    "variable_length",
    "short_tail",
    "nominal_mismatch",
    "overflow_burst",
)
MICROBATCHES = 8
NOMINAL_TOKENS = 4096
STEPS = 40
SCALER = LossScalerConfig(
    initial_scale=1024.0, growth_interval=10,
    min_scale=1.0, max_scale=65536.0)
CONTRACT = GradAccumContract(
    max_token_weight_distortion=1.25,
    max_loss_bias=0.02,
    max_total_weight_deviation=0.05,
)
FAULTS = (
    "clean",
    "applied_on_overflow",
    "duplicate_step",
    "missing_step",
    "overflow_mismatch",
    "scale_out_of_bounds",
    "skipped_without_overflow",
    "unknown_step",
    "wrong_microbatch_count",
    "wrong_scale_after",
    "wrong_scale_before",
    "wrong_token_total",
    "wrong_weight_total",
)
EXPECTED_KIND = {name: name for name in FAULTS
                 if name != "clean"}


def _request(family, rng):
    microbatches = []
    for index in range(MICROBATCHES):
        if family == "uniform":
            tokens = NOMINAL_TOKENS
        elif family == "variable_length":
            tokens = rng.choice(
                (512, 1024, 2048, 4096, 8192))
        elif family == "short_tail":
            tokens = (512 if index == MICROBATCHES - 1
                      else NOMINAL_TOKENS)
        elif family == "nominal_mismatch":
            tokens = rng.choice((1024, 1536, 2048))
        else:
            tokens = rng.choice((2048, 4096, 6144))
        samples = max(1, tokens // 256)
        mean_loss = 1.5 + 2048.0 / tokens \
            + rng.uniform(-0.02, 0.02)
        microbatches.append(Microbatch(
            tokens=tokens, samples=samples,
            mean_loss=mean_loss,
            grad_norm=rng.uniform(0.5, 2.0)))
    if family == "overflow_burst":
        flags = tuple(
            8 <= step < 14 or step % 17 == 16
            for step in range(STEPS))
    else:
        flags = tuple(step % 23 == 22
                      for step in range(STEPS))
    return GradAccumRequest(
        microbatches=tuple(microbatches),
        nominal_tokens=NOMINAL_TOKENS,
        scaler=SCALER, overflow_flags=flags)


def _clean_case():
    declared = tuple(
        DeclaredStep(microbatches=8, tokens=32768,
                     overflow=step in (5, 6, 21))
        for step in range(30))
    states = simulate_scaler(
        SCALER, tuple(s.overflow for s in declared))
    records = [
        GradStepRecord(
            step=state.step, microbatches=8, tokens=32768,
            overflow=state.overflow, applied=state.applied,
            scale_before=state.scale_before,
            scale_after=state.scale_after,
            weight_total=1.0)
        for state in states]
    return declared, records


def _fault_case(fault, rng):
    declared, records = _clean_case()
    step = rng.randrange(len(records))

    def replace(record, **changes):
        values = {
            "step": record.step,
            "microbatches": record.microbatches,
            "tokens": record.tokens,
            "overflow": record.overflow,
            "applied": record.applied,
            "scale_before": record.scale_before,
            "scale_after": record.scale_after,
            "weight_total": record.weight_total,
        }
        values.update(changes)
        return GradStepRecord(**values)

    if fault == "clean":
        pass
    elif fault == "applied_on_overflow":
        records[5] = replace(records[5], applied=True)
    elif fault == "duplicate_step":
        records.append(records[step])
    elif fault == "missing_step":
        records.pop(step)
    elif fault == "overflow_mismatch":
        records[0] = replace(records[0], overflow=True)
    elif fault == "scale_out_of_bounds":
        records[step] = replace(
            records[step], scale_after=10 ** 9)
    elif fault == "skipped_without_overflow":
        records[0] = replace(records[0], applied=False)
    elif fault == "unknown_step":
        records.append(replace(records[0], step=999))
    elif fault == "wrong_microbatch_count":
        records[step] = replace(
            records[step], microbatches=7)
    elif fault == "wrong_scale_after":
        records[step] = replace(
            records[step],
            scale_after=records[step].scale_after * 2)
    elif fault == "wrong_scale_before":
        records[step] = replace(
            records[step],
            scale_before=records[step].scale_before * 2)
    elif fault == "wrong_token_total":
        records[step] = replace(records[step], tokens=1)
    elif fault == "wrong_weight_total":
        records[step] = replace(
            records[step], weight_total=0.5)
    else:
        raise ValueError(f"unknown fault {fault!r}")
    return declared, records


def run_grad_accum_eval(seed=42, per_family=10):
    if per_family < 1:
        raise ValueError("per_family must be at least 1")
    families = {}
    for family in FAMILIES:
        rng = random.Random(f"{seed}:{family}")
        rows = {policy: [] for policy
                in GRAD_ACCUM_POLICIES}
        chosen_none = 0
        chosen_counts = {policy: 0 for policy
                         in GRAD_ACCUM_POLICIES}
        for _ in range(per_family):
            choice = GradAccumPlanner(
                _request(family, rng)).compare(CONTRACT)
            if choice.chosen is None:
                chosen_none += 1
            else:
                chosen_counts[choice.chosen] += 1
            for report in choice.reports:
                rows[report.plan.policy].append(report.plan)
        entry = {
            "chosen_none": chosen_none / per_family,
            "chosen": {k: v / per_family
                       for k, v in chosen_counts.items()},
        }
        for policy, plans in rows.items():
            entry[policy] = {
                "mean_distortion": sum(
                    p.token_weight_distortion
                    for p in plans) / len(plans),
                "mean_loss_bias": sum(
                    p.loss_bias for p in plans) / len(plans),
                "mean_total_weight": sum(
                    p.total_weight for p in plans)
                / len(plans),
                "mean_skipped_fraction": sum(
                    p.skipped_fraction for p in plans)
                / len(plans),
                "mean_final_scale": sum(
                    p.final_scale for p in plans)
                / len(plans),
            }
        families[family] = entry

    faults = {}
    for fault in FAULTS:
        rng = random.Random(f"{seed}:fault:{fault}")
        failed = 0
        named = 0
        for _ in range(per_family):
            declared, records = _fault_case(fault, rng)
            audit = audit_grad_steps(
                SCALER, declared, records)
            if audit.verdict == "fail":
                failed += 1
            if fault != "clean" and EXPECTED_KIND[fault] \
                    in audit.kinds():
                named += 1
        faults[fault] = {
            "failed": failed / per_family,
            "named_expected": (
                named / per_family if fault != "clean"
                else 0.0),
        }
    return {"seed": seed, "per_family": per_family,
            "families": families, "faults": faults}


def format_report(report):
    lines = [
        "Gradient accumulation and loss scale contract "
        f"eval (seed {report['seed']}, "
        f"{report['per_family']} scenarios per family)",
        "",
        "| Family | Distortion equal | Distortion token "
        "| Loss bias equal | Total weight nominal "
        "| Skipped | Final scale | Chosen token "
        "| Chosen none |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for family in FAMILIES:
        e = report["families"][family]
        eq = e["equal_microbatch"]
        tok = e["token_weighted"]
        nom = e["nominal_token"]
        lines.append(
            f"| {family} "
            f"| {eq['mean_distortion']:.4f} "
            f"| {tok['mean_distortion']:.4f} "
            f"| {eq['mean_loss_bias']:.4f} "
            f"| {nom['mean_total_weight']:.4f} "
            f"| {tok['mean_skipped_fraction']:.4f} "
            f"| {tok['mean_final_scale']:.1f} "
            f"| {e['chosen']['token_weighted']:.4f} "
            f"| {e['chosen_none']:.4f} |")
    lines += ["", "Seeded fault injection "
              "(fraction failed / fraction naming expected "
              "kind):"]
    for fault in FAULTS:
        f = report["faults"][fault]
        lines.append(
            f"  {fault}: {f['failed']:.4f} / "
            f"{f['named_expected']:.4f}")
    return "\n".join(lines)
