"""Seeded eval for gradient clipping contracts.

Each family is a stated shape, not a measurement from a
training run: a step already inspected closely enough
that the contract demands almost all of it survive, a
spike under a contract that bounds the pool norm and
requires the direction to be preserved, many moderate
tensors where a per tensor cap retains far more than a
global cap at the same threshold, outlier elements that
dominate the largest element but not the norm, small
weights that only an adaptive cap protects at a bounded
update to weight ratio, and excluded bias and norm
tensors whose large gradients sit outside the pool a
global cap governs. Each family carries its own
contract, and policy choice picks the passing policy
closest to the contract target where one is set.

A second seeded pass injects one named fault at a time
into clean recorded clipping steps and counts how often
the audit fails with the expected finding kind. A third
pass runs clean near misses that sit next to a fault
without crossing it: a pool exactly at the cap, a zero
gradient tensor, an excluded tensor far above the cap
left unscaled, a norm after left unrecorded that must
read unknown rather than fail, a largest element
exactly at the clamp, and coefficients left unrecorded
where the norms still grade the step. Faults and near
misses are synthetic records, not observations from a
training cluster. No model, optimizer, or GPU ran.
"""

from __future__ import annotations

import math
import random
from dataclasses import replace

from .grad_clip import (
    GradClipContract,
    GradClipPlanner,
    GradClipRequest,
    GradClipStepRecord,
    GradClipTensorRecord,
    GradTensor,
    audit_grad_clip_records,
)

FAMILIES = (
    "trusted_step_no_clip",
    "global_direction_preserved",
    "per_tensor_spike_isolation",
    "value_outlier_clamp",
    "adaptive_update_ratio",
    "excluded_pool_cap",
)
FAULTS = (
    "clean",
    "clipped_flag_mismatch",
    "coefficient_mismatch",
    "cosine_mismatch",
    "duplicate_tensor",
    "excluded_tensor_clipped",
    "max_abs_above_clamp",
    "max_abs_mismatch",
    "missing_tensor",
    "norm_above_cap",
    "norm_after_mismatch",
    "norm_before_mismatch",
    "scaled_up",
    "total_mismatch",
    "unknown_tensor",
)
EXPECTED_KIND = {name: name for name in FAULTS
                 if name != "clean"}
NEAR_MISSES = (
    "pool_exactly_at_cap",
    "zero_gradient_tensor",
    "excluded_above_cap_unscaled",
    "unrecorded_norm_after_unknown",
    "max_abs_exactly_at_clamp",
    "coefficients_unrecorded",
)


def _tensor(name, histogram, weight_norm=10.0,
            excluded=False):
    numel = sum(count for _, count in histogram)
    norm = math.sqrt(sum(
        count * value * value
        for value, count in histogram))
    return GradTensor(
        name=name,
        numel=numel,
        grad_norm=norm,
        max_abs=max(value for value, _ in histogram),
        weight_norm=weight_norm,
        excluded=excluded,
        abs_histogram=tuple(histogram),
    )


def _uniform(name, norm, numel=10000, weight_norm=10.0,
             excluded=False):
    element = norm / math.sqrt(numel)
    return _tensor(
        name, [(element, numel)], weight_norm, excluded)


def _family(family, rng):
    """One jittered request and its contract."""
    jitter = lambda base: base * rng.uniform(0.9, 1.1)
    if family == "trusted_step_no_clip":
        tensors = tuple(
            _uniform(f"layer-{i}", jitter(0.5))
            for i in range(12))
        request = GradClipRequest(
            tensors, max_norm=1.0, clip_value=0.001,
            agc_lambda=0.001)
        contract = GradClipContract(
            min_retained_fraction=0.99,
            max_total_norm_after=10.0)
    elif family == "global_direction_preserved":
        tensors = [_uniform("spike", jitter(20.0))]
        tensors += [
            _uniform(f"layer-{i}", jitter(1.0))
            for i in range(8)]
        request = GradClipRequest(
            tuple(tensors), max_norm=1.0, clip_value=0.01,
            agc_lambda=0.01)
        contract = GradClipContract(
            max_pool_norm_after=1.0,
            require_direction_preserved=True)
    elif family == "per_tensor_spike_isolation":
        tensors = tuple(
            _uniform(f"layer-{i}", jitter(2.0))
            for i in range(20))
        request = GradClipRequest(
            tensors, max_norm=1.0, clip_value=0.015,
            agc_lambda=1.0)
        contract = GradClipContract(
            max_tensor_norm_after=1.0,
            min_retained_fraction=0.4)
    elif family == "value_outlier_clamp":
        tensors = tuple(
            _tensor(
                f"layer-{i}",
                [(jitter(2.0), 1), (0.02, 10000)])
            for i in range(6))
        request = GradClipRequest(
            tensors, max_norm=1.0, clip_value=0.1,
            agc_lambda=0.001)
        contract = GradClipContract(
            max_abs_after=0.1,
            min_retained_fraction=0.6)
    elif family == "adaptive_update_ratio":
        tensors = [
            _uniform("small-weight", jitter(1.0),
                     weight_norm=0.1),
            _uniform("large-weight", jitter(5.0),
                     weight_norm=100.0),
        ]
        tensors += [
            _uniform(f"layer-{i}", jitter(2.0),
                     weight_norm=20.0)
            for i in range(4)]
        request = GradClipRequest(
            tuple(tensors), max_norm=50.0, clip_value=10.0,
            agc_lambda=0.01, learning_rate=0.1)
        contract = GradClipContract(
            max_update_to_weight_ratio=0.0011,
            min_retained_fraction=0.05)
    else:
        tensors = [_uniform("spike", jitter(10.0))]
        tensors += [
            _uniform(f"layer-{i}", jitter(1.0))
            for i in range(4)]
        tensors += [
            _uniform("norm-weight", jitter(8.0),
                     excluded=True),
            _uniform("bias", jitter(8.0), excluded=True),
        ]
        request = GradClipRequest(
            tuple(tensors), max_norm=1.0, clip_value=0.05,
            agc_lambda=0.05)
        contract = GradClipContract(
            max_pool_norm_after=1.0,
            min_direction_cosine=0.7,
            target_total_norm_after=11.0)
    return request, contract


def _fault_request(rng):
    jitter = lambda base: base * rng.uniform(0.9, 1.1)
    tensors = [_uniform("spike", jitter(10.0))]
    tensors += [
        _uniform(f"layer-{i}", jitter(1.5))
        for i in range(5)]
    tensors.append(
        _uniform("bias", jitter(3.0), excluded=True))
    return GradClipRequest(
        tuple(tensors), max_norm=1.0, clip_value=0.05,
        agc_lambda=0.01, learning_rate=0.1)


def _clean_record(request, policy="global_norm"):
    plan = GradClipPlanner(request).plan(policy)
    return GradClipStepRecord(
        policy=policy,
        tensors=tuple(
            GradClipTensorRecord(
                name=row.name,
                norm_before=row.norm_before,
                norm_after=row.norm_after,
                coefficient=row.coefficient,
                max_abs_after=row.max_abs_after,
                clipped=row.clipped)
            for row in plan.per_tensor),
        claimed_total_norm_before=plan.total_norm_before,
        claimed_total_norm_after=plan.total_norm_after,
        claimed_direction_cosine=plan.direction_cosine,
    )


def _inject(fault, request, record):
    entries = list(record.tensors)
    if fault == "duplicate_tensor":
        entries.append(entries[0])
    elif fault == "unknown_tensor":
        entries.append(GradClipTensorRecord(
            name="ghost", norm_after=0.5))
    elif fault == "missing_tensor":
        entries = entries[:-1]
    elif fault == "norm_before_mismatch":
        entries[1] = replace(
            entries[1],
            norm_before=entries[1].norm_before * 2.0)
    elif fault == "coefficient_mismatch":
        entries[1] = replace(
            entries[1],
            coefficient=entries[1].coefficient * 0.5)
    elif fault == "scaled_up":
        entries[1] = replace(entries[1], coefficient=1.5)
    elif fault == "norm_after_mismatch":
        entries[1] = replace(
            entries[1],
            norm_after=entries[1].norm_after * 0.5)
    elif fault == "excluded_tensor_clipped":
        entries[-1] = replace(
            entries[-1],
            norm_after=entries[-1].norm_after * 0.5)
    elif fault == "clipped_flag_mismatch":
        entries[0] = replace(
            entries[0], clipped=not entries[0].clipped)
    elif fault == "max_abs_mismatch":
        entries[1] = replace(
            entries[1],
            max_abs_after=entries[1].max_abs_after * 0.5)
    elif fault == "norm_above_cap":
        entries = [
            replace(
                entry,
                norm_after=entry.norm_before,
                coefficient=1.0,
                clipped=False)
            if entry.name != "bias" else entry
            for entry in entries]
    elif fault == "max_abs_above_clamp":
        record = _clean_record(request, "value")
        entries = list(record.tensors)
        entries[0] = replace(
            entries[0],
            max_abs_after=request.clip_value * 2.0)
    elif fault == "total_mismatch":
        record = replace(
            record,
            claimed_total_norm_after=(
                record.claimed_total_norm_after * 2.0))
    elif fault == "cosine_mismatch":
        record = replace(
            record, claimed_direction_cosine=0.5)
    return replace(record, tensors=tuple(entries))


def _near_miss(name, rng):
    """Clean records next to a fault, and expected verdict."""
    jitter = lambda base: base * rng.uniform(0.9, 1.1)
    if name == "pool_exactly_at_cap":
        tensors = (
            _uniform("only", 1.0),
            _uniform("bias", jitter(2.0), excluded=True),
        )
        request = GradClipRequest(tensors, max_norm=1.0)
        return request, _clean_record(request), "pass"
    if name == "zero_gradient_tensor":
        tensors = (
            _uniform("spike", jitter(5.0)),
            _tensor("dead", [(0.0, 100)]),
        )
        request = GradClipRequest(tensors, max_norm=1.0)
        return request, _clean_record(request), "pass"
    if name == "excluded_above_cap_unscaled":
        tensors = (
            _uniform("layer", jitter(0.5)),
            _uniform("norm-weight", jitter(50.0),
                     excluded=True),
        )
        request = GradClipRequest(tensors, max_norm=1.0)
        return request, _clean_record(request), "pass"
    if name == "unrecorded_norm_after_unknown":
        request = _fault_request(rng)
        record = _clean_record(request)
        entries = list(record.tensors)
        entries[1] = replace(entries[1], norm_after=None)
        return (
            request,
            replace(record, tensors=tuple(entries)),
            "unknown")
    if name == "max_abs_exactly_at_clamp":
        tensors = tuple(
            _tensor(f"layer-{i}",
                    [(0.1, 10), (0.01, 1000)])
            for i in range(3))
        request = GradClipRequest(
            tensors, max_norm=1.0, clip_value=0.1)
        return (
            request, _clean_record(request, "value"), "pass")
    # coefficients_unrecorded
    request = _fault_request(rng)
    record = _clean_record(request)
    entries = tuple(
        replace(entry, coefficient=None, clipped=None)
        for entry in record.tensors)
    return (
        request, replace(record, tensors=entries), "pass")


def run_grad_clip_eval(seed=42, per_family=10):
    if per_family < 1:
        raise ValueError("per_family must be at least 1")
    rng = random.Random(seed)
    families = {}
    for family in FAMILIES:
        chosen_counts = {}
        retained = []
        cosine = []
        total_after = []
        clipped = []
        for _ in range(per_family):
            request, contract = _family(family, rng)
            choice = GradClipPlanner(request).compare(
                contract)
            chosen_counts[choice.chosen] = (
                chosen_counts.get(choice.chosen, 0) + 1)
            for report in choice.reports:
                if report.policy == choice.chosen:
                    retained.append(
                        report.plan.retained_fraction)
                    cosine.append(
                        report.plan.direction_cosine)
                    total_after.append(
                        report.plan.total_norm_after)
                    clipped.append(
                        report.plan.clipped_tensors)
        mean = lambda values: (
            sum(values) / len(values) if values else None)
        families[family] = {
            "trials": per_family,
            "chosen_counts": {
                str(key): value
                for key, value in sorted(
                    chosen_counts.items(),
                    key=lambda item: str(item[0]))},
            "mean_retained_fraction_chosen": mean(retained),
            "mean_direction_cosine_chosen": mean(cosine),
            "mean_total_norm_after_chosen": mean(total_after),
            "mean_clipped_tensors_chosen": mean(clipped),
        }

    faults = {}
    for fault in FAULTS:
        detected = 0
        for _ in range(per_family):
            request = _fault_request(rng)
            record = _clean_record(request)
            if fault != "clean":
                record = _inject(fault, request, record)
            audit = audit_grad_clip_records(request, record)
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
    total_trials = sum(
        item["trials"] for item in faults.values())
    total_detected = sum(
        item["detected"] for item in faults.values())

    near_misses = {}
    for name in NEAR_MISSES:
        passed = 0
        for _ in range(per_family):
            request, record, expected = _near_miss(name, rng)
            audit = audit_grad_clip_records(request, record)
            if audit.verdict == expected:
                passed += 1
        near_misses[name] = {
            "trials": per_family,
            "passed": passed,
            "rate": passed / per_family,
        }
    near_trials = sum(
        item["trials"] for item in near_misses.values())
    near_passed = sum(
        item["passed"] for item in near_misses.values())
    return {
        "seed": seed,
        "per_family": per_family,
        "families": families,
        "faults": faults,
        "fault_trials": total_trials,
        "fault_detected": total_detected,
        "fault_rate": total_detected / total_trials,
        "near_misses": near_misses,
        "near_miss_trials": near_trials,
        "near_miss_passed": near_passed,
        "near_miss_rate": near_passed / near_trials,
    }


def format_report(report):
    lines = [
        "gradient clipping eval "
        f"(seed {report['seed']}, "
        f"{report['per_family']} per family)",
    ]
    for family, item in report["families"].items():
        lines.append(
            f"{family}: chosen {item['chosen_counts']}, "
            f"retained "
            f"{item['mean_retained_fraction_chosen']:.3f}, "
            f"cosine "
            f"{item['mean_direction_cosine_chosen']:.3f}, "
            f"total after "
            f"{item['mean_total_norm_after_chosen']:.3f}, "
            f"clipped "
            f"{item['mean_clipped_tensors_chosen']:.1f}")
    lines.append(
        f"fault injection: {report['fault_detected']}/"
        f"{report['fault_trials']} detected "
        f"({report['fault_rate']:.3f})")
    for fault, item in report["faults"].items():
        if item["rate"] < 1.0:
            lines.append(
                f"  {fault}: {item['detected']}/"
                f"{item['trials']}")
    lines.append(
        f"clean near misses: {report['near_miss_passed']}/"
        f"{report['near_miss_trials']} as expected "
        f"({report['near_miss_rate']:.3f})")
    for name, item in report["near_misses"].items():
        if item["rate"] < 1.0:
            lines.append(
                f"  {name}: {item['passed']}/"
                f"{item['trials']}")
    return "\n".join(lines)
