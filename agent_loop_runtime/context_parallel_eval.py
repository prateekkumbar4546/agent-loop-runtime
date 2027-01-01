"""Seeded eval for context parallel ring attention contracts.

Each family is a stated shape, not a measurement from a
cluster: a long causal context where a contiguous cut
strands early ranks, a shorter causal context on fewer
ranks, a sequence length that does not divide by the
degree, a non causal encoder shape where every cut
balances pairs and fragmentation decides, and a slow
link shape where forwarding cannot hide behind compute.
The contract bounds causal imbalance and masked steps,
and policy choice picks the passing cut with the lowest
step time.

A second seeded pass injects one named fault at a time
into clean recorded ring steps and merges and counts
how often the audit fails with the expected finding
kind. Faults are synthetic corruptions of the record,
not observations from a training cluster.
"""

from __future__ import annotations

import math
import random
from dataclasses import replace

from .context_parallel import (
    CONTEXT_PARALLEL_POLICIES,
    ContextParallelContract,
    ContextParallelMergeRecord,
    ContextParallelPlanner,
    ContextParallelRequest,
    ContextParallelStepRecord,
    audit_context_parallel_steps,
    merge_attention_partials,
    partial_from_logits,
)

FAMILIES = (
    "long_causal",
    "short_causal",
    "uneven_seq",
    "noncausal_encoder",
    "slow_link",
)
CONTRACT = ContextParallelContract(
    max_imbalance_ratio=1.35,
    max_masked_steps=0,
)
FAULTS = (
    "clean",
    "duplicate_merge",
    "duplicate_step",
    "empty_merge_partials",
    "masked_step_pairs",
    "merge_logsumexp_mismatch",
    "merge_output_mismatch",
    "missing_step",
    "position_offset_reset",
    "unknown_merge_rank",
    "unknown_rank",
    "unknown_step",
    "wrong_first_position",
    "wrong_kv_rank",
    "wrong_pairs",
    "wrong_sent_bytes",
)
EXPECTED_KIND = {name: name for name in FAULTS
                 if name != "clean"}


def _request(family, rng):
    jitter = lambda value: int(value * rng.uniform(0.95, 1.05))
    values = dict(
        seq_len=131072,
        cp_size=8,
        num_layers=32,
        kv_heads=8,
        head_dim=128,
        compute_pairs_per_second=5.0e11,
        bandwidth_bytes_per_second=200.0e9,
        activation_bytes_per_token_per_layer=4096,
        range_overhead_seconds=2e-6,
    )
    if family == "short_causal":
        values.update(seq_len=16384, cp_size=4)
    elif family == "uneven_seq":
        # Deliberately not divisible by the degree or by
        # twice the degree, so chunk sizes differ by one.
        values.update(seq_len=100003, cp_size=8)
    elif family == "noncausal_encoder":
        values.update(seq_len=32768, cp_size=8, causal=False)
    elif family == "slow_link":
        values.update(bandwidth_bytes_per_second=25.0e9)
    values["compute_pairs_per_second"] *= rng.uniform(
        0.95, 1.05)
    values["bandwidth_bytes_per_second"] *= rng.uniform(
        0.95, 1.05)
    if family not in ("uneven_seq",):
        values["seq_len"] = jitter(values["seq_len"])
        # Keep the cut arithmetic clean for the families
        # that state a divisible shape.
        unit = 2 * values["cp_size"]
        values["seq_len"] = max(
            unit, values["seq_len"] // unit * unit)
    return ContextParallelRequest(**values)


def _clean_records(request, policy="contiguous"):
    """Records a correct ring would leave, plus merges."""
    plan = ContextParallelPlanner(request).plan(policy)
    records = []
    for planned in plan.ranks:
        for step in range(request.cp_size):
            kv_rank = planned.step_kv_ranks[step]
            sent = 0
            if step < request.cp_size - 1:
                sent = (
                    plan.ranks[kv_rank].tokens
                    * request.kv_bytes_per_token_per_layer
                    * request.num_layers)
            records.append(ContextParallelStepRecord(
                rank=planned.rank,
                step=step,
                kv_rank=kv_rank,
                claimed_pairs=planned.step_pairs[step],
                claimed_sent_bytes=sent,
                claimed_first_position=planned.first_position,
            ))
    merges = []
    for planned in plan.ranks:
        # One partial per ring step for a single query
        # row. Masked steps contribute the empty partial,
        # live steps a stated two key partial whose
        # maxima differ enough that averaging outputs
        # visibly misses the rescaled merge.
        partials = []
        for step in range(request.cp_size):
            if planned.step_pairs[step] == 0:
                partials.append(partial_from_logits(
                    (), (), width=2))
            else:
                base = float(step - planned.rank)
                partials.append(partial_from_logits(
                    (base, base - 1.0),
                    ((1.0 + step, 0.0), (0.0, 1.0))))
        merged = merge_attention_partials(partials)
        merges.append(ContextParallelMergeRecord(
            rank=planned.rank,
            partials=tuple(partials),
            claimed_output=merged.output,
            claimed_logsumexp=merged.logsumexp,
        ))
    return plan, tuple(records), tuple(merges)


def _inject(fault, request, records, merges):
    records = list(records)
    merges = list(merges)
    # Rank 3 step 2 is a live step under the contiguous
    # cut, attending shard 1. The masked fault instead
    # targets rank 0 step 1, which attends shard 7 and
    # is fully masked under a causal cut.
    index = next(
        i for i, record in enumerate(records)
        if record.rank == 3 and record.step == 2)
    if fault == "duplicate_step":
        records.append(records[index])
    elif fault == "missing_step":
        del records[index]
    elif fault == "unknown_rank":
        records[index] = replace(
            records[index], rank=request.cp_size + 3)
    elif fault == "unknown_step":
        records[index] = replace(
            records[index], step=request.cp_size + 1)
    elif fault == "wrong_kv_rank":
        records[index] = replace(
            records[index],
            kv_rank=(records[index].kv_rank + 1)
            % request.cp_size)
    elif fault == "wrong_pairs":
        records[index] = replace(
            records[index],
            claimed_pairs=records[index].claimed_pairs + 7)
    elif fault == "masked_step_pairs":
        masked = next(
            i for i, record in enumerate(records)
            if record.rank == 0 and record.step == 1)
        records[masked] = replace(
            records[masked], claimed_pairs=11)
    elif fault == "wrong_sent_bytes":
        records[index] = replace(
            records[index],
            claimed_sent_bytes=(
                records[index].claimed_sent_bytes + 4096))
    elif fault == "position_offset_reset":
        records[index] = replace(
            records[index], claimed_first_position=0)
    elif fault == "wrong_first_position":
        records[index] = replace(
            records[index],
            claimed_first_position=(
                records[index].claimed_first_position + 5))
    elif fault == "duplicate_merge":
        merges.append(merges[1])
    elif fault == "unknown_merge_rank":
        merges[1] = replace(
            merges[1], rank=request.cp_size + 2)
    elif fault == "empty_merge_partials":
        merges[1] = replace(merges[1], partials=())
    elif fault == "merge_output_mismatch":
        # The classic bug: average the per step outputs
        # instead of rescaling partials to one maximum.
        live = [partial for partial in merges[1].partials
                if partial.sum_exp > 0.0]
        width = len(live[0].weighted_value)
        averaged = tuple(
            sum(partial.weighted_value[col] / partial.sum_exp
                for partial in live) / len(live)
            for col in range(width))
        merges[1] = replace(
            merges[1], claimed_output=averaged)
    elif fault == "merge_logsumexp_mismatch":
        merges[1] = replace(
            merges[1],
            claimed_logsumexp=merges[1].claimed_logsumexp
            + 0.5)
    return tuple(records), tuple(merges)


def run_context_parallel_eval(seed=42, per_family=10):
    if per_family < 1:
        raise ValueError("per_family must be at least 1")
    rng = random.Random(seed)
    families = {}
    for family in FAMILIES:
        chosen_counts = {}
        imbalance = {policy: [] for policy in
                     CONTEXT_PARALLEL_POLICIES}
        masked = []
        chosen_step = []
        contiguous_step = []
        exposed = []
        for _ in range(per_family):
            request = _request(family, rng)
            planner = ContextParallelPlanner(request)
            choice = planner.compare(CONTRACT)
            chosen_counts[choice.chosen] = (
                chosen_counts.get(choice.chosen, 0) + 1)
            for report in choice.reports:
                imbalance[report.plan.policy].append(
                    report.plan.imbalance_ratio)
                if report.plan.policy == "contiguous":
                    masked.append(report.plan.masked_steps)
                    contiguous_step.append(
                        report.plan.step_seconds)
                if report.plan.policy == choice.chosen:
                    chosen_step.append(
                        report.plan.step_seconds)
                    exposed.append(
                        report.plan.exposed_seconds)
        mean = lambda values: (
            sum(values) / len(values) if values else None)
        families[family] = {
            "trials": per_family,
            "chosen_counts": {
                str(key): value
                for key, value in sorted(
                    chosen_counts.items(),
                    key=lambda item: str(item[0]))},
            "mean_imbalance": {
                policy: mean(values)
                for policy, values in imbalance.items()},
            "mean_masked_steps_contiguous": mean(masked),
            "mean_step_seconds_chosen": mean(chosen_step),
            "mean_step_seconds_contiguous": mean(
                contiguous_step),
            "mean_exposed_seconds_chosen": mean(exposed),
        }

    faults = {}
    for fault in FAULTS:
        detected = 0
        for trial in range(per_family):
            request = _request("long_causal", rng)
            _, records, merges = _clean_records(request)
            if fault != "clean":
                records, merges = _inject(
                    fault, request, records, merges)
            audit = audit_context_parallel_steps(
                request, "contiguous", records, merges)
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
        "context parallel eval "
        f"(seed {report['seed']}, "
        f"{report['per_family']} per family)",
    ]
    for family, item in report["families"].items():
        imbalance = item["mean_imbalance"]
        lines.append(
            f"{family}: chosen {item['chosen_counts']}, "
            f"imbalance contiguous "
            f"{imbalance['contiguous']:.3f} zigzag "
            f"{imbalance['zigzag']:.3f} striped "
            f"{imbalance['striped']:.3f}, masked steps "
            f"{item['mean_masked_steps_contiguous']:.1f}, "
            f"step chosen "
            f"{item['mean_step_seconds_chosen']:.4f}s vs "
            f"contiguous "
            f"{item['mean_step_seconds_contiguous']:.4f}s, "
            f"exposed "
            f"{item['mean_exposed_seconds_chosen']:.4f}s")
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
