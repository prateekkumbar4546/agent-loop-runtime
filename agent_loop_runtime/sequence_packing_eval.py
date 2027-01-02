"""Seeded eval for sequence packing contracts.

Each family is a stated shape, not a measurement from a
training run: short documents under a contract that
forbids any token sitting after a different document,
which only the padded baseline passes; a streaming
loader that holds one sequence open and keeps declared
order; a two size document mix where first fit and best
fit pack identically but best fit examines far more
open sequences to do it; medium documents where best
fit packs tighter than first fit in declared order; the
same medium mix packed offline longest first under a
padding cap only sorting meets; and a concatenated
stream under a padding cap only splitting meets. Each
family carries its own contract, and policy choice
picks the passing policy closest to the contract
padding target where one is set.

A second seeded pass injects one named fault at a time
into clean recorded packed sequences and counts how
often the audit fails with the expected finding kind.
A third pass runs clean near misses that sit next to a
fault without crossing it: flags that cannot matter on
single document or full sequences, a document that
exactly fills a sequence with its separator, a split
document whose separator sits only on the final
segment, zero separator packing, and partial evidence
that must read unknown rather than fail. Faults and
near misses are synthetic records, not observations
from a training cluster.
"""

from __future__ import annotations

import random
from dataclasses import replace

from .sequence_packing import (
    PackDocument,
    PackedSegmentRecord,
    PackedSequenceRecord,
    SequencePackingContract,
    SequencePackingPlanner,
    SequencePackingRequest,
    audit_packed_sequences,
)

FAMILIES = (
    "isolated_padded_baseline",
    "streaming_next_fit",
    "first_fit_probe_budget",
    "best_fit_tight_packing",
    "decreasing_offline_packing",
    "concatenate_zero_padding",
)
FAULTS = (
    "clean",
    "cross_document_attention",
    "duplicate_sequence_index",
    "duplicate_tokens",
    "empty_sequence",
    "invalid_segment",
    "invalid_sequence_index",
    "missing_document",
    "missing_tokens",
    "offset_mismatch",
    "padding_labels_unmasked",
    "padding_mismatch",
    "position_not_reset",
    "segment_beyond_document",
    "separator_missing",
    "sequence_overflow",
    "split_not_allowed",
    "spurious_separator",
    "truncated_document",
    "unknown_document",
)
EXPECTED_KIND = {name: name for name in FAULTS
                 if name != "clean"}
NEAR_MISSES = (
    "exact_fit_full_sequence",
    "single_document_flags_false",
    "split_separator_on_final_segment",
    "zero_separator_packing",
    "unrecorded_flags_single_document",
    "partial_records_unknown",
)


def _documents(lengths):
    return tuple(
        PackDocument(f"doc-{index}", length)
        for index, length in enumerate(lengths))


def _family(family, rng):
    """One jittered request and its contract."""
    if family in ("isolated_padded_baseline",
                  "streaming_next_fit"):
        lengths = [rng.randint(20, 180) for _ in range(300)]
        request = SequencePackingRequest(
            _documents(lengths), 512, 1, True)
        if family == "isolated_padded_baseline":
            contract = SequencePackingContract(
                max_contaminated_fraction=0.0)
        else:
            contract = SequencePackingContract(
                require_order_preserved=True,
                max_peak_open_sequences=1,
                max_split_documents=0,
                max_padding_fraction=0.25)
    elif family == "first_fit_probe_budget":
        lengths = (
            [290 + rng.randint(-8, 8) for _ in range(60)]
            + [190 + rng.randint(-8, 8) for _ in range(60)])
        request = SequencePackingRequest(
            _documents(lengths), 512, 1, True)
        contract = SequencePackingContract(
            require_placement_order=True,
            max_split_documents=0,
            max_padding_fraction=0.10,
            max_mean_bin_probes=37.0)
    else:
        lengths = [rng.randint(80, 420) for _ in range(300)]
        request = SequencePackingRequest(
            _documents(lengths), 512, 1, True)
        if family == "best_fit_tight_packing":
            contract = SequencePackingContract(
                require_placement_order=True,
                max_split_documents=0,
                max_padding_fraction=0.13,
                target_padding_fraction=0.0)
        elif family == "decreasing_offline_packing":
            contract = SequencePackingContract(
                max_split_documents=0,
                max_padding_fraction=0.05)
        else:  # concatenate_zero_padding
            contract = SequencePackingContract(
                max_padding_fraction=0.01,
                target_padding_fraction=0.0)
    return request, contract


def _clean_records(request, policy="best_fit"):
    """Records a correct packer under the policy leaves."""
    plan = SequencePackingPlanner(request).plan(policy)
    records = []
    for sequence in plan.packed:
        records.append(PackedSequenceRecord(
            index=sequence.index,
            segments=tuple(
                PackedSegmentRecord(
                    doc_id=segment.doc_id,
                    start_token=segment.start_token,
                    length=segment.length,
                    offset=segment.offset,
                    separator_after=segment.ends_document)
                for segment in sequence.segments),
            padding_tokens=sequence.padding_tokens,
            position_ids_reset=True,
            attention_isolated=True,
            padding_labels_masked=True,
        ))
    return tuple(records)


def _fault_request(rng):
    lengths = [rng.randint(60, 420) for _ in range(48)]
    return SequencePackingRequest(
        _documents(lengths), 512, 1, True)


def _replace_segment(records, seq_pos, seg_pos, **changes):
    records = list(records)
    record = records[seq_pos]
    segments = list(record.segments)
    segments[seg_pos] = replace(segments[seg_pos], **changes)
    records[seq_pos] = replace(
        record, segments=tuple(segments))
    return tuple(records)


def _inject(fault, request, records):
    """Return records, request, and audit keyword overrides."""
    overrides = {}
    multi = next(
        i for i, r in enumerate(records)
        if len({s.doc_id for s in r.segments}) > 1)
    padded = next(
        i for i, r in enumerate(records)
        if r.padding_tokens and r.padding_tokens >= 20)
    last = len(records[padded].segments) - 1
    if fault == "duplicate_sequence_index":
        records = records + (records[0],)
    elif fault == "invalid_sequence_index":
        records = records + (replace(records[0], index=-1),)
    elif fault == "empty_sequence":
        records = records + (PackedSequenceRecord(
            index=len(records), segments=(),
            padding_tokens=request.sequence_length,
            position_ids_reset=True,
            attention_isolated=True,
            padding_labels_masked=True),)
    elif fault == "invalid_segment":
        records = records + (PackedSequenceRecord(
            index=len(records),
            segments=(PackedSegmentRecord(
                doc_id=request.documents[0].doc_id,
                start_token=0, length=0, offset=0,
                separator_after=False),),
            padding_tokens=request.sequence_length,
            position_ids_reset=True,
            attention_isolated=True,
            padding_labels_masked=True),)
    elif fault == "duplicate_tokens":
        segment = records[0].segments[0]
        records = records + (PackedSequenceRecord(
            index=len(records),
            segments=(replace(segment, offset=0),),
            padding_tokens=(
                request.sequence_length - segment.length
                - request.separator_tokens),
            position_ids_reset=True,
            attention_isolated=True,
            padding_labels_masked=True),)
    elif fault == "missing_document":
        records = list(records)
        record = records[multi]
        records[multi] = replace(
            record, segments=record.segments[1:])
        records = tuple(records)
    elif fault == "unknown_document":
        records = _replace_segment(
            records, 0, 0, doc_id="doc-ghost")
    elif fault == "offset_mismatch":
        segment = records[multi].segments[1]
        records = _replace_segment(
            records, multi, 1, offset=segment.offset + 1)
    elif fault == "separator_missing":
        records = _replace_segment(
            records, multi, 0, separator_after=False)
    elif fault == "position_not_reset":
        records = list(records)
        records[multi] = replace(
            records[multi], position_ids_reset=False)
        records = tuple(records)
    elif fault == "cross_document_attention":
        records = list(records)
        records[multi] = replace(
            records[multi], attention_isolated=False)
        records = tuple(records)
    elif fault == "padding_labels_unmasked":
        records = list(records)
        records[padded] = replace(
            records[padded], padding_labels_masked=False)
        records = tuple(records)
    elif fault == "padding_mismatch":
        records = list(records)
        records[padded] = replace(
            records[padded],
            padding_tokens=records[padded].padding_tokens + 1)
        records = tuple(records)
    elif fault == "truncated_document":
        segment = records[padded].segments[last]
        records = _replace_segment(
            records, padded, last,
            length=segment.length - 10,
            separator_after=False)
        records = list(records)
        records[padded] = replace(
            records[padded],
            padding_tokens=(
                records[padded].padding_tokens + 10))
        records = tuple(records)
    elif fault == "missing_tokens":
        segment = records[padded].segments[last]
        records = _replace_segment(
            records, padded, last,
            start_token=segment.start_token + 10,
            length=segment.length - 10)
        records = list(records)
        records[padded] = replace(
            records[padded],
            padding_tokens=(
                records[padded].padding_tokens + 10))
        records = tuple(records)
    elif fault == "segment_beyond_document":
        segment = records[padded].segments[last]
        records = _replace_segment(
            records, padded, last,
            length=segment.length + 10,
            separator_after=False)
        records = list(records)
        records[padded] = replace(
            records[padded],
            padding_tokens=(
                records[padded].padding_tokens - 10))
        records = tuple(records)
    elif fault == "sequence_overflow":
        record = records[padded]
        used = (
            request.sequence_length - record.padding_tokens)
        extra = PackedSegmentRecord(
            doc_id=record.segments[0].doc_id,
            start_token=0,
            length=record.padding_tokens + 50,
            offset=used,
            separator_after=False)
        records = list(records)
        records[padded] = replace(
            record, segments=record.segments + (extra,))
        records = tuple(records)
    elif fault == "spurious_separator":
        records = _clean_records(request, "concatenate_split")
        for seq_pos, record in enumerate(records):
            for seg_pos, segment in enumerate(record.segments):
                if segment.separator_after is False:
                    return (
                        _replace_segment(
                            records, seq_pos, seg_pos,
                            separator_after=True),
                        request, overrides)
        raise AssertionError("no continuation segment found")
    elif fault == "split_not_allowed":
        records = _clean_records(request, "concatenate_split")
        request = replace(request, allow_split=False)
    return records, request, overrides


def _near_miss(name, rng):
    """Clean records next to a fault, and expected verdict."""
    if name == "exact_fit_full_sequence":
        first = rng.randint(150, 350)
        second = 512 - first - 2
        request = SequencePackingRequest(
            _documents([first, second]), 512, 1, True)
        records = _clean_records(request, "next_fit")
        # A full sequence has no padding labels to mask.
        records = tuple(
            replace(r, padding_labels_masked=False)
            for r in records)
        return request, records, {}, "pass"
    if name in ("single_document_flags_false",
                "unrecorded_flags_single_document"):
        lengths = [rng.randint(40, 400) for _ in range(12)]
        request = SequencePackingRequest(
            _documents(lengths), 512, 1, True)
        records = _clean_records(request, "one_per_sequence")
        flag = (
            False if name == "single_document_flags_false"
            else None)
        records = tuple(
            replace(r, position_ids_reset=flag,
                    attention_isolated=flag)
            for r in records)
        return request, records, {}, "pass"
    if name == "split_separator_on_final_segment":
        lengths = [512, rng.randint(100, 300), 1024]
        request = SequencePackingRequest(
            _documents(lengths), 512, 1, True)
        records = _clean_records(request, "concatenate_split")
        return request, records, {}, "pass"
    if name == "zero_separator_packing":
        lengths = [rng.randint(60, 420) for _ in range(24)]
        request = SequencePackingRequest(
            _documents(lengths), 512, 0, True)
        records = _clean_records(request, "best_fit")
        return request, records, {}, "pass"
    # partial_records_unknown
    request = _fault_request(rng)
    records = _clean_records(request)[:3]
    return (
        request, records, {"require_complete": False},
        "unknown")


def run_sequence_packing_eval(seed=42, per_family=10):
    if per_family < 1:
        raise ValueError("per_family must be at least 1")
    rng = random.Random(seed)
    families = {}
    for family in FAMILIES:
        chosen_counts = {}
        padding_chosen = []
        sequences_chosen = []
        contaminated_chosen = []
        split_chosen = []
        probes_chosen = []
        for _ in range(per_family):
            request, contract = _family(family, rng)
            planner = SequencePackingPlanner(request)
            choice = planner.compare(contract)
            chosen_counts[choice.chosen] = (
                chosen_counts.get(choice.chosen, 0) + 1)
            for report in choice.reports:
                if report.policy == choice.chosen:
                    padding_chosen.append(
                        report.plan.padding_fraction)
                    sequences_chosen.append(
                        report.plan.sequences)
                    contaminated_chosen.append(
                        report.plan.contaminated_fraction)
                    split_chosen.append(
                        report.plan.split_documents)
                    probes_chosen.append(
                        report.plan.mean_bin_probes)
        mean = lambda values: (
            sum(values) / len(values) if values else None)
        families[family] = {
            "trials": per_family,
            "chosen_counts": {
                str(key): value
                for key, value in sorted(
                    chosen_counts.items(),
                    key=lambda item: str(item[0]))},
            "mean_padding_fraction_chosen": mean(
                padding_chosen),
            "mean_sequences_chosen": mean(sequences_chosen),
            "mean_contaminated_fraction_chosen": mean(
                contaminated_chosen),
            "mean_split_documents_chosen": mean(split_chosen),
            "mean_bin_probes_chosen": mean(probes_chosen),
        }

    faults = {}
    for fault in FAULTS:
        detected = 0
        for _ in range(per_family):
            request = _fault_request(rng)
            records = _clean_records(request)
            overrides = {}
            if fault != "clean":
                records, request, overrides = _inject(
                    fault, request, records)
            audit = audit_packed_sequences(
                request, records, **overrides)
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

    near_misses = {}
    for name in NEAR_MISSES:
        passed = 0
        for _ in range(per_family):
            request, records, overrides, expected = (
                _near_miss(name, rng))
            audit = audit_packed_sequences(
                request, records, **overrides)
            if audit.verdict == expected:
                passed += 1
        near_misses[name] = {
            "trials": per_family,
            "passed": passed,
            "rate": passed / per_family,
        }
    near_trials = sum(item["trials"]
                      for item in near_misses.values())
    near_passed = sum(item["passed"]
                      for item in near_misses.values())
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
        "sequence packing eval "
        f"(seed {report['seed']}, "
        f"{report['per_family']} per family)",
    ]
    for family, item in report["families"].items():
        lines.append(
            f"{family}: chosen {item['chosen_counts']}, "
            f"padding "
            f"{item['mean_padding_fraction_chosen']:.3f}, "
            f"sequences "
            f"{item['mean_sequences_chosen']:.0f}, "
            f"contaminated "
            f"{item['mean_contaminated_fraction_chosen']:.3f}, "
            f"split {item['mean_split_documents_chosen']:.0f}, "
            f"probes {item['mean_bin_probes_chosen']:.1f}")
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
