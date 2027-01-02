#!/usr/bin/env python3
"""Sequence packing example.

Short documents packed into 512 token sequences. The
padded baseline wastes most of every sequence and
contaminates nothing, concatenate split wastes almost
nothing and splits most documents, and the bin packing
policies sit between them on padding while keeping
documents whole. The audit then grades clean recorded
sequences, and the same records with position ids that
do not restart at document boundaries, the silent
failure that hands a document rotary offsets from the
middle of a sequence it never started.
"""

import random
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime.sequence_packing import (
    PackDocument,
    SequencePackingContract,
    SequencePackingPlanner,
    SequencePackingRequest,
    audit_packed_sequences,
)
from agent_loop_runtime.sequence_packing_eval import (
    _clean_records,
)


def make_request():
    rng = random.Random(42)
    return SequencePackingRequest(
        documents=tuple(
            PackDocument(f"doc-{index}", rng.randint(20, 180))
            for index in range(300)),
        sequence_length=512,
        separator_tokens=1,
        allow_split=True,
    )


def main() -> int:
    request = make_request()
    planner = SequencePackingPlanner(request)
    contract = SequencePackingContract(
        max_split_documents=0,
        max_padding_fraction=0.25,
        target_padding_fraction=0.0)
    choice = planner.compare(contract)
    for report in choice.reports:
        plan = report.plan
        print(f"{report.policy}: sequences "
              f"{plan.sequences}, padding "
              f"{plan.padding_fraction:.3f}, split "
              f"{plan.split_documents}, contaminated "
              f"{plan.contaminated_fraction:.3f}, "
              f"passes {report.passes}")
    print(f"chosen: {choice.chosen}")

    records = _clean_records(request, "first_fit")
    audit = audit_packed_sequences(request, records)
    print(f"clean records: {audit.verdict}")
    broken = tuple(
        replace(record, position_ids_reset=False)
        for record in records)
    audit = audit_packed_sequences(request, broken)
    print(f"position ids not reset: {audit.verdict}")
    for finding in audit.findings[:3]:
        print(f"  sequence {finding.sequence_index} "
              f"{finding.kind}: {finding.detail}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
