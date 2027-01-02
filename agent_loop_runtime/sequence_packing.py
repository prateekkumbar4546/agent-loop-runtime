"""Sequence packing contracts.

Packing decides what a training step actually contains.
Documents shorter than the sequence length either share
a sequence with their neighbours or waste the rest of it
on padding, and every common way to get packing wrong is
silent: training still runs, loss still moves, and the
model trains on a different token stream from the one
that was declared. The failures worth naming are
specific.

First, contamination. Two documents in one sequence are
only independent if attention is masked across the
boundary and position ids restart at the boundary. A
packer that concatenates documents and leaves a plain
causal mask in place trains every later document as a
continuation of the one before it, and a packer that
resets the mask but not the positions hands the second
document rotary offsets from the middle of a sequence
it never started. Second, accounting. Padding tokens
that keep their labels train the model to predict pad,
a separator dropped between documents merges two texts
into one, a document split across sequences without a
continuation record loses its tail or trains it twice,
and a long document quietly truncated to fit looks
exactly like a document that was always that length.
Third, waste. Padding is compute bought and thrown
away, but the cheapest packer by padding is usually the
one that splits the most documents and contaminates
the most tokens, so padding alone cannot grade a
packing policy.

This module makes those rules executable on declared
records. It is accounting and audit, not training: no
tokenizer, no model, no attention kernel. The caller
declares documents by id and token length, the sequence
length, how many separator tokens follow each completed
document, and whether documents may be split across
sequences. Six policies replay the same declaration:

- ``one_per_sequence``: every document in its own
  sequence, the padded baseline. No contamination, the
  most padding.
- ``next_fit``: documents in declared order into the
  current sequence, closed for good when the next
  document does not fit. One open sequence, so it
  streams.
- ``first_fit``: documents in declared order into the
  earliest open sequence with room. Less padding than
  next fit, every partly filled sequence stays open.
- ``best_fit``: documents in declared order into the
  open sequence that leaves the least room behind.
  Examines every open sequence for every document.
- ``first_fit_decreasing``: documents sorted longest
  first, then first fit. Offline only, placement order
  is not the declared order.
- ``concatenate_split``: the declared stream cut into
  fixed length sequences wherever the boundary falls,
  splitting documents at boundaries. Almost no padding,
  the most split documents and contaminated tokens.
  Requires split documents to be allowed.

A separator follows the segment that ends a document,
inside the same sequence, and never follows a split
continuation. A document longer than one sequence is
split into full sequence chunks with the separator on
the final chunk when splitting is allowed, and is
rejected at declaration time when it is not, so
truncation is a decision the caller makes upstream
rather than a side effect of packing. Plans report
sequences used against the capacity lower bound,
padding tokens and fraction, utilization, documents
and segments per sequence, split documents, tokens
that sit after a different document in their sequence
and would attend across the boundary under a plain
causal mask, whether reading order and placement order
match the declared order, peak open sequences, mean
open sequences examined per placement, and the packed
sequences themselves with segment offsets.
``SequencePackingContract`` bounds padding fraction,
utilization, sequences, excess over the lower bound,
split documents, contaminated fraction, peak open
sequences, and mean probes, can require declared
reading or placement order, names every broken bound,
and rejects an empty contract. Policy choice keeps
passing policies and picks the one whose padding
fraction is closest to a declared target, or the
earliest candidate when no target is declared,
returning none when nothing passes. A policy that
cannot run on the declaration, such as concatenate
split when splitting is not allowed, reports as not
passing with the reason named instead of raising.

``audit_packed_sequences`` grades recorded packed
sequences against the declaration: every document token
is covered exactly once when completeness is required,
segments tile their sequence from offset zero with
separators only where a document ends, no sequence
overflows, claimed padding matches the tiling, and
multi document sequences record that position ids
restart and attention is isolated across boundaries
while padded sequences record that padding labels are
masked. When coverage is wrong, the audit names the
shape of the mistake: a document absent entirely, a
document covered only up to a prefix, which is
truncation, a gap in the middle, overlapping ranges
trained twice, a segment reaching past the end of its
document, a missing or spurious separator, a split
where splitting was not allowed, and the three silent
flag failures each get their own finding kind. Flags
that cannot matter do not fail a record: a single
document sequence need not reset positions or isolate
attention, and a full sequence has no padding labels
to mask. A required flag left unrecorded where it does
matter reads ``unknown``, as does thin or partial
evidence, rather than passing by vacuity.

Model limits, stated plainly:

- This grades declared document lengths, not text. It
  cannot say whether documents should share a sequence,
  whether the separator is the right token, or whether
  a split document still teaches anything, and padding
  fraction is an accounting quantity, not a quality or
  throughput prediction. Kernel support for block
  diagonal masks, such as variable length attention,
  decides whether isolation is cheap or a dense mask.
- One sequence length and one separator rule for the
  whole declaration. Curriculum order, length grouped
  batches, per source packing rules, and packing across
  data parallel ranks are out of scope.
- First fit and best fit keep every partly filled
  sequence open and examine open sequences in order, so
  probe counts describe that stated search, not an
  indexed implementation. The document cap keeps the
  quadratic search honest about its cost.
- The audit checks recorded segments, offsets, and
  flags. A run that recorded isolation while building
  a plain causal mask, or recorded masked padding
  while keeping pad labels, cannot be caught from
  these records.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

PACKING_POLICIES = (
    "one_per_sequence",
    "next_fit",
    "first_fit",
    "best_fit",
    "first_fit_decreasing",
    "concatenate_split",
)
PACKING_FINDING_KINDS = (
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
_MAX_DOCUMENTS = 20_000


def _check_int(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return value


def _check_fraction(name, value):
    if isinstance(value, bool) or not isinstance(
            value, (int, float)):
        raise ValueError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return value


@dataclass(frozen=True)
class PackDocument:
    """One declared document, by id and token length."""

    doc_id: str
    tokens: int

    def __post_init__(self):
        if not isinstance(self.doc_id, str) or not self.doc_id:
            raise ValueError("doc_id must be a non-empty string")
        _check_int("tokens", self.tokens, 1)


@dataclass(frozen=True)
class SequencePackingRequest:
    """One declared packing problem.

    ``separator_tokens`` follow the segment that ends a
    document, inside the same sequence. A document that
    cannot fit in one sequence with its separator is
    split when ``allow_split`` holds and rejected when
    it does not.
    """

    documents: tuple
    sequence_length: int
    separator_tokens: int = 1
    allow_split: bool = False

    def __post_init__(self):
        documents = tuple(self.documents)
        if not documents:
            raise ValueError("documents must not be empty")
        if len(documents) > _MAX_DOCUMENTS:
            raise ValueError(
                "documents must not exceed "
                f"{_MAX_DOCUMENTS}, first fit and best fit "
                "examine open sequences per document")
        for document in documents:
            if not isinstance(document, PackDocument):
                raise ValueError(
                    "documents must be PackDocument records")
        ids = [document.doc_id for document in documents]
        if len(set(ids)) != len(ids):
            raise ValueError("document ids must be unique")
        object.__setattr__(self, "documents", documents)
        _check_int("sequence_length", self.sequence_length, 1)
        _check_int("separator_tokens", self.separator_tokens, 0)
        if self.separator_tokens >= self.sequence_length:
            raise ValueError(
                "separator_tokens must be less than "
                "sequence_length")
        if not isinstance(self.allow_split, bool):
            raise ValueError("allow_split must be a bool")
        if not self.allow_split:
            for document in documents:
                if (document.tokens + self.separator_tokens
                        > self.sequence_length):
                    raise ValueError(
                        f"document {document.doc_id} has "
                        f"{document.tokens} tokens and does "
                        f"not fit in a sequence of "
                        f"{self.sequence_length} with its "
                        "separator, allow splitting or "
                        "truncate it before declaring it")

    @property
    def document_tokens(self) -> int:
        return sum(d.tokens for d in self.documents)

    @property
    def separator_tokens_total(self) -> int:
        return self.separator_tokens * len(self.documents)

    @property
    def lower_bound_sequences(self) -> int:
        """Sequences capacity alone forces, ignoring shape."""
        total = self.document_tokens + self.separator_tokens_total
        return -(-total // self.sequence_length)


@dataclass(frozen=True)
class PlannedPackSegment:
    doc_id: str
    start_token: int
    length: int
    offset: int
    ends_document: bool


@dataclass(frozen=True)
class PlannedPackedSequence:
    index: int
    segments: tuple
    used_tokens: int
    padding_tokens: int


@dataclass(frozen=True)
class SequencePackingPlan:
    policy: str
    sequence_length: int
    documents: int
    document_tokens: int
    separator_tokens: int
    sequences: int
    lower_bound_sequences: int
    excess_sequences: int
    capacity_tokens: int
    padding_tokens: int
    padding_fraction: float
    utilization: float
    segments: int
    split_documents: int
    mean_documents_per_sequence: float
    max_documents_per_sequence: int
    contaminated_tokens: int
    contaminated_fraction: float
    full_sequences: int
    min_fill_fraction: float
    order_preserved: bool
    placement_order_preserved: bool
    peak_open_sequences: int
    total_bin_probes: int
    mean_bin_probes: float
    packed: tuple


@dataclass(frozen=True)
class SequencePackingContract:
    max_padding_fraction: float | None = None
    min_utilization: float | None = None
    max_sequences: int | None = None
    max_excess_sequences: int | None = None
    max_split_documents: int | None = None
    max_contaminated_fraction: float | None = None
    max_peak_open_sequences: int | None = None
    max_mean_bin_probes: float | None = None
    target_padding_fraction: float | None = None
    require_order_preserved: bool = False
    require_placement_order: bool = False

    def __post_init__(self):
        fractions = (
            "max_padding_fraction", "min_utilization",
            "max_contaminated_fraction",
            "target_padding_fraction",
        )
        counts = (
            "max_sequences", "max_excess_sequences",
            "max_split_documents", "max_peak_open_sequences",
        )
        for name in ("require_order_preserved",
                     "require_placement_order"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")
        bounded = (
            any(getattr(self, name) is not None
                for name in fractions + counts)
            or self.max_mean_bin_probes is not None
            or self.require_order_preserved
            or self.require_placement_order)
        if not bounded:
            raise ValueError(
                "contract must bound at least one quantity")
        for name in fractions:
            if getattr(self, name) is not None:
                object.__setattr__(self, name, _check_fraction(
                    name, getattr(self, name)))
        for name in counts:
            if getattr(self, name) is not None:
                _check_int(name, getattr(self, name), 0)
        if self.max_mean_bin_probes is not None:
            value = self.max_mean_bin_probes
            if isinstance(value, bool) or not isinstance(
                    value, (int, float)):
                raise ValueError(
                    "max_mean_bin_probes must be a number")
            value = float(value)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(
                    "max_mean_bin_probes must be at least 0")
            object.__setattr__(
                self, "max_mean_bin_probes", value)


@dataclass(frozen=True)
class SequencePackingReport:
    plan: SequencePackingPlan | None
    policy: str
    passes: bool
    violations: tuple


@dataclass(frozen=True)
class SequencePackingPolicyChoice:
    chosen: str | None
    reports: tuple


def _items(request, document):
    """Segments a bin policy places for one document.

    Whole when it fits with its separator. Oversize
    documents, which declaration only allows when
    splitting is allowed, become full sequence chunks
    with the separator reserved on the final chunk.
    """
    seq = request.sequence_length
    sep = request.separator_tokens
    if document.tokens + sep <= seq:
        return [(document.doc_id, 0, document.tokens, True)]
    items = []
    start = 0
    remaining = document.tokens
    while remaining + sep > seq:
        take = min(seq, remaining - 1)
        items.append((document.doc_id, start, take, False))
        start += take
        remaining -= take
    items.append((document.doc_id, start, remaining, True))
    return items


class _Bin:
    __slots__ = ("segments", "used")

    def __init__(self):
        self.segments = []
        self.used = 0


class SequencePackingPlanner:
    def __init__(self, request):
        if not isinstance(request, SequencePackingRequest):
            raise ValueError(
                "request must be a SequencePackingRequest")
        self.request = request

    def _place(self, bins, item, bin_index):
        doc_id, start, length, ends = item
        sep = self.request.separator_tokens if ends else 0
        target = bins[bin_index]
        target.segments.append(PlannedPackSegment(
            doc_id=doc_id, start_token=start, length=length,
            offset=target.used, ends_document=ends))
        target.used += length + sep

    def _pack_bins(self, policy):
        req = self.request
        documents = list(req.documents)
        if policy == "first_fit_decreasing":
            documents.sort(key=lambda d: -d.tokens)
        items = []
        for document in documents:
            items.extend(_items(req, document))
        bins = []
        probes = 0
        peak_open = 0
        placement_order = []
        placement_seen = set()
        for item in items:
            doc_id, _start, length, ends = item
            if doc_id not in placement_seen:
                placement_seen.add(doc_id)
                placement_order.append(doc_id)
            size = length + (
                req.separator_tokens if ends else 0)
            if policy == "one_per_sequence":
                bins.append(_Bin())
                self._place(bins, item, len(bins) - 1)
                peak_open = max(peak_open, 1)
                continue
            if policy == "next_fit":
                if bins:
                    probes += 1
                if (not bins
                        or bins[-1].used + size
                        > req.sequence_length):
                    bins.append(_Bin())
                self._place(bins, item, len(bins) - 1)
                peak_open = max(peak_open, 1)
                continue
            chosen = None
            if policy in ("first_fit", "first_fit_decreasing"):
                for index, target in enumerate(bins):
                    if target.used >= req.sequence_length:
                        continue
                    probes += 1
                    if target.used + size <= req.sequence_length:
                        chosen = index
                        break
            else:  # best_fit examines every open sequence
                best_leftover = None
                for index, target in enumerate(bins):
                    if target.used >= req.sequence_length:
                        continue
                    probes += 1
                    leftover = (
                        req.sequence_length
                        - target.used - size)
                    if leftover >= 0 and (
                            best_leftover is None
                            or leftover < best_leftover):
                        best_leftover = leftover
                        chosen = index
            if chosen is None:
                bins.append(_Bin())
                chosen = len(bins) - 1
            self._place(bins, item, chosen)
            open_now = sum(
                1 for target in bins
                if target.used < req.sequence_length)
            peak_open = max(peak_open, open_now)
        return bins, probes, peak_open, placement_order

    def _pack_concatenate(self):
        req = self.request
        if not req.allow_split:
            raise ValueError(
                "concatenate_split splits documents at "
                "sequence boundaries, allow splitting or "
                "choose another policy")
        bins = [_Bin()]
        placement_order = []
        for document in req.documents:
            placement_order.append(document.doc_id)
            start = 0
            remaining = document.tokens
            while remaining > 0:
                current = bins[-1]
                space = req.sequence_length - current.used
                if space == 0:
                    bins.append(_Bin())
                    continue
                if remaining + req.separator_tokens <= space:
                    self._place(bins, (
                        document.doc_id, start, remaining,
                        True), len(bins) - 1)
                    remaining = 0
                elif remaining > space:
                    self._place(bins, (
                        document.doc_id, start, space,
                        False), len(bins) - 1)
                    start += space
                    remaining -= space
                elif space > req.separator_tokens:
                    # The document ends inside this sequence
                    # only if room is left for its separator.
                    take = space - req.separator_tokens
                    self._place(bins, (
                        document.doc_id, start, take,
                        False), len(bins) - 1)
                    start += take
                    remaining -= take
                else:
                    # No room for a token plus its separator,
                    # so the rest of this sequence is padding.
                    bins.append(_Bin())
        return bins, 0, 1, placement_order

    def plan(self, policy):
        if policy not in PACKING_POLICIES:
            raise ValueError(f"unknown policy: {policy!r}")
        req = self.request
        if policy == "concatenate_split":
            bins, probes, peak_open, placement = (
                self._pack_concatenate())
        else:
            bins, probes, peak_open, placement = (
                self._pack_bins(policy))
        packed = tuple(
            PlannedPackedSequence(
                index=index,
                segments=tuple(target.segments),
                used_tokens=target.used,
                padding_tokens=(
                    req.sequence_length - target.used))
            for index, target in enumerate(bins))
        sequences = len(packed)
        capacity = sequences * req.sequence_length
        padding = sum(p.padding_tokens for p in packed)
        segment_counts = {}
        contaminated = 0
        docs_per_sequence = []
        for sequence in packed:
            seen = []
            for segment in sequence.segments:
                segment_counts[segment.doc_id] = (
                    segment_counts.get(segment.doc_id, 0) + 1)
                if segment.doc_id not in seen:
                    seen.append(segment.doc_id)
                if segment.doc_id != seen[0]:
                    contaminated += segment.length
            docs_per_sequence.append(len(seen))
        segments = sum(segment_counts.values())
        reading_order = []
        reading_seen = set()
        for sequence in packed:
            for segment in sequence.segments:
                if segment.doc_id not in reading_seen:
                    reading_seen.add(segment.doc_id)
                    reading_order.append(segment.doc_id)
        declared = [d.doc_id for d in req.documents]
        return SequencePackingPlan(
            policy=policy,
            sequence_length=req.sequence_length,
            documents=len(req.documents),
            document_tokens=req.document_tokens,
            separator_tokens=req.separator_tokens_total,
            sequences=sequences,
            lower_bound_sequences=req.lower_bound_sequences,
            excess_sequences=(
                sequences - req.lower_bound_sequences),
            capacity_tokens=capacity,
            padding_tokens=padding,
            padding_fraction=padding / capacity,
            utilization=(
                (req.document_tokens
                 + req.separator_tokens_total) / capacity),
            segments=segments,
            split_documents=sum(
                1 for count in segment_counts.values()
                if count > 1),
            mean_documents_per_sequence=(
                sum(docs_per_sequence) / sequences),
            max_documents_per_sequence=max(docs_per_sequence),
            contaminated_tokens=contaminated,
            contaminated_fraction=(
                contaminated / req.document_tokens),
            full_sequences=sum(
                1 for p in packed if p.padding_tokens == 0),
            min_fill_fraction=min(
                p.used_tokens for p in packed)
            / req.sequence_length,
            order_preserved=reading_order == declared,
            placement_order_preserved=placement == declared,
            peak_open_sequences=peak_open,
            total_bin_probes=probes,
            mean_bin_probes=probes / segments,
            packed=packed,
        )

    def check(self, policy, contract):
        if not isinstance(contract, SequencePackingContract):
            raise ValueError(
                "contract must be a SequencePackingContract")
        if policy not in PACKING_POLICIES:
            raise ValueError(f"unknown policy: {policy!r}")
        try:
            plan = self.plan(policy)
        except ValueError as error:
            return SequencePackingReport(
                plan=None, policy=policy, passes=False,
                violations=(str(error),))
        violations = []
        bounds = (
            (contract.max_padding_fraction,
             plan.padding_fraction, "above",
             "padding fraction", ".3f"),
            (contract.min_utilization, plan.utilization,
             "below", "utilization", ".3f"),
            (contract.max_sequences, plan.sequences,
             "above", "sequences", "d"),
            (contract.max_excess_sequences,
             plan.excess_sequences, "above",
             "excess sequences over the lower bound", "d"),
            (contract.max_split_documents,
             plan.split_documents, "above",
             "split documents", "d"),
            (contract.max_contaminated_fraction,
             plan.contaminated_fraction, "above",
             "contaminated fraction", ".3f"),
            (contract.max_peak_open_sequences,
             plan.peak_open_sequences, "above",
             "peak open sequences", "d"),
            (contract.max_mean_bin_probes,
             plan.mean_bin_probes, "above",
             "mean bin probes", ".3f"),
        )
        for bound, value, direction, label, spec in bounds:
            if bound is None:
                continue
            broken = (
                value > bound if direction == "above"
                else value < bound)
            if broken:
                word = (
                    "exceeds" if direction == "above"
                    else "below")
                violations.append(
                    f"{label} {value:{spec}} {word} "
                    f"{bound:{spec}}")
        if (contract.require_order_preserved
                and not plan.order_preserved):
            violations.append(
                "reading order does not match the declared "
                "document order")
        if (contract.require_placement_order
                and not plan.placement_order_preserved):
            violations.append(
                "placement order does not match the "
                "declared document order")
        return SequencePackingReport(
            plan=plan, policy=policy,
            passes=not violations,
            violations=tuple(violations))

    def compare(self, contract, policies=None):
        if policies is None:
            policies = PACKING_POLICIES
        reports = tuple(
            self.check(policy, contract)
            for policy in policies)
        passing = [r for r in reports if r.passes]
        chosen = None
        if passing:
            target = contract.target_padding_fraction

            def key(report):
                distance = (
                    abs(report.plan.padding_fraction - target)
                    if target is not None else 0.0)
                return (distance, report.plan.sequences,
                        policies.index(report.policy))

            if target is None:
                chosen = passing[0].policy
            else:
                chosen = min(passing, key=key).policy
        return SequencePackingPolicyChoice(
            chosen=chosen, reports=reports)


@dataclass(frozen=True)
class PackedSegmentRecord:
    """Recorded evidence for one placed segment."""

    doc_id: str
    start_token: int
    length: int
    offset: int
    separator_after: bool | None = None

    def __post_init__(self):
        if not isinstance(self.doc_id, str) or not self.doc_id:
            raise ValueError("doc_id must be a non-empty string")
        for name in ("start_token", "length", "offset"):
            if isinstance(getattr(self, name), bool) or not (
                    isinstance(getattr(self, name), int)):
                raise ValueError(f"{name} must be an int")
        if (self.separator_after is not None
                and not isinstance(self.separator_after, bool)):
            raise ValueError("separator_after must be a bool")


@dataclass(frozen=True)
class PackedSequenceRecord:
    """Recorded evidence for one packed sequence."""

    index: int
    segments: tuple
    padding_tokens: int | None = None
    position_ids_reset: bool | None = None
    attention_isolated: bool | None = None
    padding_labels_masked: bool | None = None

    def __post_init__(self):
        if isinstance(self.index, bool) or not isinstance(
                self.index, int):
            raise ValueError("index must be an int")
        segments = tuple(self.segments)
        for segment in segments:
            if not isinstance(segment, PackedSegmentRecord):
                raise ValueError(
                    "segments must be PackedSegmentRecord "
                    "records")
        object.__setattr__(self, "segments", segments)
        if self.padding_tokens is not None:
            _check_int(
                "padding_tokens", self.padding_tokens, 0)
        for name in ("position_ids_reset",
                     "attention_isolated",
                     "padding_labels_masked"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{name} must be a bool")


@dataclass(frozen=True)
class SequencePackingFinding:
    kind: str
    sequence_index: int | None
    doc_id: str | None
    detail: str


@dataclass(frozen=True)
class SequencePackingAudit:
    verdict: str
    findings: tuple
    records_checked: int
    documents_covered: int
    tokens_covered: int


def audit_packed_sequences(
        request, records, min_records=1,
        require_complete=True,
        require_position_reset=True,
        require_attention_isolation=True):
    """Grade recorded packed sequences against a declaration."""
    if not isinstance(request, SequencePackingRequest):
        raise ValueError(
            "request must be a SequencePackingRequest")
    _check_int("min_records", min_records, 0)
    for name, value in (
            ("require_complete", require_complete),
            ("require_position_reset", require_position_reset),
            ("require_attention_isolation",
             require_attention_isolation)):
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be a bool")
    req = request
    declared = {d.doc_id: d.tokens for d in req.documents}
    records = tuple(records)
    findings = []
    evidence_incomplete = False

    def add(kind, index, doc_id, detail):
        findings.append(SequencePackingFinding(
            kind=kind, sequence_index=index, doc_id=doc_id,
            detail=detail))

    seen_indexes = set()
    coverage = {doc_id: [] for doc_id in declared}
    segment_counts = {doc_id: 0 for doc_id in declared}
    for record in records:
        if not isinstance(record, PackedSequenceRecord):
            raise ValueError(
                "records must be PackedSequenceRecord records")
        index = record.index
        if index < 0:
            add("invalid_sequence_index", index, None,
                f"sequence index {index} is negative")
            continue
        if index in seen_indexes:
            add("duplicate_sequence_index", index, None,
                "sequence recorded more than once")
            continue
        seen_indexes.add(index)
        if not record.segments:
            add("empty_sequence", index, None,
                "sequence holds no segments, its whole "
                "capacity is padding")
            continue
        expected_offset = 0
        distinct = []
        for segment in sorted(
                record.segments, key=lambda s: s.offset):
            if segment.doc_id not in distinct:
                distinct.append(segment.doc_id)
            if segment.length <= 0 or segment.start_token < 0:
                add("invalid_segment", index, segment.doc_id,
                    f"segment start {segment.start_token} "
                    f"length {segment.length} is not a "
                    "token range")
                continue
            if segment.offset != expected_offset:
                add("offset_mismatch", index, segment.doc_id,
                    f"segment recorded at offset "
                    f"{segment.offset}, tiling the sequence "
                    f"puts it at {expected_offset}")
            known = segment.doc_id in declared
            ends = False
            if not known:
                add("unknown_document", index, segment.doc_id,
                    "segment names a document that was "
                    "never declared")
            else:
                segment_counts[segment.doc_id] += 1
                end = segment.start_token + segment.length
                if end > declared[segment.doc_id]:
                    add("segment_beyond_document", index,
                        segment.doc_id,
                        f"segment reaches token {end} of a "
                        f"{declared[segment.doc_id]} token "
                        "document")
                ends = end == declared[segment.doc_id]
                coverage[segment.doc_id].append(
                    (segment.start_token,
                     min(end, declared[segment.doc_id])))
            if known and ends:
                if (req.separator_tokens > 0
                        and segment.separator_after is False):
                    add("separator_missing", index,
                        segment.doc_id,
                        "document ends with no separator "
                        "recorded after it, the next "
                        "document reads as its continuation")
                separator = req.separator_tokens
            elif segment.separator_after:
                add("spurious_separator", index,
                    segment.doc_id,
                    "separator recorded where no document "
                    "ends, it splits one document or pads "
                    "the stream with separator tokens")
                separator = req.separator_tokens
            else:
                separator = 0
            expected_offset = (
                segment.offset + segment.length + separator)
        used = expected_offset
        if used > req.sequence_length:
            add("sequence_overflow", index, None,
                f"segments and separators use {used} "
                f"tokens of a {req.sequence_length} token "
                "sequence")
        padding = req.sequence_length - used
        if (record.padding_tokens is not None
                and used <= req.sequence_length
                and record.padding_tokens != padding):
            add("padding_mismatch", index, None,
                f"claimed {record.padding_tokens} padding "
                f"tokens, tiling leaves {padding}")
        if len(distinct) > 1:
            if require_position_reset:
                if record.position_ids_reset is False:
                    add("position_not_reset", index, None,
                        "sequence holds "
                        f"{len(distinct)} documents and "
                        "position ids do not restart at "
                        "document boundaries")
                elif record.position_ids_reset is None:
                    evidence_incomplete = True
            if require_attention_isolation:
                if record.attention_isolated is False:
                    add("cross_document_attention", index,
                        None,
                        "sequence holds "
                        f"{len(distinct)} documents and "
                        "attention is not isolated across "
                        "document boundaries")
                elif record.attention_isolated is None:
                    evidence_incomplete = True
        if padding > 0:
            if record.padding_labels_masked is False:
                add("padding_labels_unmasked", index, None,
                    f"{padding} padding tokens keep their "
                    "labels, the model trains to predict "
                    "pad")
            elif record.padding_labels_masked is None:
                evidence_incomplete = True

    if not req.allow_split:
        for doc_id, count in segment_counts.items():
            if count > 1:
                add("split_not_allowed", None, doc_id,
                    f"document recorded in {count} segments "
                    "although splitting was not allowed")

    tokens_covered = 0
    documents_covered = 0
    complete_coverage = True
    for document in req.documents:
        intervals = sorted(coverage[document.doc_id])
        merged = []
        overlapped = False
        for start, end in intervals:
            if end <= start:
                continue
            if merged and start < merged[-1][1]:
                overlapped = True
            if merged and start <= merged[-1][1]:
                merged[-1] = (
                    merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        covered = sum(end - start for start, end in merged)
        tokens_covered += covered
        if covered == document.tokens:
            documents_covered += 1
        else:
            complete_coverage = False
        if overlapped:
            add("duplicate_tokens", None, document.doc_id,
                "recorded segments overlap, part of the "
                "document trains more than once")
        if not require_complete or covered == document.tokens:
            continue
        if not intervals:
            add("missing_document", None, document.doc_id,
                "no segment records this document")
        elif merged == [(0, covered)]:
            add("truncated_document", None, document.doc_id,
                f"only the first {covered} of "
                f"{document.tokens} tokens are recorded, "
                "the tail was dropped")
        else:
            add("missing_tokens", None, document.doc_id,
                f"{covered} of {document.tokens} tokens "
                "recorded with a gap in coverage")

    if findings:
        verdict = "fail"
    elif len(records) < min_records:
        verdict = "unknown"
    elif evidence_incomplete:
        verdict = "unknown"
    elif not require_complete and not complete_coverage:
        verdict = "unknown"
    else:
        verdict = "pass"
    return SequencePackingAudit(
        verdict=verdict,
        findings=tuple(findings),
        records_checked=len(records),
        documents_covered=documents_covered,
        tokens_covered=tokens_covered,
    )
