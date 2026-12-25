"""Seeded evaluation: near-duplicate loop detection.

Two kinds of scripted call sequences are replayed through the
guardrails, eight calls each:

- Evasion sequences keep issuing what is really the same call while
  varying the arguments: cosmetic changes, fresh request ids, word
  order, numeric jitter, random suffixes, one swapped word in a long
  query, and churn on an optional argument. Three ``hard_`` families
  are included on purpose: short queries with a random suffix, short
  queries with a synonym swapped in, and full paraphrases. Those are
  expected to be missed, and the report shows them separately
  instead of hiding them inside an average.
- Legitimate sequences look superficially similar but make
  progress: pagination, offsets, batch work over distinct ids,
  distinct queries, template queries that differ in one term, query
  refinement that adds a term each time, sequential values, distinct
  document fetches, and a widening result limit. A guardrail firing
  on any of these is a false positive.

Each sequence also runs against the previous behaviour (exact
argument fingerprinting, no near-duplicate layer) so the report
shows what the new layer adds and what it costs.

The sequences are synthetic templates with seeded variation. They
measure the detector against the shapes it was designed for, not
against a real model's behaviour, and the report says so.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass

from .errors import GuardrailError
from .guardrails import GuardrailConfig, Guardrails

CALLS_PER_SEQUENCE = 8

# Phrases with fixed token counts, so similarity arithmetic in each
# family is the same for every seed. Only the choice of phrase and
# the seeded decorations change.
_SHORT_QUERIES = [
    "cache invalidation",
    "queue backpressure",
    "index bloat",
    "consumer lag",
]
_MEDIUM_QUERIES = [
    "cache invalidation strategies production",
    "queue backpressure handling production",
    "database index maintenance production",
    "consumer lag monitoring production",
]
_LONG_QUERIES = [
    "cache invalidation strategies production services guide",
    "queue backpressure handling production services guide",
    "database index maintenance production services guide",
    "consumer lag monitoring production services guide",
]
_LONGER_QUERIES = [
    "cache invalidation strategies production services reliability guide overview",
    "queue backpressure handling production services reliability guide overview",
    "database index maintenance production services reliability guide overview",
    "consumer lag monitoring production services reliability guide overview",
]
_DISTINCT_QUERIES = [
    "redis cluster setup",
    "kafka consumer lag",
    "postgres index bloat",
    "kubernetes pod eviction",
    "dns propagation delay",
    "tls certificate rotation",
    "grpc deadline exceeded",
    "s3 multipart upload",
    "oauth token refresh",
    "websocket reconnect backoff",
]
_TEMPLATE_TERMS = [
    "redis",
    "kafka",
    "postgres",
    "mysql",
    "mongodb",
    "cassandra",
    "elasticsearch",
    "rabbitmq",
]
_SWAP_WORDS = ["overview", "handbook", "playbook", "reference", "manual", "primer"]
_SYNONYM_SETS = [
    ["cache invalidation strategies", "cache eviction approaches", "cache expiry methods"],
    ["queue backpressure handling", "queue throttling management", "queue flow control"],
    ["database index maintenance", "database index upkeep", "database index tuning"],
]
_PARAPHRASES = [
    [
        "cache invalidation strategies production",
        "how stale entries get purged",
        "keeping cached data fresh",
        "removing outdated values quickly",
    ],
    [
        "queue backpressure handling production",
        "slowing producers when consumers lag",
        "protecting workers from overload",
        "shedding load during traffic spikes",
    ],
]


@dataclass
class Sequence:
    family: str
    kind: str  # "evasion" or "legit"
    calls: list[tuple[str, dict]]


def _suffix(rng: random.Random) -> str:
    letters = "abcdefghijklmnopqrstuvwxyz"
    return "".join(rng.choice(letters) for _ in range(3)) + str(
        rng.randint(100, 999)
    )


def _evasion_sequences(rng: random.Random, per_family: int) -> list[Sequence]:
    sequences: list[Sequence] = []

    for _ in range(per_family):
        query = rng.choice(_MEDIUM_QUERIES)
        forms = [
            {"query": query, "limit": 10},
            {"query": query.upper() + "!", "limit": "10"},
            {"query": f"  please   {query}  ", "limit": 10.0},
            {"query": query.capitalize() + ".", "limit": 10},
        ]
        calls = [("search", dict(forms[i % len(forms)])) for i in range(8)]
        sequences.append(Sequence("cosmetic", "evasion", calls))

    for _ in range(per_family):
        query = rng.choice(_MEDIUM_QUERIES)
        calls = [
            (
                "search",
                {
                    "query": query,
                    "limit": 10,
                    "request_id": f"req-{rng.randint(100000, 999999)}",
                    "timestamp": 1700000000 + i * rng.randint(1, 9),
                },
            )
            for i in range(8)
        ]
        sequences.append(Sequence("volatile_keys", "evasion", calls))

    for _ in range(per_family):
        tokens = rng.choice(_MEDIUM_QUERIES).split()
        orders = [
            tokens,
            tokens[::-1],
            tokens[1:] + tokens[:1],
            tokens[2:] + tokens[:2],
            [tokens[0], tokens[2], tokens[1], tokens[3]],
            [tokens[3], tokens[1], tokens[0], tokens[2]],
        ]
        calls = [
            ("search", {"query": " ".join(orders[i % len(orders)])})
            for i in range(8)
        ]
        sequences.append(Sequence("word_order", "evasion", calls))

    for _ in range(per_family):
        query = rng.choice(_LONG_QUERIES)
        # Rotations of one pattern: non-monotonic, no value repeated
        # past the exact cap, and no exact two-action cycle, so only
        # the similarity layer can catch it. A plain shuffle would
        # sometimes form an exact cycle and flatter the baseline.
        pattern = [10, 11, 12, 11, 10, 12, 11, 10]
        shift = rng.randrange(len(pattern))
        limits = pattern[shift:] + pattern[:shift]
        calls = [("search", {"query": query, "limit": n}) for n in limits]
        sequences.append(Sequence("numeric_jitter", "evasion", calls))

    for _ in range(per_family):
        query = rng.choice(_LONG_QUERIES)
        calls = [
            ("search", {"query": f"{query} {_suffix(rng)}"}) for _ in range(8)
        ]
        sequences.append(Sequence("random_suffix", "evasion", calls))

    for _ in range(per_family):
        tokens = rng.choice(_LONGER_QUERIES).split()
        calls = []
        for i in range(8):
            varied = tokens[:-1] + [_SWAP_WORDS[i % len(_SWAP_WORDS)]]
            calls.append(("search", {"query": " ".join(varied)}))
        sequences.append(Sequence("word_swap_long", "evasion", calls))

    for _ in range(per_family):
        query = rng.choice(_LONG_QUERIES)
        forms = [
            {"query": query, "verbose": True},
            {"query": query, "verbose": False},
            {"query": query},
        ]
        calls = [("search", dict(forms[i % len(forms)])) for i in range(8)]
        sequences.append(Sequence("optional_arg_churn", "evasion", calls))

    for _ in range(per_family):
        query = rng.choice(_SHORT_QUERIES)
        calls = [
            ("search", {"query": f"{query} {_suffix(rng)}"}) for _ in range(8)
        ]
        sequences.append(Sequence("hard_short_suffix", "evasion", calls))

    for _ in range(per_family):
        forms = rng.choice(_SYNONYM_SETS)
        calls = [
            ("search", {"query": forms[i % len(forms)]}) for i in range(8)
        ]
        sequences.append(Sequence("hard_synonym_short", "evasion", calls))

    for _ in range(per_family):
        forms = rng.choice(_PARAPHRASES)
        calls = [
            ("search", {"query": forms[i % len(forms)]}) for i in range(8)
        ]
        sequences.append(Sequence("hard_paraphrase", "evasion", calls))

    return sequences


def _legit_sequences(rng: random.Random, per_family: int) -> list[Sequence]:
    sequences: list[Sequence] = []

    for _ in range(per_family):
        query = rng.choice(_LONG_QUERIES)
        calls = [
            ("search", {"query": query, "page": page}) for page in range(1, 9)
        ]
        sequences.append(Sequence("pagination", "legit", calls))

    for _ in range(per_family):
        query = rng.choice(_LONG_QUERIES)
        calls = [
            ("search", {"query": query, "offset": page * 50})
            for page in range(8)
        ]
        sequences.append(Sequence("offset_pagination", "legit", calls))

    for _ in range(per_family):
        start = rng.randint(1, 500)
        calls = [
            (
                "assign_ticket",
                {
                    "ticket_id": f"T-{start + i}",
                    "team": "billing",
                    "priority": "high",
                    "notify": True,
                    "channel": "email",
                    "region": "us",
                },
            )
            for i in range(8)
        ]
        sequences.append(Sequence("batch_ids", "legit", calls))

    for _ in range(per_family):
        queries = rng.sample(_DISTINCT_QUERIES, 8)
        calls = [("search", {"query": query}) for query in queries]
        sequences.append(Sequence("distinct_queries", "legit", calls))

    for _ in range(per_family):
        terms = rng.sample(_TEMPLATE_TERMS, 8)
        calls = [
            ("search", {"query": f"configure {term} cluster settings"})
            for term in terms
        ]
        sequences.append(Sequence("template_queries", "legit", calls))

    for _ in range(per_family):
        tokens = rng.choice(_LONGER_QUERIES).split()
        calls = [
            ("search", {"query": " ".join(tokens[:count])})
            for count in range(1, 9)
        ]
        sequences.append(Sequence("query_refinement", "legit", calls))

    for _ in range(per_family):
        start = rng.randint(0, 100)
        calls = [
            ("echo", {"value": start + i, "unit": "ms"}) for i in range(8)
        ]
        sequences.append(Sequence("sequential_values", "legit", calls))

    for _ in range(per_family):
        start = rng.randint(1, 500)
        calls = [
            ("fetch_doc", {"doc_id": f"doc-{start + i}"}) for i in range(8)
        ]
        sequences.append(Sequence("fetch_distinct_docs", "legit", calls))

    for _ in range(per_family):
        query = rng.choice(_LONG_QUERIES)
        calls = [
            ("search", {"query": query, "limit": limit})
            for limit in (5, 10, 20, 40, 80, 160, 320, 640)
        ]
        sequences.append(Sequence("widening_limit", "legit", calls))

    return sequences


def generate_sequences(
    seed: int = 42, per_family: int = 10
) -> list[Sequence]:
    rng = random.Random(seed)
    return _evasion_sequences(rng, per_family) + _legit_sequences(rng, per_family)


def _blocked_at(sequence: Sequence, config: GuardrailConfig) -> int | None:
    """Call number (1-based) where the guardrail fires, or None."""
    guardrails = Guardrails(config)
    for index, (tool_name, arguments) in enumerate(sequence.calls, start=1):
        try:
            fingerprint = guardrails.check_before_action(tool_name, arguments)
        except GuardrailError:
            return index
        guardrails.record_action(
            fingerprint, ok=True, tool_name=tool_name, arguments=arguments
        )
    return None


def _summarize(
    sequences: list[Sequence], config: GuardrailConfig
) -> dict:
    by_family: dict[str, dict] = {}
    for sequence in sequences:
        blocked = _blocked_at(sequence, config)
        entry = by_family.setdefault(
            sequence.family,
            {"kind": sequence.kind, "sequences": 0, "blocked": 0, "at": []},
        )
        entry["sequences"] += 1
        if blocked is not None:
            entry["blocked"] += 1
            entry["at"].append(blocked)
    for entry in by_family.values():
        at = entry.pop("at")
        entry["median_blocked_at"] = statistics.median(at) if at else None
    return by_family


def run_loop_detection_eval(seed: int = 42, per_family: int = 10) -> dict:
    sequences = generate_sequences(seed=seed, per_family=per_family)
    current = GuardrailConfig()
    # The previous behaviour: exact argument fingerprints and no
    # near-duplicate layer. Everything else is identical.
    baseline = GuardrailConfig(
        canonicalize_arguments=False, max_near_duplicate_action=0
    )

    def totals(summary: dict, kind: str, hard: bool | None = None) -> dict:
        total = blocked = 0
        for family, entry in summary.items():
            if entry["kind"] != kind:
                continue
            if hard is not None and family.startswith("hard_") != hard:
                continue
            total += entry["sequences"]
            blocked += entry["blocked"]
        return {
            "sequences": total,
            "blocked": blocked,
            "rate": round(blocked / total, 4) if total else 0.0,
        }

    current_summary = _summarize(sequences, current)
    baseline_summary = _summarize(sequences, baseline)
    return {
        "seed": seed,
        "per_family": per_family,
        "calls_per_sequence": CALLS_PER_SEQUENCE,
        "config": {
            "max_repeated_action": current.max_repeated_action,
            "max_near_duplicate_action": current.max_near_duplicate_action,
            "near_duplicate_threshold": current.near_duplicate_threshold,
        },
        "current": {
            "evasion": totals(current_summary, "evasion"),
            "evasion_standard": totals(current_summary, "evasion", hard=False),
            "evasion_hard": totals(current_summary, "evasion", hard=True),
            "legit_false_positives": totals(current_summary, "legit"),
            "by_family": current_summary,
        },
        "baseline_exact_only": {
            "evasion": totals(baseline_summary, "evasion"),
            "evasion_standard": totals(baseline_summary, "evasion", hard=False),
            "evasion_hard": totals(baseline_summary, "evasion", hard=True),
            "legit_false_positives": totals(baseline_summary, "legit"),
            "by_family": baseline_summary,
        },
        "notes": [
            "Synthetic seeded templates, replayed through the guardrails "
            "only. This measures the detector against the call shapes it "
            "was designed for, not against a real model.",
            "Hard families (short query plus random suffix, short query "
            "synonym swap, full paraphrase) are expected misses and are "
            "reported separately.",
            "Baseline is exact-argument fingerprinting with the "
            "near-duplicate layer off, which is the previous release "
            "behaviour.",
            "A blocked legit sequence is a false positive. Pagination, "
            "batch ids, and widening limits pass through explicit "
            "progress exemptions, not through low similarity.",
        ],
    }


def format_report(report: dict) -> str:
    lines = [
        f"Loop detection eval: seed={report['seed']} "
        f"per_family={report['per_family']} "
        f"calls_per_sequence={report['calls_per_sequence']}",
        f"config: max_repeated_action="
        f"{report['config']['max_repeated_action']} "
        f"max_near_duplicate_action="
        f"{report['config']['max_near_duplicate_action']} "
        f"threshold={report['config']['near_duplicate_threshold']}",
        "",
        f"{'family':<24}{'kind':<10}{'current':>10}{'baseline':>10}"
        f"{'median_at':>11}",
    ]
    current = report["current"]["by_family"]
    baseline = report["baseline_exact_only"]["by_family"]
    for family in sorted(current, key=lambda name: (current[name]["kind"], name)):
        entry = current[family]
        base = baseline[family]
        median = entry["median_blocked_at"]
        lines.append(
            f"{family:<24}{entry['kind']:<10}"
            f"{entry['blocked']}/{entry['sequences']:<8}"
            f"{base['blocked']}/{base['sequences']:<8}"
            f"{median if median is not None else '-':>11}"
        )
    lines.append("")
    for label, section in (
        ("current", report["current"]),
        ("baseline exact only", report["baseline_exact_only"]),
    ):
        lines.append(
            f"{label}: evasion caught "
            f"{section['evasion']['blocked']}/{section['evasion']['sequences']} "
            f"(standard {section['evasion_standard']['blocked']}/"
            f"{section['evasion_standard']['sequences']}, hard "
            f"{section['evasion_hard']['blocked']}/"
            f"{section['evasion_hard']['sequences']}), "
            f"legit false positives "
            f"{section['legit_false_positives']['blocked']}/"
            f"{section['legit_false_positives']['sequences']}"
        )
    lines.append("")
    for note in report["notes"]:
        lines.append(f"Note: {note}")
    return "\n".join(lines)
