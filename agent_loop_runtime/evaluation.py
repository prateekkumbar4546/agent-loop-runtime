"""Seeded evaluation: full loop versus single-shot.

Definitions, kept explicit because the comparison is only meaningful
with them stated:

- Loop: the AgentLoop runtime with tools, observations, reflection,
  budgets, and guardrails. The model is the deterministic rule-based
  policy from examples.py.
- Single-shot: one model call. The input data is visible, but there
  are no tools, no observations, and no chance to validate or revise.
  Its heuristics are written out below, not hidden.

Both sides are scored against the same reference definitions in
examples.py. The mock tools encode the task rules, so this eval
measures loop mechanics (inspect, act, observe, validate, revise)
against one-pass guessing. It does not measure language model quality,
and the report says so. The loop also costs more steps and tokens;
that tradeoff is reported next to the scores, not buried.
"""

from __future__ import annotations

import copy
import random
import re
from dataclasses import dataclass

from .budgets import Budget
from .examples import (
    DEFAULT_CORPUS,
    ExampleBundle,
    classify_ticket_text,
    expected_clean_rows,
    make_data_cleaning,
    make_research,
    make_ticket_triage,
    relevant_doc_ids,
)
from .mock_model import COST_PER_TOKEN_USD
from .runtime import AgentLoop

SINGLE_SHOT_TOKENS = 150


@dataclass
class TaskOutcome:
    family: str
    score: float
    steps: int
    tokens: int
    cost_usd: float
    status: str


def _row_score(actual: list[dict], expected: list[dict]) -> float:
    if not expected and not actual:
        return 1.0
    correct = sum(1 for row in expected if row in actual)
    return correct / max(len(expected), len(actual))


def _citation_score(cited: list[str], relevant: list[str]) -> float:
    if not relevant:
        return 1.0 if not cited else 0.0
    if not cited:
        return 0.0
    hits = len(set(cited) & set(relevant))
    precision = hits / len(set(cited))
    recall = hits / len(set(relevant))
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _cited_ids(answer: str | None, corpus: list[dict]) -> list[str]:
    if not answer:
        return []
    return [doc["id"] for doc in corpus if doc["id"] in answer]


# ---------------------------------------------------------------------------
# Single-shot heuristics: one pass over visible input, no tools.
# ---------------------------------------------------------------------------

def single_shot(bundle: ExampleBundle) -> tuple[float, str]:
    """Return (score, answer) for the one-call baseline."""
    if bundle.family == "data_cleaning":
        rows = bundle.metadata["original_rows"]
        # One-pass transform: dedupe and normalize the obvious fields,
        # but with no inspection or validation step it keeps rows that
        # should be dropped (missing id or email, unparseable age).
        seen: set = set()
        guessed = []
        for row in rows:
            if row.get("id") is not None and row.get("id") in seen:
                continue
            seen.add(row.get("id"))
            age = row.get("age")
            if isinstance(age, str) and age.strip().isdigit():
                age = int(age.strip())
            guessed.append(
                {
                    "id": row.get("id"),
                    "name": str(row.get("name") or "").strip(),
                    "email": str(row.get("email") or "").strip().lower(),
                    "age": age,
                }
            )
        expected = expected_clean_rows(rows)
        return _row_score(guessed, expected), f"cleaned dataset: {len(guessed)} rows"

    if bundle.family == "research_synthesis":
        corpus = bundle.metadata["corpus"]
        query = bundle.metadata["query"]
        # One-pass guess: cite the single best title match, never fetch.
        query_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
        best_id, best_hits = None, 0
        for doc in corpus:
            hits = len(query_terms & set(re.findall(r"[a-z0-9]+", doc["title"].lower())))
            if hits > best_hits:
                best_id, best_hits = doc["id"], hits
        cited = [best_id] if best_id else []
        answer = (
            f"Synthesis based on {best_id}." if best_id
            else f"No relevant documents found for: {query}"
        )
        return _citation_score(cited, relevant_doc_ids(corpus, query)), answer

    if bundle.family == "ticket_triage":
        tickets = bundle.metadata["original_tickets"]
        # One-pass guess: classify from the subject line only.
        correct = 0
        for ticket in tickets:
            _, guessed_team, _ = classify_ticket_text(ticket["subject"], "")
            _, expected_team, _ = classify_ticket_text(ticket["subject"], ticket["body"])
            if guessed_team == expected_team:
                correct += 1
        score = correct / len(tickets) if tickets else 1.0
        return score, f"triaged {len(tickets)}/{len(tickets)} tickets"

    raise ValueError(f"unknown family: {bundle.family}")


def loop_outcome(bundle: ExampleBundle) -> TaskOutcome:
    loop = AgentLoop(
        model=bundle.model,
        registry=bundle.registry,
        budget=Budget(max_steps=30, max_tokens=20000, max_cost_usd=1.0, max_seconds=60.0),
    )
    result = loop.run(bundle.task)

    if bundle.family == "data_cleaning":
        expected = expected_clean_rows(bundle.metadata["original_rows"])
        score = _row_score(bundle.state["rows"], expected)
    elif bundle.family == "research_synthesis":
        corpus = bundle.metadata["corpus"]
        cited = _cited_ids(result.answer, corpus)
        score = _citation_score(
            cited, relevant_doc_ids(corpus, bundle.metadata["query"])
        )
    elif bundle.family == "ticket_triage":
        correct = 0
        for ticket in bundle.state["tickets"]:
            _, expected_team, _ = classify_ticket_text(ticket["subject"], ticket["body"])
            if ticket["team"] == expected_team:
                correct += 1
        total = len(bundle.state["tickets"])
        score = correct / total if total else 1.0
    else:
        raise ValueError(f"unknown family: {bundle.family}")

    return TaskOutcome(
        family=bundle.family,
        score=score,
        steps=result.usage.steps,
        tokens=result.usage.tokens,
        cost_usd=result.usage.cost_usd,
        status=result.status,
    )


# ---------------------------------------------------------------------------
# Seeded task generation
# ---------------------------------------------------------------------------

_PEOPLE = [
    ("Ada Lovelace", "ada"), ("Alan Turing", "alan"), ("Grace Hopper", "grace"),
    ("Edsger Dijkstra", "edsger"), ("Katherine Johnson", "katherine"),
    ("Donald Knuth", "donald"), ("Barbara Liskov", "barbara"),
    ("Leslie Lamport", "leslie"), ("Radia Perlman", "radia"),
    ("Tim Berners", "tim"), ("Margaret Hamilton", "margaret"),
    ("Dennis Ritchie", "dennis"),
]

_QUERIES = [
    "cache invalidation",
    "retry budget during outage",
    "queue backpressure",
    "database index writes",
    "sharding key writes",
    "cache retry load",
    "index cache queue",
    "quantum gardening tips",
]

_TICKET_POOL = [
    {"subject": "Charged twice", "body": "My invoice shows a double charge, please refund."},
    {"subject": "Help needed", "body": "My invoice is wrong and the payment failed."},
    {"subject": "Cannot log in", "body": "Password reset link expired, locked out."},
    {"subject": "Question", "body": "I am locked out and my password does not work."},
    {"subject": "Site down", "body": "Production outage, every request returns an error."},
    {"subject": "Urgent", "body": "There is an outage and customers see an error page."},
    {"subject": "Dark mode please", "body": "Feature request: add a dark mode theme."},
    {"subject": "Idea", "body": "Feature request: would like saved filters."},
    {"subject": "Thanks", "body": "Everything works now, closing this."},
]


def generate_tasks(seed: int = 42, tasks_per_family: int = 10) -> list[ExampleBundle]:
    rng = random.Random(seed)
    bundles: list[ExampleBundle] = []

    for _ in range(tasks_per_family):
        people = rng.sample(_PEOPLE, rng.randint(4, 7))
        rows = []
        for index, (name, handle) in enumerate(people, start=1):
            row = {
                "id": index,
                "name": f"  {name} " if rng.random() < 0.4 else name,
                "email": (
                    f"{handle.upper()}@Example.COM"
                    if rng.random() < 0.4
                    else f"{handle}@example.com"
                ),
                "age": str(rng.randint(25, 90)) if rng.random() < 0.5 else rng.randint(25, 90),
            }
            rows.append(row)
        if rng.random() < 0.25:
            # Unparseable age: the loop flags it and scores partially.
            rows[rng.randrange(len(rows))]["age"] = "unknown"
        for _ in range(rng.randint(0, 2)):
            rows.append(copy.deepcopy(rng.choice(rows)))
        if rng.random() < 0.5:
            rows.append({"id": None, "name": "No Identifier",
                         "email": "noid@example.com", "age": 20})
        if rng.random() < 0.5:
            rows.append({"id": 99, "name": "No Email", "email": "", "age": 30})
        rng.shuffle(rows)
        bundles.append(make_data_cleaning(rows))

    for _ in range(tasks_per_family):
        bundles.append(make_research(DEFAULT_CORPUS, rng.choice(_QUERIES)))

    for _ in range(tasks_per_family):
        chosen = rng.sample(_TICKET_POOL, rng.randint(3, 5))
        tickets = [
            {"id": f"T-{index}", **copy.deepcopy(ticket)}
            for index, ticket in enumerate(chosen, start=1)
        ]
        bundles.append(make_ticket_triage(tickets))

    return bundles


def _summarize(outcomes: list[TaskOutcome]) -> dict:
    count = len(outcomes)
    if count == 0:
        return {"tasks": 0}
    return {
        "tasks": count,
        "mean_score": round(sum(o.score for o in outcomes) / count, 4),
        "perfect_rate": round(sum(1 for o in outcomes if o.score == 1.0) / count, 4),
        "mean_steps": round(sum(o.steps for o in outcomes) / count, 2),
        "mean_tokens": round(sum(o.tokens for o in outcomes) / count, 1),
        "mean_cost_usd": round(sum(o.cost_usd for o in outcomes) / count, 6),
        "failures": sum(1 for o in outcomes if o.status != "success"),
    }


def run_eval(seed: int = 42, tasks_per_family: int = 10) -> dict:
    """Run both sides on identical seeded tasks.

    Each bundle is used once by the loop; the single-shot side reads
    the pristine metadata snapshot, so tool mutations cannot leak
    into the baseline.
    """
    bundles = generate_tasks(seed=seed, tasks_per_family=tasks_per_family)
    loop_results: list[TaskOutcome] = []
    single_results: list[TaskOutcome] = []
    for bundle in bundles:
        score, _answer = single_shot(bundle)
        single_results.append(
            TaskOutcome(
                family=bundle.family,
                score=score,
                steps=1,
                tokens=SINGLE_SHOT_TOKENS,
                cost_usd=round(SINGLE_SHOT_TOKENS * COST_PER_TOKEN_USD, 10),
                status="success",
            )
        )
        loop_results.append(loop_outcome(bundle))

    families = sorted({bundle.family for bundle in bundles})
    return {
        "seed": seed,
        "tasks_per_family": tasks_per_family,
        "total_tasks": len(bundles),
        "overall": {
            "loop": _summarize(loop_results),
            "single_shot": _summarize(single_results),
        },
        "by_family": {
            family: {
                "loop": _summarize([o for o in loop_results if o.family == family]),
                "single_shot": _summarize(
                    [o for o in single_results if o.family == family]
                ),
            }
            for family in families
        },
        "notes": [
            "Mock tools encode the task rules; this measures loop mechanics, not model quality.",
            "Single-shot heuristics encode assumed one-pass error modes: no validation "
            "drops in data cleaning, one title-match citation in research, "
            "subject-line-only triage. They are assumptions, not measured model behavior.",
            "Loop scores below 1.0 come from unparseable ages and the two-document fetch cap.",
            "The loop uses more steps and tokens on every family; the score gain is not free.",
        ],
    }


def format_report(report: dict) -> str:
    lines = [
        f"Seeded eval: seed={report['seed']} "
        f"tasks={report['total_tasks']} "
        f"({report['tasks_per_family']} per family)",
        "",
        f"{'scope':<22}{'side':<14}{'score':>8}{'perfect':>9}"
        f"{'steps':>8}{'tokens':>9}{'cost_usd':>11}{'failed':>8}",
    ]

    def row(scope: str, side: str, summary: dict) -> str:
        return (
            f"{scope:<22}{side:<14}{summary['mean_score']:>8.4f}"
            f"{summary['perfect_rate']:>9.4f}{summary['mean_steps']:>8.2f}"
            f"{summary['mean_tokens']:>9.1f}{summary['mean_cost_usd']:>11.6f}"
            f"{summary['failures']:>8d}"
        )

    for side in ("loop", "single_shot"):
        lines.append(row("overall", side, report["overall"][side]))
    for family, sides in report["by_family"].items():
        for side in ("loop", "single_shot"):
            lines.append(row(family, side, sides[side]))
    lines.append("")
    for note in report["notes"]:
        lines.append(f"Note: {note}")
    return "\n".join(lines)
