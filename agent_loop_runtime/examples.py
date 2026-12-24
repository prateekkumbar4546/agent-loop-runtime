"""Three example tasks with mock tools and deterministic models.

Each factory returns an ExampleBundle: a task string, a fresh tool
registry, a history-driven model, and the mutable state the tools act
on. Factories build fresh state on every call, which is what makes
trace replay and seeded evaluation possible: build the same bundle
twice and the second registry replays the first run exactly.

The models are deliberately simple rule-based policies. They show the
shape of the loop (inspect before acting, react to observations,
validate before finishing) without pretending to be a language model.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field
from typing import Any

from .mock_model import DeterministicMockModel
from .runtime import Action, HistoryEntry, Plan
from .tools import ToolRegistry, ToolSpec

EMPTY_PARAMS = {"type": "object", "properties": {}, "additionalProperties": False}


@dataclass
class ExampleBundle:
    family: str
    task: str
    registry: ToolRegistry
    model: DeterministicMockModel
    state: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


def _last_output(history: list[HistoryEntry], tool_name: str) -> Any:
    for entry in reversed(history):
        if entry.action.tool_name == tool_name and entry.observation.ok:
            return entry.observation.output
    return None


def _called(history: list[HistoryEntry], tool_name: str) -> bool:
    return any(entry.action.tool_name == tool_name for entry in history)


# ---------------------------------------------------------------------------
# Data cleaning
# ---------------------------------------------------------------------------

DEFAULT_ROWS = [
    {"id": 1, "name": "  Ada Lovelace ", "email": "ADA@Example.COM", "age": "36"},
    {"id": 2, "name": "Alan Turing", "email": "alan@example.com", "age": 41},
    {"id": 1, "name": "Ada Lovelace", "email": "ada@example.com", "age": 36},
    {"id": 3, "name": " Grace Hopper", "email": "grace@example.com", "age": "85"},
    {"id": None, "name": "No Identifier", "email": "noid@example.com", "age": 20},
    {"id": 4, "name": "Edsger Dijkstra", "email": "", "age": 72},
    {"id": 5, "name": "Katherine Johnson", "email": "katherine@example.com", "age": "101"},
]


def expected_clean_rows(rows: list[dict]) -> list[dict]:
    """Reference definition of clean: dedupe by id, trim, lower email,
    integer age, drop rows missing id or email, sort by id. Rows whose
    age cannot be parsed are dropped here; the tools leave them in
    place and validation flags them, which is why such tasks score
    partially instead of fully."""
    seen: set = set()
    cleaned = []
    for row in rows:
        row_id = row.get("id")
        email = str(row.get("email") or "").strip().lower()
        if row_id is None or not email or row_id in seen:
            continue
        seen.add(row_id)
        try:
            age = int(row.get("age"))
        except (TypeError, ValueError):
            continue
        cleaned.append(
            {
                "id": row_id,
                "name": str(row.get("name") or "").strip(),
                "email": email,
                "age": age,
            }
        )
    return sorted(cleaned, key=lambda item: item["id"])


class DataCleaningModel(DeterministicMockModel):
    plan_steps = ["inspect rows", "dedupe by id", "normalize fields", "validate"]

    def act(self, task: str, plan: Plan, history: list[HistoryEntry]) -> Action:
        if not _called(history, "inspect_rows"):
            return self.tool_action("inspect_rows", rationale="look before editing")
        if not _called(history, "dedupe_rows"):
            return self.tool_action("dedupe_rows", {"key": "id"})
        if not _called(history, "normalize_rows"):
            return self.tool_action("normalize_rows")
        validation = _last_output(history, "validate_rows")
        if validation is None:
            return self.tool_action("validate_rows")
        if validation["clean"]:
            return self.finish_action(
                f"cleaned dataset: {validation['row_count']} rows, validation passed"
            )
        return self.finish_action(
            f"cleaning incomplete: {validation['row_count']} rows, "
            f"issues: {'; '.join(validation['issues'])}"
        )


def make_data_cleaning(rows: list[dict] | None = None) -> ExampleBundle:
    state = {"rows": copy.deepcopy(rows if rows is not None else DEFAULT_ROWS)}
    registry = ToolRegistry()

    def inspect_rows() -> dict:
        rows_now = state["rows"]
        ids = [row.get("id") for row in rows_now if row.get("id") is not None]
        return {
            "row_count": len(rows_now),
            "duplicate_ids": sorted({i for i in ids if ids.count(i) > 1}),
            "missing_id": sum(1 for row in rows_now if row.get("id") is None),
            "missing_email": sum(
                1 for row in rows_now if not str(row.get("email") or "").strip()
            ),
        }

    def dedupe_rows(key: str) -> dict:
        seen: set = set()
        kept = []
        for row in state["rows"]:
            value = row.get(key)
            if value is not None:
                if value in seen:
                    continue
                seen.add(value)
            kept.append(row)
        removed = len(state["rows"]) - len(kept)
        state["rows"] = kept
        return {"removed": removed, "row_count": len(kept)}

    def normalize_rows() -> dict:
        kept = []
        for row in state["rows"]:
            email = str(row.get("email") or "").strip().lower()
            if row.get("id") is None or not email:
                continue
            age = row.get("age")
            if isinstance(age, str) and age.strip().isdigit():
                age = int(age.strip())
            kept.append(
                {
                    "id": row["id"],
                    "name": str(row.get("name") or "").strip(),
                    "email": email,
                    "age": age,
                }
            )
        state["rows"] = sorted(kept, key=lambda item: item["id"])
        return {"row_count": len(kept)}

    def validate_rows() -> dict:
        issues = []
        ids = [row.get("id") for row in state["rows"]]
        if len(ids) != len(set(ids)):
            issues.append("duplicate ids remain")
        for row in state["rows"]:
            if row.get("id") is None:
                issues.append("row missing id")
            if not str(row.get("email") or "").strip():
                issues.append(f"row {row.get('id')} missing email")
            if row.get("email") != str(row.get("email") or "").strip().lower():
                issues.append(f"row {row.get('id')} email not normalized")
            if not isinstance(row.get("age"), int) or isinstance(row.get("age"), bool):
                issues.append(f"row {row.get('id')} age is not an integer")
            if row.get("name") != str(row.get("name") or "").strip():
                issues.append(f"row {row.get('id')} name not trimmed")
        return {
            "clean": not issues,
            "row_count": len(state["rows"]),
            "issues": sorted(set(issues)),
        }

    registry.register(ToolSpec("inspect_rows", "Summarize row problems.", EMPTY_PARAMS, inspect_rows, tokens_per_call=20))
    registry.register(
        ToolSpec(
            "dedupe_rows",
            "Remove duplicate rows by key, keeping the first.",
            {
                "type": "object",
                "properties": {"key": {"type": "string", "minLength": 1}},
                "required": ["key"],
                "additionalProperties": False,
            },
            dedupe_rows,
            tokens_per_call=20,
        )
    )
    registry.register(ToolSpec("normalize_rows", "Trim names, lower emails, parse ages, drop unusable rows.", EMPTY_PARAMS, normalize_rows, tokens_per_call=20))
    registry.register(ToolSpec("validate_rows", "Check the dataset against the cleaning rules.", EMPTY_PARAMS, validate_rows, tokens_per_call=20))

    return ExampleBundle(
        family="data_cleaning",
        task="Clean the customer dataset: dedupe, normalize, and validate.",
        registry=registry,
        model=DataCleaningModel(),
        state=state,
        metadata={"original_rows": copy.deepcopy(state["rows"])},
    )


# ---------------------------------------------------------------------------
# Research synthesis with mock search tools
# ---------------------------------------------------------------------------

DEFAULT_CORPUS = [
    {"id": "doc-cache", "title": "Cache invalidation basics",
     "text": "Cache invalidation is hard because stale entries must expire. "
             "Write-through caches update the cache on every write."},
    {"id": "doc-queue", "title": "Queue backpressure",
     "text": "Backpressure protects consumers when producers outpace them. "
             "Bounded queues surface overload early."},
    {"id": "doc-index", "title": "Database index tradeoffs",
     "text": "Indexes speed reads and slow writes. A composite index helps "
             "queries that filter on its leading columns."},
    {"id": "doc-retry", "title": "Retry budgets",
     "text": "Retries amplify load during outages. A retry budget caps "
             "extra attempts as a fraction of normal traffic."},
    {"id": "doc-shard", "title": "Sharding keys",
     "text": "A good sharding key spreads writes evenly. Hot partitions "
             "appear when one key dominates traffic."},
]

_STOPWORDS = {"the", "a", "an", "of", "on", "in", "to", "and", "or", "how", "what", "why"}


def _terms(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in _STOPWORDS}


def relevant_doc_ids(corpus: list[dict], query: str) -> list[str]:
    """Reference relevance: title or text shares a query term."""
    query_terms = _terms(query)
    return [
        doc["id"]
        for doc in corpus
        if query_terms & _terms(doc["title"] + " " + doc["text"])
    ]


class ResearchModel(DeterministicMockModel):
    plan_steps = ["search the corpus", "fetch top documents", "synthesize with citations"]

    def __init__(self, query: str, max_fetch: int = 2):
        self.query = query
        self.max_fetch = max_fetch

    def act(self, task: str, plan: Plan, history: list[HistoryEntry]) -> Action:
        search = _last_output(history, "search_docs")
        if search is None:
            return self.tool_action("search_docs", {"query": self.query, "limit": 3})
        fetched = [
            entry.observation.output
            for entry in history
            if entry.action.tool_name == "fetch_doc" and entry.observation.ok
        ]
        fetched_ids = {doc["id"] for doc in fetched}
        remaining = [hit for hit in search["hits"] if hit["id"] not in fetched_ids]
        if remaining and len(fetched) < self.max_fetch:
            return self.tool_action("fetch_doc", {"doc_id": remaining[0]["id"]})
        if not fetched:
            return self.finish_action(
                f"No relevant documents found for: {self.query}"
            )
        citations = ", ".join(doc["id"] for doc in fetched)
        snippets = " ".join(doc["text"].split(".")[0] + "." for doc in fetched)
        return self.finish_action(f"Synthesis based on {citations}: {snippets}")


def make_research(
    corpus: list[dict] | None = None, query: str = "cache invalidation"
) -> ExampleBundle:
    docs = copy.deepcopy(corpus if corpus is not None else DEFAULT_CORPUS)
    state = {"corpus": docs, "fetched": []}
    registry = ToolRegistry()

    def search_docs(query: str, limit: int = 3) -> dict:
        query_terms = _terms(query)
        scored = []
        for doc in docs:
            title_hits = len(query_terms & _terms(doc["title"]))
            text_hits = len(query_terms & _terms(doc["text"]))
            score = 2 * title_hits + text_hits
            if score > 0:
                scored.append({"id": doc["id"], "title": doc["title"], "score": score})
        scored.sort(key=lambda hit: (-hit["score"], hit["id"]))
        return {"query": query, "hits": scored[:limit]}

    def fetch_doc(doc_id: str) -> dict:
        for doc in docs:
            if doc["id"] == doc_id:
                state["fetched"].append(doc_id)
                return copy.deepcopy(doc)
        raise ValueError(f"no such document: {doc_id}")

    registry.register(
        ToolSpec(
            "search_docs",
            "Keyword search over the document corpus.",
            {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 1},
                    "limit": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            search_docs,
            tokens_per_call=25,
        )
    )
    registry.register(
        ToolSpec(
            "fetch_doc",
            "Fetch one document by id.",
            {
                "type": "object",
                "properties": {"doc_id": {"type": "string", "minLength": 1}},
                "required": ["doc_id"],
                "additionalProperties": False,
            },
            fetch_doc,
            tokens_per_call=25,
        )
    )

    return ExampleBundle(
        family="research_synthesis",
        task=f"Research and synthesize an answer about: {query}",
        registry=registry,
        model=ResearchModel(query),
        state=state,
        metadata={"query": query, "corpus": copy.deepcopy(docs)},
    )


# ---------------------------------------------------------------------------
# Ticket triage
# ---------------------------------------------------------------------------

DEFAULT_TICKETS = [
    {"id": "T-1", "subject": "Charged twice", "body": "My invoice shows a double charge and I want a refund."},
    {"id": "T-2", "subject": "Cannot log in", "body": "Password reset link expired, locked out of my account."},
    {"id": "T-3", "subject": "Site down", "body": "Production outage, every request returns an error."},
    {"id": "T-4", "subject": "Dark mode please", "body": "Feature request: add a dark mode theme option."},
]

_CATEGORY_RULES = [
    ("billing", "billing-team", ("invoice", "charge", "refund", "billing", "payment")),
    ("account", "account-team", ("password", "log in", "locked out", "account access")),
    ("incident", "oncall-team", ("outage", "site down", "production down", "error")),
    ("feature", "product-team", ("feature request", "dark mode", "add a", "would like")),
]
TEAMS = [team for _, team, _ in _CATEGORY_RULES] + ["support-team"]


def classify_ticket_text(subject: str, body: str) -> tuple[str, str, str]:
    """Reference rules: returns (category, team, priority)."""
    text = f"{subject} {body}".lower()
    for category, team, keywords in _CATEGORY_RULES:
        if any(keyword in text for keyword in keywords):
            priority = "high" if category == "incident" else "normal"
            return category, team, priority
    return "general", "support-team", "low"


class TicketTriageModel(DeterministicMockModel):
    plan_steps = ["list tickets", "classify each ticket", "assign each ticket", "validate"]

    def act(self, task: str, plan: Plan, history: list[HistoryEntry]) -> Action:
        listing = _last_output(history, "list_tickets")
        if listing is None:
            return self.tool_action("list_tickets")
        ticket_ids = [ticket["id"] for ticket in listing["tickets"]]
        classified = {}
        assigned = set()
        for entry in history:
            if not entry.observation.ok:
                continue
            if entry.action.tool_name == "classify_ticket":
                classified[entry.observation.output["id"]] = entry.observation.output
            elif entry.action.tool_name == "assign_ticket":
                assigned.add(entry.observation.output["id"])
        for ticket_id in ticket_ids:
            if ticket_id not in classified:
                return self.tool_action("classify_ticket", {"ticket_id": ticket_id})
        for ticket_id in ticket_ids:
            if ticket_id not in assigned:
                return self.tool_action(
                    "assign_ticket",
                    {
                        "ticket_id": ticket_id,
                        "team": classified[ticket_id]["suggested_team"],
                    },
                )
        validation = _last_output(history, "validate_triage")
        if validation is None:
            return self.tool_action("validate_triage")
        return self.finish_action(
            f"triaged {validation['assigned']}/{validation['total']} tickets"
        )


def make_ticket_triage(tickets: list[dict] | None = None) -> ExampleBundle:
    state = {
        "tickets": [
            {**copy.deepcopy(ticket), "category": None, "team": None, "priority": None}
            for ticket in (tickets if tickets is not None else DEFAULT_TICKETS)
        ]
    }
    registry = ToolRegistry()

    def _find(ticket_id: str) -> dict:
        for ticket in state["tickets"]:
            if ticket["id"] == ticket_id:
                return ticket
        raise ValueError(f"no such ticket: {ticket_id}")

    def list_tickets() -> dict:
        return {
            "tickets": [
                {"id": t["id"], "subject": t["subject"]} for t in state["tickets"]
            ]
        }

    def classify_ticket(ticket_id: str) -> dict:
        ticket = _find(ticket_id)
        category, team, priority = classify_ticket_text(ticket["subject"], ticket["body"])
        ticket["category"] = category
        ticket["priority"] = priority
        return {
            "id": ticket_id,
            "category": category,
            "priority": priority,
            "suggested_team": team,
        }

    def assign_ticket(ticket_id: str, team: str) -> dict:
        ticket = _find(ticket_id)
        if ticket["category"] is None:
            raise ValueError(f"ticket {ticket_id} must be classified before assignment")
        ticket["team"] = team
        return {"id": ticket_id, "team": team}

    def validate_triage() -> dict:
        assigned = sum(1 for t in state["tickets"] if t["team"] is not None)
        return {
            "total": len(state["tickets"]),
            "assigned": assigned,
            "complete": assigned == len(state["tickets"]),
        }

    ticket_id_schema = {"type": "string", "minLength": 1}
    registry.register(ToolSpec("list_tickets", "List ticket ids and subjects.", EMPTY_PARAMS, list_tickets, tokens_per_call=20))
    registry.register(
        ToolSpec(
            "classify_ticket",
            "Classify one ticket by keyword rules.",
            {
                "type": "object",
                "properties": {"ticket_id": ticket_id_schema},
                "required": ["ticket_id"],
                "additionalProperties": False,
            },
            classify_ticket,
            tokens_per_call=20,
        )
    )
    registry.register(
        ToolSpec(
            "assign_ticket",
            "Assign a classified ticket to a team.",
            {
                "type": "object",
                "properties": {
                    "ticket_id": ticket_id_schema,
                    "team": {"type": "string", "enum": TEAMS},
                },
                "required": ["ticket_id", "team"],
                "additionalProperties": False,
            },
            assign_ticket,
            tokens_per_call=20,
        )
    )
    registry.register(ToolSpec("validate_triage", "Check every ticket is assigned.", EMPTY_PARAMS, validate_triage, tokens_per_call=20))

    return ExampleBundle(
        family="ticket_triage",
        task="Triage every open ticket: classify and assign to the right team.",
        registry=registry,
        model=TicketTriageModel(),
        state=state,
        metadata={"original_tickets": copy.deepcopy(tickets or DEFAULT_TICKETS)},
    )


def all_examples() -> list[ExampleBundle]:
    return [make_data_cleaning(), make_research(), make_ticket_triage()]
