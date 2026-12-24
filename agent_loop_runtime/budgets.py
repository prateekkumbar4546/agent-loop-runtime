"""Budgets: hard caps on steps, tokens, cost, and wall-clock time.

A budget is checked before each model or tool call and charged after
it. Charging never silently exceeds a cap: the charge that would cross
a cap raises BudgetExceededError with the matching taxonomy kind, and
usage is left at its pre-charge value so a checkpoint stays truthful.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .errors import BudgetExceededError, FailureKind


@dataclass
class Budget:
    max_steps: int = 20
    max_tokens: int = 20000
    max_cost_usd: float = 1.0
    max_seconds: float = 120.0

    def __post_init__(self) -> None:
        for name in ("max_steps", "max_tokens", "max_cost_usd", "max_seconds"):
            if getattr(self, name) <= 0:
                raise ValueError(f"budget {name} must be positive")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Budget":
        return cls(**data)


@dataclass
class Usage:
    steps: int = 0
    tokens: int = 0
    cost_usd: float = 0.0
    elapsed_seconds: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Usage":
        return cls(**data)

    def remaining(self, budget: Budget) -> dict:
        return {
            "steps": budget.max_steps - self.steps,
            "tokens": budget.max_tokens - self.tokens,
            "cost_usd": round(budget.max_cost_usd - self.cost_usd, 10),
            "seconds": round(budget.max_seconds - self.elapsed_seconds, 10),
        }


class BudgetTracker:
    """Charges usage against a Budget and enforces every cap."""

    def __init__(self, budget: Budget, usage: Usage | None = None):
        self.budget = budget
        self.usage = usage if usage is not None else Usage()

    def check_time(self, elapsed_seconds: float) -> None:
        self.usage.elapsed_seconds = max(self.usage.elapsed_seconds, elapsed_seconds)
        if self.usage.elapsed_seconds > self.budget.max_seconds:
            raise BudgetExceededError(
                f"time budget exceeded: {self.usage.elapsed_seconds:.3f}s "
                f"> {self.budget.max_seconds}s",
                kind=FailureKind.BUDGET_TIME,
            )

    def charge_step(self) -> None:
        if self.usage.steps + 1 > self.budget.max_steps:
            raise BudgetExceededError(
                f"step budget exceeded: {self.budget.max_steps} steps",
                kind=FailureKind.BUDGET_STEPS,
            )
        self.usage.steps += 1

    def charge(self, tokens: int = 0, cost_usd: float = 0.0) -> None:
        if tokens < 0 or cost_usd < 0:
            raise ValueError("charges must be non-negative")
        if self.usage.tokens + tokens > self.budget.max_tokens:
            raise BudgetExceededError(
                f"token budget exceeded: {self.usage.tokens + tokens} "
                f"> {self.budget.max_tokens}",
                kind=FailureKind.BUDGET_TOKENS,
            )
        if self.usage.cost_usd + cost_usd > self.budget.max_cost_usd:
            raise BudgetExceededError(
                f"cost budget exceeded: {self.usage.cost_usd + cost_usd:.6f} "
                f"> {self.budget.max_cost_usd}",
                kind=FailureKind.BUDGET_COST,
            )
        self.usage.tokens += tokens
        self.usage.cost_usd = round(self.usage.cost_usd + cost_usd, 10)
