"""Budgets: hard caps on steps, tokens, cost, and wall-clock time.

A budget is checked before each model or tool call and charged after
it. Charging never silently exceeds a cap: the charge that would cross
a cap raises BudgetExceededError with the matching taxonomy kind, and
usage is left at its pre-charge value so a checkpoint stays truthful.

Deadline propagation splits the wall-clock budget before a tool
call starts instead of discovering the overrun afterwards. Every
tool call is granted a slice of the remaining time, optionally
capped per tool, optionally split fairly across the steps that
remain, and never drawn from the cleanup reserve unless the tool
is a named cleanup tool. A call that cannot be granted at least
the configured minimum slice is denied before execution, while
the reserve is still intact for finishing or cleanup.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .errors import BudgetExceededError, DeadlineExceededError, FailureKind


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
class DeadlinePolicy:
    """How the wall-clock budget is split across tool calls.

    ``cleanup_reserve_seconds`` is held back from ordinary tools:
    they may only spend ``max_seconds - reserve``, so when ordinary
    work runs out of usable time there is still time to finish or
    to run a tool named in ``cleanup_tools``, which may spend the
    reserve. ``default_tool_seconds`` and ``tool_seconds`` cap one
    call's slice, so a single slow tool cannot take the whole
    usable budget in one grant. ``min_tool_seconds`` is the
    smallest slice worth starting: a call that could only be
    granted less is denied before execution instead of starting
    work that cannot finish. ``split_across_remaining_steps``
    divides the usable remainder by the steps still available, so
    early calls cannot starve later ones; the minimum slice acts
    as a floor on that fair share, capped by what actually remains.

    The default policy reserves nothing and caps nothing, which
    grants each call all remaining time. That still propagates a
    deadline to cooperative handlers and still denies a call that
    starts after the budget is already spent.
    """

    cleanup_reserve_seconds: float = 0.0
    default_tool_seconds: float | None = None
    tool_seconds: dict[str, float] = field(default_factory=dict)
    min_tool_seconds: float = 0.0
    cleanup_tools: frozenset[str] = frozenset()
    split_across_remaining_steps: bool = False

    def __post_init__(self) -> None:
        if self.cleanup_reserve_seconds < 0:
            raise ValueError("cleanup_reserve_seconds must be non-negative")
        if self.min_tool_seconds < 0:
            raise ValueError("min_tool_seconds must be non-negative")
        if (
            self.default_tool_seconds is not None
            and self.default_tool_seconds <= 0
        ):
            raise ValueError("default_tool_seconds must be positive")
        if not isinstance(self.tool_seconds, dict):
            raise ValueError("tool_seconds must be a dict")
        for name, cap in self.tool_seconds.items():
            if not isinstance(name, str) or not name:
                raise ValueError("tool_seconds keys must be tool names")
            if cap <= 0:
                raise ValueError(f"tool_seconds[{name!r}] must be positive")
        # A cap below the minimum slice would make that tool
        # impossible to run, which is a config error, not a denial
        # the model should have to discover at runtime.
        if (
            self.default_tool_seconds is not None
            and self.default_tool_seconds < self.min_tool_seconds
        ):
            raise ValueError(
                "default_tool_seconds is below min_tool_seconds: "
                "no call could ever be granted"
            )
        for name, cap in self.tool_seconds.items():
            if cap < self.min_tool_seconds:
                raise ValueError(
                    f"tool_seconds[{name!r}] is below min_tool_seconds: "
                    "that tool could never be granted"
                )
        # Accept any iterable of names, store one immutable shape.
        self.cleanup_tools = frozenset(self.cleanup_tools)
        for name in self.cleanup_tools:
            if not isinstance(name, str) or not name:
                raise ValueError("cleanup_tools must be tool names")

    def cap_for(self, tool_name: str) -> float | None:
        if tool_name in self.tool_seconds:
            return self.tool_seconds[tool_name]
        return self.default_tool_seconds

    def is_cleanup(self, tool_name: str) -> bool:
        return tool_name in self.cleanup_tools

    def to_dict(self) -> dict:
        return {
            "cleanup_reserve_seconds": self.cleanup_reserve_seconds,
            "default_tool_seconds": self.default_tool_seconds,
            "tool_seconds": dict(sorted(self.tool_seconds.items())),
            "min_tool_seconds": self.min_tool_seconds,
            "cleanup_tools": sorted(self.cleanup_tools),
            "split_across_remaining_steps": self.split_across_remaining_steps,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DeadlinePolicy":
        return cls(
            cleanup_reserve_seconds=data.get("cleanup_reserve_seconds", 0.0),
            default_tool_seconds=data.get("default_tool_seconds"),
            tool_seconds=data.get("tool_seconds") or {},
            min_tool_seconds=data.get("min_tool_seconds", 0.0),
            cleanup_tools=frozenset(data.get("cleanup_tools") or ()),
            split_across_remaining_steps=data.get(
                "split_across_remaining_steps", False
            ),
        )


@dataclass(frozen=True)
class DeadlineSlice:
    """The time granted to one tool call, and why it is that size."""

    tool_name: str
    seconds: float
    usable_remaining_seconds: float
    reserve_seconds: float
    cleanup: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "DeadlineSlice":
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

    def deadline_slice(
        self,
        policy: DeadlinePolicy,
        tool_name: str,
        elapsed_seconds: float,
        remaining_steps: int = 1,
    ) -> DeadlineSlice:
        """Grant one tool call its slice, or deny it before execution.

        Ordinary tools draw on the usable remainder, which excludes
        the cleanup reserve. Cleanup tools draw on the whole
        remainder. The grant is the smallest of the per-tool cap,
        the fair share across remaining steps when splitting, and
        what remains, with the minimum slice as a floor on the fair
        share. A grant at or below zero, or below the minimum, is
        denied with DeadlineExceededError: fail closed, handler not
        run, reserve intact.
        """
        elapsed = max(self.usage.elapsed_seconds, elapsed_seconds)
        hard_remaining = self.budget.max_seconds - elapsed
        cleanup = policy.is_cleanup(tool_name)
        reserve = 0.0 if cleanup else policy.cleanup_reserve_seconds
        usable = hard_remaining - reserve
        grant = usable
        cap = policy.cap_for(tool_name)
        if cap is not None:
            grant = min(grant, cap)
        if policy.split_across_remaining_steps and not cleanup:
            steps = max(1, remaining_steps)
            fair_share = usable / steps
            grant = min(grant, max(fair_share, policy.min_tool_seconds))
        grant = round(grant, 10)
        if grant <= 0 or grant < policy.min_tool_seconds:
            if cleanup:
                detail = (
                    f"deadline exceeded for {tool_name}: "
                    f"{max(hard_remaining, 0.0):.3f}s remain in the run"
                )
            elif usable <= 0:
                detail = (
                    f"deadline exceeded for {tool_name}: usable time is "
                    f"spent and the {policy.cleanup_reserve_seconds:g}s "
                    "cleanup reserve is protected; finish or run a "
                    "cleanup tool"
                )
            else:
                detail = (
                    f"deadline exceeded for {tool_name}: only "
                    f"{grant:.3f}s could be granted, below the "
                    f"{policy.min_tool_seconds:g}s minimum slice"
                )
            raise DeadlineExceededError(
                detail,
                slice_seconds=max(grant, 0.0),
                reserve_seconds=policy.cleanup_reserve_seconds,
            )
        return DeadlineSlice(
            tool_name=tool_name,
            seconds=grant,
            usable_remaining_seconds=round(max(usable, 0.0), 10),
            reserve_seconds=policy.cleanup_reserve_seconds,
            cleanup=cleanup,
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
