"""Graceful degradation fallback chains.

When a primary tool fails in a way that says nothing about the
request itself, an outage, an open circuit, an empty rate limit
bucket, or a deadline that no longer fits, the model used to have
to notice the failure observation and pivot to a different tool on
a later step. That pivot costs a model call, depends on the model
remembering which tools substitute for which, and arrives one step
late. A fallback chain moves the pivot into the runtime: the
caller declares, per primary tool, an ordered list of substitute
tools, and the runtime tries them inside the same step, in order,
until one succeeds or the chain runs out.

Every fallback attempt goes through the full execution path, not a
shortcut around it: a fresh deadline slice from the remaining
budget, the allowlist, circuit breaker, loop detector, and rate
limiter, argument validation, and the token and cost charge. A
fallback that is itself circuit-open or rate limited is skipped by
denial, exactly like a primary call would be, and the chain moves
on. The observation records every attempt, so the model can see
that the answer came from a degraded source and why.

What a chain never does:

- It never triggers on caller or configuration errors. Validation
  errors, unknown tools, and allowlist denials are deterministic:
  degrading around them would mask a bug in the request or the
  configuration, so they are not valid trigger kinds.
- It never triggers on a fatal guardrail or budget failure. A loop
  detection stop means the model is repeating itself, and a budget
  stop means there is nothing left to spend; a substitute call
  would defeat both. The exceptions are the retry cap and the
  blocked-attempts limit on an open circuit: both say the primary
  tool is not serving, which is exactly what a chain exists for,
  so a fallback success rescues the run and it continues degraded.
  When no fallback succeeds, the fatal stop stands. Loop detection
  still bounds a model that keeps calling a dead primary and being
  rescued, because every attempt is recorded.
- It never retries the primary tool and never recurses: a fallback
  tool's own chain does not fire for a call that was itself a
  fallback attempt. Chains are one level deep by design, so the
  worst case cost of one step is one plus the chain length.
- It never invents arguments. A fallback step maps argument names
  from the primary call, or supplies static arguments, or both.
  A mapped source argument the primary call did not carry fails
  that attempt with a validation error before anything runs.

Fallback attempts count as executed actions for the guardrails,
so a model that keeps calling a dead primary and being rescued by
the same fallback still trips loop detection. The chain buys
degraded success, not an exemption from the loop controls.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from .errors import FailureKind

# Failure kinds a chain may trigger on. These are the recoverable
# kinds where the request itself was fine and a substitute tool
# could plausibly serve it. Validation, unknown tool, and allowlist
# kinds are excluded on purpose, see the module docstring.
FALLBACK_TRIGGER_KINDS = frozenset(
    {
        FailureKind.TOOL_ERROR,
        FailureKind.CIRCUIT_OPEN,
        FailureKind.RATE_LIMITED,
        FailureKind.DEADLINE_EXCEEDED,
        FailureKind.DEADLINE_OVERRUN,
    }
)

DEFAULT_TRIGGER_KINDS = FALLBACK_TRIGGER_KINDS

# Upper bound on one chain. A step that tries more substitutes
# than this is a search, not a degradation path, and its worst
# case cost stops being easy to reason about.
MAX_CHAIN_LENGTH = 8


@dataclass
class FallbackStep:
    """One substitute tool in a chain.

    ``argument_map`` maps a fallback argument name to the primary
    argument name its value is copied from. ``static_arguments``
    supplies fixed values. Static values are laid down first and
    mapped values overlay them, so a mapping always wins over a
    static default for the same name. With neither, the fallback
    receives the primary arguments unchanged, which suits a
    substitute that takes the same schema.
    """

    tool_name: str
    argument_map: dict[str, str] = field(default_factory=dict)
    static_arguments: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.tool_name, str) or not self.tool_name:
            raise ValueError("fallback tool_name must be a non-empty string")
        if not isinstance(self.argument_map, dict) or not all(
            isinstance(key, str) and key and isinstance(value, str) and value
            for key, value in self.argument_map.items()
        ):
            raise ValueError(
                "argument_map must map argument names to argument names"
            )
        if not isinstance(self.static_arguments, dict):
            raise ValueError("static_arguments must be a dict")
        # Copy so later mutation of the caller's dicts cannot
        # rewrite a configured chain mid-run.
        self.argument_map = dict(self.argument_map)
        self.static_arguments = copy.deepcopy(self.static_arguments)

    def build_arguments(
        self, primary_arguments: dict
    ) -> tuple[dict, str | None]:
        """Arguments for this step, or (partial, missing source name).

        With no mapping and no static values the primary arguments
        pass through unchanged. Otherwise the result is the static
        values overlaid with the mapped primary values. A mapped
        source the primary call did not carry is reported instead
        of guessed, and the caller fails the attempt without
        running anything.
        """
        if not self.argument_map and not self.static_arguments:
            return copy.deepcopy(primary_arguments), None
        arguments = copy.deepcopy(self.static_arguments)
        for target, source in self.argument_map.items():
            if source not in primary_arguments:
                return arguments, source
            arguments[target] = copy.deepcopy(primary_arguments[source])
        return arguments, None

    def to_dict(self) -> dict:
        return {
            "tool_name": self.tool_name,
            "argument_map": dict(self.argument_map),
            "static_arguments": copy.deepcopy(self.static_arguments),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FallbackStep":
        return cls(
            tool_name=data["tool_name"],
            argument_map=data.get("argument_map") or {},
            static_arguments=data.get("static_arguments") or {},
        )


def _coerce_step(primary: str, value: Any) -> FallbackStep:
    if isinstance(value, FallbackStep):
        return value
    if isinstance(value, str):
        return FallbackStep(value)
    if isinstance(value, dict):
        return FallbackStep.from_dict(value)
    raise ValueError(
        f"fallback for {primary!r} must be a tool name, a dict, "
        f"or a FallbackStep, got {type(value).__name__}"
    )


@dataclass
class FallbackPolicy:
    """Chains keyed by primary tool name, plus trigger kinds.

    Chain values may be lists of tool names, dicts, or
    ``FallbackStep`` objects; they are normalised to tuples of
    steps. ``trigger_kinds`` accepts ``FailureKind`` members or
    their string values and must stay inside
    ``FALLBACK_TRIGGER_KINDS``. An empty policy disables fallback
    entirely, so existing runs are unchanged until a chain is
    configured.
    """

    chains: dict[str, tuple[FallbackStep, ...]] = field(default_factory=dict)
    trigger_kinds: frozenset[FailureKind] = DEFAULT_TRIGGER_KINDS

    def __post_init__(self) -> None:
        if not isinstance(self.chains, dict):
            raise ValueError("chains must be a dict keyed by tool name")
        normalised: dict[str, tuple[FallbackStep, ...]] = {}
        for primary, chain in self.chains.items():
            if not isinstance(primary, str) or not primary:
                raise ValueError("chains keys must be tool names")
            if isinstance(chain, (str, FallbackStep, dict)):
                chain = [chain]
            steps = tuple(_coerce_step(primary, item) for item in chain)
            if not steps:
                raise ValueError(f"fallback chain for {primary!r} is empty")
            if len(steps) > MAX_CHAIN_LENGTH:
                raise ValueError(
                    f"fallback chain for {primary!r} has {len(steps)} "
                    f"steps, more than the maximum {MAX_CHAIN_LENGTH}"
                )
            names = [step.tool_name for step in steps]
            if primary in names:
                raise ValueError(
                    f"fallback chain for {primary!r} contains the "
                    "primary tool itself; a chain degrades to a "
                    "different tool, it does not retry"
                )
            if len(set(names)) != len(names):
                raise ValueError(
                    f"fallback chain for {primary!r} repeats a tool: "
                    f"{names}"
                )
            normalised[primary] = steps
        self.chains = normalised
        kinds = set()
        for kind in self.trigger_kinds:
            try:
                kinds.add(FailureKind(kind))
            except ValueError:
                raise ValueError(
                    f"unknown fallback trigger kind: {kind!r}"
                ) from None
        outside = kinds - FALLBACK_TRIGGER_KINDS
        if outside:
            raise ValueError(
                "fallback trigger kinds must be recoverable tool "
                "failures, not caller or fatal kinds: "
                f"{sorted(kind.value for kind in outside)}"
            )
        if normalised and not kinds:
            raise ValueError(
                "trigger_kinds is empty, so no chain could ever fire"
            )
        self.trigger_kinds = frozenset(kinds)

    def chain_for(self, tool_name: str) -> tuple[FallbackStep, ...]:
        return self.chains.get(tool_name, ())

    def triggers_on(self, kind: FailureKind | str | None) -> bool:
        if kind is None:
            return False
        try:
            return FailureKind(kind) in self.trigger_kinds
        except ValueError:
            return False

    def tool_names(self) -> set[str]:
        """Every tool the policy mentions, primaries and fallbacks."""
        names = set(self.chains)
        for steps in self.chains.values():
            names.update(step.tool_name for step in steps)
        return names

    def to_dict(self) -> dict:
        return {
            "chains": {
                primary: [step.to_dict() for step in self.chains[primary]]
                for primary in sorted(self.chains)
            },
            "trigger_kinds": sorted(
                kind.value for kind in self.trigger_kinds
            ),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FallbackPolicy":
        return cls(
            chains=data.get("chains") or {},
            trigger_kinds=frozenset(
                data.get("trigger_kinds")
                or [kind.value for kind in DEFAULT_TRIGGER_KINDS]
            ),
        )


def coerce_fallback_policy(value: Any) -> FallbackPolicy:
    """Accept a FallbackPolicy, a chains dict, or None."""
    if value is None:
        return FallbackPolicy()
    if isinstance(value, FallbackPolicy):
        return value
    if isinstance(value, dict):
        # A dict with a chains key is a serialised policy; any
        # other dict is the chains mapping itself.
        if set(value) <= {"chains", "trigger_kinds"} and "chains" in value:
            return FallbackPolicy.from_dict(value)
        return FallbackPolicy(chains=value)
    raise ValueError(
        "fallbacks must be a FallbackPolicy, a dict of chains, or None"
    )


@dataclass
class FallbackAttempt:
    """One attempt inside a step that used a fallback chain.

    The primary attempt is recorded first, then each fallback
    attempt in the order tried. ``arguments`` is what the attempt
    was called with, which is what replay re-executes for the
    serving attempt. ``deadline_seconds`` is the slice the attempt
    was granted, with the same recording rule as observations.
    """

    tool_name: str
    ok: bool
    arguments: dict = field(default_factory=dict)
    error: str | None = None
    error_kind: str | None = None
    deadline_seconds: float | None = None

    def to_dict(self) -> dict:
        return {
            "tool_name": self.tool_name,
            "ok": self.ok,
            "arguments": copy.deepcopy(self.arguments),
            "error": self.error,
            "error_kind": self.error_kind,
            "deadline_seconds": self.deadline_seconds,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FallbackAttempt":
        return cls(
            tool_name=data["tool_name"],
            ok=data["ok"],
            arguments=data.get("arguments") or {},
            error=data.get("error"),
            error_kind=data.get("error_kind"),
            deadline_seconds=data.get("deadline_seconds"),
        )
