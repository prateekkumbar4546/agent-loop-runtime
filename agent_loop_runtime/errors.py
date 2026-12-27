"""Failure taxonomy for the agent loop runtime.

Every failure the runtime can produce is classified into one
``FailureKind``. The taxonomy answers three questions for each kind:
is it worth retrying the same action, is the run recoverable if the
model changes course, and which component owns the fault. Callers can
branch on the kind instead of matching exception message text.
"""

from __future__ import annotations

import enum
from dataclasses import asdict, dataclass


class FailureKind(str, enum.Enum):
    TOOL_NOT_FOUND = "tool_not_found"
    TOOL_NOT_ALLOWED = "tool_not_allowed"
    VALIDATION_ERROR = "validation_error"
    TOOL_ERROR = "tool_error"
    RETRY_EXHAUSTED = "retry_exhausted"
    CIRCUIT_OPEN = "circuit_open"
    RATE_LIMITED = "rate_limited"
    DEADLINE_EXCEEDED = "deadline_exceeded"
    DEADLINE_OVERRUN = "deadline_overrun"
    LOOP_DETECTED = "loop_detected"
    NO_PROGRESS = "no_progress"
    BUDGET_STEPS = "budget_steps"
    BUDGET_TOKENS = "budget_tokens"
    BUDGET_COST = "budget_cost"
    BUDGET_TIME = "budget_time"
    MODEL_ERROR = "model_error"
    CHECKPOINT_ERROR = "checkpoint_error"
    REPLAY_MISMATCH = "replay_mismatch"
    UNKNOWN = "unknown"


# Kinds where repeating the identical action could plausibly succeed.
# Validation and allowlist failures are deterministic, so a retry of the
# same arguments would fail the same way and is never useful.
RETRYABLE_KINDS = frozenset({FailureKind.TOOL_ERROR})

# Kinds after which the model may still recover by choosing a different
# action. Budget and guardrail kinds end the run by design. A circuit
# denial is recoverable: the model can use a different tool, or wait
# out the cooldown and let a later call probe the tool again. A rate
# limit denial is recoverable the same way: pivot to another tool, or
# retry once the retry-after interval has passed. Neither is
# retryable, because repeating the call immediately is denied again
# without running the handler. A deadline denial is recoverable for
# a different reason: time only moves one way, so the same call will
# never fit later, but the model can still finish or run a cleanup
# tool inside the reserve instead of losing the whole run. A
# deadline overrun is recoverable the same way, although the handler
# did run and its output was discarded.
RECOVERABLE_KINDS = frozenset(
    {
        FailureKind.TOOL_NOT_FOUND,
        FailureKind.TOOL_NOT_ALLOWED,
        FailureKind.VALIDATION_ERROR,
        FailureKind.TOOL_ERROR,
        FailureKind.CIRCUIT_OPEN,
        FailureKind.RATE_LIMITED,
        FailureKind.DEADLINE_EXCEEDED,
        FailureKind.DEADLINE_OVERRUN,
    }
)

BUDGET_KINDS = frozenset(
    {
        FailureKind.BUDGET_STEPS,
        FailureKind.BUDGET_TOKENS,
        FailureKind.BUDGET_COST,
        FailureKind.BUDGET_TIME,
    }
)

GUARDRAIL_KINDS = frozenset(
    {
        FailureKind.RETRY_EXHAUSTED,
        FailureKind.CIRCUIT_OPEN,
        FailureKind.RATE_LIMITED,
        FailureKind.DEADLINE_EXCEEDED,
        FailureKind.DEADLINE_OVERRUN,
        FailureKind.LOOP_DETECTED,
        FailureKind.NO_PROGRESS,
        FailureKind.TOOL_NOT_ALLOWED,
    }
)


class RuntimeFailure(Exception):
    """Base class for failures that carry a taxonomy kind."""

    kind = FailureKind.UNKNOWN

    def __init__(self, message: str, kind: FailureKind | None = None):
        super().__init__(message)
        if kind is not None:
            self.kind = kind


class ToolNotFoundError(RuntimeFailure):
    kind = FailureKind.TOOL_NOT_FOUND


class ToolNotAllowedError(RuntimeFailure):
    kind = FailureKind.TOOL_NOT_ALLOWED


class ToolValidationError(RuntimeFailure):
    kind = FailureKind.VALIDATION_ERROR


class ToolExecutionError(RuntimeFailure):
    kind = FailureKind.TOOL_ERROR


class BudgetExceededError(RuntimeFailure):
    """Raised with one of the BUDGET_* kinds."""


class GuardrailError(RuntimeFailure):
    """Raised with one of the guardrail kinds. Fatal to the run."""


class CircuitOpenError(RuntimeFailure):
    """A tool call denied because its circuit breaker is open.

    Deliberately not a GuardrailError: a single denial is recoverable,
    so the model can pivot to another tool. Only repeated attempts
    against an open circuit end the run, and those raise
    GuardrailError with the same kind.
    """

    kind = FailureKind.CIRCUIT_OPEN


class RateLimitError(RuntimeFailure):
    """A tool call denied because its token bucket is empty.

    Deliberately not a GuardrailError: a denial is recoverable, so
    the model can pivot to another tool or retry after the interval
    in ``retry_after_seconds``. The handler did not run and no tool
    tokens or cost were charged for the denied call.
    """

    kind = FailureKind.RATE_LIMITED

    def __init__(self, message: str, retry_after_seconds: float = 0.0):
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


class DeadlineExceededError(RuntimeFailure):
    """A tool call denied because no usable deadline slice remains.

    Deliberately not a GuardrailError and not a BudgetExceededError:
    the run is not over. The handler did not run and no tool tokens
    or cost were charged, and the cleanup reserve, if any, is still
    intact for a finish action or a cleanup tool. ``slice_seconds``
    is the slice that could have been granted, which is below the
    configured minimum, and ``reserve_seconds`` is the reserve the
    denial protected.
    """

    kind = FailureKind.DEADLINE_EXCEEDED

    def __init__(
        self,
        message: str,
        slice_seconds: float = 0.0,
        reserve_seconds: float = 0.0,
    ):
        super().__init__(message)
        self.slice_seconds = slice_seconds
        self.reserve_seconds = reserve_seconds


class DeadlineOverrunError(RuntimeFailure):
    """A handler that returned after its deadline slice ran out.

    The handler did run, so its side effects stand, but its output
    is discarded: accepting a result that arrived past the slice
    would teach callers that the slice is advisory. The runtime
    records this kind on the observation instead of raising it
    through the handler, because a synchronous handler cannot be
    preempted; cooperative handlers use the propagated
    ``deadline_seconds`` to stop inside the slice.
    """

    kind = FailureKind.DEADLINE_OVERRUN

    def __init__(
        self,
        message: str,
        slice_seconds: float = 0.0,
        elapsed_seconds: float = 0.0,
    ):
        super().__init__(message)
        self.slice_seconds = slice_seconds
        self.elapsed_seconds = elapsed_seconds


class ModelError(RuntimeFailure):
    kind = FailureKind.MODEL_ERROR


class CheckpointError(RuntimeFailure):
    kind = FailureKind.CHECKPOINT_ERROR


@dataclass
class FailureRecord:
    kind: str
    message: str
    step: int
    tool_name: str | None = None
    retryable: bool = False
    recoverable: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "FailureRecord":
        return cls(**data)


def classify_exception(exc: BaseException) -> FailureKind:
    """Map an exception to a taxonomy kind.

    RuntimeFailure subclasses carry their kind. Plain ValueError and
    TypeError from tool handlers are treated as tool errors, because
    argument validation happens before the handler runs, so a type
    error inside a handler is the tool's fault, not the caller's.
    """
    if isinstance(exc, RuntimeFailure):
        return exc.kind
    if isinstance(exc, KeyError):
        return FailureKind.TOOL_NOT_FOUND
    if isinstance(exc, TimeoutError):
        return FailureKind.BUDGET_TIME
    return FailureKind.TOOL_ERROR


def make_failure_record(
    kind: FailureKind, message: str, step: int, tool_name: str | None = None
) -> FailureRecord:
    return FailureRecord(
        kind=kind.value,
        message=message,
        step=step,
        tool_name=tool_name,
        retryable=kind in RETRYABLE_KINDS,
        recoverable=kind in RECOVERABLE_KINDS,
    )
