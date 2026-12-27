"""Agent loop runtime: plan, act, observe, reflect, with guardrails."""

from .budgets import Budget, BudgetTracker, DeadlinePolicy, DeadlineSlice, Usage
from .errors import (
    FailureKind,
    FailureRecord,
    GuardrailError,
    BudgetExceededError,
    CheckpointError,
    CircuitOpenError,
    DeadlineExceededError,
    DeadlineOverrunError,
    RateLimitError,
    ToolNotAllowedError,
    ToolNotFoundError,
    ToolValidationError,
    classify_exception,
)
from .guardrails import (
    GuardrailConfig,
    GuardrailState,
    Guardrails,
    ToolRateLimit,
    argument_similarity,
    canonicalize_arguments,
)
from .mock_model import DeterministicMockModel, ScriptedModel
from .runtime import (
    Action,
    AgentLoop,
    Checkpoint,
    HistoryEntry,
    Observation,
    Plan,
    Reflection,
    RunResult,
    StopReason,
)
from .tools import ToolRegistry, ToolSpec, validate_value
from .trace import ReplayReport, Trace, TraceEvent, replay_trace

__version__ = "0.6.0"

__all__ = [
    "Action",
    "AgentLoop",
    "Budget",
    "BudgetExceededError",
    "BudgetTracker",
    "Checkpoint",
    "CheckpointError",
    "CircuitOpenError",
    "DeadlineExceededError",
    "DeadlineOverrunError",
    "DeadlinePolicy",
    "DeadlineSlice",
    "DeterministicMockModel",
    "FailureKind",
    "FailureRecord",
    "GuardrailConfig",
    "GuardrailError",
    "GuardrailState",
    "Guardrails",
    "HistoryEntry",
    "Observation",
    "Plan",
    "Reflection",
    "ReplayReport",
    "RateLimitError",
    "RunResult",
    "ScriptedModel",
    "StopReason",
    "ToolNotAllowedError",
    "ToolNotFoundError",
    "ToolRateLimit",
    "ToolRegistry",
    "ToolSpec",
    "ToolValidationError",
    "Trace",
    "TraceEvent",
    "Usage",
    "argument_similarity",
    "canonicalize_arguments",
    "classify_exception",
    "replay_trace",
    "validate_value",
]
