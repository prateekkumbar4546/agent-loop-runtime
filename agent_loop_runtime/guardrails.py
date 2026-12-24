"""Guardrails: allowlist, retry cap, loop detection, no-progress cap.

Guardrail state is plain JSON-serializable data so it can ride inside
a checkpoint and a resumed run keeps the same protections instead of
resetting its loop and retry counters.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from .errors import FailureKind, GuardrailError, ToolNotAllowedError


def action_fingerprint(tool_name: str, arguments: dict) -> str:
    payload = json.dumps(
        {"tool": tool_name, "arguments": arguments},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass
class GuardrailConfig:
    # None means every registered tool is allowed. An empty set denies all.
    allowed_tools: frozenset[str] | None = None
    # Identical failed actions allowed before RETRY_EXHAUSTED.
    max_retries: int = 2
    # Identical actions (success or failure) allowed before LOOP_DETECTED.
    max_repeated_action: int = 3
    # Consecutive reflections reporting no progress before NO_PROGRESS.
    max_no_progress: int = 3
    # Observations longer than this are truncated before the model sees them.
    max_observation_chars: int = 4000

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if self.max_repeated_action < 1:
            raise ValueError("max_repeated_action must be >= 1")
        if self.max_no_progress < 1:
            raise ValueError("max_no_progress must be >= 1")
        if self.max_observation_chars < 16:
            raise ValueError("max_observation_chars must be >= 16")

    def to_dict(self) -> dict:
        return {
            "allowed_tools": (
                None if self.allowed_tools is None else sorted(self.allowed_tools)
            ),
            "max_retries": self.max_retries,
            "max_repeated_action": self.max_repeated_action,
            "max_no_progress": self.max_no_progress,
            "max_observation_chars": self.max_observation_chars,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GuardrailConfig":
        allowed = data.get("allowed_tools")
        return cls(
            allowed_tools=None if allowed is None else frozenset(allowed),
            max_retries=data.get("max_retries", 2),
            max_repeated_action=data.get("max_repeated_action", 3),
            max_no_progress=data.get("max_no_progress", 3),
            max_observation_chars=data.get("max_observation_chars", 4000),
        )


@dataclass
class GuardrailState:
    action_counts: dict[str, int] = field(default_factory=dict)
    failed_action_counts: dict[str, int] = field(default_factory=dict)
    consecutive_no_progress: int = 0
    recent_fingerprints: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "action_counts": dict(self.action_counts),
            "failed_action_counts": dict(self.failed_action_counts),
            "consecutive_no_progress": self.consecutive_no_progress,
            "recent_fingerprints": list(self.recent_fingerprints),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GuardrailState":
        return cls(
            action_counts=dict(data.get("action_counts", {})),
            failed_action_counts=dict(data.get("failed_action_counts", {})),
            consecutive_no_progress=data.get("consecutive_no_progress", 0),
            recent_fingerprints=list(data.get("recent_fingerprints", [])),
        )


class Guardrails:
    def __init__(
        self, config: GuardrailConfig | None = None, state: GuardrailState | None = None
    ):
        self.config = config if config is not None else GuardrailConfig()
        self.state = state if state is not None else GuardrailState()

    def check_allowed(self, tool_name: str) -> None:
        allowed = self.config.allowed_tools
        if allowed is not None and tool_name not in allowed:
            raise ToolNotAllowedError(
                f"tool {tool_name!r} is not on the allowlist"
            )

    def check_before_action(self, tool_name: str, arguments: dict) -> str:
        """Allowlist, retry, and loop checks. Returns the fingerprint.

        Loop detection covers two shapes: the same action repeated past
        the cap, and a two-action cycle (A, B, A, B) where each action
        is individually under the cap but the pair oscillates.
        """
        self.check_allowed(tool_name)
        fingerprint = action_fingerprint(tool_name, arguments)
        failed = self.state.failed_action_counts.get(fingerprint, 0)
        if failed > self.config.max_retries:
            raise GuardrailError(
                f"retry cap exceeded for {tool_name}: {failed} failed attempts",
                kind=FailureKind.RETRY_EXHAUSTED,
            )
        seen = self.state.action_counts.get(fingerprint, 0)
        if seen >= self.config.max_repeated_action:
            raise GuardrailError(
                f"loop detected: {tool_name} with identical arguments "
                f"already ran {seen} times",
                kind=FailureKind.LOOP_DETECTED,
            )
        recent = self.state.recent_fingerprints
        if (
            len(recent) >= 3
            and recent[-1] != fingerprint
            and recent[-2] == fingerprint
            and recent[-3] == recent[-1]
        ):
            raise GuardrailError(
                f"loop detected: two-action cycle involving {tool_name}",
                kind=FailureKind.LOOP_DETECTED,
            )
        return fingerprint

    def record_action(self, fingerprint: str, ok: bool) -> None:
        self.state.action_counts[fingerprint] = (
            self.state.action_counts.get(fingerprint, 0) + 1
        )
        self.state.recent_fingerprints.append(fingerprint)
        # Keep only what cycle detection needs.
        self.state.recent_fingerprints = self.state.recent_fingerprints[-8:]
        if not ok:
            self.state.failed_action_counts[fingerprint] = (
                self.state.failed_action_counts.get(fingerprint, 0) + 1
            )

    def record_progress(self, made_progress: bool) -> None:
        if made_progress:
            self.state.consecutive_no_progress = 0
            return
        self.state.consecutive_no_progress += 1
        if self.state.consecutive_no_progress >= self.config.max_no_progress:
            raise GuardrailError(
                f"no progress for {self.state.consecutive_no_progress} "
                "consecutive steps",
                kind=FailureKind.NO_PROGRESS,
            )

    def truncate_observation(self, text: str) -> tuple[str, bool]:
        limit = self.config.max_observation_chars
        if len(text) <= limit:
            return text, False
        return text[:limit] + "...[truncated]", True
