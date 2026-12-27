"""Trace recording and replay.

A trace is an ordered list of JSON-serializable events, one per phase
transition (plan, act, observe, reflect, stop). Replay re-executes the
recorded tool actions against a fresh registry and compares each new
observation with the recorded one. Replay never calls a model: it
checks that the tools still behave the way the trace says they did,
which catches tool changes and non-determinism after the fact.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .errors import FailureKind, classify_exception
from .tools import ToolRegistry

TRACE_VERSION = 1


@dataclass
class TraceEvent:
    seq: int
    phase: str  # plan, act, observe, reflect, stop, checkpoint
    step: int
    payload: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "TraceEvent":
        return cls(
            seq=data["seq"],
            phase=data["phase"],
            step=data["step"],
            payload=data.get("payload", {}),
        )


@dataclass
class Trace:
    task: str
    events: list[TraceEvent] = field(default_factory=list)
    version: int = TRACE_VERSION

    def record(self, phase: str, step: int, payload: dict) -> TraceEvent:
        event = TraceEvent(
            seq=len(self.events), phase=phase, step=step, payload=copy.deepcopy(payload)
        )
        self.events.append(event)
        return event

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "task": self.task,
            "events": [event.to_dict() for event in self.events],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Trace":
        if data.get("version") != TRACE_VERSION:
            raise ValueError(f"unsupported trace version: {data.get('version')!r}")
        return cls(
            task=data["task"],
            events=[TraceEvent.from_dict(item) for item in data.get("events", [])],
            version=data["version"],
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, default=str)

    @classmethod
    def from_json(cls, text: str) -> "Trace":
        return cls.from_dict(json.loads(text))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json() + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Trace":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


@dataclass
class ReplayEntry:
    step: int
    tool_name: str
    matched: bool
    expected: Any
    actual: Any
    detail: str = ""


@dataclass
class ReplayReport:
    entries: list[ReplayEntry] = field(default_factory=list)

    @property
    def matched(self) -> int:
        return sum(1 for entry in self.entries if entry.matched)

    @property
    def mismatched(self) -> int:
        return len(self.entries) - self.matched

    @property
    def ok(self) -> bool:
        return self.mismatched == 0

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "matched": self.matched,
            "mismatched": self.mismatched,
            "entries": [asdict(entry) for entry in self.entries],
        }


def _normalize(value: Any) -> Any:
    """Round-trip through JSON so tuples and dict key order compare equal."""
    return json.loads(json.dumps(value, sort_keys=True, default=str))


# Failure kinds where the handler never ran because a guardrail
# denied the call before execution. Replay must not execute those
# calls either: running a denied call during replay would produce
# side effects the original run deliberately prevented, and the
# outcome would not match the recorded denial anyway.
DENIED_KINDS = frozenset(
    {
        FailureKind.TOOL_NOT_ALLOWED.value,
        FailureKind.LOOP_DETECTED.value,
        FailureKind.CIRCUIT_OPEN.value,
        FailureKind.RATE_LIMITED.value,
        FailureKind.DEADLINE_EXCEEDED.value,
    }
)


def replay_trace(trace: Trace, registry: ToolRegistry) -> ReplayReport:
    """Re-run recorded tool actions and compare observations.

    The caller supplies a registry in the same initial state as the
    original run (for stateful tools, build a fresh one from the same
    factory). Failed observations match when the replay also fails
    with the same failure kind. Calls a guardrail denied before
    execution (allowlist, loop detection, open circuit, rate limit)
    are not re-executed; they match as denials.
    """
    report = ReplayReport()
    pending: tuple[int, str, dict] | None = None
    for event in trace.events:
        if event.phase == "act" and event.payload.get("kind") == "tool":
            pending = (
                event.step,
                event.payload["tool_name"],
                event.payload.get("arguments", {}),
            )
        elif event.phase == "observe" and pending is not None:
            step, tool_name, arguments = pending
            pending = None
            expected_ok = event.payload.get("ok", False)
            expected_kind = event.payload.get("error_kind")
            # A step served by a fallback chain recorded every
            # attempt. Replay re-executes the attempt that decided
            # the observation: the serving fallback on success, or
            # the last attempt on failure, with its recorded
            # arguments and deadline slice. Earlier attempts are
            # not re-run, so a stateful primary whose side effects
            # the fallback depended on can still mismatch; that is
            # reported, not hidden.
            attempts = event.payload.get("fallback_attempts") or []
            if attempts:
                serving = next(
                    (a for a in attempts if a.get("ok")), attempts[-1]
                )
                tool_name = serving["tool_name"]
                arguments = serving.get("arguments") or {}
                deadline_seconds = serving.get("deadline_seconds")
                if not expected_ok:
                    expected_kind = serving.get("error_kind")
            else:
                deadline_seconds = event.payload.get("deadline_seconds")
            if not expected_ok and expected_kind in DENIED_KINDS:
                report.entries.append(
                    ReplayEntry(
                        step=step,
                        tool_name=tool_name,
                        matched=True,
                        expected=expected_kind,
                        actual=expected_kind,
                        detail="denied before execution, handler not re-run",
                    )
                )
                continue
            try:
                actual_output = registry.call(
                    tool_name,
                    copy.deepcopy(arguments),
                    deadline_seconds=deadline_seconds,
                )
                actual_ok, actual_kind = True, None
            except Exception as exc:  # replay compares failures too
                actual_output = None
                actual_ok = False
                actual_kind = classify_exception(exc).value
            if expected_ok and actual_ok:
                expected = _normalize(event.payload.get("output"))
                actual = _normalize(actual_output)
                matched = expected == actual
                detail = "" if matched else "output differs from recorded output"
            elif not expected_ok and not actual_ok:
                expected = event.payload.get("error_kind")
                actual = actual_kind
                matched = expected == actual
                detail = "" if matched else "failure kind differs from recorded kind"
            else:
                expected = event.payload.get("output") if expected_ok else event.payload.get("error_kind")
                actual = actual_output if actual_ok else actual_kind
                matched = False
                detail = "recorded success/failure does not match replay"
                if not matched:
                    detail += f" ({FailureKind.REPLAY_MISMATCH.value})"
            report.entries.append(
                ReplayEntry(
                    step=step,
                    tool_name=tool_name,
                    matched=matched,
                    expected=expected,
                    actual=actual,
                    detail=detail,
                )
            )
    return report
