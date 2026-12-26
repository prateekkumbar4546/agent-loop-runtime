"""Guardrails: allowlist, retry cap, circuit breaker, loop detection,
no-progress cap.

Guardrail state is plain JSON-serializable data so it can ride inside
a checkpoint and a resumed run keeps the same protections instead of
resetting its loop and retry counters.

Loop detection has two layers. The first canonicalises arguments
before fingerprinting, so cosmetic variation (letter case, extra
whitespace, trailing punctuation, filler words, ``10`` versus
``"10"`` versus ``10.0``, a fresh ``request_id``) does not reset the
repeated-action or retry counters. The second layer compares each
call with recent calls to the same tool and counts near duplicates:
calls whose argument features overlap at or above a similarity
threshold. That catches a model that keeps rewording the same call
instead of making progress.

The circuit breaker covers a different failure shape: a tool that
keeps raising no matter what arguments it gets. The retry cap only
counts identical actions, so a model can hammer a broken tool with
varied arguments until the step budget runs out. After a threshold of
consecutive handler failures the breaker opens for that tool: further
calls are denied without running the handler or charging the tool
cost, the model can pivot to another tool, and after a cooldown
measured in executed actions one probe call is let through. A
successful probe closes the breaker; a failing probe reopens it for
a longer cooldown, grown by a backoff multiplier up to a cap, so a
tool that stays down is probed less and less often instead of at a
fixed rate forever. Repeated attempts against an open circuit end the
run, so a model that ignores the denial cannot burn the whole budget
on blocked calls. Only handler failures count. Validation errors,
unknown tools, and allowlist denials are the caller's fault, not
evidence that the tool is down, and a success resets the count.

Near-duplicate detection is deliberately conservative, because
legitimately varied calls often look similar. It only compares calls
to the same tool inside a short recent window, it needs a minimum
amount of argument evidence before it can fire, its cap is higher
than the exact-repeat cap, and two common progress shapes are exempt:
a numeric argument moving strictly in one direction (pagination,
offsets, counters) and an id argument taking a fresh value on every
call (batch work over distinct records). Both exemptions trade a
little detection power for far fewer false positives, and the step
budget and no-progress guardrail still apply to exempt calls.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

from .errors import (
    CircuitOpenError,
    FailureKind,
    GuardrailError,
    ToolNotAllowedError,
)

# Argument keys whose value is expected to change on every call even
# when the call itself is the same. They are dropped during
# canonicalisation, but only when other arguments remain, so a call
# whose only argument is a request id does not collapse into every
# other such call. A plain ``id`` or ``ticket_id`` is never volatile:
# changing it usually means working on a different record.
DEFAULT_VOLATILE_ARGUMENT_KEYS = frozenset(
    {
        "request_id",
        "trace_id",
        "correlation_id",
        "idempotency_key",
        "nonce",
        "timestamp",
        "ts",
    }
)

# Filler words dropped from string arguments during canonicalisation.
# The list is small and closed on purpose: these words rarely change
# what a tool call means, and a model padding a query with them is
# still issuing the same call.
_FILLER_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "for",
        "in",
        "of",
        "on",
        "or",
        "please",
        "thanks",
        "thank",
        "the",
        "to",
        "you",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NUMERIC_STRING_RE = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")

# How many recent actions near-duplicate detection looks back over.
# Similar calls spread further apart than this are treated as
# separate episodes of work, not one loop.
NEAR_DUPLICATE_WINDOW = 16

# Minimum argument features on each side before similarity counts as
# evidence. A single differing argument (one id, one value) can
# never be a near duplicate, no matter how the rest looks. A perfect
# feature match needs one feature less, because the same tokens in a
# different order are the same call in a way that needs no threshold.
_MIN_FEATURES = 3
_MIN_FEATURES_EXACT_FEATURES = 2


def _canonical_number(value: float) -> int | float:
    if math.isfinite(value) and value == int(value) and abs(value) < 1e15:
        return int(value)
    return value


def _canonical_string(value: str) -> Any:
    text = unicodedata.normalize("NFKC", value).strip().casefold()
    if _NUMERIC_STRING_RE.fullmatch(text):
        try:
            return _canonical_number(float(text))
        except ValueError:
            pass
    tokens = _TOKEN_RE.findall(text)
    kept = [token for token in tokens if token not in _FILLER_WORDS]
    if kept:
        # Word order is preserved here. Reordering is handled by the
        # similarity layer, where token sets ignore order.
        return " ".join(kept)
    # Nothing but filler or punctuation: fall back to the collapsed
    # text so distinct values stay distinct.
    return " ".join(text.split())


def canonicalize_arguments(
    arguments: dict,
    volatile_keys: frozenset[str] | None = None,
) -> dict:
    """Return the canonical form of a tool call's arguments.

    Canonicalisation is for loop detection only. The tool handler
    always receives the original arguments. The rules are:

    - dict keys are sorted by the fingerprint serialisation, and
      top-level volatile keys (see
      ``DEFAULT_VOLATILE_ARGUMENT_KEYS``) are dropped when other
      arguments remain;
    - strings are unicode-normalised, case-folded, stripped of
      punctuation and filler words, and collapsed to single spaces;
    - numeric strings, ints, and whole floats unify (``"10"``,
      ``10``, and ``10.0`` are the same), while booleans stay
      distinct from numbers;
    - lists and tuples of scalars are sorted, because reordering a
      set of ids or tags is not a new call. Lists containing dicts
      or lists keep their order, since order is more likely to mean
      something there;
    - sets become sorted lists, and non-JSON values fall back to
      their string form so state stays checkpoint-safe.
    """
    volatile = (
        DEFAULT_VOLATILE_ARGUMENT_KEYS if volatile_keys is None else volatile_keys
    )
    result = _canonicalize_value(arguments, volatile, top_level=True)
    return result if isinstance(result, dict) else {"value": result}


def _canonicalize_value(value: Any, volatile: frozenset[str], top_level: bool = False) -> Any:
    if isinstance(value, dict):
        items = [(str(key), item) for key, item in value.items()]
        if top_level and len(items) > 1:
            kept = [(key, item) for key, item in items if key not in volatile]
            # Dropping must never empty the arguments: if every key
            # is volatile, keep them all.
            if kept:
                items = kept
        return {
            key: _canonicalize_value(item, volatile) for key, item in items
        }
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            return str(value)
        return _canonical_number(value)
    if isinstance(value, str):
        return _canonical_string(value)
    if isinstance(value, (list, tuple)):
        items = [_canonicalize_value(item, volatile) for item in value]
        if all(
            item is None or isinstance(item, (str, int, float, bool))
            for item in items
        ):
            items = sorted(items, key=lambda item: json.dumps(item, sort_keys=True))
        return items
    if isinstance(value, (set, frozenset)):
        items = [_canonicalize_value(item, volatile) for item in value]
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True, default=str))
    if value is None:
        return None
    return _canonical_string(str(value))


def action_fingerprint(
    tool_name: str,
    arguments: dict,
    canonicalize: bool = True,
    volatile_keys: frozenset[str] | None = None,
) -> str:
    """Fingerprint a tool call for repeat, retry, and cycle checks.

    With ``canonicalize`` on (the default) the fingerprint is taken
    over canonicalised arguments, so cosmetic variation does not
    reset the counters. Turn it off to recover exact-argument
    fingerprinting.
    """
    effective = (
        canonicalize_arguments(arguments, volatile_keys) if canonicalize else arguments
    )
    payload = json.dumps(
        {"tool": tool_name, "arguments": effective},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _argument_features(canonical: dict) -> frozenset[tuple[str, str]]:
    """Flatten canonical arguments into (path, token) features.

    Strings contribute one feature per token, so rewording, word
    order, and small additions change the feature set gradually
    instead of all at once. Other scalars contribute one feature
    each, tagged by type so ``True`` and ``1`` stay distinct. List
    position is not part of the path, so reordering a list does not
    change its features.
    """
    features: set[tuple[str, str]] = set()

    def walk(path: str, value: Any) -> None:
        if isinstance(value, dict):
            if not value:
                features.add((path, "empty-object"))
            for key in sorted(value):
                walk(f"{path}.{key}" if path else key, value[key])
        elif isinstance(value, list):
            if not value:
                features.add((path, "empty-list"))
            for item in value:
                walk(path, item)
        elif isinstance(value, bool):
            features.add((path, f"bool:{value}"))
        elif isinstance(value, (int, float)):
            features.add((path, f"number:{value}"))
        elif value is None:
            features.add((path, "null"))
        else:
            tokens = _TOKEN_RE.findall(str(value))
            if tokens:
                for token in tokens:
                    features.add((path, f"token:{token}"))
            else:
                features.add((path, f"text:{value}"))

    walk("", canonical)
    return frozenset(features)


def argument_similarity(
    first: dict,
    second: dict,
    volatile_keys: frozenset[str] | None = None,
) -> float:
    """Similarity of two argument dicts, from 0.0 to 1.0.

    The score is the Dice coefficient over argument features:
    ``2 * |shared| / (|first| + |second|)``. Identical canonical
    arguments score 1.0. Adding one token to a four-token query
    scores about 0.89. Two calls that share no features score 0.0.
    The score says nothing about whether either call is a good idea;
    it only measures how alike the arguments are.
    """
    first_features = _argument_features(
        canonicalize_arguments(first, volatile_keys)
    )
    second_features = _argument_features(
        canonicalize_arguments(second, volatile_keys)
    )
    return _feature_similarity(first_features, second_features)


def _feature_similarity(
    first: frozenset[tuple[str, str]], second: frozenset[tuple[str, str]]
) -> float:
    if not first and not second:
        return 1.0
    if not first or not second:
        return 0.0
    return 2 * len(first & second) / (len(first) + len(second))


def _leaf_values(canonical: dict) -> dict[str, Any]:
    """Map each leaf path to its value, for exemption checks.

    Lists are leaves: their canonical form is already order-stable
    for scalar lists, and treating a whole list as one value keeps
    the exemption rules simple and predictable.
    """
    leaves: dict[str, Any] = {}

    def walk(path: str, value: Any) -> None:
        if isinstance(value, dict) and value:
            for key in sorted(value):
                walk(f"{path}.{key}" if path else key, value[key])
        else:
            leaves[path] = value

    walk("", canonical)
    return leaves


def _is_id_path(path: str) -> bool:
    leaf = path.rsplit(".", 1)[-1]
    return leaf == "id" or leaf.endswith("_id") or leaf.endswith("_key")


def _progress_exemption(cluster: list[dict], candidate: dict) -> str | None:
    """Return why a similar cluster looks like progress, or None.

    ``cluster`` holds the canonical arguments of earlier similar
    calls in order, ``candidate`` the call being checked. Two shapes
    are exempt, and only when every other argument is identical
    across the whole cluster:

    - numeric progression: the only differing leaves are numbers,
      and each one moves strictly in a single direction through the
      cluster and into the candidate (page 1, 2, 3; offset 0, 50,
      100). Jitter such as 10, 11, 10 is not monotonic and is not
      exempt.
    - distinct ids: the only differing leaves are id-like keys and
      every call carries a fresh value (classifying ticket after
      ticket with the same settings). Repeating an id breaks the
      exemption.

    A model could in principle evade detection by always inventing a
    fresh id or stepping a counter. That behaviour is
    indistinguishable from real batch and pagination work, so the
    guardrail lets it pass and leaves it to the step budget and the
    no-progress check.
    """
    sequence = cluster + [candidate]
    leaf_maps = [_leaf_values(item) for item in sequence]
    paths = set(leaf_maps[0])
    if any(set(leaf_map) != paths for leaf_map in leaf_maps):
        return None
    differing = [
        path
        for path in sorted(paths)
        if len({json.dumps(leaf_map[path], sort_keys=True, default=str)
                for leaf_map in leaf_maps}) > 1
    ]
    if not differing:
        return None

    if all(
        all(
            isinstance(leaf_map[path], (int, float))
            and not isinstance(leaf_map[path], bool)
            for leaf_map in leaf_maps
        )
        for path in differing
    ):
        monotonic = True
        for path in differing:
            values = [leaf_map[path] for leaf_map in leaf_maps]
            increasing = all(b > a for a, b in zip(values, values[1:]))
            decreasing = all(b < a for a, b in zip(values, values[1:]))
            if not (increasing or decreasing):
                monotonic = False
                break
        if monotonic:
            return "numeric progression"

    if all(_is_id_path(path) for path in differing):
        fresh = True
        for path in differing:
            values = [
                json.dumps(leaf_map[path], sort_keys=True, default=str)
                for leaf_map in leaf_maps
            ]
            if len(set(values)) != len(values):
                fresh = False
                break
        if fresh:
            return "distinct ids"

    return None


@dataclass
class GuardrailConfig:
    # None means every registered tool is allowed. An empty set denies all.
    allowed_tools: frozenset[str] | None = None
    # Identical failed actions allowed before RETRY_EXHAUSTED.
    max_retries: int = 2
    # Identical actions (success or failure) allowed before LOOP_DETECTED.
    # Identity is judged on canonicalised arguments unless
    # canonicalize_arguments is off.
    max_repeated_action: int = 3
    # Consecutive reflections reporting no progress before NO_PROGRESS.
    max_no_progress: int = 3
    # Observations longer than this are truncated before the model sees them.
    max_observation_chars: int = 4000
    # Canonicalise arguments before fingerprinting and similarity
    # checks. Off restores exact-argument fingerprinting; the
    # similarity layer still compares canonical features, so set
    # max_near_duplicate_action to 0 as well for the old behaviour.
    canonicalize_arguments: bool = True
    # Argument keys dropped during canonicalisation when other
    # arguments remain. See DEFAULT_VOLATILE_ARGUMENT_KEYS.
    volatile_argument_keys: frozenset[str] = DEFAULT_VOLATILE_ARGUMENT_KEYS
    # Near-duplicate calls to the same tool allowed inside the recent
    # window before LOOP_DETECTED. Higher than the exact cap because
    # similarity is a judgement call, not an identity. 0 disables
    # near-duplicate detection.
    max_near_duplicate_action: int = 4
    # Dice similarity at or above which two calls to the same tool
    # count as near duplicates.
    near_duplicate_threshold: float = 0.85
    # Consecutive handler failures for one tool before its circuit
    # breaker opens and further calls are denied without running the
    # handler. Counts failures of that tool only; calls to other
    # tools in between do not reset it, a success does. Validation
    # errors and unknown tools do not count. 0 disables the breaker.
    circuit_breaker_threshold: int = 5
    # Executed actions (any tool) that must pass after the breaker
    # opens before one half-open probe call is let through. Denied
    # calls do not advance the cooldown, so hammering an open circuit
    # cannot earn a probe. 0 lets the next call probe immediately.
    circuit_breaker_cooldown_actions: int = 8
    # Denied calls against an open circuit allowed before the run
    # stops with circuit_open. Gives the model a few chances to pivot
    # to another tool without letting it burn the budget on blocked
    # calls. 0 stops the run on the first denied call.
    circuit_breaker_max_blocked_attempts: int = 3
    # Growth factor for the cooldown after each failed half-open
    # probe. The first cooldown is circuit_breaker_cooldown_actions;
    # each probe that fails multiplies the next cooldown by this
    # factor (rounded up), so a long outage is probed at a decaying
    # rate instead of a fixed one. A successful probe resets the
    # cooldown to the base value. 1.0 restores the fixed cooldown.
    # There is deliberately no random jitter: the cooldown clock
    # counts executed actions, and keeping the schedule a pure
    # function of the failure history keeps checkpoints, replay, and
    # evals exactly reproducible. Callers who need to decorrelate
    # many independent runs should vary the base cooldown per run.
    circuit_breaker_backoff_multiplier: float = 2.0
    # Upper bound for the grown cooldown, in executed actions. The
    # cap never shortens the first cooldown: if it is below
    # circuit_breaker_cooldown_actions, the base value wins. 0 means
    # no cap, so the cooldown keeps growing for as long as probes
    # keep failing.
    circuit_breaker_max_cooldown_actions: int = 64

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if self.max_repeated_action < 1:
            raise ValueError("max_repeated_action must be >= 1")
        if self.max_no_progress < 1:
            raise ValueError("max_no_progress must be >= 1")
        if self.max_observation_chars < 16:
            raise ValueError("max_observation_chars must be >= 16")
        if self.max_near_duplicate_action < 0:
            raise ValueError("max_near_duplicate_action must be >= 0")
        if not 0.0 < self.near_duplicate_threshold <= 1.0:
            raise ValueError("near_duplicate_threshold must be in (0, 1]")
        if self.circuit_breaker_threshold < 0:
            raise ValueError("circuit_breaker_threshold must be >= 0")
        if self.circuit_breaker_cooldown_actions < 0:
            raise ValueError("circuit_breaker_cooldown_actions must be >= 0")
        if self.circuit_breaker_max_blocked_attempts < 0:
            raise ValueError(
                "circuit_breaker_max_blocked_attempts must be >= 0"
            )
        if not math.isfinite(self.circuit_breaker_backoff_multiplier) or (
            self.circuit_breaker_backoff_multiplier < 1.0
        ):
            raise ValueError(
                "circuit_breaker_backoff_multiplier must be finite "
                "and >= 1.0"
            )
        if self.circuit_breaker_max_cooldown_actions < 0:
            raise ValueError(
                "circuit_breaker_max_cooldown_actions must be >= 0"
            )

    def to_dict(self) -> dict:
        return {
            "allowed_tools": (
                None if self.allowed_tools is None else sorted(self.allowed_tools)
            ),
            "max_retries": self.max_retries,
            "max_repeated_action": self.max_repeated_action,
            "max_no_progress": self.max_no_progress,
            "max_observation_chars": self.max_observation_chars,
            "canonicalize_arguments": self.canonicalize_arguments,
            "volatile_argument_keys": sorted(self.volatile_argument_keys),
            "max_near_duplicate_action": self.max_near_duplicate_action,
            "near_duplicate_threshold": self.near_duplicate_threshold,
            "circuit_breaker_threshold": self.circuit_breaker_threshold,
            "circuit_breaker_cooldown_actions": (
                self.circuit_breaker_cooldown_actions
            ),
            "circuit_breaker_max_blocked_attempts": (
                self.circuit_breaker_max_blocked_attempts
            ),
            "circuit_breaker_backoff_multiplier": (
                self.circuit_breaker_backoff_multiplier
            ),
            "circuit_breaker_max_cooldown_actions": (
                self.circuit_breaker_max_cooldown_actions
            ),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GuardrailConfig":
        allowed = data.get("allowed_tools")
        volatile = data.get("volatile_argument_keys")
        return cls(
            allowed_tools=None if allowed is None else frozenset(allowed),
            max_retries=data.get("max_retries", 2),
            max_repeated_action=data.get("max_repeated_action", 3),
            max_no_progress=data.get("max_no_progress", 3),
            max_observation_chars=data.get("max_observation_chars", 4000),
            canonicalize_arguments=data.get("canonicalize_arguments", True),
            volatile_argument_keys=(
                DEFAULT_VOLATILE_ARGUMENT_KEYS
                if volatile is None
                else frozenset(volatile)
            ),
            max_near_duplicate_action=data.get("max_near_duplicate_action", 4),
            near_duplicate_threshold=data.get("near_duplicate_threshold", 0.85),
            circuit_breaker_threshold=data.get("circuit_breaker_threshold", 5),
            circuit_breaker_cooldown_actions=data.get(
                "circuit_breaker_cooldown_actions", 8
            ),
            circuit_breaker_max_blocked_attempts=data.get(
                "circuit_breaker_max_blocked_attempts", 3
            ),
            circuit_breaker_backoff_multiplier=data.get(
                "circuit_breaker_backoff_multiplier", 2.0
            ),
            circuit_breaker_max_cooldown_actions=data.get(
                "circuit_breaker_max_cooldown_actions", 64
            ),
        )


@dataclass
class GuardrailState:
    action_counts: dict[str, int] = field(default_factory=dict)
    failed_action_counts: dict[str, int] = field(default_factory=dict)
    consecutive_no_progress: int = 0
    recent_fingerprints: list[str] = field(default_factory=list)
    # Recent actions as {"tool": name, "arguments": canonical dict},
    # oldest first, capped at NEAR_DUPLICATE_WINDOW. Canonical
    # arguments are JSON data, so checkpoints carry them as-is.
    recent_actions: list[dict] = field(default_factory=list)
    # Circuit breaker state, per tool. All plain JSON data so a
    # checkpoint carries an open circuit across a resume instead of
    # resetting it. circuit_opened_at maps a tool to the
    # recorded_action_count at the moment its breaker opened; its
    # presence means the circuit is open (or half-open once the
    # cooldown has passed).
    tool_consecutive_failures: dict[str, int] = field(default_factory=dict)
    circuit_opened_at: dict[str, int] = field(default_factory=dict)
    circuit_blocked_attempts: dict[str, int] = field(default_factory=dict)
    # Current required cooldown per open tool, after backoff growth.
    # Absent means the base cooldown from the config, which is also
    # how state written before backoff existed is read.
    circuit_cooldown_actions: dict[str, int] = field(default_factory=dict)
    # Total executed actions recorded. This is the circuit breaker
    # cooldown clock: denied calls are not recorded and do not
    # advance it.
    recorded_action_count: int = 0

    def to_dict(self) -> dict:
        return {
            "action_counts": dict(self.action_counts),
            "failed_action_counts": dict(self.failed_action_counts),
            "consecutive_no_progress": self.consecutive_no_progress,
            "recent_fingerprints": list(self.recent_fingerprints),
            "recent_actions": [
                {"tool": item["tool"], "arguments": item["arguments"]}
                for item in self.recent_actions
            ],
            "tool_consecutive_failures": dict(self.tool_consecutive_failures),
            "circuit_opened_at": dict(self.circuit_opened_at),
            "circuit_blocked_attempts": dict(self.circuit_blocked_attempts),
            "circuit_cooldown_actions": dict(self.circuit_cooldown_actions),
            "recorded_action_count": self.recorded_action_count,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "GuardrailState":
        recent_actions = []
        for item in data.get("recent_actions", []):
            if isinstance(item, dict) and "tool" in item:
                recent_actions.append(
                    {
                        "tool": item["tool"],
                        "arguments": item.get("arguments", {}),
                    }
                )
        return cls(
            action_counts=dict(data.get("action_counts", {})),
            failed_action_counts=dict(data.get("failed_action_counts", {})),
            consecutive_no_progress=data.get("consecutive_no_progress", 0),
            recent_fingerprints=list(data.get("recent_fingerprints", [])),
            recent_actions=recent_actions[-NEAR_DUPLICATE_WINDOW:],
            tool_consecutive_failures=dict(
                data.get("tool_consecutive_failures", {})
            ),
            circuit_opened_at=dict(data.get("circuit_opened_at", {})),
            circuit_blocked_attempts=dict(
                data.get("circuit_blocked_attempts", {})
            ),
            circuit_cooldown_actions=dict(
                data.get("circuit_cooldown_actions", {})
            ),
            recorded_action_count=data.get("recorded_action_count", 0),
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

    def _canonical(self, arguments: dict) -> dict:
        return canonicalize_arguments(
            arguments, self.config.volatile_argument_keys
        )

    def circuit_state(self, tool_name: str) -> str:
        """Breaker state for one tool: closed, open, or half_open.

        Half-open means the cooldown has passed and the next call to
        the tool is let through as a probe. A successful probe closes
        the breaker; a probe whose handler fails reopens it for a
        longer, backed-off cooldown.
        """
        opened_at = self.state.circuit_opened_at.get(tool_name)
        if opened_at is None or self.config.circuit_breaker_threshold == 0:
            return "closed"
        elapsed = self.state.recorded_action_count - opened_at
        if elapsed >= self._current_cooldown(tool_name):
            return "half_open"
        return "open"

    def _current_cooldown(self, tool_name: str) -> int:
        return self.state.circuit_cooldown_actions.get(
            tool_name, self.config.circuit_breaker_cooldown_actions
        )

    def circuit_cooldown_actions(self, tool_name: str) -> int | None:
        """Current cooldown for an open tool, or None if closed.

        This is the number of executed actions that must pass after
        the breaker last opened before a probe is let through. It
        grows by the backoff multiplier after each failed probe, up
        to the configured cap, and resets when a call succeeds.
        """
        if tool_name not in self.state.circuit_opened_at:
            return None
        if self.config.circuit_breaker_threshold == 0:
            return None
        return self._current_cooldown(tool_name)

    def _check_circuit(self, tool_name: str) -> None:
        if self.config.circuit_breaker_threshold == 0:
            return
        opened_at = self.state.circuit_opened_at.get(tool_name)
        if opened_at is None:
            return
        elapsed = self.state.recorded_action_count - opened_at
        cooldown = self._current_cooldown(tool_name)
        if elapsed >= cooldown:
            return  # Half-open: let one probe call through.
        blocked = self.state.circuit_blocked_attempts.get(tool_name, 0) + 1
        self.state.circuit_blocked_attempts[tool_name] = blocked
        failures = self.state.tool_consecutive_failures.get(tool_name, 0)
        message = (
            f"circuit open for {tool_name}: {failures} consecutive "
            f"handler failures; probe allowed after "
            f"{cooldown - elapsed} more executed actions"
        )
        if blocked > self.config.circuit_breaker_max_blocked_attempts:
            raise GuardrailError(
                message
                + f"; {blocked} blocked attempts exceeds the limit of "
                f"{self.config.circuit_breaker_max_blocked_attempts}",
                kind=FailureKind.CIRCUIT_OPEN,
            )
        raise CircuitOpenError(message)

    def check_before_action(self, tool_name: str, arguments: dict) -> str:
        """Allowlist, circuit, retry, and loop checks.

        Returns the action fingerprint. A call denied by an open
        circuit raises CircuitOpenError, which is recoverable: the
        handler does not run and the model can choose another tool.
        Repeated attempts against an open circuit raise
        GuardrailError instead and end the run.

        Loop detection covers three shapes: the same action repeated
        past the cap (judged on canonicalised arguments, so cosmetic
        variation does not reset the count), a two-action cycle
        (A, B, A, B) where each action is individually under the cap
        but the pair oscillates, and near duplicates, where repeated
        calls to the same tool stay at or above the similarity
        threshold without a progress shape that explains them.
        """
        self.check_allowed(tool_name)
        self._check_circuit(tool_name)
        fingerprint = action_fingerprint(
            tool_name,
            arguments,
            canonicalize=self.config.canonicalize_arguments,
            volatile_keys=self.config.volatile_argument_keys,
        )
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
        self._check_near_duplicate(tool_name, arguments)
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

    def _check_near_duplicate(self, tool_name: str, arguments: dict) -> None:
        cap = self.config.max_near_duplicate_action
        if cap == 0:
            return
        candidate = self._canonical(arguments)
        candidate_features = _argument_features(candidate)
        cluster: list[dict] = []
        for item in self.state.recent_actions:
            if item["tool"] != tool_name:
                continue
            prior = item["arguments"]
            prior_features = _argument_features(prior)
            similarity = _feature_similarity(candidate_features, prior_features)
            smaller = min(len(candidate_features), len(prior_features))
            enough_evidence = smaller >= _MIN_FEATURES or (
                similarity == 1.0 and smaller >= _MIN_FEATURES_EXACT_FEATURES
            )
            if enough_evidence and similarity >= self.config.near_duplicate_threshold:
                cluster.append(prior)
        if len(cluster) < cap:
            return
        if _progress_exemption(cluster, candidate) is not None:
            return
        raise GuardrailError(
            f"loop detected: {tool_name} already ran {len(cluster)} times "
            f"with near-duplicate arguments "
            f"(similarity >= {self.config.near_duplicate_threshold})",
            kind=FailureKind.LOOP_DETECTED,
        )

    def _record_circuit_outcome(
        self, tool_name: str, ok: bool, failure_kind: str | None
    ) -> None:
        if ok:
            self.state.tool_consecutive_failures.pop(tool_name, None)
            self.state.circuit_opened_at.pop(tool_name, None)
            self.state.circuit_blocked_attempts.pop(tool_name, None)
            self.state.circuit_cooldown_actions.pop(tool_name, None)
            return
        if failure_kind not in (None, FailureKind.TOOL_ERROR.value):
            return
        failures = self.state.tool_consecutive_failures.get(tool_name, 0) + 1
        self.state.tool_consecutive_failures[tool_name] = failures
        threshold = self.config.circuit_breaker_threshold
        if threshold > 0 and failures >= threshold:
            # Opens the breaker, or reopens it after a failed probe.
            # The cooldown clock starts at this action, and the model
            # gets a fresh set of blocked attempts to pivot with. A
            # reopening grows the cooldown by the backoff multiplier,
            # capped, so repeated failed probes against a tool that
            # stays down get rarer instead of repeating at the base
            # rate. A base cooldown of 0 stays 0: the caller asked
            # for immediate probes.
            base = self.config.circuit_breaker_cooldown_actions
            if tool_name in self.state.circuit_opened_at:
                previous = self._current_cooldown(tool_name)
                grown = math.ceil(
                    previous
                    * self.config.circuit_breaker_backoff_multiplier
                )
                if grown == previous and previous > 0 and (
                    self.config.circuit_breaker_backoff_multiplier > 1.0
                ):
                    grown = previous + 1
                cap = self.config.circuit_breaker_max_cooldown_actions
                if cap > 0:
                    grown = min(grown, max(cap, base))
                self.state.circuit_cooldown_actions[tool_name] = grown
            else:
                self.state.circuit_cooldown_actions[tool_name] = base
            self.state.circuit_opened_at[tool_name] = (
                self.state.recorded_action_count
            )
            self.state.circuit_blocked_attempts[tool_name] = 0

    def record_action(
        self,
        fingerprint: str,
        ok: bool,
        tool_name: str | None = None,
        arguments: dict | None = None,
        failure_kind: str | None = None,
    ) -> None:
        """Record an executed action and update every counter.

        ``failure_kind`` is the taxonomy kind of a failed call. Only
        handler failures (``tool_error``, or a failure recorded
        without a kind) count toward the circuit breaker. Validation
        errors and unknown tools say nothing about tool health, so
        they neither trip nor reset the breaker. A success always
        resets the tool's failure count and closes its circuit,
        which is what makes a successful half-open probe close it.
        """
        self.state.recorded_action_count += 1
        if tool_name is not None:
            self._record_circuit_outcome(tool_name, ok, failure_kind)
        self.state.action_counts[fingerprint] = (
            self.state.action_counts.get(fingerprint, 0) + 1
        )
        self.state.recent_fingerprints.append(fingerprint)
        # Keep only what cycle detection needs.
        self.state.recent_fingerprints = self.state.recent_fingerprints[-8:]
        if tool_name is not None and arguments is not None:
            # Near-duplicate detection compares canonical arguments,
            # so store that form. It is JSON data and checkpoint-safe.
            self.state.recent_actions.append(
                {"tool": tool_name, "arguments": self._canonical(arguments)}
            )
            self.state.recent_actions = self.state.recent_actions[
                -NEAR_DUPLICATE_WINDOW:
            ]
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
