"""Speculative decoding acceptance contracts for inference serving.

Speculative decoding pairs a cheap draft model with the target
model. The draft proposes ``gamma`` tokens, the target verifies
them in one parallel pass, the longest accepted prefix is kept,
and one extra token comes from the target distribution at the
first disagreement. When the draft usually agrees with the target,
several tokens land per target pass. When it does not, the draft
work is thrown away and decoding is slower than plain target
decoding. Which side of that line a deployment sits on depends on
three numbers the caller can measure: the per-token acceptance
rate, the draft cost relative to one target token, and the cost of
one verification pass relative to one target token.

This module is arithmetic, not serving. There is no model, no GPU,
and no network here. The caller supplies measured acceptance and
cost ratios; the planner returns expected tokens per round,
expected speedup against plain decoding, the acceptance rate at
which speculation breaks even, and the draft length that
maximises expected speedup. Nothing here invents an acceptance
rate: it is a required input with no default, because a guessed
rate is how a slowdown ships dressed as an optimisation.

The standard expectation, for independent per-token acceptance
with rate ``alpha`` and draft length ``gamma``, is

    expected tokens per round = (1 - alpha ** (gamma + 1))
                                / (1 - alpha)

which counts the accepted prefix plus the bonus token, and tends
to ``gamma + 1`` as acceptance tends to one. Expected cost per
round is ``gamma * draft_cost_ratio + verify_cost_ratio``, in
units of one plain target token. Speedup is tokens divided by
cost. Verification is often quoted as costing about one target
step because the drafted positions are scored in parallel, but
that stops being true once the batch is compute bound, so
``verify_cost_ratio`` is an explicit input rather than a baked-in
one.

Three mechanisms do the work:

- Break-even analysis. ``break_even_acceptance`` solves for the
  acceptance rate where expected speedup crosses one, and returns
  ``None`` when no acceptance rate can win, which happens when
  even a perfect draft costs more than the tokens it returns.
  A configuration below break-even should not be deployed, and
  the contract below says so in those terms.
- Draft length choice. ``choose_draft_length`` scores every
  length in a range and picks the best expected speedup,
  preferring the shorter draft on ties, because a longer draft
  holds more key-value state and wastes more work on rejection
  for the same return. It also reports whether the best length
  beats plain decoding at all, so "do not speculate" is a
  first-class answer.
- Acceptance contracts over observed traces. A caller states
  minimum acceptance, minimum realised speedup, and maximum
  wasted draft fraction. ``AcceptanceContract.check`` scores a
  recorded trace of rounds (drafted and accepted counts) against
  those clauses and names every clause that failed, with the
  measured value beside the bound. This is the guardrail that
  catches acceptance drifting after a model, prompt mix, or
  temperature change.

``AdaptiveDraftLength`` closes the loop for serving code that can
change draft length between rounds. It keeps a sliding window of
recent rounds, estimates acceptance from the window by maximum
likelihood (accepted over drafted understates the rate, because a
rejection truncates the round and the untested tail was never
given the chance to agree), and sets the
next draft length to the optimum for that estimate, bounded by a
caller range. When the window says speculation cannot win at any
length, it returns zero, meaning decode plainly until the window
improves. The estimate is only as fresh as the window, and the
controller states its window size rather than hiding it.

Limits, stated plainly. Independence of per-token acceptance is a
modelling convenience: real acceptance is correlated within a
round and varies by position, domain, and sampling temperature.
Cost ratios are caller measurements that shift with batch size
and hardware, and this module models neither memory bandwidth
nor scheduling. Read the numbers as a comparison between
configurations under one stated model and as a deployment gate,
not as a prediction of a specific server's latency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

__all__ = [
    "AcceptanceContract",
    "AdaptiveDraftLength",
    "ContractReport",
    "DraftLengthChoice",
    "RoundRecord",
    "SpeculativeConfig",
    "SpeculativePlanner",
]


def _check_int(name: str, value: int, *, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")


def _check_number(name: str, value: float, *, minimum: float,
                  maximum: float | None = None,
                  exclusive_minimum: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if exclusive_minimum and value <= minimum:
        raise ValueError(f"{name} must be above {minimum}, got {value}")
    if not exclusive_minimum and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}, got {value}")


@dataclass(frozen=True)
class SpeculativeConfig:
    """One speculative decoding configuration, in caller units.

    ``acceptance_rate`` is the measured probability that a drafted
    token is accepted. It has no default on purpose.
    ``draft_cost_ratio`` is the cost of one draft token divided by
    the cost of one plain target token. ``verify_cost_ratio`` is
    the cost of one verification pass in the same units; it
    defaults to one, the usual memory-bound approximation, and
    callers running compute-bound batches should measure it.
    """

    draft_length: int
    acceptance_rate: float
    draft_cost_ratio: float
    verify_cost_ratio: float = 1.0

    def __post_init__(self) -> None:
        _check_int("draft_length", self.draft_length, minimum=1)
        _check_number("acceptance_rate", self.acceptance_rate,
                      minimum=0.0, maximum=1.0)
        _check_number("draft_cost_ratio", self.draft_cost_ratio,
                      minimum=0.0, exclusive_minimum=True)
        _check_number("verify_cost_ratio", self.verify_cost_ratio,
                      minimum=0.0, exclusive_minimum=True)


@dataclass(frozen=True)
class DraftLengthChoice:
    """The best draft length found, and whether it beats plain."""

    draft_length: int
    expected_tokens_per_round: float
    expected_speedup: float
    beats_plain_decoding: bool
    scored: tuple[tuple[int, float], ...]

    def to_dict(self) -> dict:
        return {
            "draft_length": self.draft_length,
            "expected_tokens_per_round": self.expected_tokens_per_round,
            "expected_speedup": self.expected_speedup,
            "beats_plain_decoding": self.beats_plain_decoding,
            "scored": [list(pair) for pair in self.scored],
        }


@dataclass(frozen=True)
class RoundRecord:
    """One observed speculative round: drafted and accepted counts.

    Accepted counts only drafted tokens kept. The bonus token from
    the target distribution is added by the accounting, not stored
    here, so ``accepted`` never exceeds ``drafted``.
    """

    drafted: int
    accepted: int

    def __post_init__(self) -> None:
        _check_int("drafted", self.drafted, minimum=1)
        _check_int("accepted", self.accepted, minimum=0)
        if self.accepted > self.drafted:
            raise ValueError(
                f"accepted {self.accepted} exceeds drafted {self.drafted}")


@dataclass(frozen=True)
class ContractReport:
    """Measured trace statistics against an acceptance contract."""

    rounds: int
    drafted_tokens: int
    accepted_tokens: int
    acceptance_rate: float
    mean_tokens_per_round: float
    wasted_draft_fraction: float
    realised_speedup: float
    failures: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return not self.failures

    def to_dict(self) -> dict:
        return {
            "rounds": self.rounds,
            "drafted_tokens": self.drafted_tokens,
            "accepted_tokens": self.accepted_tokens,
            "acceptance_rate": self.acceptance_rate,
            "mean_tokens_per_round": self.mean_tokens_per_round,
            "wasted_draft_fraction": self.wasted_draft_fraction,
            "realised_speedup": self.realised_speedup,
            "passed": self.passed,
            "failures": list(self.failures),
        }


@dataclass(frozen=True)
class AcceptanceContract:
    """Deployment bounds a speculative setup must keep meeting.

    ``min_acceptance_rate`` and ``min_speedup`` are floors,
    ``max_wasted_draft_fraction`` is a ceiling on the share of
    drafted tokens thrown away. Cost ratios price the trace the
    same way the planner prices expectations, so a contract and a
    plan are comparable numbers.

    The acceptance figure is the maximum likelihood per-token
    rate, total accepted over total accepted plus rounds ending
    in rejection, not accepted over drafted. The plain share
    falls as draft length grows even at constant agreement,
    because a rejection truncates the round, so gating on it
    would punish exactly the long drafts that win when the draft
    is cheap. The wasted fraction keeps the plain share, since
    thrown-away work is what it measures. The two clauses can
    still pull against each other: a long cheap draft can pass
    acceptance and speedup while wasting most of what it drafts,
    and whether that trade is acceptable is the caller's bound
    to set.
    """

    min_acceptance_rate: float
    min_speedup: float
    max_wasted_draft_fraction: float
    draft_cost_ratio: float
    verify_cost_ratio: float = 1.0

    def __post_init__(self) -> None:
        _check_number("min_acceptance_rate", self.min_acceptance_rate,
                      minimum=0.0, maximum=1.0)
        _check_number("min_speedup", self.min_speedup,
                      minimum=0.0, exclusive_minimum=True)
        _check_number("max_wasted_draft_fraction",
                      self.max_wasted_draft_fraction,
                      minimum=0.0, maximum=1.0)
        _check_number("draft_cost_ratio", self.draft_cost_ratio,
                      minimum=0.0, exclusive_minimum=True)
        _check_number("verify_cost_ratio", self.verify_cost_ratio,
                      minimum=0.0, exclusive_minimum=True)

    def check(self, rounds: list[RoundRecord]) -> ContractReport:
        if not rounds:
            raise ValueError("rounds must not be empty")
        drafted = sum(record.drafted for record in rounds)
        accepted = sum(record.accepted for record in rounds)
        tokens = accepted + len(rounds)
        cost = (drafted * self.draft_cost_ratio
                + len(rounds) * self.verify_cost_ratio)
        rejections = sum(
            1 for record in rounds if record.accepted < record.drafted)
        acceptance = (1.0 if accepted + rejections == 0
                      else accepted / (accepted + rejections))
        wasted = (drafted - accepted) / drafted
        speedup = tokens / cost
        failures = []
        if acceptance < self.min_acceptance_rate:
            failures.append(
                f"acceptance {acceptance:.3f} below minimum "
                f"{self.min_acceptance_rate:.3f}")
        if speedup < self.min_speedup:
            failures.append(
                f"speedup {speedup:.3f} below minimum "
                f"{self.min_speedup:.3f}")
        if wasted > self.max_wasted_draft_fraction:
            failures.append(
                f"wasted draft fraction {wasted:.3f} above maximum "
                f"{self.max_wasted_draft_fraction:.3f}")
        return ContractReport(
            rounds=len(rounds),
            drafted_tokens=drafted,
            accepted_tokens=accepted,
            acceptance_rate=acceptance,
            mean_tokens_per_round=tokens / len(rounds),
            wasted_draft_fraction=wasted,
            realised_speedup=speedup,
            failures=tuple(failures),
        )


class SpeculativePlanner:
    """Expected-value arithmetic for speculative configurations."""

    @staticmethod
    def expected_tokens_per_round(config: SpeculativeConfig) -> float:
        alpha = config.acceptance_rate
        if alpha >= 1.0:
            return float(config.draft_length + 1)
        return (1.0 - alpha ** (config.draft_length + 1)) / (1.0 - alpha)

    @staticmethod
    def expected_cost_per_round(config: SpeculativeConfig) -> float:
        return (config.draft_length * config.draft_cost_ratio
                + config.verify_cost_ratio)

    @classmethod
    def expected_speedup(cls, config: SpeculativeConfig) -> float:
        return (cls.expected_tokens_per_round(config)
                / cls.expected_cost_per_round(config))

    @classmethod
    def break_even_acceptance(cls, draft_length: int,
                              draft_cost_ratio: float,
                              verify_cost_ratio: float = 1.0
                              ) -> float | None:
        """Acceptance where expected speedup crosses one.

        Returns ``None`` when even perfect acceptance cannot win,
        and ``0.0`` when speculation wins at any acceptance rate,
        which needs verification cheaper than one plain token.
        """
        _check_int("draft_length", draft_length, minimum=1)
        _check_number("draft_cost_ratio", draft_cost_ratio,
                      minimum=0.0, exclusive_minimum=True)
        _check_number("verify_cost_ratio", verify_cost_ratio,
                      minimum=0.0, exclusive_minimum=True)

        def speedup(alpha: float) -> float:
            return cls.expected_speedup(SpeculativeConfig(
                draft_length, alpha, draft_cost_ratio, verify_cost_ratio))

        if speedup(0.0) >= 1.0:
            return 0.0
        if speedup(1.0) < 1.0:
            return None
        low, high = 0.0, 1.0
        for _ in range(80):
            mid = (low + high) / 2.0
            if speedup(mid) < 1.0:
                low = mid
            else:
                high = mid
        return (low + high) / 2.0

    @classmethod
    def choose_draft_length(cls, acceptance_rate: float,
                            draft_cost_ratio: float,
                            verify_cost_ratio: float = 1.0,
                            max_draft_length: int = 16
                            ) -> DraftLengthChoice:
        _check_int("max_draft_length", max_draft_length, minimum=1)
        scored = []
        best_length = 1
        best_speedup = -1.0
        best_tokens = 0.0
        for length in range(1, max_draft_length + 1):
            config = SpeculativeConfig(
                length, acceptance_rate, draft_cost_ratio,
                verify_cost_ratio)
            speedup = cls.expected_speedup(config)
            scored.append((length, speedup))
            if speedup > best_speedup:
                best_length = length
                best_speedup = speedup
                best_tokens = cls.expected_tokens_per_round(config)
        return DraftLengthChoice(
            draft_length=best_length,
            expected_tokens_per_round=best_tokens,
            expected_speedup=best_speedup,
            beats_plain_decoding=best_speedup > 1.0,
            scored=tuple(scored),
        )


@dataclass
class AdaptiveDraftLength:
    """Draft length controller driven by a recent acceptance window.

    Feed each finished round to ``observe``; read ``draft_length``
    before the next round. Zero means the window estimate says no
    draft length beats plain decoding, so decode plainly. The
    controller still accepts observations while at zero only if
    the caller keeps probing with some draft; a caller that stops
    drafting entirely freezes the window, which is stated here
    rather than papered over.
    """

    draft_cost_ratio: float
    verify_cost_ratio: float = 1.0
    min_draft_length: int = 1
    max_draft_length: int = 16
    window_rounds: int = 32
    initial_draft_length: int = 4
    _window: list[RoundRecord] = field(default_factory=list,
                                       init=False, repr=False)
    _current: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        _check_number("draft_cost_ratio", self.draft_cost_ratio,
                      minimum=0.0, exclusive_minimum=True)
        _check_number("verify_cost_ratio", self.verify_cost_ratio,
                      minimum=0.0, exclusive_minimum=True)
        _check_int("min_draft_length", self.min_draft_length, minimum=1)
        _check_int("max_draft_length", self.max_draft_length, minimum=1)
        _check_int("window_rounds", self.window_rounds, minimum=1)
        _check_int("initial_draft_length", self.initial_draft_length,
                   minimum=1)
        if self.max_draft_length < self.min_draft_length:
            raise ValueError("max_draft_length below min_draft_length")
        if not (self.min_draft_length <= self.initial_draft_length
                <= self.max_draft_length):
            raise ValueError(
                "initial_draft_length outside the configured range")
        self._current = self.initial_draft_length

    @property
    def draft_length(self) -> int:
        return self._current

    @property
    def window_acceptance(self) -> float | None:
        """Maximum likelihood acceptance estimate from the window.

        Accepted divided by drafted understates the per-token rate,
        because a rejection truncates the round: positions after
        the first disagreement are never tested, yet the naive
        ratio charges them as failures. Under independent
        acceptance the likelihood of a round with ``a`` accepted of
        ``gamma`` drafted is ``alpha ** a * (1 - alpha)`` when
        ``a < gamma`` and ``alpha ** gamma`` when the whole draft
        is kept, so the estimate is total accepted over total
        accepted plus rounds that ended in rejection. The contract
        report keeps the plain accepted share, which answers a
        different question: how much draft work was thrown away.
        """
        if not self._window:
            return None
        accepted = sum(record.accepted for record in self._window)
        rejections = sum(
            1 for record in self._window
            if record.accepted < record.drafted)
        if accepted + rejections == 0:
            return 1.0
        return accepted / (accepted + rejections)

    def observe(self, record: RoundRecord) -> int:
        self._window.append(record)
        if len(self._window) > self.window_rounds:
            self._window = self._window[-self.window_rounds:]
        choice = SpeculativePlanner.choose_draft_length(
            self.window_acceptance, self.draft_cost_ratio,
            self.verify_cost_ratio,
            max_draft_length=self.max_draft_length)
        if not choice.beats_plain_decoding:
            self._current = 0
        else:
            self._current = max(self.min_draft_length,
                                choice.draft_length)
        return self._current
