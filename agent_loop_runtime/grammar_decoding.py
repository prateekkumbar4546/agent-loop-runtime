"""Grammar constrained decoding contracts for structured output.

Structured output fails in three different ways, and only
one of them is fixed by the usual token mask. A model can
emit a token the grammar forbids at this position, such as
a value where a key belongs. It can end the output early,
emitting end of sequence in a state that is not accepting.
And it can walk, one locally legal token at a time, into a
corner it cannot finish from: opening one more nested
array, or adding one more array element, when the tokens
left in the output budget no longer cover the closing
tokens the grammar now requires. Masking forbidden tokens
before sampling fixes the first two by construction. It
does nothing for the third, because every token on the way
into the corner was legal. The request then burns its
whole output budget and returns truncated, unparseable
text that no retry with the same budget can repair.

This module makes that trade executable before deployment.
It is accounting, not serving: no model, no GPU, and no
network. The caller supplies a deterministic finite
automaton over whole tokens (start state, accepting
states, and transitions), an end of sequence token, and a
stream of requests. Each request carries a per step list
of candidate tokens with caller scores, standing in for
the model logits at that step, and a maximum output token
budget that includes the end of sequence token. Three
policies replay the same requests with greedy choice:

- ``unconstrained`` picks the highest scored candidate at
  every step. It is the baseline a deployment with no
  grammar enforcement produces, and its failures are the
  faults the other policies are measured against.
- ``masked`` first removes every candidate with no
  transition from the current state, and removes end of
  sequence unless the current state is accepting. It can
  never emit an invalid token or stop early. It can still
  enter a dead end, and it can stall when none of the
  offered candidates is legal.
- ``viable`` is masking with a budget aware lookahead. A
  candidate is kept only when the state it leads to can
  still reach an accepting state and emit end of sequence
  inside the tokens remaining after this step. The check
  uses exact shortest distances to acceptance, computed
  once by reverse breadth first search over the automaton,
  so a token that opens a structure the budget cannot
  close, or keeps a list going past the point where the
  closers fit, is pruned before it is emitted. When the
  budget tightens to exactly the shortest completion,
  only tokens on a shortest path survive, so the policy
  is forced to close what it opened.

A request ends in exactly one recorded outcome.
``completed_valid`` means end of sequence was emitted
from an accepting state inside the budget.
``invalid_token`` and ``premature_eos`` are the two
unconstrained faults. ``dead_end`` means a legal token
moved the request into a state whose shortest completion,
plus end of sequence, no longer fits the remaining
budget, or into a state with no path to acceptance at
all; the simulation stops there and reports the remaining
tokens a real server would have wasted, because the
outcome is already decided. ``no_allowed_candidate``
means masking or viability pruning removed every offered
candidate, which is how a missing closing token shows up:
viability can prune a bad continuation, but it cannot
invent the token that would finish the output.
``truncated_max_tokens`` and ``stream_exhausted`` mean
the budget or the candidate stream ran out before a
valid end. A request whose budget cannot cover even the
shortest completion from the start state is recorded as
``dead_end`` before any token is emitted.

Plans report the valid completion fraction, counts of
each failure outcome, mean tokens emitted, the score
loss of constraint (per emitted token, the top candidate
score minus the picked score, averaged over emitted
tokens; zero when the grammar never overrules the model),
the mean fraction of the vocabulary the grammar allowed
at each step, forced steps where exactly one offered
candidate survived, and doomed remaining tokens from dead
ends. ``GrammarDecodingContract`` bounds valid fraction
from below and invalid tokens, dead ends, stalled
requests, and mean score loss from above, names every
bound that broke, and rejects an empty contract.
``choose_policy`` keeps policies passing the contract and
picks the highest valid fraction, then the lowest mean
score loss, then the earlier candidate, returning no
policy when none pass. A contract that bounds only
validity can pick a policy whose score loss says the
grammar is fighting the model on every token, which is
why the eval contract bounds score loss too.

Model limits, stated plainly:

- The grammar is a deterministic automaton over whole
  caller tokens. Real structured output grammars are
  context free (nested objects need a stack), tokenizers
  split text below the grammar symbol level, and engines
  such as grammar guided decoders compile schemas into
  automata with token level masks. Here nesting depth is
  whatever the caller unrolls into states, and a token is
  atomic.
- Candidate scores are a fixed per step table. They do
  not react to earlier picks, so a policy that diverges
  from the recorded path still reads scores recorded for
  that step. Greedy choice only: sampling, beam search,
  temperature, and repetition penalties are not modelled,
  and score loss is in caller score units, not a quality
  measurement.
- Viability is exact for the automaton and the budget,
  but it assumes the tokens on some completion path will
  actually be offered in later steps. When they are not,
  the request stalls as ``no_allowed_candidate`` instead
  of completing, and the eval carries a family that fails
  exactly that way.
- Mask cost is reported as allowed vocabulary fraction,
  not kernel time. Building a mask over a full vocabulary
  each step, caching masks per state, and jump forward
  decoding over forced spans are engine concerns this
  accounting does not price.
- One request at a time, no batching, no prefix sharing,
  and no retry or repair pass after a failure. A
  deployment that retries truncated output pays the
  budget again, which this module does not charge.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

__all__ = [
    "GRAMMAR_POLICIES",
    "DecodingRequest",
    "Grammar",
    "GrammarDecodingContract",
    "GrammarDecodingPlan",
    "GrammarDecodingPlanner",
    "GrammarPolicyChoice",
    "GrammarReport",
    "PlannedDecoding",
]

GRAMMAR_POLICIES = ("unconstrained", "masked", "viable")

OUTCOMES = (
    "completed_valid",
    "invalid_token",
    "premature_eos",
    "dead_end",
    "no_allowed_candidate",
    "truncated_max_tokens",
    "stream_exhausted",
)


def _check_name(name: str, value) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")


def _check_int(name: str, value, *, positive: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    if not positive and value < 0:
        raise ValueError(f"{name} must not be negative")


def _check_number(name: str, value) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


@dataclass(frozen=True)
class Grammar:
    """A deterministic automaton over whole tokens.

    ``transitions`` is a tuple of (state, token, next
    state) triples. At most one transition may leave a
    state on a given token. The end of sequence token is
    not a transition token: emitting it ends the request,
    validly only from an accepting state.
    """

    start_state: str
    accept_states: tuple[str, ...]
    transitions: tuple[tuple[str, str, str], ...]
    eos_token: str = "<eos>"

    def __post_init__(self) -> None:
        _check_name("start_state", self.start_state)
        _check_name("eos_token", self.eos_token)
        try:
            accept = tuple(self.accept_states)
        except TypeError:
            raise ValueError(
                "accept_states must be a tuple of state names"
            ) from None
        if not accept:
            raise ValueError("grammar needs an accepting state")
        for state in accept:
            _check_name("accept state", state)
        if len(set(accept)) != len(accept):
            raise ValueError("accept states must be unique")
        try:
            triples = tuple(
                (state, token, nxt)
                for state, token, nxt in self.transitions)
        except (TypeError, ValueError):
            raise ValueError(
                "transitions must be (state, token, next "
                "state) triples") from None
        seen = set()
        for state, token, nxt in triples:
            _check_name("transition state", state)
            _check_name("transition token", token)
            _check_name("transition next state", nxt)
            if token == self.eos_token:
                raise ValueError(
                    "eos_token must not appear in transitions; "
                    "emitting it ends the request")
            if (state, token) in seen:
                raise ValueError(
                    f"transition from {state!r} on {token!r} "
                    "listed twice; the automaton must be "
                    "deterministic")
            seen.add((state, token))
        object.__setattr__(self, "accept_states", accept)
        object.__setattr__(self, "transitions", triples)

    @property
    def states(self) -> frozenset:
        found = {self.start_state, *self.accept_states}
        for state, _token, nxt in self.transitions:
            found.add(state)
            found.add(nxt)
        return frozenset(found)

    @property
    def vocabulary(self) -> frozenset:
        tokens = {token for _s, token, _n in self.transitions}
        tokens.add(self.eos_token)
        return frozenset(tokens)


@dataclass(frozen=True)
class DecodingRequest:
    """One structured output request.

    ``steps`` is a tuple of candidate lists in step order;
    each candidate is a (token, score) pair, higher score
    preferred. ``max_tokens`` caps emitted tokens and
    includes the end of sequence token.
    """

    request_id: str
    steps: tuple[tuple[tuple[str, float], ...], ...]
    max_tokens: int

    def __post_init__(self) -> None:
        _check_name("request_id", self.request_id)
        _check_int("max_tokens", self.max_tokens, positive=True)
        try:
            raw_steps = tuple(self.steps)
        except TypeError:
            raise ValueError(
                "steps must be a tuple of candidate lists"
            ) from None
        if not raw_steps:
            raise ValueError("request needs at least one step")
        steps = []
        for raw in raw_steps:
            try:
                candidates = tuple(
                    (token, float(score))
                    for token, score in raw)
            except (TypeError, ValueError):
                raise ValueError(
                    "each step must be (token, score) pairs"
                ) from None
            if not candidates:
                raise ValueError(
                    "each step needs at least one candidate")
            seen = set()
            for token, score in candidates:
                _check_name("candidate token", token)
                _check_number("candidate score", score)
                if token in seen:
                    raise ValueError(
                        f"candidate {token!r} listed twice in "
                        "one step")
                seen.add(token)
            steps.append(candidates)
        object.__setattr__(self, "steps", tuple(steps))


@dataclass(frozen=True)
class PlannedDecoding:
    """How one request ended and what it paid."""

    request_id: str
    outcome: str
    tokens_emitted: int
    emitted: tuple[str, ...]
    score_loss: float
    forced_steps: int
    doomed_remaining_tokens: int

    def to_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "outcome": self.outcome,
            "tokens_emitted": self.tokens_emitted,
            "emitted": list(self.emitted),
            "score_loss": self.score_loss,
            "forced_steps": self.forced_steps,
            "doomed_remaining_tokens":
                self.doomed_remaining_tokens,
        }


@dataclass(frozen=True)
class GrammarDecodingPlan:
    policy: str
    requests: int
    valid_requests: int
    valid_fraction: float
    invalid_token_requests: int
    premature_eos_requests: int
    dead_end_requests: int
    no_allowed_candidate_requests: int
    truncated_requests: int
    mean_tokens_emitted: float
    total_score_loss: float
    mean_score_loss_per_token: float
    mean_allowed_vocab_fraction: float
    forced_steps: int
    doomed_remaining_tokens: int
    outcomes: dict = field(default_factory=dict)
    decodings: tuple[PlannedDecoding, ...] = ()

    def to_dict(self) -> dict:
        return {
            "policy": self.policy,
            "requests": self.requests,
            "valid_requests": self.valid_requests,
            "valid_fraction": self.valid_fraction,
            "invalid_token_requests":
                self.invalid_token_requests,
            "premature_eos_requests":
                self.premature_eos_requests,
            "dead_end_requests": self.dead_end_requests,
            "no_allowed_candidate_requests":
                self.no_allowed_candidate_requests,
            "truncated_requests": self.truncated_requests,
            "mean_tokens_emitted": self.mean_tokens_emitted,
            "total_score_loss": self.total_score_loss,
            "mean_score_loss_per_token":
                self.mean_score_loss_per_token,
            "mean_allowed_vocab_fraction":
                self.mean_allowed_vocab_fraction,
            "forced_steps": self.forced_steps,
            "doomed_remaining_tokens":
                self.doomed_remaining_tokens,
            "outcomes": dict(self.outcomes),
            "decodings": [d.to_dict() for d in self.decodings],
        }


@dataclass(frozen=True)
class GrammarReport:
    passed: bool
    violations: tuple[str, ...]

    def to_dict(self) -> dict:
        return {"passed": self.passed,
                "violations": list(self.violations)}


@dataclass(frozen=True)
class GrammarDecodingContract:
    """Caller bounds a decoding policy must meet to ship."""

    min_valid_fraction: float | None = None
    max_invalid_token_requests: int | None = None
    max_dead_end_requests: int | None = None
    max_no_allowed_candidate_requests: int | None = None
    max_mean_score_loss_per_token: float | None = None

    def __post_init__(self) -> None:
        bounds = (
            self.min_valid_fraction,
            self.max_invalid_token_requests,
            self.max_dead_end_requests,
            self.max_no_allowed_candidate_requests,
            self.max_mean_score_loss_per_token,
        )
        if all(bound is None for bound in bounds):
            raise ValueError(
                "contract needs at least one bound; a gate "
                "that cannot fail is decoration")
        if self.min_valid_fraction is not None:
            _check_number("min_valid_fraction",
                          self.min_valid_fraction)
            if not 0.0 <= self.min_valid_fraction <= 1.0:
                raise ValueError(
                    "min_valid_fraction must be between 0 and 1")
        for name in ("max_invalid_token_requests",
                     "max_dead_end_requests",
                     "max_no_allowed_candidate_requests"):
            value = getattr(self, name)
            if value is not None:
                _check_int(name, value)
        if self.max_mean_score_loss_per_token is not None:
            _check_number("max_mean_score_loss_per_token",
                          self.max_mean_score_loss_per_token)
            if self.max_mean_score_loss_per_token < 0:
                raise ValueError(
                    "max_mean_score_loss_per_token must not "
                    "be negative")

    def check(self, plan: GrammarDecodingPlan) -> GrammarReport:
        violations = []
        if (self.min_valid_fraction is not None
                and plan.valid_fraction
                < self.min_valid_fraction):
            violations.append(
                f"valid_fraction {plan.valid_fraction:.3f} "
                f"below {self.min_valid_fraction:.3f}")
        if (self.max_invalid_token_requests is not None
                and plan.invalid_token_requests
                > self.max_invalid_token_requests):
            violations.append(
                f"invalid_token_requests "
                f"{plan.invalid_token_requests} exceeds "
                f"{self.max_invalid_token_requests}")
        if (self.max_dead_end_requests is not None
                and plan.dead_end_requests
                > self.max_dead_end_requests):
            violations.append(
                f"dead_end_requests {plan.dead_end_requests} "
                f"exceeds {self.max_dead_end_requests}")
        if (self.max_no_allowed_candidate_requests is not None
                and plan.no_allowed_candidate_requests
                > self.max_no_allowed_candidate_requests):
            violations.append(
                f"no_allowed_candidate_requests "
                f"{plan.no_allowed_candidate_requests} exceeds "
                f"{self.max_no_allowed_candidate_requests}")
        if (self.max_mean_score_loss_per_token is not None
                and plan.mean_score_loss_per_token
                > self.max_mean_score_loss_per_token):
            violations.append(
                f"mean_score_loss_per_token "
                f"{plan.mean_score_loss_per_token:.3f} exceeds "
                f"{self.max_mean_score_loss_per_token:.3f}")
        return GrammarReport(passed=not violations,
                             violations=tuple(violations))


@dataclass(frozen=True)
class GrammarPolicyChoice:
    policy: str | None
    plans: dict = field(default_factory=dict)
    reports: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "policy": self.policy,
            "plans": {k: v.to_dict() for k, v in self.plans.items()},
            "reports": {k: v.to_dict()
                        for k, v in self.reports.items()},
        }


class GrammarDecodingPlanner:
    """Replay decoding requests under each grammar policy."""

    def __init__(self, grammar: Grammar) -> None:
        if not isinstance(grammar, Grammar):
            raise ValueError("grammar must be a Grammar value")
        self.grammar = grammar
        self._next: dict[tuple[str, str], str] = {}
        self._allowed: dict[str, set[str]] = {}
        reverse: dict[str, list[str]] = {}
        for state, token, nxt in grammar.transitions:
            self._next[(state, token)] = nxt
            self._allowed.setdefault(state, set()).add(token)
            reverse.setdefault(nxt, []).append(state)
        # Exact shortest tokens from each state to an
        # accepting state, by reverse breadth first search.
        # States absent from the map cannot accept at all.
        distance: dict[str, int] = {}
        queue = deque()
        for state in grammar.accept_states:
            distance[state] = 0
            queue.append(state)
        while queue:
            state = queue.popleft()
            for previous in reverse.get(state, ()):
                if previous not in distance:
                    distance[previous] = distance[state] + 1
                    queue.append(previous)
        self._distance = distance

    def distance_to_accept(self, state: str) -> int | None:
        """Shortest tokens to acceptance, or None if dead."""
        _check_name("state", state)
        return self._distance.get(state)

    def dead_states(self) -> tuple[str, ...]:
        """States with no path to acceptance, sorted."""
        return tuple(sorted(
            state for state in self.grammar.states
            if state not in self._distance))

    def plan(self, requests, *, policy: str = "viable"
             ) -> GrammarDecodingPlan:
        if policy not in GRAMMAR_POLICIES:
            raise ValueError(
                f"policy must be one of {GRAMMAR_POLICIES}, "
                f"got {policy!r}")
        requests = self._validate(requests)
        decodings = []
        allowed_fractions = []
        for request in requests:
            decoding, fractions = self._decode(request, policy)
            decodings.append(decoding)
            allowed_fractions.extend(fractions)
        return self._summarise(policy, decodings,
                                allowed_fractions)

    def choose_policy(self, requests,
                      policies=GRAMMAR_POLICIES, *,
                      contract: GrammarDecodingContract | None = None
                      ) -> GrammarPolicyChoice:
        policies = tuple(policies)
        if not policies:
            raise ValueError("choose_policy needs a candidate")
        if len(set(policies)) != len(policies):
            raise ValueError("candidate policies must be unique")
        plans = {p: self.plan(requests, policy=p)
                 for p in policies}
        reports = {}
        if contract is not None:
            reports = {p: contract.check(plans[p])
                       for p in policies}
            passing = [p for p in policies if reports[p].passed]
        else:
            passing = list(policies)
        chosen = None
        for policy in passing:
            if chosen is None:
                chosen = policy
                continue
            plan, best = plans[policy], plans[chosen]
            if (plan.valid_fraction,
                    -plan.mean_score_loss_per_token) > (
                        best.valid_fraction,
                        -best.mean_score_loss_per_token):
                chosen = policy
        return GrammarPolicyChoice(
            policy=chosen, plans=plans, reports=reports)

    def _decode(self, request: DecodingRequest, policy: str):
        grammar = self.grammar
        vocab_size = len(grammar.vocabulary)
        state = grammar.start_state
        emitted: list[str] = []
        score_loss = 0.0
        forced = 0
        fractions: list[float] = []

        def finish(outcome: str, doomed: int = 0):
            return PlannedDecoding(
                request_id=request.request_id,
                outcome=outcome,
                tokens_emitted=len(emitted),
                emitted=tuple(emitted),
                score_loss=score_loss,
                forced_steps=forced,
                doomed_remaining_tokens=doomed,
            ), fractions

        # A budget that cannot cover the shortest valid
        # completion is a dead end before the first token.
        start_distance = self._distance.get(state)
        if (start_distance is None
                or start_distance + 1 > request.max_tokens):
            return finish("dead_end",
                          doomed=request.max_tokens)

        for candidates in request.steps:
            if len(emitted) >= request.max_tokens:
                return finish("truncated_max_tokens")
            remaining_after = request.max_tokens - len(emitted) - 1
            allowed = self._allowed_tokens(
                state, policy, remaining_after)
            fractions.append(len(allowed) / vocab_size)
            if policy == "unconstrained":
                pool = candidates
            else:
                pool = tuple(
                    pair for pair in candidates
                    if pair[0] in allowed)
                if not pool:
                    return finish("no_allowed_candidate")
                if len(pool) == 1:
                    forced += 1
            top_score = max(score for _t, score in candidates)
            token, score = max(pool, key=lambda pair: pair[1])
            score_loss += top_score - score
            emitted.append(token)
            if token == grammar.eos_token:
                if state in grammar.accept_states:
                    return finish("completed_valid")
                return finish("premature_eos")
            nxt = self._next.get((state, token))
            if nxt is None:
                return finish("invalid_token")
            state = nxt
            distance = self._distance.get(state)
            remaining = request.max_tokens - len(emitted)
            if distance is None or distance + 1 > remaining:
                return finish("dead_end", doomed=remaining)
        if len(emitted) >= request.max_tokens:
            return finish("truncated_max_tokens")
        return finish("stream_exhausted")

    def _allowed_tokens(self, state: str, policy: str,
                        remaining_after: int) -> set[str]:
        grammar = self.grammar
        if policy == "unconstrained":
            return set(grammar.vocabulary)
        allowed = set(self._allowed.get(state, ()))
        if state in grammar.accept_states:
            allowed.add(grammar.eos_token)
        if policy == "viable":
            kept = set()
            for token in allowed:
                if token == grammar.eos_token:
                    kept.add(token)
                    continue
                distance = self._distance.get(
                    self._next[(state, token)])
                if (distance is not None
                        and distance + 1 <= remaining_after):
                    kept.add(token)
            allowed = kept
        return allowed

    def _summarise(self, policy, decodings,
                   allowed_fractions) -> GrammarDecodingPlan:
        total = len(decodings)
        outcomes = {name: 0 for name in OUTCOMES}
        for decoding in decodings:
            outcomes[decoding.outcome] += 1
        emitted_total = sum(d.tokens_emitted for d in decodings)
        score_loss = sum(d.score_loss for d in decodings)
        valid = outcomes["completed_valid"]
        return GrammarDecodingPlan(
            policy=policy,
            requests=total,
            valid_requests=valid,
            valid_fraction=valid / total if total else 0.0,
            invalid_token_requests=outcomes["invalid_token"],
            premature_eos_requests=outcomes["premature_eos"],
            dead_end_requests=outcomes["dead_end"],
            no_allowed_candidate_requests=(
                outcomes["no_allowed_candidate"]),
            truncated_requests=(
                outcomes["truncated_max_tokens"]
                + outcomes["stream_exhausted"]),
            mean_tokens_emitted=(
                emitted_total / total if total else 0.0),
            total_score_loss=score_loss,
            mean_score_loss_per_token=(
                score_loss / emitted_total
                if emitted_total else 0.0),
            mean_allowed_vocab_fraction=(
                sum(allowed_fractions) / len(allowed_fractions)
                if allowed_fractions else 0.0),
            forced_steps=sum(d.forced_steps for d in decodings),
            doomed_remaining_tokens=sum(
                d.doomed_remaining_tokens for d in decodings),
            outcomes=outcomes,
            decodings=tuple(decodings),
        )

    @staticmethod
    def _validate(requests) -> list[DecodingRequest]:
        requests = list(requests)
        seen = set()
        for request in requests:
            if not isinstance(request, DecodingRequest):
                raise ValueError(
                    "requests must be DecodingRequest values")
            if request.request_id in seen:
                raise ValueError(
                    f"request {request.request_id!r} listed twice")
            seen.add(request.request_id)
        return requests
