"""Seeded evaluation for grammar constrained decoding.

Five request families replayed under unconstrained,
masked, and viable decoding against one JSON shaped
grammar, unrolled to two levels of nested arrays because
the automaton has no stack: an object with string keys,
string, number, or array values, arrays of numbers with
one nested level, and a closing brace into the only
accepting state. Candidate scores are scenario inputs
with seeded jitter, not measurements: each step offers
the whole vocabulary unless a family removes tokens, the
preferred token scores near 0, the runner up near -0.4,
closing tokens near -1.2 in the loop families, and the
rest near -3. The contract bounds valid fraction at
least 0.95, invalid token requests at 0, dead end
requests at 0, stalled requests at 0, and mean score
loss per token at most 0.60. Nothing here touches a GPU.

- ``clean_json``: the preferred token at every step walks
  a valid two field object and ends. Every policy
  completes every request with zero score loss. This is
  the false positive check: constraint that overrules a
  model already obeying the grammar would show up here.
- ``invalid_top_token``: at two steps the preferred token
  is one the grammar forbids there, with the valid token
  as runner up. Unconstrained emits the invalid token and
  fails every request. Masking and viability complete
  every request and pay the runner up score gap.
- ``premature_eos``: end of sequence is preferred from
  the second step on, with the valid continuation as
  runner up. Unconstrained stops early on every request.
  Masking removes end of sequence until the accepting
  state, so both constrained policies complete, paying
  the score gap on the steps where the model wanted to
  stop.
- ``nested_loop_budget``: the model prefers opening a
  nested array and then adding elements forever, with
  the closing tokens offered at lower scores and a budget
  of 16 tokens. Every token masked decoding picks is
  legal, and it still fails every request as a dead end:
  it keeps adding elements until the closers no longer
  fit. Viability pruning removes the continuation token
  once the budget tightens and forces the closers, so it
  completes every request. Unconstrained follows the same
  legal tokens and fails the same way, which isolates
  the gain to the budget lookahead, not the mask.
- ``missing_closer``: the loop family with the closing
  bracket and brace removed from every candidate list
  after the arrays open. No policy completes a request.
  Viability stalls with no allowed candidate once only
  the closers would fit, instead of wandering into a
  dead end, but stalled is still failed: pruning cannot
  invent a token the model never offers. That family
  needs a candidate source that offers the closer, not a
  better mask.
"""

from __future__ import annotations

import random

from .grammar_decoding import (
    GRAMMAR_POLICIES,
    DecodingRequest,
    Grammar,
    GrammarDecodingContract,
    GrammarDecodingPlanner,
)

__all__ = [
    "format_report",
    "json_grammar",
    "run_grammar_decoding_eval",
]

_CONTRACT = GrammarDecodingContract(
    min_valid_fraction=0.95,
    max_invalid_token_requests=0,
    max_dead_end_requests=0,
    max_no_allowed_candidate_requests=0,
    max_mean_score_loss_per_token=0.60)
_REQUESTS_PER_SCENARIO = 30
_LOOP_BUDGET = 16
_LOOP_STEPS = 24

# A valid two field object, end of sequence included.
_CLEAN_PATH = ("{", '"key"', ":", '"str"', ",", '"key"', ":",
               "123", "}", "<eos>")
# The loop preference: open two array levels, then keep
# adding elements. Closing tokens stay on offer at lower
# scores in every step, which is what viability needs.
_LOOP_PATH = ("{", '"key"', ":", "[", "[") + (
    "123", ",") * 10


def json_grammar() -> Grammar:
    """The JSON shaped grammar the eval and example share."""
    transitions = [
        ("start", "{", "after_open"),
        ("after_open", '"key"', "after_key"),
        ("after_open", "}", "closed"),
        ("need_key", '"key"', "after_key"),
        ("after_key", ":", "after_colon"),
        ("after_colon", '"str"', "after_value"),
        ("after_colon", "123", "after_value"),
        ("after_colon", "true", "after_value"),
        ("after_colon", "[", "array1"),
        ("array1", "123", "array1_value"),
        ("array1", "[", "array2"),
        ("array1", "]", "after_value"),
        ("array1_value", ",", "array1"),
        ("array1_value", "]", "after_value"),
        ("array2", "123", "array2_value"),
        ("array2", "]", "array1_value"),
        ("array2_value", ",", "array2"),
        ("array2_value", "]", "array1_value"),
        ("after_value", ",", "need_key"),
        ("after_value", "}", "closed"),
    ]
    return Grammar(
        start_state="start",
        accept_states=("closed",),
        transitions=tuple(transitions))


_VOCAB = tuple(sorted(json_grammar().vocabulary))


def _step(rng: random.Random, preferred: str,
          runner_up: str | None = None,
          closers: bool = False,
          omit: frozenset = frozenset()):
    """One candidate list over the vocabulary, jittered.

    Score gaps (0, -0.4, -1.2, -3) are wide against the
    jitter band, so preference order is a property of the
    family, not of the seed.
    """
    candidates = []
    for token in _VOCAB:
        if token in omit:
            continue
        if token == preferred:
            base = 0.0
        elif token == runner_up:
            base = -0.4
        elif closers and token in ("]", "}", "<eos>"):
            base = -1.2 - 0.1 * ("]", "}", "<eos>").index(token)
        else:
            base = -3.0
        candidates.append((token, base + rng.uniform(-0.05, 0.05)))
    return tuple(candidates)


def _requests(rng: random.Random, build_steps, max_tokens: int):
    return [
        DecodingRequest(f"request-{index}",
                        tuple(build_steps(rng)),
                        max_tokens)
        for index in range(_REQUESTS_PER_SCENARIO)
    ]


def _family_clean_json(rng: random.Random):
    def build(r):
        return [_step(r, token) for token in _CLEAN_PATH]
    return _requests(rng, build, max_tokens=12)


def _family_invalid_top_token(rng: random.Random):
    # Steps 2 and 4 prefer a token the grammar forbids
    # there; the valid continuation is the runner up.
    traps = {2: '"str"', 4: '"key"'}

    def build(r):
        steps = []
        for index, token in enumerate(_CLEAN_PATH):
            if index in traps:
                steps.append(_step(r, traps[index],
                                   runner_up=token))
            else:
                steps.append(_step(r, token))
        return steps
    return _requests(rng, build, max_tokens=12)


def _family_premature_eos(rng: random.Random):
    def build(r):
        steps = [_step(r, _CLEAN_PATH[0])]
        for token in _CLEAN_PATH[1:]:
            if token == "<eos>":
                steps.append(_step(r, token))
            else:
                steps.append(_step(r, "<eos>", runner_up=token))
        return steps
    return _requests(rng, build, max_tokens=12)


def _loop_steps(rng: random.Random, omit_from=None):
    steps = []
    for index in range(_LOOP_STEPS):
        omit = frozenset()
        if omit_from is not None and index >= omit_from:
            omit = frozenset({"]", "}"})
        steps.append(_step(rng, _LOOP_PATH[index], closers=True,
                           omit=omit))
    return steps


def _family_nested_loop_budget(rng: random.Random):
    return _requests(rng, lambda r: _loop_steps(r),
                     max_tokens=_LOOP_BUDGET)


def _family_missing_closer(rng: random.Random):
    return _requests(rng, lambda r: _loop_steps(r, omit_from=5),
                     max_tokens=_LOOP_BUDGET)


_FAMILIES = {
    "clean_json": _family_clean_json,
    "invalid_top_token": _family_invalid_top_token,
    "premature_eos": _family_premature_eos,
    "nested_loop_budget": _family_nested_loop_budget,
    "missing_closer": _family_missing_closer,
}


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def run_grammar_decoding_eval(seed: int = 42,
                              per_family: int = 10) -> dict:
    if per_family < 1:
        raise ValueError("per_family must be at least 1")
    planner = GrammarDecodingPlanner(json_grammar())
    families: dict[str, dict] = {}
    for name, build in _FAMILIES.items():
        rng = random.Random(f"{seed}:{name}")
        rows = {key: [] for key in (
            f"{p}_{metric}" for p in GRAMMAR_POLICIES
            for metric in ("valid", "invalid", "premature",
                           "dead_end", "stalled", "loss",
                           "tokens", "pass"))}
        rows["chosen_pass"] = []
        rows["chosen_viable"] = []
        rows["chosen_masked"] = []
        for _ in range(per_family):
            requests = build(rng)
            choice = planner.choose_policy(
                requests, GRAMMAR_POLICIES, contract=_CONTRACT)
            rows["chosen_pass"].append(
                1.0 if choice.policy is not None else 0.0)
            rows["chosen_viable"].append(
                1.0 if choice.policy == "viable" else 0.0)
            rows["chosen_masked"].append(
                1.0 if choice.policy == "masked" else 0.0)
            for policy in GRAMMAR_POLICIES:
                plan = choice.plans[policy]
                rows[f"{policy}_valid"].append(plan.valid_fraction)
                rows[f"{policy}_invalid"].append(
                    float(plan.invalid_token_requests))
                rows[f"{policy}_premature"].append(
                    float(plan.premature_eos_requests))
                rows[f"{policy}_dead_end"].append(
                    float(plan.dead_end_requests))
                rows[f"{policy}_stalled"].append(
                    float(plan.no_allowed_candidate_requests))
                rows[f"{policy}_loss"].append(
                    plan.mean_score_loss_per_token)
                rows[f"{policy}_tokens"].append(
                    plan.mean_tokens_emitted)
                rows[f"{policy}_pass"].append(
                    1.0 if choice.reports[policy].passed else 0.0)
        families[name] = {key: _mean(values)
                          for key, values in rows.items()}
    return {"seed": seed, "per_family": per_family,
            "families": families}


def format_report(report: dict) -> str:
    lines = [
        f"grammar decoding eval: seed {report['seed']}, "
        f"{report['per_family']} scenarios per family",
        "family | valid unconstrained | masked | viable | "
        "invalid unconstrained | premature unconstrained | "
        "dead end masked | viable | stalled viable | "
        "score loss masked | viable | tokens masked | "
        "viable | pass unconstrained | masked | viable | "
        "chosen | chosen viable | chosen masked",
    ]
    for name, row in report["families"].items():
        lines.append(
            f"{name} | {row['unconstrained_valid']:.3f} | "
            f"{row['masked_valid']:.3f} | "
            f"{row['viable_valid']:.3f} | "
            f"{row['unconstrained_invalid']:.1f} | "
            f"{row['unconstrained_premature']:.1f} | "
            f"{row['masked_dead_end']:.1f} | "
            f"{row['viable_dead_end']:.1f} | "
            f"{row['viable_stalled']:.1f} | "
            f"{row['masked_loss']:.3f} | "
            f"{row['viable_loss']:.3f} | "
            f"{row['masked_tokens']:.1f} | "
            f"{row['viable_tokens']:.1f} | "
            f"{row['unconstrained_pass']:.2f} | "
            f"{row['masked_pass']:.2f} | "
            f"{row['viable_pass']:.2f} | "
            f"{row['chosen_pass']:.2f} | "
            f"{row['chosen_viable']:.2f} | "
            f"{row['chosen_masked']:.2f}")
    return "\n".join(lines)
