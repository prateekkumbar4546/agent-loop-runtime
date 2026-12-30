#!/usr/bin/env python3
"""Grammar constrained decoding, end to end.

Thirty structured output requests share one JSON shaped
grammar and one habit: the model prefers opening a nested
array and then adding elements, with the closing tokens
offered at lower scores and a 16 token output budget.
Unconstrained and masked decoding both follow the legal
continuation tokens into a dead end on every request.
Viability pruning removes the continuation once the
budget tightens and forces the closers, completing every
request at a score loss the contract bounds. A second
batch removes the closing tokens from the candidate lists
entirely, and then no policy completes anything: pruning
cannot invent a token the model never offers. Candidate
scores are placeholders for a real serving trace; the
planner does the accounting, not the measuring. Nothing
here touches a GPU.

Usage: python3 examples/run_grammar_decoding_example.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent_loop_runtime import (
    GRAMMAR_POLICIES,
    DecodingRequest,
    GrammarDecodingContract,
    GrammarDecodingPlanner,
)
from agent_loop_runtime.grammar_decoding_eval import json_grammar

VOCAB = tuple(sorted(json_grammar().vocabulary))
LOOP_PATH = ("{", '"key"', ":", "[", "[") + ("123", ",") * 10


def build_requests(omit_closers: bool) -> list[DecodingRequest]:
    requests = []
    for index in range(30):
        steps = []
        for step_index, preferred in enumerate(LOOP_PATH):
            candidates = []
            for token in VOCAB:
                if (omit_closers and step_index >= 5
                        and token in ("]", "}")):
                    continue
                if token == preferred:
                    score = 0.0
                elif token in ("]", "}", "<eos>"):
                    score = -1.2
                else:
                    score = -3.0
                candidates.append((token, score))
            steps.append(tuple(candidates))
        requests.append(DecodingRequest(
            f"request-{index}", tuple(steps), max_tokens=16))
    return requests


def main() -> int:
    planner = GrammarDecodingPlanner(json_grammar())
    contract = GrammarDecodingContract(
        min_valid_fraction=0.95,
        max_invalid_token_requests=0,
        max_dead_end_requests=0,
        max_no_allowed_candidate_requests=0,
        max_mean_score_loss_per_token=0.60)
    for label, requests in (
            ("closers offered", build_requests(False)),
            ("closers missing", build_requests(True))):
        print(f"batch: {label}")
        print("policy | valid fraction | dead ends | stalled | "
              "mean tokens | score loss per token | "
              "contract passed")
        for policy in GRAMMAR_POLICIES:
            plan = planner.plan(requests, policy=policy)
            print(
                f"{policy} | {plan.valid_fraction:.3f} | "
                f"{plan.dead_end_requests} | "
                f"{plan.no_allowed_candidate_requests} | "
                f"{plan.mean_tokens_emitted:.1f} | "
                f"{plan.mean_score_loss_per_token:.3f} | "
                f"{contract.check(plan).passed}")
        choice = planner.choose_policy(requests, contract=contract)
        print(f"chosen policy under contract: {choice.policy}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
