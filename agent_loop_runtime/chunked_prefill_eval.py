"""Seeded evaluation of chunked prefill scheduling.

Each scenario schedules the same seeded workload two ways under
one stated cost model: unchunked, where a whole waiting prompt
prefills beside the running decodes in a single long step, and
chunked, where decode tokens are reserved first and the rest of
a per-step token budget goes to the next prompt in slices. The
contract in every family bounds time to first token at 1.0
seconds and the largest inter-token gap at 0.02 seconds, so a
policy can fail by starving the newcomer, by stalling the
stream, or both, and the report says which.

Costs are scenario inputs, not measurements: 20 microseconds
per prefill token, 0.5 milliseconds per decoding sequence per
step, and 1 millisecond of overhead on every step that carries
prefill. Prompt lengths, output lengths, and arrivals carry
seeded jitter around the family templates.

Families:

- ``long_prompt_burst`` (benefit): eight short requests already
  decoding when four 8192-token prompts arrive. Unchunked
  stalls every stream for the length of a full prefill.
  Chunking at a 512-token budget caps the gap near the budget
  cost and pays for it in time to first token and makespan.
- ``short_prompts`` (no benefit): every prompt fits inside the
  budget beside the decode batch, so chunking never binds and
  the two plans are identical step for step. A mechanism that
  claims a win here is measuring noise.
- ``tiny_budget`` (harm): the burst workload at a 64-token
  budget. The gap shrinks further and nothing else improves:
  each long prompt lands in well over a hundred chunks, every
  chunk pays the overhead, time to first token breaks the
  contract, and makespan grows by roughly two fifths.
- ``decode_saturated`` (starvation): forty sequences decoding
  against a 32-token budget, so the decode batch alone fills
  the budget and a waiting prompt makes no progress at all
  until sequences finish. The plan counts the starved steps.
  The gap looks excellent throughout, which is the trap: one
  clause passing says nothing about the other.
- ``budget_choice`` (choice): the burst workload scored over
  budgets from 64 to 2048 under the contract. Small budgets
  fail time to first token, large budgets fail the gap, and
  the choice mechanism has to find the middle or report that
  no candidate meets the contract.

Nothing here ran on a GPU. This measures scheduling mechanics
under the stated linear cost model, not a real server, a real
tokenizer, or a real arrival process.
"""

from __future__ import annotations

import random
import statistics

from .chunked_prefill import (
    ChunkedPrefillPlanner,
    LatencyContract,
    ServeRequest,
    StepCostModel,
)

_COST = StepCostModel(
    prefill_seconds_per_token=0.00002,
    decode_seconds_per_sequence=0.0005,
    chunk_overhead_seconds=0.001,
)
_CONTRACT = LatencyContract(
    max_time_to_first_token_seconds=1.0,
    max_inter_token_seconds=0.02,
)
_CANDIDATE_BUDGETS = (64, 128, 256, 512, 1024, 2048)


def _jitter(rng: random.Random, value: int) -> int:
    return max(1, round(value * rng.uniform(0.9, 1.1)))


def _burst(rng: random.Random) -> list[ServeRequest]:
    requests = [
        ServeRequest(f"decode-{i}", 0.0, _jitter(rng, 256),
                     _jitter(rng, 128))
        for i in range(8)
    ]
    requests += [
        ServeRequest(f"long-{i}", 0.05 * i + rng.uniform(0.0, 0.01),
                     _jitter(rng, 8192), _jitter(rng, 64))
        for i in range(4)
    ]
    return requests


def _short(rng: random.Random) -> list[ServeRequest]:
    return [
        ServeRequest(f"short-{i:02d}", 0.02 * i, _jitter(rng, 128),
                     _jitter(rng, 64))
        for i in range(12)
    ]


def _saturated(rng: random.Random) -> list[ServeRequest]:
    requests = [
        ServeRequest(f"decode-{i:02d}", 0.0, _jitter(rng, 16),
                     _jitter(rng, 200))
        for i in range(40)
    ]
    requests.append(
        ServeRequest("waiting", 0.5, _jitter(rng, 4096),
                     _jitter(rng, 32)))
    return requests


_FAMILIES = {
    "long_prompt_burst": ("benefit", _burst, 16, 512),
    "short_prompts": ("no benefit", _short, 16, 512),
    "tiny_budget": ("harm", _burst, 16, 64),
    "decode_saturated": ("starvation", _saturated, 48, 32),
    "budget_choice": ("choice", _burst, 16, None),
}


def run_chunked_prefill_eval(seed: int = 42,
                             per_family: int = 10) -> dict:
    rng = random.Random(seed)
    families = {}
    for name, (kind, build, max_running, budget) in _FAMILIES.items():
        planner = ChunkedPrefillPlanner(_COST, max_running)
        rows = {"unchunked": [], "chunked": []}
        passes = {"unchunked": 0, "chunked": 0}
        starved = []
        chosen_budgets = []
        for _ in range(per_family):
            requests = build(rng)
            unchunked = planner.plan(requests, policy="unchunked")
            if budget is None:
                choice = planner.choose_token_budget(
                    requests, _CANDIDATE_BUDGETS, contract=_CONTRACT)
                if choice.plan is not None:
                    chosen_budgets.append(choice.token_budget_per_step)
                    chunked = choice.plan
                else:
                    # No candidate met the contract. Report the
                    # fastest candidate so the row still shows
                    # numbers, and let the pass rate and the
                    # chosen-budget count carry the failure.
                    chunked = planner.plan(
                        requests, policy="chunked",
                        token_budget_per_step=max(_CANDIDATE_BUDGETS))
            else:
                chunked = planner.plan(
                    requests, policy="chunked",
                    token_budget_per_step=budget)
            for label, plan in (("unchunked", unchunked),
                                ("chunked", chunked)):
                rows[label].append(plan)
                passes[label] += _CONTRACT.check(plan).passed
            starved.append(chunked.starved_steps)
        family = {
            "kind": kind,
            "token_budget_per_step": budget,
            "contract_max_ttft_seconds": 1.0,
            "contract_max_inter_token_seconds": 0.02,
            "chunked_starved_steps": round(statistics.mean(starved), 1),
        }
        for label in ("unchunked", "chunked"):
            plans = rows[label]
            family[f"{label}_max_inter_token_seconds"] = round(
                statistics.mean(p.max_inter_token_seconds for p in plans),
                4)
            family[f"{label}_max_ttft_seconds"] = round(
                statistics.mean(
                    p.max_time_to_first_token_seconds for p in plans), 3)
            family[f"{label}_makespan_seconds"] = round(
                statistics.mean(p.makespan_seconds for p in plans), 3)
            family[f"{label}_contract_pass_rate"] = round(
                passes[label] / per_family, 2)
        if budget is None:
            family["choice_found_rate"] = round(
                len(chosen_budgets) / per_family, 2)
            family["chosen_budget_mean"] = (
                round(statistics.mean(chosen_budgets), 1)
                if chosen_budgets else None)
        families[name] = family
    return {"seed": seed, "per_family": per_family, "families": families}


def format_report(report: dict) -> str:
    lines = [
        f"chunked prefill eval, seed {report['seed']}, "
        f"{report['per_family']} scenarios per family, contract "
        "TTFT at most 1.0s and inter-token gap at most 0.02s",
        "",
        "| Family | Kind | Budget | Max gap unchunked | "
        "Max gap chunked | Max TTFT unchunked | Max TTFT chunked | "
        "Makespan unchunked | Makespan chunked | Pass unchunked | "
        "Pass chunked | Starved steps |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, row in report["families"].items():
        budget = row["token_budget_per_step"]
        if budget is None:
            budget = f"chosen {row['chosen_budget_mean']}"
        lines.append(
            f"| {name} | {row['kind']} | {budget} | "
            f"{row['unchunked_max_inter_token_seconds']:.4f} | "
            f"{row['chunked_max_inter_token_seconds']:.4f} | "
            f"{row['unchunked_max_ttft_seconds']:.3f} | "
            f"{row['chunked_max_ttft_seconds']:.3f} | "
            f"{row['unchunked_makespan_seconds']:.3f} | "
            f"{row['chunked_makespan_seconds']:.3f} | "
            f"{row['unchunked_contract_pass_rate']:.2f} | "
            f"{row['chunked_contract_pass_rate']:.2f} | "
            f"{row['chunked_starved_steps']:.1f} |")
    lines += [
        "",
        "Times are seconds under the stated linear cost model. "
        "Chunking trades time to first token and makespan for a "
        "bounded inter-token gap; where prompts already fit the "
        "budget it changes nothing, and a budget below the "
        "decode batch starves waiting prompts entirely. "
        "Nothing ran on a GPU.",
    ]
    return "\n".join(lines)
