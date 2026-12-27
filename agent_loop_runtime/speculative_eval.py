"""Seeded evaluation of speculative decoding acceptance contracts.

Each scenario decodes a fixed token target three ways under the
same stated cost model: plain target decoding, a fixed draft
length of five, and the adaptive controller from
``speculative.py``. A round drafts ``gamma`` tokens, each accepted
independently with the scenario acceptance rate until the first
rejection, and always adds the bonus token. Round cost is
``gamma * draft_cost_ratio + verify_cost_ratio`` in plain-token
units, so plain decoding of the same target costs exactly the
token count and speedups are plain cost divided by policy cost.
When the adaptive controller returns zero it decodes plainly and
probes with a two-token draft every sixteen plain tokens, because
a window that never sees new rounds can never notice acceptance
recovering. Probe rounds are charged at full cost.

Families:

- ``high_acceptance`` (benefit): acceptance near 0.8 and a cheap
  draft. Fixed and adaptive both win by a wide margin; the
  contract passes.
- ``low_acceptance`` (harm): acceptance near 0.25 with a draft
  costing a fifth of the target. The fixed length is slower than
  plain decoding, and the contract names the failure. The
  adaptive controller backs off to plain decoding plus probes and
  stays near parity instead of paying the full penalty.
- ``shifting_acceptance`` (adaptation): acceptance starts near
  0.85 and drops to near 0.3 halfway, as after a prompt mix or
  temperature change. The fixed length keeps paying for a draft
  that stopped agreeing; the controller shortens and then stops.
- ``expensive_draft`` (length choice): acceptance near 0.7 but
  each draft token costs half a target token. Drafting five loses
  money on every round, while the optimal short draft still
  wins, so length choice, not speculation itself, is the error.
- ``verify_bound`` (limit): acceptance near 0.8 and a cheap
  draft, but verification costs 2.5 plain tokens, as in a compute
  bound batch. Speculation still wins and wins far less than the
  verify-equals-one approximation promises. Cost ratios are
  inputs to measure, not constants to assume.

Acceptance and cost ratios are scenario inputs with seeded
jitter, per-token acceptance is independent by construction, and
nothing here ran on a GPU. This measures the accounting and the
controller under the stated model, not a real draft and target
pair.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass

from .speculative import (
    AcceptanceContract,
    AdaptiveDraftLength,
    RoundRecord,
    SpeculativeConfig,
    SpeculativePlanner,
)

_TOKEN_TARGET = 2048
_FIXED_GAMMA = 5
_PROBE_EVERY = 16
_PROBE_GAMMA = 2

_FAMILIES = {
    "high_acceptance": ("benefit", 0.80, None, 0.10, 1.0),
    "low_acceptance": ("harm", 0.25, None, 0.20, 1.0),
    "shifting_acceptance": ("adaptation", 0.85, 0.30, 0.15, 1.0),
    "expensive_draft": ("length choice", 0.70, None, 0.50, 1.0),
    "verify_bound": ("limit", 0.80, None, 0.10, 2.5),
}


@dataclass
class _Outcome:
    cost: float
    rounds: int
    mean_gamma: float
    contract_passed: bool


def _run_round(rng: random.Random, gamma: int, alpha: float) -> int:
    accepted = 0
    for _ in range(gamma):
        if rng.random() < alpha:
            accepted += 1
        else:
            break
    return accepted


def _simulate(rng: random.Random, alpha_start: float,
              alpha_end: float | None, draft_cost: float,
              verify_cost: float, policy: str) -> _Outcome:
    contract = AcceptanceContract(
        min_acceptance_rate=0.5, min_speedup=1.05,
        max_wasted_draft_fraction=0.6,
        draft_cost_ratio=draft_cost, verify_cost_ratio=verify_cost)
    controller = AdaptiveDraftLength(
        draft_cost_ratio=draft_cost, verify_cost_ratio=verify_cost,
        window_rounds=32, initial_draft_length=_FIXED_GAMMA)
    records: list[RoundRecord] = []
    tokens = 0
    cost = 0.0
    gamma_sum = 0
    rounds = 0
    plain_since_probe = 0
    while tokens < _TOKEN_TARGET:
        alpha = alpha_start
        if alpha_end is not None and tokens >= _TOKEN_TARGET // 2:
            alpha = alpha_end
        if policy == "fixed":
            gamma = _FIXED_GAMMA
        elif controller.draft_length > 0:
            gamma = controller.draft_length
        elif plain_since_probe >= _PROBE_EVERY:
            gamma = _PROBE_GAMMA
            plain_since_probe = 0
        else:
            gamma = 0
        rounds += 1
        gamma_sum += gamma
        if gamma == 0:
            tokens += 1
            cost += 1.0
            plain_since_probe += 1
            continue
        accepted = _run_round(rng, gamma, alpha)
        record = RoundRecord(drafted=gamma, accepted=accepted)
        records.append(record)
        if policy == "adaptive":
            controller.observe(record)
        tokens += accepted + 1
        cost += gamma * draft_cost + verify_cost
    passed = contract.check(records).passed if records else False
    return _Outcome(cost=cost, rounds=rounds,
                    mean_gamma=gamma_sum / rounds,
                    contract_passed=passed)


def run_speculative_eval(seed: int = 42, per_family: int = 10) -> dict:
    rng = random.Random(seed)
    families = {}
    for name, (kind, alpha, alpha_end, draft_cost,
               verify_cost) in _FAMILIES.items():
        fixed_costs, adaptive_costs = [], []
        fixed_gammas, adaptive_gammas = [], []
        fixed_passes, adaptive_passes = 0, 0
        predicted = SpeculativePlanner.expected_speedup(
            SpeculativeConfig(_FIXED_GAMMA, alpha, draft_cost,
                              verify_cost))
        for _ in range(per_family):
            jitter = rng.uniform(-0.05, 0.05)
            start = min(0.98, max(0.02, alpha + jitter))
            end = None
            if alpha_end is not None:
                end = min(0.98, max(0.02, alpha_end + jitter))
            fixed = _simulate(rng, start, end, draft_cost,
                              verify_cost, "fixed")
            adaptive = _simulate(rng, start, end, draft_cost,
                                 verify_cost, "adaptive")
            fixed_costs.append(fixed.cost)
            adaptive_costs.append(adaptive.cost)
            fixed_gammas.append(fixed.mean_gamma)
            adaptive_gammas.append(adaptive.mean_gamma)
            fixed_passes += fixed.contract_passed
            adaptive_passes += adaptive.contract_passed
        families[name] = {
            "kind": kind,
            "acceptance": alpha,
            "acceptance_end": alpha_end,
            "draft_cost_ratio": draft_cost,
            "verify_cost_ratio": verify_cost,
            "token_target": _TOKEN_TARGET,
            "predicted_fixed_speedup": round(predicted, 3),
            "fixed_speedup": round(
                _TOKEN_TARGET / statistics.mean(fixed_costs), 3),
            "adaptive_speedup": round(
                _TOKEN_TARGET / statistics.mean(adaptive_costs), 3),
            "fixed_mean_gamma": round(statistics.mean(fixed_gammas), 2),
            "adaptive_mean_gamma": round(
                statistics.mean(adaptive_gammas), 2),
            "fixed_contract_pass_rate": round(
                fixed_passes / per_family, 2),
            "adaptive_contract_pass_rate": round(
                adaptive_passes / per_family, 2),
        }
    return {"seed": seed, "per_family": per_family,
            "families": families}


def format_report(report: dict) -> str:
    lines = [
        f"speculative decoding eval, seed {report['seed']}, "
        f"{report['per_family']} scenarios per family, "
        f"{_TOKEN_TARGET} tokens per scenario",
        "",
        "| Family | Kind | Acceptance | Draft cost | Verify cost | "
        "Predicted fixed | Fixed speedup | Adaptive speedup | "
        "Adaptive gamma | Contract pass fixed | Contract pass adaptive |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, row in report["families"].items():
        acceptance = f"{row['acceptance']:.2f}"
        if row["acceptance_end"] is not None:
            acceptance += f" to {row['acceptance_end']:.2f}"
        lines.append(
            f"| {name} | {row['kind']} | {acceptance} | "
            f"{row['draft_cost_ratio']:.2f} | "
            f"{row['verify_cost_ratio']:.2f} | "
            f"{row['predicted_fixed_speedup']:.3f} | "
            f"{row['fixed_speedup']:.3f} | "
            f"{row['adaptive_speedup']:.3f} | "
            f"{row['adaptive_mean_gamma']:.2f} | "
            f"{row['fixed_contract_pass_rate']:.2f} | "
            f"{row['adaptive_contract_pass_rate']:.2f} |")
    lines += [
        "",
        "Speedup is against plain decoding of the same token "
        "target under the stated cost model. Below 1.000 is "
        "slower than not speculating. Nothing ran on a GPU.",
    ]
    return "\n".join(lines)
