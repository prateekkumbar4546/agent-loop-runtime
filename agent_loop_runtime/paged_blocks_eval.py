"""Seeded evaluation for paged block fork contracts.

Six workload families, each replayed under copy_on_write,
eager_copy, and shared_mutable fork modes. Shapes are
scenario inputs with seeded jitter, not measurements:
blocks hold 16 tokens, token ids stand in for key-value
state, and copy cost is counted in tokens copied. The
contract bounds corrupted sequences at 0, leaked blocks
at 0, tokens copied at 4096, and allocation failure
fraction at 0.05. Nothing here touches a GPU.

- ``beam_divergence``: one long parent forks into eight
  branches that append different tokens. Writing into the
  shared tail block corrupts branches under shared_mutable,
  eager copy pays the whole prefix per branch, and
  copy-on-write copies only the partial tail.
- ``prefix_fanout``: a long shared prefix forks into
  thirty-two branches that each append a few tokens. This
  is the parallel sampling shape where eager copy cost
  grows with prefix length times branch count while
  copy-on-write stays at one tail block per branch.
- ``append_heavy``: branches append far more than the
  prefix they forked from. Copy cost stops being the
  deciding term, both safe modes pass, and peak block use
  is set by the new tokens every mode must store.
- ``churn_cycles``: repeated create, fork, append, and
  free cycles. The check is the free pool: reference
  counts must return every block, with no leak and no
  double free, cycle after cycle.
- ``pool_exhaustion``: the pool is too small for the
  branches the workload asks for. Allocation failures are
  atomic, so safe modes corrupt nothing, but no mode
  passes the failure bound. That failure needs a bigger
  pool or fewer branches, not a different fork mode.
- ``tail_full_fork``: the parent length is an exact block
  multiple, so appends land in fresh blocks and even
  shared_mutable corrupts nothing. The unsafe mode passing
  here is the point: a test suite that only forks at block
  boundaries would call the missing guard correct.
"""

from __future__ import annotations

import random

from .paged_blocks import (
    BlockOperation,
    PagedBlockContract,
    PagedBlockPlanner,
)

__all__ = ["format_report", "run_paged_blocks_eval"]

_MODES = ("copy_on_write", "eager_copy", "shared_mutable")
_CONTRACT = PagedBlockContract(
    max_corrupted_sequences=0,
    max_leaked_blocks=0,
    max_tokens_copied=4096,
    max_allocation_failure_fraction=0.05)
_BLOCK_TOKENS = 16


def _planner(total_blocks: int) -> PagedBlockPlanner:
    return PagedBlockPlanner(
        total_blocks=total_blocks, block_tokens=_BLOCK_TOKENS)


def _partial_length(rng: random.Random, full_blocks: int) -> int:
    return full_blocks * _BLOCK_TOKENS + rng.randint(1, _BLOCK_TOKENS - 1)


def _tokens(base: int, count: int) -> tuple[int, ...]:
    return tuple(base + i for i in range(count))


def _branch_ops(parent_length: int, branches: int, append_tokens: int,
                *, chunk: int = 16, free_at_end: bool = False,
                prefix: str = "") -> list[BlockOperation]:
    operations = [BlockOperation(
        "create", f"{prefix}parent", tokens=_tokens(0, parent_length))]
    for branch in range(branches):
        operations.append(BlockOperation(
            "fork", f"{prefix}branch-{branch}",
            source_id=f"{prefix}parent"))
    steps = -(-append_tokens // chunk)
    for step in range(steps):
        count = min(chunk, append_tokens - step * chunk)
        for branch in range(branches):
            base = 100_000 + branch * 10_000 + step * chunk
            operations.append(BlockOperation(
                "append", f"{prefix}branch-{branch}",
                tokens=_tokens(base, count)))
    if free_at_end:
        for branch in range(branches):
            operations.append(BlockOperation(
                "free", f"{prefix}branch-{branch}"))
        operations.append(BlockOperation("free", f"{prefix}parent"))
    return operations


def _family_beam_divergence(rng: random.Random):
    operations = _branch_ops(
        _partial_length(rng, 64), branches=8, append_tokens=64)
    return _planner(1024), operations


def _family_prefix_fanout(rng: random.Random):
    operations = _branch_ops(
        _partial_length(rng, 128), branches=32, append_tokens=4,
        chunk=4)
    return _planner(8192), operations


def _family_append_heavy(rng: random.Random):
    operations = _branch_ops(
        _partial_length(rng, 16), branches=6, append_tokens=1024,
        chunk=64)
    return _planner(1024), operations


def _family_churn_cycles(rng: random.Random):
    operations: list[BlockOperation] = []
    for cycle in range(40):
        operations.extend(_branch_ops(
            _partial_length(rng, 8), branches=3, append_tokens=32,
            free_at_end=True, prefix=f"cycle-{cycle}-"))
    return _planner(256), operations


def _family_pool_exhaustion(rng: random.Random):
    operations = _branch_ops(
        _partial_length(rng, 32), branches=12, append_tokens=128)
    return _planner(96), operations


def _family_tail_full_fork(rng: random.Random):
    # Length is an exact block multiple on purpose, so the
    # shared tail block is full and no append writes into it.
    operations = _branch_ops(
        32 * _BLOCK_TOKENS, branches=8, append_tokens=64)
    return _planner(1024), operations


_FAMILIES = {
    "beam_divergence": _family_beam_divergence,
    "prefix_fanout": _family_prefix_fanout,
    "append_heavy": _family_append_heavy,
    "churn_cycles": _family_churn_cycles,
    "pool_exhaustion": _family_pool_exhaustion,
    "tail_full_fork": _family_tail_full_fork,
}


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def run_paged_blocks_eval(seed: int = 42,
                          per_family: int = 10) -> dict:
    if per_family < 1:
        raise ValueError("per_family must be at least 1")
    families: dict[str, dict] = {}
    for name, build in _FAMILIES.items():
        rng = random.Random(f"{seed}:{name}")
        rows = {key: [] for key in (
            f"{m}_{metric}" for m in _MODES for metric in (
                "corrupted", "copied", "peak", "failure",
                "leaked", "pass"))}
        rows["chosen_pass"] = []
        rows["chosen_copy_on_write"] = []
        for _ in range(per_family):
            planner, operations = build(rng)
            choice = planner.choose_mode(
                operations, _MODES, contract=_CONTRACT)
            rows["chosen_pass"].append(
                1.0 if choice.mode is not None else 0.0)
            rows["chosen_copy_on_write"].append(
                1.0 if choice.mode == "copy_on_write" else 0.0)
            for mode in _MODES:
                plan = choice.plans[mode]
                rows[f"{mode}_corrupted"].append(
                    float(plan.corrupted_sequences))
                rows[f"{mode}_copied"].append(float(plan.tokens_copied))
                rows[f"{mode}_peak"].append(plan.peak_block_fraction)
                rows[f"{mode}_failure"].append(
                    plan.allocation_failure_fraction)
                rows[f"{mode}_leaked"].append(float(plan.leaked_blocks))
                rows[f"{mode}_pass"].append(
                    1.0 if choice.reports[mode].passed else 0.0)
        families[name] = {key: _mean(values)
                          for key, values in rows.items()}
    return {"seed": seed, "per_family": per_family,
            "families": families}


def format_report(report: dict) -> str:
    lines = [
        f"paged blocks eval: seed {report['seed']}, "
        f"{report['per_family']} scenarios per family",
        "family | corrupted cow | eager | mutable | copied cow | "
        "eager | mutable | peak cow | eager | failure cow | eager | "
        "leaked cow | pass cow | eager | mutable | chosen | "
        "chosen cow",
    ]
    for name, row in report["families"].items():
        lines.append(
            f"{name} | {row['copy_on_write_corrupted']:.1f} | "
            f"{row['eager_copy_corrupted']:.1f} | "
            f"{row['shared_mutable_corrupted']:.1f} | "
            f"{row['copy_on_write_copied']:.0f} | "
            f"{row['eager_copy_copied']:.0f} | "
            f"{row['shared_mutable_copied']:.0f} | "
            f"{row['copy_on_write_peak']:.3f} | "
            f"{row['eager_copy_peak']:.3f} | "
            f"{row['copy_on_write_failure']:.3f} | "
            f"{row['eager_copy_failure']:.3f} | "
            f"{row['copy_on_write_leaked']:.1f} | "
            f"{row['copy_on_write_pass']:.2f} | "
            f"{row['eager_copy_pass']:.2f} | "
            f"{row['shared_mutable_pass']:.2f} | "
            f"{row['chosen_pass']:.2f} | "
            f"{row['chosen_copy_on_write']:.2f}")
    return "\n".join(lines)
