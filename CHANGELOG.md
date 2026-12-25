# Changelog

## 0.2.0 - 2026-12-25

Near-duplicate loop detection. A model that varies arguments
cosmetically while making no progress no longer resets the loop
counters.

- Arguments are canonicalised before fingerprinting: case,
  whitespace, punctuation, and filler words are normalised, numeric
  forms unify (`"10"`, `10`, and `10.0` match), scalar lists are
  sorted, and volatile keys such as `request_id` and `timestamp`
  are dropped when other arguments remain. The repeated-action,
  retry, and two-action cycle checks all use the canonical
  fingerprint. Tool handlers still receive the original arguments.
- New similarity layer: each call is compared with recent calls to
  the same tool using the Dice coefficient over argument features.
  After `max_near_duplicate_action` similar calls (default 4) at or
  above `near_duplicate_threshold` (default 0.85) inside the recent
  window, the run stops with `loop_detected`.
- False-positive guardrails: same-tool comparison only, a 16-action
  window, a minimum amount of argument evidence, and exemptions for
  monotonic numeric progression (pagination, offsets, widening
  limits) and batch work over distinct ids. Repeating an id or
  jittering a number back and forth breaks the exemptions.
- `argument_similarity` and `canonicalize_arguments` are exported.
  `GuardrailConfig` gains `canonicalize_arguments`,
  `volatile_argument_keys`, `max_near_duplicate_action`, and
  `near_duplicate_threshold`. Setting `canonicalize_arguments` off
  and `max_near_duplicate_action` to 0 restores the 0.1.0
  behaviour. Older config and checkpoint state dicts still load.
- Guardrail state now records recent canonical actions so resumed
  runs keep near-duplicate counts. Checkpoint format version is
  unchanged.
- New seeded eval, `eval/run_loop_detection_eval.py`: 70/70 standard
  evasion sequences caught against 0/70 for exact-only matching,
  0/30 hard evasion sequences caught (short-query suffix, short
  synonym swap, paraphrase), and 0/90 legitimate sequences flagged
  (seed 42, 10 sequences per family, synthetic templates).
- Test suite grows from 53 to 82 tests.

## 0.1.0 - 2026-12-24

Initial release: plan, act, observe, reflect loop runtime with step,
token, cost, and time budgets, allowlist, retry, exact-repeat loop,
and no-progress guardrails, a failure taxonomy, trace recording with
replay, checkpoint and resume, deterministic examples, and a seeded
loop versus single-shot evaluation. Standard library only.
