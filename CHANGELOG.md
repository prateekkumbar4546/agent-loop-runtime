# Changelog

## 0.3.0 - 2026-12-25

Per-tool circuit breaker. A tool whose handler keeps failing with
varied arguments no longer gets called until the step budget runs
out; the identical-action retry cap could not see that shape.

- After `circuit_breaker_threshold` consecutive handler failures for
  one tool (default 5), the breaker opens. Further calls are denied
  before execution with a recoverable `circuit_open` observation: the
  handler does not run and no tool tokens or cost are charged, so the
  model can pivot to a fallback tool. Setting the threshold to 0
  disables the breaker and restores the previous behaviour.
- After `circuit_breaker_cooldown_actions` executed actions (default
  8), the next call is a half-open probe. A successful probe closes
  the breaker; a failing probe reopens it for another cooldown.
  Denied calls do not advance the cooldown. After
  `circuit_breaker_max_blocked_attempts` denied calls (default 3),
  the next attempt ends the run with `circuit_open`.
- Only handler failures count. Validation errors, unknown tools, and
  allowlist denials neither trip nor reset the breaker; a success
  resets the consecutive count, so intermittent failures never trip
  it. Other tools are unaffected.
- New `FailureKind.CIRCUIT_OPEN` (recoverable, not retryable) and
  `CircuitOpenError`. `Guardrails.circuit_state(tool)` reports
  closed, open, or half-open. `record_action` gains an optional
  `failure_kind` argument.
- Breaker state is plain JSON in guardrail state, so checkpoints
  carry an open circuit across a resume. Checkpoint format version
  is unchanged, and older config and state dicts still load. Replay
  no longer re-executes calls a guardrail denied before execution
  (allowlist, loop detection, open circuit).
- New seeded eval, `eval/run_circuit_breaker_eval.py`: across three
  harm families the failing handler ran 160 times with the breaker
  and 420 times without, while four legitimate families saw zero
  denials and full success on both sides (seed 42, 10 scenarios per
  family, synthetic templates).
- Test suite grows from 82 to 104 tests.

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
