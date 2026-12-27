# Changelog

## 0.5.0 - 2026-12-26

Per-tool rate limiting. A healthy tool with a downstream quota or
a per-call price could be burst by the model until the step budget
ran out; the circuit breaker only reacts after failures.

- New opt-in token bucket per tool:
  `GuardrailConfig(tool_rate_limits={"search": ToolRateLimit(1.0, 3)})`
  allows a burst of 3 calls, then one call per second. Dict and
  (rate, burst) pair values are accepted and normalised. A tool
  with no entry is unlimited and the default empty dict leaves
  existing runs unchanged. Refill is proportional to elapsed time
  and capped at the burst, so idle time banks at most one burst.
- A call that finds the bucket empty is denied before execution
  with a recoverable `rate_limited` observation naming the
  retry-after interval: the handler does not run, no tool tokens
  or cost are charged, and other tools are unaffected. The
  runtime never sleeps; the model can pivot or retry after the
  interval. Denied calls spend nothing and are not recorded as
  actions. The check runs after the allowlist, circuit, retry,
  and loop checks, so calls those deny spend no token, while a
  call that passes every guardrail spends one even if validation
  or the handler then fails.
- Time comes from an injectable clock: `Guardrails` gains
  `time_fn`, and `AgentLoop` passes its own `time_fn`, so one
  clock drives both the time budget and refill and tests can
  script time exactly. A backwards clock grants no refill.
- New `FailureKind.RATE_LIMITED` (recoverable, not retryable),
  `RateLimitError` with `retry_after_seconds`, and exported
  `ToolRateLimit`. `Guardrails.rate_limit_tokens(tool)` and
  `rate_limit_retry_after(tool)` report bucket state for
  inspection.
- Bucket state is plain JSON in guardrail state, so a resumed run
  inherits a drained bucket instead of resetting it; only elapsed
  time refills it. Checkpoint format version is unchanged, and
  older config and state dicts still load. Replay no longer
  re-executes rate limited calls.
- New example, `examples/run_rate_limit_example.py`, and seeded
  eval, `eval/run_rate_limit_eval.py` (seed 42, 10 scenarios per
  family, limit 1.0 per second, burst 3, synthetic templates):
  burst handler calls fell from 209 without a limit to 30 with
  one and mean primary tool cost from $0.020900 to $0.003000 per
  scenario, while burst task success fell from 1.00 to 0.00 and
  mean steps were unchanged, because a model that keeps
  attempting still burns steps. Paced calls saw zero denials,
  pivoting to a fallback kept success at 1.00 with half the
  handler calls, and recovery after a denial succeeded at a cost
  of 3 extra mean steps.
- Test suite grows from 120 to 143 tests.

## 0.4.0 - 2026-12-26

Circuit breaker cooldown backoff. A tool that stays down was probed
at a fixed rate for the whole run: every cooldown of other work
earned another handler call against whatever was already failing.

- Each failed half-open probe now grows the cooldown:
  `circuit_breaker_backoff_multiplier` (default 2.0, rounded up)
  applied per failed probe, capped at
  `circuit_breaker_max_cooldown_actions` (default 64 executed
  actions, 0 for no cap; the cap never shortens the first
  cooldown). With the defaults the schedule is 8, 16, 32, 64, 64.
  A successful probe resets the cooldown to the base value, denied
  calls neither advance nor grow it, and a multiplier of 1.0
  restores the fixed cooldown. A base cooldown of 0 stays 0. There
  is no random jitter, so the schedule stays a pure function of the
  failure history and checkpoints, replay, and evals remain exactly
  reproducible.
- New `Guardrails.circuit_cooldown_actions(tool)` reports the
  current cooldown for an open tool or `None` when closed. The
  denial observation already stated the remaining wait and now
  reflects the backed-off value.
- Current cooldown is plain JSON in guardrail state, so a resumed
  run inherits the backed-off wait. Checkpoint format version is
  unchanged, and older config and state dicts still load, reading
  as the base cooldown.
- New seeded eval, `eval/run_circuit_backoff_eval.py` (seed 42, 10
  scenarios per family, 480 step horizon, synthetic templates):
  long-outage probes fell from 200 with a fixed cooldown to 40 with
  backoff, while recovery during an outage was detected later
  (mean delay 33.38 executed actions against 5.60) and 2 of 10
  runs missed the recovery inside the horizon against 0 of 10.
  Recovery before the first probe was identical on both sides.
- Test suite grows from 104 to 120 tests.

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
