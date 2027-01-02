# agent-loop-runtime

A small, dependency-free runtime for the plan, act, observe, reflect
loop, with the controls that make a loop safe to run unattended:
budgets with deadline propagation, graceful degradation fallback
chains, prompt prefix cache planning with reuse and cost
accounting, KV cache capacity and admission planning,
speculative decoding acceptance contracts, chunked
prefill scheduling with latency contracts, KV cache
preemption recovery contracts, LoRA adapter swap
contracts, prefix KV cache reuse safety contracts, and
continuous batching admission fairness contracts, and
prefill and decode disaggregation KV transfer contracts, and
paged attention block table copy-on-write fork contracts, and
prefix-aware request routing contracts for multi-replica
inference serving, grammar constrained decoding contracts
with budget aware viability pruning, KV cache quantization
scale and rounding contracts, attention sink and sliding
window KV eviction contracts, tool call idempotency and
replay guard contracts, mixture of experts routing and
capacity contracts, tensor parallel KV shard consistency
contracts, KV cache tiered offloading contracts,
pipeline parallel microbatch schedule contracts,
expert parallel all to all routing contracts,
data parallel gradient bucket contracts,
fully sharded data parallel contracts with gathered
buffer and prefetch accounting,
context parallel ring attention contracts with
contiguous, zigzag, and striped sequence cuts,
activation checkpointing contracts with selective,
full, uniform, and peak optimal segment policies,
learning rate schedule contracts with constant, cosine,
linear, exponential, inverse square root, and warmup
stable decay policies,
sequence packing contracts with one per sequence, next
fit, first fit, best fit, first fit decreasing, and
concatenate split policies,
gradient clipping contracts with no clip, global norm,
per tensor norm, value clamp, and adaptive policies,
guardrails including per-tool circuit breakers and
rate limits, a failure taxonomy, trace
recording with replay, and checkpoint and resume.

Python 3.10 or newer, standard library only. No network calls. The
model is an interface you implement; the repo ships a deterministic
mock model so every example, test, and eval runs offline and
reproducibly.

## Why

A loop that can call tools needs more than a while statement. It needs
a hard cap on steps, tokens, cost, and time. It needs to stop when it
repeats itself, when it stops making progress, and when a tool keeps
failing. It needs a record of what happened that can be replayed
against the tools later, and a way to resume after an interruption
without resetting its safety counters. This package is that layer,
kept small enough to read in one sitting.

## Quick start

```bash
python3 examples/run_examples.py
python3 eval/run_eval.py
python3 eval/run_loop_detection_eval.py
python3 eval/run_circuit_breaker_eval.py
python3 eval/run_circuit_backoff_eval.py
python3 eval/run_rate_limit_eval.py
python3 examples/run_rate_limit_example.py
python3 eval/run_deadline_eval.py
python3 examples/run_deadline_example.py
python3 eval/run_fallback_eval.py
python3 examples/run_fallback_example.py
python3 eval/run_prompt_cache_eval.py
python3 examples/run_prompt_cache_example.py
python3 eval/run_kv_capacity_eval.py
python3 examples/run_kv_capacity_example.py
python3 eval/run_speculative_eval.py
python3 examples/run_speculative_example.py
python3 eval/run_chunked_prefill_eval.py
python3 examples/run_chunked_prefill_example.py
python3 eval/run_preemption_eval.py
python3 examples/run_preemption_example.py
python3 eval/run_adapter_swap_eval.py
python3 examples/run_adapter_swap_example.py
python3 eval/run_prefix_reuse_eval.py
python3 examples/run_prefix_reuse_example.py
python3 eval/run_batch_fairness_eval.py
python3 examples/run_batch_fairness_example.py
python3 eval/run_kv_transfer_eval.py
python3 examples/run_kv_transfer_example.py
python3 eval/run_paged_blocks_eval.py
python3 examples/run_paged_blocks_example.py
python3 eval/run_prefix_routing_eval.py
python3 examples/run_prefix_routing_example.py
python3 eval/run_grammar_decoding_eval.py
python3 examples/run_grammar_decoding_example.py
python3 eval/run_kv_quant_eval.py
python3 examples/run_kv_quant_example.py
python3 eval/run_kv_eviction_eval.py
python3 examples/run_kv_eviction_example.py
python3 eval/run_idempotency_eval.py
python3 examples/run_idempotency_example.py
python3 eval/run_moe_routing_eval.py
python3 examples/run_moe_routing_example.py
python3 eval/run_tp_shard_eval.py
python3 examples/run_tp_shard_example.py
python3 eval/run_kv_offload_eval.py
python3 examples/run_kv_offload_example.py
python3 eval/run_pipeline_schedule_eval.py
python3 examples/run_pipeline_schedule_example.py
python3 eval/run_expert_parallel_eval.py
python3 examples/run_expert_parallel_example.py
python3 eval/run_grad_accum_eval.py
python3 examples/run_grad_accum_example.py
python3 eval/run_ddp_buckets_eval.py
python3 examples/run_ddp_buckets_example.py
python3 eval/run_fsdp_shard_eval.py
python3 examples/run_fsdp_shard_example.py
python3 eval/run_context_parallel_eval.py
python3 examples/run_context_parallel_example.py
python3 eval/run_activation_checkpoint_eval.py
python3 examples/run_activation_checkpoint_example.py
python3 eval/run_sequence_packing_eval.py
python3 examples/run_sequence_packing_example.py
python3 eval/run_grad_clip_eval.py
python3 examples/run_grad_clip_example.py
python3 -m unittest discover -s tests
```

```python
from agent_loop_runtime import AgentLoop, Budget, GuardrailConfig
from agent_loop_runtime.examples import make_ticket_triage

bundle = make_ticket_triage()
loop = AgentLoop(
    model=bundle.model,
    registry=bundle.registry,
    budget=Budget(max_steps=30, max_tokens=20000, max_cost_usd=1.0),
    guardrails=GuardrailConfig(max_retries=2, max_repeated_action=3),
)
result = loop.run(bundle.task, checkpoint_path="checkpoint.json")
print(result.status, result.stop_reason, result.answer)
print(result.usage)
```

## The loop

Each run moves through four phases:

1. **Plan.** The model receives the task and the public tool schemas
   and returns a plan. Plan tokens and cost are charged to the budget.
2. **Act.** The model receives the task, the plan, and the full
   history of past actions and observations, and returns either a
   tool action or a finish action with the final answer.
3. **Observe.** The runtime grants the call a deadline slice,
   checks the allowlist, circuit breaker, retry cap, loop
   detector, and rate limiter, validates arguments against the
   tool schema, charges the tool call to the budget, runs the
   handler, and records the result as an observation. When the
   call fails in a way a substitute tool could serve and a
   fallback chain is configured, the substitutes are tried in
   order inside the same step. Recoverable failures become
   observations the model can react to instead of crashing the
   run.
4. **Reflect.** The model reports whether the step made progress.
   Consecutive no-progress reflections trip the no-progress guardrail.
   A reflection can also ask to stop.

History is passed in full on every call, so models can be stateless.
That is what makes checkpoint and resume work with a fresh model
instance.

## Stopping criteria

A run stops for exactly one recorded reason:

| Stop reason | Meaning |
|---|---|
| `finished` | The model emitted a finish action. |
| `success_predicate` | A caller-supplied predicate over history returned True. |
| `model_stopped` | A reflection asked to stop. |
| `budget` | A step, token, cost, or time cap was hit. |
| `guardrail` | Loop detection, no-progress, the retry cap, or repeated attempts against an open circuit fired. |
| `model_error` | The model raised or returned an invalid action. |

## Budgets

`Budget(max_steps, max_tokens, max_cost_usd, max_seconds)` caps four
resources. Charges are checked before they are applied: a charge that
would cross a cap raises instead of silently overshooting, and usage
stays at its pre-charge value so checkpoints remain truthful. Model
calls declare their token and cost charges on the plan, action, and
reflection objects. Tools declare `tokens_per_call` and
`cost_usd_per_call` on their spec. The clock is injectable, which
keeps time-budget tests deterministic.

### Deadline budget propagation

The time budget used to be discovered at the top of the next loop
iteration: one slow tool could spend the whole budget, including
the time needed to finish or clean up, and the next step simply
failed. Deadline propagation splits the wall-clock budget before
a call starts. Every tool call is granted a slice of the
remaining time, and the grant is recorded on the observation as
`deadline_seconds`.

```python
from agent_loop_runtime import AgentLoop, Budget, DeadlinePolicy

loop = AgentLoop(
    model=model,
    registry=registry,
    budget=Budget(max_steps=40, max_seconds=60.0),
    deadline=DeadlinePolicy(
        cleanup_reserve_seconds=5.0,
        default_tool_seconds=10.0,
        tool_seconds={"fetch": 20.0},
        min_tool_seconds=1.0,
        cleanup_tools=frozenset({"release_lock"}),
    ),
)
```

Ordinary tools may only spend `max_seconds` minus the cleanup
reserve, so when usable time runs out there is still time to
finish, and a tool named in `cleanup_tools` may spend the
reserve. `default_tool_seconds` and `tool_seconds` cap one
call's slice, so a single slow tool cannot take the whole usable
budget in one grant. A call that could only be granted less
than `min_tool_seconds` is denied before execution with a
recoverable `deadline_exceeded` observation: the handler does
not run, no tool tokens or cost are charged, and the reserve is
still intact. The gate runs before the guardrails, so a denied
call spends no rate limit token and feeds no loop counter, and
repeated denials do not stop the run; the step budget bounds a
model that ignores them. `split_across_remaining_steps=True`
instead divides the usable remainder by the steps still
available, so early calls cannot starve later ones, with the
minimum slice as a floor on the fair share. Cleanup tools are
exempt from the split. A reserve that leaves no usable time, or
a cap below the minimum slice, is rejected at construction
instead of failing every call at runtime.

A handler that can stop early opts in with
`accepts_deadline=True` on its `ToolSpec` and receives the
granted slice as a `deadline_seconds` keyword. It is injected by
the registry, never supplied by the model, and declaring it in
the argument schema is rejected at registration. Called outside
a run, the handler receives `None`. A synchronous handler cannot
be preempted, so a handler that ignores its slice and returns
late has its output discarded with a recoverable
`deadline_overrun` observation; its side effects stand, and the
overrun counts toward the retry cap like any handler failure. A
handler that raises keeps its own failure kind even if it also
ran long.

With no policy, each call is granted the whole remainder, which
still propagates a deadline to cooperative handlers and still
denies a call that starts after the budget is spent, but
reserves and caps nothing. The slice is recorded only when a
policy is configured or the handler is cooperative, so traces
of deterministic runs stay identical run to run. Supply the
same policy on resume, as with the budget and guardrails:
elapsed time carries over in the checkpoint, so a resumed run
inherits the usable time already spent. Replay does not
re-execute deadline denials, passes the recorded slice to
cooperative handlers, and re-runs overrun calls, which report a
mismatch if they now return inside the slice, because replay
has no clock to reproduce the original timing.

The limits are deliberate. Propagation is cooperative: the
runtime cannot stop a handler, a model call, or a reflection
that runs long, it can only refuse to start the next tool call
and discard a late result. The reserve protects time, not
steps or tokens, so a model that burns its step budget on
denials can still lose the ending. And a minimum slice refuses
some calls that would have fitted, which the eval below shows
in its late start family.

## Tools and schemas

Tools register with a name, a description, and a parameter schema in a
small documented subset of JSON Schema: `type`, `properties`,
`required`, `additionalProperties`, `items`, `enum`, `minimum`,
`maximum`, `minLength`, and `minItems`. Unknown schema keywords are
rejected at registration time so a typo cannot silently disable a
check. Arguments are validated before the handler runs, and the
handler receives a deep copy so it cannot mutate the recorded action.

## Guardrails

`GuardrailConfig` controls six protections plus observation size:

- **Allowlist.** `allowed_tools` restricts which registered tools may
  run. A denied call is a recoverable observation, not a crash.
- **Max retries.** The same failing action may be retried up to
  `max_retries` times before the run stops with `retry_exhausted`.
- **Circuit breaker.** A tool whose handler keeps failing, whatever
  arguments it gets, stops being called after a threshold of
  consecutive failures. Denied calls do not run the handler or charge
  the tool cost, and the model can pivot to another tool. Details
  below.
- **Rate limiting.** A tool with a configured token bucket may run
  at most its burst back to back, then at its refill rate. Denied
  calls do not run the handler or charge the tool cost, and the
  denial names the retry-after interval. Details below.
- **Deadline propagation.** Each tool call is granted a slice of
  the remaining wall-clock budget, capped per tool and held back
  from a cleanup reserve. A call that cannot be granted a
  minimum slice is denied before execution, and a handler that
  returns past its slice has its output discarded. Details
  above, under Budgets.
- **Loop detection.** The same tool with the same arguments may run
  at most `max_repeated_action` times, judged on canonicalised
  arguments so cosmetic variation does not reset the count. A
  two-action cycle (A, B, A, B) is also detected even when each
  action is under its own cap, and repeated near-duplicate calls are
  caught by the similarity layer described below.
- **No progress.** `max_no_progress` consecutive reflections reporting
  no progress stop the run.
- **Observation truncation.** Long string outputs are truncated before
  the model sees them, with the truncation flagged on the observation.

Guardrail state is plain JSON data and is stored in checkpoints, so a
resumed run keeps its loop, retry, circuit, and rate limit state
instead of resetting them.

### Near-duplicate loop detection

Exact matching is easy to evade. A model that is stuck can keep
issuing what is really the same call while changing the letter case,
adding a filler word, reordering the query, jittering a limit, or
attaching a fresh request id each time. Loop detection therefore has
two layers.

The first layer canonicalises arguments before fingerprinting.
Strings are unicode-normalised and case-folded, punctuation and a
small closed set of filler words are dropped, whitespace collapses,
numeric forms unify (`"10"`, `10`, and `10.0` are the same), scalar
lists are sorted, and top-level volatile keys such as `request_id`,
`trace_id`, and `timestamp` are dropped when other arguments remain.
A plain `id` or `ticket_id` is never treated as volatile, because
changing it usually means working on a different record.
Canonicalisation is for detection only: the tool handler always
receives the original arguments. Cosmetic retries of a failing call
also count against the retry cap, for the same reason.

The second layer compares each call with recent calls to the same
tool. Arguments flatten into features (one per string token, one per
other scalar, each tagged with its argument path) and similarity is
the Dice coefficient over those feature sets: 1.0 for the same
tokens in any order, about 0.89 for a five-token query with one
token added, 0.0 for no shared features. When
`max_near_duplicate_action` earlier calls inside the recent window
score at or above `near_duplicate_threshold`, the next similar call
stops the run with `loop_detected`. `argument_similarity(a, b)` and
`canonicalize_arguments(args)` are exported so callers can inspect
the same numbers the guardrail uses.

Similarity is a judgement call, so the layer is built to stay out of
the way of legitimately varied calls:

- Only calls to the same tool inside the last 16 actions count.
  Similar calls spread over a long run are separate episodes.
- A minimum amount of argument evidence is required. One differing
  argument, such as a single id or value, can never be a near
  duplicate on its own.
- The near-duplicate cap defaults to 4, one higher than the exact
  repeat cap of 3, and the threshold defaults to 0.85. Distinct
  template queries that differ in one term, such as configuring two
  different systems, score below it.
- Two progress shapes are exempt when every other argument is
  identical: a numeric argument moving strictly in one direction
  (page 1, 2, 3, or a widening limit), and an id argument taking a
  fresh value on every call (batch work over distinct records).
  Jitter such as a limit going 10, 11, 10 is not monotonic and is
  not exempt, and repeating an id breaks the batch exemption.

```python
guardrails = GuardrailConfig(
    max_repeated_action=3,        # exact or cosmetic repeats
    max_near_duplicate_action=4,  # similar calls; 0 disables the layer
    near_duplicate_threshold=0.85,
    canonicalize_arguments=True,  # off restores exact fingerprinting
)
```

The exemptions are a deliberate trade. A model could evade the
similarity layer by always inventing a fresh id or stepping a
counter, but that behaviour is indistinguishable from real batch
and pagination work, so the guardrail lets it pass and leaves it to
the step budget and the no-progress check.

### Per-tool circuit breaker

The retry cap counts identical actions. A tool that is down fails
with every set of arguments, so a model that keeps varying its calls
can hammer a broken tool until the step budget runs out, paying the
tool cost and adding load to whatever is already failing each time.
The circuit breaker covers that shape, per tool.

After `circuit_breaker_threshold` consecutive handler failures
(default 5), the breaker opens for that tool. Further calls are
denied before execution with a recoverable `circuit_open`
observation: the handler does not run and no tool tokens or cost are
charged, so the model can pivot to a fallback tool. After
`circuit_breaker_cooldown_actions` executed actions (default 8, any
tool), the next call is let through as a half-open probe. A
successful probe closes the breaker and resets the count; a probe
whose handler fails reopens it for a longer cooldown: each failed
probe multiplies the cooldown by `circuit_breaker_backoff_multiplier`
(default 2.0, rounded up), capped at
`circuit_breaker_max_cooldown_actions` (default 64, 0 for no cap), so
a tool that stays down is probed at a decaying rate (8, 16, 32, 64,
64 executed actions with the defaults) instead of a fixed rate
forever. A successful probe resets the cooldown to the base value,
and a multiplier of 1.0 restores the fixed cooldown. There is no
random jitter: the schedule is a pure function of the failure
history, which keeps checkpoints, replay, and evals exactly
reproducible. Denied calls do
not advance the cooldown, so hammering an open circuit cannot earn a
probe early. A model that keeps trying anyway stops the run: after
`circuit_breaker_max_blocked_attempts` denied calls (default 3), the
next attempt ends the run with `circuit_open` instead of burning the
rest of the budget on blocked calls.

Only handler failures count. Validation errors, unknown tools, and
allowlist denials are the caller's fault, not evidence that the tool
is down, so they neither trip nor reset the breaker. A success
resets the consecutive count, so intermittent failures that alternate
with successes never trip it. Calls to other tools in between do not
reset the count. Breaker state rides in checkpoints, so a resumed
run inherits an open circuit instead of resetting it, and replay
never re-executes a denied call. `Guardrails.circuit_state(tool)`
reports `closed`, `open`, or `half_open` for inspection.

```python
guardrails = GuardrailConfig(
    circuit_breaker_threshold=5,          # 0 disables the breaker
    circuit_breaker_cooldown_actions=8,   # executed actions before a probe
    circuit_breaker_max_blocked_attempts=3,
    circuit_breaker_backoff_multiplier=2.0,  # 1.0 keeps the cooldown fixed
    circuit_breaker_max_cooldown_actions=64,  # cap; 0 means no cap
)
```

`Guardrails.circuit_cooldown_actions(tool)` reports the current
cooldown for an open tool, or `None` when the circuit is closed, and
the denial observation states how many more executed actions must
pass before a probe is allowed, so the model sees the backed-off
wait rather than guessing.

The tradeoffs are deliberate. Backoff cuts probe load during a
long outage but delays noticing a recovery: a tool that heals just
after a failed probe waits out the grown cooldown, up to the cap,
before the next probe finds it. Lower the cap, or set the
multiplier to 1.0, for tools where fast recovery detection matters
more than probe load. The cooldown counts executed actions,
not wall-clock time, which keeps runs deterministic and
checkpoint-safe but means a tool that recovers in seconds still
waits for other work to happen first; a run with nothing else to do
gets denials and then stops rather than probing on a timer. The
threshold counts consecutive failures, not a failure rate, so a tool
failing half its calls forever never trips it. And with a single
tool and no fallback, an open circuit ends the run sooner than the
step budget would have. That is the point when the tool is down, but
it also cuts off a tool that would have recovered on the sixth call.
Lower the threshold for expensive or fragile tools, raise it or set
it to 0 for cheap ones where retrying is harmless. Note also that an
honest no-progress reflection usually stops a run before five
consecutive failures; the breaker is the backstop for reflections
that keep claiming progress, and for runs where other tools succeed
in between while one tool keeps failing.

### Per-tool rate limiting

The circuit breaker reacts to failure. Rate limiting is for a
healthy tool that must not be called too often: a downstream
quota, a per-call price, or a fair-use limit that a bursting model
would trip in seconds. Each configured tool gets a token bucket.
The bucket holds up to `burst` tokens and refills at
`rate_per_second`; a call that passes the other guardrails spends
one token. A burst of 3 at 1.0 per second allows three immediate
calls, then one call per second. Idle time banks at most one
burst, so a long pause does not earn an unlimited run later.

A call that finds the bucket empty is denied before execution with
a recoverable `rate_limited` observation naming the retry-after
interval, for example `retry-after 1 seconds`. The handler does
not run and no tool tokens or cost are charged, so the model can
pivot to another tool, which has its own bucket or none, or retry
the same call once enough time has passed. The runtime never
sleeps on the model's behalf: waiting is the caller's and model's
decision, expressed as other work or a later run. Denied calls
spend nothing and are not recorded as actions, so hammering a
drained bucket neither drains it further nor feeds the loop and
retry counters. It does still cost a step and a model call per
attempt, so a model that ignores the denial burns its step budget
instead of the tool budget. There is no blocked-attempt stop rule
for rate limiting; the step budget is the bound.

Rate limiting is opt-in per tool. A tool with no entry in
`tool_rate_limits` is unlimited, and the default empty dict
changes nothing for existing runs.

```python
from agent_loop_runtime import GuardrailConfig, ToolRateLimit

guardrails = GuardrailConfig(
    tool_rate_limits={
        "search": ToolRateLimit(rate_per_second=1.0, burst=3),
        "fetch": {"rate_per_second": 0.5, "burst": 2},
    }
)
```

The check runs last, after the allowlist, circuit breaker, retry
cap, and loop detection, so a call denied by those spends no
token. A call that passes every guardrail spends its token even
if argument validation or the handler then fails, because the
attempt is what a downstream quota counts, and exempting malformed
calls would let them bypass the limit entirely. Bucket state is
plain JSON in guardrail state, so a checkpoint carries a drained
bucket across a resume: resuming does not refill it, only elapsed
time does. Supply the same `tool_rate_limits` config on resume,
as with the other guardrails. `Guardrails.rate_limit_tokens(tool)`
and `Guardrails.rate_limit_retry_after(tool)` report the current
level and wait for inspection, or `None` for an unlimited tool.

Time comes from an injectable clock. `AgentLoop` passes its
`time_fn` to the guardrails, so one clock drives both the time
budget and bucket refill, and tests and evals can script time
exactly instead of sleeping. A frozen clock never refills a bucket
and never trips the time budget. A clock that moves backwards,
for example a checkpoint restored under a clock that restarted,
grants no refill and does not move the bucket timestamp backwards,
so the same interval cannot be refilled twice.

The limits are deliberate. Buckets are per run and per process:
two runs against the same downstream service each get their own
bucket, so a quota shared across processes still needs a shared
limiter downstream. The burst is real: `burst` calls can land at
the same instant by design, so set it to what the downstream can
absorb at once, not to an average. And the limiter protects the
tool, not the task: a burst the task genuinely needed will be
denied and reported, not made to succeed, which the eval below
shows in its success column.

## Graceful degradation fallback chains

When a primary tool fails in a way that says nothing about the
request itself, the model used to have to notice the failure
observation and pivot to a substitute tool on a later step. That
pivot costs a model call, depends on the model remembering which
tools substitute for which, and arrives one step late. A fallback
chain moves the pivot into the runtime. The caller declares, per
primary tool, an ordered list of substitutes, and the runtime
tries them inside the same step until one succeeds or the chain
runs out.

```python
from agent_loop_runtime import FallbackPolicy, FallbackStep

loop = AgentLoop(
    model=model,
    registry=registry,
    fallbacks=FallbackPolicy(
        chains={
            "search": [
                FallbackStep(
                    "cached_search",
                    argument_map={"term": "query"},
                    static_arguments={"limit": 5},
                ),
                "archive_search",
            ]
        }
    ),
)
```

A plain tool name passes the primary arguments through unchanged,
which suits a substitute with the same schema. A `FallbackStep`
maps argument names from the primary call and can add static
arguments; mapped values overlay static defaults. A mapped source
argument the primary call did not carry fails that attempt with a
validation error before anything runs, and the chain moves on.
The shorthand `fallbacks={"search": "cached_search"}` is accepted
too. Every tool a policy names must be registered before the loop
is constructed, so a typo fails fast at startup instead of being
discovered mid-outage. Chains hold at most 8 steps, may not
repeat a tool, and may not contain the primary itself: a chain
degrades to a different tool, it does not retry.

Chains trigger on the recoverable kinds where the request was
fine and a substitute could plausibly serve it: `tool_error`,
`circuit_open`, `rate_limited`, `deadline_exceeded`, and
`deadline_overrun`. `trigger_kinds` can narrow that set. Caller
and configuration errors never trigger. A validation error, an
unknown tool, or an allowlist denial is deterministic, and
degrading around it would mask a bug in the request or the
configuration, so those kinds are rejected as trigger kinds at
construction. A deadline denial degrading to a cleanup tool is
the deliberate exception that proves the rule: the cleanup tool
may spend the reserve the primary could not.

Every fallback attempt goes through the full execution path, not
a shortcut around it: a fresh deadline slice from the remaining
budget, the allowlist, circuit breaker, retry cap, loop detector,
and rate limiter, argument validation, and the token and cost
charge. A fallback that is itself circuit-open or rate limited
is skipped by denial, exactly like a primary call, and the chain
moves on. A budget stop during a fallback charge ends the run,
and loop detection stops the chain where it stands. The retry
cap and the blocked-attempts limit on an open circuit are the
two rescuable fatals: both say the primary tool is not serving,
which is what a chain exists for, so a fallback success continues
the run degraded, and the fatal stands when no fallback
succeeds. Attempts are recorded as executed actions, so a model
that keeps calling a dead primary and being rescued still trips
loop detection. The chain buys degraded success, not an
exemption from the loop controls. Chains are one level deep: a
fallback tool's own chain does not fire for a call that was
itself a fallback attempt, so the worst case cost of one step is
one plus the chain length.

The observation tells the whole story. On a degraded success,
`ok` is True, `output` is the substitute's output, `tool_name`
and `served_by` name the substitute, and `fallback_attempts`
records the primary attempt and every fallback attempt in order,
with arguments, error kinds, and deadline slices. When the chain
runs out, the observation reports the last attempt and its error
summarises every attempt. The primary failure also stays in the
run's failure list, so an outage is visible even when every step
was rescued. With no policy configured, observations look exactly
as they did before, and older checkpoint dicts still load.
Supply the same policy on resume, as with the deadline policy.
Replay re-executes the attempt that decided the observation, the
serving fallback on success or the last attempt on failure, with
its recorded arguments and slice; earlier attempts are not
re-run.

## Prompt prefix cache planning

Model servers can reuse the key-value state of a prompt prefix
when a later request starts with the same tokens, and usually
charge less for the reused part. Whether reuse happens depends on
choices the caller makes before sending anything: how the prompt
splits into a shared prefix and a unique suffix, the order
requests go out in, and whether unique suffixes may push shared
prefixes out of a finite cache. `PrefixCachePlanner` plans a
batch against a simulated prefix cache so those choices can be
measured first. It is accounting, not serving: no model, no GPU,
and no network. The caller describes each prompt as ordered
segments with token counts and supplies the capacity and rates.

```python
from agent_loop_runtime import (
    CacheCostModel, CacheRequest, PrefixCachePlanner, PromptSegment,
)

requests = [
    CacheRequest(
        request_id=f"support-{index}",
        segments=(
            PromptSegment("system-support", 512),
            PromptSegment(f"question-{index}", 128),
        ),
    )
    for index in range(3)
]
planner = PrefixCachePlanner(
    capacity_tokens=768,
    cost_model=CacheCostModel(
        miss_per_token=1.0, hit_per_token=0.1, write_per_token=0.25
    ),
    block_tokens=16,
)
planned = planner.plan(requests)  # cache-aware order, shared admission
naive = planner.plan(requests, order="arrival", admission="all")
print(planned.cached_tokens, planned.computed_tokens, planned.estimated_cost)
```

Segment keys identify content without carrying it, so prompt text
stays out of plans and logs. The cache model is stated plainly.
Reuse is block aligned, so a shared prefix of 100 tokens with a
16 token block reuses 96, and a tail that does not fill a block
is never cached. Reuse is a contiguous prefix: if an early block
was evicted, later resident blocks do not count, because their
state was computed on top of the missing part. Block identity
comes from segment keys and offsets, so the same content at a
different offset is a different block. That is conservative. It
can undercount reuse a real tokenizer would find, and it never
invents reuse that is not there. Eviction is least recently used
over blocks. Real servers differ in eviction policy, block size,
and cache sharing, so read the numbers as a comparison between
orderings under one stated model, not a prediction of a specific
bill. Rates are caller inputs for the same reason: a provider
that charges a cache write premium and a read discount sets all
three rates, and one that folds them into a single input rate
sets `write_per_token` to 0.

Two mechanisms do the work. Admission decides which computed
blocks enter the cache. The default, `admission="shared"`, admits
only blocks that appear in at least two requests in the batch, so
a long unique suffix cannot evict the shared prefix it rode in
on. `admission="all"` admits everything and is the naive
baseline. Shared admission needs the batch up front; a streaming
caller that cannot see future requests should use `all` and read
shared-admission numbers as an upper bound. Ordering is greedy:
at each step, among requests in the highest remaining priority
tier, the planner picks the one with the most currently reusable
prefix tokens, breaking ties toward the request whose blocks are
shared with the most remaining work, then arrival order.
`CacheRequest.priority` is a hard tier boundary, so urgent work
stays ahead of batch work and reuse is optimised only inside a
tier. Greedy is not optimal, and planning is quadratic in batch
size in the worst case, which suits batches a caller is about to
send rather than an unbounded stream. Each plan entry records
cached, computed, and written tokens, evictions, and estimated
cost at its planned position, and `CachePlan.to_dict()` is plain
JSON. A capacity that cannot hold one whole block, duplicate
request ids, and negative or non-finite rates are rejected up
front instead of producing a plan built on nonsense.

## KV cache capacity and admission planning

Prefix reuse decides how much prompt work can be skipped. Capacity
decides how many sequences can decode at once before the key-value
cache runs out of device memory and a server starts preempting
sequences and recomputing their state. `KVCachePlanner` does that
arithmetic before deployment. It is accounting, not serving: no
model, no GPU, and no network, and nothing in it measures a real
device. The caller supplies the model shape, the memory left after
weights and a reserve, and any quality penalty they measured for a
quantized cache.

```python
from agent_loop_runtime import (
    DeviceBudget, KVCachePlanner, KVPrecision, ModelShape,
    SequenceRequest,
)

planner = KVCachePlanner(
    shape=ModelShape(layers=32, kv_heads=8, head_dim=128),
    budget=DeviceBudget.from_gib(24, weights_gib=16, reserve_gib=2),
    block_tokens=16,
)
fp16 = KVPrecision("fp16", bytes_per_element=2.0, quality_penalty=0.0)
int8 = KVPrecision("int8", bytes_per_element=1.0, quality_penalty=0.3)
requests = [
    SequenceRequest(f"req-{i}", prompt_tokens=1024,
                    max_output_tokens=1024,
                    expected_output_tokens=256)
    for i in range(40)
]
plan = planner.choose_precision(requests, [fp16, int8],
                                max_quality_penalty=0.5)
print(plan.precision, len(plan.admitted), plan.utilisation)
```

Bytes per token are 2 (keys and values) times layers times
key-value heads times head dimension times bytes per element, so
grouped-query attention, which stores fewer key-value heads than
query heads, shrinks the cache by the group factor. A sliding
window cap, per-block quantization overhead, and block rounding
waste are all in the model and reported in the plan.

Two mechanisms do the work. Reserve-for-decode admission admits a
sequence only when prompt plus maximum output fits, rounded to
whole blocks, so an admitted sequence can always finish and never
needs preemption. The cost is stated in the plan as
reserved-but-unused tokens when expected output is supplied,
because a sequence that finishes early held space it never used.
Precision choice under a quality budget picks the precision that
admits the most requests without exceeding a caller-measured
penalty budget, preferring the smaller penalty on ties. The
penalty is a required input with no default: an unmeasured
quantized cache cannot enter the comparison with an unstated cost,
and a zero budget means full precision however much capacity
quantization would add. Admission runs in priority tiers, then
arrival order, deliberately not shortest-first, so long sequences
are not starved by a count-maximising policy the caller never
chose. A sequence larger than the whole cache is named oversized
rather than deferred forever.

The limits are plain. The model assumes one memory pool, the same
cache shape at every layer, no prefix sharing between admitted
sequences, and no fragmentation beyond block rounding and the
caller's reserve. It says nothing about kernel time, prefill cost,
or throughput. Read it as a comparison between configurations and
a lower bound on memory pressure, and measure the quality penalty
and the reserve on your own workload.

## Speculative decoding acceptance contracts

Speculative decoding pairs a cheap draft model with the target
model. The draft proposes a run of tokens, the target verifies
them in one parallel pass, the longest accepted prefix is kept,
and one bonus token comes from the target at the first
disagreement. When the draft usually agrees, several tokens land
per target pass. When it does not, the draft work is thrown away
and decoding runs slower than plain target decoding. Which side
of that line a deployment sits on depends on the per-token
acceptance rate, the draft cost relative to one target token,
and the cost of one verification pass. `SpeculativePlanner` and
`AcceptanceContract` do that arithmetic before deployment. It is
accounting, not serving: no model, no GPU, and no network, and
the acceptance rate is a required caller input with no default,
because a guessed rate is how a slowdown ships dressed as an
optimisation.

```python
from agent_loop_runtime import (
    AcceptanceContract, RoundRecord, SpeculativeConfig,
    SpeculativePlanner,
)

config = SpeculativeConfig(
    draft_length=5, acceptance_rate=0.80, draft_cost_ratio=0.10)
print(SpeculativePlanner.expected_speedup(config))       # 2.46
print(SpeculativePlanner.break_even_acceptance(5, 0.20)) # 0.509
choice = SpeculativePlanner.choose_draft_length(0.70, 0.50)
print(choice.draft_length, choice.beats_plain_decoding)  # 1 True

contract = AcceptanceContract(
    min_acceptance_rate=0.5, min_speedup=1.05,
    max_wasted_draft_fraction=0.6, draft_cost_ratio=0.20)
report = contract.check([RoundRecord(5, 1), RoundRecord(5, 0)])
print(report.passed, report.failures)
```

Expected tokens per round are `(1 - alpha ** (gamma + 1)) /
(1 - alpha)` for acceptance rate `alpha` and draft length
`gamma`, counting the accepted prefix plus the bonus token.
Expected cost per round is `gamma * draft_cost_ratio +
verify_cost_ratio` in plain-token units. Verification defaults
to one plain token, the usual memory-bound approximation, and is
an explicit input because it stops holding once a batch is
compute bound. Three mechanisms use the arithmetic.
Break-even analysis solves for the acceptance rate where
expected speedup crosses one, and returns `None` when no rate
can win, which happens when even a perfect draft costs more
than the tokens it returns. Draft length choice scores every
length in a range, prefers the shorter draft on ties, and
reports whether the best length beats plain decoding at all, so
do not speculate is a first-class answer. Acceptance contracts
score a recorded trace of rounds against caller bounds on
acceptance, realised speedup, and wasted draft fraction, naming
every failed clause with its measured value, which is the
guardrail that catches acceptance drifting after a model,
prompt mix, or temperature change.

One estimator detail matters. Accepted divided by drafted
understates the per-token acceptance rate, because a rejection
truncates the round and the untested tail never had the chance
to agree. The contract and the adaptive controller therefore
use the maximum likelihood estimate, total accepted over total
accepted plus rounds ending in rejection. The wasted fraction
keeps the plain share, since thrown-away work is what it
measures, and the two clauses can pull against each other: a
long cheap draft can pass acceptance and speedup while wasting
most of what it drafts. `AdaptiveDraftLength` keeps a sliding
window of recent rounds and sets the next draft length to the
optimum for the window estimate, returning zero, meaning decode
plainly, when no length beats plain decoding. A caller that
stops drafting entirely freezes the window, so serving code
that wants recovery detection should probe occasionally, as the
eval below does.

The limits are plain. Per-token acceptance is modelled as
independent, while real acceptance is correlated within a round
and varies by position, domain, and temperature. Cost ratios
shift with batch size and hardware, and neither memory
bandwidth nor scheduling is modelled. Read the numbers as a
comparison between configurations under one stated model and as
a deployment gate, not as a latency prediction.

## Chunked prefill scheduling and latency contracts

A serving step does two kinds of work with opposite shapes.
Prefill processes a whole prompt at once and is compute heavy.
Decode advances every running sequence by one token and is
latency sensitive: a user watching a stream feels the gap
between tokens, not the average throughput. Put one long prompt
into a step beside running decodes and that step runs long, so
every streaming sequence stalls for the length of the prefill.
Chunked prefill caps the tokens in one step, reserves room for
the decode tokens first, and spends what is left of the budget
on a slice of the next prompt. The stall shrinks, the long
prompt takes more steps to land, and each extra chunk pays
whatever fixed cost a step carries. `ChunkedPrefillPlanner`
prices that trade before deployment. It is arithmetic, not
serving: no model, no GPU, and no network, and the step costs
are required caller inputs with no defaults, because a guessed
rate is how a stall ships dressed as a schedule.

```python
from agent_loop_runtime import (
    ChunkedPrefillPlanner, LatencyContract, ServeRequest,
    StepCostModel,
)

planner = ChunkedPrefillPlanner(
    StepCostModel(prefill_seconds_per_token=0.00002,
                  decode_seconds_per_sequence=0.0005,
                  chunk_overhead_seconds=0.001),
    max_running_sequences=16)
requests = [ServeRequest(f"decode-{i}", 0.0, 256, 128)
            for i in range(8)] + [
    ServeRequest(f"long-{i}", 0.05 * i, 8192, 64)
    for i in range(4)]
contract = LatencyContract(max_time_to_first_token_seconds=1.0,
                           max_inter_token_seconds=0.02)
unchunked = planner.plan(requests, policy="unchunked")
chunked = planner.plan(requests, policy="chunked",
                       token_budget_per_step=512)
print(round(unchunked.max_inter_token_seconds, 4))  # 0.1703
print(round(chunked.max_inter_token_seconds, 4))    # 0.0165
print(contract.check(unchunked).passed,
      contract.check(chunked).passed)               # False True
choice = planner.choose_token_budget(
    requests, [64, 128, 256, 512, 1024, 2048],
    contract=contract)
print(choice.token_budget_per_step)                 # 512
```

One step costs the step overhead, plus prefill tokens times
the per-token prefill rate, plus decoding sequences times the
per-sequence decode rate, plus the chunk overhead when the
step carries any prefill. Decode cost is linear in batch size,
a caller approximation to measure at the batch being planned,
since real decode steps are closer to flat while memory bound
and rise once compute bound. Tokens land at the end of the
step that produced them, and completing prefill emits the
first output token. At most `max_running_sequences` sequences
occupy the server at once, counting a part-prefilled sequence
whose key-value state already exists, which is where a
capacity limit enters: size the cap from KV cache planning,
then ask here what schedule it produces. Waiting requests
start prefill in priority order, larger priority first, then
arrival, then id, and a started prefill is never preempted by
a later arrival, however urgent. One prompt prefills at a
time.

Two policies share that admission rule. `chunked` decodes
every running sequence in every step, counts those decode
tokens against the token budget, and spends the remainder on
the next chunk of the waiting prompt. When the decode batch
alone fills the budget, no prefill progress happens that step,
and the plan counts those starved steps rather than hiding
them, because a budget below the decode batch size is exactly
the configuration error worth catching before rollout.
`unchunked` decodes every running sequence and prefills one
whole waiting prompt beside them with no budget at all: time
to first token as good as it gets, inter-token gap as bad as
it gets. That is the honest baseline, a hybrid batch without
a cap, not a strawman that idles the decoders. Plans report
per-request time to first token, largest and mean inter-token
gap, completion time, and chunk count, plus batch makespan,
throughput, idle time, starved steps, and the longest single
step, with JSON via `to_dict()`.

`LatencyContract` states caller bounds on time to first
token, inter-token gap, and throughput, and names every
request that broke a bound with the measured value beside it.
A contract with no bounds is rejected, because a gate that
cannot fail is decoration, and the report counts how many
requests actually carried a gap, so a pass over single-token
replies is visible as a pass over zero samples.
`choose_token_budget` plans candidate budgets, keeps the ones
whose plan passes the contract, and picks the fastest
makespan among them, preferring the smaller budget on ties
because it leaves more headroom against a longer prompt than
the plan assumed. When no candidate passes it returns no
budget at all with every candidate scored, so no budget meets
this contract is a first-class answer instead of the least
bad violation shipped quietly. In the example above 512 is
the only candidate that passes: smaller budgets break time
to first token, larger ones break the gap.

The limits are plain. Costs are linear and caller measured;
attention cost grows with context length, prefix cache hits
shorten effective prompts, and speculative decoding changes
tokens per step, none of which is modelled here. Arrivals are
a fixed list, so sustained overload is out of scope: if work
arrives faster than it drains, every policy here eventually
misses every bound. Read the numbers as a comparison between
budgets under one stated model and as a deployment gate, not
as a latency prediction.

## KV cache preemption recovery contracts

Admission planning decides how many sequences fit. It cannot
decide what happens when the running set outgrows the cache
anyway, because contexts grow one token per decode step and a
batch that fit at admission can stop fitting mid-generation.
Servers answer by preempting a sequence: evict its key-value
state, let the rest keep decoding, and bring it back later.
Bringing it back is where the bill arrives. Recompute throws
the state away and rebuilds it by running prefill over the
whole context again. Swap copies the state to host memory on
eviction and copies it back on resume. Both costs grow with
context length, at different rates, and swap carries a fixed
transfer cost, so which one is cheaper flips at a break-even
context length. `PreemptionPlanner` prices that trade before
deployment. It is arithmetic, not serving: no model, no GPU,
and no network, and the rates are required caller inputs with
no defaults, because a guessed bandwidth is how a recovery
stall ships dressed as a policy.

```python
from agent_loop_runtime import (
    PreemptionPlanner, RecoveryContract, RecoveryCostModel,
    RunningSequence,
)

model = RecoveryCostModel(
    recompute_seconds_per_token=20e-6,
    swap_bandwidth_bytes_per_second=16e9,
    kv_bytes_per_token=64 * 1024,
    swap_fixed_seconds=0.05)
planner = PreemptionPlanner(
    model, capacity_tokens=2800, decode_seconds_per_step=0.0005)
requests = [RunningSequence("low", 0.0, 800, 1800, priority=0)]
requests += [
    RunningSequence(f"hi-{i}", 0.12 * i, 1450, 310, priority=1)
    for i in range(10)]
print(round(model.break_even_context_tokens()))   # 4234
plan = planner.plan(requests, policy="cheapest")
print(plan.total_preemptions, round(plan.makespan_seconds, 3))
# 10 2.434
guarded = planner.plan(requests, policy="cheapest",
                       thrash_guard_after=2)
print(guarded.total_preemptions,
      round(guarded.makespan_seconds, 3))          # 2 2.289
contract = RecoveryContract(max_preemptions_per_sequence=2)
print(contract.check(plan).passed,
      contract.check(guarded).passed)              # False True
```

Every running sequence decodes one token per step at a flat
caller step cost, measured at the batch being planned. When a
step pushes total context past capacity, victims are chosen
lowest priority first, then latest arrival, then largest
context, and preempted until the running set fits. A
preempted sequence keeps its generated tokens; only its
key-value state is gone. Recovery is charged on resume as one
serial stall, swap charging both directions lumped at resume,
because that is how a recompute or a copy-back presents to
the streams behind it. Initial prefill is not charged:
admission cost belongs to prefill scheduling, and this prices
what preemption adds on top. A sequence whose final context
exceeds capacity is rejected up front, since no recovery
policy can ever finish it. Plans report per-sequence
completion, preemptions, and recovery modes, plus makespan
against an uncapacitated baseline run of the same workload,
so slowdown is measured rather than asserted, with JSON via
`to_dict()`.

Three policies share the simulation. `recompute` and `swap`
pay one mode for every victim. `cheapest` prices both modes
at each victim's context when evicted and pays the lower, so
a short victim recomputes while a long one swaps in the same
plan. `break_even_context_tokens` solves the two linear costs
for the length where the cheaper mode flips and returns
`None` when one mode wins at every length, so swap never pays
on this link is a stated answer rather than a huge number.

The second failure is thrash. A resumed sequence that only
just fits is the first candidate for the next preemption, so
it pays recovery, decodes a few tokens, and is evicted again.
The anti-thrash guard is a resume rule: after
`thrash_guard_after` preemptions, a sequence only resumes
when the cache has room for its full final context, prompt
plus every output token still to come, so it cannot be
evicted for growth it was always going to do. In the example
above the unguarded plan preempts 10 times and the guarded
plan 2, and the guard also finishes sooner, because the
recovery stalls it prevents cost more than the waiting it
imposes. That is not guaranteed; the eval below has a family
where the guard trades a slightly longer makespan for far
fewer preemptions, which is the honest shape of the trade.

`RecoveryContract` states caller bounds on preemptions per
sequence, total recovery seconds, and makespan slowdown
against baseline, and names every sequence that broke a
bound. A contract with no bounds is rejected, because a gate
that cannot fail is decoration. `choose_policy` plans
candidate policies, keeps those passing the contract when one
is given, and picks the fastest makespan, preferring the
earlier candidate on ties. When none pass it returns no
policy at all, with every candidate scored.

The limits are plain. Costs are linear and caller measured;
attention cost grows with context length, prefix cache hits
shorten a recompute, and real transfers can overlap decode,
none of which is modelled here. Victim choice is one stated
rule, not a claim about any particular server, and arrivals
are a fixed list rather than a queue under sustained load.
Read the numbers as a comparison between recovery policies
under one stated model and as a deployment gate, not as a
latency prediction.

## LoRA adapter swap contracts

A base model can serve many LoRA adapters, but only the
adapters resident in device memory are free to use. A request
that names a non-resident adapter pays a load stall before it
can decode, and loading one adapter into a full cache evicts
another, so the next request for the evicted adapter pays
again. Which failure a given resident capacity and eviction
policy produces, a rare stall, a steady tax, or a thrash cycle
where every request loads, is usually discovered under load.
`AdapterSwapPlanner` prices it before deployment. It is
arithmetic, not serving: no model, no GPU, and no network.
Load cost is a fixed term plus adapter size at a required
caller bandwidth, service time is a caller input per request,
and requests run on one serial server in arrival order, so a
load stall delays every request queued behind it. That serial
queue is the point: a swap policy that looks cheap per request
can be expensive per queue.

```python
from agent_loop_runtime import (
    Adapter, AdapterRequest, AdapterSwapContract,
    AdapterSwapPlanner,
)

names = ["a", "b", "c", "d", "e"]
planner = AdapterSwapPlanner(
    [Adapter(name, 100.0) for name in names],
    capacity_mb=400.0,
    load_bandwidth_mb_per_second=2000.0,
    load_fixed_seconds=0.01,
    pinned=("a", "b", "c", "d"))
rotation = [
    AdapterRequest(f"req-{i}", 0.04 * i, names[i % 5], 0.02)
    for i in range(60)]
contract = AdapterSwapContract(
    max_load_fraction=0.35, max_mean_latency_slowdown=3.0)
for policy in ("lru", "lfu", "admission", "pinned"):
    plan = planner.plan(rotation, policy=policy)
    print(policy, round(plan.load_fraction, 3),
          round(plan.mean_latency_seconds, 3),
          contract.check(plan).passed)
# lru 1.0 1.26 False
# lfu 1.0 1.26 False
# admission 1.0 1.26 False
# pinned 0.2 0.043 True
print(planner.choose_policy(rotation, contract=contract).policy)
# pinned
```

Four policies share one simulation. `lru` evicts the least
recently used resident adapter. `lfu` evicts the least
frequently used, ties broken by least recent use.
`admission` is LRU behind a second-touch admission filter: an
adapter is only retained after its second request, so one-hit
adapters load transiently and never evict a resident, at the
price of the second request also paying a load. `pinned`
preloads a caller-named set before the window, that load is
not charged, and never evicts it; other adapters share the
remaining capacity under LRU, and when the pins fill the
cache every other adapter loads transiently on every request,
which is how a wrong pin set shows up. An adapter larger than
the whole capacity can never be retained under any policy; it
loads transiently on every request and the plan says so per
request instead of pretending it fits. Plans report
per-request outcome (`hit`, `load`, or `bypass`), load
seconds, and latency, plus totals against an all-resident
baseline run of the same workload, so mean latency slowdown
is measured rather than asserted, with JSON via `to_dict()`.

`AdapterSwapContract` states caller bounds on load fraction,
total load seconds, and mean latency slowdown against
baseline, and names every bound that broke. A contract with
no bounds is rejected, because a gate that cannot fail is
decoration, and a slowdown bound below 1 is rejected because
no policy beats the all-resident baseline. `choose_policy`
plans candidate policies, keeps those passing the contract
when one is given, and picks the lowest mean latency,
preferring the earlier candidate on ties. When none pass it
returns no policy at all, with every candidate scored.

The limits are plain. One serial server is a stated model,
not a claim about a batched serving stack: continuous
batching overlaps some load stalls with decode, and adapter
loads can overlap each other. Adapter size is the only load
driver, so per-adapter kernel setup differences are the
caller's fixed term to measure. Arrivals are a fixed list
rather than a queue under sustained load. Read the numbers as
a comparison between residency policies under one stated
model and as a deployment gate, not as a latency prediction.

## Prefix KV cache reuse safety contracts

Prefix cache planning prices how much reuse an ordering gets.
It does not ask whether a given reuse was allowed. In a shared
serving cache that question has three sharp edges: a private
segment cached under a slot name another tenant also uses can
be served across the tenant boundary, a segment whose content
was revised can keep serving the old key-value state under the
same slot name, and a block kept past its stated lifetime can
be reused long after the caller meant it to expire. Each one
looks like a cache hit in a hit-rate dashboard.
`PrefixReusePlanner` audits reuse identity policies against
those faults before deployment. It is accounting, not serving:
no model, no GPU, and no network. Each request is ordered
segments with a slot key, a token count, a scope (`public`
segments may cross tenants, `private` segments may not), and
a content version that changes when the content changes.

```python
from agent_loop_runtime import (
    PrefixReuseContract, PrefixReusePlanner,
    ReuseRequest, ReuseSegment,
)

planner = PrefixReusePlanner(
    capacity_blocks=512, block_tokens=16, ttl_seconds=3600.0)
requests = [
    ReuseRequest(
        f"req-{i}", f"tenant-{i % 8}", float(i),
        (ReuseSegment("system", 512),
         ReuseSegment("account", 256, "private")))
    for i in range(120)]
contract = PrefixReuseContract(
    max_fault_blocks=0, min_reuse_rate=0.40)
for policy in ("naive", "tenant", "versioned", "guarded"):
    plan = planner.plan(requests, policy=policy)
    print(policy, round(plan.reuse_rate, 3), plan.fault_blocks,
          contract.check(plan).passed)
# naive 0.992 1680 False
# tenant 0.933 0 True
# versioned 0.972 0 True
# guarded 0.972 0 True
print(planner.choose_policy(requests, contract=contract).policy)
# versioned
```

Four policies share one simulation. `naive` identifies a block
by slot key and block index only, and gets the most reuse plus
every fault in the workload. `tenant` adds the tenant, so
private segments stop crossing tenants, but a version bump
still serves stale state and public segments stop being
shared. `versioned` adds the content version, scopes private
segments to their tenant, and lets public segments share, so
stale and cross-tenant reuse are gone while expired reuse is
unchecked. `guarded` adds the caller time-to-live: an older
block is a miss, is removed, and is counted as an expiration,
so request gaps wider than the lifetime cost all reuse and
the plan says so. Reuse is block aligned and segment aligned,
a segment tail that does not fill a block always computes,
and the first block that cannot be reused ends reuse for the
request. Eviction is least recently used over blocks and is
attributed to the tenant that wrote the evicted block, next to
the reuse each tenant actually got, so a tenant flooding the
cache is visible in the accounting. Block age runs from the
write; reuse does not refresh it. A reused block can carry
several fault kinds at once, and the counters split them.

`PrefixReuseContract` states caller bounds on fault blocks,
reuse rate, and evictions per requested block, and names every
bound that broke. A contract with no bounds is rejected,
because a gate that cannot fail is decoration. `choose_policy`
plans candidate policies, keeps those passing the contract
when one is given, and picks the highest reuse rate, breaking
ties toward fewer evictions and then the earlier candidate.
When none pass it returns no policy at all, with every
candidate scored.

The limits are plain. Slot keys and versions are caller
labels, not content hashes, so the audit is only as honest as
the labels: content changed without a version bump is
invisible here exactly as it is in a real cache keyed the same
way. Segment-aligned blocks undercount reuse a tokenizer-level
cache would find across segment boundaries. Arrivals are a
fixed list, eviction is one stated policy, and nothing models
copy-on-write sharing, reference counts, or a block being
pinned by a running sequence. Read the numbers as a comparison
between identity policies under one stated model and as a
deployment gate, not as a hit-rate prediction.

## Continuous batching admission fairness contracts

Capacity planning says how many sequences fit. It does not say
which waiting sequence gets the next free slot, and that choice
is where starvation hides. Shortest-first admission keeps mean
latency low while one long request is passed by every short
request that arrives after it. Strict priority admission does
the same to a low tier under a steady stream of higher tiers.
Both look healthy in a throughput dashboard, because the batch
stays full either way. `BatchFairnessPlanner` audits admission
policies against that failure before deployment. It is
accounting, not serving: no model, no GPU, and no network.
Each request has an arrival step, an output length in tokens,
a tenant, and a priority tier where higher is more urgent. The
model is a fixed number of sequence slots, one token per
running sequence per step, and admission whenever a slot is
free, in the order the policy picks.

```python
from agent_loop_runtime import (
    BatchFairnessContract, BatchFairnessPlanner, BatchRequest)
planner = BatchFairnessPlanner(
    max_running=4, aging_interval_steps=25.0)
requests = [
    BatchRequest(f"fill-{i}", "tenant-a", 0, 20, 2)
    for i in range(4)]
requests.append(BatchRequest("victim", "tenant-b", 1, 40, 0))
requests.extend(
    BatchRequest(f"high-{i}", "tenant-a", 5 * (i + 1), 20, 2)
    for i in range(80))
contract = BatchFairnessContract(
    max_wait_steps=120, max_overtakes=40,
    min_jain_index=0.70, max_mean_slowdown=5.0)
for policy in ("fcfs", "shortest", "priority", "aging"):
    plan = planner.plan(requests, policy=policy)
    print(policy, plan.max_wait_steps, plan.max_overtakes,
          round(plan.mean_slowdown, 3),
          contract.check(plan).passed)
# fcfs 25 0 1.817 True
# shortest 419 80 1.476 False
# priority 419 80 1.476 False
# aging 59 8 1.782 True
print(planner.choose_policy(requests, contract=contract).policy)
# aging
print(planner.promotion_bound_steps(requests))
# 50.0
```

Four policies share one simulation. `fcfs` admits in arrival
order, nobody is overtaken, and a long request admitted early
holds its slot while short requests queue behind the full
batch, so mean slowdown is where it pays. `shortest` admits
the fewest output tokens first, mean slowdown drops, and a
long request under a steady stream of short ones waits until
the stream ends, with the overtake count naming the
starvation directly. `priority` admits the highest tier
first, and a low tier under a sustained higher tier stream
waits the same way, charged to the tier that paid it in the
per-priority wait table. `aging` adds one effective priority
point per `aging_interval_steps` spent waiting. A request
that has waited longer than the tier gap times the interval
outranks any request that arrives after that point, so fresh
arrivals stop passing it; `promotion_bound_steps` states that
bound for the workload, and only requests already waiting or
running can still be ahead after it. The honest cost is that
a stale low tier request can be admitted ahead of a fresh
urgent one, and the per-priority wait table shows that too.
Fairness across tenants is the Jain index over per-tenant
mean slowdown, time in system divided by output tokens. The
index measures equality of slowdown, not its level, so
tenants can be equally badly served and score near 1.0, which
is why the contract also bounds wait and overtakes directly.

`BatchFairnessContract` states caller bounds on maximum wait,
maximum overtakes, minimum Jain index, and mean slowdown, and
names every bound that broke. A contract with no bounds is
rejected, because a gate that cannot fail is decoration.
`choose_policy` plans candidate policies, keeps those passing
the contract when one is given, and picks the lowest mean
slowdown, breaking ties toward lower maximum wait and then
the earlier candidate. When none pass it returns no policy at
all, with every candidate scored.

The limits are plain. Slots are the only resource: key-value
memory, prompt length, and prefill cost are not modelled, so
a plan can be fair in slots and still infeasible in memory.
Decode cost is flat, one token per sequence per step whatever
the batch size, so step counts compare admission orders, not
wall clock latency. Output length is known up front where a
real scheduler estimates it, and shortest-first with bad
estimates starves whoever the estimator keeps calling long.
No policy here enforces a per-tenant quota; when one tenant
floods the queue, the contract refusing every candidate is
the correct answer, not a tuning problem. Read the numbers as
a comparison between admission policies under one stated
model and as a deployment gate, not as a latency prediction.

## Prefill and decode disaggregation KV transfer contracts

Splitting prefill and decode onto different workers trades a
compute problem for a data movement problem. The key-value
state built during prefill has to cross an interconnect
before decode can start, and that link is shared. A bulk
request with a long prompt moves a large block of state, and
every interactive request whose state is ready behind it
waits for the whole block, because a transfer in flight is
not preempted. Time to first token then fails on the link,
while both worker pools look healthy in their own
dashboards: prefill finished on time and decode was idle,
waiting. `KVTransferPlanner` audits transfer scheduling
policies against that failure before deployment. It is
accounting, not serving: no model, no GPU, and no network.
The caller states a prefill rate, key-value bytes per prompt
token, and a link bandwidth. Prefill runs first come first
served on one prefill engine, each prefill releases one
transfer onto one shared serial link, and decode starts
when both prefill and transfer are done.

```python
from agent_loop_runtime import (
    KVTransferContract, KVTransferPlanner, TransferRequest)
planner = KVTransferPlanner(
    prefill_tokens_per_second=100_000,
    link_bytes_per_second=1_000_000_000,
    bytes_per_token=100_000,
    transfer_fixed_seconds=0.001,
    recompute_tokens_per_second=20_000,
    recompute_fixed_seconds=0.05)
requests = [
    TransferRequest(f"bulk-{i}", "tenant-bulk", 0.0, 8000, 10.0)
    for i in range(6)]
requests.extend(
    TransferRequest(f"interactive-{i}", "tenant-interactive",
                    0.2 + 0.5 * i, 500, 1.0)
    for i in range(12))
contract = KVTransferContract(
    max_mean_ttft_seconds=2.0, max_deadline_miss_fraction=0.01)
for policy in ("fcfs", "smallest", "deadline", "fair_share"):
    plan = planner.plan(requests, policy=policy)
    print(policy, round(plan.mean_ttft_seconds, 3),
          round(plan.deadline_miss_fraction, 3),
          round(plan.mean_ttft_by_tenant["tenant-interactive"], 3),
          contract.check(plan).passed)
# fcfs 2.487 0.5 2.289 False
# smallest 1.321 0.0 0.42 True
# deadline 1.321 0.0 0.42 True
# fair_share 1.321 0.0 0.42 True
print(planner.choose_policy(requests, contract=contract).policy)
# smallest
print(planner.break_even_prompt_tokens())
# 980.0
```

Four policies share one simulation. `fcfs` moves state in
the order transfers become ready; nobody is overtaken, and
one bulk transfer at the head of the queue delays every
interactive transfer behind it. `smallest` moves the fewest
key-value bytes first; mean time to first token drops, and a
large transfer under a steady stream of small ones waits
until the stream ends, deadline or not. `deadline` moves
the earliest stated time to first token deadline first, with
unbudgeted requests last; it protects the requests that
named a budget and charges the wait to the ones that did
not, or named a loose one. `fair_share` moves state for the
tenant that has moved the fewest bytes so far; one tenant
flooding the link with bulk prompts cannot hold it, and the
honest cost is that a tenant sending many tiny requests
keeps a low byte count and can stay ahead of another tenant
large urgent transfer. Plans report per-request prefill,
transfer wait, and time to first token, plus mean, p95, and
maximum time to first token, deadline miss fraction over
budgeted requests, slowdown against the same request alone
on an empty system, link busy time and utilisation, and
mean time to first token and miss fraction by tenant, so the
tenant that paid for the queue is named.

Layerwise overlap is a caller fraction: with
`overlap_fraction` set, a transfer becomes ready that
fraction of the way through prefill instead of at the end,
as when early layers move while later layers still compute.
Overlap hides transfer time behind prefill only when the
link is free; under a queued link it just joins the queue
earlier. `break_even_prompt_tokens` prices the alternative
to moving state at all, recomputing the prompt on the
decode worker at a caller rate, and returns `None` when one
mode is cheaper at every positive length, so transfer never
pays on this link is a stated answer rather than a tuning
problem. `link_load_ratio` states offered transfer work
over a window; above 1 the queue grows without bound in
that window and no ordering policy fixes it.

`KVTransferContract` states caller bounds on mean and p95
time to first token, deadline miss fraction, and mean
slowdown, and names every bound that broke. A contract with
no bounds is rejected, because a gate that cannot fail is
decoration. `choose_policy` plans candidate policies, keeps
those passing the contract when one is given, and picks the
lowest mean time to first token, breaking ties toward lower
p95 and then the earlier candidate. When none pass it
returns no policy at all, with every candidate scored.

The limits are plain. One prefill engine and one link, both
serial and nonpreemptive; real deployments shard both, and
sharding changes who waits, though not the total bytes. The
link is work conserving: it never idles waiting for a
future small or urgent transfer, so a policy only orders
transfers that are already ready. Bytes per token and both
rates are caller constants; attention cost growth,
compression, sparsity, and prefix reuse shortening the
state are not modelled. Decode capacity is not modelled,
so a plan can meet its time to first token contract and
still have nowhere to decode. Deadlines are caller labels,
and a request that understates its budget buys priority
under `deadline`; nothing here audits the honesty of the
label. Read the numbers as a comparison between transfer
policies under one stated model and as a deployment gate,
not as a latency prediction.

## Paged attention block table copy-on-write fork contracts

Paged key-value cache allocation stores a sequence as a
block table: a list of fixed size physical blocks, shared
between sequences when one sequence forks from another, as
in beam search, parallel sampling, and speculative
branches. Sharing is where the savings are, and also where
a quiet correctness bug lives. If a fork shares the parent
tail block and both sequences then append different tokens
into that same block, the second writer overwrites the
first writer tokens. Neither sequence errors. Each one
simply reads back a history that is partly the other
sequence history, and generation continues from corrupted
state. The standard guard is reference counting plus
copy-on-write: a shared block is copied before the first
write into it, and a block returns to the free pool only
when its last reference goes away. `PagedBlockManager`
makes that contract executable and auditable before
deployment. It is accounting, not serving: no model, no
GPU, and no kernel. Physical blocks hold caller token ids
so corruption is observable as a read-back mismatch
instead of a claim.

```python
from agent_loop_runtime import (
    BlockOperation, PagedBlockContract, PagedBlockPlanner)
planner = PagedBlockPlanner(total_blocks=1024, block_tokens=16)
operations = [BlockOperation(
    "create", "parent", tokens=tuple(range(1032)))]
for branch in range(8):
    operations.append(BlockOperation(
        "fork", f"branch-{branch}", source_id="parent"))
for branch in range(8):
    operations.append(BlockOperation(
        "append", f"branch-{branch}",
        tokens=tuple(100_000 + branch * 1_000 + i
                     for i in range(64))))
contract = PagedBlockContract(
    max_corrupted_sequences=0, max_leaked_blocks=0,
    max_tokens_copied=4096,
    max_allocation_failure_fraction=0.05)
for mode in ("copy_on_write", "eager_copy", "shared_mutable"):
    plan = planner.plan(operations, mode=mode)
    print(mode, plan.corrupted_sequences, plan.tokens_copied,
          plan.peak_used_blocks, contract.check(plan).passed)
# copy_on_write 0 64 105 True
# eager_copy 0 8256 617 False
# shared_mutable 7 0 97 False
print(planner.choose_mode(operations, contract=contract).mode)
# copy_on_write
```

Three fork modes share one manager. `copy_on_write`
shares every block at fork, increments reference counts,
and copies only a shared partial tail block before
appending into it, so one append copies at most one block
minus one token whatever the prefix length; a fork whose
tail block is already full copies nothing, because the
next token lands in a fresh block. `eager_copy` copies
every block at fork, safe under any later write pattern
and paying the full prefix copy for every branch,
including branches that never write. `shared_mutable`
shares blocks and writes in place. It is the unsafe
baseline, kept so the eval can show the corruption a
missing copy-on-write guard produces, and so a workload
where it happens not to corrupt is visible as luck rather
than proof. Allocation is atomic: a create, fork, or
append that cannot get every block it needs raises
`BlockAllocationError` and leaves sequence contents, block
tables, and reference counts exactly as they were, with
only the failed allocation counter moving. Freed blocks
return to the pool only at reference count zero, reuse is
lowest free block id first so it is deterministic, and
`audit` re-derives every reference count from the live
block tables and names any mismatch, any block both free
and referenced, and any block referenced twice by one
sequence.

`PagedBlockPlanner` replays a caller operation list under
each mode, tracking the expected logical tokens of every
live sequence independently of the manager. After each
operation it reads every live sequence back and counts
corrupted sequences and corruption events, so a sequence
corrupted and then freed is still counted, and a step
whose sequence never became live because its create or
fork failed on allocation counts as lost work. Plans
report copies and tokens copied, peak and final block
use, shared blocks, allocation failures and their
fraction, leaked blocks, audit violations, and mean
logical tail waste. `PagedBlockContract` bounds corrupted
sequences, leaked blocks, tokens copied, allocation
failure fraction, and peak block fraction, and names
every bound that broke; a contract with no bounds is
rejected, because a gate that cannot fail is decoration.
`choose_mode` keeps modes passing the contract and picks
the fewest tokens copied, then the lowest peak block use,
then the earlier candidate, returning no mode at all when
none pass. A contract that does not bound corruption can
pick `shared_mutable` on copy cost alone, which is why the
eval contract bounds corruption at zero.

The limits are plain. One block pool, one block size,
append only sequences: truncation, sliding window
eviction, and block swapping to host memory are not
modelled. Token ids stand in for key-value state, so copy
cost is counted in tokens copied, not bytes, bandwidth, or
kernel time, and a real copy moves every layer and head.
Reference counts are exact integers updated in one thread,
so races between a finishing sequence and a fork on
another worker are not modelled. Prefix sharing is by fork
only; two unrelated sequences with the same prompt do not
share blocks here. Read the numbers as a comparison
between fork modes under one stated model and as a
deployment gate, not as a serving measurement.

## Prefix-aware request routing contracts

When several replicas serve the same model, each one
holds its own prefix key-value cache, and a request is
cheaper on a replica that already caches its prompt
prefix: those tokens skip prefill. Routing is where that
saving is won or lost. Send every request to the cache
holder and a hot shared prefix, one system prompt behind
most of the traffic, pins the load to one replica while
the rest idle, so queueing delay eats the prefill saving
and then some. Ignore the caches and spread the load
evenly, and every replica recomputes prefixes its
neighbours already hold. `PrefixRoutingPlanner` prices
that trade before deployment. It is accounting, not
serving: no model, no GPU, and no network. The caller
describes each replica (cache capacity in tokens, a
fixed token processing rate, prefixes already resident)
and a request stream in arrival order, each request
naming a prefix, its token length, and the new uncached
tokens behind it.

```python
from agent_loop_runtime import (
    PrefixRoutingContract, PrefixRoutingPlanner, Replica,
    RoutingRequest)
seeds = [[("hot", 2048)] + [(f"prefix-{j}", 1024) for j in range(3)],
         [(f"prefix-{j}", 1024) for j in range(3, 7)],
         [(f"prefix-{j}", 1024) for j in range(7, 11)],
         [(f"prefix-{j}", 1024) for j in range(11, 14)]]
planner = PrefixRoutingPlanner(
    [Replica(f"replica-{i}", 8192, 20_000,
             initial_prefixes=tuple(seeds[i])) for i in range(4)],
    bounded_affinity_slack_tokens=1024)
requests = []
cold = 0
for index in range(300):
    if index % 10 < 7:
        prefix_id, prefix_tokens = "hot", 2048
    else:
        prefix_id, prefix_tokens = f"prefix-{cold % 14}", 1024
        cold += 1
    requests.append(RoutingRequest(
        f"request-{index}", index * 0.004, prefix_id,
        prefix_tokens, 256))
contract = PrefixRoutingContract(
    min_hit_token_fraction=0.80, max_p95_latency_seconds=0.25,
    max_replica_share=0.50, max_stale_route_fraction=0.05)
for policy in ("round_robin", "least_loaded", "cache_affinity",
               "bounded_affinity"):
    plan = planner.plan(requests, policy=policy)
    print(policy, round(plan.hit_token_fraction, 3),
          plan.prefill_tokens_computed,
          round(plan.p95_latency_seconds, 3),
          round(plan.max_replica_share, 3),
          contract.check(plan).passed)
# round_robin 0.824 168960 1.187 0.25 False
# least_loaded 0.875 142336 0.553 0.297 False
# cache_affinity 1.0 76800 1.641 0.77 False
# bounded_affinity 0.975 90112 0.108 0.307 True
print(planner.choose_policy(requests, contract=contract).policy)
# bounded_affinity
```

Four policies replay the same stream. `round_robin`
cycles replicas ignoring cache and load. `least_loaded`
picks the smallest queued backlog in tokens, ties
breaking toward the replica that has served fewest
requests so an idle system spreads instead of pinning to
the first replica. `cache_affinity` picks the replica
believed to cache the longest match for the prefix,
breaking ties toward the smallest backlog, and falls
back to least loaded when no replica holds it.
`bounded_affinity` is cache affinity with a leash: it
routes to a believed holder only when that holder
backlog is within a caller slack in queued tokens of
the least loaded replica, choosing the longest match
among holders inside the bound, and otherwise takes the
least loaded replica and accepts the recompute, which
also plants the prefix on a second replica. In the
example above pure affinity keeps a perfect hit rate
and fails anyway: p95 latency 1.641 seconds at a 0.77
replica share, because seven requests in ten queue
behind one replica. Bounded affinity gives up 0.025 of
hit fraction planting the hot prefix elsewhere and
brings p95 to 0.108 seconds.

On the chosen replica, cached prefix tokens skip
prefill; a partial match skips only the cached length.
On a miss the full prefix is inserted, evicting least
recently used prefixes until it fits, and a prefix
larger than the whole cache is never admitted and
evicts nothing. Work tokens are recomputed prefix
tokens plus new tokens, processed first come first
served at the replica rate, so latency is queue wait
plus service. The router view can lag the caches: with
`router_view_refresh_requests` above 1 the router
believes a snapshot taken before every Nth request, and
insertions and evictions inside the window are
invisible in both directions. A request an affinity
policy routes to a believed holder whose actual cached
length is shorter than believed is a stale route: it
pays the recompute the router thought it was avoiding.
Plans report hit token fraction, prefill tokens
computed, stale routes, mean and p95 latency (nearest
rank), largest replica share, a Jain fairness index
over replica busy tokens, SLO violations when a bound
is supplied, and evictions, with JSON via `to_dict()`.
`PrefixRoutingContract` bounds hit fraction from below
and p95 latency, replica share, and stale route
fraction from above, names every bound that broke, and
rejects an empty contract, because a gate that cannot
fail is decoration. `choose_policy` keeps policies
passing the contract and picks the fewest prefill
tokens, then the lowest p95, then the earlier
candidate, returning no policy when none pass. A
contract that bounds only hit fraction can pick pure
cache affinity under a hot prefix and ship the queue
with it, which is why the eval contract bounds share
and p95 too.

The limits are plain. One prefix per request matched by
caller id, so partial overlap between different
prefixes earns no credit. Service is one fixed token
rate per replica with a first come first served queue:
batching, chunked prefill, decode, and attention cost
growing with context are not modelled, and the rate is
a caller input to measure. Backlog is queued tokens, so
replicas with different rates are compared in tokens,
not seconds. The stale view is a periodic snapshot,
where real advertisement lag is time based and per
replica. Insertion happens even when the request queues
behind a long backlog, and eviction is strict least
recently used over whole prefixes. Read the numbers as
a comparison between routing policies under one stated
model and as a deployment gate, not as a latency
prediction.

## Grammar constrained decoding contracts

Structured output fails three ways, and only two are fixed
by the usual token mask. A model can emit a token the
grammar forbids at this position, it can end the output
early from a state that is not accepting, and it can walk
one locally legal token at a time into a corner it cannot
finish from: opening one more nested array, or adding one
more element, when the tokens left in the output budget no
longer cover the closing tokens the grammar now requires.
Masking fixes the first two by construction and does
nothing for the third, because every token on the way into
the corner was legal. `GrammarDecodingPlanner` prices that
trade before deployment. It is accounting, not serving: no
model, no GPU, and no network. The caller supplies a
deterministic automaton over whole tokens, an end of
sequence token, and requests carrying per step candidate
tokens with caller scores and an output budget that
includes end of sequence.

```python
from agent_loop_runtime import (DecodingRequest, Grammar,
    GrammarDecodingContract, GrammarDecodingPlanner)
grammar = Grammar("start", ("done",), (("start", "a", "mid"),
    ("mid", "b", "mid"), ("mid", "c", "done")))
planner = GrammarDecodingPlanner(grammar)
vocab = ("a", "b", "c", "<eos>")
def step(preferred):
    return tuple((t, 0.0 if t == preferred else -1.0)
                 for t in vocab)
requests = [DecodingRequest(f"request-{i}",
    tuple(step(t) for t in ("a",) + ("b",) * 10
          + ("c", "<eos>")), max_tokens=6) for i in range(30)]
contract = GrammarDecodingContract(min_valid_fraction=0.95,
    max_dead_end_requests=0,
    max_mean_score_loss_per_token=0.60)
for policy in ("unconstrained", "masked", "viable"):
    plan = planner.plan(requests, policy=policy)
    print(policy, round(plan.valid_fraction, 3),
          plan.dead_end_requests,
          round(plan.mean_tokens_emitted, 1),
          round(plan.mean_score_loss_per_token, 3),
          contract.check(plan).passed)
# unconstrained 0.0 30 5.0 0.0 False
# masked 0.0 30 5.0 0.0 False
# viable 1.0 0 6.0 0.333 True
print(planner.choose_policy(requests, contract=contract).policy)
# viable
```

Three policies replay the same requests with greedy
choice. `unconstrained` picks the highest scored candidate
at every step. `masked` first removes candidates with no
transition from the current state, and removes end of
sequence unless the state is accepting, so it never emits
an invalid token or stops early, and can still enter a
dead end or stall when no offered candidate is legal.
`viable` is masking with a budget aware lookahead: a
candidate survives only when the state it leads to can
still reach acceptance and emit end of sequence inside the
tokens remaining after this step, using exact shortest
distances to acceptance from a reverse breadth first
search over the automaton. When the budget tightens to
exactly the shortest completion, only tokens on a shortest
path survive, so the policy is forced to close what it
opened. In the example above the model prefers the loop
token `b` forever inside a 6 token budget: masked decoding
follows legal tokens into a dead end on all 30 requests,
while viability prunes the loop in time and completes all
30 at a mean score loss of 0.333 per token.

Every request ends in one recorded outcome:
`completed_valid`, `invalid_token`, `premature_eos`,
`dead_end` (a legal token after which the shortest
completion no longer fits, with the remaining tokens a
real server would have wasted), `no_allowed_candidate`
(masking or pruning removed every offered candidate, which
is how a missing closing token shows up),
`truncated_max_tokens`, or `stream_exhausted`. Plans
report valid fraction, each failure count, mean tokens
emitted, score loss per emitted token against the top
candidate, mean allowed vocabulary fraction, forced steps
where one offered candidate survived, and doomed remaining
tokens, with JSON via `to_dict()`.
`GrammarDecodingContract` bounds valid fraction from below
and invalid tokens, dead ends, stalled requests, and mean
score loss from above, names every bound that broke, and
rejects an empty contract, because a gate that cannot fail
is decoration. `choose_policy` keeps policies passing the
contract and picks the highest valid fraction, then the
lowest score loss, then the earlier candidate, returning
no policy when none pass.

The limits are plain. The grammar is a deterministic
automaton over whole caller tokens, so nesting depth is
whatever the caller unrolls into states and tokenizer
splits below the grammar symbol are not modelled.
Candidate scores are a fixed per step table that does not
react to earlier picks, choice is greedy only, and score
loss is in caller score units, not a quality measurement.
Viability is exact for the automaton and the budget, but
it assumes completion tokens will actually be offered in
later steps; when they are not, the request stalls instead
of completing. Mask cost is allowed vocabulary fraction,
not kernel time, and batching, mask caching, jump forward
decoding, and retry or repair after failure are not
modelled. Read the numbers as a comparison between
decoding policies under one stated model and as a
deployment gate, not as a serving measurement.

## KV cache quantization scale and rounding contracts

Quantizing a KV cache trades bytes for numeric error, and
the trade is decided less by the bit width than by where
the scales sit. Key outliers tend to live in fixed
channels: the same few channels run large for every token,
so one scale per token is set by the outlier channel and
every quiet channel in that token rounds on a grid sized
for the outlier. Value outliers tend to live in fixed
tokens: a few tokens run large across all channels, so one
scale per channel is set by the outlier token and every
quiet token rounds on a grid sized for it. A uniform
scheme picks one of those failures. `KVQuantPlanner`
prices the placement before deployment. It is accounting,
not serving: no model, no GPU, and no network. The caller
supplies key and value matrices for a block of tokens,
tokens by channels with the same shape for both, as in one
attention head, plus a bit width. Quantization is
symmetric, codes run from `-qmax` to `qmax` with
`qmax = 2 ** (bits - 1) - 1`, zero maps to code zero
exactly, each scale group gets `scale = clip_bound /
qmax`, and rounding is round half away from zero. All
arithmetic is exact rational arithmetic, floats converting
through their decimal spelling, so the error figures are
exact before they are rounded for display.

```python
import random
from agent_loop_runtime import (KV_QUANT_POLICIES,
    KVQuantContract, KVQuantPlanner, KVQuantRequest)
rng = random.Random("kv-quant-example")
def matrix():
    return [[round(rng.gauss(0.0, 1.0), 4)
             for _ in range(32)] for _ in range(64)]
requests = []
for index in range(4):
    keys, values = matrix(), matrix()
    for row in keys:
        row[3] = round(row[3] * 20.0, 4)
    for token in (5, 41):
        values[token] = [round(v * 20.0, 4)
                         for v in values[token]]
    requests.append(KVQuantRequest(f"block-{index}",
        tuple(map(tuple, keys)), tuple(map(tuple, values))))
planner = KVQuantPlanner(bits=4, group_size=8)
contract = KVQuantContract(max_mean_abs_error=0.15,
    max_clipped_fraction=0.0, max_bound_violations=0,
    min_compression_ratio=3.0)
for policy in KV_QUANT_POLICIES:
    plan = planner.plan(requests, policy=policy)
    print(policy, round(plan.mean_abs_error, 4),
          round(plan.key_mean_abs_error, 4),
          round(plan.value_mean_abs_error, 4),
          round(plan.compression_ratio, 3),
          contract.check(plan).passed)
# per_tensor 0.8291 0.8344 0.8238 3.992 False
# per_token 0.3053 0.4802 0.1305 3.556 False
# per_channel 0.3716 0.1535 0.5896 3.765 False
# k_channel_v_token 0.1420 0.1535 0.1305 3.657 True
# per_group 0.1184 0.1457 0.0912 2.667 False
print(planner.choose_policy(requests,
      contract=contract).policy)
# k_channel_v_token
```

Five policies replay the same blocks: `per_tensor` (one
scale for all keys, one for all values), `per_token`,
`per_channel`, `k_channel_v_token` (per channel scales
for keys, per token scales for values, the asymmetric
scheme several published KV quantizers use), and
`per_group` (one scale per group of channels inside each
token). In the example both outlier shapes are present at
once, and each uniform scheme inherits one failure:
per token key error is 0.4802 against 0.1535 for per
channel keys, per channel value error is 0.5896 against
0.1305 for per token values, and only the asymmetric
scheme passes. Per group scales win mean error outright
at 0.1184 and fail the contract anyway, because the
scales themselves cost storage: compression is 2.667
against 3.657 once scale bytes are paid for, which is
why error and compression have to be bounded together.

Two guarantees are checked, not assumed. Every unclipped
element satisfies `|error| <= scale / 2` exactly, and
plans count bound violations, zero by construction unless
the arithmetic is wrong. Clipping is accounted
separately: with `clip_ratio` below 1 the grid covers
only that fraction of each group peak, elements past the
clip bound clamp to the end code, and plans report the
clipped count, fraction, and largest clipped error, so a
finer grid for the bulk bought by sacrificing outliers
shows both sides. On constructed blocks with bulk inside
[-2, 2) and one element at 40, per tensor mean error at
4 bits falls from 0.9995 with no clipping to 0.0899 at a
clip ratio of 0.05, while 8 elements clip with a largest
clipped error of 38.0. Plans also report mean and maximum
error split by keys and values, root mean square error,
zero elements preserved, and stored bytes split into
codes and scales against a two byte per element baseline.
`KVQuantContract` bounds mean error, maximum error,
clipped fraction, and bound violations from above and
compression from below, names every broken bound, and
rejects an empty contract. `quantize_matrix` and
`verify_quantized` expose the same arithmetic for one
matrix: verification recomputes the scales and codes a
matrix should have produced and fails by name on a
tampered code, a scale copied from another block, an out
of range code, or undeclared clipping, and reads
`unknown` on an empty matrix or thin evidence rather
than passing by vacuity.

The limits are plain. Symmetric quantization only:
asymmetric zero points, nonuniform codebooks, rotation
transforms, and residual schemes are not modelled. Error
is numeric error in the stored keys and values, not
attention output error or task quality, because how key
error propagates through the softmax depends on queries
this module never sees. Scales are exact fractions here
and two bytes each in the storage accounting, where a
real engine stores them in half precision. Per channel
scales are computed over the whole block supplied, so the
streaming delay or running scale update a real deployment
needs is not priced. Read the numbers as a comparison
between scale placements under one stated model and as a
deployment gate, not as a serving measurement.

## Attention sink and sliding window KV eviction contracts

A long generation must eventually evict keys and values,
and each simple rule fails a different shape of attention.
Keep only the most recent tokens and the first tokens fall
out, which matters because many models park a large share
of attention mass on those first tokens, the attention
sinks, whether or not they carry content; evict them and
the softmax renormalises over what is left. Keep the sinks
plus a recent window and a middle token that later queries
keep returning to, a heavy hitter, falls out of the window
and is gone. Keep only heavy hitters and no position is
protected at all. `KVEvictionPlanner` prices the choice
before deployment. It is accounting, not serving: no
model, no GPU, and no network. The caller supplies
cumulative attention mass per token, in token order, plus
the KV bytes one token costs. Mass is a caller measurement
or a scenario input, never something the module invents.

Five policies replay the same requests under one token
budget: `full_cache`, `sliding_window`, `sink_window`
(the first `sink_tokens` plus the most recent tokens that
fill the budget), `heavy_hitter` (largest cumulative mass,
ties toward the more recent token), and
`sink_heavy_window` (sinks and the recent window
protected, heavy tokens filling the budget protection
leaves, so protection is paid for rather than added).
Plans report retained mass overall and for the worst
request, sink retention and recent retention as separate
fractions, because a policy can retain most of the mass
and still drop every sink, retained and saved bytes
against the full cache, and the largest run of
consecutive evicted tokens, the longest stretch of
history no later query can see at all.
`KVEvictionContract` bounds retained mass, worst request
retained mass, sink retention, and recent retention from
below and retained token fraction from above, names every
bound that broke, and rejects an empty contract.
`verify_eviction` recomputes the set a stated policy
should have kept and fails by name on duplicates, out of
range or unsorted positions, a set over budget, a dropped
sink, a dropped recent token, or any other selection
mismatch, and reads `unknown` on thin evidence or zero
total mass rather than passing by vacuity.

In the seeded eval below the failure shapes separate
cleanly. Sliding window retained 0.0272 of the mass when
mass sat on the sinks alone. Sink plus window retained
0.8934 with sink and local mass and collapsed to 0.1123
when heavy tokens were scattered through the middle.
Heavy hitter won mass in the sink only family at 0.8219
and failed the contract anyway, keeping 0.12 of the
recent window, while the hybrid passed at 0.8164.
Uniform mass passed no policy at all. The limits are
plain: retained mass is a proxy, not task quality or
perplexity, because mass records where past queries
looked and a token no past query needed can be the one a
future query needs. How mass was aggregated across
layers, heads, and steps is the caller's choice. Position
renumbering after eviction, streaming eviction without
future mass, recompute or offload cost for an evicted
token that is needed again, and per layer or per head
budgets are not modelled. Read the numbers as a comparison
between eviction rules under one stated mass shape and as
a deployment gate, not as a serving measurement.

## Tool call idempotency and replay guard contracts

A loop retries: a tool call times out after the downstream
system already applied it, a checkpoint resumes and replays
the last step, or the model reissues a call whose
observation never arrived. Loop detection counts repeats
after the fact; it cannot tell a safe retry from a second
charge. `IdempotencyLedger` is the guard consulted before
execution. The caller assigns each logical call a key, and
`begin` answers one of four ways: `execute` for a new key,
`replay` with the stored result for a completed key with
the same call fingerprint, `in_flight` while a first
attempt may still be applying its effect, and `conflict`
when a key is reused for a different call, because
replaying the first result would silently answer a
question nobody asked.

The fingerprint is exact, tool name plus arguments as
canonical JSON, hashed. Case, whitespace, and `"10"`
versus `10` all change it: for a side effect, a near-miss
must surface as a conflict, never replay. Only `10` and
`10.0` fingerprint alike, since checkpoint round trips
turn one into the other. Crash recovery is explicit: a
claim abandoned between `begin` and `complete` blocks
retries until its lease expires, then a retry takes over
with an incremented attempt count; with no lease it blocks
forever, the safe default when a duplicate effect is worse
than a stuck call. A retryable failure releases the claim
for a fresh attempt under the same key and fingerprint; a
non-retryable failure is stored and replayed like a
result. Time is caller supplied on every call, so replaying
a recorded run reproduces the same decisions, and ledger
state is plain JSON that rides inside a checkpoint, so a
resumed run keeps replay protection.
`verify_execution_log` audits a recorded log after the
fact and names duplicate executions, key reuse executed
under a different fingerprint, replays with no prior
execution, and replayed results that differ from the
executed result, reading `unknown` on thin evidence.

In the seeded eval below, no guard executed all 1000
retry storm attempts with 800 duplicates; key-only replay
fixed the storm and answered 200 of 400 key reuse attempts
with the wrong result; the ledger held duplicates and
wrong replays at zero in every family, turned key reuse
into 200 named conflicts, and executed all 400 distinct
near-miss calls, so the guard costs no false replays. The
limits are plain: exactly-once holds only inside the
retention window, since a retry after TTL expiry or
eviction executes again, and the ledger is the client half
of the contract. If the handler applies its effect and
the process dies before `complete`, a lease takeover
executes a second time; closing that hole needs the
downstream system to accept the same idempotency key. One
ledger instance is one process; shared workers need shared
storage with atomic claim semantics.

## Mixture of experts routing and capacity contracts

A sparse mixture of experts layer promises the capacity
of many feed forward networks at the compute cost of a
few: each token goes to its top `k` experts and the rest
sit idle for that token. The promise breaks at the
router. If most tokens prefer the same expert, that
expert sets the step time while the others wait, and the
usual fix, a per expert capacity cap, converts the
straggler into dropped tokens that pass through the
residual stream with no expert computation at all,
silently, unless somebody counts them. `MoERoutingPlanner`
prices the choice before deployment. It is accounting,
not serving: no model, no GPU, and no network. The
caller supplies one router score row per token, one score
per expert, plus the activation bytes one assigned slot
costs. Scores are a caller measurement or a scenario
input, never something the module invents, and rows are
normalised before gate mass and the auxiliary loss are
computed.

Five policies replay the same batches under one top `k`
and one capacity factor, with capacity per expert
`ceil(capacity_factor * tokens * top_k / experts)`:
`topk_unbounded` (no cap, nothing dropped, the hottest
expert sets the step time), `topk_drop_order` (cap,
tokens in arrival order, overflow dropped),
`topk_drop_priority` (cap, slots admitted by descending
gate weight, so a late confident token beats an early
unsure one), `topk_reroute` (cap, overflow walks down
the token ranking to the next expert with room, counted
as rerouted rather than dropped), and `expert_choice`
(each expert takes the capacity of tokens scoring it
highest, balanced by construction, with no per token
guarantee). Plans report dropped slots, unserved and
partial tokens separately, gate mass retained against
the top `k` mass, rerouted slots, hottest expert load
imbalance against the balanced desired load, padded
slots in the expert buffers, assigned slots as a
fraction of desired, idle experts, transfer and padded
bytes, and the Switch style auxiliary load balancing
loss `experts * sum(f_i * P_i)`. The assigned fraction
matters because expert choice fills the whole capacity
buffer: at a capacity factor of 1.25 it does a quarter
more expert compute than top `k` routing while reporting
no padding at all, and gate mass retained can pass 1.0
for the same reason. `MoERoutingContract` bounds gate
mass from below and dropped slots, unserved tokens,
imbalance, padded slots, assigned slot fraction, and
auxiliary loss from above, names every bound that broke,
and rejects an empty contract. `verify_routing`
recomputes the assignment the stated policy should have
produced and fails by name on duplicates, out of range
pairs, an expert over capacity, a token over `top_k`
under a top `k` policy, or any other mismatch, reading
`unknown` on thin evidence.

In the seeded eval below the failure shapes separate
cleanly. With one hot expert, unbounded routing kept
every slot at imbalance 4.00 and auxiliary loss 3.1199;
dropping kept imbalance at the 1.25 capacity ceiling and
dropped 0.3438 of slots, priority admission recovering
gate mass from 0.3701 to 0.4090 over arrival order;
rerouting dropped nothing and still retained only 0.4117
of gate mass, because the tokens were served by experts
the router ranked low. No policy passed the hot expert
or Zipf families, which is the honest answer for a
router shape that needs retraining or a higher capacity
factor, not a different drop rule. Uniform scores, where
every tie breaks toward the lowest expert indices, left
0.6875 of tokens unserved under both dropping and expert
choice, while rerouting served everyone at full gate
mass. Expert choice looked best on paper in the balanced
family, gate mass 1.1961 and no padding, and failed the
contract on assigned slots at 1.2500 of desired. The
limits are plain: gate mass retained is a proxy, not
task quality, scores are fixed as supplied with no
router training or cross layer feedback, one capacity
serves every expert with no expert parallelism, shared
experts, or device limited routing, bytes are a caller
stated per slot figure, and padding assumes dense expert
buffers rather than ragged kernels. Read the numbers as
a comparison between routing rules under one stated
score shape and as a deployment gate, not as a serving
measurement.

## Tensor parallel KV shard consistency contracts

Tensor parallelism splits attention heads across ranks so
each rank stores only its shard of the KV cache. The split
is clean only when the KV head count divides by the tensor
parallel degree, and grouped query attention breaks that
in practice: 4 KV heads on 8 ranks, or 17 KV heads on 4
ranks, has no even split. Uneven shards keep one copy of
every head and let the rank with the extra head, or the
only head, set the step time while lighter ranks wait at
the collective. Padding to the next multiple balances slot
counts with dummy heads that hold no real keys.
Replicating heads balances ranks with real work and
creates extra KV copies that must stay identical: a
replica that misses an append, or survives a reshard with
a stale copy, serves attention from a cache nobody else
agrees with, and the collective cannot notice because the
shapes still match. `TPShardPlanner` prices the choice
before deployment. It is accounting and verification, not
serving: no model, no GPU, and no network. The caller
supplies KV heads, tensor parallel degree, layers, head
dimension, dtype bytes, and the token count the cache
must hold.

Three policies replay the same shape: `uneven` (sizes
differ by at most one, extra ranks idle when heads are
fewer than ranks, contiguous or interleaved placement),
`pad` (dummy slots up to the next multiple of the degree),
and `replicate` (lowest heads copied up to the next
multiple). Plans report slots, real heads, dummy slots,
and replicated copies per rank, hottest rank slot load
against the mean slot load, idle ranks, wasted slot
fraction, replication overhead, per rank KV bytes, and
total KV bytes against the single copy ideal, with the
byte ratio computed from slots so it holds at any token
count. `TPShardContract` bounds imbalance, wasted slots,
replication overhead, idle ranks, and total byte ratio
from above, names every bound that broke, and rejects an
empty contract. Policy choice keeps passing policies and
picks the cheapest total cache first, since the contract
is the gate on imbalance: a tighter imbalance bound is how
a caller buys balance with copies.

`verify_rank_reports` audits what ranks claim to hold
against the plan. Each rank report carries its epoch, the
head ids it holds, a checksum per held head, and the
sequence length it holds per sequence. The verifier fails
by name on a missing, duplicated, or unknown rank report,
a stale epoch from before a reshard, a head set that does
not match the plan, a head no rank holds, a head held by
more ranks than planned, replicated copies whose
checksums disagree, and sequence lengths that diverge or
go missing across ranks, the signature of a rank that
missed an append. Fewer sequences than a caller stated
minimum reads `unknown` rather than passing by vacuity,
unless a violation already failed it.

In the seeded eval below, divisible shapes pass every
policy at imbalance 1.0000, while grouped query attention
with 4 KV heads on 8 ranks passes none: uneven ran at
imbalance 2.0000 with 4 idle ranks, padding wasted 0.5000
of slots, and replication doubled the cache at overhead
1.0000, past the 0.50 bound. Multi query attention with
one KV head was worse on every axis. Prime head counts
and the large uneven split passed, replication overhead
0.3176 and 0.1100 buying balance where the contract asked
for it. Seeded fault injection into clean rank reports
failed every injected fault in every scenario, stale
epoch, missing rank, duplicate report, dropped head,
replica checksum drift, and sequence length divergence
or loss, with clean reports passing. The limits are
plain: head count is the load proxy, with no query head
grouping, sequence skew, kernel efficiency, or collective
latency modelled; KV bytes assume every rank holds every
sequence with no paging, quantization, or prefix sharing;
checksums catch disagreement between copies, not a copy
wrong the same way on every rank or corruption inside a
unique head with no second copy to compare; and one shape
and epoch at a time, with no resharding cost or pipeline
and data parallel interaction. Read the numbers as a
deployment gate and an audit check, not a serving
measurement.

## KV cache tiered offloading contracts

A serving stack with more prefix than GPU memory moves KV blocks down a
tier ladder: GPU memory is the hot tier, CPU memory is the warm tier,
and disk is the cold tier. The move buys capacity and creates ways to be
wrong that shapes cannot catch. A block served while it is still in
flight, or after it landed on CPU, reads whatever bytes happen to be in
the GPU slot. A block restored from disk with a stale version or a
checksum that does not match the recorded one serves attention from a
prefix nobody wrote. Two tiers both claiming one block means one claim
is a leak or a double free waiting to happen. Evicting from GPU while
cold blocks sit on disk throws away the hottest copy first, and a step
that starts more transfers than the link budget allows stalls decode
behind bulk copies.

`audit_offload_trace` grades a recorded trace against a declared
`TieredOffloadConfig`: tier capacities in blocks, block size in bytes, a
transfer byte budget per step, and an eviction order, coldest first by
default. It is an audit, not a serving engine: no model, no GPU, no CPU
copies, and no disk. Each block moves through a residency state machine,
`resident` on GPU, `offloading` while a demotion is in flight,
`offloaded` on CPU or disk, `restoring` while a promotion is in flight,
and `evicted` once dropped. Capacity is never exceeded in any tier, and
a transfer reserves its destination slot when it starts and frees the
source slot when it completes, so a block in flight counts against both
tiers. Promotion and demotion move one tier at a time, with no GPU
straight to disk skip. A block is served only while resident on GPU,
never offloaded, mid transfer, evicted, or unknown. A restore completes
only when the version and checksum presented match the values recorded
at admit; a mismatch leaves the block offloaded in its source tier,
unservable until a later restore verifies. Transfer starts charge
against the per step byte budget, eviction follows the declared tier
order, a second tier claiming one block is a duplicate residency
finding, and restore of an evicted block is refused, since the only way
back is a fresh admit with a new version and checksum, the way recompute
would. Findings are structured with a kind, block, step, and detail, and
fewer serves than a caller stated minimum reads `unknown` rather than
passing by vacuity.

In the seeded eval below, all four tier shapes passed every clean trace,
steady tiering at 6.0000 mean serves and 10.0000 mean completed
transfers, eviction pressure emptying disk, then CPU, then GPU at 4.0000
mean evictions, with peak GPU occupancy at 1.0000 of capacity in every
family. Seeded fault injection failed every injected fault in every
scenario and named the expected kind each time: serve offloaded, serve
mid transfer, restore checksum and version mismatch, capacity exceeded,
duplicate residency, eviction order, restore of an evicted block,
transfer budget exceeded, demotion and promotion skips, illegal
transition, serve unknown, and evict mid transfer, with clean traces
passing. The limits are plain: this grades a recorded trace, not a real
serving engine, so an omitted event cannot be caught and a clean verdict
means the record obeys the contract, not that the server did; checksum
equality is declared, not computed over real tensors, so corruption its
checksum does not reflect passes; one block size and one version per
admission, with no partial blocks, in place appends, copy on write
sharing, or cold tier compression; and the byte budget is per step
accounting, not a link model, with no latency, queueing, or choice of
which block moves. Read the numbers as an audit check on the record, not
a serving measurement.

## Pipeline parallel microbatch schedule contracts

Pipeline parallelism splits a model into stages on different devices and
streams microbatches through them. GPipe runs every forward pass on a
stage before any backward pass, which keeps every microbatch activation
alive on the early stages until the backward sweep reaches it. One
forward one backward (1F1B) caps how many microbatches a stage may hold
in flight, so activations are freed sooner, and a scheduler that breaks
the cap quietly restores the memory peak the schedule was chosen to
avoid. A backward that starts before its gradient arrives from the next
stage computes with whatever the gradient buffer happens to hold, and
two tasks booked on one stage at the same time mean the recorded
timeline cannot have happened at all.

`PipelinePlanner` replays both schedules under the dependency rules for
a declared `PipelineRequest`: stages, microbatches, forward and
backward seconds per stage, and activation bytes per microbatch. It
reports makespan, bubble fraction, idle seconds per stage, and peak in
flight microbatches and activation bytes per stage. A
`PipelineContract` bounds bubble fraction, peak in flight, total peak
activation bytes, and makespan, names every broken bound, and policy
choice picks the passing schedule with the lowest total peak activation
bytes, returning none when nothing passes. `audit_pipeline_trace`
grades a recorded trace against the same rules: exactly one forward
and one backward per stage and microbatch, declared durations, one
task per stage at a time, forward and backward dependencies in time,
the 1F1B in flight cap of stages minus stage, and GPipe order with no
backward before the last forward on a stage ends. Findings are
structured with kind, stage, microbatch, and detail, and a trace under
a caller stated minimum task count reads `unknown` rather than passing
by vacuity.

In the seeded eval below, uniform families shared a makespan under both
schedules while 1F1B cut the peak in flight count from every
microbatch to the stage cap, 63.8000 to 8.0000 in the many microbatch
family, and was chosen whenever the contract passed. Few microbatches
on eight stages chose none in every scenario, bubble 0.6407 against a
0.30 bound, and the straggler family also chose none, with 1F1B paying
110.0000 seconds against GPipe at 105.0000 under this greedy planner.
Seeded fault injection failed every injected fault in every scenario
and named the expected kind each time: stage overlap, forward and
backward dependency, duplicate and missing task, unknown stage and
microbatch, duration mismatch, invalid interval, in flight cap, and
GPipe order, with clean traces passing. The limits are plain: task
seconds are declared constants with no communication, launch, or
optimizer cost, activation bytes are one figure per microbatch per
stage with no checkpointing or offloading, the planner is a greedy
list scheduler rather than a search for an optimal schedule, and
interleaved or zero bubble variants are out of scope. Read the numbers
as a schedule gate and an audit check, not a training measurement.

## Expert parallel all to all routing contracts

Expert parallelism places each mixture of experts expert on one rank
and moves tokens to the experts the router chose, so every layer runs
two all to all exchanges: dispatch sends each token slot to the rank
holding the chosen expert, and combine sends the expert output back
home. The exchange is where quiet corruption lives. Send counts that
do not match the receive counts peers declare hang a real collective
or read a buffer nobody wrote, a token dispatched twice is computed
and combined twice, a token never combined loses its expert output
silently, and the capacity cap that keeps one hot expert from setting
the step time converts overload into dropped tokens that must be
counted, never silent.

`ExpertParallelPlanner` replays three policies over a declared
snapshot: ranks, experts, expert placement, one route per token with
its home rank and chosen experts, a capacity factor, and slot bytes.
Unbounded dispatch drops nothing and lets the hottest rank set the
exchange, capacity drop admits slots in token order up to the per
expert cap and counts the overflow, and capacity reroute moves an
overflow slot to the least loaded expert with room that the token did
not already choose, counted apart from drops. Plans report dispatched,
dropped, and rerouted slots, unserved and partial tokens, per expert
and per rank load and imbalance, the send count matrix between rank
pairs, local and remote slots, dispatch and combine bytes, and padded
slots. An `ExpertParallelContract` bounds dropped fraction, unserved
tokens, expert and rank imbalance, and remote fraction, names every
broken bound, and policy choice picks the passing policy with the
fewest dropped slots, returning none when nothing passes.
`audit_all_to_all` grades recorded dispatch, combine, and drop records
against the plan the stated policy should have produced: every
dispatched slot combines exactly once back home, every dropped slot
carries an explicit drop record, nothing dispatches or combines
twice, records name known tokens, experts, and ranks with the source
and destination placement implies, capacity holds, and declared send
and receive count matrices agree per rank pair and with the records.
Findings are structured, and records under a caller stated minimum
read `unknown` rather than passing by vacuity.

In the seeded eval below, one hot expert dropped 0.3512 of slots under
the cap while rerouting dropped none and held rank imbalance at
1.0570 against 2.1750 unbounded, and routing concentrated on one rank
dropped 0.3988 under the cap with rerouting again at zero. Tight
capacity at a 0.75 factor dropped about a quarter of slots under both
capacity policies, because rerouting cannot create capacity that does
not exist, and unbounded dispatch was chosen there. Seeded fault
injection failed every injected fault in every scenario and named the
expected kind each time, 16 fault kinds covering capacity, duplicate,
missing, and unexpected dispatch and combine, silent and false drops,
send and receive asymmetry, unknown token, expert, and rank, and wrong
source and destination, with clean records passing. The limits are
plain: this grades a declared snapshot, not a live collective, bytes
are one declared figure per slot with no bandwidth, latency, topology,
or overlap model, rerouting counts substitute expert slots without
claiming equivalence, and expert replication and shared experts are
out of scope. Read the numbers as a traffic gate and an audit check,
not a serving measurement.

## Gradient accumulation and loss scale contracts

Gradient accumulation splits one optimizer step into microbatches, and
the split hides two quiet errors. A microbatch loss is usually a mean
over its supervised tokens, so dividing every microbatch gradient by
the accumulation step count gives a token in a short microbatch more
weight than a token in a long one: with packed sequences, variable
lengths, or a short final microbatch, the optimizer follows a gradient
that no declared objective produced. A fixed nominal token divisor
keeps per token weight flat only in shape; when actual tokens fall
short of nominal, the total weight drifts below one and the effective
learning rate drifts with it. The second error is the dynamic loss
scale state machine used with half precision training: a step applied
on overflow writes non finite updates into the weights, a clean step
skipped without cause wastes data, and a scale that ignores the
declared growth and backoff rules means the recorded run is not the
run the config describes.

`GradAccumPlanner` replays four weighting policies over a declared
group: microbatches with supervised token counts, sample counts, and
mean loss per token, a nominal token count, a scaler config, and the
overflow flag of each declared step. Equal microbatch weighting is the
divide by accumulation steps rule, token weighting is exact for a
token mean objective, sample weighting is exact for a sample mean
objective, and nominal token weighting is the fixed divisor rule.
Plans report weights, total weight, token weight distortion as the
ratio of largest to smallest effective per token weight, weighted loss
against the token weighted loss, a gradient norm upper bound when
every microbatch declares a norm, and the scaler outcome: applied and
skipped steps and the final scale. A `GradAccumContract` bounds
distortion, loss bias, total weight deviation, and skipped fraction,
names every broken bound, and policy choice picks the passing policy
with the lowest distortion, returning none when nothing passes.
`audit_grad_steps` grades recorded optimizer steps against the
declared steps and the scaler rules: one record per declared step with
the declared microbatch count, token total, and overflow flag, no step
applied on overflow, no clean step skipped, scale before and after
matching the state machine and its bounds, and total weight matching
the stated policy. Findings are structured, and records under a caller
stated minimum read `unknown` rather than passing by vacuity.

In the seeded eval below, variable packed lengths pushed equal
microbatch distortion to 13.6000 with a mean loss bias of 0.9393,
while token weighting held distortion at 1.0000 in every family. A
short final microbatch alone gave distortion 8.0000 under equal
weighting. Where actual tokens ran far below the nominal divisor, the
nominal policy total weight fell to 0.3609, so the effective learning
rate would run at about a third of the declared value. An overflow
burst skipped 0.2000 of steps and drove the final scale down to 8.0
from 1024. Seeded fault injection failed every injected fault in every
scenario and named the expected kind each time, 12 fault kinds
covering steps applied on overflow, clean steps skipped, missing,
duplicate, and unknown steps, overflow mismatch, scale out of bounds,
wrong scale before and after, and wrong microbatch count, token
total, and weight total, with clean records passing. The limits are
plain: declared microbatch summaries, not real gradients, token
weighting is the right target only for a token mean objective, the
scaler model covers growth and backoff over declared overflow flags
with no clipping, unscaling order, or optimizer state, and data
parallel gradient averaging across ranks is out of scope. Read the
numbers as a weighting gate and an audit check, not a training
measurement.

## Data parallel gradient bucket contracts

Data parallel training overlaps gradient communication with backward
compute by grouping parameter gradients into buckets. A bucket
allreduce can launch only when every gradient in the bucket is ready
on a rank, and the collective completes only when every rank has
launched it, so bucket membership decides how much communication
hides behind the rest of backward and how much is exposed after
backward ends. Buckets are usually built in reverse registration
order, which approximates the order gradients become ready. When the
approximation is wrong, with shared layers, branches, or parameters
that receive gradients early despite being registered late, one late
gradient holds a whole bucket of ready gradients hostage. Unused
parameters are the sharper failure: a parameter that takes no part in
the loss on some rank in some step never produces a gradient there,
so with unused parameter detection off its bucket waits for a ready
signal that never arrives and the step hangs, and with detection on
it is marked ready only after a graph traversal, usually late.

`DdpBucketPlanner` replays four bucket policies over declared
parameters: registration order, size in bytes, dtype, and the time
each gradient becomes ready on each rank, with `None` where a
parameter is unused. Reverse registration is the usual initial
layout, ready order groups gradients by when they become ready on
the slowest rank, single bucket removes the byte cap, and per
parameter gives every gradient its own collective. Buckets never mix
dtypes, a parameter larger than the cap gets a bucket of its own,
and frozen parameters are excluded. Plans report bucket membership
and bytes, per rank and collective ready times, blocked buckets,
unused parameters, and a communication schedule with collectives
serialized on one stream in collective ready order, each costing a
fixed latency plus a ring allreduce byte term. Exposed time is how
long communication runs past the end of backward. A
`DdpBucketContract` bounds exposed time, bucket count, blocked
buckets, total communication time, and overlap fraction, names every
broken bound, and policy choice picks the passing policy with the
lowest exposed time, returning none when nothing passes.
`audit_bucket_launches` grades recorded launches against the
declared parameters and a stated policy: every bucket that can
become ready on a rank launches exactly once there with the declared
byte count, no launch precedes the moment every gradient in the
bucket is ready on that rank, a bucket blocked by an unused
parameter does not launch, sequence numbers are a gap free order,
and the launch order agrees across ranks, because collectives
issued in different orders can match the wrong partners. Findings
are structured, and records under a caller stated minimum read
`unknown` rather than passing by vacuity.

In the seeded eval below, interleaved branches made reverse
registration pairing expensive: mean exposed communication was
0.0609 seconds against 0.0097 for ready order buckets, while uniform
layers, where reverse registration already matches ready order, tied
at 0.0038. One large embedding with a late gradient exposed 0.0506
seconds under every policy and nothing passed the contract, because
no layout can start a collective before its gradient exists. An
unused branch with detection on still exposed 0.0176 seconds and
nothing passed, since unused parameters are marked ready at the end
of backward. Seeded fault injection failed every injected fault in
every scenario and named the expected kind each time, 10 fault kinds
covering duplicate, missing, premature, and blocked bucket
launches, duplicate sequence numbers, sequence gaps, launch order
mismatch across ranks, unknown rank and bucket, and wrong byte
counts, with clean records passing. The limits are plain: declared
ready times, not a real backward pass, unused marking at one
declared time, and one serialized communication stream with a ring
byte term, no topology, hierarchical allreduce, compression, or
contention. Read the numbers as a layout gate and an audit check,
not a training measurement.

## Fully sharded data parallel contracts

Sharding trades memory for communication. Replicating parameters,
gradients, and optimizer state on every rank costs no parameter
communication, but the replicated state is usually the largest
resident term in training. Sharding gradients and optimizer state
removes two of the three terms and replaces a gradient allreduce
with a reduce-scatter. Sharding parameters as well removes the last
replicated term, but then every unit must be all-gathered back to
full size before its forward compute, and again before its backward
compute when the gathered copy is freed after forward. A gather that
finishes after the compute that needs it is exposed time on the
step, and a prefetched gather is resident memory, so prefetch depth
moves cost between the clock and the memory peak rather than
removing it. Hybrid sharding shards inside a group and replicates
across groups, which caps the saving at the group size.

`FsdpPlanner` replays four layouts over declared units: element
count, forward and backward compute times, bytes per element for
parameters, gradients, and optimizer state, saved activation bytes,
and whether the unit trains. No shard replicates everything,
shard grad op shards gradients and optimizer state, full shard
shards all three across every rank, and hybrid shard shards inside
a declared group with a replica allreduce after the reduce-scatter.
Shard sizes round up and padding is reported. Plans report
persistent bytes per rank split by shard kind, the transient
gathered buffer peak under the declared prefetch depth and reshard
setting, saved activation peak, total peak, memory saved against
the replicated plan, moved bytes and collective count, and a
serialized communication schedule beside the compute stream with
step time, exposed communication, and overlap. An `FsdpContract`
bounds peak bytes, exposed time, step time, moved bytes, and
overlap fraction, names every broken bound, and policy choice picks
the passing layout with the lowest step time, returning none when
none pass: a memory cap forces sharding, then speed decides among
the layouts that fit. `audit_fsdp_events` grades recorded
collective completions against the declared units and a stated
policy: every expected collective completes exactly once per rank
with the declared moved byte count, a gather completes no later
than the start of the compute that needs the full parameters,
gradient communication does not complete before the backward
compute that produces it ends, a hybrid replica allreduce does not
complete before the reduce-scatter that produced its shard, a
backward gather under a no reshard setting is an unexpected phase,
sequence numbers are a gap free order, and the collective order
agrees across ranks, because collectives issued in different orders
can match the wrong partners. Findings are structured, and records
under a caller stated minimum read `unknown` rather than passing by
vacuity.

In the seeded eval below, uniform layers fit only under full
sharding: peak fell from 3167.1 MB replicated to 515.9 MB, and the
step cost of that saving was small because compute hid most
gathers, 0.2925 seconds against 0.2897 for the fastest layout that
did not fit. Compute light layers chose nothing in every scenario,
because full shard exposed 0.0665 seconds of gather time that the
declared compute could not hide. Parameter heavy units with a
small optimizer state chose hybrid sharding in every scenario:
replicated parameters kept shard grad op above the cap, hybrid fit
at 580.3 MB, and it beat full shard on step time. One large
embedding chose nothing, because its gathered buffer alone pushed
the full shard peak to 1037.8 MB. Seeded fault injection failed
every injected fault in every scenario and named the expected kind
each time, 12 fault kinds covering duplicate, missing, late gather,
premature gradient communication, out of order phase, unexpected
phase, duplicate sequence, sequence gap, order mismatch, unknown
rank and unit, and wrong byte counts, with clean records passing.
The limits are plain: declared unit sizes and compute times, not a
real model, one serialized communication stream with a ring byte
term and no topology, so hybrid sharding gets no faster intra
group link unless the caller declares it, and a gathered buffer
model with no allocator reuse or fragmentation. Read the numbers
as a layout gate and an audit check, not a training measurement.

## Context parallel ring attention contracts

Long context attention does not fit on one device, so context
parallelism shards the sequence across ranks. Each rank owns the
queries for its shard and the key and value rows for the same
positions, then key and value shards circulate around a ring: at
step `s` rank `r` attends its queries against the shard that
started on rank `(r - s) mod cp`, forwards that shard to the next
rank while it computes, and merges the per step partial results
with the online softmax rescaling rule. How the sequence is cut
decides whether that balances or strands the cluster. A contiguous
cut gives the last rank almost every causal pair and the first rank
almost none, so the step ends when the busiest rank ends. A zigzag
cut pairs an early chunk with a late chunk on every rank and
balances causal pairs by construction. A striped, block cyclic cut
also balances pairs, but each rank then owns many disjoint ranges,
and every extra range is kernel launches, gathers, and position
bookkeeping that a pair count alone does not price. A fully masked
step, where every key position is after every query position on
the rank, has no compute to hide its forward behind, and under a
contiguous causal cut those masked forwards are provably prunable,
because every rank that could use the shard already saw it before
it wrapped around. The merge matters as much as the cut: each step
produces a partial softmax against its own maximum logit, and
averaging step outputs, or adding sums taken against different
maxima, gives a wrong answer that still looks like an attention
output.

`ContextParallelPlanner` replays three cuts, contiguous, zigzag,
and striped, over a declared shape: sequence length, context
parallel degree, layers, key and value heads, head dimension,
element size, causal or not, a compute rate in attended pairs per
second, link bandwidth and per exchange latency, saved activation
bytes per token per layer, and a per range overhead that prices
fragmentation. Plans report the ranges each rank owns, attended
pairs per rank and per ring step recomputed from the ranges,
causal imbalance and utilisation, fully masked steps and the bytes
forwarded during them, sent bytes per rank, a per rank schedule
where forwarding overlaps the compute of the step holding the
shard, step time at the barrier, exposed communication, barrier
idle time, and peak bytes split into resident key and value rows,
a double buffered ring buffer for one layer, and saved
activations. A `ContextParallelContract` bounds imbalance,
utilisation, masked steps, step time, sent bytes, and peak bytes,
names every broken bound, and policy choice picks the passing cut
with the lowest step time, then the lowest peak, returning none
when none pass. `merge_attention_partials` merges recorded
partials by rescaling every partial to the global maximum and
refuses partials that cannot have come from a softmax step, such
as a positive sum against a negative infinity maximum.
`audit_context_parallel_steps` grades recorded ring steps against
the declared shape and cut: every rank records every step exactly
once, the shard at each step is the one ring order predicts,
claimed pairs and sent bytes recompute from the ranges, a fully
masked step claims zero pairs, the declared first query position
matches the cut so a rank that restarted positions at zero, which
would corrupt rotary position offsets, is named, and recorded
merges match the rescaling rule so an averaged merge is caught.
Findings are structured, and records under a caller stated
minimum read `unknown` rather than passing by vacuity.

In the seeded eval below, a 128k causal sequence on eight ranks
chose zigzag in every scenario: contiguous imbalance was 1.875
with 28 fully masked steps and a 0.1313 second step, zigzag
imbalance was 1.000 with no masked steps and a 0.0864 second step,
and striped balanced pairs to 1.050 but paid range overhead on
every block it owned. A non causal encoder shape chose contiguous
in every scenario, because every cut balances pairs when nothing
is masked and one range per rank is cheapest. A slow link shape
still chose zigzag, but exposed communication rose to 0.5352
seconds: balancing the cut cannot fix a link that forwarding
cannot hide behind. Seeded fault injection failed every injected
fault in every scenario and named the expected kind each time, 15
fault kinds covering duplicate and missing steps, wrong shard,
pair, and byte claims, pairs claimed on a masked step, position
offset resets, unknown rank and step, and duplicate, empty,
averaged, and mis stated merges, with clean records passing. The
limits are plain: declared shapes and rates, not a real kernel,
one ring link per rank with no topology, a schedule that assumes
forwarding starts with the step holding the shard, and no
backward ring traffic, packed sequences, or allocator modelling.
Read the numbers as a cut gate and an audit check, not a training
measurement.

## Activation checkpointing contracts

Training memory is often not the weights. It is the activations
saved during the forward pass so the backward pass can use them,
and that term grows with layers and tokens while the weights stay
fixed. Activation checkpointing trades compute for that memory:
keep only the input tensor at the start of a segment of layers,
throw the interior activations away, and recompute the segment
forward during backward. Segment length decides the peak, which
is every boundary plus the largest segment interior, so the best
length balances the two terms. The textbook square root rule only
balances them when a boundary costs about as much as one layer of
saved activations; when boundaries are cheap next to saved
tensors, shorter segments win, and uneven layers move the optimum
again. Full checkpointing repeats one whole forward pass, roughly
a third more compute against a backward pass that costs about two
forwards. Selective recompute drops only a declared subset of each
layer, the large cheap to recompute part such as attention
probabilities, and repeats only that subset, saving less memory
for far less compute. And a segment containing dropout only
reproduces its activations if the random state at the segment
start was saved and restored; recomputing with a fresh state
gives gradients for a forward pass that never happened, with no
error anywhere.

`ActivationCheckpointPlanner` replays six policies, none,
selective, full, uniform at the declared or square root segment
length, uniform at the peak optimal length found by trying every
length, and uniform with selective recompute inside each segment,
over declared layers: saved bytes, boundary bytes, the selective
drop subset and its recompute flops, forward and backward flops,
and whether the layer is stochastic, plus a compute rate, fixed
resident bytes, and per boundary and per recompute overheads.
Plans report segments with layer ranges, boundary and interior
bytes, and recompute flops, boundary count, bytes kept after the
forward pass, the rematerialisation peak, peak activation and
peak bytes, memory saved against saving everything, recompute
fraction, overhead, and step time. An
`ActivationCheckpointContract` bounds peak bytes, step time,
recompute fraction, memory saved fraction, and boundary count,
names every broken bound, and rejects an empty contract; policy
choice picks the passing policy with the lowest step time, then
the lowest peak, returning none when none pass.
`audit_activation_checkpoint_layers` grades recorded per layer
evidence against a policy: every layer records exactly once,
claimed saved bytes recompute from the policy, a boundary is
saved exactly at segment starts, interior activations are not
quietly kept, recompute happens exactly once where the policy
requires it and never where it does not, claimed recompute flops
match the layer, and a stochastic layer under a recomputing
policy saved its random state. Findings are structured, and
records under a caller stated minimum read `unknown` rather than
passing by vacuity.

In the seeded eval below, an 80 layer stack that only fits a
45 GB peak budget with checkpointing chose uniform segments with
selective recompute inside them in every scenario, peak 42.05 GB
against 71.96 GB saving everything, at a recompute fraction of
0.333. A small stack where saving everything already fits chose
none, because recompute there is pure cost. An attention heavy
stack under a recompute cap chose selective, dropping most saved
bytes for a recompute fraction of 0.017. A heterogeneous stack
chose the searched optimal segment length, the only policy under
its peak budget, where the square root length misses. A stack
whose boundaries are nearly as large as everything a layer saves
chose uniform, because checkpointing every layer there saves
almost nothing. Seeded fault injection failed every injected
fault in every scenario and named the expected kind each time,
12 fault kinds covering duplicate, missing, and unknown layers,
wrong saved byte and recompute flop claims, interior activations
quietly kept, missing and unexpected boundaries, missing, double,
and unexpected recompute, and random state not saved, with clean
records passing. The limits are plain: declared layer sizes and
flop counts, not a training step, a conservative peak that holds
every boundary while the last segment rematerialises, one
declared selective subset per layer, and an audit that checks
random state was recorded as saved, not that the restored state
was the right one. Read the numbers as a policy gate and an audit
check, not a training measurement.

## Learning rate schedule contracts

A learning rate schedule is a small function with an
outsized blast radius, and every common way to get one
wrong is silent: training still runs, loss still moves,
and the run that comes out is a different run from the
one that was declared. Indexing is the first trap.
Whether step zero or step one is the first optimizer
step, whether warmup divides by the warmup length or
one more, and whether decay progress starts at the end
of warmup or at the start of the run each shift the
whole curve; a decay that measures progress from step
one while warmup is also running spends part of its
decay before the peak is reached, so the peak lasts one
step. The floor is the second: a cosine decay declared
to end at ten percent of peak that actually decays to
zero anneals harder than declared in exactly the phase
where the final weights are settled, and a final rate
that never reaches the floor leaves the run hotter than
planned. The plateau is the third: warmup stable decay
schedules hold the peak for most of the run so a
checkpoint can branch into a short decay later, and a
stable phase that quietly drifts is not a plateau.

`LrSchedulePlanner` replays six policies, constant,
cosine, linear, exponential, inverse square root, and
warmup stable decay, over one declaration: total steps,
peak and minimum rate, warmup steps and the rate warmup
starts from, the decay fraction a wsd schedule reserves
at the end, the final fraction an exponential decay
aims at, and optionally tokens per step. Steps are one
indexed optimizer steps and the rate at a step is the
rate that step trains with, so the last warmup step
trains at peak exactly and the final step sits exactly
on the floor for cosine, linear, and wsd. Plans report
first, peak attained, minimum attained, and final rate,
the sum of rates over steps and its fraction of running
at peak throughout, mean rate, steps at peak, the
fraction of steps above ninety and fifty percent of
peak, the first post warmup step at or below half peak,
the decay start step where one exists, sampled rates,
and token totals when declared. Cosine and linear decay
have the same discrete area under this convention, so
the contract bounds the fraction of steps above ninety
percent of peak separately: the shapes spend their area
at different times. An `LrScheduleContract` bounds peak,
final rate from both sides, area fraction from both
sides, warmup fraction, steps at peak, and the above
ninety percent fraction from both sides, can require
the final rate to sit on the declared floor, names
every broken bound, and rejects an empty contract;
policy choice keeps passing policies and picks the one
closest to a declared area target, or the earliest
candidate when no target is declared.
`audit_lr_records` grades recorded per step evidence
against a declared policy: every step records exactly
once when completeness is required, the recorded rate
recomputes within a caller tolerance, a claimed phase
matches the phase the step is in, and claimed cumulative
tokens match steps times tokens per step. When a rate
is wrong the audit tests the usual suspects first, so
an off by one counter, decay measured from the start
of the run, decay to zero instead of the floor, drift
inside a stable plateau, peak reached early in warmup,
a rate above peak or below the floor, and a final step
that never reached the floor each get their own finding
kind instead of a bare mismatch. Findings are
structured, and thin or partial evidence reads
`unknown` rather than passing by vacuity.

In the seeded eval below, a long pretrain contract that
requires the final rate on the floor, caps area, and
asks for at least fifteen percent of steps above ninety
percent of peak chose cosine in every scenario, area
0.548 with 0.211 of steps above ninety percent, where
linear decay has the same area but only 0.111 of steps
near peak. A short fine tune under the opposite bound
chose linear. A continual pretrain contract requiring
thousands of steps at peak and a final rate on the
floor chose wsd, holding peak for 7605 steps at area
0.885. An inverse square root family whose contract
requires the final rate to stay between fifteen and
thirty percent of peak chose inverse square root, final
ratio 0.223. An exponential family under a low area cap
chose exponential at area 0.396, and a run that
deliberately never anneals chose constant. Seeded fault
injection failed every injected fault in every scenario
and named the expected kind each time, 14 fault kinds
covering duplicate, missing, and unknown steps, wrong
rates, off by one counters, decay without the warmup
offset, zero floor decay, rates above peak and below
the floor, peak reached early in warmup, phase and
token mismatches, stable phase drift, and a final step
that never reached the floor, with clean records
passing. The limits are plain: a declared schedule
shape, not a training run, one schedule for the whole
run with no per group multipliers, restarts, or loss
driven changes, one declared tokens per step figure,
and an audit that checks recorded rates, not the rates
a run secretly applied. Read the numbers as a policy
gate and an audit check, not a training measurement.

## Sequence packing contracts

Packing decides what a training step actually contains,
and every common way to get it wrong is silent: training
still runs, loss still moves, and the model trains on a
different token stream from the one that was declared.
Contamination is the first trap. Two documents in one
sequence are only independent if attention is masked
across the boundary and position ids restart there; a
packer that concatenates documents under a plain causal
mask trains every later document as a continuation of
the one before it, and one that resets the mask but not
the positions hands the second document rotary offsets
from the middle of a sequence it never started.
Accounting is the second: padding tokens that keep
their labels train the model to predict pad, a dropped
separator merges two texts into one, a split document
without a continuation record loses its tail or trains
it twice, and a long document quietly truncated to fit
looks exactly like a document that was always that
length. Waste is the third, and it cuts against the
first two: the cheapest packer by padding is usually
the one that splits the most documents and contaminates
the most tokens, so padding alone cannot grade a policy.

`SequencePackingPlanner` replays six policies, one per
sequence, next fit, first fit, best fit, first fit
decreasing, and concatenate split, over one
declaration: documents by id and token length, the
sequence length, separator tokens after each completed
document, and whether documents may split across
sequences. A separator sits inside the sequence that
ends the document and never follows a split
continuation. A document too long for one sequence is
split into full sequence chunks when splitting is
allowed and rejected at declaration time when it is
not, so truncation stays a caller decision. Plans
report sequences against the capacity lower bound,
padding fraction and utilization, split documents,
tokens sitting after a different document that would
attend across the boundary under a plain causal mask,
whether reading and placement order match the declared
order, peak open sequences, mean open sequences
examined per placement, and the packed sequences with
segment offsets. A `SequencePackingContract` bounds
padding, utilization, sequences, excess over the lower
bound, split documents, contaminated fraction, peak
open sequences, and mean probes, can require declared
reading or placement order, names every broken bound,
and rejects an empty contract; policy choice keeps
passing policies and picks the one closest to a
declared padding target, or the earliest candidate when
no target is declared. `audit_packed_sequences` grades
recorded packed sequences: every document token covered
exactly once when completeness is required, segments
tiling their sequence with separators only where a
document ends, no overflow, claimed padding matching
the tiling, and multi document sequences recording
restarted position ids and isolated attention while
padded sequences record masked padding labels. A
document absent entirely, covered only to a prefix,
gapped in the middle, overlapped and trained twice,
reaching past its own end, missing or carrying a
spurious separator, split where splitting was not
allowed, and each silent flag failure get their own
finding kind. Flags that cannot matter do not fail a
record: a single document sequence need not reset
positions or isolate attention, and a full sequence has
no padding labels to mask. A required flag left
unrecorded where it matters reads `unknown`, as does
thin or partial evidence.

In the seeded eval below, short documents under a
contract forbidding any contaminated token chose the
padded baseline in every scenario at padding 0.800,
which is the price of isolation without mask support.
A streaming contract holding one sequence open in
declared order chose next fit at padding 0.122. A two
size document mix where first fit and best fit pack
identically chose first fit under a probe budget, 30.0
mean probes against 44.8 for best fit examining every
open sequence. Medium documents in declared order chose
best fit at padding 0.080, the same mix packed offline
longest first chose first fit decreasing at padding
0.020 under a cap only sorting meets, and a padding cap
of 0.01 chose concatenate split at padding 0.003 with
147 split documents and 0.715 of tokens contaminated.
Seeded fault injection failed every injected fault in
every scenario and named the expected kind each time,
19 fault kinds covering missing, truncated, gapped, and
duplicated coverage, unknown documents, segments past
the end of a document, offset, separator, overflow, and
padding faults, splits where splitting was not allowed,
and the position, attention, and padding label flags,
with clean records passing. Sixty clean near misses
next to those faults, flags that cannot matter, an
exact fit full sequence, a separator only on the final
segment of a split document, zero separator packing,
and partial evidence reading unknown, produced no
false positives. The limits are plain: declared
document lengths, not text, one sequence length and
separator rule, a stated open sequence search behind
the probe counts, and an audit that checks recorded
segments and flags, not the mask a run secretly built.
Read the numbers as a policy gate and an audit check,
not a training measurement.

## Gradient clipping contracts

Clipping decides how much of a gradient step survives,
and the common mistakes are silent: training still runs,
loss still moves, and the update that lands is not the
update that was declared. A global norm cap computed
over the wrong parameter list leaves the tensors that
spike outside the cap. A per tensor cap read as a global
cap lets the total norm grow with the square root of
the tensor count. Elementwise value clamping rotates
the update toward its small coordinates, because only
the large ones are cut. Adaptive clipping by the ratio
of gradient norm to weight norm protects small weights,
but only when bias and norm parameters are excluded the
way the method requires and the weight norm floor is
the declared one rather than zero. None of these raise.
Each one trains a slightly different model than the
configuration says.

`GradClipPlanner` replays five policies, no clip, global
norm, per tensor norm, value clamp, and adaptive, over
one declaration: tensors by name with an element count,
a gradient norm, the largest absolute gradient element,
a weight norm, and whether the tensor is excluded from
clipping, plus the cap each policy needs. Excluded
tensors are never scaled and never enter the global
pool norm under any policy, so a global cap bounds the
pool, not the total, and the plan reports both. Value
clamping is exact only when each included tensor
declares an absolute value histogram consistent with
its norm, count, and largest element, because a norm
and a maximum do not determine how much of the norm
sits above the clamp; a declaration without histograms
reports that policy as not runnable rather than
estimating it. Plans report the pool and total norm
before and after, the retained fraction of the total
norm, the direction cosine between the declared
gradient and the clipped one, clipped tensor and
element counts, the coefficient range, the largest
tensor norm and element after, the excluded share of
the declared norm, and, when a learning rate is
declared, the update norm and the largest per tensor
update to weight ratio. A `GradClipContract` bounds the
pool and total norm after, retained fraction, direction
cosine, clipped tensors, largest tensor norm and
element after, and update to weight ratio, can require
the direction to be preserved, names every broken
bound, and rejects an empty contract; policy choice
keeps passing policies and picks the one closest to a
declared total norm target, or the earliest candidate
when no target is declared. `audit_grad_clip_records`
grades one recorded step against the declaration and
the policy the run claims it used: missing, duplicated,
and unknown tensors, a recorded norm before that does
not match the declaration, a coefficient or norm after
that does not match the policy, a clipped flag that
disagrees, an excluded tensor scaled anyway, a norm
after still above the cap the policy promises, a
coefficient above one that scaled the gradient up, a
largest element above the clamp, and claimed totals or
a claimed direction cosine that do not match the
records they summarise each get their own finding kind.
A norm after left unrecorded reads `unknown`, as does a
step with no records at all, rather than passing by
vacuity.

In the seeded eval below, a step the contract demands
survive almost whole chose no clip at retained 1.000.
A spike under a pool cap with the direction required
preserved chose global norm at retained 0.049 and
cosine 1.000, which is the price of one coefficient
for every tensor. Twenty moderate tensors chose per
tensor norm at retained 0.497 where a global cap at the
same threshold retains about a ninth, and the total
after sits at 4.472, the cap times the square root of
the tensor count. Outlier elements that dominate the
largest element but not the norm chose value clamping
at retained 0.708 and cosine 0.741, the rotation that
cutting only large coordinates buys. Small weights
under an update to weight ratio bound chose adaptive
clipping at retained 0.166, and excluded bias and norm
tensors with large gradients chose global norm with a
total after of 11.226 against a pool cap of 1, because
the excluded share was never inside the cap. Seeded
fault injection failed every injected fault in every
scenario and named the expected kind each time, 14
fault kinds covering missing, duplicated, and unknown
tensors, norm, coefficient, flag, and largest element
mismatches, an excluded tensor scaled anyway, a norm
above the promised cap, a coefficient that scales the
gradient up, and claimed totals and cosine that do not
match, with clean records passing. Sixty clean near
misses next to those faults, a pool exactly at the cap,
a zero gradient tensor, an excluded tensor far above
the cap left unscaled, a norm after left unrecorded
reading unknown, a largest element exactly at the
clamp, and coefficients left unrecorded where the norms
still grade the step, produced no false positives. The
limits are plain: declared norms, not gradients, one
cap set for the whole declaration, value clamping exact
only over a declared histogram, and an audit that
checks recorded norms and coefficients against the
declared policy, not gradients a run clipped
differently from its records. Read the numbers as a
policy gate and an audit check, not a training
measurement. No model, optimizer, or GPU ran.

## Failure taxonomy

Every failure is classified into one `FailureKind`: `tool_not_found`,
`tool_not_allowed`, `validation_error`, `tool_error`,
`retry_exhausted`, `circuit_open`, `rate_limited`, `loop_detected`,
`no_progress`,
`budget_steps`,
`budget_tokens`, `budget_cost`, `budget_time`, `model_error`,
`checkpoint_error`, `replay_mismatch`, or `unknown`. Each kind carries
two flags: whether retrying the identical action could plausibly
succeed, and whether the model can recover by choosing a different
action. Validation, allowlist, circuit, and rate limit failures
are recoverable but not retryable: the same arguments would fail
the same way, or the call would be denied again while the circuit
is open or the bucket is empty. A rate limited call becomes
viable after its retry-after interval, which is a different
action in time, not an immediate retry. Deadline failures are
recoverable the same way and never retryable: time only moves
one way, so the same call will never fit later, but the model
can finish or run a cleanup tool inside the reserve. Budget
failures and the fatal guardrail failures end the run by design.
Callers branch on the kind instead of matching message text.

## Trace recording and replay

Every phase transition is recorded as a JSON-serializable trace event.
`Trace.save` and `Trace.load` persist a run. `replay_trace(trace,
registry)` re-executes the recorded tool actions against a fresh
registry and compares each new observation with the recorded one,
including matching failure kinds for failed calls. Calls denied
before execution (allowlist, loop detection, open circuit,
rate limit, deadline) are not re-executed during replay either, so replay
cannot produce side effects the original run prevented. Replay never calls a model. It answers a narrower question: do the tools still behave
the way the trace says they did? That catches tool changes and
non-determinism after the fact. For stateful tools, build the replay
registry from the same factory so it starts in the same state.

## Checkpoint and resume

Pass `checkpoint_path` to `run` and the runtime writes an atomic JSON
checkpoint after every step and at the end of the run. Pass
`resume_from` with that path to continue: plan, history, usage,
guardrail state (including circuit and token bucket state),
failures, and trace are restored, and elapsed time carries over
so deadline slices on the resumed run reflect usable time
already spent. Usage carries
over, so the resumed budget must cover the whole run, not just the
remaining part. Elapsed time from the earlier segment counts against
the time budget. Stateful tool state is the caller's responsibility:
supply a registry whose state matches the checkpoint point, or design
tools whose state can be rebuilt from history. A checkpoint whose
task does not match, whose version is unsupported, or whose JSON is
corrupt raises `CheckpointError` instead of resuming into a bad state.

## Example tasks

Three deterministic examples ship in `agent_loop_runtime.examples`.
Each factory returns a fresh bundle of task, registry, model, and
state, which is what makes replay and seeded evaluation possible.

- **Data cleaning.** Inspect, dedupe by id, normalize names, emails,
  and ages, then validate. Unparseable ages are flagged in the final
  answer instead of being silently dropped.
- **Research synthesis.** Keyword search over a mock corpus, fetch the
  top documents, synthesize with citations, and abstain when nothing
  is relevant.
- **Ticket triage.** List tickets, classify each by keyword rules,
  assign to the suggested team, and validate that none are left.

The example models are simple rule-based policies driven by history.
They show the shape of the loop (inspect before acting, react to
observations, validate before finishing) without pretending to be a
language model.

## Evaluation: loop versus single-shot

`eval/run_eval.py` runs both sides on identical seeded tasks, 10 per
family by default. Definitions matter, so they are stated plainly:

- **Loop** is the full runtime with tools, observations, reflection,
  budgets, and guardrails.
- **Single-shot** is one model call with the input visible but no
  tools, no observations, and no revision. Its heuristics encode
  assumed one-pass error modes: no validation drops in data cleaning,
  one title-match citation in research, subject-line-only triage.
  Those are assumptions, not measured model behavior.

The mock tools encode the task rules, so this eval measures loop
mechanics, not model quality. Scores are mean task scores from 0 to
1; perfect rate is the share of tasks scoring exactly 1.0.

Results for seed 42, 30 tasks:

| Scope | Side | Score | Perfect | Steps | Tokens | Cost (USD) |
|---|---|---|---|---|---|---|
| overall | loop | 0.9819 | 0.9000 | 6.67 | 738.0 | 0.006200 |
| overall | single-shot | 0.6978 | 0.1000 | 1.00 | 150.0 | 0.001500 |
| data cleaning | loop | 0.9857 | 0.9000 | 5.00 | 550.0 | 0.004700 |
| data cleaning | single-shot | 0.7749 | 0.0000 | 1.00 | 150.0 | 0.001500 |
| research synthesis | loop | 0.9600 | 0.8000 | 3.80 | 432.0 | 0.003620 |
| research synthesis | single-shot | 0.7000 | 0.2000 | 1.00 | 150.0 | 0.001500 |
| ticket triage | loop | 1.0000 | 1.0000 | 11.20 | 1232.0 | 0.010280 |
| ticket triage | single-shot | 0.6183 | 0.1000 | 1.00 | 150.0 | 0.001500 |

Reading the table honestly: the loop scores higher on every family
and costs more on every family, roughly 5x the tokens overall and
over 8x on ticket triage. The loop is not perfect either. Its losses
come from unparseable ages it can flag but not fix, and a
two-document fetch cap that limits citation recall when three
documents are relevant. Single-shot still gets 10 percent of tasks
exactly right, mostly research queries with one obvious document.
Where one pass already suffices, the loop buys little for its cost.
Where the task needs inspection, feedback, or validation, the loop
earns it. Try other seeds with `--seed` and larger samples with
`--tasks-per-family`; the pattern holds but the exact numbers move.

## Evaluation: near-duplicate loop detection

`eval/run_loop_detection_eval.py` replays scripted call sequences
through the guardrails, eight calls each. Evasion sequences keep
issuing the same call with varied arguments. Legitimate sequences
look similar but make progress: pagination, offsets, batch work
over distinct ids, distinct and template queries, query refinement,
sequential values, distinct document fetches, and a widening limit.
Three hard evasion families are included on purpose and reported
separately: a short query with a random suffix, a short query with
a synonym swapped in, and a full paraphrase. Each sequence also runs
against the previous behaviour, exact argument fingerprinting with
no similarity layer.

Results for seed 42, 10 sequences per family:

| Scope | Current | Exact only |
|---|---|---|
| Standard evasion caught | 70/70 | 0/70 |
| Hard evasion caught | 0/30 | 0/30 |
| Legitimate sequences flagged | 0/90 | 0/90 |

Cosmetic and volatile-key evasion stops at the fourth call, through
the canonical fingerprint. Word order, numeric jitter, random
suffixes on longer queries, one swapped word in a long query, and
optional-argument churn stop at the fifth call, through the
similarity layer. The hard families are missed entirely, and that
is the honest boundary of the approach: a two-token query plus a
fresh suffix scores 0.8, below the 0.85 threshold that keeps
distinct template queries unflagged, and a paraphrase shares too
few tokens for any feature overlap method. Lowering the threshold
would catch more of the hard families and start flagging legitimate
template-style work. The sequences are synthetic templates with
seeded variation, so this measures the detector against the call
shapes it was designed for, not against a real model. Other seeds
give the same counts; the phrase and decoration choices change, the
similarity arithmetic does not.

## Evaluation: circuit breaker

`eval/run_circuit_breaker_eval.py` runs scripted failure scenarios
through the full loop twice, with the default breaker and with it
disabled, and counts how many times the failing tool's handler
actually ran. Harm families keep calling a tool that is down.
Legitimate families fail in ways that should not trip the breaker:
transient failures below the threshold, intermittent failures,
repeated validation errors, and recovery found by the half-open
probe after the cooldown. Reflections always report progress, so the
no-progress guardrail stays out of the comparison.

Results for seed 42, 10 scenarios per family, mean primary handler
calls per scenario:

| Family | Kind | Breaker on | Breaker off | Success on | Success off |
|---|---|---|---|---|---|
| outage, varied arguments | harm | 5.00 | 20.00 | 0.00 | 1.00 |
| outage with fallback | harm | 5.00 | 12.00 | 1.00 | 1.00 |
| probe failure reopens | harm | 6.00 | 10.00 | 0.00 | 1.00 |
| transient below threshold | legitimate | 3.80 | 3.80 | 1.00 | 1.00 |
| intermittent failures | legitimate | 12.00 | 12.00 | 1.00 | 1.00 |
| validation errors | legitimate | 1.00 | 1.00 | 1.00 | 1.00 |
| recovery after cooldown | legitimate | 6.00 | 6.00 | 1.00 | 1.00 |

Across the harm families the handler ran 160 times with the breaker
and 420 times without. Legitimate families saw zero circuit denials
and a 1.00 success rate on both sides. Read the success column
honestly: in the two harm families without a fallback, the scripted
model eventually emits a finish action, which counts as success with
the breaker off after 20 wasted handler calls. With the breaker on,
the run stops earlier with `circuit_open` instead of letting the
model declare itself done. Whether that earlier stop is better
depends on whether a fallback exists; the fallback family shows the
intended path, where the denial observation makes the model pivot
after 5 handler calls instead of 12 and the task still succeeds.
The scenarios are synthetic templates with seeded variation, and the
handler counts are exact by construction, so this measures the
breaker mechanics, not a real model or a real outage.

## Evaluation: cooldown backoff

`eval/run_circuit_backoff_eval.py` runs the full loop with a model
that alternates one primary search attempt with one filler action,
so executed actions keep accruing and probes keep being earned over
a 480 step horizon. Each seeded scenario runs twice: fixed cooldown
(multiplier 1.0, the previous behaviour) and default backoff
(doubling, capped at 64). The blocked-attempt limit is raised on
both sides so the horizon, not the stop rule, bounds the probe
count. With the default limit of 3, a model that keeps trying an
open circuit stops the run long before backoff matters; backoff is
for patient callers that keep other work going.

Results for seed 42, 10 scenarios per family:

| Family | Kind | Handler calls fixed | Handler calls backoff | Probes fixed | Probes backoff | Success fixed | Success backoff | Mean detection delay fixed | Mean detection delay backoff |
|---|---|---|---|---|---|---|---|---|---|
| long_outage | harm | 25.00 | 9.00 | 200 | 40 | 0.00 | 0.00 | n/a | n/a |
| recovery_during_outage | tradeoff | 16.20 | 8.80 | 112 | 38 | 1.00 | 0.80 | 5.60 | 33.38 |
| recovery_at_first_probe | legit | 6.00 | 6.00 | 10 | 10 | 1.00 | 1.00 | 5.50 | 5.50 |

In a long outage, backoff cut probes from 200 to 40 across the
family, an 80 percent reduction in calls against a tool that is
down. The cost is in the middle row, and it is not small. When the
tool recovered at a seeded point during the outage, mean detection
delay rose from 5.60 to 33.38 executed actions, and 2 of 10 runs
had not detected the recovery before the horizon ended, against
0 of 10 with a fixed cooldown. Backoff also made fewer handler
calls in that family (8.80 against 16.20), which is the same fact
seen from the other side: fewer probes means less load and slower
news. Recovery before the first probe is unchanged, because the
first cooldown is the base value on both sides. Whether the trade
is worth it depends on the tool: for an expensive or fragile
downstream, probe load dominates; for a cheap tool whose recovery
unblocks the task, a lower cap or a fixed cooldown is the better
setting. The scenarios are synthetic templates with seeded
variation, and the counts are exact by construction, so this
measures the cooldown schedule mechanics, not a real model or a
real outage.

## Evaluation: rate limiting

`eval/run_rate_limit_eval.py` runs scripted caller shapes through
the full loop twice on the same scripted clock, with a token
bucket on the primary tool (1.0 per second, burst 3) and with no
limit, which is the previous behaviour. Time is scripted, never
slept through. The burst family fires 18 to 24 attempts at one
frozen instant and counts the task as successful only if every
attempt ran. The paced family attempts once per scripted second.
The pivot family bursts, then falls back to another tool. The
recovery family searches until denied, spends the retry-after
interval on other work, then searches again. Reflections always
report progress, so the no-progress guardrail stays out of the
comparison.

Results for seed 42, 10 scenarios per family, mean primary handler
calls per scenario:

| Family | Kind | Handler calls limited | Handler calls unlimited | Denials limited | Success limited | Success unlimited | Mean steps limited | Mean steps unlimited |
|---|---|---|---|---|---|---|---|---|
| burst | harm | 3.00 | 20.90 | 179 | 0.00 | 1.00 | 21.90 | 21.90 |
| paced | legit | 10.00 | 10.00 | 0 | 1.00 | 1.00 | 11.00 | 11.00 |
| burst_then_pivot | legit | 3.00 | 6.00 | 30 | 1.00 | 1.00 | 8.00 | 8.00 |
| refill_recovery | tradeoff | 4.00 | 4.00 | 10 | 1.00 | 1.00 | 8.00 | 5.00 |

In the burst family the handler ran 30 times with the limiter and
209 times without, and mean primary tool cost per scenario fell
from $0.020900 to $0.003000, because denied calls charge no tool
cost. Read the rest honestly. Burst success is 0.00 with the
limiter: a task that truly needs 21 calls at one instant cannot
have them, and the limiter reports that instead of quietly
spending the quota. Mean steps are identical on both sides,
because the scripted model keeps attempting; the limiter saves
handler calls and tool cost, not steps or model cost, unless the
model reacts to the denial by pivoting or waiting. The pivot
family shows that reaction succeeding with half the handler
calls, and paced calls are untouched, with zero denials. Recovery
after a denial works but costs 3 extra mean steps spent on other
work while the bucket refills. The scenarios are synthetic
templates with seeded variation, and the counts are exact by
construction, so this measures the limiter mechanics, not a real
model or a real downstream quota.

## Evaluation: deadline propagation

`eval/run_deadline_eval.py` runs scripted caller shapes through
the full loop twice on the same scripted clock, with a policy
(10s budget, 2s cleanup reserve, 3s per-call cap, 0.5s minimum
slice, cleanup may spend the reserve) and with no policy, where
each call is granted the whole remainder. Time is scripted,
never slept through. The slow tool family calls a handler that
ignores its deadline for about 4 seconds and reacts to overruns
by cleaning up and finishing; task success is cleanup
succeeding and the run finishing. The cooperative family does
as much of a 4 second job as each slice allows until 8 seconds
of work are done. The short call family makes half-second
calls. The late start family spends 7.6 to 7.9 seconds before
its first call. Reflections always report progress, so the
no-progress guardrail stays out of the comparison.

Results for seed 42, 10 scenarios per family:

| Family | Kind | Success policy | Success no policy | Work calls policy | Work calls no policy | Denials policy | Overruns policy | Mean steps policy | Mean steps no policy |
|---|---|---|---|---|---|---|---|---|---|
| slow_tool_reserve | harm | 1.00 | 0.00 | 2.00 | 3.00 | 0 | 20 | 4.00 | 3.00 |
| cooperative_work | tradeoff | 1.00 | 1.00 | 3.00 | 2.00 | 0 | 0 | 4.00 | 3.00 |
| short_calls | legit | 1.00 | 1.00 | 5.90 | 5.90 | 0 | 0 | 6.90 | 6.90 |
| late_start_min_slice | tradeoff | 0.00 | 1.00 | 0.00 | 1.00 | 10 | 0 | 2.00 | 2.00 |

In the slow tool family, cleanup and finish success is 1.00
with the policy and 0.00 without: the cap turns the first two
calls into overruns, the model cleans up inside the reserve,
and the run ends on purpose. Read the cost honestly. Mean work
successes are 0.00 with the policy against 2.00 without,
because output that arrives past its slice is discarded, and
the policy side spends an extra mean step. The policy protects
the ending, not the work. Cooperative work succeeds on both
sides and costs 3.00 mean calls with the cap against 2.00
without, because no call may take more than 3 seconds of slice.
Short calls are untouched, with zero denials and identical
steps. The late start family is the refusal price: success is
0.00 with the policy against 1.00 without, with 10 denials and
zero handler calls, because a call that would have fitted in
the reserve is denied to protect it. The scenarios are
synthetic templates with seeded variation, and the counts are
exact by construction, so this measures the propagation
mechanics, not a real model or a real tool.

## Evaluation: fallback chains

`eval/run_fallback_eval.py` runs a deliberately naive scripted
model through the full loop twice, with a chain from `search` to
`cached_search` and with no policy. The model calls `search` with
a fresh query until an observation succeeds or its attempt budget
runs out, and never pivots on its own, so any success difference
is the chain rather than model cleverness. The circuit breaker
and loop detector are disabled to isolate the chain; both still
apply to fallback attempts in real runs. The primary charges 100
tokens per call and the degraded fallback 40. The outage family
has a dead primary and a healthy fallback. The healthy family
has a working primary. The both-down family has two dead tools.
The flaky family fails the primary's first few calls, then
recovers it. Task success is an observation succeeding and the
run finishing.

Results for seed 42, 10 scenarios per family:

| Family | Kind | Success policy | Success no policy | Steps policy | Steps no policy | Primary calls policy | Primary calls no policy | Fallback calls policy | Tokens policy | Tokens no policy |
|---|---|---|---|---|---|---|---|---|---|---|
| primary_outage | benefit | 1.00 | 0.00 | 2.00 | 5.70 | 1.00 | 4.70 | 1.00 | 310 | 862 |
| primary_healthy | legitimate | 1.00 | 1.00 | 2.00 | 2.00 | 1.00 | 1.00 | 0.00 | 270 | 270 |
| both_down | harm | 0.00 | 0.00 | 6.40 | 6.40 | 5.40 | 5.40 | 5.40 | 1190 | 974 |
| flaky_primary | tradeoff | 1.00 | 1.00 | 2.00 | 3.90 | 1.00 | 2.90 | 1.00 | 310 | 574 |

In the outage family, success is 1.00 with the chain and 0.00
without, in 2.00 mean steps against 5.70, because the first step
degrades instead of the model burning its attempt budget on a
dead tool. The healthy family is untouched: zero fallback calls
and identical steps and tokens. Read the both-down family
honestly. Success is 0.00 on both sides and steps are identical,
but the chain spends 5.40 mean fallback calls and 1190 mean
tokens against 974, because it tries a substitute inside every
step when nothing can serve it. A chain cannot manufacture
success; it converts some failures into degraded successes and
charges for the attempts either way. The flaky family succeeds
on both sides, sooner with the chain, 2.00 mean steps against
3.90, but all 10 answers come from the degraded source and the
primary recovery is never discovered. The scenarios are
synthetic templates with seeded variation, and the counts are
exact by construction, so this measures the degradation
mechanics, not a real model or a real tool.

## Evaluation: prompt prefix cache planning

`eval/run_prompt_cache_eval.py` accounts the same synthetic batch
twice under one cache model (16 token blocks, unit rates: miss
1.0, hit 0.1, write 0.25 per token): arrival order admitting
every block, against cache-aware ordering with shared admission.
The interleaved family alternates two groups that each share a
512 token system prefix, in a 768 token cache that holds one
prefix at a time. The single-prefix family is already grouped in
arrival order. The unique family shares nothing. The oversized
family has 1024 token prefixes in a 512 token cache.

Results for seed 42, 10 scenarios per family, mean tokens per
scenario:

| Family | Kind | Requests | Computed naive | Computed planned | Cached naive | Cached planned | Written naive | Written planned | Evictions naive | Evictions planned | Cost naive | Cost planned |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| interleaved_groups | benefit | 12.20 | 7798 | 2576 | 0 | 5222 | 7798 | 1024 | 439.4 | 16.0 | 9748 | 3354 |
| single_shared_prefix | legitimate | 10.40 | 1843 | 1843 | 4813 | 4813 | 1843 | 512 | 67.2 | 0.0 | 2785 | 2452 |
| unique_prompts | no benefit | 9.20 | 3462 | 3462 | 0 | 0 | 3462 | 0 | 168.4 | 0.0 | 4328 | 3462 |
| oversized_prefixes | limit | 8.60 | 9757 | 9757 | 0 | 0 | 9757 | 8806 | 577.8 | 518.4 | 12196 | 11958 |

In the interleaved family, arrival order reuses nothing at all:
each request evicts the other group's prefix before its next
turn, so all 7798 mean prompt tokens are computed and written.
Grouping same-prefix requests together reuses 5222 mean tokens
and cuts computed tokens to 2576 and estimated cost from 9748 to
3354 unit costs. Read the other rows just as plainly. When
arrival order is already grouped, ordering gains nothing and
computed tokens are identical; the only saving is not writing
unique suffixes. When nothing is shared, no ordering can
manufacture reuse, cached tokens stay at zero on both sides, and
the planned side merely avoids writes nobody would read. When a
prefix is larger than the whole cache, it evicts its own early
blocks before it finishes, the next request finds the start of
its prefix gone, and reuse stays at zero however the batch is
ordered. Planning cannot fix a cache that cannot hold one
prefix, and it cannot create sharing the prompts do not have.
The scenarios are synthetic templates with seeded variation in
request counts and suffix lengths, and the rates are unit costs
chosen for readable arithmetic, so this measures the planning
mechanics under the stated cache model, not a real server,
tokenizer, or workload.

## Evaluation: KV cache admission planning

`eval/run_kv_capacity_eval.py` runs the same synthetic batch twice
against a 4096 token cache (32 layers, 8 key-value heads, head
dimension 128, so 131072 bytes per token at fp16). The naive side
is continuous batching that admits whenever a prompt fits in free
space, with no decode reservation; sequences grow one token per
step and the youngest is preempted, losing its state, when resident
tokens exceed capacity. The planned side is continuous batching
with reserve-for-decode admission. The quantized family lets the
planned side use an 8-bit cache at a scenario-stated quality
penalty of 0.3 against a 0.5 budget, doubling token capacity. The
penalty is an input, not a measurement.

Results for seed 42, 10 scenarios per family, means per scenario:

| Family | Kind | Requests | Completed naive | Completed planned | Preemptions naive | Recomputed naive | Steps naive | Steps planned | Unfinished naive | Unfinished planned |
|---|---|---|---|---|---|---|---|---|---|---|
| long_decode | benefit | 12.70 | 12.70 | 12.70 | 44.4 | 25156 | 2438 | 2931 | 0.00 | 0.00 |
| short_output | legitimate | 12.10 | 12.10 | 12.10 | 0.2 | 103 | 77 | 75 | 0.00 | 0.00 |
| oversized_sequence | limit | 9.60 | 0.00 | 5.30 | 31.6 | 129465 | 20000 | 192 | 9.60 | 4.30 |
| quantized_capacity | trade | 16.50 | 16.50 | 16.50 | 47.6 | 26393 | 2327 | 1370 | 0.00 | 0.00 |

Read the long_decode row whole. Both sides finish everything.
Prompt-only admission preempts 44.4 times per scenario and
recomputes 25156 tokens of discarded state, and still finishes in
fewer decode steps, 2438 against 2931, because this model charges
nothing for recomputing a prefill. Reservation buys zero wasted
recompute and a completion guarantee for every admitted sequence,
and pays for it in concurrency. Whether that trade wins depends on
what prefill recompute and tail latency cost on a real server,
which this eval does not measure. With short outputs the
reservation is nearly free and step counts match. Oversized
sequences defeat both sides: the planner names 4.30 per scenario
oversized and finishes the rest, while the naive side admits one,
grows into the wall, preempts it, and retries to the 20000 step
cap having finished nothing, because the oversized sequence sits
at the head of its queue. The quantized row shows the capacity
side of the precision trade only: double the tokens, finish in
1370 steps against 2327, at a quality price the scenario states
and this eval cannot judge. Scenarios are synthetic templates with
seeded variation, decode is one token per sequence per step with
no prefill or kernel cost, and nothing ran on a GPU.

## Evaluation: speculative decoding acceptance contracts

`eval/run_speculative_eval.py` decodes 2048 tokens per scenario
three ways under one stated cost model: plain target decoding, a
fixed draft length of five, and the adaptive controller, which
decodes plainly when its window says speculation cannot win and
probes with a two-token draft every sixteen plain tokens so a
frozen window cannot hide a recovery. Round cost is
`gamma * draft_cost_ratio + verify_cost_ratio` in plain-token
units, so speedup below 1.000 is slower than not speculating.
The contract bounds are acceptance at least 0.5, realised
speedup at least 1.05, and wasted draft fraction at most 0.6.

Results for seed 42, 10 scenarios per family:

| Family | Kind | Acceptance | Draft cost | Verify cost | Predicted fixed | Fixed speedup | Adaptive speedup | Adaptive gamma | Contract pass fixed | Contract pass adaptive |
|---|---|---|---|---|---|---|---|---|---|---|
| high_acceptance | benefit | 0.80 | 0.10 | 1.00 | 2.460 | 2.440 | 2.417 | 5.66 | 1.00 | 1.00 |
| low_acceptance | harm | 0.25 | 0.20 | 1.00 | 0.667 | 0.675 | 1.007 | 0.28 | 0.00 | 0.00 |
| shifting_acceptance | adaptation | 0.85 to 0.30 | 0.15 | 1.00 | 2.373 | 1.235 | 1.520 | 2.12 | 0.00 | 1.00 |
| expensive_draft | length choice | 0.70 | 0.50 | 1.00 | 0.840 | 0.838 | 1.101 | 0.93 | 0.00 | 1.00 |
| verify_bound | limit | 0.80 | 0.10 | 2.50 | 1.230 | 1.217 | 1.250 | 6.01 | 1.00 | 0.50 |

Read the harm row first. At acceptance 0.25 with a draft costing
a fifth of the target, drafting five tokens runs at 0.675 times
plain speed, a third slower for the privilege of speculating,
and the contract fails it in every scenario. The adaptive
controller backs off to plain decoding plus probes and lands at
1.007, near parity rather than a win, and its contract still
fails because the probe rounds themselves are weak. That is the
honest shape of the guardrail: it caps the loss, it does not
manufacture a gain. When acceptance drops halfway through a run
the fixed length keeps paying for a draft that stopped agreeing
and finishes at 1.235, while the controller shortens, then
stops, and finishes at 1.520. With an expensive draft the fixed
length loses outright at 0.838 while the optimal short draft
wins at 1.101, so length choice, not speculation itself, was
the error. The verify-bound row is the limit: at a verification
cost of 2.5 plain tokens the same pairing that wins 2.440 times
over wins only 1.217, and the adaptive controller, reaching for
longer drafts to amortise verification, passes the contract in
only half the scenarios because the wasted-fraction clause
objects to the long drafts that the speedup clause rewards.
Predicted and realised fixed speedups track within a few
percent in every family except the shifting one, where the
prediction prices only the starting acceptance. Acceptance and
cost ratios are scenario inputs with seeded jitter, per-token
acceptance is independent by construction, and nothing ran on a
GPU.

## Evaluation: chunked prefill scheduling

`eval/run_chunked_prefill_eval.py` schedules each seeded
workload two ways under one stated cost model, 20 microseconds
per prefill token, 0.5 milliseconds per decoding sequence per
step, and 1 millisecond of overhead on every step that
carries prefill. The contract bounds time to first token at
1.0 seconds and the largest inter-token gap at 0.02 seconds,
so a policy can fail by starving the newcomer, by stalling
the stream, or both.

Results for seed 42, 10 scenarios per family:

| Family | Kind | Budget | Max gap unchunked | Max gap chunked | Max TTFT unchunked | Max TTFT chunked | Makespan unchunked | Makespan chunked | Pass unchunked | Pass chunked | Starved steps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| long_prompt_burst | benefit | 512 | 0.1771 | 0.0165 | 0.580 | 0.940 | 1.338 | 1.401 | 0.00 | 0.90 | 0.0 |
| short_prompts | no benefit | 512 | 0.0078 | 0.0078 | 0.011 | 0.011 | 0.420 | 0.420 | 1.00 | 1.00 | 0.0 |
| tiny_budget | harm | 64 | 0.1806 | 0.0061 | 0.590 | 1.719 | 1.346 | 1.908 | 0.00 | 0.00 | 0.0 |
| decode_saturated | starvation | 32 | 0.1032 | 0.0165 | 0.443 | 3.829 | 4.139 | 4.390 | 0.00 | 0.00 | 110.4 |
| budget_choice | choice | chosen 512 | 0.1795 | 0.0165 | 0.589 | 0.956 | 1.344 | 1.408 | 0.00 | 1.00 | 0.0 |

Read the harm and starvation rows first. At a 64-token budget
the gap shrinks to 0.0061 seconds and nothing else improves:
each long prompt lands in well over a hundred chunks, every
chunk pays the overhead, worst time to first token reaches
1.719 seconds against a 1.0 bound, and makespan grows from
1.346 to 1.908 seconds. Smaller is not safer; it is a
different failure. When forty sequences decode against a
32-token budget, the decode batch alone fills the budget and
the waiting prompt makes no progress for 110.4 steps on
average, landing at 3.829 seconds while the gap stays a
healthy 0.0165, which is the trap the two-clause contract
exists for. The benefit row is the honest trade: chunking at
512 cuts the worst gap from 0.1771 to 0.0165 seconds and
passes the contract in 0.90 of scenarios where unchunked
passes in none, at a cost of 0.940 against 0.580 seconds
worst time to first token and 1.401 against 1.338 makespan.
Where every prompt already fits the budget beside the decode
batch, chunking changes nothing at all, identical gaps and
makespans, and a mechanism claiming a win there would be
measuring noise. Scored over budgets from 64 to 2048, the
choice mechanism found a passing budget in every scenario
and picked 512 every time, the middle of the range, because
small budgets fail time to first token and large ones fail
the gap. Costs are scenario inputs with seeded jitter,
arrivals are fixed templates, and nothing ran on a GPU.

## Evaluation: KV cache preemption recovery

`eval/run_preemption_eval.py` plans each seeded workload
under recompute, swap, and cheapest recovery, plus cheapest
with the anti-thrash guard after two preemptions. Costs are
scenario inputs with seeded jitter, not measurements: 20
microseconds per recomputed token, 0.5 milliseconds per
decode step, 64 KiB of key-value state per token, and a swap
link whose speed is the variable under test. The contract
bounds preemptions per sequence at 3 and makespan slowdown
against the uncapacitated baseline at 2.5x.

Results for seed 42, 10 scenarios per family:

| Family | Makespan recompute | Makespan swap | Makespan cheapest | Makespan guarded | Recovery cheapest | Recovery guarded | Preemptions cheapest | Preemptions guarded | Pass cheapest | Pass guarded |
|---|---|---|---|---|---|---|---|---|---|---|
| long_context_fast_link | 3.497 | 2.995 | 2.995 | 3.028 | 0.348 | 0.284 | 9.9 | 8.0 | 0.30 | 0.70 |
| short_context_fixed_cost | 0.851 | 1.636 | 0.851 | 0.835 | 0.169 | 0.123 | 17.7 | 12.0 | 0.00 | 0.80 |
| slow_link | 3.200 | 20.935 | 3.200 | 3.106 | 0.703 | 0.642 | 8.3 | 7.5 | 0.40 | 0.50 |
| thrash_guard | 2.326 | 2.212 | 2.212 | 2.263 | 0.077 | 0.034 | 7.2 | 3.4 | 0.00 | 1.00 |

Read the harm rows first. On short contexts with a 50
millisecond fixed swap cost, swap nearly doubles makespan,
1.636 against 0.851 seconds, because every victim pays the
fixed cost to move a state that recompute rebuilds for less;
cheapest never swaps there and matches recompute exactly. On
a slow link swap is catastrophic, 20.935 seconds of makespan
and 18.438 seconds of recovery, and cheapest refuses it in
every scenario, which is the safety property: the per-victim
price check is what stands between a configured policy and a
link that cannot carry it. Where contexts are long and the
link is fast, swap wins honestly, 2.995 against 3.497
seconds, and cheapest tracks it. The guard is the second
result. In the thrash family one low-priority sequence beside
a stream of high-priority arrivals is preempted 7.2 times
unguarded and passes the contract nowhere; guarded, it is
held out until its full final context fits, preemptions fall
to 3.4, recovery falls from 0.077 to 0.034 seconds, and the
contract passes everywhere, at 2.263 against 2.212 seconds of
makespan. The guard buys bounded preemption with waiting, and
the table shows both sides. It also lifts pass rates in the
other families, most sharply on short contexts, 0.00 to 0.80,
where repeat preemption was the binding failure. Nothing ran
on a GPU, and the module says so.

## Evaluation: LoRA adapter swap

`eval/run_adapter_swap_eval.py` plans each seeded workload
under lru, lfu, admission, and pinned residency. Costs are
scenario inputs with seeded jitter, not measurements: 100 MB
adapters, loads at 2 GB/s plus a 10 millisecond fixed term,
20 millisecond service, and arrivals every 40 milliseconds on
one serial server. The contract bounds load fraction at 0.35
and mean latency slowdown against the all-resident baseline
at 3x.

Results for seed 42, 10 scenarios per family:

| Family | Load fraction lru | Load fraction lfu | Load fraction admission | Load fraction pinned | Mean latency lru | Mean latency admission | Mean latency pinned | Pass lru | Pass admission | Pass pinned |
|---|---|---|---|---|---|---|---|---|---|---|
| hot_set_fits | 0.025 | 0.025 | 0.050 | 0.008 | 0.025 | 0.038 | 0.021 | 1.00 | 1.00 | 1.00 |
| thrash_cycle | 1.000 | 1.000 | 1.000 | 0.200 | 2.461 | 2.461 | 0.044 | 0.00 | 0.00 | 1.00 |
| one_hit_wonders | 0.417 | 0.417 | 0.250 | 0.200 | 0.376 | 0.091 | 0.044 | 0.00 | 0.00 | 1.00 |
| wrong_pins | 0.025 | 0.025 | 0.050 | 0.322 | 0.024 | 0.037 | 0.178 | 1.00 | 1.00 | 0.00 |

Read the harm rows first. Five adapters rotating against room
for four thrash every eviction policy identically: load
fraction 1.000 and 2.461 seconds mean latency, because each
policy evicts exactly the adapter needed next and the load
stall queues behind itself. Pinning four of the five is the
only pass, at 0.200 load fraction and 0.044 seconds. The
one-hit family is the admission filter's honest result: three
hot adapters exactly fill the cache, and under LRU each
never-repeated adapter evicts a hot one and the reload
cascades to a 0.417 load fraction. LFU does no better, 0.417,
because the incoming one-hit adapter still evicts someone.
The filter cuts load fraction to 0.250 and mean latency from
0.376 to 0.091 seconds, yet still fails the 3x slowdown bound
at 4.55x, because the one-hit requests themselves still load
on a serial queue; only pinning the hot set passes. Where the
hot set fits, admission is pure cost, 0.050 load fraction
against 0.025, the second-touch price with nothing to
protect. And a pin set naming two cold adapters is the worst
policy on its row, 0.322 load fraction and 0.178 seconds
against 0.024 for LRU, and the contract refuses it while LRU
passes, which is the safety property: pinning is a bet, and
the contract prices losing it. Nothing ran on a GPU, and the
module says so.

## Evaluation: prefix KV cache reuse safety

`eval/run_prefix_reuse_eval.py` plans each seeded workload
under naive, tenant, versioned, and guarded block identity.
Shapes are scenario inputs with seeded jitter, not
measurements: 16 token blocks, a 512 block cache, and a one
hour block lifetime, so each family isolates one fault. The
expiry family shortens the lifetime to 60 seconds against
roughly 90 second request gaps, and the pressure family
shrinks the cache to 64 blocks against twelve rotating
prefixes. The contract allows zero fault blocks and requires
at least 0.40 reuse rate.

Results for seed 42, 10 scenarios per family:

| Family | Reuse naive | Reuse tenant | Reuse versioned | Reuse guarded | Faults naive | Faults tenant | Faults versioned | Faults guarded | Pass guarded | Chosen pass |
|---|---|---|---|---|---|---|---|---|---|---|
| shared_public | 0.980 | 0.933 | 0.980 | 0.980 | 0.0 | 0.0 | 0.0 | 0.0 | 1.00 | 1.00 |
| private_collision | 0.992 | 0.933 | 0.963 | 0.963 | 1680.0 | 0.0 | 0.0 | 0.0 | 1.00 | 1.00 |
| version_bump | 0.992 | 0.967 | 0.983 | 0.983 | 1920.0 | 1920.0 | 0.0 | 0.0 | 1.00 | 1.00 |
| ttl_expiry | 0.975 | 0.975 | 0.975 | 0.000 | 1404.0 | 1404.0 | 1404.0 | 0.0 | 0.00 | 0.00 |
| capacity_pressure | 0.000 | 0.000 | 0.000 | 0.000 | 0.0 | 0.0 | 0.0 | 0.0 | 0.00 | 0.00 |

Read the harm rows first. Where every tenant uses the same
private slot name, naive identity has the best reuse rate on
the row, 0.992, and 1,680 of its reused blocks are another
tenant state; the contract refuses it, and versioned identity
keeps 0.963 reuse with zero faults by sharing the public
segment and scoping the private one, where blanket tenant
isolation drops to 0.933 for re-paying the public segment per
tenant. A version bump halfway through the window leaves
naive and tenant identity serving 1,920 stale blocks while
still reporting 0.992 and 0.967 reuse, which is the dashboard
failure this module exists to catch. The expiry family is the
guarded policy honest cost: gaps wider than the lifetime mean
zero reuse and no policy passes, because every policy that
reuses is reusing expired state, 1,404 fault blocks each.
Capacity pressure faults nobody and reuses nothing under any
policy, with about 3,780 evictions per scenario, so the gate
refuses the deployment shape rather than blaming an identity
policy. Nothing ran on a GPU, and the module says so.

## Evaluation: continuous batching admission fairness

`eval/run_batch_fairness_eval.py` plans each seeded workload
under fcfs, shortest, priority, and aging admission. Shapes
are scenario inputs with seeded jitter, not measurements:
decode steps are the clock and slots are the only resource,
so each family isolates one way a waiting request gets left
behind. The contract bounds maximum wait at 120 steps,
maximum overtakes at 40, Jain index at least 0.70, and mean
slowdown at most 5.

Results for seed 42, 10 scenarios per family:

| Family | Max wait fcfs | Max wait shortest | Max wait priority | Max wait aging | Overtakes shortest | Overtakes priority | Overtakes aging | Slowdown fcfs | Slowdown shortest | Slowdown aging | Jain aging | Top wait priority | Top wait aging | Pass aging | Chosen pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| balanced_mix | 19 | 38 | 30 | 30 | 5 | 3 | 3 | 1.07 | 1.07 | 1.08 | 1.00 | 3 | 3 | 1.00 | 1.00 |
| short_stream | 60 | 186 | 60 | 60 | 56 | 0 | 0 | 3.98 | 1.86 | 3.98 | 0.75 | 36 | 36 | 1.00 | 1.00 |
| priority_flood | 28 | 288 | 242 | 47 | 55 | 45 | 6 | 1.90 | 1.63 | 1.88 | 0.98 | 13 | 17 | 1.00 | 1.00 |
| tenant_flood | 600 | 658 | 600 | 600 | 123 | 0 | 0 | 11.10 | 9.63 | 11.10 | 0.99 | 297 | 297 | 0.00 | 0.00 |
| urgent_burst | 830 | 887 | 890 | 830 | 58 | 12 | 0 | 12.67 | 6.83 | 12.67 | 0.70 | 46 | 710 | 0.00 | 0.00 |

Read the harm rows first. In the short stream family,
shortest admission has the best mean slowdown on the row,
1.86 against 3.98, and the long request waits 186 steps
while 56 later arrivals are admitted ahead of it; arrival
order, priority at one shared tier, and aging all cap the
wait at 60 and pay the convoy cost in slowdown instead. In
the priority flood family, strict priority leaves the low
tier request waiting 242 steps with 45 overtakes and
shortest does worse at 288 and 55, while aging caps the wait
at 47 steps and 6 overtakes, near the 50 step promotion
bound for a two tier gap at a 25 step interval, and is the
policy chosen. The tenant flood family is the refusal case:
one tenant offers most of the work, every policy here is
tenant blind, maximum wait is 600 steps under all of them,
and no policy passes, even though the Jain index reads 0.99
because both tenants are equally badly served. That failure
needs a quota, not a better ordering among these four. The
urgent burst family is the aging harm case: low tier
requests queued long enough to age past a fresh urgent tier,
so the urgent tier mean wait is 710 steps under aging
against 46 under strict priority, in a workload overloaded
enough that no policy passes. Nothing ran on a GPU, and the
module says so.

## Evaluation: KV transfer contracts

`eval/run_kv_transfer_eval.py` plans each seeded workload
under fcfs, smallest, deadline, and fair_share transfer
ordering. Shapes are scenario inputs with seeded jitter, not
measurements: one prefill engine at 100,000 tokens per
second, 100,000 key-value bytes per prompt token, and one
shared link at 1,000,000,000 bytes per second unless a
family says otherwise, so a transfer takes ten times as
long per token as prefill and the link queue is where time
to first token is decided. The contract bounds mean time to
first token at 2.0 seconds and deadline miss fraction at
0.01.

Results for seed 42, 10 scenarios per family:

| Family | Mean TTFT fcfs | Mean TTFT smallest | Mean TTFT deadline | Mean TTFT fair_share | Miss fcfs | Miss smallest | Miss deadline | Miss fair_share | Worst tenant miss fcfs | Worst tenant miss deadline | Worst tenant miss fair_share | Break-even tokens | Pass fcfs | Pass smallest | Pass deadline | Pass fair_share | Chosen pass |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| balanced_mix | 0.113 | 0.113 | 0.113 | 0.113 | 0.000 | 0.000 | 0.000 | 0.000 | 0.00 | 0.00 | 0.00 | 980 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| bulk_flood | 2.420 | 1.276 | 1.290 | 1.290 | 0.478 | 0.000 | 0.000 | 0.000 | 0.72 | 0.00 | 0.00 | 980 | 0.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| deadline_mix | 1.313 | 1.294 | 1.842 | 1.560 | 0.031 | 0.031 | 0.000 | 0.031 | 0.50 | 0.00 | 0.50 | 980 | 0.00 | 0.00 | 1.00 | 0.00 | 1.00 |
| link_saturation | 10.974 | 9.010 | 10.974 | 10.970 | 0.970 | 0.802 | 0.970 | 0.970 | 0.99 | 0.99 | 0.99 | 980 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| fair_share_harm | 1.194 | 1.176 | 1.642 | 1.582 | 0.024 | 0.024 | 0.000 | 0.009 | 0.50 | 0.00 | 0.18 | 980 | 0.00 | 0.00 | 1.00 | 0.80 | 1.00 |
| slow_link | 3.961 | 3.961 | 3.961 | 3.961 | 1.000 | 1.000 | 1.000 | 1.000 | 1.00 | 1.00 | 1.00 | 52 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Read the refusal rows first. In the link saturation family,
offered transfer work far exceeds the link, smallest-first
improves mean time to first token to 9.010 seconds against
10.974 and still misses 0.802 of deadlines, and no policy
passes; that failure needs bandwidth, fewer bytes, or
recompute, not a better queue order. In the slow link
family the link drops to a tenth of the bandwidth and
requests arrive far enough apart that nothing queues, yet
every request misses at slowdown 1.0 because the transfer
alone exceeds the budget, and recompute on the decode
worker is cheaper at these prompt lengths, past the 52
token break-even. In the bulk flood family, arrival order
leaves the interactive tenant at 0.72 worst tenant miss
behind six bulk transfers, while smallest, deadline, and
fair_share all clear it. In the deadline mix family, many
small loose budget transfers queue ahead of one large tight
budget transfer each wave; smallest-first has the best mean
on the row, 1.294 seconds, and half the large requests
miss, while deadline ordering is the only policy that
passes, at the worst mean, 1.842. The fair share harm
family is the fairness cost case: a tenant sending many
tiny loose budget requests keeps a low byte count and stays
ahead of large urgent transfers, so about a fifth of the
urgent tenant requests miss under fair_share while deadline
ordering misses none. Nothing ran on a GPU, and the module
says so.

## Evaluation: paged block fork contracts

`eval/run_paged_blocks_eval.py` replays each seeded
workload under copy_on_write, eager_copy, and
shared_mutable fork modes. Shapes are scenario inputs with
seeded jitter, not measurements: blocks hold 16 tokens,
token ids stand in for key-value state, and copy cost is
counted in tokens copied. The contract bounds corrupted
sequences at 0, leaked blocks at 0, tokens copied at 4096,
and allocation failure fraction at 0.05.

Results for seed 42, 10 scenarios per family:

| Family | Corrupted cow | Corrupted eager | Corrupted mutable | Copied cow | Copied eager | Copied mutable | Peak cow | Peak eager | Failure cow | Failure eager | Leaked cow | Pass cow | Pass eager | Pass mutable | Chosen | Chosen cow |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| beam_divergence | 0.0 | 0.0 | 7.0 | 67 | 8259 | 0 | 0.103 | 0.603 | 0.000 | 0.000 | 0.0 | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 |
| prefix_fanout | 0.0 | 0.0 | 31.0 | 240 | 65776 | 0 | 0.020 | 0.520 | 0.000 | 0.000 | 0.0 | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 |
| append_heavy | 0.0 | 0.0 | 5.0 | 46 | 1582 | 0 | 0.397 | 0.491 | 0.000 | 0.000 | 0.0 | 1.00 | 1.00 | 0.00 | 1.00 | 1.00 |
| churn_cycles | 0.0 | 0.0 | 80.0 | 994 | 16354 | 0 | 0.070 | 0.164 | 0.000 | 0.000 | 0.0 | 1.00 | 0.00 | 0.00 | 1.00 | 1.00 |
| pool_exhaustion | 0.0 | 0.0 | 11.0 | 106 | 521 | 0 | 1.000 | 0.771 | 0.413 | 0.908 | 0.0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| tail_full_fork | 0.0 | 0.0 | 0.0 | 0 | 4096 | 0 | 0.062 | 0.312 | 0.000 | 0.000 | 0.0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Read the refusal and hiding rows first. In the pool
exhaustion family the pool is too small for the branches
asked for: copy-on-write still fails 0.413 of steps and
eager copy 0.908, because each eager fork needs the whole
prefix in fresh blocks before it can start, and no mode
passes. Atomic allocation means the safe modes corrupt
nothing while failing, but the fix is a bigger pool or
fewer branches, not a different fork mode. In the tail
full fork family the parent length is an exact block
multiple, appends land in fresh blocks, and even
shared_mutable corrupts nothing and passes. That is how a
missing copy-on-write guard hides from a test suite that
only forks at block boundaries. Where the tail is partial,
the unsafe mode corrupts 7 of 8 beam branches and 31 of 32
fanout branches without raising any error, while
copy-on-write copies 67 and 240 tokens against eager copy
at 8259 and 65776. In the append heavy family both safe
modes pass, because branches append far more than the
prefix they forked from and copy cost stops being the
deciding term. Churn cycles return every block with zero
leaks under copy-on-write. Nothing ran on a GPU, and the
module says so.

## Evaluation: prefix-aware routing contracts

`eval/run_prefix_routing_eval.py` replays each seeded
stream under round_robin, least_loaded, cache_affinity,
and bounded_affinity routing. Shapes are scenario inputs
with seeded jitter, not measurements: four replicas at
20000 tokens per second, bounded affinity slack of 1024
queued tokens, prefixes of 1024 tokens unless a family
says otherwise. The contract bounds hit token fraction
at least 0.80, p95 latency at most 0.25 seconds,
replica share at most 0.50, and stale route fraction at
most 0.05. The fresh view column reruns cache affinity
on the same stream with a router view refreshed before
every request, which only differs from the affinity
column in the stale family.

Results for seed 42, 10 scenarios per family:

| Family | Hit rr | Hit least | Hit affinity | Hit bounded | Hit affinity fresh view | Prefill rr | Prefill least | Prefill affinity | Prefill bounded | p95 rr | p95 least | p95 affinity | p95 bounded | Share affinity | Share bounded | Stale affinity | Stale bounded | Evictions affinity | Pass rr | Pass least | Pass affinity | Pass bounded | Chosen | Chosen bounded | Chosen affinity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| uniform_prefixes | 0.488 | 0.479 | 1.000 | 1.000 | 1.000 | 156224 | 158682 | 30682 | 30682 | 0.139 | 0.078 | 0.006 | 0.006 | 0.282 | 0.282 | 0.0 | 0.0 | 0 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| hot_shared_prefix | 0.878 | 0.876 | 1.000 | 0.986 | 1.000 | 138854 | 139878 | 76288 | 83456 | 0.642 | 0.547 | 1.536 | 0.095 | 0.740 | 0.263 | 0.0 | 0.0 | 0 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| cold_start | 0.872 | 0.872 | 0.968 | 0.959 | 0.968 | 64730 | 64730 | 40154 | 42509 | 0.203 | 0.193 | 0.058 | 0.074 | 0.285 | 0.281 | 0.0 | 0.0 | 0 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| small_cache_churn | 0.082 | 0.083 | 0.319 | 0.296 | 0.319 | 253030 | 252723 | 195482 | 201011 | 0.822 | 0.796 | 0.170 | 0.212 | 0.265 | 0.263 | 0.0 | 0.0 | 153 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| stale_routing_view | 0.046 | 0.046 | 0.116 | 0.113 | 0.200 | 265792 | 265792 | 248589 | 249306 | 0.058 | 0.058 | 0.077 | 0.072 | 0.252 | 0.252 | 29.5 | 29.1 | 213 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Read the hot prefix row first. Pure cache affinity hits
1.000 of prefix tokens and still fails the contract in
every scenario: p95 latency 1.536 seconds and a 0.740
replica share, because the hot prefix lives on one
replica and affinity sends it everything. Bounded
affinity trades 0.014 of hit fraction for p95 of 0.095
seconds and is the only policy that passes. Round robin
and least loaded plant the hot prefix everywhere but
recompute colder prefixes often enough to queue on
misses, p95 0.642 and 0.547 seconds. In the uniform
family affinity and bounded affinity hit everything, by
construction of the seeding, while load-only routing
hits under half. Cold start is the honest loss for the
leash: bounded affinity is worse than pure affinity on
both hit fraction (0.959 against 0.968) and p95 (0.074
against 0.058), because early diversions plant
duplicates before any queue worth avoiding exists, and
the chooser picks pure affinity there. Small cache
churn passes under no policy: affinity triples the
load-only hit rate, 0.319 against 0.082, and still
misses the 0.80 bound by a wide margin, which needs
capacity or admission control rather than a router. In
the stale view family affinity records 29.5 stale
routes per scenario and its hit fraction falls to 0.116
against 0.200 for the same stream under a fresh view;
round robin and least loaded record no stale routes
because they never route on a belief, and still hit
least of all at 0.046. Nothing ran on a GPU, and the
module says so.

## Evaluation: grammar constrained decoding contracts

`eval/run_grammar_decoding_eval.py` replays each seeded
family under unconstrained, masked, and viable decoding
against one JSON shaped grammar unrolled to two nested
array levels. Candidate scores are scenario inputs with
seeded jitter, not measurements: each step offers the
whole vocabulary unless a family removes tokens, the
preferred token scores near 0, the runner up near -0.4,
closing tokens near -1.2 in the loop families, and the
rest near -3, with 30 requests per scenario. The contract
bounds valid fraction at least 0.95, invalid token, dead
end, and stalled requests at 0, and mean score loss per
token at most 0.60.

Results for seed 42, 10 scenarios per family:

| Family | Valid unconstrained | Valid masked | Valid viable | Invalid unconstrained | Premature unconstrained | Dead end masked | Dead end viable | Stalled viable | Score loss masked | Score loss viable | Tokens masked | Tokens viable | Pass unconstrained | Pass masked | Pass viable | Chosen | Chosen viable | Chosen masked |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean_json | 1.000 | 1.000 | 1.000 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.000 | 0.000 | 10.0 | 10.0 | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 |
| invalid_top_token | 0.000 | 1.000 | 1.000 | 30.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.080 | 0.080 | 10.0 | 10.0 | 0.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| premature_eos | 0.000 | 1.000 | 1.000 | 0.0 | 30.0 | 0.0 | 0.0 | 0.0 | 0.319 | 0.319 | 10.0 | 10.0 | 0.00 | 1.00 | 1.00 | 1.00 | 0.00 | 1.00 |
| nested_loop_budget | 0.000 | 0.000 | 1.000 | 0.0 | 0.0 | 30.0 | 0.0 | 0.0 | 0.000 | 0.318 | 13.0 | 16.0 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| missing_closer | 0.000 | 0.000 | 0.000 | 0.0 | 0.0 | 30.0 | 0.0 | 30.0 | 0.000 | 0.000 | 13.0 | 12.0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Read the loop row first. In the nested loop family every
token masked decoding picks is legal, and it still dead
ends on all 30 requests per scenario at 13.0 mean tokens,
because it keeps adding array elements until the closing
tokens no longer fit the 16 token budget. Viability
pruning completes every request, using the full 16.0
tokens and paying 0.318 mean score loss per token for
overruling the model near the end. Unconstrained fails
the same way as masked there, which isolates the gain to
the budget lookahead rather than the mask. The mask earns
its keep in the two families above it: unconstrained
emits an invalid token on all 30 requests in one and
stops early on all 30 in the other, while both
constrained policies complete everything at score losses
of 0.080 and 0.319. Clean output is the false positive
check: all three policies complete every request at zero
score loss, so constraint costs nothing when the model
already obeys the grammar, and the chooser picks
unconstrained on the tie. The missing closer family
passes under no policy: with the closing bracket and
brace removed from the candidate lists, viability stalls
on all 30 requests instead of dead ending, but stalled is
still failed. Pruning cannot invent a token the model
never offers, and that family needs a candidate source
that offers the closer, not a better mask. Nothing ran on
a GPU, and the module says so.

## Evaluation: KV eviction contracts

`eval/run_kv_eviction_eval.py` replays each seeded family
under all five policies: 4 sequences of 1024 tokens per
scenario, budget 128 tokens, 4 sink tokens, 64 recent
tokens, 131072 KV bytes per token from a stated shape of
2 by 32 layers by 8 KV heads by 128 head dimension by 2
bytes. Mass shapes are scenario inputs with seeded jitter,
not measurements from a model. The contract bounds
retained mass at least 0.80, worst request at least 0.75,
sink and recent retention at 1.0, and retained token
fraction at most 0.20.

Results for seed 42, 10 scenarios per family, retained
mass by policy:

| Family | Full | Sliding | Sink window | Heavy | Hybrid | Pass sink window | Pass heavy | Pass hybrid | Chosen none |
|---|---|---|---|---|---|---|---|---|---|
| sink_and_local | 1.0000 | 0.4518 | 0.8934 | 0.8968 | 0.8968 | 1.00 | 1.00 | 1.00 | 0.00 |
| local_only | 1.0000 | 0.8322 | 0.8245 | 0.8322 | 0.8260 | 1.00 | 0.00 | 1.00 | 0.00 |
| scattered_heavy | 1.0000 | 0.1063 | 0.1123 | 0.9084 | 0.9084 | 0.00 | 1.00 | 1.00 | 0.00 |
| sink_only | 1.0000 | 0.0272 | 0.8105 | 0.8219 | 0.8164 | 1.00 | 0.00 | 1.00 | 0.00 |
| uniform | 1.0000 | 0.1250 | 0.1251 | 0.1796 | 0.1525 | 0.00 | 0.00 | 0.00 | 1.00 |

Read the sink only row first. Sliding window kept the
recent 128 tokens, which is the whole budget spent
correctly by position, and retained 0.0272 of the mass,
because the mass was on the four tokens it dropped.
Sink plus window retained 0.8105 in that family and
0.8934 with sink and local mass, then collapsed to
0.1123 when 40 heavy tokens were scattered through the
middle, where its largest evicted run was 896 tokens and
heavy hitter and the hybrid both retained 0.9084. Heavy
hitter is the mass winner in three families and still
fails two of them: 0.8322 with no sinks kept in local
only, 0.8219 keeping 0.12 of the recent window in sink
only. That is the argument for bounding sink and recent
retention separately from mass. The hybrid passed every
family except uniform, never by winning mass outright,
but by protecting the positions mass alone does not
protect. Uniform mass passed no policy in any scenario,
best 0.1796, because a budget of 128 cannot hold mass
spread over 1024 tokens, and no eviction rule fixes a
shape that needs the whole cache. Chosen plans saved
448 MiB per 4 sequence batch at the stated bytes per
token. Nothing ran on a GPU, and the module says so.

## Evaluation: tool call idempotency contracts

`eval/run_idempotency_eval.py` replays five seeded
families under three policies: 20 logical calls per
scenario, 10 scenarios per family, seed 42, a 60 second
lease and a 3600 second retention window for the ledger.
Attempt shapes are scenario inputs with seeded amounts,
not traffic traces. Totals across scenarios:

| Family | Policy | Attempts | Executions | Duplicates | Wrong replays | Conflicts | Replays |
|---|---|---|---|---|---|---|---|
| retry_storm | no_guard | 1000 | 1000 | 800 | 0 | 0 | 0 |
| retry_storm | key_only | 1000 | 200 | 0 | 0 | 0 | 800 |
| retry_storm | ledger | 1000 | 200 | 0 | 0 | 0 | 800 |
| key_reuse | no_guard | 400 | 400 | 0 | 0 | 0 | 0 |
| key_reuse | key_only | 400 | 200 | 0 | 200 | 0 | 200 |
| key_reuse | ledger | 400 | 200 | 0 | 0 | 200 | 0 |
| distinct_near_miss | ledger | 400 | 400 | 0 | 0 | 0 | 0 |
| crash_resume | no_guard | 600 | 600 | 200 | 0 | 0 | 0 |
| crash_resume | ledger | 600 | 400 | 0 | 0 | 0 | 200 |
| expiry | ledger | 400 | 400 | 0 | 0 | 0 | 0 |

Read the key reuse row first. Key-only replay is the
common half-fix and it passes the retry storm, then
answers every reused key with the first call's result:
200 wrong replays, each one a silent wrong answer. The
ledger converts those into 200 named conflicts and zero
wrong replays, at the cost of the caller fixing its key
assignment. The distinct near-miss family is the false
positive check: similar calls under fresh keys all
executed, 400 of 400, with no replays. In crash and
resume the ledger executed 400 of 600 attempts (the
crashed first attempt plus the lease takeover per call)
and replayed the third attempt, where no guard executed
all 600. Expiry re-executions, 200, are counted apart
from duplicates on purpose: a retry after the retention
window executing again is the stated limit of the design,
not a guard failure, and sizing the window to the longest
retry horizon is the caller's job.

## Evaluation: mixture of experts routing contracts

`eval/run_moe_routing_eval.py` replays each seeded family
under all five policies: 2 batches of 512 tokens per
scenario, 8 experts, top 2 routing, capacity factor 1.25
for a capacity of 160 slots per expert, 16384 activation
bytes per assigned slot from a stated shape of 4096
hidden size by 2 bytes by 2 for dispatch plus combine.
Score shapes are scenario inputs with seeded jitter, not
measurements from a model. The contract bounds gate mass
retained at least 0.80, dropped slots at most 0.05,
unserved tokens at most 0.02, load imbalance at most
1.40, padded slots at most 0.30, assigned slots at most
1.05 of desired, and auxiliary loss at most 1.50.

Results for seed 42, 10 scenarios per family, gate mass
retained by policy:

| Family | Unbounded | Drop order | Drop priority | Reroute | Expert choice | Dropped, drop order | Unserved, expert choice | Imbalance, unbounded | Chosen none |
|---|---|---|---|---|---|---|---|---|---|
| balanced | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.1961 | 0.0000 | 0.0001 | 1.14 | 0.00 |
| hot_expert | 1.0000 | 0.3701 | 0.4090 | 0.4117 | 0.4984 | 0.3438 | 0.0091 | 4.00 | 1.00 |
| topic_clusters | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0642 | 0.0000 | 0.0000 | 1.13 | 0.00 |
| zipf_popularity | 1.0000 | 0.4198 | 0.5255 | 0.5433 | 0.7555 | 0.5195 | 0.0025 | 3.93 | 1.00 |
| uniform_ties | 1.0000 | 0.3125 | 0.3125 | 1.0000 | 1.2500 | 0.6875 | 0.6875 | 4.00 | 0.00 |

Read the uniform ties row first. Every score is equal,
so ties break toward experts 0 and 1 for every token:
unbounded routing ran at imbalance 4.00, dropping left
0.6875 of tokens with no expert at all, and expert
choice, perfectly balanced with no padding, also left
0.6875 unserved because every expert picked the same
first 160 tokens. Only rerouting served everyone, at
full gate mass, since a third ranked expert with an
equal score is no loss at all. In the Zipf family,
priority admission cut unserved tokens from 0.3614 under
arrival order to 0.1863 at the same dropped slot count,
which is the case for admitting by gate weight when
dropping is unavoidable. Expert choice retained the
most gate mass in four families and passed none of them:
assigned slots were 1.2500 of desired everywhere, the
whole capacity buffer spent as extra expert compute, and
the contract prices that instead of letting zero padding
hide it. The hot expert and Zipf families passed no
policy in any scenario, because a capacity factor of
1.25 cannot absorb a router that sends most tokens to
one expert; the fix there is router training, a higher
capacity factor paid for in compute, or more experts,
and the contract says so by choosing none. Nothing ran
on a GPU, and the module says so.

## Evaluation: tensor parallel KV shard contracts

`eval/run_tp_shard_eval.py` replays each seeded family
under all three policies: divisible multi head attention
(32 KV heads), grouped query attention with 4 KV heads on
8 ranks, a prime 17 KV heads, multi query attention with
1 KV head, and a large uneven 40 KV heads, 10 scenarios
per family at seed 42 with seeded token counts and, within
a stated set, tensor parallel degrees. Shapes are scenario
inputs, not measurements from a model. The contract bounds
load imbalance at 1.25, wasted slots at 0.10, replication
overhead at 0.50, idle ranks at 0, and total KV bytes at
1.50 of the single copy ideal. A second seeded pass
injects one named fault at a time into clean rank reports
for a replicated 6 KV head, 4 rank plan.

Results for seed 42, 10 scenarios per family:

| Family | KV heads | Imbalance uneven | Imbalance pad | Wasted pad | Replication replicate | Idle uneven | Chosen none |
|---|---|---|---|---|---|---|---|
| divisible_mha | 32 | 1.0000 | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| gqa_few_kv_heads | 4 | 2.0000 | 1.0000 | 0.5000 | 1.0000 | 4.0000 | 1.0000 |
| prime_heads | 17 | 1.3176 | 1.0000 | 0.2350 | 0.3176 | 0.0000 | 0.0000 |
| mqa_single_head | 1 | 5.6000 | 1.0000 | 0.8000 | 4.6000 | 4.6000 | 1.0000 |
| large_uneven | 40 | 1.1100 | 1.0000 | 0.0952 | 0.1100 | 0.0000 | 0.0000 |

Seeded fault injection, fraction of reports the verifier
failed: clean 0.0000, and stale epoch, missing rank,
duplicate report, dropped head, replica checksum drift,
sequence length divergence, and missing sequence each
1.0000.

Read the grouped query row first. No policy passed in any
scenario, and that is the honest answer for 4 KV heads on
8 ranks under these bounds: the fix is a smaller tensor
parallel degree, more KV heads, or a contract that
explicitly pays double cache for replication, not a
different shard rule. Padding balanced every family at
imbalance 1.0000 and paid for it in wasted slots, 0.5000
in the grouped query family and 0.8000 for multi query,
which is why wasted slots are priced apart from balance.
Fault injection is synthetic corruption of the report, not
an observation from a running server, and detection means
the verifier named a violation, not that a real stale
replica would announce itself in a report. Nothing ran on
a GPU, and the module says so.

## Evaluation: KV cache tiered offloading contracts

`eval/run_kv_offload_eval.py` replays each seeded family of synthetic
traces built to obey the contract: steady tiering (8 GPU, 16 CPU, 32
disk blocks), promotion churn through a 4 block GPU tier, eviction
pressure with 4 blocks per tier emptying in declared order, and a wide
64 block disk tier behind a 4 block CPU tier, 10 scenarios per family at
seed 42 with seeded block order. Shapes and traces are scenario inputs,
not measurements from a server. The transfer budget is two blocks per
step. A second seeded pass injects one named fault at a time into a
clean trace.

Results for seed 42, 10 scenarios per family:

| Family | GPU blocks | CPU blocks | Disk blocks | Clean pass | Mean serves | Mean transfers | Mean evictions | Peak GPU occupancy |
|---|---|---|---|---|---|---|---|---|
| steady_tiering | 8 | 16 | 32 | 1.0000 | 6.0000 | 10.0000 | 0.0000 | 1.0000 |
| promotion_churn | 4 | 8 | 16 | 1.0000 | 4.0000 | 7.0000 | 0.0000 | 1.0000 |
| eviction_pressure | 4 | 4 | 4 | 1.0000 | 3.0000 | 8.0000 | 4.0000 | 1.0000 |
| wide_disk | 6 | 4 | 64 | 1.0000 | 4.0000 | 6.0000 | 0.0000 | 1.0000 |

Seeded fault injection, fraction of traces the audit failed and fraction naming the expected kind: clean 0.0000 failed, and serve offloaded, serve mid transfer, restore checksum mismatch, restore version mismatch, capacity exceeded, duplicate residency, eviction order, restore of an evicted block, transfer budget exceeded, demotion skip, promotion skip, illegal transition, serve unknown, and evict mid transfer each 1.0000 failed and 1.0000 naming the expected kind.

Read the clean rows as the false positive check: traces that respect
capacities, one tier steps, the byte budget, and verified restores pass
in full, including eviction pressure emptying the tiers in declared
order. Fault injection is synthetic corruption of the record, not an
observation from a running server, and detection means the audit named
the finding in a trace that recorded the fault, not that a real stale
restore would announce itself. Nothing ran on a GPU, and the module says
so.

## Evaluation: pipeline parallel schedule contracts

`eval/run_pipeline_schedule_eval.py` replays each seeded family under
both schedules: a balanced 4 stage pipeline, 8 stages with many
microbatches, 8 stages with too few microbatches, backward heavy
stages at 3 seconds against 1 second forwards, and one straggler stage
at twice the task seconds, 10 scenarios per family at seed 42 with
seeded microbatch counts around each shape. Shapes are scenario
inputs, not measurements from a training run. Activation bytes are
1 MiB per microbatch per stage. The contract bounds bubble fraction
at 0.30 and peak in flight microbatches at 8. A second seeded pass
injects one named fault at a time into a clean 1F1B trace.

Results for seed 42, 10 scenarios per family:

| Family | Stages | Makespan GPipe | Makespan 1F1B | Bubble GPipe | Bubble 1F1B | Peak in flight GPipe | Peak in flight 1F1B | Chosen 1F1B | Chosen none |
|---|---|---|---|---|---|---|---|---|---|
| balanced_small | 4 | 34.2000 | 34.2000 | 0.2681 | 0.2681 | 8.4000 | 4.0000 | 0.8000 | 0.2000 |
| many_microbatches | 8 | 212.4000 | 212.4000 | 0.0989 | 0.0989 | 63.8000 | 8.0000 | 1.0000 | 0.0000 |
| few_microbatches | 8 | 33.0000 | 33.0000 | 0.6407 | 0.6407 | 4.0000 | 4.0000 | 0.0000 | 1.0000 |
| backward_heavy | 4 | 77.6000 | 77.6000 | 0.1552 | 0.1552 | 16.4000 | 4.0000 | 1.0000 | 0.0000 |
| straggler_stage | 4 | 105.0000 | 110.0000 | 0.4290 | 0.4548 | 16.0000 | 4.0000 | 0.0000 | 1.0000 |

Seeded fault injection, fraction of traces the audit failed and
fraction naming the expected kind: clean 0.0000 failed, and stage
overlap, forward dependency, backward dependency, duplicate task,
missing task, unknown stage, unknown microbatch, duration mismatch,
invalid interval, in flight cap exceeded, and GPipe order each 1.0000
failed and 1.0000 naming the expected kind.

Read the few microbatches row first. Four microbatches cannot fill
eight stages under either schedule, bubble sits at 0.6407, and the
contract chooses none in every scenario: the fix is more microbatches
or fewer stages, not a different interleaving. In the uniform families
both schedules shared a makespan to four decimal places, so the choice
was decided on memory, where 1F1B held the peak at the stage cap while
GPipe held every microbatch. The straggler row is the honest counter
case: under this greedy planner 1F1B paid 5 extra seconds of makespan
for its lower peak, and neither schedule passed the bubble bound.
Fault injection is synthetic corruption of the record, not an
observation from a training cluster, and detection means the audit
named the finding in a trace that recorded the fault. Nothing ran on
a GPU, and the module says so.

## Evaluation: expert parallel all to all contracts

`eval/run_expert_parallel_eval.py` replays each seeded family under all
three policies: balanced routing, one hot expert taking 60 percent of
first choices, routing concentrated on the experts of one rank, a tight
0.75 capacity factor under balanced routing, and a wider 8 rank, 64
expert shape, 10 scenarios per family at seed 42 with two chosen
experts per token and home ranks rotating evenly. Shapes are scenario
inputs, not measurements from a serving run. Slot bytes are 4 KiB. The
contract bounds dropped fraction at 0.10 and rank imbalance at 1.60. A
second seeded pass injects one named fault at a time into clean
dispatch, combine, and drop records from a hot expert snapshot.

Results for seed 42, 10 scenarios per family:

| Family | Ranks | Experts | Dropped drop | Dropped reroute | Rank imbalance unbounded | Rank imbalance drop | Rank imbalance reroute | Remote reroute | Chosen reroute | Chosen none |
|---|---|---|---|---|---|---|---|---|---|---|
| balanced | 4 | 16 | 0.0066 | 0.0000 | 1.1000 | 1.0773 | 1.0781 | 0.7471 | 0.7000 | 0.0000 |
| hot_expert | 4 | 16 | 0.3512 | 0.0000 | 2.1750 | 0.7703 | 1.0570 | 0.7516 | 1.0000 | 0.0000 |
| hot_rank | 4 | 16 | 0.3988 | 0.0000 | 2.8453 | 1.2500 | 1.2500 | 0.7434 | 1.0000 | 0.0000 |
| tight_capacity | 4 | 16 | 0.2527 | 0.2500 | 1.0789 | 0.7500 | 0.7500 | 0.7552 | 0.0000 | 0.0000 |
| wide | 8 | 64 | 0.0221 | 0.0000 | 1.1328 | 1.0820 | 1.0906 | 0.8706 | 0.9000 | 0.0000 |

Seeded fault injection, fraction of traces the audit failed and
fraction naming the expected kind: clean 0.0000 failed, and capacity
exceeded, duplicate combine, duplicate dispatch, duplicate drop, false
drop, missing combine, missing dispatch, send receive asymmetry,
silent drop, unexpected combine, unexpected dispatch, unknown expert,
unknown rank, unknown token, wrong destination, and wrong source each
1.0000 failed and 1.0000 naming the expected kind.

Read the tight capacity row first. At a 0.75 capacity factor the total
expert buffer holds three quarters of the desired slots, so both
capacity policies drop about a quarter of slots and rerouting buys
nothing: the fix is capacity or fewer slots, not a smarter overflow
rule, and unbounded dispatch was chosen in every scenario because its
rank imbalance stayed inside the bound. Where capacity exists but
routing concentrates, the hot expert and hot rank rows, rerouting held
drops at zero and rank imbalance near or under the cap while dropping
lost a third or more of slots. Fault injection is synthetic corruption
of the record, not an observation from a cluster, and detection means
the audit named the finding in a trace that recorded the fault.
Nothing ran on a GPU, and the module says so.

## Evaluation: gradient accumulation and loss scale contracts

`eval/run_grad_accum_eval.py` replays each seeded family under all
four weighting policies: uniform token counts, variable packed
lengths, a short final microbatch, actual tokens far below the nominal
divisor, and an overflow burst under the loss scaler, 10 scenarios per
family at seed 42 with eight microbatches per group and 40 declared
steps. Shapes are scenario inputs, not measurements from a training
run. Mean loss falls as token count rises in the variable families, so
weighting bias has a direction to measure. The contract bounds token
weight distortion at 1.25, loss bias at 0.02, and total weight
deviation at 0.05. A second seeded pass injects one named fault at a
time into clean recorded optimizer steps.

Results for seed 42, 10 scenarios per family:

| Family | Distortion equal | Distortion token | Loss bias equal | Total weight nominal | Skipped | Final scale | Chosen token | Chosen none |
|---|---|---|---|---|---|---|---|---|
| uniform | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 0.0250 | 4096.0 | 0.0000 | 0.0000 |
| variable_length | 13.6000 | 1.0000 | 0.9393 | 0.7641 | 0.0250 | 4096.0 | 1.0000 | 0.0000 |
| short_tail | 8.0000 | 1.0000 | 0.3765 | 0.8906 | 0.0250 | 4096.0 | 1.0000 | 0.0000 |
| nominal_mismatch | 1.9333 | 1.0000 | 0.1035 | 0.3609 | 0.0250 | 4096.0 | 1.0000 | 0.0000 |
| overflow_burst | 2.9000 | 1.0000 | 0.1006 | 0.9437 | 0.2000 | 8.0 | 1.0000 | 0.0000 |

Seeded fault injection, fraction of traces the audit failed and
fraction naming the expected kind: clean 0.0000 failed, and applied on
overflow, duplicate step, missing step, overflow mismatch, scale out
of bounds, skipped without overflow, unknown step, wrong microbatch
count, wrong scale after, wrong scale before, wrong token total, and
wrong weight total each 1.0000 failed and 1.0000 naming the expected
kind.

Read the uniform row first. When every microbatch carries the nominal
token count, all four policies coincide, distortion sits at 1.0000,
and the tie break keeps the earlier equal microbatch policy, which is
why chosen token reads 0.0000 there: the weighting rule only matters
when token counts vary. Where they vary, equal weighting distorts per
token weight by the token count ratio and biases the loss toward short
microbatches, and the nominal divisor trades that distortion for total
weight drift. Fault injection is synthetic corruption of the record,
not an observation from a training cluster, and detection means the
audit named the finding in a trace that recorded the fault. Nothing
ran on a GPU, and the module says so.

## Evaluation: data parallel gradient bucket contracts

`eval/run_ddp_buckets_eval.py` replays each seeded family under all
four policies: uniform layers whose gradients become ready in
reverse registration order, two interleaved branches where the large
parameters are ready early and the small ones late, many small
parameters whose gradients bunch near the end of backward, a
conditional branch unused on some ranks with detection on, and one
large embedding whose gradient arrives late, 10 scenarios per family
at seed 42 on 4 ranks with an 8 MiB bucket cap, 2 GB/s declared
bandwidth, and 100 microseconds of latency per collective. Shapes
are scenario inputs, not measurements from a training run. The
contract bounds exposed communication at 0.010 seconds, blocked
buckets at zero, and bucket count at 20. A second seeded pass
injects one named fault at a time into clean recorded bucket
launches.

Results for seed 42, 10 scenarios per family:

| Family | Exposed reverse | Exposed ready | Exposed single | Exposed per param | Buckets ready | Chosen ready | Chosen none |
|---|---|---|---|---|---|---|---|
| uniform_layers | 0.0038 | 0.0038 | 0.0736 | 0.0029 | 15.1 | 0.0000 | 0.0000 |
| skewed_ready | 0.0609 | 0.0097 | 0.0756 | 0.0061 | 15.0 | 0.6000 | 0.4000 |
| many_small | 0.0034 | 0.0034 | 0.0034 | 0.0036 | 1.0 | 0.0000 | 0.0000 |
| unused_branch | 0.0176 | 0.0176 | 0.0750 | 0.0164 | 16.0 | 0.0000 | 1.0000 |
| large_embedding | 0.0506 | 0.0506 | 0.1204 | 0.0506 | 15.5 | 0.0000 | 1.0000 |

Seeded fault injection, fraction of traces the audit failed and
fraction naming the expected kind: clean 0.0000 failed, and
duplicate launch, duplicate sequence, launched blocked bucket,
missing launch, order mismatch, premature launch, sequence gap,
unknown bucket, unknown rank, and wrong bytes each 1.0000 failed
and 1.0000 naming the expected kind.

Read the skewed row first. When large early gradients are paired
with small late ones, reverse registration buckets cannot launch
until backward is nearly done and exposed communication reaches
0.0609 seconds, close to the single bucket figure, while ready
order grouping cuts it to 0.0097. The uniform row is the control:
reverse registration already matches ready order there and the two
policies tie, so the rebuild only pays when the approximation is
wrong. Many small parameters show the other end of the trade, where
120 per parameter collectives expose slightly more than one bucket
once latency is charged, and the bucket count bound excludes them
anyway. The unused branch and large embedding rows chose nothing in
every scenario: detection unblocks the step but marks unused
parameters ready at the end of backward, and no layout starts the
embedding collective before its gradient exists, so both need a
model or schedule change rather than a bucket rule. Fault injection
is synthetic corruption of the record, not an observation from a
cluster, and detection means the audit named the finding in a trace
that recorded the fault. Nothing ran on a GPU, and the module says
so.

## Evaluation: fully sharded data parallel contracts

`eval/run_fsdp_shard_eval.py` replays each seeded family under all
four layouts: uniform layers with enough compute to hide gathers,
compute light layers where gathers cannot hide, many small units
where per collective latency dominates, one large embedding whose
gathered buffer spikes the transient peak, and parameter heavy
units with a small declared optimizer state, 10 scenarios per
family at seed 42 on 8 ranks with a hybrid group of 4, 10 GB/s
declared bandwidth, 20 microseconds of latency per collective
(50 for many small units), prefetch depth 1, and resharding after
forward. Shapes are scenario inputs, not measurements from a
training run. The contract bounds peak bytes per rank at 600 MiB
and exposed communication at 0.010 seconds. A second seeded pass
injects one named fault at a time into clean recorded collective
completions.

Results for seed 42, 10 scenarios per family:

| Family | Peak full MB | Step no shard | Step shard grad op | Step full | Step hybrid | Exposed full | Chosen full | Chosen hybrid | Chosen none |
|---|---|---|---|---|---|---|---|---|---|
| uniform_layers | 515.9 | 0.2911 | 0.2897 | 0.2925 | 0.2923 | 0.0043 | 1.0000 | 0.0000 | 0.0000 |
| compute_light | 516.2 | 0.0806 | 0.0470 | 0.1026 | 0.0983 | 0.0665 | 0.0000 | 0.0000 | 1.0000 |
| many_small_units | 80.7 | 0.1202 | 0.1201 | 0.1203 | 0.1204 | 0.0003 | 0.0000 | 0.0000 | 0.0000 |
| large_embedding | 1037.8 | 0.2451 | 0.2093 | 0.2759 | 0.2708 | 0.1024 | 0.0000 | 0.0000 | 1.0000 |
| param_heavy | 364.2 | 0.2916 | 0.2895 | 0.2937 | 0.2934 | 0.0063 | 0.0000 | 1.0000 | 0.0000 |

Seeded fault injection, fraction of traces the audit failed and
fraction naming the expected kind: clean 0.0000 failed, and
duplicate event, duplicate sequence, late gather, missing event,
order mismatch, out of order phase, premature gradient
communication, sequence gap, unexpected phase, unknown rank,
unknown unit, and wrong bytes each 1.0000 failed and 1.0000 naming
the expected kind.

Read the uniform and compute light rows together. The same units
fit only under full sharding in both, but uniform compute hides
the gathers and the step penalty over the fastest layout is under
one percent, while compute light layers expose 0.0665 seconds and
nothing passes: sharding is a memory decision only when compute
per gathered byte is high enough to hide the gather. Many small
units chose shard grad op in every scenario, because it fits the
cap without paying two gathers per unit. Parameter heavy units
chose hybrid in every scenario, the one shape where replicated
parameters are the binding term and a group of 4 already fits.
The large embedding row chose nothing: one unit that large needs
its own layout decision, such as keeping it replicated or split,
rather than a global rule. Fault injection is synthetic corruption
of the record, not an observation from a cluster, and detection
means the audit named the finding in a trace that recorded the
fault. Nothing ran on a GPU, and the module says so.

## Evaluation: context parallel ring attention contracts

`eval/run_context_parallel_eval.py` replays each seeded family
under all three cuts: a long causal context, a shorter causal
context on four ranks, a sequence length that does not divide by
the degree, a non causal encoder shape, and a slow link shape, 10
scenarios per family at seed 42 with declared compute and
bandwidth jittered by up to five percent. Shapes are scenario
inputs, not measurements from a cluster. The contract bounds
causal imbalance at 1.35 and masked steps at zero. A second seeded
pass injects one named fault at a time into clean recorded ring
steps and merges.

Results for seed 42, 10 scenarios per family:

| Family | Imbalance contiguous | Imbalance zigzag | Imbalance striped | Masked steps contiguous | Step chosen | Step contiguous | Exposed chosen | Chosen |
|---|---|---|---|---|---|---|---|---|
| long_causal | 1.875 | 1.000 | 1.050 | 28.0 | 0.0864 | 0.1313 | 0.0176 | zigzag 10/10 |
| short_causal | 1.750 | 1.000 | 1.136 | 6.0 | 0.0092 | 0.0096 | 0.0070 | zigzag 10/10 |
| uneven_seq | 1.875 | 1.000 | 1.058 | 28.0 | 0.0637 | 0.0779 | 0.0239 | zigzag 10/10 |
| noncausal_encoder | 1.000 | 1.000 | 1.059 | 0.0 | 0.0207 | 0.0207 | 0.0124 | contiguous 10/10 |
| slow_link | 1.875 | 1.000 | 1.048 | 28.0 | 0.6046 | 0.6132 | 0.5352 | zigzag 10/10 |

Seeded fault injection detected 160 of 160 trials: clean records
passed, and duplicate step, duplicate merge, empty merge
partials, masked step pairs, merge logsumexp mismatch, merge
output mismatch, missing step, position offset reset, unknown
merge rank, unknown rank, unknown step, wrong first position,
wrong kv rank, wrong pairs, and wrong sent bytes each failed and
named the expected kind in every scenario.

Read the long causal and non causal rows together. The same
contract that rejects a contiguous cut for causal attention,
imbalance 1.875 and 28 masked steps, picks it for the encoder
shape, where nothing is masked and range overhead is the only
difference between cuts. The slow link row is the honest bound on
the whole idea: zigzag still wins, but exposed communication is
0.5352 of the 0.6046 second step, so the cut is no longer the
problem. Fault injection is synthetic corruption of the record,
not an observation from a cluster, and detection means the audit
named the finding in a trace that recorded the fault. Nothing ran
on a GPU, and the module says so.

## Evaluation: activation checkpointing contracts

`eval/run_activation_checkpoint_eval.py` replays each seeded
family under all six policies: a large stack that only fits a
peak budget with checkpointing, a small stack where saving
everything already fits, an attention heavy stack where selective
recompute drops most saved bytes cheaply, a heterogeneous stack
where the square root segment length misses the peak budget, and
a stack whose boundary tensors are nearly as large as everything
a layer saves, 10 scenarios per family at seed 42 with declared
layer sizes and compute rate jittered by up to five percent.
Shapes are scenario inputs, not measurements from a training
run. Each family carries its own contract. A second seeded pass
injects one named fault at a time into clean recorded layers.

Results for seed 42, 10 scenarios per family:

| Family | Peak chosen GB | Peak none GB | Step chosen | Step none | Recompute | Memory saved | Chosen |
|---|---|---|---|---|---|---|---|
| memory_bound_large | 42.05 | 71.96 | 19.6542 | 14.7204 | 0.333 | 0.936 | uniform_selective 10/10 |
| compute_bound_small | 11.22 | 11.22 | 0.3590 | 0.3590 | 0.000 | 0.000 | none 10/10 |
| selective_attention_heavy | 46.61 | 71.48 | 14.8665 | 14.5441 | 0.017 | 0.790 | selective 10/10 |
| heterogeneous_layers | 32.64 | 49.36 | 11.6220 | 8.6670 | 0.333 | 0.864 | uniform_optimal 10/10 |
| boundary_expensive | 47.06 | 72.18 | 19.2864 | 14.4445 | 0.333 | 0.781 | uniform 10/10 |

Seeded fault injection detected 130 of 130 trials: clean records
passed, and double recompute, duplicate layer, missing boundary,
missing layer, missing recompute, random state not saved, saved
interior activations, unexpected boundary, unexpected recompute,
unknown layer, wrong recompute flops, and wrong saved bytes each
failed and named the expected kind in every scenario.

Read the memory bound and compute bound rows together. The same
planner that spends a third more compute to fit a peak budget
refuses to spend anything when saving everything already fits,
and the selective row shows the middle ground: most of the
memory saving for a recompute fraction of 0.017 instead of
0.333, which is why the contract bounds both quantities instead
of letting either one decide alone. Fault injection is synthetic
corruption of the record, not an observation from a training
cluster, and detection means the audit named the finding in a
trace that recorded the fault. Nothing ran on a GPU, and the
module says so.

## Evaluation: learning rate schedule contracts

`eval/run_lr_schedule_eval.py` replays each seeded
family under all six policies: a long pretrain that
wants cosine decay spending a fifth of its steps near
peak, a short fine tune that wants linear decay to zero
without lingering near peak, a continual pretrain that
wants a wsd plateau a later decay can branch from, a
transformer style run whose inverse square root decay
is still well above zero at the end, a fine tune that
wants the low area of exponential decay to its floor,
and a short run that deliberately never anneals, 10
scenarios per family at seed 42 with peak rate and
warmup length jittered by up to five percent. Shapes
are scenario inputs, not measurements from a training
run. Each family carries its own contract. A second
seeded pass injects one named fault at a time into
clean recorded steps.

Results for seed 42, 10 scenarios per family:

| Family | Area chosen | Final ratio | Steps at peak | Above ninety | Chosen |
|---|---|---|---|---|---|
| long_pretrain_cosine | 0.548 | 0.100 | 1 | 0.211 | cosine 10/10 |
| short_finetune_linear | 0.500 | 0.000 | 1 | 0.100 | linear 10/10 |
| wsd_continual_pretrain | 0.885 | 0.050 | 7605 | 0.785 | wsd 10/10 |
| inverse_sqrt_transformer | 0.372 | 0.223 | 1 | 0.017 | inverse_sqrt 10/10 |
| exponential_decay_finetune | 0.396 | 0.100 | 1 | 0.048 | exponential 10/10 |
| constant_no_anneal | 0.975 | 1.000 | 951 | 0.955 | constant 10/10 |

Seeded fault injection detected 150 of 150 trials: clean
records passed, and decay without warmup offset,
duplicate step, final not at min, learning rate above
peak, learning rate below min, missing step, off by
one step, phase mismatch, stable phase drift, tokens
mismatch, unknown step, warmup peak early, wrong
learning rate, and zero floor instead of min each
failed and named the expected kind in every scenario.

Read the cosine and linear rows together. The two
shapes spend the same total area, so an area bound
alone cannot tell them apart; the fraction of steps
above ninety percent of peak is what separates a decay
that lingers near peak from one that leaves it at once,
which is why the contract bounds both quantities. The
wsd row is the opposite trade, most of the run at peak
in exchange for a short final decay, and the inverse
square root row shows a schedule that is still at
0.223 of peak when the run ends. Fault injection is
synthetic corruption of the record, not an observation
from a training cluster, and detection means the audit
named the finding in a trace that recorded the fault.
Nothing trained, and the module says so.

## Evaluation: sequence packing contracts

`eval/run_sequence_packing_eval.py` replays each seeded
family under all six policies: short documents under a
zero contamination contract, a streaming loader holding
one sequence open in declared order, a two size mix
under a bin probe budget, medium documents packed in
declared order, the same medium mix packed offline
longest first, and a concatenated stream under a near
zero padding cap, 10 scenarios per family at seed 42
with document lengths redrawn per scenario. Shapes are
scenario inputs, not measurements from a training run.
Each family carries its own contract. A second seeded
pass injects one named fault at a time into clean
recorded packed sequences, and a third runs clean near
misses next to those faults.

Results for seed 42, 10 scenarios per family:

| Family | Padding chosen | Sequences | Contaminated | Split | Probes | Chosen |
|---|---|---|---|---|---|---|
| isolated_padded_baseline | 0.800 | 300 | 0.000 | 0 | 0.0 | one_per_sequence 10/10 |
| streaming_next_fit | 0.122 | 68 | 0.729 | 0 | 1.0 | next_fit 10/10 |
| first_fit_probe_budget | 0.059 | 60 | 0.396 | 0 | 30.0 | first_fit 10/10 |
| best_fit_tight_packing | 0.080 | 160 | 0.305 | 0 | 76.0 | best_fit 10/10 |
| decreasing_offline_packing | 0.020 | 148 | 0.338 | 0 | 71.9 | first_fit_decreasing 10/10 |
| concatenate_zero_padding | 0.003 | 149 | 0.715 | 147 | 0.0 | concatenate_split 10/10 |

Seeded fault injection detected 200 of 200 trials: clean
records passed, and cross document attention, duplicate
sequence index, duplicate tokens, empty sequence,
invalid segment, invalid sequence index, missing
document, missing tokens, offset mismatch, padding
labels unmasked, padding mismatch, position not reset,
segment beyond document, separator missing, sequence
overflow, split not allowed, spurious separator,
truncated document, and unknown document each failed
and named the expected kind in every scenario. Clean
near misses ran 60 of 60 as expected with no false
positives: an exact fit full sequence with the padding
label flag false, single document sequences with the
position and attention flags false or unrecorded, a
split document with its separator only on the final
segment, zero separator packing, and partial records
reading unknown.

Read the first and last rows together. Isolation
without mask support costs 0.800 padding, and near zero
padding costs 147 split documents with 0.715 of tokens
sitting after a different document, so the contract has
to bound padding, splits, and contamination together
before any one number means anything. The middle rows
are the operating points between them, and the probe
column is the packing cost itself: best fit examines
every open sequence for every document, which is why
the two size family can separate it from first fit on
search cost while both pack identically. Fault
injection is synthetic corruption of the record, not an
observation from a training cluster, and detection
means the audit named the finding in a trace that
recorded the fault. Nothing trained, and the module
says so.

## Evaluation: gradient clipping contracts

`eval/run_grad_clip_eval.py` replays each seeded family
under all five policies: a trusted step the contract
demands survive almost whole, a spike under a pool cap
with the direction required preserved, twenty moderate
tensors under a per tensor cap, outlier elements under
a largest element bound, small weights under an update
to weight ratio bound, and excluded bias and norm
tensors outside the pool a global cap governs, 10
scenarios per family at seed 42 with gradient norms
redrawn per scenario. Shapes are scenario inputs, not
measurements from a training run. Each family carries
its own contract. A second seeded pass injects one
named fault at a time into clean recorded clipping
steps, and a third runs clean near misses next to those
faults.

Results for seed 42, 10 scenarios per family:

| Family | Retained chosen | Cosine | Total after | Clipped | Chosen |
|---|---|---|---|---|---|
| trusted_step_no_clip | 1.000 | 1.000 | 1.729 | 0.0 | no_clip 10/10 |
| global_direction_preserved | 0.049 | 1.000 | 1.000 | 9.0 | global_norm 10/10 |
| per_tensor_spike_isolation | 0.497 | 0.998 | 4.472 | 20.0 | per_tensor_norm 10/10 |
| value_outlier_clamp | 0.708 | 0.741 | 4.905 | 6.0 | value 10/10 |
| adaptive_update_ratio | 0.166 | 0.948 | 1.077 | 6.0 | adaptive 10/10 |
| excluded_pool_cap | 0.735 | 0.790 | 11.226 | 5.0 | global_norm 10/10 |

Seeded fault injection detected 150 of 150 trials: clean
records passed, and clipped flag mismatch, coefficient
mismatch, cosine mismatch, duplicate tensor, excluded
tensor clipped, max abs above clamp, max abs mismatch,
missing tensor, norm above cap, norm after mismatch,
norm before mismatch, scaled up, total mismatch, and
unknown tensor each failed and named the expected kind
in every scenario. Clean near misses ran 60 of 60 as
expected with no false positives: a pool exactly at the
cap, a zero gradient tensor, an excluded tensor far
above the cap left unscaled, a norm after left
unrecorded reading unknown, a largest element exactly
at the clamp, and coefficients left unrecorded where
the norms still grade the step.

Read the second and last rows together. The same global
policy that preserves direction exactly at retained
0.049 leaves a total norm after of 11.226 when excluded
tensors carry most of the gradient, because the cap
governs the pool it was computed over and nothing else,
so a contract has to bound the pool, the total, and the
excluded share together before one number means
anything. The middle rows are the trade each other
policy makes: per tensor caps retain more and let the
total grow with the tensor count, value clamping
retains the most under a largest element bound and
rotates the direction the most, and adaptive clipping
is the only policy that bounds the update against the
weight it lands on. Fault injection is synthetic
corruption of the record, not an observation from a
training cluster, and detection means the audit named
the finding in a trace that recorded the fault. Nothing
trained, and the module says so.

## Project layout

```
agent_loop_runtime/
  runtime.py      loop, stopping criteria, checkpoint and resume
  tools.py        tool registry and schema validation
  budgets.py      step, token, cost, and time budgets, deadline
                  propagation policy and slice grants
  guardrails.py   allowlist, retries, circuit breaker, rate
                  limiting, loop and no-progress detection
  fallbacks.py    graceful degradation fallback chains
  prompt_cache.py prompt prefix cache planning and accounting
  kv_capacity.py  KV cache capacity, admission, precision choice
  speculative.py  speculative decoding acceptance contracts,
                  break-even and draft length choice, adaptive
                  draft length controller
  chunked_prefill.py
                  chunked prefill scheduling, latency
                  contracts, token budget choice
  preemption.py   KV cache preemption recovery contracts,
                  recompute versus swap break-even,
                  anti-thrash resume guard
  adapter_swap.py LoRA adapter swap contracts, residency
                  policies, second-touch admission, pinning
  prefix_reuse.py prefix KV cache reuse safety contracts,
                  tenant isolation, stale and expired reuse,
                  eviction attribution
  batch_fairness.py
                  continuous batching admission fairness
                  contracts, overtake accounting, aging
                  promotion bound
  kv_transfer.py  prefill and decode disaggregation KV
                  transfer contracts, link queue policies,
                  recompute break-even
  paged_blocks.py paged attention block table copy-on-write
                  fork contracts, reference counting,
                  atomic allocation, corruption audit
  prefix_routing.py
                  prefix-aware request routing contracts,
                  cache affinity with a backlog bound,
                  stale router view accounting
  grammar_decoding.py
                  grammar constrained decoding contracts,
                  token masking, budget aware viability
                  pruning, dead end accounting
  kv_quant.py     KV cache quantization scale and rounding
                  contracts, outlier channel and token
                  accounting, clipping accounting
  kv_eviction.py  attention sink and sliding window KV
                  eviction contracts, heavy hitter and
                  hybrid policies, retained mass accounting
  idempotency.py  tool call idempotency and replay guard
                  contracts, exact call fingerprints, lease
                  takeover, execution log verification
  moe_routing.py  mixture of experts routing and capacity
                  contracts, token dropping and rerouting,
                  expert choice, auxiliary loss accounting
  tp_shard.py     tensor parallel KV shard consistency
                  contracts, uneven, padded, and replicated
                  head shards, rank report verification
  kv_offload.py   KV cache tiered offloading contracts,
                  GPU, CPU, and disk residency state
                  machine, verified restore, eviction order
  pipeline_schedule.py
                  pipeline parallel microbatch schedule
                  contracts, GPipe and 1F1B planning,
                  bubble and peak activation accounting,
                  recorded trace audit
  expert_parallel.py
                  expert parallel all to all routing
                  contracts, capacity dropping and
                  rerouting, send and receive symmetry,
                  dispatch and combine audit
  grad_accum.py   gradient accumulation weighting and
                  dynamic loss scale contracts, token
                  weight distortion, total weight drift,
                  scaler growth and backoff, recorded
                  optimizer step audit
  ddp_buckets.py  data parallel gradient bucket
                  contracts, reverse registration and
                  ready order layouts, unused parameter
                  blocking, exposed communication,
                  recorded bucket launch audit
  fsdp_shard.py   fully sharded data parallel
                  contracts, replicated, gradient and
                  optimizer sharded, full shard, and
                  hybrid shard layouts, gathered
                  buffer transient and prefetch depth
                  accounting, reshard tradeoffs,
                  recorded collective audit
  context_parallel.py
                  context parallel ring attention
                  contracts, contiguous, zigzag, and
                  striped sequence cuts, causal pair
                  imbalance, masked step and exposed
                  forwarding accounting, online softmax
                  partial merge, recorded ring audit
  activation_checkpoint.py
                  activation checkpointing contracts,
                  selective, full, uniform, and peak
                  optimal segment policies, boundary and
                  rematerialisation peak accounting,
                  recompute and memory saved contracts,
                  recorded layer audit
  lr_schedule.py  learning rate schedule contracts,
                  constant, cosine, linear, exponential,
                  inverse square root, and warmup
                  stable decay policies, area and
                  plateau accounting, recorded step
                  audit with named schedule bugs
  sequence_packing.py
                  sequence packing contracts, one per
                  sequence, next fit, first fit, best
                  fit, first fit decreasing, and
                  concatenate split policies, padding,
                  split, contamination, open sequence
                  and probe accounting, recorded
                  packed sequence audit
  grad_clip.py    gradient clipping contracts, no clip,
                  global norm, per tensor norm, value
                  clamp, and adaptive policies, pool
                  versus total norm, retained fraction
                  and direction cosine accounting,
                  excluded tensor handling, recorded
                  step audit
  errors.py       failure taxonomy
  trace.py        trace recording and replay
  mock_model.py   deterministic mock and scripted models
  examples.py     data cleaning, research, ticket triage
  evaluation.py   seeded loop versus single-shot eval
  loop_detection_eval.py  seeded near-duplicate detection eval
  circuit_breaker_eval.py  seeded circuit breaker eval
  circuit_backoff_eval.py  seeded cooldown backoff eval
  rate_limit_eval.py       seeded rate limit eval
  deadline_eval.py         seeded deadline propagation eval
  fallback_eval.py         seeded fallback chain eval
  prompt_cache_eval.py     seeded prefix cache planning eval
  kv_capacity_eval.py      seeded KV cache admission eval
  speculative_eval.py      seeded speculative decoding eval
  chunked_prefill_eval.py  seeded chunked prefill eval
  preemption_eval.py  seeded preemption recovery eval
  adapter_swap_eval.py seeded adapter swap eval
  prefix_reuse_eval.py seeded prefix reuse safety eval
  batch_fairness_eval.py
                  seeded batch fairness eval
  kv_transfer_eval.py
                  seeded KV transfer eval
  paged_blocks_eval.py
                  seeded paged block fork eval
  prefix_routing_eval.py
                  seeded prefix routing eval
  grammar_decoding_eval.py
                  seeded grammar decoding eval
  kv_quant_eval.py
                  seeded KV quantization eval
  kv_eviction_eval.py
                  seeded KV eviction eval
  idempotency_eval.py
                  seeded idempotency policy eval
  moe_routing_eval.py
                  seeded mixture of experts routing eval
  tp_shard_eval.py
                  seeded tensor parallel KV shard eval
  kv_offload_eval.py
                  seeded KV cache tiered offloading eval
  pipeline_schedule_eval.py
                  seeded pipeline schedule eval
  expert_parallel_eval.py
                  seeded expert parallel all to all eval
  grad_accum_eval.py
                  seeded gradient accumulation and loss
                  scale eval
  ddp_buckets_eval.py
                  seeded data parallel gradient bucket
                  eval
  fsdp_shard_eval.py
                  seeded fully sharded data parallel
                  eval
  context_parallel_eval.py
                  seeded context parallel ring
                  attention eval
  activation_checkpoint_eval.py
                  seeded activation checkpointing eval
  lr_schedule_eval.py
                  seeded learning rate schedule eval
  sequence_packing_eval.py
                  seeded sequence packing eval
  grad_clip_eval.py
                  seeded gradient clipping eval
examples/run_examples.py
examples/run_rate_limit_example.py
examples/run_deadline_example.py
examples/run_fallback_example.py
eval/run_eval.py
eval/run_loop_detection_eval.py
eval/run_circuit_breaker_eval.py
eval/run_circuit_backoff_eval.py
eval/run_rate_limit_eval.py
eval/run_deadline_eval.py
eval/run_fallback_eval.py
eval/run_prompt_cache_eval.py
eval/run_kv_capacity_eval.py
examples/run_kv_capacity_example.py
eval/run_speculative_eval.py
examples/run_speculative_example.py
eval/run_chunked_prefill_eval.py
examples/run_chunked_prefill_example.py
eval/run_preemption_eval.py
examples/run_preemption_example.py
eval/run_adapter_swap_eval.py
examples/run_adapter_swap_example.py
eval/run_prefix_reuse_eval.py
examples/run_prefix_reuse_example.py
eval/run_batch_fairness_eval.py
examples/run_batch_fairness_example.py
eval/run_kv_transfer_eval.py
examples/run_kv_transfer_example.py
eval/run_paged_blocks_eval.py
examples/run_paged_blocks_example.py
eval/run_prefix_routing_eval.py
examples/run_prefix_routing_example.py
eval/run_grammar_decoding_eval.py
examples/run_grammar_decoding_example.py
eval/run_kv_quant_eval.py
examples/run_kv_quant_example.py
eval/run_kv_eviction_eval.py
examples/run_kv_eviction_example.py
eval/run_idempotency_eval.py
examples/run_idempotency_example.py
eval/run_moe_routing_eval.py
examples/run_moe_routing_example.py
eval/run_tp_shard_eval.py
examples/run_tp_shard_example.py
eval/run_kv_offload_eval.py
examples/run_kv_offload_example.py
eval/run_pipeline_schedule_eval.py
examples/run_pipeline_schedule_example.py
eval/run_expert_parallel_eval.py
examples/run_expert_parallel_example.py
eval/run_grad_accum_eval.py
examples/run_grad_accum_example.py
eval/run_ddp_buckets_eval.py
examples/run_ddp_buckets_example.py
eval/run_fsdp_shard_eval.py
examples/run_fsdp_shard_example.py
eval/run_context_parallel_eval.py
examples/run_context_parallel_example.py
eval/run_activation_checkpoint_eval.py
examples/run_activation_checkpoint_example.py
eval/run_lr_schedule_eval.py
examples/run_lr_schedule_example.py
eval/run_sequence_packing_eval.py
examples/run_sequence_packing_example.py
eval/run_grad_clip_eval.py
examples/run_grad_clip_example.py
tests/            unittest suite, no third-party packages
```

## Limitations

- Gradient clipping planning is accounting over declared
  tensor norms, not a training measurement. It cannot
  say whether a cap suits the model, the batch, or the
  loss scale, and retained fraction and direction cosine
  are not quality predictions. One cap set covers the
  whole declaration, with no per layer caps, gradient
  centralisation, privacy noise, or clipping inside a
  sharded optimizer step. Value clamping is exact only
  over a declared absolute value histogram, and the
  audit checks recorded norms, coefficients, and flags
  against the declared policy, not gradients a run
  clipped differently from its records.
- Sequence packing planning is accounting over declared
  document lengths, not a training measurement. It
  cannot say whether documents should share a sequence,
  whether the separator is the right token, or whether
  a split document still teaches anything, and padding
  fraction is not a quality or throughput prediction.
  One sequence length and separator rule cover the whole
  declaration, with no curriculum order, length grouped
  batches, per source rules, or packing across data
  parallel ranks. Probe counts describe the stated open
  sequence search, not an indexed implementation, and
  the audit checks recorded segments, offsets, and
  flags, not a mask or label set a run built differently
  from its records.
- Learning rate schedule planning is accounting over a
  declared schedule shape, not a training measurement.
  It cannot say whether the peak, warmup length, or
  decay shape suits the model, batch size, or data, and
  area under the curve is not a quality prediction. One
  schedule covers the whole run, with no per parameter
  group multipliers, restarts, cyclic schedules, loss
  spike interventions, or validation driven changes.
  The step convention is one indexed optimizer steps
  with the last warmup step at peak, so a framework
  that steps the scheduler before the optimizer reads
  as off by one. Tokens per step is one declared
  figure, skipped when not declared, and the audit
  checks recorded rates against the declared policy,
  not rates applied through an undeclared multiplier.
- Activation checkpointing planning is accounting over
  declared layer sizes and flop counts, not a training
  measurement. The peak holds every boundary while the
  largest segment rematerialises, selective recompute is
  one declared subset per layer with no per operator
  choice, backward flops default to twice forward, and
  the audit checks random state was recorded as saved,
  not that the restored state or the recomputed
  activations were right. Allocator reuse, saved tensor
  compression, and activation offloading are out of
  scope.
- Context parallel planning is accounting over declared
  shapes and rates, not a training measurement. The
  compute rate folds head count and hardware into one
  caller number, communication is one ring link per rank
  with no topology, the schedule assumes forwarding
  overlaps the step holding the shard, and backward ring
  traffic, packed sequences, padding, and allocator reuse
  are out of scope. A first position check cannot prove
  every rotary offset inside a multi range shard is
  right.
- Fully sharded data parallel planning is accounting over
  declared unit sizes and compute times, not a training
  measurement. A unit never declared cannot be caught,
  communication is one serialized stream with a ring byte
  term and a fixed latency, with no topology, so hybrid
  sharding gets no faster intra group link unless the
  caller declares one bandwidth for the whole plan, and
  the gathered buffer model has no allocator reuse or
  fragmentation. Activation checkpointing, offloaded
  optimizer state, synchronization suppression during
  accumulation, and uneven inputs across ranks are out
  of scope.
- Data parallel bucket planning is accounting over
  declared parameter sizes and gradient ready times, not
  a training measurement. A parameter never declared
  cannot be caught, unused parameters are marked ready
  at one declared time when detection is on, and
  communication is one serialized stream with a ring
  byte term and a fixed latency, with no topology,
  hierarchical allreduce, compression, or contention.
  Synchronization suppression during accumulation and
  sharded optimizer state are out of scope.
- Gradient accumulation planning is accounting over declared
  microbatch summaries, not a training measurement. A
  microbatch never declared cannot be caught, token
  weighting is the right target only for a token mean
  objective, the scaler model is growth and backoff over
  declared overflow flags with no gradient clipping,
  unscaling order, or optimizer state, and data parallel
  gradient averaging across ranks and partial group carry
  are out of scope.
- Expert parallel planning is accounting over a declared
  route snapshot, not a live collective. A route never
  declared cannot be caught, bytes are one declared figure
  per slot with no bandwidth, latency, topology, message
  coalescing, or compute overlap model, rerouting counts
  substitute expert slots without claiming the substitute
  computes anything equivalent, and expert replication,
  shared experts, and sequence parallel token sharding are
  out of scope.
- Pipeline schedule planning is accounting under declared
  task seconds, not a training measurement. There is no
  communication time between stages, no kernel launch or
  synchronization cost, no gradient accumulation or
  optimizer step, and no variance between microbatches.
  Activation bytes are one declared figure per microbatch
  per stage, with no gradient checkpointing, activation
  offloading, or uneven layer splits. The planner is a
  greedy list scheduler with fixed priorities, and
  interleaved or zero bubble variants are out of scope.
  The audit grades a recorded trace, so consistently wrong
  recorded times cannot be caught.
- KV cache tiered offloading audit grades a recorded
  trace under a declared tier config, not a real serving
  engine. An omitted event cannot be caught, checksum
  equality is declared rather than computed over real
  tensors, one block size and one version per admission
  are assumed with no partial blocks, in place appends,
  copy on write sharing, or cold tier compression, and
  the per step byte budget is accounting rather than a
  link model, with no latency, queueing, or policy for
  choosing which block moves.
- Tensor parallel KV shard planning is accounting under a
  stated shape, not a serving measurement. Head count is
  the load proxy with no query head grouping, sequence
  skew, kernel efficiency, or collective latency modelled,
  KV bytes assume every rank holds every sequence with no
  paging, quantization, or prefix sharing, checksums catch
  disagreement between copies rather than corruption
  inside a unique head, and resharding cost plus pipeline
  and data parallel interaction are out of scope.
- Mixture of experts routing planning is accounting
  under a stated score shape, not a serving measurement.
  Gate mass retained is a proxy for quality, not task
  score, scores are fixed with no router training, noise,
  or cross layer feedback, one capacity serves every
  expert with no expert parallelism, shared experts, fine
  grained segmentation, or device limited routing, bytes
  are a caller stated per slot figure covering dispatch
  or dispatch plus combine as the caller counts it, and
  padding assumes dense expert buffers rather than
  ragged kernels.
- Idempotency holds only inside the retention window: a
  retry after TTL expiry or eviction executes again, a
  lease takeover after a crash between effect and
  `complete` can duplicate the effect unless the
  downstream system accepts the same key, and one ledger
  instance is one process, not shared storage.
- KV eviction planning is accounting under a stated mass
  shape, not a serving measurement. Retained mass is a
  proxy for quality, not perplexity or task score, mass
  aggregation across layers, heads, and steps is the
  caller's choice, position renumbering after eviction
  is not modelled, eviction is one shot over a finished
  sequence rather than streaming, and recompute, offload,
  and per layer or per head budgets are not priced.
- Grammar decoding planning is accounting under a stated
  automaton model, not a serving measurement. Whole caller
  tokens with nesting unrolled into states, fixed per step
  candidate scores that do not react to earlier picks,
  greedy choice only, score loss in caller units, and
  viability that assumes completion tokens will be offered
  later. Mask cost is allowed vocabulary fraction, not
  kernel time.
- Prefix routing planning is accounting under a stated
  replica model, not a serving measurement. One prefix
  per request matched by caller id, one fixed token rate
  and first come first served queue per replica, no
  batching, chunked prefill, or decode, backlog compared
  in queued tokens rather than seconds, a periodic
  snapshot stale view, and strict least recently used
  eviction over whole prefixes.
- Paged block fork planning is accounting under a stated
  block model, not a serving measurement. One pool, one
  block size, append only sequences, token ids standing in
  for key-value state, copy cost in tokens copied rather
  than bytes or kernel time, single threaded reference
  counts, and prefix sharing by fork only.
- KV transfer planning is accounting under a stated serial
  link model, not a serving measurement. One prefill engine
  and one nonpreemptive work-conserving link, caller bytes
  per token and rates, no compression, sparsity, or prefix
  reuse shortening the state, and no decode capacity model.
  Deadlines are caller labels and are not audited.
- Batch fairness planning is accounting under a stated slot
  model, not a serving measurement. Key-value memory, prompt
  length, and prefill cost are not modelled, decode cost is
  flat whatever the batch size, and output length is known up
  front where a real scheduler estimates it. No policy here
  enforces a per-tenant quota, and overtake counting is
  quadratic in request count.
- Prefix reuse safety planning is accounting under stated
  caller labels, not a serving measurement. Slot keys and
  versions are only as honest as the caller, segment-aligned
  blocks undercount tokenizer-level reuse across segment
  boundaries, and copy-on-write sharing, reference counts, and
  blocks pinned by running sequences are not modelled in
  that planner; fork sharing is covered by the paged block
  contracts above.
- Adapter swap planning is arithmetic under a stated serial
  server model, not a serving measurement. Continuous
  batching and overlapping loads are not modelled, adapter
  size is the only load driver beyond the caller fixed term,
  and arrivals are a fixed list rather than a queue under
  sustained load.
- Preemption recovery planning is arithmetic under a stated
  linear cost model, not a serving measurement. Attention
  cost growth with context, prefix cache hits shortening a
  recompute, and transfers overlapping decode are not
  modelled, victim choice is one stated rule rather than a
  claim about a specific server, and the flat decode step
  cost should be measured at the batch being planned.
- Chunked prefill scheduling is arithmetic under a stated
  linear cost model, not a serving measurement. Attention
  cost growth with context, prefix cache hits, and
  speculative tokens per step are not modelled, arrivals are
  a fixed list rather than a queue under sustained load, and
  the per-sequence decode rate should be measured at the
  batch size being planned.
- Speculative decoding contracts are arithmetic under a stated
  model, not a serving measurement. Per-token acceptance is
  modelled as independent, cost ratios are caller measurements
  that shift with batch size and hardware, and neither memory
  bandwidth nor scheduling is modelled. The adaptive controller
  estimates acceptance from a sliding window, so it lags a sudden
  shift by up to the window size, and a caller that stops
  drafting entirely freezes the window unless it probes.
- KV cache planning is arithmetic under a stated model, not a
  serving measurement. It assumes one memory pool, uniform layer
  shapes, and no prefix sharing between admitted sequences, and
  it models neither prefill cost nor kernel time. Quality
  penalties and memory reserves are caller inputs to measure.
- The mock model is rule-based. A real model integration implements
  the same three methods and declares its own token and cost charges.
- Schema support is a subset of JSON Schema by design. Patterns,
  formats, and nested combinators are out of scope and rejected loudly
  rather than ignored.
- Checkpoint resume does not snapshot stateful tool internals.
- The circuit breaker counts consecutive handler failures, not a
  failure rate, and its cooldown counts executed actions, not time.
  A tool failing half its calls never trips it, and a recovered tool
  is only probed after other work fills the cooldown. Backoff grows
  that wait after each failed probe, so recovery detection gets
  slower the longer the outage lasts, up to the configured cap; the
  schedule has no jitter, so many runs started together against the
  same tool probe in step unless their base cooldowns differ.
- Deadline propagation is cooperative. A synchronous handler,
  model call, or reflection cannot be preempted, so the runtime
  can only refuse to start the next tool call and discard a
  result that returns past its slice; side effects of an overrun
  handler stand. The cleanup reserve protects wall-clock time
  only, not steps or tokens, and a minimum slice refuses some
  calls that would have fitted inside the reserve. Replay has
  no clock, so a recorded overrun that now returns inside its
  slice reports a mismatch instead of reproducing the timing.
- Rate limiting is per run and per process, with no shared bucket
  across runs or machines, and the runtime never sleeps to wait
  out a retry-after interval. A model that ignores denials burns
  steps and model cost until the step budget stops it, and a
  burst up to the configured capacity lands at one instant by
  design. Calls that pass the guardrails spend a token even when
  validation or the handler then fails.
- Fallback chains are declared, not discovered. The runtime does
  not judge whether a substitute's output is equivalent to the
  primary's; `served_by` and the attempt record make the
  degradation visible, and the caller owns the equivalence claim.
  Chains are one level deep, trigger only on recoverable tool
  failures, and spend real budget on every attempt, so a chain
  pointed at tools that share the primary's outage buys cost
  without success, as the both-down eval family shows.
- Prefix cache planning is a stated model, not a measurement of
  any server. Eviction is least recently used over whole blocks,
  reuse must be a contiguous prefix, and block identity comes
  from caller-supplied segment keys and offsets, so segment
  boundaries that differ from the real tokenizer can undercount
  reuse. Shared admission and cache-aware ordering both need the
  batch up front and reorder only inside priority tiers; a
  streaming caller gets the arrival-order, admit-all accounting
  and should read planned numbers as an upper bound. Ordering is
  greedy and quadratic in batch size in the worst case. Cost is
  only as real as the rates the caller supplies.
- Loop detection is lexical, not semantic. Cosmetic variation,
  reordering, jitter, and small additions to longer arguments are
  caught, but a genuine paraphrase, a synonym swap in a short
  query, or a random suffix on a short query stays below the
  similarity threshold. Those cases still depend on honest
  no-progress reflections or the step budget. Calls that always
  carry a fresh id or a stepping counter are exempt by design,
  because they look exactly like batch and pagination work.

## Citation

If this software helps your work, please cite it:

```bibtex
@software{agentloopruntime2026,
  author = {Kumbar, Prateek Kumar},
  title = {agent-loop-runtime: a plan, act, observe, reflect loop runtime with budgets, guardrails, trace replay, and checkpoint resume},
  version = {0.21.0},
  year = {2026},
  url = {https://github.com/prateekkumbar4546/agent-loop-runtime}
}
```

Author record: [ORCID 0009-0004-3194-6672](https://orcid.org/0009-0004-3194-6672).
Citation metadata is also in `CITATION.cff`, which GitHub renders as a
cite-this-repository panel.

## License

MIT. See [LICENSE](LICENSE).
