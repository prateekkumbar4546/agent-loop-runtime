# Changelog

## 0.35.0 - 2027-01-02

Gradient clipping contracts. Clipping decides how much
of a gradient step survives, and the common mistakes
are silent: a global cap computed over the wrong
parameter list leaves the spiking tensors outside it, a
per tensor cap read as a global cap lets the total norm
grow with the square root of the tensor count, value
clamping rotates the update toward its small
coordinates, and adaptive clipping only protects small
weights when bias and norm parameters are excluded and
the weight norm floor is the declared one. The policy
that retains the most is usually the one that rotates
the direction the most, so retained fraction alone
cannot grade a clipping policy.

- New `GradTensor`, `GradClipRequest`,
  `GradClipPlanner`, `GradClipPlan`,
  `GradClipContract`, `GradClipReport`,
  `GradClipPolicyChoice`, `PlannedTensorClip`,
  `GradClipTensorRecord`, `GradClipStepRecord`,
  `GradClipFinding`, `GradClipAudit`, and
  `audit_grad_clip_records` in `grad_clip.py`, pure
  Python accounting and audit with no model, optimizer,
  gradients, or GPU. Callers declare tensors by name
  with an element count, gradient norm, largest
  absolute element, weight norm, and an excluded flag,
  plus the cap each policy needs. Five policies replay
  the same declaration: no clip, global norm with one
  coefficient over the included pool, per tensor norm,
  value clamp exact over a declared absolute value
  histogram and reported not runnable without one, and
  adaptive clipping capped at a declared ratio of the
  weight norm with a declared floor. Excluded tensors
  are never scaled and never enter the pool norm, so
  plans report pool and total norm separately, with
  retained fraction, direction cosine, clipped tensor
  and element counts, coefficient range, largest tensor
  norm and element after, excluded norm share, and,
  with a declared learning rate, update norm and the
  largest update to weight ratio. Contracts bound pool
  and total norm after, retained fraction, direction
  cosine, clipped tensors, largest tensor norm and
  element after, and update to weight ratio, can require
  the direction preserved, name every broken bound, and
  reject an empty contract; policy choice picks the
  passing policy closest to a declared total norm
  target. The audit grades one recorded step against
  the claimed policy: missing, duplicated, and unknown
  tensors, norm before, coefficient, norm after, flag,
  and largest element mismatches, an excluded tensor
  scaled anyway, a norm above the promised cap, a
  coefficient that scales the gradient up, and claimed
  totals or cosine that do not match the records each
  named. A norm after left unrecorded reads unknown,
  as does a step with no records.
- Seeded eval in `grad_clip_eval.py` with runner
  `eval/run_grad_clip_eval.py` and example
  `examples/run_grad_clip_example.py`. At seed 42, 10
  scenarios per family, a trusted step chose no clip at
  retained 1.000, a spike under a pool cap with the
  direction required preserved chose global norm at
  retained 0.049 and cosine 1.000, twenty moderate
  tensors chose per tensor norm at retained 0.497 with
  total after 4.472, outlier elements chose value
  clamping at retained 0.708 and cosine 0.741, small
  weights under an update to weight ratio bound chose
  adaptive clipping at retained 0.166, and excluded
  bias and norm tensors chose global norm with total
  after 11.226 against a pool cap of 1. Fault injection
  detected 150 of 150 trials across clean records and
  14 named fault kinds, and 60 clean near misses
  produced no false positives.
- 46 new tests, 1252 total. Limits are stated in the
  module: declared norms, not gradients, one cap set
  for the whole declaration, value clamping exact only
  over a declared histogram, and an audit that checks
  recorded norms and coefficients, not the gradients a
  run secretly clipped.

## 0.34.0 - 2027-01-02

Sequence packing contracts. Packing decides what a
training step contains, and the common mistakes are
silent: documents concatenated under a plain causal
mask train as continuations of each other, position ids
that do not restart hand a document offsets from the
middle of a sequence it never started, padding that
keeps its labels trains the model to predict pad, a
dropped separator merges two texts, and a long document
truncated to fit looks like a document that was always
that length. The cheapest packer by padding is usually
the one that splits and contaminates the most, so
padding alone cannot grade a policy.

- New `PackDocument`, `SequencePackingRequest`,
  `SequencePackingPlanner`, `SequencePackingPlan`,
  `SequencePackingContract`, `SequencePackingReport`,
  `SequencePackingPolicyChoice`, `PlannedPackSegment`,
  `PlannedPackedSequence`, `PackedSegmentRecord`,
  `PackedSequenceRecord`, `SequencePackingFinding`,
  `SequencePackingAudit`, and
  `audit_packed_sequences` in `sequence_packing.py`,
  pure Python accounting and audit with no tokenizer,
  model, or attention kernel. Callers declare documents
  by id and token length, the sequence length, separator
  tokens after each completed document, and whether
  documents may split. Six policies replay the same
  declaration: one per sequence, next fit, first fit,
  best fit, first fit decreasing, and concatenate
  split. A separator sits in the sequence that ends a
  document and never follows a split continuation, and
  an oversize document is split into full sequence
  chunks when splitting is allowed and rejected at
  declaration time when it is not. Plans report
  sequences against the capacity lower bound, padding
  fraction and utilization, split documents, tokens
  after a different document that would attend across
  the boundary under a plain causal mask, reading and
  placement order against the declared order, peak open
  sequences, mean open sequences examined per placement,
  and packed sequences with segment offsets. Contracts
  bound padding, utilization, sequences, excess over
  the lower bound, split documents, contaminated
  fraction, peak open sequences, and mean probes, can
  require declared reading or placement order, name
  every broken bound, and reject an empty contract;
  policy choice picks the passing policy closest to a
  declared padding target. The audit grades recorded
  packed sequences: coverage exactly once, tiling with
  separators only where a document ends, overflow,
  claimed padding, restarted position ids, isolated
  attention, and masked padding labels, with missing,
  truncated, gapped, duplicated, and past the end
  coverage, separator faults, and splits where
  splitting was not allowed each named. Flags that
  cannot matter on single document or full sequences do
  not fail a record, and a required flag left unrecorded
  where it matters reads unknown.
- Seeded eval in `sequence_packing_eval.py` with runner
  `eval/run_sequence_packing_eval.py` and example
  `examples/run_sequence_packing_example.py`. At seed
  42, 10 scenarios per family, a zero contamination
  contract chose one per sequence at padding 0.800, a
  streaming contract chose next fit at padding 0.122, a
  probe budget chose first fit at 30.0 mean probes
  where best fit packs identically at 44.8, medium
  documents chose best fit at padding 0.080, offline
  longest first chose first fit decreasing at padding
  0.020, and a near zero padding cap chose concatenate
  split at padding 0.003 with 147 split documents and
  0.715 contaminated. Fault injection detected 200 of
  200 trials across clean records and 19 named fault
  kinds, and 60 clean near misses produced no false
  positives.
- 42 new tests, 1206 total. Limits are stated in the
  module: declared document lengths, not text, one
  sequence length and separator rule, probe counts for
  the stated open sequence search rather than an
  indexed implementation, and an audit that checks
  recorded segments and flags, not the mask a run
  secretly built.

## 0.33.0 - 2027-01-01

Learning rate schedule contracts. Warmup, peak, decay
shape, and floor decide how large every update in a
run is, and the common mistakes are silent: decay
progress measured from step one instead of the end of
warmup spends part of the decay before the peak is
reached, a decay to zero instead of the declared floor
anneals harder than planned where the final weights
are settled, and a warmup stable decay plateau that
quietly drifts is not a plateau a later decay can
branch from. Cosine and linear decay also spend the
same discrete area under a one indexed step convention,
so area alone cannot tell a decay that lingers near
peak from one that leaves it at once.

- New `LrScheduleRequest`, `LrSchedulePlanner`,
  `LrSchedulePlan`, `LrScheduleContract`,
  `LrScheduleReport`, `LrSchedulePolicyChoice`,
  `LrStepRecord`, `LrScheduleFinding`,
  `LrScheduleAudit`, `lr_at`, `phase_at`, and
  `audit_lr_records` in `lr_schedule.py`, pure Python
  accounting and audit with no model, optimizer, or
  gradients. Callers declare total steps, peak and
  minimum rate, warmup steps and start rate, the decay
  fraction a wsd schedule reserves at the end, the
  final fraction an exponential decay aims at, and
  optionally tokens per step. Six policies replay the
  same declaration: constant, cosine, linear,
  exponential, inverse square root, and warmup stable
  decay. Steps are one indexed, the last warmup step
  trains at peak exactly, and the final step sits on
  the floor for cosine, linear, and wsd. Plans report
  first, peak attained, minimum attained, and final
  rate, rate sum and area fraction of running at peak,
  mean rate, steps at peak, fractions of steps above
  ninety and fifty percent of peak, half peak step,
  decay start step, sampled rates, and token totals.
  Contracts bound peak, final rate from both sides,
  area fraction from both sides, warmup fraction,
  steps at peak, and the above ninety percent fraction
  from both sides, can require the final rate on the
  floor, name every broken bound, and reject an empty
  contract; policy choice picks the passing policy
  closest to a declared area target. The audit grades
  recorded steps: completeness, rates recomputed within
  tolerance, claimed phase, and cumulative tokens, and
  a wrong rate is diagnosed against the usual suspects
  first, so off by one counters, decay without the
  warmup offset, zero floor decay, stable phase drift,
  peak reached early in warmup, rates above peak or
  below the floor, and a final step that never reached
  the floor each get their own finding kind, with thin
  or partial evidence reading unknown. The activation
  checkpointing names missing from the package
  `__all__` are also listed there now.
- Seeded eval in `lr_schedule_eval.py` with runner
  `eval/run_lr_schedule_eval.py` and example
  `examples/run_lr_schedule_example.py`. At seed 42, 10
  scenarios per family, a long pretrain contract chose
  cosine in every scenario at area 0.548 with 0.211 of
  steps above ninety percent of peak, a short fine
  tune chose linear, a continual pretrain chose wsd
  holding peak for 7605 steps at area 0.885, an
  inverse square root family chose inverse square
  root at final ratio 0.223, a low area fine tune
  chose exponential at area 0.396, and a run that never
  anneals chose constant. Fault injection detected
  150 of 150 trials across clean records and 14 named
  fault kinds.
- 35 new tests, 1164 total. Limits are stated in the
  module: a declared schedule shape, not a training
  run, one schedule for the whole run with no per
  group multipliers, restarts, or loss driven changes,
  one declared tokens per step figure, and an audit
  that checks recorded rates, not rates applied
  through an undeclared multiplier.

## 0.32.0 - 2027-01-01

Activation checkpointing contracts. The activations saved
for backward grow with layers and tokens while the weights
stay fixed, so checkpointing keeps only segment boundary
inputs and recomputes each segment forward during
backward. Segment length decides the peak, boundaries
plus the largest segment interior, and the square root
rule only balances those terms when a boundary costs
about as much as one layer of saved activations; cheap
boundaries and uneven layers move the optimum. Full
checkpointing repeats one forward pass, selective
recompute drops only the large cheap subset of each
layer, and a stochastic segment only reproduces its
activations if its random state was saved and restored.

- New `CheckpointLayer`, `ActivationCheckpointRequest`,
  `ActivationCheckpointPlanner`,
  `ActivationCheckpointPlan`, `PlannedSegment`,
  `ActivationCheckpointContract`,
  `ActivationCheckpointReport`,
  `ActivationCheckpointPolicyChoice`,
  `ActivationCheckpointLayerRecord`,
  `ActivationCheckpointFinding`,
  `ActivationCheckpointAudit`, and
  `audit_activation_checkpoint_layers` in
  `activation_checkpoint.py`, pure Python accounting and
  audit with no model, tensors, GPU, or autograd.
  Callers declare layers in forward order with saved
  bytes, boundary bytes, the selective drop subset and
  its recompute flops, forward and backward flops, and
  whether the layer is stochastic, plus a compute rate,
  fixed resident bytes, an optional segment length, and
  per boundary and per recompute overheads. Six policies
  replay the same layers: none, selective, full, uniform
  at the declared or square root length, uniform at the
  peak optimal length found by trying every length, and
  uniform with selective recompute inside each segment.
  Plans report segments, boundary count and bytes, kept
  bytes, rematerialisation peak, peak activation and
  peak bytes, memory saved against saving everything,
  recompute fraction, overhead, and step time. Contracts
  bound peak bytes, step time, recompute fraction,
  memory saved fraction, and boundary count, name every
  broken bound, and reject an empty contract; policy
  choice picks the passing policy with the lowest step
  time. The audit grades recorded layers: one record per
  layer, claimed saved bytes recomputed, boundaries
  exactly at segment starts, interior activations not
  quietly kept, recompute exactly once where required
  and never where not, claimed recompute flops matched,
  and random state saved for stochastic layers, with
  thin evidence reading unknown.
- Seeded eval in `activation_checkpoint_eval.py` with
  runner `eval/run_activation_checkpoint_eval.py` and
  example `examples/run_activation_checkpoint_example.py`.
  At seed 42, 10 scenarios per family, a memory bound
  80 layer stack chose uniform with selective recompute
  in every scenario, peak 42.05 GB against 71.96 GB
  saving everything at recompute fraction 0.333; a small
  stack chose none; an attention heavy stack under a
  recompute cap chose selective at recompute fraction
  0.017; a heterogeneous stack chose the searched
  optimal segment length, the only policy under its peak
  budget; a boundary expensive stack chose uniform.
  Fault injection detected 130 of 130 trials across
  clean records and 12 named fault kinds.
- 33 new tests, 1129 total. Limits are stated in the
  module: declared layer sizes and flop counts, a
  conservative peak holding every boundary while the
  largest segment rematerialises, one declared selective
  subset per layer, backward flops defaulting to twice
  forward, and an audit that checks random state was
  recorded as saved, not that it was the right state.

## 0.31.0 - 2027-01-01

Context parallel ring attention contracts. Sharding a
long sequence across ranks only helps if the cut
balances causal work: a contiguous cut gives the last
rank almost every causal pair and leaves early ranks
with fully masked ring steps that have no compute to
hide forwarding behind, while a zigzag cut pairing an
early chunk with a late chunk balances pairs by
construction and a striped cut balances pairs at the
price of many disjoint ranges per rank. The per step
partial softmax results also have to merge by rescaling
to one maximum; averaging step outputs gives a wrong
answer that still looks like an attention output.

- New `ContextParallelRequest`, `ContextParallelPlanner`,
  `ContextParallelPlan`, `PlannedRank`,
  `ContextParallelContract`, `ContextParallelReport`,
  `ContextParallelPolicyChoice`, `AttentionPartial`,
  `MergedAttention`, `merge_attention_partials`,
  `partial_from_logits`, `ContextParallelStepRecord`,
  `ContextParallelMergeRecord`,
  `ContextParallelFinding`, `ContextParallelAudit`, and
  `audit_context_parallel_steps` in
  `context_parallel.py`, pure Python accounting and
  audit with no model, tensors, GPU, or collective
  library. Three cuts replay the same declared shape:
  contiguous, zigzag, and striped block cyclic. Plans
  report ranges per rank, attended pairs per rank and
  per ring step recomputed from the ranges, causal
  imbalance and utilisation, fully masked steps and
  bytes forwarded during them, sent bytes, a schedule
  where forwarding overlaps the step holding the shard,
  step time at the barrier, exposed communication,
  barrier idle time, and peak bytes split into resident
  key and value rows, a double buffered ring buffer,
  and saved activations, with a declared per range
  overhead pricing fragmentation. Contracts bound
  imbalance, utilisation, masked steps, step time, sent
  bytes, and peak bytes, name every broken bound, and
  reject an empty contract; policy choice picks the
  passing cut with the lowest step time. Partial merges
  rescale to the global maximum and refuse partials that
  cannot have come from a softmax step. The audit grades
  recorded ring steps and merges: one record per rank
  and step, ring order shard identity, claimed pairs
  and sent bytes recomputed, zero pairs on fully masked
  steps, first query position matching the cut so a
  position offset reset is named, and merges matching
  the rescaling rule so an averaged merge is caught,
  with thin evidence reading unknown.
- Seeded eval in `context_parallel_eval.py` with runner
  `eval/run_context_parallel_eval.py` and example
  `examples/run_context_parallel_example.py`. At seed 42,
  10 scenarios per family, a 128k causal sequence on
  eight ranks chose zigzag in every scenario, imbalance
  1.000 and a 0.0864 second step against contiguous
  imbalance 1.875, 28 masked steps, and 0.1313 seconds;
  a non causal encoder shape chose contiguous in every
  scenario; a slow link shape chose zigzag with exposed
  communication 0.5352 of a 0.6046 second step. Fault
  injection detected 160 of 160 trials across clean
  records and 15 named fault kinds.
- 47 new tests, 1096 total. Limits are stated in the
  module: declared shapes and rates, one ring link per
  rank with no topology, no backward ring traffic,
  packed sequences, padding, or allocator modelling.

## 0.30.0 - 2027-01-01

Fully sharded data parallel contracts. Replicating
parameters, gradients, and optimizer state costs no
parameter communication but is usually the largest
resident term in training. Sharding gradients and
optimizer state removes two of the three terms and
replaces a gradient allreduce with a reduce-scatter.
Sharding parameters as well removes the last
replicated term, but every unit must then be
all-gathered before its forward compute, and again
before backward when the gathered copy is freed after
forward. A gather that finishes after the compute that
needs it is exposed step time, and a prefetched gather
is resident memory, so prefetch depth moves cost
between the clock and the memory peak. Hybrid sharding
shards inside a group and replicates across groups,
capping the saving at the group size.

- New `FsdpUnit`, `FsdpRequest`, `FsdpPlanner`,
  `FsdpPlan`, `PlannedFsdpUnit`, `FsdpContract`,
  `FsdpReport`, `FsdpPolicyChoice`, `FsdpEventRecord`,
  `FsdpFinding`, `FsdpAudit`, and `audit_fsdp_events`
  in `fsdp_shard.py`, pure Python accounting and audit
  with no model, tensors, GPU, or collective library.
  Callers declare units in forward order with element
  count, forward and backward compute times, bytes per
  element for parameters, gradients, and optimizer
  state, saved activation bytes, and whether the unit
  trains, plus world size, hybrid group size, bandwidth,
  per collective latency, prefetch depth, and the
  reshard after forward setting. Four layouts replay
  the same units: no shard, shard grad op, full shard,
  and hybrid shard with a replica allreduce after the
  reduce-scatter. Shard sizes round up and padding is
  reported, frozen units carry no gradient or optimizer
  shard, and plans report persistent bytes split by
  shard kind, transient gathered buffer peak under the
  declared prefetch depth and reshard setting, saved
  activation peak, total peak per rank, memory saved
  against the replicated plan, moved bytes, collective
  count, and a serialized communication schedule beside
  the compute stream with step time, exposed
  communication, and overlap. Contracts bound peak
  bytes, exposed time, step time, moved bytes, and
  overlap fraction, name every broken bound, and reject
  an empty contract, and policy choice picks the
  passing layout with the lowest step time, returning
  none when nothing passes. The audit grades recorded
  collective completions against the declared units and
  a stated layout: one completion per expected
  collective per rank with the declared moved byte
  count, no gather completing after the compute that
  needs it starts, no gradient communication completing
  before its backward compute ends, no hybrid replica
  allreduce completing before the reduce-scatter that
  produced its shard, no backward gather under a no
  reshard setting, gap free sequence numbers, and
  collective order agreement across ranks, with thin
  evidence reading unknown. Limits stated in the
  module: declared unit sizes and compute times rather
  than a real model, one serialized communication
  stream with no topology or contention, a gathered
  buffer model with no allocator reuse or
  fragmentation, and no activation checkpointing,
  offloaded optimizer state, or synchronization
  suppression during accumulation.
- New example, `examples/run_fsdp_shard_example.py`,
  and seeded eval, `eval/run_fsdp_shard_eval.py`
  (seed 42, 10 scenarios per family): uniform layers
  fit a 600 MiB cap only under full sharding, peak
  515.9 MB against 3167.1 MB replicated, at a step of
  0.2925 seconds against 0.2897 for the fastest layout
  that did not fit, compute light layers exposed
  0.0665 seconds under full sharding with nothing
  passing, many small units chose shard grad op in
  every scenario, parameter heavy units chose hybrid
  sharding in every scenario at a 580.3 MB peak, and
  one large embedding pushed the full shard peak to
  1037.8 MB with nothing passing. Seeded fault
  injection failed every injected fault in every
  scenario and named the expected kind each time, 12
  fault kinds covering duplicate, missing, late gather,
  premature gradient communication, out of order phase,
  unexpected phase, duplicate sequence, sequence gap,
  order mismatch, unknown rank and unit, and wrong
  byte counts, with clean records passing. 35 new
  tests, 1049 total.

## 0.29.0 - 2027-01-01

Data parallel gradient bucket contracts. A bucket
allreduce can launch only when every gradient in the
bucket is ready on a rank, and completes only when
every rank has launched it, so bucket membership
decides how much gradient communication hides behind
backward compute and how much is exposed after backward
ends. Reverse registration buckets approximate ready
order, and when that approximation is wrong one late
gradient holds a bucket of ready gradients hostage. A
parameter unused on some rank in some step never
produces a gradient there, so with unused parameter
detection off its bucket waits forever and the step
hangs, and with detection on it is marked ready late.

- New `DdpParameter`, `DdpBucketRequest`,
  `DdpBucketPlanner`, `DdpBucketPlan`,
  `DdpBucketContract`, `DdpBucketReport`,
  `DdpPolicyChoice`, `BucketLaunchRecord`, `DdpFinding`,
  `DdpBucketAudit`, and `audit_bucket_launches` in
  `ddp_buckets.py`, pure Python accounting and audit
  with no model, tensors, GPU, or collective library.
  Callers declare parameters in registration order with
  size, dtype, and per rank gradient ready times, with
  `None` where a parameter is unused, plus world size,
  bucket cap, bandwidth, per collective latency, and
  the unused parameter detection setting. Four policies
  replay the same parameters: reverse registration,
  ready order, single bucket per dtype, and per
  parameter. Buckets never mix dtypes, oversize
  parameters get their own bucket, and frozen
  parameters are excluded. Plans report bucket
  membership and bytes, per rank and collective ready
  times, blocked buckets, unused parameters, a
  serialized communication schedule with a ring
  allreduce byte term, exposed time past the end of
  backward, and overlap. Contracts bound exposed time,
  bucket count, blocked buckets, total communication
  time, and overlap fraction, name every broken bound,
  and reject an empty contract, and policy choice picks
  the passing policy with the lowest exposed time,
  returning none when nothing passes. The audit grades
  recorded launches against the declared parameters and
  a stated policy: one launch per ready bucket per rank
  with the declared byte count, no launch before every
  gradient in the bucket is ready on that rank, no
  launch of a bucket blocked by an unused parameter,
  gap free sequence numbers, and launch order agreement
  across ranks, with thin evidence reading unknown.
  Limits stated in the module: declared ready times
  rather than a real backward pass, unused parameters
  marked ready at one declared time, one serialized
  communication stream with no topology, hierarchical
  allreduce, compression, or contention, and no
  synchronization suppression or sharded optimizer
  state.
- New example, `examples/run_ddp_buckets_example.py`,
  and seeded eval, `eval/run_ddp_buckets_eval.py`
  (seed 42, 10 scenarios per family): interleaved
  branches pushed reverse registration exposed
  communication to 0.0609 seconds against 0.0097 for
  ready order buckets while uniform layers tied at
  0.0038, many small parameters exposed 0.0036 under
  per parameter collectives against 0.0034 for one
  bucket once latency was charged, an unused branch
  with detection on exposed 0.0176 with nothing passing
  the contract, and one large late embedding exposed
  0.0506 under every policy. Seeded fault injection
  failed every injected fault in every scenario and
  named the expected kind each time, 10 fault kinds
  covering duplicate, missing, premature, and blocked
  bucket launches, duplicate sequence numbers,
  sequence gaps, launch order mismatch across ranks,
  unknown rank and bucket, and wrong byte counts, with
  clean records passing. 36 new tests, 1014 total.

## 0.28.0 - 2027-01-01

Gradient accumulation and loss scale contracts. A
microbatch loss is usually a mean over its supervised
tokens, so dividing every microbatch gradient by the
accumulation step count gives a token in a short
microbatch more weight than a token in a long one, and a
fixed nominal token divisor lets the total weight, and
with it the effective learning rate, drift when actual
tokens fall short of nominal. The dynamic loss scale
state machine adds its own quiet failures: a step applied
on overflow, a clean step skipped without cause, and a
scale that ignores the declared growth and backoff rules.

- New `Microbatch`, `LossScalerConfig`, `DeclaredStep`,
  `GradAccumRequest`, `GradAccumPlanner`, `GradAccumPlan`,
  `GradAccumContract`, `GradAccumReport`,
  `GradAccumPolicyChoice`, `ScalerStep`,
  `simulate_scaler`, `GradStepRecord`, `GradFinding`,
  `GradAccumAudit`, and `audit_grad_steps` in
  `grad_accum.py`, pure Python accounting and audit with
  no model, tensors, or GPU. Callers declare one
  accumulation group as microbatches with supervised
  token counts, sample counts, and mean loss per token, a
  nominal token count, a scaler config, and the overflow
  flag of each declared step. Four weighting policies
  replay the same group: equal microbatch, token
  weighted, sample weighted, and nominal token. Plans
  report weights, total weight and its deviation from
  one, token weight distortion, weighted loss against
  the token weighted loss, a gradient norm upper bound
  when norms are declared, and the scaler outcome over
  the declared overflow flags. Contracts bound
  distortion, loss bias, total weight deviation, and
  skipped fraction, name every broken bound, reject an
  empty contract, and policy choice picks the passing
  policy with the lowest distortion, returning none when
  nothing passes. The audit grades recorded optimizer
  steps against the declared steps and the scaler rules:
  one record per declared step, declared microbatch
  count, token total, and overflow flag, no step applied
  on overflow, no clean step skipped, scale before and
  after matching the state machine and its bounds, and
  total weight matching the stated policy, with thin
  evidence reading unknown. Limits stated in the module:
  declared microbatch summaries rather than real
  gradients, token weighting as the right target only
  for a token mean objective, growth and backoff over
  declared overflow flags with no clipping, unscaling
  order, or optimizer state, and no data parallel
  gradient averaging across ranks.
- New example, `examples/run_grad_accum_example.py`, and
  seeded eval, `eval/run_grad_accum_eval.py` (seed 42,
  10 scenarios per family): variable packed lengths
  pushed equal microbatch distortion to 13.6000 with
  mean loss bias 0.9393 while token weighting held
  distortion at 1.0000, a short final microbatch gave
  distortion 8.0000 under equal weighting, actual tokens
  far below nominal dropped the nominal policy total
  weight to 0.3609, and an overflow burst skipped 0.2000
  of steps and drove the final scale to 8.0 from 1024.
  Seeded fault injection failed every injected fault in
  every scenario and named the expected kind each time,
  12 fault kinds covering steps applied on overflow,
  clean steps skipped, missing, duplicate, and unknown
  steps, overflow mismatch, scale bounds, wrong scale
  before and after, and wrong microbatch count, token
  total, and weight total, with clean records passing.
  37 new tests, 978 total.

## 0.27.0 - 2026-12-31

Expert parallel all to all routing contracts. Expert
parallelism places each expert on one rank and moves
tokens to the experts the router chose, so every layer
runs two all to all exchanges, dispatch out and combine
back. Send counts that do not match the receive counts
peers declare hang a real collective or read a buffer
nobody wrote, a token dispatched twice is computed and
combined twice, a token never combined loses its expert
output silently, and the capacity cap that keeps one hot
expert from setting the step time converts overload into
dropped tokens that must be counted, never silent.

- New `TokenRoute`, `ExpertParallelRequest`,
  `PlannedSlot`, `ExpertParallelPlanner`,
  `ExpertParallelPlan`, `ExpertParallelContract`,
  `ExpertParallelReport`, `ExpertParallelPolicyChoice`,
  `AllToAllRecord`, `ExpertParallelFinding`,
  `ExpertParallelAudit`, and `audit_all_to_all` in
  `expert_parallel.py`, pure Python accounting and audit
  with no model, GPU, or network. Callers declare ranks,
  experts, expert placement, one route per token with its
  home rank and chosen experts, a capacity factor, and
  slot bytes. Three policies replay the same routes:
  unbounded dispatch, capacity drop in token order, and
  capacity reroute to the least loaded expert with room
  that the token did not already choose. Plans report
  dispatched, dropped, and rerouted slots, unserved and
  partial tokens, per expert and per rank load and
  imbalance, the send count matrix between rank pairs,
  local and remote slots, dispatch and combine bytes,
  and padded slots. Contracts bound dropped fraction,
  unserved tokens, expert and rank imbalance, and remote
  fraction, name every broken bound, reject an empty
  contract, and policy choice picks the passing policy
  with the fewest dropped slots, returning none when
  nothing passes. The audit grades recorded dispatch,
  combine, and drop records against the plan the stated
  policy should have produced: exactly one combine per
  dispatched slot back home, an explicit drop record per
  dropped slot, no duplicate or unexpected dispatch or
  combine, known tokens, experts, and ranks with the
  source and destination placement implies, capacity
  under a capacity policy, and declared send and receive
  count matrices agreeing per rank pair and with the
  records, with thin evidence reading unknown. Limits
  stated in the module: a declared route snapshot, not a
  live collective, one declared byte figure per slot
  with no bandwidth, latency, topology, or overlap
  model, rerouted slots counted without claiming the
  substitute expert is equivalent, and no expert
  replication, shared experts, or sequence parallel
  token sharding.
- New example, `examples/run_expert_parallel_example.py`,
  and seeded eval, `eval/run_expert_parallel_eval.py`
  (seed 42, 10 scenarios per family): one hot expert
  dropped 0.3512 of slots under the cap while rerouting
  dropped none at rank imbalance 1.0570 against 2.1750
  unbounded, routing concentrated on one rank dropped
  0.3988 under the cap with rerouting at zero, and tight
  capacity at a 0.75 factor dropped about a quarter of
  slots under both capacity policies, so unbounded
  dispatch was chosen there. Seeded fault injection
  failed every injected fault in every scenario and
  named the expected kind each time, 16 fault kinds
  covering capacity, duplicate, missing, and unexpected
  dispatch and combine, silent and false drops, send and
  receive asymmetry, unknown token, expert, and rank,
  and wrong source and destination, with clean records
  passing. 49 new tests, 941 total.

## 0.26.0 - 2026-12-31

Pipeline parallel microbatch schedule contracts.
Pipeline parallelism streams microbatches through model
stages on different devices, and the two classic schedules
trade memory against strictness: GPipe runs every forward
on a stage before any backward and holds every microbatch
activation until the backward sweep, while 1F1B caps the
microbatches a stage holds in flight so activations free
sooner. A scheduler that breaks the cap quietly restores
the GPipe memory peak, a backward that starts before its
gradient arrives from the next stage computes with
whatever the gradient buffer holds, and two tasks booked
on one stage at once mean the recorded timeline cannot
have happened.

- New `PipelineRequest`, `PipelinePlanner`, `PipelinePlan`,
  `PipelineContract`, `PipelineReport`,
  `PipelinePolicyChoice`, `ScheduledTask`, `PipelineEvent`,
  `PipelineFinding`, `PipelineAudit`, and
  `audit_pipeline_trace` in `pipeline_schedule.py`, pure
  Python accounting and audit with no model, devices, or
  communication. Callers declare stages, microbatches,
  forward and backward seconds per stage, and activation
  bytes per microbatch. The planner replays GPipe, forward
  first with no backward before the last forward on a
  stage, and 1F1B, backward first under an in flight cap
  of stages minus stage, under the dependency rules and
  one task per stage at a time. Plans report makespan,
  bubble fraction, idle seconds, and peak in flight
  microbatches and activation bytes per stage. Contracts
  bound bubble, peak in flight, total peak activation
  bytes, and makespan, name every broken bound, reject an
  empty contract, and policy choice picks the passing
  schedule with the lowest total peak activation bytes,
  returning none when nothing passes. The audit grades a
  recorded trace: exactly one forward and one backward per
  stage and microbatch, declared durations, no stage
  overlap, forward and backward dependencies in time, the
  1F1B cap, and GPipe order, with thin evidence reading
  unknown. Limits stated in the module: declared task
  seconds with no communication, launch, or optimizer
  cost, one activation figure per microbatch per stage
  with no checkpointing or offloading, a greedy list
  scheduler rather than an optimal schedule search, and
  no interleaved or zero bubble variants.
- New example, `examples/run_pipeline_schedule_example.py`,
  and seeded eval, `eval/run_pipeline_schedule_eval.py`
  (seed 42, 10 scenarios per family): uniform families
  shared a makespan under both schedules while 1F1B cut
  peak in flight from every microbatch to the stage cap,
  63.8000 to 8.0000 with many microbatches, and was chosen
  whenever the contract passed. Few microbatches on eight
  stages chose none in every scenario at bubble 0.6407
  against a 0.30 bound, and the straggler family chose
  none with 1F1B at 110.0000 seconds against GPipe at
  105.0000 under the greedy planner. Seeded fault
  injection failed every injected fault in every scenario
  and named the expected kind each time, 11 fault kinds
  covering stage overlap, forward and backward dependency,
  duplicate and missing task, unknown stage and
  microbatch, duration mismatch, invalid interval, in
  flight cap, and GPipe order, with clean traces passing.
  49 new tests, 892 total.

## 0.25.0 - 2026-12-31

KV cache tiered offloading contracts. A serving stack
with more prefix than GPU memory moves KV blocks down a
tier ladder, GPU hot, CPU warm, disk cold, and the move
creates ways to be wrong that shapes cannot catch: a
block served in flight or off CPU reads whatever bytes
sit in the GPU slot, a restore with a stale version or
checksum serves a prefix nobody wrote, two tiers claiming
one block is a leak or a double free waiting to happen,
evicting from GPU while cold blocks sit on disk throws
away the hottest copy first, and a step that starts more
transfers than the link budget allows stalls decode
behind bulk copies.

- New `TieredOffloadConfig`, `OffloadEvent`,
  `OffloadFinding`, `OffloadAudit`, and
  `audit_offload_trace` in `kv_offload.py`, pure Python
  trace audit with no model, GPU, CPU copies, or disk.
  Callers declare tier capacities in blocks, block size
  in bytes, a transfer byte budget per step, and an
  eviction order, coldest first by default, then supply
  recorded events: admit, offload start and complete,
  restore start and complete, serve, evict, and tier
  residency claims. Each block moves through a residency
  state machine, resident, offloading, offloaded,
  restoring, evicted. Capacity is never exceeded in any
  tier, with a transfer reserving its destination slot
  at start and freeing the source at completion, so a
  block in flight counts against both tiers. Promotion
  and demotion move one tier at a time with no skips. A
  block is served only while resident on GPU, never
  offloaded, mid transfer, evicted, or unknown. A
  restore completes only when the presented version and
  checksum match the values recorded at admit; a
  mismatch leaves the block offloaded and unservable
  until a later restore verifies. Transfer starts
  charge the per step byte budget, eviction follows the
  declared tier order, a second tier claiming one block
  is a duplicate residency finding, and restore of an
  evicted block is refused, with fresh admit as the only
  way back. Findings are structured with kind, block,
  step, and detail, and thin evidence reads unknown
  rather than passing by vacuity. Limits stated in the
  module: this grades a recorded trace, not a real
  serving engine, so an omitted event cannot be caught;
  checksum equality is declared, not computed over real
  tensors; one block size and one version per admission,
  with no partial blocks, in place appends, copy on
  write sharing, or cold tier compression; and the byte
  budget is per step accounting, not a link model.
- New example, `examples/run_kv_offload_example.py`, and
  seeded eval, `eval/run_kv_offload_eval.py` (seed 42,
  10 scenarios per family): steady tiering, promotion
  churn, eviction pressure, and wide disk clean traces
  all passed at 1.0000, with mean serves 6.0000, 4.0000,
  3.0000, and 4.0000, mean completed transfers 10.0000,
  7.0000, 8.0000, and 6.0000, eviction pressure at
  4.0000 mean evictions emptying disk, then CPU, then
  GPU, and peak GPU occupancy 1.0000 of capacity in
  every family. Seeded fault injection failed every
  injected fault in every scenario and named the
  expected kind each time, 14 fault kinds covering serve
  offloaded and mid transfer, restore checksum and
  version mismatch, capacity, duplicate residency,
  eviction order, restore of an evicted block, transfer
  budget, tier skips, illegal transition, serve unknown,
  and evict mid transfer, with clean traces passing.
  54 new tests, 843 total.

## 0.24.0 - 2026-12-31

Tensor parallel KV shard consistency contracts. Tensor
parallelism splits attention heads across ranks, and the
split is clean only when the KV head count divides by the
tensor parallel degree. Grouped query attention breaks
that in practice: 4 KV heads on 8 ranks has no even split,
uneven shards idle half the ranks, padding balances slot
counts with dummy heads, and replicating heads balances
ranks with extra KV copies that must stay identical, with
nothing in the collective able to notice a stale copy
because the shapes still match.

- New `TPShardPlanner`, `TPShardContract`,
  `TPShardRequest`, `RankReport`, and
  `verify_rank_reports` in `tp_shard.py`, pure Python
  accounting and verification with no model, GPU, or
  network. Callers supply KV heads, tensor parallel
  degree, layers, head dimension, dtype bytes, and token
  count. Three policies replay the same shape: uneven
  shards differing by at most one head with contiguous or
  interleaved placement, padding with dummy slots to the
  next multiple of the degree, and replicating the lowest
  heads to fill the ranks. Plans report slots, dummy
  slots, replicated copies, hottest rank load against the
  mean slot load, idle ranks, wasted slot fraction,
  replication overhead, per rank KV bytes, and total KV
  bytes against the single copy ideal, with the byte
  ratio computed from slots so it holds at zero tokens.
  Contracts bound imbalance, wasted slots, replication
  overhead, idle ranks, and total byte ratio, reject an
  empty contract, name every broken bound, and policy
  choice picks the cheapest passing cache, returning no
  policy when none pass. `verify_rank_reports` audits
  rank reports carrying epoch, held head ids, per head
  checksums, and per sequence lengths against the plan,
  failing by name on missing, duplicated, or unknown rank
  reports, stale epoch, head set mismatch, head gaps,
  excess copies, replica checksum disagreement, and
  sequence length divergence or loss, reading unknown on
  thin evidence. Limits stated in the module: head count
  is the load proxy with no query grouping, sequence
  skew, kernel efficiency, or collective latency, KV
  bytes assume every rank holds every sequence with no
  paging or prefix sharing, checksums catch disagreement
  between copies and not corruption inside a unique head,
  and resharding cost is out of scope.
- New example, `examples/run_tp_shard_example.py`, and
  seeded eval, `eval/run_tp_shard_eval.py` (seed 42, 10
  scenarios per family): divisible 32 KV heads passed
  every policy at imbalance 1.0000; grouped query 4 KV
  heads on 8 ranks passed no policy, uneven at imbalance
  2.0000 with 4 idle ranks, padding wasting 0.5000 of
  slots, replication at overhead 1.0000; multi query 1 KV
  head passed none at uneven imbalance 5.6000; prime 17
  heads and large uneven 40 heads passed with replication
  overhead 0.3176 and 0.1100. Seeded fault injection into
  clean rank reports failed every injected fault in every
  scenario (stale epoch, missing rank, duplicate report,
  dropped head, replica checksum drift, sequence length
  divergence, missing sequence) with clean reports
  passing. 40 new tests, 789 total.

## 0.23.0 - 2026-12-31

Mixture of experts routing and capacity contracts. A
sparse experts layer sends each token to its top k
experts, and the router decides whether the sparsity is
real: most tokens preferring one expert makes that
expert the step time, and the usual per expert capacity
cap converts the straggler into dropped tokens that pass
through the residual stream with no expert computation,
silently unless somebody counts them.

- New `MoERoutingPlanner`, `MoERoutingContract`,
  `MoERoutingRequest`, `expert_capacity`, and
  `verify_routing` in `moe_routing.py`, pure Python
  accounting with no model, GPU, or network. Callers
  supply one router score row per token and the
  activation bytes one assigned slot costs; rows are
  normalised before gate mass and auxiliary loss are
  computed. Five policies replay the same batches under
  one top k and capacity factor: unbounded top k,
  dropping by arrival order, dropping by descending gate
  weight, rerouting overflow down the token ranking to
  the next expert with room, and expert choice, where
  each expert takes the capacity of tokens scoring it
  highest. Plans report dropped slots, unserved and
  partial tokens separately, gate mass retained against
  the top k mass, rerouted slots, hottest expert load
  imbalance against the balanced desired load, padded
  slots, assigned slots as a fraction of desired, idle
  experts, transfer and padded bytes, and the Switch
  style auxiliary load balancing loss. The assigned
  fraction prices expert choice honestly: it fills the
  whole capacity buffer, a quarter more expert compute
  than top k at a capacity factor of 1.25, while
  reporting no padding. Contracts bound gate mass from
  below and dropped slots, unserved tokens, imbalance,
  padded slots, assigned slot fraction, and auxiliary
  loss from above, reject an empty contract, name every
  broken bound, and policy choice returns no policy when
  none pass. `verify_routing` recomputes the assignment
  the stated policy should have produced and fails by
  name on duplicates, out of range pairs, an expert over
  capacity, a token over top k under a top k policy, or
  any other mismatch, reading unknown on thin evidence.
  Limits stated in the module: gate mass is a proxy, not
  task quality, scores are fixed with no router training
  or cross layer feedback, one capacity serves every
  expert with no expert parallelism, shared experts, or
  device limited routing, and padding assumes dense
  expert buffers.
- New example, `examples/run_moe_routing_example.py`, and
  seeded eval, `eval/run_moe_routing_eval.py` (seed 42,
  10 scenarios per family, 2 batches of 512 tokens, 8
  experts, top 2, capacity factor 1.25): with one hot
  expert, unbounded routing ran at imbalance 4.00 with
  auxiliary loss 3.1199, dropping lost 0.3438 of slots
  with gate mass 0.3701 by arrival order and 0.4090 by
  priority, and rerouting dropped nothing at gate mass
  0.4117, with no policy passing. Zipf popularity passed
  no policy either, priority admission cutting unserved
  tokens from 0.3614 to 0.1863 at the same dropped count.
  Uniform scores left 0.6875 of tokens unserved under
  dropping and under expert choice, while rerouting
  served everyone at full gate mass. Expert choice
  retained the most gate mass in the balanced family,
  1.1961, and failed the contract on assigned slots at
  1.2500 of desired. 40 new tests, 749 total.

## 0.22.0 - 2026-12-31

Tool call idempotency and replay guard contracts. A loop
retries: a call times out after the downstream system
applied it, a checkpoint resumes and replays the last
step, or the model reissues a call whose observation
never arrived. Loop detection counts repeats after the
fact and cannot tell a safe retry from a second charge.

- New `IdempotencyLedger`, `IdempotencyContract`,
  `fingerprint_call`, and `verify_execution_log` in
  `idempotency.py`, pure Python with caller supplied time
  and no network. `begin` answers `execute`, `replay`
  with the stored result, `in_flight` while a first
  attempt may still be applying its effect, or `conflict`
  when a key is reused for a different call. The
  fingerprint is exact, tool plus arguments as canonical
  JSON, so a near-miss surfaces as a conflict and never
  replays; only `10` and `10.0` fingerprint alike. A
  claim abandoned by a crash blocks retries until its
  lease expires, then a retry takes over with an
  incremented attempt count; with no lease it blocks
  forever. Retryable failures release the claim under the
  same key and fingerprint, non-retryable failures are
  stored and replayed, completed entries expire after a
  stated TTL, and eviction under size pressure drops the
  oldest settled entry and never an in-flight claim,
  raising instead when every entry is in flight. State
  is plain JSON for checkpoints, so a resumed run keeps
  replay protection. `verify_execution_log` audits a
  recorded log and names duplicate executions, key reuse
  executed under a different fingerprint, replays with no
  prior execution, and replayed results that differ from
  the executed result, reading `unknown` on thin
  evidence. Limits stated in the module: exactly-once
  holds only inside the retention window, a takeover
  after a crash between effect and `complete` can still
  duplicate unless the downstream accepts the same key,
  and one ledger instance is one process.
- New example, `examples/run_idempotency_example.py`, and
  seeded eval, `eval/run_idempotency_eval.py` (seed 42,
  10 scenarios per family, 20 logical calls per scenario,
  60 second lease, 3600 second retention): no guard
  executed all 1000 retry storm attempts with 800
  duplicates, key-only replay fixed the storm and
  answered 200 of 400 key reuse attempts with the wrong
  result, and the ledger held duplicates and wrong
  replays at zero in every family, turned key reuse into
  200 named conflicts, executed all 400 distinct
  near-miss calls with no false replays, and executed
  400 of 600 crash and resume attempts against 600 for
  no guard. Expiry re-executions counted apart from
  duplicates, 200, as the stated retention limit. 35 new
  tests, 709 total. Also fixes `__version__`, which lagged
  one release behind the package version.

## 0.21.0 - 2026-12-30

Attention sink and sliding window KV eviction contracts.
A long generation must eventually evict keys and values,
and each simple rule fails a different shape of attention:
keep only recent tokens and the first tokens, where many
models park a large share of attention mass, fall out and
the softmax renormalises over what is left; keep the sinks
plus a window and a middle token later queries keep
returning to is gone; keep only heavy hitters and no
position is protected at all.

- New `KVEvictionRequest`, `KVEvictionPlanner`, and
  `KVEvictionContract` in `kv_eviction.py`, pure Python
  accounting with no model, GPU, or network. Callers
  supply cumulative attention mass per token and the KV
  bytes one token costs. Five policies replay the same
  requests under one token budget: full cache, sliding
  window, sink plus window, heavy hitter by cumulative
  mass with ties toward the more recent token, and sink
  plus recent window with heavy tokens filling the budget
  that protection leaves. Plans report retained mass
  overall and for the worst request, sink retention and
  recent retention as separate fractions, retained and
  evicted tokens, retained and saved bytes against the
  full cache, and the largest run of consecutive evicted
  tokens. Contracts bound retained mass, worst request
  retained mass, sink retention, and recent retention
  from below and retained token fraction from above,
  reject an empty contract, name every broken bound, and
  policy choice returns no policy when none pass.
  `verify_eviction` recomputes the set a stated policy
  should have kept and fails by name on duplicates, out
  of range or unsorted positions, a set over budget, a
  dropped sink, a dropped recent token, or any other
  selection mismatch, and reads unknown on thin evidence
  or zero total mass. Retained mass is a proxy, not task
  quality: mass records where past queries looked, and a
  token no past query needed can be the one a future
  query needs. Position renumbering after eviction,
  streaming eviction without future mass, recompute or
  offload cost, and per layer or per head budgets are
  not modelled, and the module says so.
- New example, `examples/run_kv_eviction_example.py`, and
  seeded eval, `eval/run_kv_eviction_eval.py` (seed 42,
  10 scenarios per family, 4 sequences of 1024 tokens per
  scenario, budget 128 tokens, 4 sink tokens, 64 recent
  tokens, contract retained mass at least 0.80, worst
  request at least 0.75, sink and recent retention at
  1.0, retained token fraction at most 0.20): sliding
  window retained 0.0272 of the mass in the sink only
  family and 0.4518 with sink and local mass, sink plus
  window retained 0.8934 there and collapsed to 0.1123
  when 40 heavy tokens were scattered through the
  middle, where heavy hitter and the hybrid both
  retained 0.9084. Heavy hitter won mass in the sink
  only family at 0.8219 and failed the contract anyway,
  keeping 0.12 of the recent window, while the hybrid
  passed at 0.8164; in the local only family heavy
  hitter retained 0.8322 with no sinks and the hybrid
  passed at 0.8260. Uniform mass passed no policy in
  any scenario, best retained mass 0.1796, because a
  128 token budget cannot hold mass that is everywhere.
  Chosen plans saved 448 MiB per 4 sequence batch at the
  stated 131072 bytes per token. 43 new tests, 674 total.

## 0.20.0 - 2026-12-30

KV cache quantization scale and rounding contracts. The
bit width gets the attention, but scale placement decides
the error: key outliers live in fixed channels, so per
token key scales round every quiet channel on a grid sized
for the outlier channel, and value outliers live in fixed
tokens, so per channel value scales round every quiet
token on a grid sized for the outlier token. A uniform
scheme picks one of those failures.

- New `KVQuantRequest`, `KVQuantPlanner`, and
  `KVQuantContract` in `kv_quant.py`, pure Python
  accounting with no model, GPU, or network. Callers
  supply key and value matrices for a block of tokens and
  a bit width. Quantization is symmetric with codes from
  `-qmax` to `qmax`, zero mapping to code zero exactly,
  scale equal to clip bound over `qmax` per scale group,
  and round half away from zero, all in exact rational
  arithmetic with floats converting through their decimal
  spelling. Five policies replay the same blocks: per
  tensor, per token, per channel, asymmetric per channel
  keys with per token values, and per group channel
  scales. Plans report mean and maximum absolute error
  overall and split by keys and values, root mean square
  error, clipped element count, fraction, and largest
  clipped error, bound violations against the exact
  scale over two guarantee for unclipped elements, zero
  elements preserved, and stored bytes split into codes
  and scales against a two byte per element baseline.
  Contracts bound mean error, maximum error, clipped
  fraction, and bound violations from above and
  compression ratio from below, reject an empty contract,
  name every broken bound, and policy choice returns no
  policy when none pass. `quantize_matrix` and
  `verify_quantized` check one matrix at a time:
  verification recomputes scales and codes and fails by
  name on tampered codes, scales from another block, out
  of range codes, or undeclared clipping, and reads
  unknown on empty or thin evidence. Asymmetric zero
  points, codebooks, rotations, attention output error,
  half precision scale storage, and streaming scale
  updates are not modelled, and the module says so.
- New example, `examples/run_kv_quant_example.py`, and
  seeded eval, `eval/run_kv_quant_eval.py` (seed 42, 10
  scenarios per family, 4 blocks of 64 tokens by 32
  channels per scenario, 4 bits, group size 8, contract
  mean error at most 0.15, clipped fraction and bound
  violations at 0, compression at least 3.0): with both
  outlier shapes present the asymmetric scheme was the
  only passing policy in all 10 scenarios at 0.1368 mean
  error, against 0.2876 per token and 0.3697 per channel,
  while per group scales won mean error at 0.1150 and
  failed compression at 2.667 in every family. Clean
  blocks chose per token in all 10 scenarios, key channel
  outliers chose the asymmetric scheme in all 10, value
  token outliers chose per token in all 10, and scattered
  extremes passed no policy in any scenario, best mean
  error 0.2840, because scale placement cannot isolate
  outliers that are everywhere. Clipping on constructed
  blocks cut per tensor mean error from 0.9995 to 0.0899
  at a clip ratio of 0.05 with 8 clipped elements and a
  largest clipped error of 38.0. 36 new tests, 631 total.

## 0.19.0 - 2026-12-30

Grammar constrained decoding contracts with budget aware
viability pruning. Token masking fixes invalid tokens and
premature end of sequence by construction, but it cannot
stop a model from walking one locally legal token at a
time into a corner the output budget cannot close, such
as adding array elements until the closing tokens no
longer fit. That request burns its whole budget and
returns truncated text no retry with the same budget can
repair.

- New `Grammar`, `DecodingRequest`,
  `GrammarDecodingPlanner`, and
  `GrammarDecodingContract` in `grammar_decoding.py`,
  pure Python accounting with no model, GPU, or network.
  The grammar is a deterministic automaton over whole
  caller tokens with accepting states and an end of
  sequence token; each request carries per step candidate
  tokens with caller scores and an output budget that
  includes end of sequence. Three policies replay the
  same requests with greedy choice: `unconstrained` picks
  the top candidate, `masked` removes candidates with no
  transition from the current state and end of sequence
  outside accepting states, and `viable` additionally
  keeps only candidates whose next state can still reach
  acceptance and emit end of sequence inside the tokens
  remaining, using exact shortest distances to acceptance
  from a reverse breadth first search. Every request ends
  in one recorded outcome: completed valid, invalid token,
  premature end of sequence, dead end with the remaining
  tokens a server would have wasted, no allowed candidate,
  truncated at the budget, or stream exhausted. Plans
  report valid fraction, failure counts, mean tokens
  emitted, score loss per emitted token against the top
  candidate, mean allowed vocabulary fraction, forced
  steps, and doomed remaining tokens. Contracts bound
  valid fraction from below and invalid tokens, dead
  ends, stalled requests, and mean score loss from above,
  reject an empty contract, name every broken bound, and
  policy choice returns no policy when none pass.
  Context free nesting beyond caller unrolled states,
  tokenizer splits, sampling, mask kernel cost, and retry
  or repair are not modelled, and the module says so.
- New example, `examples/run_grammar_decoding_example.py`,
  and seeded eval, `eval/run_grammar_decoding_eval.py`
  (seed 42, 10 scenarios per family, 30 requests per
  scenario, contract valid fraction at least 0.95,
  invalid, dead end, and stalled requests at 0, mean
  score loss per token at most 0.60): in the nested loop
  family masked decoding dead ended on all 30 requests
  per scenario at 13.0 mean tokens while viability
  completed every request at 16.0 tokens and 0.318 score
  loss, and unconstrained failed the same way as masked.
  Invalid top token and premature end of sequence
  families failed unconstrained on all 30 requests and
  completed under both constrained policies at score
  losses of 0.080 and 0.319. Clean output completed
  under every policy at zero score loss. Removing the
  closing tokens from the candidate lists failed every
  policy: viability stalled on all 30 requests instead of
  dead ending, because pruning cannot invent a token the
  model never offers. Nothing ran on a GPU, and the
  module says so.
- 595 unit tests, standard library only, Python 3.10 and newer.

## 0.18.0 - 2026-12-30

Prefix-aware request routing contracts for multi-replica
inference serving. Prefix reuse, paged blocks, and
admission said what one replica cache holds, but not
which replica a request should go to when several hold
different prefixes. Pure cache affinity maximises hits
and lets a hot shared prefix pin the load to one
replica until queueing delay eats the prefill saving;
load-only routing spreads evenly and recomputes
prefixes neighbours already hold.

- New `PrefixRoutingPlanner`, `Replica`,
  `RoutingRequest`, and `PrefixRoutingContract` in
  `prefix_routing.py`, pure Python accounting with no
  model, GPU, or network. Each replica holds a prefix
  cache with token capacity and least recently used
  eviction; cached prefix tokens skip prefill, a miss
  inserts the full prefix, and a prefix larger than the
  cache is never admitted. Four policies replay the
  same stream: `round_robin`, `least_loaded` by queued
  backlog tokens with idle ties spread by request
  count, `cache_affinity` by longest believed match,
  and `bounded_affinity`, which routes to a holder only
  within a caller backlog slack of the least loaded
  replica and otherwise accepts the recompute and
  plants the prefix elsewhere. Latency is queue wait
  plus service at a fixed caller token rate. A router
  view refreshed only every N requests makes insertions
  and evictions invisible inside the window, and a
  request routed to a believed holder that no longer
  holds the prefix counts as a stale route. Plans
  report hit token fraction, prefill tokens computed,
  stale routes, mean and p95 latency, largest replica
  share, a Jain index over replica busy tokens, SLO
  violations, and evictions. Contracts bound hit
  fraction, p95 latency, replica share, and stale route
  fraction, reject an empty contract, name every broken
  bound, and policy choice returns no policy when none
  pass. Batching, decode, partial overlap between
  prefixes, and time based advertisement lag are not
  modelled, and the module says so.
- New example, `examples/run_prefix_routing_example.py`,
  and seeded eval, `eval/run_prefix_routing_eval.py`
  (seed 42, 10 scenarios per family, contract hit
  fraction at least 0.80, p95 at most 0.25 seconds,
  replica share at most 0.50, stale route fraction at
  most 0.05): under a hot shared prefix pure affinity
  hit 1.000 of prefix tokens and failed every scenario
  at p95 1.536 seconds and 0.740 replica share, while
  bounded affinity traded 0.014 of hit fraction for
  p95 0.095 seconds and was the only policy to pass.
  Uniform seeded prefixes hit 1.000 under affinity
  against 0.488 for round robin. Cold start was the
  honest loss for the leash: bounded affinity was worse
  on hit fraction (0.959 against 0.968) and p95 (0.074
  against 0.058), and pure affinity was chosen. Small
  cache churn passed under no policy, affinity hitting
  0.319 against 0.082 for round robin. A router view
  refreshed every 25 requests produced 29.5 stale
  routes per scenario under affinity and cut its hit
  fraction to 0.116 against 0.200 under a fresh view
  on the same streams. Nothing ran on a GPU, and the
  module says so.
- 560 unit tests, standard library only, Python 3.10 and newer.

## 0.17.0 - 2026-12-30

Paged attention block table copy-on-write fork contracts.
Prefix reuse said whether cached state may be reused, but
not what happens when a sequence forks and two block
tables point at the same physical blocks. If both branches
append different tokens into a shared partial tail block,
the second writer overwrites the first, neither sequence
errors, and generation continues from a history that is
partly the other branch history.

- New `PagedBlockManager`, `PagedBlockPlanner`, and
  `PagedBlockContract` in `paged_blocks.py`, pure Python
  accounting with no model, GPU, or kernel. Physical
  blocks hold caller token ids so corruption is a read-back
  mismatch, not a claim. Three fork modes share one
  manager: `copy_on_write` shares every block at fork and
  copies only a shared partial tail before appending into
  it, at most one block minus one token per append;
  `eager_copy` copies the whole prefix per branch;
  `shared_mutable` writes in place and is the unsafe
  baseline that shows the corruption. Allocation is
  atomic, so a create, fork, or append that cannot get
  every block it needs raises `BlockAllocationError` and
  leaves contents, tables, and reference counts unchanged.
  Blocks return to the pool only at reference count zero,
  reuse is lowest free id first, and `audit` re-derives
  every reference count from the live tables. The planner
  replays an operation list tracking expected tokens
  independently, counts corrupted sequences even if later
  freed, and counts steps lost because their sequence
  never became live. Contracts bound corrupted sequences,
  leaked blocks, tokens copied, allocation failure
  fraction, and peak block fraction, reject an empty
  contract, and mode choice returns no mode when none
  pass. Truncation, eviction, swapping, multi-worker races,
  and hash based prefix lookup are not modelled, and the
  module says so.
- New example, `examples/run_paged_blocks_example.py`, and
  seeded eval, `eval/run_paged_blocks_eval.py` (seed 42,
  10 scenarios per family, contract at most 0 corrupted
  sequences, 0 leaked blocks, 4096 tokens copied, and 0.05
  allocation failure fraction): shared mutable writing
  corrupted 7 of 8 beam branches and 31 of 32 fanout
  branches with no error raised, while copy-on-write
  copied 67 and 240 tokens against eager copy at 8259 and
  65776. Append heavy branches passed under both safe
  modes. Churn cycles leaked zero blocks. Pool exhaustion
  passed under no mode, copy-on-write failing 0.413 of
  steps and eager copy 0.908, with zero corruption from
  atomic allocation. Forking at an exact block boundary
  corrupted nothing even under shared_mutable, which is
  how a missing guard hides from a boundary-only test
  suite. Nothing ran on a GPU, and the module says so.
- 512 unit tests, standard library only, Python 3.10 and newer.

## 0.16.0 - 2026-12-28

Prefill and decode disaggregation KV transfer contracts.
Capacity, admission, prefix reuse, and batch fairness said
whether sequences fit and which one runs next, but not what
happens when prefill and decode sit on different workers and
the key-value state has to cross a shared interconnect
before decode can start. A bulk prompt moves a large block
of state, every interactive request ready behind it waits
for the whole block because a transfer in flight is not
preempted, and time to first token fails on the link while
both worker pools look healthy in their own dashboards.

- New `KVTransferPlanner`, `TransferRequest`, and
  `KVTransferContract` in `kv_transfer.py`, pure Python
  accounting with no model, GPU, or network. The caller
  states a prefill rate, key-value bytes per prompt token,
  and a link bandwidth. Prefill runs first come first
  served on one engine, each prefill releases one transfer
  onto one shared serial nonpreemptive link, and decode
  starts when both are done. Layerwise overlap is a caller
  fraction that releases the transfer partway through
  prefill. Plans report per-request prefill, transfer wait,
  and time to first token, plus mean, p95, and maximum time
  to first token, deadline miss fraction over budgeted
  requests, slowdown against the same request alone on an
  empty system, link busy time and utilisation, and mean
  time to first token and miss fraction by tenant.
- Four policies share one simulation: `fcfs` in transfer
  ready order, `smallest` by fewest key-value bytes,
  `deadline` by earliest stated time to first token
  deadline with unbudgeted requests last, and `fair_share`
  by fewest bytes moved per tenant so far. The link is work
  conserving and never idles for a future request.
  `break_even_prompt_tokens` prices recomputing the prompt
  on the decode worker against moving its state and returns
  `None` when one mode wins at every length.
  `link_load_ratio` states offered transfer work over a
  window, above 1 meaning no ordering policy drains it.
  Contracts bound mean and p95 time to first token, deadline
  miss fraction, and mean slowdown, name every bound that
  broke, and reject an empty contract and a slowdown bound
  below 1. Policy choice keeps candidates passing the
  contract, picks the lowest mean time to first token, and
  returns no policy at all when none pass, with every
  candidate scored. Decode capacity and deadline honesty
  are not modelled, and the module says so.
- New example, `examples/run_kv_transfer_example.py`, and
  seeded eval, `eval/run_kv_transfer_eval.py` (seed 42, 10
  scenarios per family, contract at most 2.0 seconds mean
  time to first token and at most 0.01 deadline miss
  fraction): six bulk prompts ahead of an interactive
  stream left the interactive tenant at 0.72 worst tenant
  miss under arrival order, cleared by the other three
  policies. Small loose budget transfers queued ahead of a
  large tight budget transfer gave smallest-first the best
  mean time to first token, 1.294 seconds, with half the
  large requests missing, and only deadline ordering
  passed, at 1.842 seconds. Offered work far past link
  capacity faulted every policy, smallest-first still
  missing 0.802 of deadlines. A tenant sending many tiny
  requests stayed ahead under fair_share on a low byte
  count, about a fifth of the urgent tenant requests
  missing. On a link at a tenth of the bandwidth nothing
  queued and every request still missed at slowdown 1.0,
  with recompute cheaper past the 52 token break-even.
  Nothing ran on a GPU, and the module says so.
- 474 unit tests, standard library only, Python 3.10 and newer.

## 0.15.0 - 2026-12-28

Continuous batching admission fairness contracts. Capacity
planning said how many sequences fit, but not which waiting
sequence gets the next free slot. Shortest-first admission
keeps mean latency low while one long request is passed by
every short request that arrives after it, and strict
priority admission does the same to a low tier under a steady
stream of higher tiers. Both look healthy in a throughput
dashboard, because the batch stays full either way.

- New `BatchFairnessPlanner`, `BatchRequest`, and
  `BatchFairnessContract` in `batch_fairness.py`, pure Python
  accounting with no model, GPU, or network. The model is a
  fixed number of sequence slots, one token per running
  sequence per step, and admission whenever a slot is free.
  Plans report per-request wait, slowdown, and overtakes, a
  later arrival admitted at an earlier step, plus maximum and
  p95 wait, mean and maximum slowdown, the Jain index over
  per-tenant mean slowdown, and mean wait by tenant and by
  priority tier, so the tier or tenant that paid is named.
- Four policies share one simulation: `fcfs` in arrival
  order, `shortest` by fewest output tokens, `priority` by
  highest tier, and `aging`, which adds one effective
  priority point per caller interval spent waiting.
  `promotion_bound_steps` states the aging bound for the
  workload, the tier gap times the interval, after which
  fresh arrivals stop passing a waiting request and only
  requests already waiting or running can still be ahead.
  Fairness contracts bound maximum wait, maximum overtakes,
  minimum Jain index, and mean slowdown, name every bound
  that broke, and reject an empty contract and a slowdown
  bound below 1. Policy choice keeps candidates passing the
  contract, picks the lowest mean slowdown, and returns no
  policy at all when none pass, with every candidate scored.
  No policy enforces a per-tenant quota, and the module says
  so.
- New example, `examples/run_batch_fairness_example.py`, and
  seeded eval, `eval/run_batch_fairness_eval.py` (seed 42, 10
  scenarios per family, contract at most 120 steps maximum
  wait, at most 40 overtakes, at least 0.70 Jain index, at
  most 5 mean slowdown): in the short stream family,
  shortest admission had the best mean slowdown, 1.86
  against 3.98, while the long request waited 186 steps with
  56 overtakes. In the priority flood family, strict
  priority left the low tier request waiting 242 steps with
  45 overtakes, and aging capped it at 47 steps and 6
  overtakes, near the 50 step promotion bound, and was
  chosen. One tenant flooding the queue faulted every
  policy, maximum wait 600 steps and no policy passing,
  with a 0.99 Jain index because both tenants were equally
  badly served. Low tier requests aged past a fresh urgent
  tier were the aging harm case, urgent mean wait 710 steps
  against 46 under strict priority. Nothing ran on a GPU,
  and the module says so.
- 448 unit tests, standard library only, Python 3.10 and newer.

## 0.14.0 - 2026-12-28

Prefix KV cache reuse safety contracts. Prefix planning
priced how much reuse an ordering gets, but not whether a
given reuse was allowed: in a shared cache a private segment
under a slot name another tenant also uses can be served
across the tenant boundary, revised content can keep serving
old key-value state under the same slot, and a block past its
stated lifetime can be reused as if fresh. Each looks like a
hit in a hit-rate dashboard.

- New `PrefixReusePlanner`, `ReuseSegment`, `ReuseRequest`,
  and `PrefixReuseContract` in `prefix_reuse.py`, pure Python
  accounting with no model, GPU, or network. Segments carry a
  slot key, token count, public or private scope, and a
  content version. Reuse is block aligned and segment aligned,
  the first non-reusable block ends reuse for the request,
  computed blocks are admitted, and eviction is least recently
  used with evictions attributed to the tenant that wrote the
  evicted block, next to per-tenant reused tokens. Block age
  runs from the write and reuse does not refresh it.
- Four identity policies share one simulation: `naive` by slot
  key only, `tenant` with blanket tenant isolation, `versioned`
  with content version plus private scoping and public
  sharing, and `guarded` adding a caller time-to-live where an
  expired block is a miss and a counted expiration. Fault
  blocks split into cross-tenant, stale, and expired counters,
  and one block can carry several kinds. Contracts bound fault
  blocks, reuse rate, and evictions per requested block, name
  every bound that broke, and reject an empty contract. Policy
  choice keeps candidates passing the contract, picks the
  highest reuse rate, and returns no policy at all when none
  pass, with every candidate scored.
- New example, `examples/run_prefix_reuse_example.py`, and
  seeded eval, `eval/run_prefix_reuse_eval.py` (seed 42, 10
  scenarios per family, contract zero fault blocks and at
  least 0.40 reuse rate, one seeded fault kind per family):
  where tenants shared a private slot name, naive reuse was
  0.992 with 1,680 cross-tenant fault blocks, while versioned
  kept 0.963 reuse with zero faults and blanket tenant
  isolation fell to 0.933. A mid-window version bump left
  naive and tenant identity serving 1,920 stale blocks at
  0.992 and 0.967 reuse. Request gaps wider than the block
  lifetime were the guarded harm case, zero reuse and no
  policy passing, against 1,404 expired fault blocks for every
  unguarded policy. Rotating prefixes through a small cache
  faulted nobody, reused nothing, and evicted about 3,780
  blocks per scenario under every policy. Nothing ran on a
  GPU, and the module says so.
- 421 unit tests, standard library only, Python 3.10 and newer.

## 0.13.0 - 2026-12-27

LoRA adapter swap contracts. Capacity, prefix reuse, draft
acceptance, step scheduling, and eviction recovery were
measurable before deployment, but adapter residency was not:
only resident adapters are free to use, a request naming a
non-resident adapter pays a load stall, and loading one
adapter into a full cache evicts another. Which failure a
given capacity and eviction policy produces, a rare stall, a
steady tax, or a thrash cycle where every request loads, was
discovered under load.

- New `AdapterSwapPlanner`, `Adapter`, `AdapterRequest`, and
  `AdapterSwapContract` in `adapter_swap.py`, pure Python
  accounting with no model, GPU, or network. Load cost is a
  fixed term plus adapter size at a required caller
  bandwidth. Requests run on one serial server in arrival
  order, so a load stall delays every request queued behind
  it. An adapter larger than the whole capacity loads
  transiently on every request and the plan says so per
  request. Plans report per-request hit, load, or bypass
  outcome, load seconds, and latency, plus mean latency
  slowdown against an all-resident baseline run of the same
  workload.
- Four policies share one simulation: `lru`, `lfu` with
  least-recent tie-breaking, `admission` behind a
  second-touch filter so one-hit adapters never evict a
  resident, and `pinned`, which preloads a caller-named set
  before the window and never evicts it, so a wrong pin set
  shows up as a bypass on every other request. Pins that
  exceed capacity are rejected up front. Swap contracts bound
  load fraction, total load seconds, and mean latency
  slowdown, name every bound that broke, and reject an empty
  contract and a slowdown bound below 1. Policy choice keeps
  candidates passing the contract, picks the lowest mean
  latency, and returns no policy at all when none pass, with
  every candidate scored.
- New example, `examples/run_adapter_swap_example.py`, and
  seeded eval, `eval/run_adapter_swap_eval.py` (seed 42, 10
  scenarios per family, contract at most 0.35 load fraction
  and 3x mean latency slowdown): five adapters rotating
  against room for four thrashed lru, lfu, and admission
  identically at 1.000 load fraction and 2.461s mean latency,
  and only pinning four passed, at 0.200 and 0.044s. In the
  one-hit family the admission filter cut load fraction from
  0.417 to 0.250 and mean latency from 0.376s to 0.091s, yet
  still failed the slowdown bound at 4.55x; lfu matched lru
  at 0.417. Where the hot set fit, admission was pure cost,
  0.050 against 0.025 load fraction. A pin set naming two
  cold adapters was the harm case, 0.322 load fraction and
  0.178s against 0.024s for lru, and the contract refused it
  while lru passed. Nothing ran on a GPU, and the module
  says so.
- 393 unit tests, standard library only, Python 3.10 and newer.

## 0.12.0 - 2026-12-27

KV cache preemption recovery contracts. Admission, prefix
reuse, draft acceptance, and step scheduling were measurable
before deployment, but eviction recovery was not: when a
running batch outgrows the cache, a sequence is preempted and
brought back by recomputing its context or by swapping its
key-value state out to host memory and back. Which one is
cheaper flips at a break-even context length, and a resumed
sequence that only just fits can be evicted again and again.
Both failures were discovered under load.

- New `PreemptionPlanner`, `RecoveryCostModel`,
  `RunningSequence`, and `RecoveryContract` in
  `preemption.py`, pure Python accounting with no model, GPU,
  or network. Recompute costs a fixed term plus context tokens
  at a required caller rate. Swap costs a fixed term plus the
  round-trip transfer of context tokens at required caller
  bytes per token and bandwidth. Decode is one token per
  running sequence per step at a flat caller step cost.
  Recovery is charged on resume as one serial stall, initial
  prefill is not charged, and a sequence whose final context
  exceeds capacity is rejected up front.
- Break-even context length solves the two linear costs and
  returns `None` when one mode wins at every length, so swap
  never pays on this link is a stated answer. Three policies
  share one simulation: `recompute`, `swap`, and `cheapest`,
  which prices both modes at each victim's context when
  evicted. Victims are lowest priority first, then latest
  arrival, then largest context. Plans report per-sequence
  completion, preemptions, and recovery modes, plus makespan
  against an uncapacitated baseline run of the same workload.
- Anti-thrash resume guard: after a caller-set number of
  preemptions, a sequence only resumes when the cache has
  room for its full final context, so it cannot be evicted
  for growth it was always going to do. Recovery contracts
  bound preemptions per sequence, total recovery seconds, and
  makespan slowdown, name every violator, and reject an empty
  contract. Policy choice keeps candidates passing the
  contract, picks the fastest makespan, and returns no policy
  at all when none pass, with every candidate scored.
- New example, `examples/run_preemption_example.py`, and
  seeded eval, `eval/run_preemption_eval.py` (seed 42, 10
  scenarios per family, contract at most 3 preemptions per
  sequence and 2.5x slowdown): long contexts on a fast link
  made swap the honest winner, 2.995s against 3.497s
  makespan, with cheapest tracking swap. Short contexts with
  a fixed swap cost were the harm case, swap at 1.636s
  against 0.851s, and cheapest never swapped. A slow link
  made swap catastrophic at 20.935s and cheapest refused it
  in every scenario. In the thrash family the guard cut
  preemptions from 7.2 to 3.4 and recovery from 0.077s to
  0.034s, lifting contract pass from 0.00 to 1.00 at 2.263s
  against 2.212s makespan. Nothing ran on a GPU, and the
  module says so.
- 364 unit tests, standard library only, Python 3.10 and newer.

## 0.11.0 - 2026-12-27

Chunked prefill scheduling and latency contracts. Prefix
reuse, cache capacity, and draft acceptance were measurable
before deployment, but step scheduling was not: one long
prompt placed beside running decodes stalls every stream for
the length of its prefill, and the token budget that prevents
the stall can just as easily starve the newcomer or bury it
in chunk overhead. Which failure a given budget produces was
discovered under load.

- New `ChunkedPrefillPlanner`, `ServeRequest`,
  `StepCostModel`, and `LatencyContract` in
  `chunked_prefill.py`, pure Python accounting with no model,
  GPU, or network. Step cost is explicit and linear: step
  overhead, plus prefill tokens at a required caller rate,
  plus decoding sequences at a required caller rate measured
  at the batch being planned, plus a per-chunk overhead on
  steps that carry prefill. Tokens land at the end of their
  step and completing prefill emits the first output token.
- Two policies under one admission rule. At most
  `max_running_sequences` occupy the server counting a
  part-prefilled sequence, waiting requests start in priority
  order, and a started prefill is never preempted by a later
  arrival. Chunked reserves decode tokens against the token
  budget first and spends the remainder on the next prompt
  slice. Unchunked prefills one whole prompt beside the
  decodes with no budget, the honest hybrid-batch baseline.
  Plans report per-request time to first token, largest and
  mean inter-token gap, chunk count, and completion, plus
  makespan, throughput, idle time, longest step, and starved
  steps, the steps where the decode batch alone filled the
  budget and a waiting prompt made no progress.
- Latency contracts state bounds on time to first token,
  inter-token gap, and throughput, name every request that
  broke a bound, and reject an empty contract. The report
  counts gap samples, so a pass over single-token replies is
  visible as a pass over zero samples. Token budget choice
  scores candidates, keeps those passing the contract, picks
  the fastest makespan preferring the smaller budget on ties,
  and returns no budget at all when none pass, with every
  candidate scored.
- New example, `examples/run_chunked_prefill_example.py`, and
  seeded eval, `eval/run_chunked_prefill_eval.py` (seed 42,
  10 scenarios per family, contract time to first token at
  most 1.0s and gap at most 0.02s): four long prompts
  arriving beside eight decodes stalled streams at a 0.1771s
  worst gap unchunked, and a 512-token budget cut it to
  0.0165s, passing in 0.90 of scenarios against 0.00, at
  0.940s against 0.580s worst time to first token and 1.401s
  against 1.338s makespan. Short prompts that already fit
  the budget were identical under both policies. A 64-token
  budget was the harm case, gap 0.0061s but worst time to
  first token 1.719s and makespan 1.908s, passing nowhere.
  Forty decodes against a 32-token budget starved the
  waiting prompt for 110.4 steps on average and landed it at
  3.829s while the gap stayed healthy. Budget choice over
  64 to 2048 found a passing budget in every scenario and
  picked 512 every time. Nothing ran on a GPU, and the
  module says so.
- 335 unit tests, standard library only, Python 3.10 and newer.

## 0.10.0 - 2026-12-27

Speculative decoding acceptance contracts. Capacity and prefix
reuse were measurable before deployment, but draft and target
pairing was not: whether a draft model speeds decoding up or
slows it down depends on acceptance rate, draft cost, and
verification cost, and the slowdown case is usually discovered
after rollout.

- New `SpeculativePlanner`, `AcceptanceContract`, and
  `AdaptiveDraftLength` in `speculative.py`, pure Python
  accounting with no model, GPU, or network. Expected tokens per
  round follow the standard closed form, expected cost is draft
  length times draft cost ratio plus verification cost ratio in
  plain-token units, and the acceptance rate is a required input
  with no default. Verification cost defaults to one plain token
  and is explicit, because the approximation breaks in compute
  bound batches.
- Break-even acceptance solves where expected speedup crosses
  one and returns `None` when no acceptance rate can win.
  Draft length choice scores a range, prefers shorter on ties,
  and reports whether the best length beats plain decoding at
  all. Acceptance contracts score recorded round traces against
  caller bounds on acceptance, realised speedup, and wasted
  draft fraction, naming every failed clause.
- Acceptance estimation uses the maximum likelihood per-token
  rate, total accepted over total accepted plus rounds ending
  in rejection. Accepted over drafted understates the rate
  because a rejection truncates the round, and gating on the
  plain share punishes the long cheap drafts that win. The
  wasted fraction keeps the plain share, and the two clauses
  can pull against each other, which the eval shows.
- The adaptive controller sets draft length from a sliding
  window estimate and returns zero, meaning decode plainly,
  when no length beats plain decoding. A frozen window cannot
  notice recovery, so the eval probes periodically and charges
  the probes.
- New example, `examples/run_speculative_example.py`, and seeded
  eval, `eval/run_speculative_eval.py` (seed 42, 10 scenarios
  per family, 2048 tokens per scenario): high acceptance won
  2.440 times over at fixed draft length five. Low acceptance
  was the harm case, 0.675 times plain speed at fixed length,
  with the adaptive controller capping the loss at 1.007 rather
  than manufacturing a gain, and the contract failing both.
  Acceptance dropping halfway left fixed length at 1.235 and
  adaptive at 1.520. An expensive draft lost at fixed length,
  0.838, and won at the optimal short length, 1.101. A
  verification cost of 2.5 cut the high acceptance win to
  1.217, and the adaptive long drafts passed the contract in
  only half the scenarios because the wasted-fraction clause
  objects to what the speedup clause rewards. Nothing ran on a
  GPU, and the module says so.
- 301 unit tests, standard library only, Python 3.10 and newer.

## 0.9.0 - 2026-12-27

KV cache capacity and admission planning. Prefix reuse was
measurable before sending requests, but capacity was not: how many
sequences can decode together before the key-value cache exhausts
device memory, what a quantized cache buys in concurrency, and
what admission policy avoids preemption were all discovered under
load.

- New `KVCachePlanner` in `kv_capacity.py`, pure Python accounting
  with no model, GPU, or network. `ModelShape` sizes the cache
  from layers, key-value heads (so grouped-query attention counts
  correctly), and head dimension. `DeviceBudget` splits device
  memory into weights, caller reserve, and cache.
  `KVPrecision` carries bytes per element, per-block overhead, and
  a required caller-measured quality penalty with no default, so a
  quantized option cannot enter a comparison with an unstated cost.
- Reserve-for-decode admission: a sequence is admitted only when
  prompt plus maximum output, rounded to whole allocation blocks,
  fits the remaining capacity, so admitted sequences always finish
  without preemption. Plans report admitted, deferred, and
  oversized sequences by name, block rounding waste, utilisation,
  and reserved-but-unused tokens against expected output. Priority
  tiers, then arrival order; deliberately not shortest-first.
  Sliding window caps are supported as an architecture property.
- Precision choice under a quality budget: `choose_precision`
  excludes precisions over the penalty budget before counting,
  then picks the plan admitting the most requests, preferring the
  smaller penalty on ties, and raises when nothing fits the
  budget instead of silently exceeding it.
- New example, `examples/run_kv_capacity_example.py`, and seeded
  eval, `eval/run_kv_capacity_eval.py` (seed 42, 10 scenarios per
  family, 4096 token fp16 cache): with long outputs, prompt-only
  admission preempted 44.4 times per scenario and recomputed
  25156 tokens, yet finished in fewer decode steps (2438 against
  2931) because the model charges nothing for prefill recompute.
  Reservation bought zero recompute and a completion guarantee at
  a concurrency cost, stated as a trade, not a free win. Short
  outputs made reservation nearly free. Oversized sequences
  finished nothing on the naive side (retry to the step cap) while
  the planner named them and finished the rest. An 8-bit cache at
  a scenario-stated penalty doubled capacity and cut steps from
  2327 to 1370; the eval judges capacity only, not the penalty.
  Nothing ran on a GPU, and the module says so.
- 267 unit tests, standard library only, Python 3.10 and newer.

## 0.8.0 - 2026-12-27

Prompt prefix cache planning. Whether a model server reuses the
key-value state of a shared prompt prefix depends on prompt
structure, request order, and what is allowed into a finite
cache, and none of that was measurable before sending requests.

- New `PrefixCachePlanner` in `prompt_cache.py`, a pure Python
  planning and accounting module with no model, GPU, or network.
  Callers describe prompts as ordered `PromptSegment` values
  (content key plus token count, so prompt text stays out of
  plans), supply cache capacity, block size, and a
  `CacheCostModel` of miss, hit, and write rates per token, and
  get a `CachePlan` with per-request cached, computed, and
  written tokens, evictions, and estimated cost, plus JSON via
  `to_dict()`. Exported `PrefixCachePlanner`, `CacheRequest`,
  `PromptSegment`, `CacheCostModel`, `CachePlan`, and
  `PlannedRequest`.
- The cache model is explicit: reuse is block aligned and must be
  a contiguous prefix, block identity comes from segment keys and
  offsets (same content at a different offset is a different
  block, which can undercount but never invents reuse), and
  eviction is least recently used over blocks. Rates are caller
  inputs, never built-in prices.
- Two mechanisms. Shared-block admission (the default) admits
  only blocks appearing in at least two requests in the batch,
  so unique suffixes cannot evict the shared prefix;
  `admission="all"` is the naive baseline. Cache-aware ordering
  greedily picks, inside the highest remaining priority tier,
  the request with the most currently reusable prefix, then the
  most blocks shared with remaining work, then arrival order.
  Priority tiers are never crossed. Capacity below one block,
  duplicate request ids, and negative or non-finite rates are
  rejected at construction or planning time.
- New example, `examples/run_prompt_cache_example.py`, and
  seeded eval, `eval/run_prompt_cache_eval.py` (seed 42, 10
  scenarios per family, 16 token blocks, unit rates miss 1.0,
  hit 0.1, write 0.25): interleaved groups sharing 512 token
  prefixes in a 768 token cache reused 0 mean tokens in arrival
  order and 5222 planned, cutting mean computed tokens from
  7798 to 2576 and estimated cost from 9748 to 3354. An already
  grouped single prefix and a fully unique batch gained no reuse
  from ordering, with identical computed tokens on both sides,
  and prefixes larger than the cache reused nothing under either
  ordering. The eval measures planning mechanics under the
  stated model, not a real server or workload.

## 0.7.0 - 2026-12-27

Graceful degradation fallback chains. When a primary tool
failed, the model had to notice the failure observation and
pivot to a substitute tool on a later step, spending a model
call and depending on the model knowing which tools substitute
for which.

- New `FallbackPolicy` on `AgentLoop` (also accepted as a plain
  chains dict): per primary tool, an ordered list of substitute
  tools tried inside the same step until one succeeds or the
  chain runs out. A plain tool name passes the primary arguments
  through; `FallbackStep` maps argument names from the primary
  call and adds static arguments, with mapped values overlaying
  static defaults. A mapped source the primary call did not
  carry fails that attempt with a validation error before
  anything runs. Chains hold at most 8 steps, may not repeat a
  tool or contain the primary, and every named tool must be
  registered before the loop is constructed, so a typo fails at
  startup instead of mid-outage.
- Chains trigger on `tool_error`, `circuit_open`,
  `rate_limited`, `deadline_exceeded`, and `deadline_overrun`;
  `trigger_kinds` can narrow the set. Validation errors, unknown
  tools, and allowlist denials never trigger and are rejected as
  trigger kinds, because degrading around a deterministic caller
  or configuration error would mask the bug. A deadline denial
  can degrade to a cleanup tool that may spend the reserve.
- Every fallback attempt goes through the full execution path:
  a fresh deadline slice, allowlist, circuit breaker, retry cap,
  loop detector, rate limiter, argument validation, and the
  token and cost charge. A circuit-open or rate limited fallback
  is skipped by denial and the chain moves on. A budget stop
  during a fallback charge ends the run, and loop detection
  stops the chain where it stands. The retry cap and the
  blocked-attempts limit on an open circuit are rescuable: a
  fallback success continues the run degraded, and the fatal
  stands when no fallback succeeds. Attempts count as executed
  actions, so repeated rescued calls still trip loop detection.
  Chains are one level deep; a fallback tool's own chain does
  not fire for a fallback attempt.
- Observations record the outcome: `served_by` names the
  substitute that produced the output, and `fallback_attempts`
  lists the primary attempt and every fallback attempt with
  arguments, error kinds, and deadline slices. An exhausted
  chain reports the last attempt with an error summarising every
  attempt, and the primary failure stays in the failure list
  even when a step was rescued. Exported `FallbackPolicy`,
  `FallbackStep`, `FallbackAttempt`, `FALLBACK_TRIGGER_KINDS`,
  and `DEFAULT_TRIGGER_KINDS`. Checkpoint format version is
  unchanged and older observation dicts still load; supply the
  same policy on resume. Replay re-executes the attempt that
  decided the observation, the serving fallback or the last
  attempt, with its recorded arguments and slice.
- New example, `examples/run_fallback_example.py`, and seeded
  eval, `eval/run_fallback_eval.py` (seed 42, 10 scenarios per
  family, primary 100 tokens per call, fallback 40, synthetic
  templates, naive model that never pivots): a primary outage
  succeeded in 1.00 of scenarios with the chain against 0.00
  without, in 2.00 mean steps against 5.70. A healthy primary
  was untouched, with zero fallback calls. With both tools down
  success stayed 0.00 on both sides at 1190 mean tokens against
  974, because the chain tries a substitute inside every step
  when nothing can serve it. A flaky primary succeeded on both
  sides, sooner with the chain, with every answer served by the
  degraded source.

## 0.6.0 - 2026-12-26

Deadline budget propagation. The time budget was discovered at
the top of the next loop iteration, so one slow tool could
spend the whole budget, including the time needed to finish or
clean up, and the next step simply failed.

- New `DeadlinePolicy` on `AgentLoop`: every tool call is
  granted a slice of the remaining wall-clock budget before it
  starts, recorded on the observation as `deadline_seconds`.
  Ordinary tools may only spend `max_seconds` minus
  `cleanup_reserve_seconds`; tools named in `cleanup_tools` may
  spend the reserve. `default_tool_seconds` and `tool_seconds`
  cap one call's slice, `min_tool_seconds` is the smallest
  slice worth starting, and `split_across_remaining_steps`
  divides the usable remainder by the steps still available,
  with the minimum slice as a floor on the fair share. A
  reserve that leaves no usable time, or a cap below the
  minimum slice, is rejected at construction.
- A call that cannot be granted the minimum slice is denied
  before execution with a recoverable `deadline_exceeded`
  observation: the handler does not run, no tool tokens or cost
  are charged, and the reserve stays intact for a finish action
  or a cleanup tool. The gate runs before the guardrails, so a
  denied call spends no rate limit token and feeds no loop
  counter. Repeated denials do not stop the run; the step
  budget bounds a model that ignores them.
- Cooperative handlers opt in with `accepts_deadline=True` on
  `ToolSpec` and receive the granted slice as a
  `deadline_seconds` keyword, injected by the registry and
  rejected if declared in the argument schema. A handler that
  returns past its slice has its output discarded with a
  recoverable `deadline_overrun` observation; its side effects
  stand, the overrun counts toward the retry cap, and a handler
  that raises keeps its own failure kind. With no policy, each
  call is granted the whole remainder, which still propagates a
  deadline and denies a call that starts after the budget is
  spent. The slice is recorded only when a policy is configured
  or the handler is cooperative, so deterministic traces stay
  identical run to run.
- New `FailureKind.DEADLINE_EXCEEDED` and
  `FailureKind.DEADLINE_OVERRUN` (both recoverable, neither
  retryable), `DeadlineExceededError`, `DeadlineOverrunError`,
  and exported `DeadlinePolicy` and `DeadlineSlice`.
  `BudgetTracker.deadline_slice` computes grants directly.
  Elapsed time is now recorded after each tool call, so
  checkpoints carry true elapsed time and a resumed run
  inherits the usable time already spent; supply the same
  policy on resume. Checkpoint format version is unchanged and
  older observation dicts still load. Replay does not
  re-execute deadline denials, passes the recorded slice to
  cooperative handlers, and re-runs overrun calls, which
  mismatch if they now return inside the slice.
- New example, `examples/run_deadline_example.py`, and seeded
  eval, `eval/run_deadline_eval.py` (seed 42, 10 scenarios per
  family, 10s budget, 2s reserve, 3s cap, 0.5s minimum slice,
  synthetic templates): a slow tool that ignores its deadline
  reached cleanup and finish in 1.00 of scenarios with the
  policy and 0.00 without, at mean work successes of 0.00
  against 2.00 because late output is discarded. Cooperative
  work succeeded on both sides at 3.00 mean calls with the cap
  against 2.00 without, short calls saw zero denials, and a
  late start below the minimum slice was refused in all 10
  scenarios, success 0.00 against 1.00 without the policy.
- Test suite grows from 143 to 178 tests.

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
