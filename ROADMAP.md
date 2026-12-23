# CleanJepa 2.0 Roadmap

## Vision

CleanJepa 2.0 will provide **PyTorch infrastructure for predictive representation learning**.
Researchers should be able to bring their own models and training loops, express a new
joint-embedding predictive architecture (JEPA), diagnose what limits learning, and reduce
the cost of training it.

The core abstraction is a **prediction relation**. It specifies which representations provide
context, which targets to predict, which conditions are available, and what each prediction can
see. Together, these relations form a **prediction graph**. The graph describes the task.
PyTorch modules and tensor operations implement it.

For example, two target regions can share an image context while each prediction sees only
its own target positions. A loop and a batched operation can both preserve that constraint.
Letting the targets attend to each other changes the task. CleanJepa should help users check
this distinction in the outputs and gradients, then measure what each execution costs.

## Principles

1. **Keep the core small.** Represent views, coordinates, groups, and conditions with ordinary
   tensors. Keep encoders, predictors, objectives, and update rules independently usable.
   Promote a new abstraction into the core when a second workload needs it.
2. **Separate information flow, learning, and execution.** Specify what each prediction can
   observe, where gradients flow, and how parameters change across steps. These constraints
   determine which operations can be batched, reused, recomputed, or distributed.
3. **Keep PyTorch in charge.** Users own the data, modules, loss, backward pass, and optimizer
   step. Analysis and acceleration should work independently, with a readable eager reference.
4. **Start with a training problem.** Reproduce a failure or measure a bottleneck in a real
   training run. Isolate it in a small test, then verify the fix in the original workload.
5. **Measure cost at matched quality.** Report step time and peak memory alongside held-out
   quality. For training efficiency, compare GPU-hours to reach the same predefined quality
   threshold and report runs that never reach it.

## Directions

Each direction has a question a user should be able to answer about their own model.
The [1.x tracker](https://github.com/HappyFox001/CleanJepa/issues/131) records the earlier roadmap.

| Direction | User question | Covers | A change is done when |
|---|---|---|---|
| Prediction structure | What can each prediction see? | Views, source and target indices, conditions, grouping, causal and spatial visibility | A user-supplied module works in an explicit loop. Perturbing forbidden inputs leaves the relevant predictions unchanged, and a control detects a deliberately introduced dependency. |
| Learning dynamics | Which signals update each representation? | Loss reductions, statistical axes, shared weights, stop-gradient, frozen targets, moving averages | A small reference calculation checks gradients and parameter updates across steps, including after resume. |
| Training diagnostics | Why did loss fall while representation quality stalled? | Prediction residuals by target or horizon, feature variance, effective rank, gradient norms, held-out probes | A controlled failure such as constant embeddings is distinguishable from a healthy control even when both have low prediction loss. |
| Cost analysis | What limits throughput or batch size? | Time, memory, and communication across data loading, encoding, prediction, loss, backward, and updates | A training trace identifies the limiting stage. A cost model predicts how it scales with context length, target count, or horizon. A controlled sweep tests that prediction. |
| Execution | Which work can we avoid without changing learning? | Batching, shared computation, selective recomputation, distributed statistics, latent rollouts | An optimized path matches reference outputs, gradients, and updates within stated tolerances. A repeatable comparison identifies when it helps and what it costs in memory. |

## Migration from 1.x to 2.0

Three workloads guide the design. **Masked prediction** tests visibility and target grouping.
**Multi-view learning** tests shared encoders and the axes over which statistics are computed.
**Action-conditioned prediction** tests temporal dependencies and branching futures.
Each workload should expose a different constraint on the same small core.

Keep development on `v2/infra` through maintainer acceptance. Each stage has an independent
exit test. Preserve the eager implementation throughout migration.

### 1. Establish the 1.x reference

- Exercise the image, video, multimodal and world-model recipes, planning, evaluation,
  official weight loading and existing `cleanjepa/v2` bundles. Record the source revisions,
  input fingerprints, resolved configs, model outputs and update order outside the checkout.
- Reproduce one small CPU step per family. Check an epoch-boundary restart against uninterrupted
  training with the same schedule. Reject incompatible model, dataset and objective changes.
- Keep the public tensor and module entry points usable. Document each changed call or default
  and its migration in [CONTRIBUTING.md](CONTRIBUTING.md).

### 2. Express predictions with user modules

- Start with ordinary PyTorch loops in [the examples](examples/v2_express/). Add a relation
  when a caller needs to describe a dependency. Derive gathers, attention masks, target
  gradients and statistical reductions from that same dependency at execution.
- Check isolated targets, joint targets, independent views and causal action histories.
  Perturb a forbidden input and test the protected output and its source gradient through
  multiple layers. Include a leaking control and a training-mode normalization control.
- Verify that a new encoder and predictor work without library edits. Keep training,
  optimization, teacher updates and logging visible to the caller.

### 3. Make learning and cost observable

- Build reproducible failure controls. Report held-out error with target variance,
  normalized error, effective rank and gradient paths. Compare with a healthy control at
  similar raw error. Verify identical subsequent updates with diagnostics enabled and disabled.
- Trace input, masks, teacher, context, predictor, loss, backward, optimizer and EMA separately.
  Sweep context length, targets, views or rollout horizon one at a time. Check estimated
  FLOPs and saved activations against hand calculations. Measure latency and peak allocation
  separately, including transfers and communication where applicable.

### 4. Connect the execution paths

- For each expensive operation, identify the outputs needed by the loss and other consumers.
  Prove which intermediate states agree across branches at each layer. Account for positions,
  conditioning, stochastic operations, buffers and the lifetime of the autograd graph.
- Compare explicit loops, folded batches and legal packed or shared execution. Apply one
  optimization in at least two real workloads. Keep independent PyTorch fallbacks. Test the
  cases where context reads target positions and where a rolling window changes positions.
- Compare output, loss, gradient presence and values, parameters, buffers, optimizer and
  EMA state under matched RNG and dtype tolerances. Warm up and alternate backends in
  [bench_speed.py](recipes/bench_speed.py). Report slower shapes and memory regressions too.
  Separate kernel timings from end-to-end training steps.

### 5. Review the complete architecture before training comparisons

Walk each workload from raw tensors through the loss and back to its parameter updates.
The same user operation must work independently of a recipe, including under eager execution.
Remove metadata that only appears in diagnostics or printed plans and has no effect on a
computation or check. Use focused unit and integration fixtures for this review.

| Workload | Contract to verify | Failure control |
|---|---|---|
| I-JEPA | Per-block prediction allows bidirectional attention within each separate context and target sequence. | Join targets or share a branch-dependent intermediate state. |
| V-JEPA | Encode the teacher once per clip batch. Keep short and long mask groups separate through prediction and average their losses equally. | Pool tokens across unequal groups or use the wrong mask token. |
| LeJEPA | Retain the gradient through the view mean and compute the configured statistics for each view. | Detach the mean, pool views into samples or change training-mode batch statistics. |
| Action-conditioned models | Align each observed state with its action. Preserve the causal history, rollout window, positions and gradient through earlier predictions. | Perturb future actions or reuse a stale window. |
| Multimodal and hierarchical models | Preserve modality-specific targets, temporal alignment, projection and update rules. | Swap a target or shift a temporal window. |
| Planning | Preserve per-candidate scores, ordering and the selected action at bounded memory. | Mix candidates or reuse state after a condition changes. |

Review these paths together with the public examples, checkpoint and weight compatibility,
diagnostic isolation, cost estimates and backend fallbacks. Run the complete correctness
suite before launching comparative training. Reopen the affected stage for every mismatch.

### 6. Compare training and feed failures back into the core

Compare I-JEPA, V-JEPA and LeJEPA with their reference implementations and the strongest
equivalent native baselines. For each family, capture a full step trace, inspect held-out
learning and representation health, and attribute each change to one operation at a time.
Turn every discrepancy into a minimal regression test, then rerun the original workload.
Use the action-conditioned and planning workloads to check that the same optimizations
transfer beyond images and video.

Use [Meta's V-JEPA](https://github.com/facebookresearch/jepa) as the reference. Pin the
upstream revision and audit its ViT-L/16 preset, data sampling, augmentation, position
encoding, two mask groups, mask tokens, loss reductions, optimizer schedule and EMA order.

1. Replay identical clips, masks and initial weights in both implementations. Compare teacher
   targets, predictions per group, loss, gradients and the full update. Verify a negative
   control that changes a mask or reduction. Test interruption and resume.
2. Run upstream and CleanJepa training on the same real video split, with paired seeds, equal
   examples, precision, hardware and evaluation cadence. Separate a reduced-scale comparison
   from a full upstream reproduction. Disclose every protocol deviation.
3. Define the frozen-feature probe, held-out quality threshold and compute budget before
   training. Track time, throughput, peak memory, latent health and GPU-hours to threshold.
   Include misses. Preserve commands, logs, checkpoints and versioned results outside Git.

### 7. Verify independent adoption

- Install from the branch into a clean environment. Run the [README](README.md) example,
  each small showcase, video training, resume, evaluation and loading a supported bundle.
  Verify official weights and a user-supplied model. Keep heavy dependencies optional.
- Run the complete CPU suite, lint, whitespace checks, Linux minimum-version CI, MPS where
  available, CUDA AMP and compiled parity, and a multi-GPU training smoke test. Compare
  distributed statistics and updates with a matched single-device reference.
- Provide the maintainer with branch-specific commands, limitations and reproducible evidence.
  Merge and publication are separate maintainer decisions.

## Out of Scope

- Expanding the method catalog as a goal in itself. A paper implementation should expose a
  missing capability, provide a correctness reference, or reproduce a training problem.
- A mandatory graph language, a custom tensor hierarchy, or a trainer that owns the user's loop.
- General model serving, cluster scheduling, or a replacement for PyTorch's compiler and autograd.
- Treating a change in visibility, gradient flow, or objective as an equivalent execution speedup.
