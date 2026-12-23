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

## Phased Milestones (toward v2.0)

Three workloads guide the design. **Masked prediction** tests visibility and target grouping.
**Multi-view learning** tests shared encoders and the axes over which statistics are computed.
**Action-conditioned prediction** tests temporal dependencies and branching futures.
Each workload should expose a different constraint on the same small core.

| Milestone | Focus | Key deliverables |
|---|---|---|
| **1. Express** | Describe the task | Write minimal PyTorch reference loops for all three workloads. Identify shared operations and keep workload-specific choices in the loops. Demonstrate a custom encoder and predictor without changing library code. |
| **2. Understand** | Diagnose real training runs | Capture a reproducible learning failure and a measured systems bottleneck. Connect each to a specific prediction, gradient path, or operation. Provide a small regression test and a way to reproduce the diagnosis on another model. |
| **3. Execute** | Optimize a measured bottleneck | Implement one optimization that applies to two workloads. Check numerical equivalence and measure end-to-end step time, peak memory, and the range of shapes where the reference remains preferable. |
| **4. Release v2.0** | Support independent adoption | A contributor builds a new prediction task with public APIs and their own modules, diagnoses a bottleneck, and compares training cost at matched quality. Document migration from 1.x and verify supported pretrained weights and bundles. |

## Out of Scope

- Expanding the method catalog as a goal in itself. A paper implementation should expose a
  missing capability, provide a correctness reference, or reproduce a training problem.
- A mandatory graph language, a custom tensor hierarchy, or a trainer that owns the user's loop.
- General model serving, cluster scheduling, or a replacement for PyTorch's compiler and autograd.
- Treating a change in visibility, gradient flow, or objective as an equivalent execution speedup.
