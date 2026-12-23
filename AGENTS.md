# AGENTS.md — CleanJepa 2.0

CleanJepa provides PyTorch infrastructure for predictive representation learning. Users bring
their own modules and training loop. They should be able to express a prediction, diagnose a
training problem, and reduce execution cost independently. [ROADMAP.md](ROADMAP.md) defines the
milestones. [README.md](README.md) and [CONTRIBUTING.md](CONTRIBUTING.md) are the user guides.

**Keep v2 development on `v2/infra` until the maintainer decides to merge.** Check the current
branch and working tree first. Preserve unrelated work.

## How to design a change

1. Identify the user problem and the smallest workload that exposes it. For a bug, reproduce
   the failure. For an optimization, identify the expensive operation in a training trace.
   A paper can supply a reference case. Supporting another paper alone is insufficient.
2. State the invariant in concrete terms. For independent targets, changing block B's positions
   must leave block A's predictions and their gradients with respect to context unchanged.
3. Find the existing eager computation and its callers. Prefer removing work or correcting
   the owning operation. Keep the reference readable and make the change in one place.
4. Test the invariant and a control that would violate it. Recheck the original workload.
   Explain the evidence and limits in the PR. Do not add a design document to the repository.

## Architecture and ownership

`PredictionRelation` describes one prediction. `PredictionGraph` groups relations.
Keep three decisions separate. Module paths in this table are relative to `cleanjepa/`.

| Decision | Owner | Invariant |
|---|---|---|
| Information flow | Views, indices, conditions, and visibility in `relations.py` and `masking/` | Each prediction can depend only on the observations and positions allowed by its task. |
| Learning | Explicit loss, statistical axes, gradient paths, optimizer and target updates in the recipe | The same signal reaches the same parameters and state at the same step. |
| Execution | Tensor operations in `models/`, `regularizers/`, `planners/`, and `systems/` | Looping, batching, packing, and reuse preserve both contracts above. |

- **One source of truth.** When a workload declares a relation, use its indices, condition,
  visibility, and target gradient rule at the point of computation. Derive masks, checks, and
  cost inputs from the same values. Do not restate them as independent flags or constants.
  For instance, pass `visibility=rel.visibility` to `visibility_attention_mask` and use
  `target.detach() if rel.stop_gradient_target else target` when constructing the loss.
  Remove metadata that no computation or check consumes.
- **Keep adoption incremental.** Accept ordinary tensors and PyTorch modules. Users can call
  a visibility check, diagnostic, or optimized operation without constructing a graph.
  Do not build a graph interpreter, tensor hierarchy, mandatory base class, or trainer.
- **Keep measurements independent.** `evaluation.py` owns representation and gradient metrics.
  `cost.py` owns stage timing and cost estimates. Diagnostics must leave the training state
  intact. Run probes that perform backward or mutate buffers on isolated state. Keep
  `check_visibility` and `check_step_equivalence` out of the timed training path.
- **Keep the loop visible.** Recipes own data iteration, loss composition, backward, optimizer
  and EMA order, and logging. Reuse `training.py`, `accel.py`, `distributed.py`, and
  `planners/_common.py` for shared computations. Recompute teacher targets from the current
  teacher and batch each step. Only cache deterministic targets when teacher state and inputs
  stay fixed.
- **Keep dependencies one-way.** Recipes and examples use public library APIs. Recipes never
  import other recipes or examples. The library imports neither. Modeling modules can use
  config schemas but never depend on training or data loading. Tests may import all three.
- **Keep examples small.** Use `examples/v2_express/` to demonstrate masked prediction,
  multi-view learning, and action-conditioned prediction with user modules. Keep each showcase
  in its own folder. List example-only dependencies in its docstring and keep them out of
  `pyproject.toml`. Examples are exempt from the recipe contract and stay out of CI smoke runs.
  Test their simulator-free behavior in `tests/test_examples.py`.

## Simplicity rules

- Every addition needs a real consumer in this change. A re-export, a test, or a printed count
  alone does not justify an API. Put test-only helpers in `tests/helpers.py`. Keep the eager
  reference for correctness and backend support. Remove obsolete parallel implementations.
- Keep one-use logic local unless it isolates a computation worth testing. At the second use,
  extract the common calculation into a plain function and add a known-answer test. Keep
  workload-specific choices at the call sites. Require two workloads for a new core abstraction.
- Add an argument when callers need distinct values. Add a registry only for multiple entries.
  Avoid speculative hooks, pass-through `**kwargs`, mode flags selecting recipes, and factories
  with one implementation. Use a class for owned state or a meaningful data contract. If a
  helper branches on the caller's name, move the differing choices back to the callers.
- Change both ends of an internal interface together. Delete adapters that only rename, reshape,
  re-key, or forward arguments. Keep one representation for a batch, config, or checkpoint.
  Flat typed dataclasses own defaults. YAML presets and CLI overrides specify changes only.
  Keep shared formulas, choices, and key names in one place.
- Translate external formats once. Official weights belong in `hub/official.py`, legacy
  checkpoints in `checkpoint.py`, datasets in `data/`, and simulators in `worlds/`. Use only
  `WM_LEGACY_FIELDS` in `configs/wm.py` for legacy world-model field names. Keep dataset
  generation separate. Preserve supported `cleanjepa/v2` bundles and official weights. Delete
  superseded flags, aliases, code, tests, and mentions together.
- Reuse mature libraries for config and file I/O, codecs, transforms, tokenizers, and logging.
  Keep core dependencies lightweight. Put heavy dependencies in optional extras and import
  them at the point of use. Keep the modeling math in plain PyTorch. Reuse existing encoders,
  predictors, world models, planners, and checkpoint formats when adding a method.
- Keep diffs focused. A refactor preserves behavior. A fix avoids unrelated cleanup. Split by
  responsibility before a module grows beyond roughly 800 lines.

## Validate once and trust internal contracts

**Default to the direct computation.** For each proposed guard, name the reachable input, who
owns it, and what would go wrong without the guard. Delete the guard if the caller already
establishes the invariant or the underlying operation reports the same error clearly.

| Situation | Required behavior |
|---|---|
| External config, file, checkpoint, or public API | Validate ambiguous or silently wrong inputs once at entry. Raise a specific error naming the offending field and value. |
| Internal function receiving validated data | Use the agreed shape, dtype, device, and keys directly. Put invariants in tests. Avoid repeated checks in loops and GPU synchronization to inspect tensor values. |
| Unsupported input | Fix the producer or reject the input at its boundary. Never guess axes, truncate, pad, move devices, or coerce a value merely to make the call succeed. |
| Backend selection | Select a supported implementation before execution. Optional kernels keep an eager PyTorch fallback. Propagate unexpected failures, including OOM and kernel errors. |
| Numerical edge case | Define the mathematical behavior and test it. Use an epsilon for a defined stabilization. Surface undefined metrics such as R² on constant targets explicitly. |

Do not catch broad exceptions to retry, skip a batch, return a placeholder, or silently change
precision or device. Avoid `hasattr` chains, defensive copies, redundant `None` checks, and
version probes for guaranteed features. Import core dependencies directly. Catch a specific
exception only where the caller can act on it or add essential context with `raise ... from exc`.

For example, if a public function accepts several target layouts, resolve the layout there.
The internal block operation receives `(B, K, M)` and unpacks `B, K, M = indices.shape`.
Do not check the rank again, guess a missing axis, cast to `long`, or clamp bad indices.
If a caller supplies invalid indices, correct that caller. Test the error at its boundary.

## Python and tensor conventions

- Use English in code, comments, docs, and commits. Support Python 3.10+ and PyTorch 2.1+.
  Include `from __future__ import annotations` in every package module, including `__init__.py`.
  Follow `pyproject.toml` and Ruff, with 100-column lines and sorted imports.
- Type public signatures, including return values. Use concise Google-style docstrings with
  input and output shapes. Explain non-obvious invariants at the relevant operation. Cite papers
  in method modules and list differences from official implementations in recipe docstrings.
- Use `B` batch, `T` time, `N` spatial tokens, `D` embedding, `K` blocks, `V` views, `S` planner
  samples, and `A` action dimension. Show axes at nontrivial reshapes. Use explicit PyTorch
  `.reshape`, `.permute`, and `.transpose` operations. State the reduction axes and which samples
  share statistics. Pooling tokens or time into the batch can change the objective or leak
  information.
- Compute losses and regularizer statistics in FP32 under AMP. Regularizers use
  `disable_autocast`. Pass `torch.bfloat16` when disabling CPU autocast for PyTorch 2.1.
  Avoid per-parameter `.item()` calls in hot paths. Reduce on device before reporting.

## Verification and performance

Add or update a fast CPU test for every behavior change in the test file for its area.
Prefer hand-computed answers and failure controls over shape-only assertions.

| Change | Evidence required |
|---|---|
| Visibility or grouping | Perturb a forbidden block, view, future observation, or action. Check the protected output slice and its source gradient. Detect a deliberate leak. Exercise multiple layers and training-mode statistics. |
| Learning or execution | Match initial state, inputs, RNG, and mode. Compare outputs, loss, gradient presence and values, then parameter, buffer, optimizer, and EMA updates. State tolerances per dtype. AdamW skips `grad=None` and can update a parameter with zero gradient. |
| Diagnostics | Check a known answer, a degenerate case, and a healthy control. Compare constant and varying targets at similar raw error. Report target variance alongside normalized error. |
| Cost model | Check a small formula by hand. Sweep one dimension at a time and state what stays fixed. Separate estimated FLOPs and activation bytes from measured time and peak allocation. |
| Training recipe | Test end to end. Compare resumed and uninterrupted training. Check held-out metrics and latent health. |

For reproducible recipes, seed each epoch from `(seed, epoch)`. Save the resolved config,
provenance, and dataset fingerprint. Reject incompatible resumes and compile after loading.

### Optimizing execution

1. Establish the eager reference and the strongest applicable native baseline. For independent
   branches, compare a loop, a folded batch `(B * K, L, D)`, and a packed shared prefix where
   legal. Treat `batch_groups()` as a list of candidates. Matching shapes alone cannot establish
   that a prefix can be shared.
2. Establish from the dependencies and tests that prefix states agree at every reused layer.
   Do not compare tensors at runtime to decide whether to share them. If context
   tokens attend to their own targets, preventing that attention changes the task. Keep such
   variants separate from equivalent speed comparisons. Invalidate caches on relevant input,
   parameter, position, mask, or state changes.
3. Prefer vectorization, SDPA, `maybe_compile`, AMP, fused AdamW, and activation checkpointing.
   Use DDP or FSDP2 and differentiable gathering where required. A custom kernel needs a recipe
   consumer, one self-contained file, a PyTorch fallback, a parity test, and a measured speedup
   in `recipes/bench_speed.py`. Exclude build-time CUDA extensions and general serving systems.
4. Warm up, alternate execution order, and synchronize measurements on the selected device.
   Report latency distribution, peak memory, and shapes where the baseline wins. Distinguish a
   forward/backward microbenchmark from a full training step. Recheck the original workload.
   Claims of training efficiency require GPU-hours to a predefined held-out quality threshold,
   including runs that missed it.

## Checks before committing

```bash
pip install -e ".[dev,wm]"
pytest -q tests/test_relations.py tests/test_diagnostics_cost.py tests/test_examples.py
ruff check .
pytest -v
git diff --check
```

- Run the relevant tests first, then the full CPU suite, lint, and whitespace checks. All must
  pass before committing. Check documentation changes for working links and readable examples.
- CI checks Linux and minimum versions, with conditional MPS coverage. CI has no CUDA GPU.
  Use `CLEANJEPA_TEST_CUDA=1 pytest -k cuda` on CUDA for kernel and compiled rollout parity.
  Before a release also smoke-test CUDA AMP and multi-GPU paths.
- Inspect the diff. Remove any unused option, duplicated fact, speculative guard, or layer that
  can disappear by changing its callers. Report what changed, what ran, and what remains unverified.

## Documentation

- Keep only `README.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `AGENTS.md`, `CLAUDE.md`,
  `ROADMAP.md`, and `LICENSE`. GitHub configuration under `.github/` is exempt. Keep experiment
  notes, reports, figures, logs, and plans outside the repository.
- Keep the README short with the project purpose, quick start, methods, a runnable library
  example, and layout. Use absolute GitHub URLs for external links and images on PyPI.
- Keep implementation details and usage in docstrings. Leave verification status, benchmark
  numbers, timings, and project progress out of code, comments, docstrings, and CLI help.

## Results and data

- Never fabricate numbers or commit placeholder or mock results.
- Use `cleanjepa.results.make_result` for `cleanjepa.result/v1`. Include dataset, epochs, seeds,
  protocol, commit, hardware, and software versions. When running a staged copy without Git,
  record the source revision at submission. The user chooses the seed count. Aggregate multiple
  seeds with `recipes/summarize_results.py`.
- Raw results are archived outside the repository in the Hugging Face dataset `CleanJepa/results`,
  as `<world>/<date>/` with the result files, training logs, summary tables, and the command that
  produced them. Publishing there needs the maintainer's go-ahead.
- Never commit datasets (`*.h5`), checkpoints (`*.pt`, `*.ckpt`), logs, videos, credentials,
  scratch notes, or chat transcripts. Keep `.gitignore` strict so `git status` stays clean.

## Branches, commits, and pushes

- Check the staged diff for unrelated work and scratch files. Commit each meaningful verified
  change and push its branch. Use `git push origin v2/infra` for v2 work. Only push `main` from
  `main`. Check CI for the pushed commit. Pushes to `main` and PRs targeting `main` trigger
  the required `test` check.
- Use Conventional Commits with an imperative English subject of at most 72 characters.
  Use `feat` for features, `fix` for corrections, `refactor` for behavior-preserving changes,
  and `docs`, `test`, `ci`, or `chore` for their respective changes. Scopes are `models`,
  `masking`, `reg`, `optim`, `systems`, `planners`, `data`, `eval`, `configs`, `recipes`, `tests`, `repo`.
- Keep work in progress on its branch until the maintainer decides to merge. Push fixes for
  contributor PRs to their branch to preserve credit. Set a Conventional Commits title and
  use **Squash and merge** only. Remove the local worktree and branch after merge, and remove
  dropped branches. GitHub deletes the merged remote branch.

## Issues and pull requests

- Track each direction in a `Roadmap: <direction>` issue. Keep it open and link new tasks in
  its checklist. Each task states the background, change, files, size, and a verifiable
  completion criterion. Label the direction, affected modules, and type. Use `good first issue`
  and `help wanted` for tasks open to newcomers.
- PRs can start without an issue. Before merging, check open tasks and add `Closes #N` for
  each one fully resolved. Verify its completion criterion. Close other resolved or dropped
  tasks promptly with a comment linking the commit or explaining the decision.
- Review the entire diff, especially `.github/`, before approving first-time contributor CI.
  Merge after review and passing CI, then thank the contributor on the PR.

## Releases

A maintainer's release request authorizes the full process, including `pypi` environment
approval. Finish both the PyPI publication and the GitHub Release.

1. Bump the patch version for fixes only, the minor version for features or legacy removals.
   Update `pyproject.toml` and `cleanjepa/__init__.py` in a `chore(repo): release vX.Y.Z` PR.
   Check the README's absolute links and images before publishing.
2. Tag the merged commit on `main` with `git tag -a vX.Y.Z -m "CleanJepa X.Y.Z"` and push that
   tag. The release workflow reruns CI, builds the wheel and sdist, and runs `twine check`.
3. Approve the `pypi` deployment and wait for Trusted Publishing to succeed. Keep tokens out
   of the repository.
4. Run `gh release create vX.Y.Z --verify-tag --generate-notes`. PR titles supply the changelog.
5. In a fresh Colab or CI environment, install `cleanjepa==X.Y.Z`, import it, and run the
   README library example. Yank a broken release and publish a patch. Never reuse a version.
