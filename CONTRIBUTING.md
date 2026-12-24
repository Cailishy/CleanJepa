# Contributing to CleanJepa

Thanks for your interest in contributing to **CleanJepa**!

## Development Setup

```bash
git clone --branch v2/infra https://github.com/HappyFox001/CleanJepa.git
cd CleanJepa
pip install -e ".[dev,wm]"
```

Keep model math and the reference implementation in PyTorch. Start with vectorization,
SDPA, AMP and `torch.compile`. Compare an optional kernel against the fastest equivalent
native path, including backward for training. Preserve a PyTorch fallback on unsupported
devices and propagate execution errors.

Install [runtime extras](pyproject.toml) for the workload you use. The `video` extra adds
PyAV, `kernels` adds Triton for custom CUDA kernels, and `fp8` adds TorchAO. A PyTorch
wheel may already install Triton. Installing it does not select a CleanJepa kernel.

### Linux x86-64 CUDA developer setup

Use the `cuda-dev` dependency group to reproduce the CUDA 12.8 development stack with
Python 3.11. These pins apply only to the development environment.

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install "pip>=25.1"
python -m pip install --group cuda-dev --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[dev,wm,video,kernels]"
```

Run CUDA parity tests and compare the available branch implementations.

```bash
CLEANJEPA_TEST_CUDA=1 pytest -k cuda
python recipes/bench_speed.py --mode branches --device cuda --amp bf16 --batch-size 4 \
  --pred-depth 2 --pred-dim 256 --pred-heads 4 --num-targets 4 --warmup 5 --steps 10
```

For `--mode image_pretrain`, compare `--method lejepa` or `--method rdmreg` with and
without `--use-triton`. The JSON field `config.use_triton` records the request.
`regularizer_kernel` identifies the implementation for that statistic only. Branch
benchmarks select all supported backends automatically.

## Migrating from 1.x

Start from your existing PyTorch loop. Keep your optimizer, checkpoint and EMA update order.
The [library example](README.md#use-it-as-a-library) shows one complete step.

| Existing computation | Incremental change | What to check |
|---|---|---|
| Predict several image regions | Pass the original context and a `(B, K, M)` target index tensor to `MaskedPredictor`, or describe them once in a `PredictionRelation`. | Keep `context_reads_target=True` for bidirectional attention within each block. Only a read-only prefix can be reused. |
| Gather targets from several views | Use `gather_tokens` on a full teacher encoding. Use `encode_once_and_gather` only when the entire node is visible to its encoder. | Apply the context mask **before** self-attention. Gathering visible tokens after encoding the full image leaks the target. |
| Compute a statistic for each view | Use `reduce_stat_axes(z, (0,), regularizer)` on `(B, V, D)`. | The sample count is `B` for each of `V` groups. Flattening into `B * V` changes the loss. |
| Predict several futures | Supply `H` observed states, `H - 1` past actions and `(B, K, T, A)` candidate actions to `JEPAWorldModel.predict_branches` with CLS representations. | Candidate action zero transitions from the last observation. Compare against individual sliding-window rollouts. |

Before changing execution, perturb a forbidden input with `check_visibility`. Inspect both the
protected prediction and its gradient with respect to a visible input. Use isolated modules
with matched weights, buffers, RNG and mode for probes. `check_step_equivalence` compares
predictions, loss and gradients. Separately compare the optimizer, parameters, buffers and
teacher after the update. In particular, AdamW can update a parameter with a zero gradient
while skipping one with no gradient.

Use `StepProfiler.stage` around individual stages of the real loop. Include fetching the next
batch and transferring it to the device. Compare this trace with `estimate_plan_cost` at
fixed batch size, varying one axis at a time. A plan describes legal work. Its FLOPs and
activation estimates cannot predict kernel launch overhead or measured peak allocation.

## Guidelines

1. **Don't hand-roll solved libraries (two-layer dependency policy)**: Only write custom code
   where CleanJepa adds genuine JEPA, world-model, or systems value. Keep the modeling math
   (`models/`, `masking/`, `optim/`, `regularizers/`, `planners/`, `probes/`, `retrieval.py`)
   readable, explicit PyTorch without black-box frameworks (no `Lightning`, `Hydra`, or `Trainer`
   wrappers). For solved non-core utilities (YAML/config I/O, safetensors/Hub, image/video codecs
   and transforms, tokenizers, logging), **use mature standard/ecosystem libraries** (`pyyaml`,
   `safetensors`, `huggingface_hub`, `numpy`, `pillow`, `torchvision`, `av`, `transformers`,
   `datasets`, etc.) rather than hand-writing custom reimplementations; put heavy or
   modality-specific packages in `pyproject.toml` optional extras behind lazy imports.
2. **Minimal effective change, zero redundancy & prompt pruning**: Keep PRs lean and focused.
   Do not add speculative abstractions, dead fallback stubs, or copy-pasted helpers across recipes
   (reuse shared plain functions in `cleanjepa/training.py` and `cleanjepa/hub/`). Prefer one
   clean code path over legacy compatibility bridges or dual-CLI shims,
   keep modules concise (split before files grow past ~800 lines), and prune superseded scripts or
   code paths in the same PR.
3. **Localized, composable methods only**: New methods should plug directly into CleanJepa's
   existing encoders, predictors, world models, or planners rather than introducing a standalone
   parallel stack with its own encoder, checkpoint format, and multi-stage trainer.
4. **Keep recipes readable**: Files in `recipes/` should remain flat, explicit PyTorch scripts
   without hidden Trainer abstractions, using typed dataclass configs + YAML presets (`configs/`)
   for new recipes.
5. **Add tests**: Every new module or recipe should come with a fast CPU test in `tests/`, in the
   file for its area (`test_models.py`, `test_masking.py`, `test_optim.py`, `test_regularizers.py`,
   `test_eval_probe.py`, ...). Shared helpers live in `tests/helpers.py`. Prefer known-answer tests
   (closed forms, exact dynamics, hand-computed values) over shape checks.
6. **Lint & test before opening a PR**:
   ```bash
   ruff check .
   pytest -v
   git diff --check
   ```
7. **Commit messages**: Follow [Conventional Commits](https://www.conventionalcommits.org/)
   (`feat(reg): add ...`, `fix(models): ...`, `docs: ...`), imperative subject ≤ 72 chars.

## Adding a method

1. **Building blocks** go in `cleanjepa/` (models in `models/`, maskers in `masking/`, optimizers
   in `optim/`, losses in `regularizers/`, planners in `planners/`, evaluation in `probes/` /
   `retrieval.py`). Document tensor shapes and cite the paper in the module docstring.
2. **Training** goes in a flat recipe in `recipes/` (or a YAML preset in `configs/` for an existing
   unified recipe like `pretrain_image.py`, `pretrain_video.py`, or `pretrain_multimodal.py`) with
   an explicit loop, exact resume (`config_mismatches` / `check_resume`), per-epoch seeding,
   provenance, and held-out validation.
3. **Fidelity**: compare every setting with the official code and config. List each remaining
   difference in the recipe or module docstring.
4. **Tests**: add a CPU test for the module and an end-to-end test for the recipe, including exact
   resume where the recipe supports it.

## Reporting results

Numbers in the README or a PR must be reproducible from the repository:

- Use the `cleanjepa.result/v1` format (`cleanjepa.results.make_result`), which records the config,
  the dataset fingerprint, and the commit.
- Evaluate on held-out data/episodes and include a baseline (for example `random/knn_top1` /
  `random/linear_top1` / `random/attentive_top1` from `eval_probe.py`, `random/i2t_r1` /
  `random/zeroshot_top1` from `eval_retrieval.py`, or `random/success_rate` from `eval_plan.py`).
  How many seeds to run is up to you; `recipes/summarize_results.py` reports mean ± 95% CI when
  there are several.
- State the dataset, epochs, seeds used, and evaluation protocol next to the number. Never commit
  placeholder results.
- Time speed with `recipes/bench_speed.py` and report the GPU and software versions it records.
