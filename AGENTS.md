# AGENTS.md — CleanJepa

Instructions for coding agents working on this repository. Goals and the roadmap live in
[ROADMAP.md](ROADMAP.md); human-facing docs live in [README.md](README.md) and
[CONTRIBUTING.md](CONTRIBUTING.md). Do not add other documents (see "Documentation").

## Project overview

CleanJepa is a PyTorch research framework for **general representation JEPA** (image, video, and
multimodal) and **action-conditioned latent world models**, pairing composable library building
blocks with readable, explicit training and evaluation recipes.

Current layout (evolved progressively per [ROADMAP.md](ROADMAP.md)):

```text
cleanjepa/            # Library: clean PyTorch modeling core + lightweight universal infra
  configs/            # Typed dataclass schemas, YAML/JSON I/O, CLI overrides
  models/             # ViT, VideoViT, DINOv2, MultimodalJEPA, predictors, JEPAWorldModel, LeWAM
  masking/            # Multi-block 2D/3D maskers and multi-view generators
  optim/              # Muon/LARS optimizers, WSD/cosine/WD/EMA/loss-weight schedules
  regularizers/       # SIGReg, RDMReg, VICReg, VISReg, SVReg, SADL, DSReg rotation head, EMA target encoder
  systems/            # Activation checkpointing, FSDP2 wrapper, optional Triton kernels (SIGReg, RDMReg,
                      # 3D RoPE) and Metal kernels (SIGReg, RDMReg, VISReg)
  planners/           # CEM, MPPI, gradient planner, LeWAM planner, MPC policy, build_planner
  data/               # Image, video, multimodal, and HDF5 datasets; --data resolution (local/Hub)
  worlds/             # Planning worlds behind one interface (toy square, Grid9, swm adapter)
  accel.py            # Fast math, determinism, compile, fused AdamW, GPU pixel normalization
  checkpoint.py       # Legacy v1 world-model checkpoints: build_world_model, load_world_model
  hub/                # cleanjepa/v2 safetensors Hub format (bundle.py) and official Meta loaders (official.py)
  probes/             # Frozen feature/token/grid extraction, kNN, linear, attentive, and dense probes,
                      # probe checkpoint loading
  retrieval.py        # Multimodal retrieval (R@k, MedR) and zero-shot classification evaluation
  disentangle.py      # Post-hoc rotations of a frozen representation (DSReg, SplitJEPA), recovery scores
  distributed.py      # DDP setup and the differentiable all-gather
  evaluation.py       # Latent geometry, noise invariance, collapse diagnostics, rollout drift
  provenance.py       # Run metadata, dataset fingerprints
  results.py          # cleanjepa.result/v1 result files
  training.py         # Plain training helpers: config/resume checks, EMA, run dirs, epoch seeds, AMP, DDP/FSDP2
  utils.py            # eval_mode
configs/              # Flat YAML presets for Image, Video, Multimodal, and World-Model JEPA recipes
recipes/              # Explicit training, probing, retrieval, planning, and benchmarking scripts;
                      # recipes import only public library names, never another recipe
examples/             # One folder per showcase (e.g. microduck_ice/); not part of the library
tests/                # One test file per area; shared fixtures in tests/helpers.py
```

## Setup

```bash
pip install -e ".[dev,wm]"     # dev: pytest, ruff; wm: h5py, hdf5plugin
```

Core dependencies (`torch`, `safetensors`, `huggingface_hub`, `pyyaml`, `numpy`) install with
`pip install -e .`. Optional extras: `vision` (`pillow`, `datasets`, `webdataset`), `video` (`av`),
`multimodal` (`pillow`, `datasets`, `transformers`), `wm` (`h5py`, `hdf5plugin`), `kernels`
(`triton`), `fp8` (`torchao`), `logging` (`wandb`), `dev` (`pytest`, `ruff`).

## Commands

```bash
ruff check .                   # Lint (also run by CI)
pytest -v                      # Full CPU test suite
pytest tests/test_models.py    # One area
git diff --check               # Whitespace check before committing
python recipes/train_wm.py --data CleanJepa/toy-square/toy.h5 --preset toy --epochs 1   # Recipe smoke run
```

CI (`.github/workflows/ci.yml`) runs lint, tests, and recipe smoke runs on Python 3.12 with the
latest PyTorch (`test-linux`), and the tests on the minimum versions, Python 3.10 with PyTorch 2.1
(`test-min-versions`). A macOS job (`test-mps`) runs the Metal kernel tests when a pull request
touches them. The required `test` check gates on these jobs. CI has no CUDA GPU.

## Architecture rules

- **Lean code**: every line in a PR must be needed by the change it makes.
  - **Everything added is used.** A new function, class, argument, CLI flag, config field, or YAML
    key has a caller or reader in the same PR: a recipe, a public name exported from `__init__`, or
    another library module. A test is not a caller: code that only its own test reaches is deleted
    with the test, and a helper that only tests need lives in `tests/helpers.py`.
  - **One source per fact.** A default value, a list of choices, a key name, or a formula is written
    once and read everywhere else. Typed config dataclasses own the defaults: `argparse` flags do
    not repeat them as `default=`, presets and YAML files state only what they change, and
    docstrings do not restate values the code holds.
  - **No speculative generality.** Add a parameter when a second caller needs a different value, a
    registry when a second entry exists, and a base class never (modules are flat). No `**kwargs`
    pass-through, mode switch, or hook added "for later".
  - **No code for cases that cannot happen.** Do not guard features of the supported versions
    (Python >= 3.10, PyTorch >= 2.1), wrap core dependencies in `try/except ImportError`, keep a
    branch for a removed format, or catch an exception only to continue silently. Validate inputs
    once at the boundary (CLI parsing, file loading, a public constructor) and raise a clear error;
    internal functions trust their callers.
  - **Replace, do not add beside.** When a module, recipe, flag, or code path supersedes an older
    one, the same PR deletes the old one together with its tests, aliases, re-exports, config keys,
    assets, and docstring mentions. No deprecated alias and no parallel path is kept.
  - **Keep the diff the size of the change.** A bug fix does not reformat, rename, or refactor
    around itself, and a refactor does not change behavior. Before adding a branch or an option,
    check whether removing or simplifying existing code solves the problem.
  - **Keep files compact and single-responsibility.** Split a module cleanly rather than letting it
    grow past ~800–1,000 lines.
- **Reuse boundaries**: what is shared, where it lives, and what stays explicit.
  - **Look before writing.** Shared plain functions already exist for resume checks, EMA, run
    directories, epoch seeding, AMP, and DDP/FSDP2 (`cleanjepa/training.py`), compilation and fast
    math (`cleanjepa/accel.py`), planner context, rollout costs, and rollout compilation
    (`cleanjepa/planners/_common.py`), bundles and official weights (`cleanjepa/hub/`), frozen
    feature extraction (`cleanjepa/probes/`), and test fixtures (`tests/helpers.py`).
  - **Extract at the second use.** Logic that a second recipe or module needs moves into the
    library as one plain function with a known-answer test, in the PR that adds the second use.
    Never copy it, and never import one recipe from another. A function with a single caller stays
    inline unless it isolates a computation worth testing on its own.
  - **Share computations, not loops.** A shared helper is stateless and maps inputs to outputs (a
    schedule, a resume check, a metric, checkpoint I/O). The training loop, the loss composition,
    and the logging order stay written out in each recipe even when two recipes look alike.
  - **Split a helper when its callers diverge.** A shared function takes data, not a recipe name
    or a `mode` flag that selects per-caller behavior. If two callers need different behavior,
    they call two functions that share the common part.
  - **Dependencies point one way.** `examples/` and `recipes/` import `cleanjepa/`, `tests/` import
    all three, and the library imports none of them. Inside the library, `models/`, `masking/`,
    `regularizers/`, `optim/`, and `planners/` import the config schemas but never `training.py`
    or `data/`, so each building block can be used on its own.
  - **New methods plug into the existing stack.** A method reuses CleanJepa encoders, predictors,
    world models, planners, and the checkpoint formats; do not submit a standalone parallel stack
    with its own encoder, checkpoint format, and multi-stage trainer.
- **No glue code**: glue is code that only translates between two interfaces this repository
  owns, such as a wrapper, an adapter, or a converter of names, shapes, or config formats.
  - **Change the interface instead of adapting to it.** When a caller needs a different argument,
    shape, or return value, change the callee's signature and update its callers in the same PR.
    Do not put an adapter between two CleanJepa modules.
  - **No pass-through layers.** Do not add a function whose body is one call with the same
    arguments, a class that wraps a module to rename its methods, or a "manager" or "factory" with
    one implementation behind it.
  - **One representation end to end.** A config, a batch, or a checkpoint keeps one form from where
    it is parsed or loaded to where it is used. Do not convert between dataclass, namespace, and
    dict along the way, re-key a batch between the dataset and the model, or add a second mapping
    table next to an existing one (for world models, `WM_LEGACY_FIELDS` is the only one).
  - **Fix the cause where it is.** A recipe does not work around a library gap by reaching into
    private attributes or probing types with `hasattr`/`isinstance` chains; add the missing
    argument, attribute, or method to the library class, with a test.
  - **Translation belongs at external boundaries only**, each in its one place: official checkpoint
    key maps in `cleanjepa/hub/official.py`, legacy v1 checkpoints in `cleanjepa/checkpoint.py`,
    external simulators in `cleanjepa/worlds/`, and dataset file formats in `cleanjepa/data/`.
  - **Review test**: if deleting the new function or class and adjusting the signatures on either
    side gives the same behavior, it was glue. Do that instead.
- **Library (`cleanjepa/`)**:
  - **Do not hand-roll solved libraries/utilities**: Only write custom code where CleanJepa adds
    genuine JEPA, world-model, or systems value (architectures, masking, regularizers, planners,
    fused Triton kernels, explicit recipes). Do **not** reinvent solved non-core utilities (YAML or
    CLI/config parsers, safetensors/Hub I/O, image/video codecs & transforms, tokenizers, logging,
    standard array/math helpers) when a small, mature, battle-tested package already exists.
  - Pragmatic dependency policy:
    - **Core package (`pip install cleanjepa`)**: stays lightweight and cross-platform (`torch`,
      `safetensors`, `huggingface_hub`, `pyyaml`, `numpy`) so `from_pretrained`, safetensors
      bundles, and YAML configs work out of the box on Linux, macOS, and Windows.
    - **Readable modeling code, no black-box frameworks**: `models/`, `masking/`, `optim/`,
      `regularizers/`, `planners/`, `probes/`, and `retrieval.py` stay readable, explicit
      PyTorch — never introduce black-box training or config frameworks (no `Lightning`,
      `MMEngine`, `Hydra`, or opaque `Trainer` wrappers).
    - **Optional ecosystem extras**: mature ecosystem libraries (`torchvision`, `pillow`, `triton`,
      `torchao`, `datasets`, `webdataset`, `av`, `transformers`, `h5py`, `hdf5plugin`, `wandb`,
      etc.) are preferred over hand-written reimplementations; put heavy or modality-specific
      packages in `pyproject.toml` optional extras (`[vision]`, `[video]`, `[multimodal]`, `[wm]`,
      `[kernels]`, `[logging]`) behind lazy imports inside the module or function that needs them.
      Optional CUDA/Triton kernels must keep an automatic pure-PyTorch fallback so CPU and macOS
      development stays seamless.
  - Prefer orthogonal, registry-driven primitives (`encoders`, `masking`, `predictors`,
    `regularizers`/`objectives`, `planners`) over per-paper `if/elif` branching.
  - Modules are flat and self-contained (no deep inheritance) and never import from `recipes/`.
  - `worlds/` holds runtime environments (reset, step, render) for closed-loop evaluation, each wrapped
    as a `PlanningWorld` that `recipes/eval_plan.py` evaluates with one loop; `data/`
    only loads datasets. Neither generates datasets.
  - Public classes and functions document tensor shapes and keep stable signatures, so they can be
    reused on their own.
- **Recipes (`recipes/`) and configs (`configs/`)**:
  - Every recipe keeps an explicit PyTorch loop (`loss.backward()`, `optimizer.step()`). Shared
    helpers are plain functions; never add a black-box Trainer class that hides the loop.
  - Configuration should be flat and explicit: typed `dataclass` configs + YAML presets (`configs/`)
    with CLI overrides are preferred for new recipes (avoid multi-level config inheritance and avoid
    growing giant ad-hoc `argparse` blocks). Resolve defaults before training and save the resolved
    config in the checkpoint.
- **Training recipes follow the reproducibility contract (`recipes/train_wm.py` et al.)**:
  - Seed every epoch from `(seed, epoch)` so resume is exact.
  - Refuse a resume that changes the experiment (`check_resume`).
  - Record provenance and the dataset fingerprint in checkpoints.
  - Compile after loading a checkpoint.
  - Log validation on held-out data/episodes and latent health metrics.
- **Minimal legacy compatibility**: prefer one clean, direct code path over carrying heavy
  backward-compatibility bridges, dual CLI/config translation layers, or growing `LEGACY_ARGS` shims. Break cleanly on a minor version bump rather than
  accumulating permanent compatibility bloat; preserve compatibility only where it is cheap or
  explicitly required for `cleanjepa/v2` bundles and official pretrained weights.
- **Fidelity**: every method states its paper in the module docstring, and every recipe lists its
  remaining differences from the official code in its docstring. Prioritize exact compatibility when
  it enables loading official pretrained checkpoints (e.g. I-JEPA, V-JEPA, V-JEPA 2).

- **Examples (`examples/`)**: each showcase lives in its own folder, `examples/<case>/`, and is a
  single case study, not part of the library. An example may use external simulators and its own
  scripts, and is exempt from the recipe contract, but:
  - the library, recipes, and CI smoke runs never import from `examples/`;
  - its dependencies are not added to `pyproject.toml`; the example's docstring lists them;
  - reusable pieces (a model, regularizer, or planner) move into `cleanjepa/` with tests rather
    than staying in an example;
  - `tests/test_examples.py` keeps a CPU test of the parts that run without the simulator.

## Performance implementation rules

- Prefer PyTorch-native optimizations first:
  - attention: `scaled_dot_product_attention`
  - compilation and precision: `torch.compile` (via `maybe_compile`, avoiding mask-induced graph
    breaks), BF16/FP8 AMP, fused AdamW (`make_adamw`), selective activation checkpointing
  - scaling: DDP and FSDP2 (`fully_shard`), differentiable `all_gather_with_grad`
  - hot paths: vectorized math (e.g. SIGReg and RDMReg statistics) and avoiding redundant work (e.g.
    per-frame AdaLN)
  - data: GPU-side preprocessing and augmentations (`gpu_normalize_pixels`)
  - planning / rollout acceleration: compiled rollouts, CUDA graphs, and KV-cache reuse for
    autoregressive predictors are welcome when tested against the reference path
- A custom kernel (e.g. Triton, under an optional `[kernels]` extra) is allowed with all of the
  following:
  - one self-contained file
  - an automatic pure-PyTorch fallback
  - a test that checks numerical equivalence with that fallback
  - a measured speedup from `recipes/bench_speed.py`, reported in the PR
- Do not add general serving infrastructure (HTTP servers, request schedulers, multi-tenant paged
  caches in the style of vLLM or SGLang), C++/CUDA extensions that need a build step, or kernels
  that no recipe uses.

## Code style

- **Python**: `>= 3.10`, `from __future__ import annotations` in every package module (including
  `__init__.py`).
- **Lint**: `ruff` with `line-length = 100`; sorted imports (`I`), no unused imports (`F`), modern
  syntax (`UP`).
- **Type hints**: annotate every public signature (`torch.Tensor`, return types, `X | None`).
- **Tensor shapes**:
  - Document input and output shapes in docstrings and at key reshape/permute lines, with the
    standard axes `B` (batch), `T` (time), `N` (spatial tokens), `D` (embedding), `K` (blocks),
    `S` (planner samples), and `A` (action dim).
  - Use explicit `.reshape` / `.permute` / `.transpose` (no `einops` in the library).
- **Numerical safety**:
  - Compute loss and regularizer statistics in FP32 under AMP. Regularizers disable autocast
    internally (`disable_autocast`).
  - Guard divisions and square roots with `eps` or `.clamp_min(...)`.
- **PyTorch 2.1 compatibility**: when autocast is disabled, pass `torch.bfloat16` as its dtype;
  PyTorch 2.1 rejects other CPU autocast dtypes even when disabled.

## Documentation

- The repository keeps only these documents: `README.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`,
  `AGENTS.md`, `CLAUDE.md`, `ROADMAP.md`, and `LICENSE`.
- Do not add a `docs/` folder or other Markdown files: no experiment reports, results write-ups,
  benchmark figures, design notes, or planning documents. Keep that material outside the repository.
  GitHub configuration under `.github/` (issue and PR templates, `SECURITY.md`) is not affected.
- Method details, differences from the official code, and usage belong in module and recipe
  docstrings, where they stay next to the code they describe.
- Keep the README short and focused on general representation JEPA and latent world models: what the
  project is, quick start, the methods tables, a runnable library example, and repository layout.
  Because `README.md` renders as the PyPI page, every external link and image must use an absolute
  GitHub URL. Benchmark numbers and raw results belong outside the repository in `CleanJepa/results`
  (see "Results and data").

## Comments and docstrings

- English for all code, docstrings, comments, docs, and commit messages.
- Concise Google-style docstrings for every public class and function (`Args`, `Returns`, shapes).
- Explain *why*, not *what*: comment non-obvious invariants and failure modes (e.g. why token SIGReg
  must never pool `B * N`); skip comments that restate the code.
- Cite papers by name in module docstrings (e.g. `LeJEPA / LeWM`, `I-JEPA`, `Rectified LpJEPA / LpWM`).
- Describe what the code does, not how far it has been checked or how well it performed. Code,
  docstrings, comments, and help strings never record verification status ("not yet verified",
  "only tested on CPU"), experiment outcomes, benchmark numbers, run times, or project progress.
  That material belongs in PRs and run records outside the repository (see "Results and data").

## Testing instructions

- Add or update tests for every change, in the file for its area:
  - `test_configs.py`, `test_models.py`, `test_multimodal_models.py`, `test_masking.py`,
    `test_optim.py`, `test_regularizers.py`, `test_systems.py`, `test_planners.py`, `test_hub.py`
  - `test_data.py`, `test_vision_data.py`, `test_video_data.py`, `test_multimodal_data.py`
  - `test_pretrain_image.py`, `test_pretrain_video.py`, `test_pretrain_multimodal.py`,
    `test_eval_probe.py`, `test_eval_retrieval.py`
  - `test_evaluation.py`, `test_train_wm.py`, `test_eval_wm.py`, `test_eval_latents.py`,
    `test_masked_recipes.py`, `test_train_lewam.py`, `test_training.py`, `test_toy.py`,
    `test_infra.py`
  - `test_hjepa.py`, `test_playwm.py`, `test_frozen_eyes.py`, `test_rdmreg_fused.py`,
    `test_eval_health.py`, `test_examples.py`
- Prefer known-answer tests (closed forms, exact dynamics, hand-computed values) over shape and
  finiteness checks. Bugs here have passed shape-only tests before.
- Recipe changes need an end-to-end test, and exact resume where the recipe supports resume.
- Tests must run on CPU in seconds. The suite pins itself to the CPU (`tests/conftest.py`); the
  CUDA-only equivalence tests (Triton kernels, compiled rollouts) run on a CUDA machine with
  `CLEANJEPA_TEST_CUDA=1 pytest -k cuda`. Run them, plus a short GPU smoke run of the other GPU-only
  paths (CUDA AMP, multi-GPU), before a release, because CI cannot cover them.
- Before committing: `ruff check .`, `pytest`, and `git diff --check` must pass.

## Results and data

- Never fabricate numbers or commit placeholder or mock results.
- A reported number states its dataset, epochs, seeds used, evaluation protocol, and commit, using the
  `cleanjepa.result/v1` format (`cleanjepa.results.make_result`). How many seeds to run is the user's
  choice; `recipes/summarize_results.py` aggregates them when there are several.
- Raw results are archived outside the repository in the Hugging Face dataset `CleanJepa/results`,
  as `<world>/<date>/` with the result files, training logs, summary tables, and the command that
  produced them. Publishing there needs the maintainer's go-ahead.
- Never commit datasets (`*.h5`), checkpoints (`*.pt`, `*.ckpt`), logs, videos, credentials,
  scratch notes, or chat transcripts. Keep `.gitignore` strict so `git status` stays clean.

## Branches, commits, and pushes

- `main` holds the library. Work that is not ready to merge (e.g. a new environment still being
  designed) stays on its own branch until the maintainer decides to merge it.
- **Conventional Commits** (imperative English, subject ≤ 72 chars):
  - `feat(<scope>)` for a new module, regularizer, planner, or recipe
  - `fix(<scope>)` for a bug or numerical fix
  - `refactor(<scope>)` for restructuring without a behavior change
  - `docs`, `test`, `ci`, and `chore` (packaging, `.gitignore`, metadata)
- **Scopes**: `models`, `masking`, `reg`, `optim`, `systems`, `planners`, `data`, `eval`, `configs`, `recipes`, `tests`, `repo`.
- **Pull requests**: merge with *Squash and merge* only (the repository allows no other method), so
  each PR lands on `main` as one commit. Set the PR title to a Conventional Commits subject before
  merging; it becomes the commit subject. Maintainer fixes to a contributor's PR are pushed to the
  PR branch, not opened as a new PR, so the squash commit keeps the contributor's credit.
- **Branch cleanup**: GitHub deletes a PR's branch when it merges. Delete the local branch and any
  worktree for it too, and delete branches whose work was dropped, so `git branch -a` lists only
  `main` and work in progress.
- **Auto-push**: after every meaningful, verified update (tests pass, `git diff --check` is clean, no
  scratch files staged), commit and `git push origin main`. The `main` branch requires the `test` CI
  check, so check the CI result after pushing.

## Issues and releases

- **Issues**: planned work lives in GitHub issues.
  - Each roadmap direction has one tracking issue, `Roadmap: <direction>`, whose checklist links its
    task issues. Add every new task issue to that checklist.
  - A task issue states its background, what to change, the files, "Done when" (a known-answer test
    or a comparison with the official code), and its size.
  - Labels: one direction, the modules it touches (`models`, `reg`, `planners`, `data`, `recipes`),
    and a type (`bug`, `new method`, `fidelity gap`, `benchmark`). `good first issue` and
    `help wanted` mark issues open to newcomers.
- **Closing issues**: an issue is closed as soon as it is resolved.
  - A PR that resolves an issue says `Closes #N` in its description, so merging it closes the issue
    and ticks the tracking checklist. Check "Done when" is met before merging.
  - Work that lands without `Closes #N`, or an issue that is resolved some other way or dropped, is
    closed by hand with a comment linking the commit or giving the reason.
  - Tracking issues stay open: the directions are iterated continuously.
- **Contributor PRs**: a first-time contributor's CI waits for approval. Read the whole diff,
  especially changes under `.github/`, before approving the run. Merge after CI passes and the
  review is done, then thank the contributor on the PR.
  - PRs do not need an issue first. Before merging, check whether the PR resolves an open issue: if
    it does, the description says `Closes #N` and the issue's "Done when" is met; if it fully
    resolves one without saying so, add `Closes #N`.
- **Releases**: the agent carries out the whole release once the maintainer asks for one. The
  maintainer's request is the go-ahead for every step below, including approving the `pypi`
  environment. A release is finished only when both PyPI and the GitHub Release are published.
  1. **Version**: bump the patch version for fixes only, and the minor version for new features
     or for a clean break of a legacy code path (see "Minimal legacy compatibility").
  2. **Release PR**: bump `version` in `pyproject.toml` and `__version__` in
     `cleanjepa/__init__.py` in a `chore(repo): release vX.Y.Z` PR. `README.md` becomes the PyPI
     page, so check it first: links and images use absolute GitHub URLs.
  3. **Tag**: after the PR merges, tag the merge commit on `main`
     (`git tag -a vX.Y.Z -m "CleanJepa X.Y.Z"`) and push the tag. `.github/workflows/release.yml`
     reruns the CI tests, builds the wheel and sdist, runs `twine check`, and waits for the `pypi`
     environment.
  4. **PyPI**: approve the `pypi` deployment and wait for the publish job to succeed. PyPI uploads
     with Trusted Publishing; the repository holds no token.
  5. **GitHub Release**: `gh release create vX.Y.Z --verify-tag --generate-notes`. The notes are
     built from the PR titles. They are the project's changelog, since the repository keeps no
     changelog file.
  6. **Check**: in a fresh environment (on Colab or in CI, not locally), `pip install
     cleanjepa==X.Y.Z` must import and run the README library example.
  - A published version cannot be replaced or reused. If a release is broken, yank it on PyPI and
    publish a patch release.
