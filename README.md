<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/HappyFox001/CleanJepa/main/assets/logo-inverse.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/HappyFox001/CleanJepa/main/assets/logo.svg" />
    <img src="https://raw.githubusercontent.com/HappyFox001/CleanJepa/main/assets/logo.svg" width="104" height="104" alt="CleanJepa logo" />
  </picture>
</p>

<h1 align="center">CleanJepa</h1>

<p align="center">
  <strong>Readable, modular PyTorch framework for general representation JEPAs and latent world models.</strong>
</p>

<p align="center">
  <a href="https://github.com/HappyFox001/CleanJepa/actions/workflows/ci.yml"><img src="https://github.com/HappyFox001/CleanJepa/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://pypi.org/project/cleanjepa/"><img src="https://img.shields.io/pypi/v/cleanjepa" alt="PyPI" /></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/pytorch-2.1%2B-ee4c2c" alt="PyTorch 2.1+" />
  <a href="https://github.com/HappyFox001/CleanJepa/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT" /></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#methods">Methods</a> ·
  <a href="#use-it-as-a-library">Library</a> ·
  <a href="https://github.com/HappyFox001/CleanJepa/blob/v2/infra/ROADMAP.md">Roadmap</a> ·
  <a href="https://github.com/HappyFox001/CleanJepa/blob/v2/infra/CONTRIBUTING.md">Contributing</a>
</p>

---

CleanJepa lets you express **what a prediction can see**, check which representations learn,
and measure the cost of different executions. Bring your own PyTorch modules and training loop.
The same tensor operations work with images, video, multiple views and action histories.

## Quick start

Install the development branch in a fresh Python environment.

```bash
git clone --branch v2/infra https://github.com/HappyFox001/CleanJepa.git
cd CleanJepa
python -m pip install -e .
```

Try the [CPU example](#use-it-as-a-library) below. The
[showcases](https://github.com/HappyFox001/CleanJepa/tree/v2/infra/examples/v2_express)
use custom modules. For a simulator example, see
[Microduck on ice](https://github.com/HappyFox001/CleanJepa/tree/v2/infra/examples/microduck_ice).

## Methods

Everything composes from the same orthogonal registries (`encoders`, `masking`, `predictors`, `objectives`, `planners`) across four compact families:

**Representation JEPAs & Evaluation**

| Track | Methods | Entrypoint & Presets |
|---|---|---|
| **Image** | [I-JEPA](https://arxiv.org/abs/2301.08243) · [LeJEPA](https://arxiv.org/abs/2511.08544) (`SIGReg`) · [Rectified LpJEPA](https://arxiv.org/abs/2602.01456) (`RDMReg`) · [VICReg](https://arxiv.org/abs/2105.04906) · [VISReg](https://arxiv.org/abs/2606.02572) · [SVReg](https://arxiv.org/abs/2611.35007) | `pretrain_image.py` (`ijepa_vit_b`, `lejepa_muon_wsd`, `rdmreg_vit_s`, `visreg_vit_s`, `svreg_vit_s`) |
| **Video** | [V-JEPA](https://arxiv.org/abs/2404.08471) · [V-JEPA 2](https://arxiv.org/abs/2506.09985) (3D RoPE) | `pretrain_video.py` (`vjepa_vit_l`, `vjepa_vit_s_wsd`) |
| **Multimodal** | VL-JEPA (Image-Text & Video-Text) · [X-JEPA](https://aclanthology.org/2026.aacl-long.232/) alignment | `pretrain_multimodal.py` (`vljepa_base`, `vljepa_video`) |
| **Evaluation** | Linear, kNN, Attentive, Dense probes · Retrieval / Zero-shot · Latent Health | `eval_probe.py` · `eval_retrieval.py` · `eval_health.py` |

**Action-Conditioned World Models & Planning**

| Track | Methods | Entrypoint & Presets |
|---|---|---|
| **Latent Dynamics** | [LeWM](https://arxiv.org/abs/2603.19312) · [LpWM](https://arxiv.org/abs/2608.22764) · VICReg WM · [DINO-WM](https://arxiv.org/abs/2411.04983) · [Frozen Eyes](https://arxiv.org/abs/2612.06637) · Token WM · [V-JEPA 2-AC](https://arxiv.org/abs/2506.09985) | `train_wm.py` (`wm_lewm`, `wm_lpwm`, `wm_dinowm`, `wm_frozen_eyes`) · `train_vjepa2_ac.py` |
| **Hierarchical & Policy** | [H-JEPA](https://arxiv.org/abs/2610.06805) · [LeWAM](https://arxiv.org/abs/2610.12818) · [PlayWM](https://github.com/halcdev/playwm) · [INTACT](https://arxiv.org/abs/2607.26056) | `train_hjepa.py` (`hjepa_l2`) · `train_lewam.py` · `train_wm.py --preset playwm\|intact` |
| **Disentanglement & Bridges** | [SADL](https://arxiv.org/abs/2611.21596) · [DSReg](https://arxiv.org/abs/2610.09457) · [SplitJEPA](https://arxiv.org/abs/2610.12349) | `train_wm.py` (`--sadl-weight`, `--dsreg`, `wm_splitjepa`) · `eval_latents.py` |
| **Planners & Benchmarks** | CEM · MPPI · Gradient · Direct · LeWAM · PlayWM · Hierarchical (Toy, Grid9, `swm`) | `eval_plan.py` · `bench_speed.py` |

## Use it as a library

Here each target block is predicted separately. Its context can attend to that block's
positions, so the predictor must keep a separate context state for each block. The teacher
encodes each image once. The loss averages over images, blocks, positions and features.

```python
import torch
from cleanjepa import (
    EMAEncoder, MaskedPredictor, MultiBlock2DMasker, PredictionRelation,
    ViTEncoder, gather_tokens, resolve_target,
)

enc = ViTEncoder(img_size=64, patch_size=8, embed_dim=96, depth=2, heads=3,
                 use_cls_token=False)
teacher = EMAEncoder(enc)
pred = MaskedPredictor(enc.num_patches, enc_dim=96, pred_dim=96, depth=2, heads=3)
opt = torch.optim.AdamW([*enc.parameters(), *pred.parameters()], lr=1e-3)
masker = MultiBlock2DMasker(grid_size=enc.grid_size, num_targets=4)

images = torch.randn(4, 3, 64, 64)
context, blocks = masker(len(images), return_blocks=True)
rel = PredictionRelation(
    name="regions", source="visible", target="teacher",
    source_indices=context, target_indices=torch.stack(blocks, dim=1),
    visibility="isolated", context_reads_target=True, stop_gradient_target=True,
)

opt.zero_grad(set_to_none=True)
x = enc(images, mask_indices=rel.source_indices, return_tokens="patches")
y = pred.forward_relations(x, [rel])[rel.name]  # (B, K, M, D)
h = teacher(images, return_tokens="patches")
target = gather_tokens(h, rel.target_indices)
target = resolve_target(target, stop_gradient=rel.stop_gradient_target)
loss = torch.nn.functional.smooth_l1_loss(y.float(), target.float())
loss.backward()
opt.step()
teacher.update(enc, momentum=0.996)
print(loss.item())
```

For multiple predictions, pass a `PredictionGraph` to `plan_execution`. Use
`check_visibility` on an isolated copy to test dependencies. Time the actual steps with
`StepProfiler`. See the [migration guide](https://github.com/HappyFox001/CleanJepa/blob/v2/infra/CONTRIBUTING.md#migrating-from-1x).

## Layout

```text
cleanjepa/   models, masking, optim, regularizers, systems, planners, data, hub, probes, retrieval
configs/     YAML presets for Image, Video, Multimodal, and World-Model JEPA
recipes/     Explicit training, probing, retrieval, world-model, planning, and benchmark scripts
examples/    One folder per showcase built with CleanJepa (e.g. microduck_ice/: Microduck slippery-ice JEPA)
tests/       Fast CPU tests, one file per area
```

## Learn more

- [ROADMAP.md](https://github.com/HappyFox001/CleanJepa/blob/v2/infra/ROADMAP.md) · [CONTRIBUTING.md](https://github.com/HappyFox001/CleanJepa/blob/v2/infra/CONTRIBUTING.md) · [MIT License](https://github.com/HappyFox001/CleanJepa/blob/main/LICENSE)

```bibtex
@software{cleanjepa,
  title  = {CleanJepa: Readable JEPAs and Latent World Models in PyTorch},
  author = {{CleanJepa contributors}},
  url    = {https://github.com/HappyFox001/CleanJepa},
  year   = {2026}
}
```

## Friendly Links

- [LINUX DO](https://linux.do/)
