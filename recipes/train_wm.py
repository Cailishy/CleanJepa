"""CleanRL-style standalone training script for JEPA World Models.

Supports composing any combination of:
  - Encoder        : vit (trainable ViT) | dinov2 (frozen DINOv2 for DINO-WM) | a name registered
                     with `register_encoder` in an `--encoder-module`
  - Representation : cls (LeWM) | patches (Token-JEPA)
  - Prediction head: direct | residual
  - Anti-collapse  : sigreg (LeWM) | rdmreg (LpWM) | vicreg | none (frozen targets or ablations),
                     optionally with the SADL bridge on the encoder features (--sadl-weight)
  - Disentangling  : optional DSReg rotation head trained alongside the encoder (--dsreg);
                     SplitJEPA's invariant and variant heads on matched pairs (--splitjepa)
  - Policy head    : optional INTACT intent-to-action actor (--intact), planned with eval_plan.py --planner direct
  - Critic/proposer: optional PlayWM steps-to-goal critic & AWR proposer (--playwm), planned with eval_plan.py --planner playwm
  - Experiment infra: AMP (--amp bf16|fp16), --compile, collapse diagnostics, JSONL / W&B logging, --resume,
                     --keep-last N (prune older epoch checkpoints)
  - Multi-GPU: launch with torchrun; --batch-size is the global batch, split evenly across ranks

Multi-GPU example (4 GPUs, global batch 128):
  torchrun --nproc_per_node 4 recipes/train_wm.py --data /path/to/pusht_c1.h5 --batch-size 128 --save-dir runs/pusht_ddp

Presets name paper settings and compose left to right; explicit flags override them:
  python recipes/train_wm.py --data CleanJepa/toy-square/toy.h5 --preset toy,lpwm --epochs 30 --save-dir runs/toy_lpwm

`--config` loads a typed `WorldModelConfig` YAML (`configs/wm_*.yaml`). Dotted overrides apply to
that config, and explicit legacy flags still win, wherever they appear. Precedence: legacy flag >
dotted override > `--config` > `--preset` > parser default. For example:
  python recipes/train_wm.py --config configs/wm_lewm.yaml --data /path/to/pusht_c1.h5 \
      --encoder.embed_dim 384 --system.amp bf16 --no-dsreg.enabled

Each epoch writes the usual `cleanjepa.wm/v1` checkpoint and, next to it, a `cleanjepa/v2` bundle in
`<save-dir>/pretrained/` that `cleanjepa.from_pretrained` and `push_to_hub` read.

--data is a local HDF5 file or <owner>/<repo>/<file> of a Hugging Face dataset, downloaded on first use
(`cleanjepa.data.resolve_data`). It may also be set as `data.path` in the config.

Examples:
  # Quick run on the toy square world (a 26 MB download)
  python recipes/train_wm.py --data CleanJepa/toy-square/toy.h5 --preset toy --epochs 2

  # Original LeWM (CLS + direct + SIGReg) with bf16 AMP and checkpointing
  python recipes/train_wm.py --data /path/to/pusht_c1.h5 --rep cls --head direct --reg sigreg --amp bf16 --save-dir runs/pusht_lewm

  # LpWM-style non-negative sparse world model (RDMReg)
  python recipes/train_wm.py --data /path/to/pusht_c1.h5 --rep cls --reg rdmreg

  # Patch-token residual world model with frame-mean SIGReg
  python recipes/train_wm.py --data /path/to/tworoom_c1.h5 --rep patches --head residual --reg sigreg --sigreg-token-mode framemean

  # DINO-WM-style: predict raw frozen DINOv2 features, which cannot collapse (no projector or regularizer)
  python recipes/train_wm.py --data /path/to/pusht_c1.h5 --encoder dinov2 --rep patches --pool 1 --no-projector --embed-dim 384 --reg none

  # LeWM with the SADL bridge (weight 0.01 as in the official runs)
  python recipes/train_wm.py --data /path/to/pusht_c1.h5 --preset lewm --sadl-weight 0.01

  # DSReg: LeWM plus the DSReg rotation head, then state recovery with the trained rotation
  python recipes/train_wm.py --data CleanJepa/toy-square/toy.h5 --preset toy,lewm --dsreg --save-dir runs/toy_dsreg
  python recipes/eval_latents.py --env toy --ckpt runs/toy_dsreg/epoch_10.pt

  # SplitJEPA: invariant and variant heads trained on matched pairs (frames sharing the square's column)
  python recipes/train_wm.py --data CleanJepa/toy-square/toy.h5 --preset toy,splitjepa --save-dir runs/toy_splitjepa
  python recipes/eval_latents.py --env toy --ckpt runs/toy_splitjepa/epoch_10.pt

  # INTACT: LeWM plus the intent-to-action actor, then search-free planning
  python recipes/train_wm.py --data CleanJepa/toy-square/toy.h5 --preset toy,intact --save-dir runs/toy_intact
  python recipes/eval_plan.py --env toy --ckpt runs/toy_intact/epoch_10.pt --planner direct

  # PlayWM: LeWM plus the GCIVL steps-to-goal critic and AWR action proposer
  python recipes/train_wm.py --data CleanJepa/toy-square/toy.h5 --preset toy,playwm --save-dir runs/toy_playwm
  python recipes/eval_plan.py --env toy --ckpt runs/toy_playwm/epoch_10.pt --planner playwm

Memory: `--batch-size` and `--img-size` set the training activation footprint, and patch
representations cost more than CLS. The parser defaults (224 px, batch 128) target a large card.
When training runs out of memory, lower `--batch-size`, or `--img-size` (for example 112 at patch
size 14), and use `--amp bf16`, which also lowers activation memory. For example:
  python recipes/train_wm.py --preset lewm --data CleanJepa/grid9-l1-maze/grid_l1.h5 --frameskip 1 \
      --batch-size 32 --amp bf16 --save-dir runs/grid9_l1

Differences from the official code. The presets compose CleanJepa's world-model recipe; the
official projects mostly train image/video encoders, so some settings have no one-to-one
counterpart. The main remaining differences are:

LeWM (`lucas-maes/le-wm` at 8edfeb3, `config/train/lewm.yaml`, `jepa.py`, `train.py`):
  - Data: the official loader reads stable-worldmodel Pusht windows with `frameskip: 5`,
    `history_size: 3`, and the `proprio`/`state` columns, and splits 90/10 over windows. CleanJepa
    reads HDF5 `pixels`/`action` only, keeps the same frameskip/history defaults, and holds out 10%
    of episodes (`--val-fraction 0.1`) instead of windows. The Push-T file replays each
    demonstration many times with different noise, from the same start `state`; `--val-group-key
    state` holds out whole demonstrations, so that no replay of a validation episode is trained on.
  - Defaults: the official run is 100 epochs, bf16, batch 128. CleanJepa's parser defaults are 10
    epochs and `--amp none`; the `lewm` preset sets only the model choices. The shared settings
    match: AdamW 5e-5 with 1e-3 weight decay, gradient clip 1, and SIGReg weight 0.09 with 17 knots
    and 1024 projections.
  - Schedule: the official config uses stable-pretraining's
    `LinearWarmupCosineAnnealingLR`; CleanJepa warms up for 5% of the steps and cosine-decays
    (`warmup_cosine(total_steps, total_steps // 20)`).
  - Checkpointing: the official code uses Lightning object dumps every epoch. CleanJepa writes
    `epoch_*.pt` files with the resolved args, provenance, validation metrics, and exact resume.
  - Projector/predictor: the LeWM preset matches the official MLP widths, BatchNorm, predictor
    depth/heads/dim-head, MLP width, and dropout. CleanJepa additionally exposes residual heads and
    token predictors, which the `lewm` preset does not use.

DINO-WM (`gaoyuezhou/dino_wm` at 0a9492f, `conf/train.yaml`, `conf/predictor/vit.yaml`,
`models/visual_world_model.py`):
  - The official model is a frozen DINOv2 ViT-S/14 patch encoder, a causal ViT predictor (depth 6,
    heads 16, MLP 2048, dropout 0.1, mean pooling), proprio/action encoders, and a VQVAE decoder
    trained with reconstruction and latent losses. CleanJepa's `dino-wm` preset freezes the same
    DINOv2 patch tokens but predicts them with `TokenPredictor` (AdaLN action conditioning, no
    causal token stream), and has no proprio encoder, action-repeat, decoder, or reconstruction loss.
  - The official run uses batch 32, predictor/action learning rate 5e-4, decoder learning rate
    3e-4, and 100 epochs. CleanJepa uses one AdamW (default 5e-5) for the predictor and action
    encoder, batch 128, and 10 epochs.
  - `conf/train.yaml` uses `frameskip: 5`, `num_hist: 3`, `num_pred: 1`. CleanJepa matches
    frameskip and history, but always predicts `history_size` steps per window, so it has no
    separate `num_pred`.

LpWM (`YilunKuang/rectified-lp-jepa` at 5ae61ab,
`scripts/pretrain/imagenet-100/rectified_lpjepa_imagenet.yaml`,
`solo/losses/rectified_lpjepa.py`):
  - The official recipe is image pretraining: ResNet-50, two 224 crops with RRC/color/blur/
    solarization/flip, LARS at 0.165, batch 128, 1000 epochs, a 2048-wide projector with 8192
    projections, invariance weight 25 and RDM weight 125, with p=1, mu=0, and sigma_GN.
  - CleanJepa's `lpwm` preset is an action-conditioned world model: CLS ViT, direct head, RDMReg
    with p=1 and mu=0 at weight 0.5, AdamW 5e-5, batch 128, 10 epochs, and HDF5 trajectories. It
    has no multi-view augmentation, invariance term, or official image-pretraining optimizer.

VICReg (official image recipe, `scripts/pretrain/imagenet-100/vicreg.yaml` and
`solo/losses/vicreg.py`):
  - The official run uses ResNet18, LARS at 0.3, batch 128, 400 epochs, two-view augmentations, and
    VICReg's variance/covariance weights 25/1. CleanJepa's `vicreg` preset applies the same VICReg
    variance/covariance form (std 25, cov 1, unbiased std) as a world-model regularizer at weight
    0.09, with AdamW 5e-5, batch 128, and 10 epochs. Its prediction loss and HDF5 trajectory data
    have no official VICReg counterpart.

VISReg (`--reg visreg`, arXiv:2606.02572) applies its scale, sliced-Wasserstein shape, and center
terms to the compact CLS states per frame, at weight 0.5 by default. The image preset
`configs/visreg_vit_s.yaml` uses the paper's lambda = 0.9, which maps to weight 9.0 under
`pred + weight * reg`. There is no official VISReg world-model recipe; this is a CleanJepa
extension of the image objective.

SVReg (`--reg svreg`, arXiv:2611.35007) applies its squared hinge floor on the standard deviation
along random unit directions to the compact states at weight 0.5 by default. The image preset
`configs/svreg_vit_s.yaml` uses the paper's per-task lambda range starting value of 1.0. There is
no official SVReg world-model recipe; this is a CleanJepa extension.

The `toy` preset is CleanJepa-only; it has no official counterpart.

SADL (`--sadl-weight`, arXiv:2611.21596) adds `sadl_weight * bridge` to the LeWM loss, where the
bridge compares the CLS encoder features with the projected embeddings (`cleanjepa.SADL`).
Differences from the official SADL code (github.com/zju3dv/SADL, commit 45dc31a): this LeWM
recipe trains on windows of history_size + 1 frames, not the official INTACT-based trainer, the
statistics pool the global batch instead of the official per-task logical groups, and its fused
or streaming execution paths are not used.

DSReg (`--dsreg`, arXiv:2610.09457) trains a rotation head next to the encoder (`cleanjepa.DSReg`,
the paper's joint schedule): every step updates the head's running whitening and takes one Adam
step on its rotation to lower the l1 dependency criterion of the frames (average-pooled to
`--dsreg-obs-size`) on the whitened, detached embeddings, so the encoder receives no DSReg gradient
and its training is unchanged. After the last epoch the head is refit post hoc on the frozen encoder
(`--dsreg-refit` frames, starting from the trained rotation; rank 0 refits and broadcasts the head), and
it is saved in the checkpoint as `dsreg_head`; `eval_latents.py` scores it. Differences from the paper's joint schedule: the local
Jacobians of each step use the training batch (its frames as anchors and neighbours), the whitening
statistics are running averages over training batches, and the head's Adam step uses the paper's
post-hoc settings (learning rate 1e-2, gradient clipping at 10), and the refit defaults to 1000 steps
and 4 restarts (the post-hoc fit's 3000 and 12), since its first start is the trained rotation. The official code
(github.com/kunwuz/dsreg, commit 7e82379) implements only the post-hoc fit.

SplitJEPA (`--splitjepa`, arXiv:2610.12349) splits the projector into an invariant head and a variant
head (`cleanjepa.SplitProjector`; the embedding is `[z_H, z_L]` with `--split-invariant` = d_H
dimensions in z_H, half of `--embed-dim` by default) and adds `split_inv_weight * MSE(z_H(a), z_H(b))`
on matched pairs. Each training window's first frame `a` is matched with a frame `b` from another
training episode whose stored label (`--split-pair-key`, column `--split-pair-axis`, binned) is the
same (`cleanjepa.data.HDF5PairDataset`): in the toy world, a frame with the square in the same
column. The `splitjepa` preset sets the official VICReg coefficients (`--reg vicreg --reg-weight
0.04` equals the official 1.0 variance and 0.04 covariance weights), and the matched frames also
enter the regularizer's batch. Differences from the official SplitJEPA code
(github.com/splitjepa/splitjepa.github.io, commit de705fc, `robot/hl_maniskill/train_splitjepa.py`):
the pairs are mined from a stored label of the trajectory file (official: a prepared `pairs.h5` of
cross-trajectory and viewpoint pairs), there is one pair per window instead of a separate pair loader
with its own batch, the encoder, predictor, and optimizer are train_wm.py's (official: an
ImageNet-pretrained ResNet-50 with one-step MLP predictor, AdamW 3e-4, cosine per epoch, batch 32,
gradient clipping at 10; here `--grad-clip`, 1.0 by default), each head is train_wm.py's projector MLP
(Linear to `--projector-hidden-dim`, BatchNorm, GELU, Linear; official: Linear to 512, ReLU, Linear,
without normalization), the matched frames are encoded in the same call as the window, so they share its
BatchNorm batch, the prediction target is not detached (official: stop-gradient), and VICReg runs per
frame position over the window and the matched frames (official: on one pooled batch of both views and
both pair sides). `--splitjepa` cannot be combined with `--sadl-weight`.

INTACT (`--intact`, arXiv:2607.26056) adds `local_weight * NLL_local + goal_weight * NLL_goal` of the
demonstrated actions under the actor (`cleanjepa.models.intact`), stored in the checkpoint as
`intent_actor`. Differences from the official INTACT code (github.com/zju3dv/INTACT-JEPA, commit
f090746): windows are history_size + 1 frames (official: 8 frames, so 7 transitions per window and
a goal up to 7 steps ahead), the prediction loss covers the history_size transitions of the
window as in LeWM instead of every adjacent transition, the world model is CleanJepa's LeWM (its
direct head MLP has BatchNorm where the official pred_proj has none, and its action encoder is
Linear-SiLU-Linear where the official one adds a 4x-wide hidden layer), and the LR schedule is
train_wm.py's warmup-cosine (official: constant 5e-4).

PlayWM (`--playwm`, github.com/halcdev/playwm) attaches a twin-MLP steps-to-goal critic
(`GoalValueCritic`, trained with GCIVL expectile TD against an EMA target) and an advantage-weighted
regression action proposer (`ActionProposer`) to any CLS `JEPAWorldModel` on detached embeddings, so
world-model gradients are unchanged. Both heads are saved inside the standard `JEPAWorldModel`
checkpoint (`goal_critic`, `action_proposer`) and planned with `eval_plan.py --planner playwm`.
Differences from the standalone PlayWM repository are listed in `cleanjepa/models/playwm.py`.
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset, DistributedSampler, RandomSampler

from cleanjepa import (
    SADL,
    ActionProposer,
    DSReg,
    GoalValueCritic,
    IntentActionActor,
    JEPAWorldModel,
    RDMReg,
    SIGReg,
    SVReg,
    VICReg,
    VISReg,
    all_gather_with_grad,
    build_encoder,
    cleanup_distributed,
    enable_determinism,
    enable_fast_math,
    eval_mode,
    file_fingerprint,
    gpu_normalize_pixels,
    import_encoder_modules,
    init_distributed,
    latent_diagnostics,
    make_adamw,
    maybe_compile,
    rollout_mse,
    run_metadata,
)
from cleanjepa.checkpoint import check_format, save_world_model
from cleanjepa.configs.wm import (
    DEFAULT_REG_WEIGHT,
    LEGACY_ARGS,
    PRESETS,
    REG_ARGS,
    RESUME_FREE_ARGS,
    WM_CHOICES,
    WM_LEGACY_FIELDS,
    apply_legacy_args,
    legacy_args,
    resolve_presets,
)
from cleanjepa.configs.wm import parse_wm_args as parse_args
from cleanjepa.data import (
    FrozenFeatureDataset,
    HDF5PairDataset,
    HDF5TrajectoryDataset,
    PairEpochSampler,
    build_frozen_feature_cache,
    episode_groups,
    frozen_cache_key,
    resolve_data,
    split_episodes,
)
from cleanjepa.models import intent_action_loss, playwm_heads_loss
from cleanjepa.models.jepa import autoregressive_rollout
from cleanjepa.training import (
    append_jsonl,
    autocast_context,
    export_pretrained_bundle,
    make_grad_scaler,
    prepare_save_dir,
    prune_checkpoints,
    resolve_amp,
    seed_epoch,
    validate_world_model_resume,
    warmup_cosine,
)

__all__ = [
    "DEFAULT_REG_WEIGHT",
    "LEGACY_ARGS",
    "PRESETS",
    "REG_ARGS",
    "RESUME_FREE_ARGS",
    "WM_CHOICES",
    "WM_LEGACY_FIELDS",
    "WorldModelStep",
    "apply_legacy_args",
    "check_resume",
    "dsreg_observations",
    "dsreg_refit_data",
    "legacy_args",
    "main",
    "make_train_loader",
    "parse_args",
    "resolve_presets",
    "splitjepa_invariance",
    "validate",
]


class WorldModelStep(nn.Module):
    """One training forward pass. DDP synchronizes gradients only through a module's forward()."""

    def __init__(
        self,
        model: JEPAWorldModel,
        history_size: int,
        intact: dict | None = None,
        rollout_steps: int = 0,
    ):
        super().__init__()
        self.model, self.history_size, self.intact = model, history_size, intact
        self.rollout_steps = rollout_steps

    def forward(
        self,
        pixels: torch.Tensor | None,
        actions: torch.Tensor,
        prev_action: torch.Tensor | None = None,
        pair_pixels: torch.Tensor | None = None,
        features: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        tuple[torch.Tensor, dict[str, torch.Tensor]] | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """(B, T, C, H, W), (B, T, A), optional (B, A), optional (B, C, H, W), optional cached
        features (B, T, m) -> encoder features (B, T, ...), embeddings (B, T, ...), predictions
        (B, history_size, ...), the INTACT loss and stats (or None), the embeddings (B, 1, D) of
        SplitJEPA's matched frames (or None), and the autoregressive rollout
        (B, 1 + rollout_steps, D) or None.

        The actor, rollout, and matched frames run here, inside forward, so that DDP synchronizes
        their gradients too."""
        pair_emb = None
        if features is not None:
            if pair_pixels is not None:
                raise ValueError("cached Frozen Eyes features cannot be combined with SplitJEPA pairs.")
            feat = features
            emb = self.model.encode_cached_features(features)
        elif pair_pixels is None:
            feat, emb = self.model.encode_features(pixels)
        else:
            # One encoder call for the window and its matched frames, so the projector's BatchNorm
            # normalizes both with the same batch statistics (and updates them once per step).
            T = pixels.size(1)
            feat, emb = self.model.encode_features(torch.cat([pixels, pair_pixels[:, None]], dim=1))  # (B, T + 1, ...)
            feat, emb, pair_emb = feat[:, :T], emb[:, :T], emb[:, T:]
        act = self.model.encode_actions(actions)
        pred = self.model.predict(emb[:, : self.history_size], act[:, : self.history_size])
        rollout = None
        if self.rollout_steps:
            # Frozen Eyes Eq. 4: start from the first observed state and grow the context as predicted
            # states are fed back. Keep gradients through every unrolled step (model.rollout is the
            # no-grad planner path).
            rollout = autoregressive_rollout(self.model, emb[:, :1], actions[:, : self.rollout_steps])
        intact = None
        if self.intact is not None:
            # Transition t goes from frame t to t + 1 with action t, after action t - 1 (the block
            # before the window for t = 0).
            prev = torch.cat([prev_action[:, None], actions[:, :-2]], dim=1)  # (B, T - 1, A)
            intact = intent_action_loss(
                self.model.intent_actor, self.model.encode_actions, emb, prev, actions[:, :-1], **self.intact
            )
        return feat, emb, pred, intact, pair_emb, rollout


def splitjepa_invariance(emb: torch.Tensor, pair_emb: torch.Tensor, d_h: int) -> torch.Tensor:
    """(B, T, D) window and (B, 1, D) matched-frame embeddings -> FP32 MSE between the invariant
    blocks z_H (the first d_h dimensions) of each window's first frame and its matched frame."""
    return (emb[:, 0, :d_h].float() - pair_emb[:, 0, :d_h].float()).pow(2).mean()


def dsreg_observations(pixels: torch.Tensor, size: int) -> torch.Tensor:
    """(B, T, C, H, W) frames -> (B * T, C * size * size) observations for DSReg's Jacobians."""
    B, T = pixels.shape[:2]
    pooled = F.adaptive_avg_pool2d(pixels.detach().float().reshape(B * T, *pixels.shape[2:]), size)
    return pooled.reshape(B * T, -1)


@torch.no_grad()
def dsreg_refit_data(
    model: JEPAWorldModel, dataset: Dataset, num_frames: int, seed: int, img_size: int, obs_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Embeddings (M, D) and observations (M, p) of training frames for the final DSReg refit.

    The windows are drawn from `seed`, so a rerun refits on the same frames.
    """
    T = dataset[0]["pixels"].shape[0]
    count = min(len(dataset), -(-num_frames // T))
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:count]
    pixels = torch.stack([dataset[int(i)]["pixels"] for i in order]).to(device)  # (W, T, C, H, W)
    if pixels.dtype == torch.uint8:
        pixels = gpu_normalize_pixels(pixels, img_size=img_size)
    with eval_mode(model):
        emb = model.encode_pixels(pixels)  # (W, T, D)
    return emb.reshape(-1, emb.size(-1))[:num_frames], dsreg_observations(pixels, obs_size)[:num_frames]


def make_train_loader(
    dataset: Dataset,
    rank_batch: int,
    rank: int,
    world_size: int,
    shuffle_rng: torch.Generator,
    num_workers: int,
    pin_memory: bool,
    pair_epochs: bool = False,
) -> DataLoader:
    """Training loader that yields at least one full batch on every rank.

    Each rank draws a disjoint shard when `world_size > 1` (set_epoch() reseeds it every epoch). A
    split smaller than the requested batch trains on the whole split at once instead: capping the
    batch by the dataset rather than by the rank's shard left every rank with zero batches (100
    windows over 2 ranks at batch 128 gives 50 per rank, below the 64 each asks for), and the epoch
    then "finished" and saved a checkpoint without a single update.

    With `pair_epochs` the sampler is wrapped in `PairEpochSampler`, so an `HDF5PairDataset` draws
    each epoch's matched frames from (seed, epoch, window).

    Raises:
        SystemExit: there are fewer windows than ranks, so some rank would get none.
    """
    if world_size > 1:
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True)
    else:
        sampler = RandomSampler(dataset, generator=shuffle_rng)
    if len(sampler) == 0:
        raise SystemExit(f"{len(dataset)} training windows cannot be split over {world_size} ranks.")
    if pair_epochs:
        sampler = PairEpochSampler(sampler, len(dataset))
    return DataLoader(
        dataset,
        batch_size=min(rank_batch, len(sampler)),
        sampler=sampler,
        generator=torch.Generator(),
        drop_last=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )


@torch.no_grad()
def validate(
    model: JEPAWorldModel,
    loader: DataLoader,
    max_batches: int,
    history_size: int,
    img_size: int,
    device: torch.device,
    amp: tuple[bool, torch.dtype],
) -> dict[str, float]:
    """Mean one-step prediction loss and open-loop rollout MSE on held-out episodes.

    Metrics are means over the windows in the first `max_batches` batches. Each batch mean is
    weighted by its window count, so a short last batch counts as few windows, not as a full batch.
    """
    totals: dict[str, float] = {}
    batches = windows = 0
    with eval_mode(model):
        for batch in loader:
            if batches >= max_batches:
                break
            pixels = batch["pixels"].to(device, non_blocking=True)
            if pixels.dtype == torch.uint8:
                pixels = gpu_normalize_pixels(pixels, img_size=img_size)
            actions = batch["action"].to(device, non_blocking=True)
            with autocast_context(device, amp[1], enabled=amp[0]):
                emb = model.encode_pixels(pixels)
                pred = model.predict(emb[:, :history_size], model.encode_actions(actions)[:, :history_size])
                values = {"val_pred_loss": (pred.float() - emb[:, 1 : history_size + 1].float()).pow(2).mean().item()}
                values.update({f"val_{k}": v.item() for k, v in rollout_mse(model, pixels, actions).items()})
            for k, v in values.items():
                totals[k] = totals.get(k, 0.0) + v * pixels.size(0)
            batches += 1
            windows += pixels.size(0)
    return {k: v / max(windows, 1) for k, v in totals.items()}


def check_resume(
    ckpt: dict,
    args: argparse.Namespace,
    action_stats: dict[str, torch.Tensor] | None,
    steps_per_epoch: int,
    data_fingerprint: dict[str, object] | None = None,
) -> None:
    """Refuse to resume if any setting or dataset property would change the experiment."""
    saved_args = dict(ckpt["args"])
    # Checkpoints from before --state-dim existed used the encoder/state width for both.
    saved_args.setdefault("state_dim", saved_args.get("embed_dim", args.state_dim))
    validate_world_model_resume(
        ckpt, vars(args), action_stats, steps_per_epoch, data_fingerprint,
        free=RESUME_FREE_ARGS, legacy=LEGACY_ARGS, scoped=REG_ARGS, scope=args.reg, saved_args=saved_args,
    )  # fmt: skip


def main() -> None:
    args = parse_args()
    if args.keep_last < 0:
        raise SystemExit("--keep-last must be >= 0")
    torch.manual_seed(args.seed)
    if args.deterministic:
        enable_determinism()
    else:
        enable_fast_math()
    rank, world_size, device = init_distributed()
    main_rank = rank == 0
    if args.batch_size % world_size:
        raise SystemExit(f"--batch-size {args.batch_size} must be divisible by the {world_size} ranks.")
    rank_batch = args.batch_size // world_size
    use_amp, amp_dtype, use_scaler = resolve_amp(args.amp, device)

    img_size, patch_size = args.img_size, args.patch_size
    val_dataset = None
    data_path, data_source = resolve_data(args.data)
    hdf5 = {
        # One-step supervision needs history_size + 1 states; the rollout needs rollout_steps + 1.
        "num_steps": max(args.history_size + 1, args.rollout_steps + 1),
        "frameskip": args.frameskip, "img_size": img_size,
        "return_uint8": device.type == "cuda", **({"prev_action": True} if args.intact else {}),
    }  # fmt: skip
    dataset = HDF5TrajectoryDataset(data_path, **hdf5)
    train_eps = None
    if args.val_fraction > 0:
        groups = episode_groups(data_path, args.val_group_key) if args.val_group_key else None
        train_eps, val_eps = split_episodes(dataset.all_episodes, args.val_fraction, args.val_split_seed, groups)
        dataset = HDF5TrajectoryDataset(data_path, episodes=train_eps, **hdf5)
        val_dataset = HDF5TrajectoryDataset(data_path, episodes=val_eps, **hdf5)
    if args.splitjepa:
        # Matched frames come from the training episodes only, so validation episodes stay unseen.
        try:
            dataset = HDF5PairDataset(
                data_path, pair_key=args.split_pair_key, pair_axis=args.split_pair_axis,
                pair_bins=args.split_pair_bins or None, pair_seed=args.seed, episodes=train_eps, **hdf5,
            )  # fmt: skip
        except ValueError as exc:
            raise SystemExit(f"--splitjepa: {exc}") from exc
    action_dim = dataset.action_dim
    # Planners output normalized actions; evaluation needs these (A_raw,) stats to undo that.
    action_stats = {"mean": dataset.act_mean, "std": dataset.act_std}
    data_fingerprint = file_fingerprint(data_path)
    provenance = {**run_metadata(), "world_size": world_size, "data_source": data_source}

    # Shuffling and worker seeding get their own generators so that neither depends on how much
    # global randomness (dropout, SIGReg projections) was used before. See the per-epoch seeding below.
    shuffle_rng = torch.Generator()
    loader = make_train_loader(
        dataset, rank_batch, rank, world_size, shuffle_rng, args.num_workers, device.type == "cuda", args.splitjepa
    )  # fmt: skip
    sampler = loader.sampler
    if main_rank and loader.batch_size < rank_batch:
        print(
            f"[CleanJepa] --batch-size {args.batch_size} exceeds the {len(dataset)} training windows; "
            f"training on {loader.batch_size * world_size} per step."
        )

    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset, batch_size=min(args.batch_size, len(val_dataset)), shuffle=False, drop_last=False,
            num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
        )  # fmt: skip

    import_encoder_modules(args.encoder_module)
    encoder = build_encoder({**vars(args), "img_size": img_size, "patch_size": patch_size})
    model = JEPAWorldModel(
        encoder=encoder,
        action_dim=action_dim,
        embed_dim=args.state_dim,
        history_size=args.history_size,
        representation=args.rep,
        pool=args.pool,
        head_mode=args.head,
        relu_out=(args.reg == "rdmreg"),
        predictor_depth=args.pred_depth,
        predictor_heads=args.pred_heads,
        factorized_predictor=args.factorized,
        use_projector=not args.no_projector,
        projector_act=args.projector_act,
        intent_actor=(
            IntentActionActor(args.state_dim, args.state_dim, action_dim, hidden_dim=args.intact_hidden, depth=args.intact_depth)
            if args.intact
            else None
        ),
        dsreg_head=(
            DSReg(args.state_dim, k=args.dsreg_k, ridge=args.dsreg_ridge, anchors=args.dsreg_anchors, momentum=args.dsreg_momentum)
            if args.dsreg
            else None
        ),
        goal_critic=(
            GoalValueCritic(args.state_dim, hidden_dim=args.playwm_hidden, depth=args.playwm_depth, gamma=args.playwm_gamma)
            if args.playwm
            else None
        ),
        action_proposer=(
            ActionProposer(args.state_dim, action_dim, hidden_dim=args.playwm_hidden, depth=args.playwm_depth)
            if args.playwm
            else None
        ),
        split_invariant=args.split_invariant,
        frozen_eyes=args.frozen_eyes,
        frozen_readout=args.frozen_readout,
        frozen_grid=args.frozen_grid,
        frozen_adapter=args.frozen_adapter,
        frozen_adapter_hidden=args.frozen_adapter_hidden,
        predictor_head=args.predictor_head,
    ).to(device)

    if args.reg == "sigreg":
        reg_fn = SIGReg(token_mode=args.sigreg_token_mode, quadrature=args.sigreg_quadrature).to(device)
    elif args.reg == "rdmreg":
        reg_fn = RDMReg(p=args.rdm_p, mu=args.rdm_mu).to(device)
    elif args.reg == "vicreg":
        reg_fn = VICReg(std_correction=args.vicreg_std_correction).to(device)
    elif args.reg == "visreg":
        reg_fn = VISReg().to(device)
    elif args.reg == "svreg":
        reg_fn = SVReg().to(device)
    else:
        reg_fn = None
        if main_rank and not (args.encoder == "dinov2" and args.no_projector):
            print("[CleanJepa] WARNING: --reg none with trainable targets is expected to collapse (ablation only).")
    sadl_fn = SADL(reg_fn) if args.sadl_weight > 0 else None

    # Detached auxiliary heads (DSReg, PlayWM) have their own Adam optimizers so world-model weight
    # decay and gradients stay untouched.
    _aux_prefixes = ("dsreg_head.", "goal_critic.", "action_proposer.")
    trainable_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith(_aux_prefixes)]
    optimizer = make_adamw(trainable_params, lr=args.lr, weight_decay=args.weight_decay, device=device)
    dsreg_head = model.dsreg_head
    dsreg_optimizer = torch.optim.Adam(dsreg_head.parameters(), lr=args.dsreg_lr) if dsreg_head is not None else None
    playwm_params = (
        [*model.goal_critic.parameters(), *model.action_proposer.parameters()]
        if model.goal_critic is not None and model.action_proposer is not None
        else []
    )
    playwm_optimizer = torch.optim.Adam(playwm_params, lr=args.playwm_lr) if playwm_params else None
    playwm_critic_target = copy.deepcopy(model.goal_critic).eval() if model.goal_critic is not None else None
    if playwm_critic_target is not None:
        playwm_critic_target.requires_grad_(False)
    total_steps = args.epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(total_steps, max(1, total_steps // 20)))
    scaler = make_grad_scaler(use_scaler)

    start_epoch = 1
    global_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        try:
            check_format(ckpt)
        except ValueError as exc:
            raise SystemExit(f"--resume: {exc}") from exc
        if "optimizer" not in ckpt:
            # An export_world_model file keeps epoch and global_step but not the optimizer state;
            # continuing from it would restart AdamW's moments mid-schedule while claiming to resume.
            raise SystemExit(
                f"--resume: {args.resume} has no optimizer state (an inference-only export); "
                "resume from a training checkpoint."
            )
        check_resume(ckpt, args, action_stats, len(loader), data_fingerprint)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt and scaler is not None:
            scaler.load_state_dict(ckpt["scaler"])
        if dsreg_optimizer is not None:
            dsreg_optimizer.load_state_dict(ckpt["dsreg_optimizer"])
        if playwm_optimizer is not None:
            playwm_optimizer.load_state_dict(ckpt["playwm_optimizer"])
            playwm_critic_target.load_state_dict(ckpt["playwm_critic_target"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        global_step = int(ckpt.get("global_step", (start_epoch - 1) * len(loader)))
        if main_rank:
            print(f"[CleanJepa] resumed from {args.resume} (next epoch={start_epoch}, global_step={global_step})")

    if args.frozen_cache_dir:
        # Cache the readout, not the adapter state: adapter/predictor settings can change without
        # invalidating the encoder features. Run after --resume (and before --compile) so the cache
        # key and cached features match the resumed checkpoint's encoder weights, not fresh init.
        cache_key = frozen_cache_key(
            model, data_fingerprint, train_eps, len(dataset), hdf5["num_steps"], vars(args)
        )
        if main_rank:
            build_frozen_feature_cache(
                model, dataset, args.frozen_cache_dir, cache_key,
                batch_size=min(args.batch_size, 32), num_workers=args.num_workers,
                device=device, log_every=50,
            )  # fmt: skip
        if world_size > 1:
            dist.barrier()
        dataset = FrozenFeatureDataset(dataset, args.frozen_cache_dir, cache_key)
        loader = make_train_loader(
            dataset, rank_batch, rank, world_size, shuffle_rng, args.num_workers,
            device.type == "cuda", args.splitjepa,
        )  # fmt: skip
        sampler = loader.sampler

    if args.compile != "none":
        # Compile only after --resume: checkpoints store clean keys, but compiled modules prefix theirs
        # with `_orig_mod.`, so loading into an already-compiled model would fail.
        model.encoder = maybe_compile(model.encoder, mode=args.compile)
        model.predictor = maybe_compile(model.predictor, mode=args.compile)

    intact_cfg = (
        {"local_weight": args.intact_local_weight, "goal_weight": args.intact_goal_weight, "mode": args.intact_mode}
        if args.intact
        else None
    )
    step_module: nn.Module = WorldModelStep(model, args.history_size, intact_cfg, args.rollout_steps)
    if world_size > 1:
        ignored: list[str] = []
        for attr in ("dsreg_head", "goal_critic", "action_proposer"):
            sub = getattr(model, attr, None)
            if sub is not None:
                ignored += [f"model.{attr}.{n}" for n, _ in sub.named_parameters()]
                ignored += [f"model.{attr}.{n}" for n, _ in sub.named_buffers()]
        if ignored:
            # Auxiliary heads learn from detached gathered batches outside DDP's forward().
            DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(step_module, ignored)
    if world_size > 1:
        if device.type == "cuda":
            # Projector BatchNorm statistics over the global batch, as in single-GPU training.
            step_module = nn.SyncBatchNorm.convert_sync_batchnorm(step_module)
        step_module = DistributedDataParallel(step_module, device_ids=[device.index] if device.type == "cuda" else None)

    if args.save_dir and main_rank:
        prepare_save_dir(Path(args.save_dir), args.resume, global_step)
        # One record per launch (a resumed run adds a line), so every metric row can be traced.
        append_jsonl(
            Path(args.save_dir) / "runs.jsonl",
            {"start_step": global_step, "args": vars(args), "data_fingerprint": data_fingerprint, **provenance},
        )

    wandb_run = None
    if args.wandb and main_rank:
        try:
            import wandb
        except ImportError as exc:
            raise SystemExit("Install optional logging extra (`pip install -e '.[logging]'`) to use --wandb.") from exc
        wandb_run = wandb.init(project=args.wandb_project, name=args.run_name, config=vars(args))

    metrics_path = Path(args.save_dir) / "metrics.jsonl" if args.save_dir and main_rank else None
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    if main_rank:
        print(
            f"[CleanJepa] device={device} ranks={world_size} amp={args.amp} compile={args.compile} "
            f"params={n_params:.2f}M rep={args.rep} head={args.head} reg={args.reg}"
        )

    for epoch in range(start_epoch, args.epochs + 1):
        # Seed each epoch from (seed, epoch) so a resumed run repeats the same shuffling, dropout, and
        # SIGReg projections as an uninterrupted one.
        epoch_seed = seed_epoch(args.seed, epoch, shuffle_rng)
        if isinstance(sampler, PairEpochSampler):
            sampler.set_epoch(epoch)
        base_sampler = sampler.sampler if isinstance(sampler, PairEpochSampler) else sampler
        if isinstance(base_sampler, DistributedSampler):
            base_sampler.set_epoch(epoch_seed)
        model.train()
        t0 = time.time()
        last_pixels: torch.Tensor | None = None
        last_actions: torch.Tensor | None = None

        for step, batch in enumerate(loader, start=1):
            features = batch.get("features")
            if features is not None:
                features = features.to(device, non_blocking=True)
            need_pixels = features is None or dsreg_head is not None or step == len(loader)
            pixels: torch.Tensor | None = None
            if need_pixels:
                pixels = batch["pixels"].to(device, non_blocking=True)
                if pixels.dtype == torch.uint8:
                    # HDF5 frames arrive as uint8 on CUDA (normalized here) or already normalized on CPU.
                    pixels = gpu_normalize_pixels(pixels, img_size=img_size)
            actions = batch["action"].to(device, non_blocking=True)
            last_pixels, last_actions = pixels, actions

            with autocast_context(device, amp_dtype, enabled=use_amp):
                prev_action = batch["prev_action"].to(device, non_blocking=True) if args.intact else None
                pair_pixels = None
                if args.splitjepa:
                    pair_pixels = batch["pair_pixels"].to(device, non_blocking=True)
                    if pair_pixels.dtype == torch.uint8:
                        pair_pixels = gpu_normalize_pixels(pair_pixels, img_size=img_size)
                feat, emb, pred_emb, intact, pair_emb, rollout = step_module(
                    pixels, actions, prev_action, pair_pixels, features
                )
                pred_loss = (pred_emb.float() - emb[:, 1 : args.history_size + 1].float()).pow(2).mean()
                # Regularizers measure spread across the batch, so they see the global batch: with
                # all_gather_with_grad and DDP's gradient averaging this matches single-GPU training.
                # SplitJEPA's matched frames join the regularized batch as one more frame position.
                emb_all = all_gather_with_grad(emb if pair_emb is None else torch.cat([emb, pair_emb], dim=1))
                reg_stats: dict[str, torch.Tensor] = {}
                if reg_fn is None:
                    reg_loss = pred_loss.new_zeros(())
                elif args.reg == "sigreg":
                    reg_loss = reg_fn(emb_all)
                else:
                    reg_loss, reg_stats = reg_fn(emb_all)

                loss = pred_loss + args.reg_weight * reg_loss
                if rollout is not None:
                    rollout_loss = (
                        rollout[:, 1:].float() - emb[:, 1 : args.rollout_steps + 1].float()
                    ).pow(2).mean()
                    reg_stats = {**reg_stats, "rollout_loss": rollout_loss.detach()}
                    loss = loss + args.rollout_weight * rollout_loss
                if sadl_fn is not None:
                    sadl_loss, sadl_stats = sadl_fn(all_gather_with_grad(feat), emb_all, reg_loss)
                    reg_stats = {**reg_stats, "sadl_loss": sadl_loss.detach(), **sadl_stats}
                    loss = loss + args.sadl_weight * sadl_loss
                if intact is not None:
                    reg_stats = {**reg_stats, "intact_loss": intact[0].detach(), **intact[1]}
                    loss = loss + intact[0]
                if pair_emb is not None:
                    split_inv = splitjepa_invariance(emb, pair_emb, args.split_invariant)
                    reg_stats = {**reg_stats, "split_inv_loss": split_inv.detach()}
                    loss = loss + args.split_inv_weight * split_inv

            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
                optimizer.step()
            if dsreg_head is not None:
                # One step of the DSReg head on the gathered batch; its loss reaches only the head.
                dsreg_loss, dsreg_stats = dsreg_head(
                    all_gather_with_grad(emb.detach()), all_gather_with_grad(dsreg_observations(pixels, args.dsreg_obs_size))
                )  # fmt: skip
                dsreg_optimizer.zero_grad(set_to_none=True)
                dsreg_loss.backward()
                if world_size > 1:
                    dist.all_reduce(dsreg_head.raw.grad)
                    dsreg_head.raw.grad /= world_size
                torch.nn.utils.clip_grad_norm_(dsreg_head.parameters(), 10.0)
                dsreg_optimizer.step()
                reg_stats = {**reg_stats, **dsreg_stats}
            if playwm_optimizer is not None:
                # One GCIVL + AWR step on the detached gathered windows; seed per step so resume is exact.
                pw_gen = torch.Generator().manual_seed(args.seed * 1_000_003 + global_step + 1)
                pw_loss, pw_stats = playwm_heads_loss(
                    model.goal_critic, playwm_critic_target, model.action_proposer,
                    all_gather_with_grad(emb.detach()), all_gather_with_grad(actions[:, :-1].detach()),
                    tau=args.playwm_tau, beta=args.playwm_beta, generator=pw_gen,
                )  # fmt: skip
                playwm_optimizer.zero_grad(set_to_none=True)
                pw_loss.backward()
                if world_size > 1:
                    for p in playwm_params:
                        if p.grad is not None:
                            dist.all_reduce(p.grad)
                            p.grad /= world_size
                playwm_optimizer.step()
                with torch.no_grad():
                    for p_o, p_t in zip(model.goal_critic.parameters(), playwm_critic_target.parameters(), strict=True):
                        p_t.lerp_(p_o, args.playwm_ema)
                reg_stats = {**reg_stats, **pw_stats}
            lr_used = scheduler.get_last_lr()[0]  # Read before scheduler.step() moves to the next step's LR.
            scheduler.step()
            global_step += 1

            if main_rank and (step % args.log_every == 0 or step == len(loader)):
                diag = latent_diagnostics(emb)
                merged = {**reg_stats, **diag}
                extra = " ".join(f"{k}={v.item():.3f}" for k, v in merged.items())
                print(
                    f"epoch {epoch:02d}/{args.epochs} step {step:04d}/{len(loader)} | "
                    f"loss={loss.item():.4f} pred={pred_loss.item():.4f} {args.reg}={reg_loss.item():.4f} "
                    f"lr={lr_used:.2e} {extra}"
                )
                record: dict[str, float | int] = {
                    "epoch": epoch,
                    "step": global_step,
                    "loss": round(loss.item(), 6),
                    "pred_loss": round(pred_loss.item(), 6),
                    "reg_loss": round(reg_loss.item(), 6),
                    "lr": lr_used,
                    **{k: round(v.item(), 6) for k, v in merged.items()},
                }
                if metrics_path is not None:
                    append_jsonl(metrics_path, record)
                if wandb_run is not None:
                    wandb_run.log(record, step=global_step)

        dt = time.time() - t0
        roll_str = ""
        if main_rank and last_pixels is not None and last_actions is not None:
            # This is the last training batch, not held-out data, so label the metrics accordingly.
            with torch.no_grad():  # rollout_mse encodes the batch itself; no graph is needed here.
                roll = rollout_mse(model, last_pixels, last_actions, init_steps=1)
            roll = {f"train_{k}": v for k, v in roll.items()}
            roll_str = " | " + " ".join(f"{k}={v.item():.4f}" for k, v in roll.items())
            epoch_record: dict[str, float | int] = {
                "epoch": epoch,
                "step": global_step,
                "epoch_time_s": round(dt, 2),
                **{k: round(v.item(), 6) for k, v in roll.items()},
            }
            if metrics_path is not None:
                append_jsonl(metrics_path, epoch_record)
            if wandb_run is not None:
                wandb_run.log(epoch_record, step=global_step)
        if main_rank and val_loader is not None:
            val = validate(model, val_loader, args.val_batches, args.history_size, img_size, device, (use_amp, amp_dtype))
            roll_str += " | " + " ".join(f"{k}={v:.4f}" for k, v in val.items())
            val_record = {"epoch": epoch, "step": global_step, **{k: round(v, 6) for k, v in val.items()}}
            if metrics_path is not None:
                append_jsonl(metrics_path, val_record)
            if wandb_run is not None:
                wandb_run.log(val_record, step=global_step)
        if main_rank:
            print(f"epoch {epoch:02d} done in {dt:.1f}s{roll_str}")
        if dsreg_head is not None and epoch == args.epochs and args.dsreg_refit > 0:
            if main_rank:
                refit_emb, refit_obs = dsreg_refit_data(
                    model, dataset, args.dsreg_refit, args.seed, img_size, args.dsreg_obs_size, device
                )  # fmt: skip
                info = dsreg_head.refit(
                    refit_emb, refit_obs, steps=args.dsreg_refit_steps, lr=args.dsreg_lr,
                    restarts=args.dsreg_refit_restarts, generator=torch.Generator().manual_seed(args.seed + 1),
                )  # fmt: skip
            if world_size > 1:
                # Rank 0 refits once and the others take its head, so every replica saves the same one.
                for t in (dsreg_head.raw.data, dsreg_head.start, dsreg_head.mean, dsreg_head.cov):
                    dist.broadcast(t, src=0)
            if main_rank:
                print(f"[CleanJepa] DSReg refit on {refit_emb.size(0)} frames: criterion "
                      f"{info['criterion_before']:.4f} -> {info['criterion_after']:.4f}")  # fmt: skip
                refit_record = {"epoch": epoch, "step": global_step, **{f"dsreg_refit_{k}": v for k, v in info.items()}}
                if metrics_path is not None:
                    append_jsonl(metrics_path, refit_record)
                if wandb_run is not None:
                    wandb_run.log(refit_record, step=global_step)

        if args.save_dir and main_rank:
            out = Path(args.save_dir)
            out.mkdir(parents=True, exist_ok=True)
            extra = {"scheduler": scheduler.state_dict(), "steps_per_epoch": len(loader)}
            if scaler is not None:
                extra["scaler"] = scaler.state_dict()
            if dsreg_optimizer is not None:
                extra["dsreg_optimizer"] = dsreg_optimizer.state_dict()
            if playwm_optimizer is not None:
                extra["playwm_optimizer"] = playwm_optimizer.state_dict()
                extra["playwm_critic_target"] = playwm_critic_target.state_dict()
            # Writes the cleanjepa.wm/v1 payload atomically, so a crash cannot truncate a resume point.
            save_world_model(
                out / f"epoch_{epoch:02d}.pt", model, vars(args), action_stats, optimizer=optimizer, epoch=epoch,
                global_step=global_step, provenance=provenance, data_fingerprint=data_fingerprint, extra=extra,
            )  # fmt: skip
            # The same weights in the Hub format, so from_pretrained() and push_to_hub() work without
            # the optimizer state. The flat args are what build_world_model() reads.
            export_pretrained_bundle(
                model, out, vars(args), kind="world_model", rank=rank, subdir="pretrained",
                metadata={
                    "epoch": epoch,
                    "global_step": global_step,
                    "checkpoint_format": "cleanjepa.wm/v1",
                    # `eval_plan.py --held-out` repeats this run's validation split from the bundle.
                    "data_fingerprint": data_fingerprint,
                    # Planners undo action normalization with these (A_raw,) statistics.
                    "action_stats": action_stats,
                },
            )  # fmt: skip
            prune_checkpoints(out, keep_last=args.keep_last)
        if world_size > 1:
            dist.barrier()  # Other ranks wait for validation and the checkpoint before continuing.

    if world_size > 1:
        # DDP keeps replicas identical; a mismatch here would mean gradients were not synchronized.
        tensors = [*model.parameters()]
        if dsreg_head is not None:  # Its buffers are kept identical by hand, outside DDP.
            tensors += [dsreg_head.start, dsreg_head.mean, dsreg_head.cov]
        checksum = torch.stack([t.detach().double().sum() for t in tensors]).sum().reshape(1)
        gathered = [torch.zeros_like(checksum) for _ in range(world_size)]
        dist.all_gather(gathered, checksum)
        if any(not torch.equal(g, gathered[0]) for g in gathered):
            raise RuntimeError(f"DDP ranks diverged: parameter checksums {[g.item() for g in gathered]}")
        if main_rank:
            print(f"[CleanJepa] DDP check: parameters identical on all {world_size} ranks")
    if wandb_run is not None:
        wandb_run.finish()
    cleanup_distributed()


if __name__ == "__main__":
    main()
