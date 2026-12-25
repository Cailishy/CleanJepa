"""Unified Image JEPA pretraining recipe (I-JEPA, LeJEPA / SIGReg, LpJEPA / RDMReg, VICReg, DINO).

Composes orthogonal CleanJepa primitives from registries (`build_encoder`, `build_predictor`,
`build_masker`, `build_objective`, `build_image_dataset`) using typed `TrainConfig` YAML presets and
dotted CLI overrides (`parse_config_cli`), around a flat, explicit PyTorch training loop:

  1. **Masked prediction + EMA** (`masking.name=multiblock_2d`, `objective.name=ema`):
     I-JEPA (Assran et al., 2023). Samples a context block and K disjoint target blocks via
     `MultiBlock2DMasker`, encodes visible context patches with the online encoder, predicts target
     patch embeddings via `MaskedPredictor` (either jointly or per-block via `independent_targets`),
     regresses against layer-normalized `EMAEncoder` patch features with smooth-L1 loss, and updates
     the target encoder with a linear momentum schedule alongside cosine LR and cosine weight decay.

  2. **Multi-view predictive + Anti-Collapse** (`masking.name=multiview`,
     `objective.name=sigreg|rdmreg|vicreg|visreg|svreg`):
     LeJEPA (Balestriero & LeCun, 2025), Rectified LpJEPA (`RDMReg`), and `VICReg` (Bardes et al.,
     2022). Generates global and local crops via `MultiViewGenerator`, encodes all views with the
     online encoder and `MLPProjector` (with `rep_relu` non-negative outputs for `RDMReg`),
     minimizes MSE from every view embedding to the mean of the global views with NO EMA encoder
     and NO stop-gradient, and prevents collapse via `SIGReg`, `RDMReg`, `VICReg`, `VISReg`, or
     `SVReg`.

  3. **Multi-view self-distillation** (`masking.name=multiview`, `objective.name=dino`):
     DINO (Caron et al., 2021). Expresses cross-view distillation via a `PredictionRelation` with
     `stop_gradient_target=True` and `encode_once_and_gather`: the online student encodes all global
     and local views once with gradients, the EMA teacher encoder + projector encode only the global
     views once under `torch.no_grad()`, `DINOLoss` computes centered/sharpened cross-view
     cross-entropy in FP32, and both EMA teacher networks update with a linear momentum schedule.

Differences from the official code:
  - **I-JEPA** (`facebookresearch/ijepa`):
    * Official architecture parity options (`use_cls_token=false`, fixed 2D `pos_embed_type=sincos`,
      `norm_eps=1e-6`, and per-block `independent_targets=true`) are enabled in
      `configs/ijepa_vit_b.yaml`.
    * `MultiBlock2DMasker` allows blocks to touch the bottom and right grid edges (the official
      `randint(0, grid - h)` excludes the last row and column) and trims context masks to a fixed
      length per batch with a deterministic subset for `torch.compile` shape stability.
    * Linear LR warmup starts from `lr / warmup_steps` (official starts from `0.2 * lr`).
    * Runs single-device (CPU/CUDA/MPS) without mandatory multi-node DDP launcher plumbing.
  - **LeJEPA** (`galilai-group/lejepa`, Balestriero & LeCun, 2025):
    * Multi-view crops and color jitter run on-device in pure PyTorch (`MultiViewGenerator` via
      `F.grid_sample`), with `local_size` defaulting to `global_size` in the LeJEPA preset; when
      `local_size` differs, `encode_multiview` groups views by resolution and `ViTEncoder`
      bicubic-interpolates `pos_embed` (official uses CPU torchvision transforms).
    * Uses CleanJepa's 2-layer `MLPProjector` (`Linear -> BatchNorm1d -> GELU -> Linear`, plus
      `rep_relu` for `RDMReg`) on the encoder representation; downstream probing evaluates the
      encoder backbone.
    * Total loss is `pred_loss + objective.weight * reg_loss` (official uses
      `(1 - lambda) * pred_loss + lambda * reg_loss`, equivalent up to a constant `(1 - lambda)`
      scale factor when `weight = lambda / (1 - lambda)`).
    * Regularizer statistics are computed on the local batch (single-process loop).
  - **DINO** (`facebookresearch/dino`, Caron et al., 2021):
    * Uses CleanJepa's 2-layer BN-free L2-normalized cosine `MLPProjector` (`Linear -> GELU ->`
      L2-normalized hidden/weight `Linear` with `bias=False`) rather than DINO's 3-layer projection
      head, and keeps a constant `teacher_temp` without a teacher-temperature warmup schedule.
    * Uses on-device `MultiViewGenerator` crops (`224x224` global, `96x96` local) with
      resolution-grouped ViT encoding and a linear EMA momentum schedule (`linear_ema_momentum`)
      for both encoder and projector targets.

Examples:
  # I-JEPA ViT-B/16 on an ImageFolder dataset
  python recipes/pretrain_image.py --config configs/ijepa_vit_b.yaml --data.path /path/to/imagenet

  # LeJEPA ViT-S/16 (SIGReg, no EMA) on an ImageFolder dataset
  python recipes/pretrain_image.py --config configs/lejepa_vit_s.yaml --data.path /path/to/imagenet

  # Rectified LpJEPA ViT-S/16 (RDMReg, no EMA) on an ImageFolder dataset
  python recipes/pretrain_image.py --config configs/rdmreg_vit_s.yaml --data.path /path/to/imagenet

  # DINO ViT-S/16 (multi-view self-distillation with EMA teacher + centering)
  python recipes/pretrain_image.py --config configs/dino_vit_s.yaml --data.path /path/to/imagenet

  # Fast CPU smoke run on built-in synthetic images
  python recipes/pretrain_image.py --config configs/lejepa_vit_s.yaml \\
      --data.source synthetic --data.batch_size 8 --data.num_workers 0 \\
      --encoder.img_size 32 --encoder.patch_size 8 --encoder.embed_dim 32 \\
      --encoder.depth 1 --encoder.heads 4 --predictor.pred_dim 32 --predictor.mlp_dim 64 \\
      --objective.num_proj 64 --system.amp none --epochs 2 --save_dir runs/smoke_lejepa

Use --log_diagnostics to include main-rank geometry, collapse warnings and timings in
metrics.jsonl at each training log step. Timings cover forward/loss and backward/update
(including EMA), excluding data loading, device transfer and logging.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from contextlib import ExitStack, nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import (
    DataLoader,
    Dataset,
    DistributedSampler,
    IterableDataset,
    RandomSampler,
    Subset,
)

from cleanjepa import (
    EMAEncoder,
    MLPProjector,
    PredictionRelation,
    StepProfiler,
    ViTEncoder,
    all_gather_with_grad,
    build_encoder,
    build_objective,
    build_predictor,
    cleanup_distributed,
    diagnose_training_step,
    enable_fast_math,
    encode_once_and_gather,
    eval_mode,
    gather_tokens,
    gpu_normalize_pixels,
    import_encoder_modules,
    init_distributed,
    maybe_compile,
    pick_device,
    prediction_residuals,
    reduce_stat_axes,
    resolve_target,
    run_metadata,
    synchronize,
)
from cleanjepa.configs import (
    TrainConfig,
    parse_config_cli,
    save_config,
    to_dict,
)
from cleanjepa.data import build_image_dataset
from cleanjepa.evaluation import training_log_metrics
from cleanjepa.masking import build_masker
from cleanjepa.optim import (
    apply_lr_wd,
    build_optimizer,
    linear_ema_momentum,
)
from cleanjepa.training import (
    PRETRAIN_RESUME_FREE_KEYS,
    append_jsonl,
    autocast_context,
    call_regularizer,
    compute_wd,
    dataset_fingerprint,
    export_pretrained_bundle,
    full_optimizer_state_dict,
    full_state_dict,
    load_optimizer_state_dict,
    make_grad_scaler,
    make_lr_schedule,
    multiview_prediction_loss,
    prepare_save_dir,
    prune_checkpoints,
    resolve_amp,
    seed_epoch,
    unwrap_model,
    update_ema,
    validate_pretrain_config,
    validate_pretrain_resume,
    wrap_distributed,
)

CHECKPOINT_FORMAT = "cleanjepa.pretrain_image/v1"
RESUME_FREE_KEYS = PRETRAIN_RESUME_FREE_KEYS
MAX_VAL_BATCHES = 20


def default_fixed_mask_lens(
    num_patches: int,
    num_targets: int,
    target_scale: tuple[float, float] = (0.15, 0.2),
    min_keep: int = 10,
) -> tuple[int, int]:
    """Choose compile-safe `(fixed_context_len, fixed_target_len)` with `Mc + K * Mb <= N`.

    `fixed_target_len` is the per-block token count `Mb`. Targets track the lower bound of
    `target_scale` while reserving room for visible context tokens so `torch.compile` sees
    constant tensor shapes across steps without recompilation.
    """
    k = max(1, num_targets)
    keep_floor = min(max(1, min_keep), max(1, num_patches - k))
    max_mb = max(1, (num_patches - keep_floor) // k)
    raw_mb = max(1, int(round(num_patches * target_scale[0])))
    fixed_target_len = min(raw_mb, max_mb)

    remaining = max(1, num_patches - k * fixed_target_len)
    raw_mc = max(keep_floor, int(round(num_patches * 0.35)))
    fixed_context_len = min(raw_mc, remaining)
    return fixed_context_len, fixed_target_len


def resolve_config(cfg: TrainConfig) -> TrainConfig:
    """Validate and resolve derived defaults on `cfg` before training or resume checking.

    Resolving defaults up front ensures checkpoints always record the exact architecture and
    objective hyperparameters used during training.
    """
    validate_pretrain_config(cfg)
    if cfg.masking.name not in ("multiblock_2d", "multiview"):
        raise ValueError(
            f"pretrain_image.py supports masking.name in ('multiblock_2d', 'multiview'), "
            f"got {cfg.masking.name!r}."
        )

    if cfg.masking.name == "multiblock_2d":
        if cfg.objective.name == "dino":
            raise ValueError(
                "objective.name='dino' requires masking.name='multiview', got 'multiblock_2d'."
            )
        num_patches: int | None = None
        if cfg.encoder.name == "vit":
            cfg.encoder.extra.setdefault("use_cls_token", False)
            if cfg.encoder.img_size % cfg.encoder.patch_size != 0:
                raise ValueError(
                    f"encoder.img_size ({cfg.encoder.img_size}) must be divisible by "
                    f"encoder.patch_size ({cfg.encoder.patch_size})."
                )
            num_patches = (cfg.encoder.img_size // cfg.encoder.patch_size) ** 2
            if cfg.predictor.name == "masked":
                cfg.predictor.num_tokens = num_patches
        if cfg.system.compile:
            n_tok = num_patches if num_patches is not None else cfg.predictor.num_tokens
            default_mc, default_mb = default_fixed_mask_lens(
                n_tok,
                cfg.masking.num_targets,
                cfg.masking.target_scale,
                cfg.masking.min_keep,
            )
            cfg.masking.extra.setdefault("fixed_context_len", default_mc)
            cfg.masking.extra.setdefault("fixed_target_len", default_mb)
        cfg.predictor.embed_dim = cfg.encoder.embed_dim
        cfg.predictor.extra.setdefault("independent_targets", False)
    else:
        if cfg.objective.name == "ema":
            raise ValueError(
                "Multi-view mode (LeJEPA) uses anti-collapse regularizers ('sigreg', 'rdmreg', "
                "'vicreg') with NO EMA target encoder; got objective.name='ema'."
            )
        if cfg.encoder.name == "vit":
            cfg.encoder.extra.setdefault("use_cls_token", True)
        use_projector = bool(cfg.objective.extra.get("use_projector", True))
        if cfg.objective.name == "rdmreg" and not use_projector:
            raise ValueError(
                "objective.name='rdmreg' requires objective.extra.use_projector=true to produce "
                "non-negative embeddings via rep_relu."
            )
        if cfg.objective.name == "dino":
            if not use_projector:
                raise ValueError(
                    "objective.name='dino' requires objective.extra.use_projector=true."
                )
            total_views = cfg.masking.num_global_views + cfg.masking.num_local_views
            if cfg.masking.num_global_views < 1 or total_views < 2:
                raise ValueError(
                    "objective.name='dino' requires num_global_views >= 1 and at least 2 total "
                    f"views, got num_global_views={cfg.masking.num_global_views}, "
                    f"num_local_views={cfg.masking.num_local_views}."
                )
            cfg.objective.extra.setdefault("teacher_temp", 0.04)
            cfg.objective.extra.setdefault("student_temp", 0.1)
            cfg.objective.extra.setdefault("center_momentum", 0.9)
            cfg.objective.extra.setdefault("use_bn", False)
            cfg.objective.extra.setdefault("cosine_out", True)
        default_proj_dim = cfg.predictor.pred_dim or cfg.encoder.embed_dim
        proj_dim = int(cfg.objective.extra.get("proj_dim", default_proj_dim))
        proj_hidden = int(cfg.objective.extra.get("proj_hidden_dim", cfg.predictor.mlp_dim))
        cfg.objective.extra["use_projector"] = use_projector
        cfg.objective.extra["proj_dim"] = proj_dim
        cfg.objective.extra["proj_hidden_dim"] = proj_hidden

    return cfg


def make_datasets(cfg: TrainConfig) -> tuple[Dataset[Any], Dataset[Any] | None]:
    """Build training and optional held-out validation image datasets via `build_image_dataset`."""
    train_ds = build_image_dataset(cfg.data, img_size=cfg.encoder.img_size)
    if cfg.eval_every <= 0 or isinstance(train_ds, IterableDataset):
        return train_ds, None

    if cfg.data.source == "imagefolder" and cfg.data.path and cfg.data.split != "val":
        val_dir = Path(cfg.data.path) / "val"
        if val_dir.is_dir():
            val_ds = build_image_dataset(cfg.data, split="val", img_size=cfg.encoder.img_size)
            if len(val_ds) > 0:
                return train_ds, val_ds

    total = len(train_ds)
    if total >= cfg.data.batch_size + 2:
        val_count = min(max(2, int(total * 0.1)), total - cfg.data.batch_size)
        perm = torch.randperm(total, generator=torch.Generator().manual_seed(0)).tolist()
        val_indices = perm[:val_count]
        train_indices = perm[val_count:]
        return Subset(train_ds, train_indices), Subset(train_ds, val_indices)

    return train_ds, None


def extract_images(batch: Any) -> torch.Tensor:
    """Unpack `(images, labels)` or a raw image tensor into `(B, C, H, W)` layout."""
    images = batch[0] if isinstance(batch, (tuple, list)) else batch
    if not isinstance(images, torch.Tensor):
        raise TypeError(f"Expected image Tensor batch, got {type(images).__name__}")
    if images.ndim == 4 and images.shape[-1] in (1, 3) and images.shape[1] not in (1, 3):
        images = images.permute(0, 3, 1, 2).contiguous()
    return images


def _encode_view_batch(enc_run: nn.Module, pixels: torch.Tensor, use_cls: bool) -> torch.Tensor:
    if use_cls:
        return enc_run(pixels, return_tokens="cls")  # (M, D_enc)
    return enc_run(pixels, return_tokens="patches").mean(dim=1)  # (M, D_enc)


def encode_multiview(
    enc_run: nn.Module,
    proj_run: nn.Module,
    global_views: list[torch.Tensor],
    local_views: list[torch.Tensor],
    img_size: int,
    use_cls: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize, encode, and project multi-view batches into `(B, V, D_enc)` and `(B, V, D_proj)`.

    When all views share one spatial resolution (e.g. `local_size == global_size == img_size`),
    all views run in a single `(V * B, C, H, W)` forward pass. When views span multiple
    resolutions and `enc_run` wraps a `ViTEncoder` whose `patch_size` divides every view's
    `(H, W)`, views are grouped by spatial size for one batched `enc_run` call per distinct
    resolution, restored to their original view order, and projected together in one `proj_run`
    call. Non-ViT encoders fall back to resizing each view to `(img_size, img_size)`.

    Args:
        enc_run: Online or EMA encoder (possibly compiled or distributed-wrapped).
        proj_run: Projector module (or `nn.Identity()`).
        global_views: List of `Vg` float32 tensors of shape `(B, C, Hg, Wg)` in `[0, 1]`.
        local_views: List of `Vl` float32 tensors of shape `(B, C, Hl, Wl)` in `[0, 1]`.
        img_size: Fallback encoder input spatial size for non-ViT or non-divisible views.
        use_cls: Whether to read the CLS token (`"cls"`) or average patch tokens (`"patches"`).

    Returns:
        `(feats_views, z_views)` of shapes `(B, V, D_enc)` and `(B, V, D_proj)` where `V = Vg + Vl`
        and the first `Vg` entries correspond to global views.
    """
    all_views = [*global_views, *local_views]
    num_views = len(all_views)
    batch_size = all_views[0].size(0)

    raw_enc = unwrap_model(enc_run)
    if isinstance(raw_enc, EMAEncoder):
        raw_enc = unwrap_model(raw_enc.target)
    multires_vit = isinstance(raw_enc, ViTEncoder) and all(
        v.shape[-2] > 0
        and v.shape[-1] > 0
        and v.shape[-2] % raw_enc.patch_size == 0
        and v.shape[-1] % raw_enc.patch_size == 0
        for v in all_views
    )

    first_hw = all_views[0].shape[-2:]
    same_size = all(v.shape[-2:] == first_hw for v in all_views)

    if same_size and (first_hw == (img_size, img_size) or multires_vit):
        stacked = gpu_normalize_pixels(torch.cat(all_views, dim=0))  # (V * B, C, H, W)
        feats = _encode_view_batch(enc_run, stacked, use_cls)  # (V * B, D_enc)
    elif multires_vit:
        groups: dict[tuple[int, int], list[int]] = {}
        for idx, view in enumerate(all_views):
            groups.setdefault((view.shape[-2], view.shape[-1]), []).append(idx)

        ordered: dict[int, torch.Tensor] = {}
        for indices in groups.values():
            group_px = gpu_normalize_pixels(
                torch.cat([all_views[i] for i in indices], dim=0)
            )  # (G * B, C, H, W)
            group_out = _encode_view_batch(enc_run, group_px, use_cls).reshape(
                len(indices), batch_size, -1
            )  # (G, B, D_enc)
            for pos, view_idx in enumerate(indices):
                ordered[view_idx] = group_out[pos]
        feats = torch.cat([ordered[i] for i in range(num_views)], dim=0)  # (V * B, D_enc)
    else:
        stacked = torch.cat(
            [gpu_normalize_pixels(v, img_size=img_size) for v in all_views], dim=0
        )  # (V * B, C, img_size, img_size)
        feats = _encode_view_batch(enc_run, stacked, use_cls)  # (V * B, D_enc)

    z = proj_run(feats)  # (V * B, D_proj)
    feats_views = feats.reshape(num_views, batch_size, -1).transpose(0, 1)  # (B, V, D_enc)
    z_views = z.reshape(num_views, batch_size, -1).transpose(0, 1)  # (B, V, D_proj)
    return feats_views, z_views


def masked_forward_loss(
    pixels: torch.Tensor,
    enc_run: nn.Module,
    pred_run: nn.Module,
    ema: EMAEncoder | None,
    objective: nn.Module,
    masker: Any,
    mask_gen: torch.Generator,
    independent_targets: bool,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    reg_weight: float,
    gather_reg: bool = False,
    compute_residuals: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """Run one masked-prediction forward step (I-JEPA) and return losses and diagnostic tensors.

    Derives target gathering, stop-gradient, and predictor execution from one `PredictionRelation`.

    Returns:
        `(loss, pred_loss, reg_loss, cos_sim, diag_emb, extra_stats)` where `diag_emb` has shape
        `(B, D)` for `latent_diagnostics`.
    """
    ctx_idx, raw_targets = masker(
        pixels.size(0), generator=mask_gen, device=device, return_blocks=independent_targets
    )
    ctx_reads_tgt = bool(getattr(unwrap_model(pred_run), "context_reads_target", True))
    rel = PredictionRelation(
        name="targets",
        source="context",
        target="teacher" if ema is not None else "online",
        source_indices=ctx_idx,
        target_indices=torch.stack(raw_targets, dim=1) if independent_targets else raw_targets,
        visibility="isolated" if independent_targets else "full",
        context_reads_target=ctx_reads_tgt if independent_targets else True,
        stop_gradient_target=ema is not None,
    )
    assert rel.source_indices is not None and rel.target_indices is not None

    extra_stats: dict[str, float] = {}
    with autocast_context(device, amp_dtype, enabled=use_amp):
        with torch.no_grad() if rel.stop_gradient_target else nullcontext():
            h = (ema if ema is not None else enc_run)(pixels, return_tokens="patches")
        tgt_tokens = gather_tokens(F.layer_norm(h.float(), (h.size(-1),)), rel.target_indices)
        tgt = resolve_target(tgt_tokens, stop_gradient=rel.stop_gradient_target)
        ctx = enc_run(pixels, mask_indices=rel.source_indices, return_tokens="patches")
        pred = pred_run(
            ctx, rel.source_indices, rel.target_indices,
            independent_targets=rel.visibility == "isolated",
            context_reads_target=rel.context_reads_target,
        )
        pred_loss = F.smooth_l1_loss(pred.float(), tgt)
        if ema is None:
            reg_emb = all_gather_with_grad(h.mean(dim=1)) if gather_reg else h.mean(dim=1)
            reg_loss, extra_stats = call_regularizer(objective, reg_emb)
            loss = pred_loss + reg_weight * reg_loss
        else:
            reg_loss = torch.zeros((), device=device, dtype=torch.float32)
            loss = pred_loss
    diag_emb = h.detach().float().mean(dim=1)  # (B, D)

    if compute_residuals:
        res = prediction_residuals(pred, tgt, group_dim=1)
        extra_stats["nmse"] = float(res["nmse_mean"].item())
        extra_stats["r2"] = float(res["r2_mean"].item())

    cos_sim = F.cosine_similarity(pred.detach().float(), tgt.detach().float(), dim=-1).mean()
    return loss, pred_loss, reg_loss, cos_sim, diag_emb, extra_stats


def multiview_forward_loss(
    raw_images: torch.Tensor,
    enc_run: nn.Module,
    proj_run: nn.Module,
    objective: nn.Module,
    masker: Any,
    mask_gen: torch.Generator,
    img_size: int,
    use_cls: bool,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    reg_weight: float,
    gather_reg: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """Run one multi-view forward step (LeJEPA / RDMReg / VICReg) with NO EMA and NO stop-grad.

    Returns:
        `(loss, pred_loss, reg_loss, cos_sim, diag_emb, extra_stats)` where `diag_emb` has shape
        `(B, D_enc)` (first global view encoder features) for `latent_diagnostics`.
    """
    global_views, local_views = masker(raw_images, generator=mask_gen)
    num_global = len(global_views)

    with autocast_context(device, amp_dtype, enabled=use_amp):
        feats_views, z_views = encode_multiview(
            enc_run, proj_run, global_views, local_views, img_size=img_size, use_cls=use_cls
        )

    z_views_fp32 = z_views.float()  # (B, V, D_proj)
    pred_loss, z_global_mean = multiview_prediction_loss(z_views_fp32, num_global)

    reg_emb = all_gather_with_grad(z_views).float() if gather_reg else z_views_fp32
    reg_loss, extra_stats = reduce_stat_axes(
        reg_emb, (0,), lambda grouped: call_regularizer(objective, grouped)
    )
    loss = pred_loss + reg_weight * reg_loss

    cos_sim = F.cosine_similarity(
        z_views_fp32.detach(),
        z_global_mean.detach().expand_as(z_views_fp32),
        dim=-1,
    ).mean()
    diag_emb = feats_views[:, 0].detach().float()  # (B, D_enc)
    return loss, pred_loss, reg_loss, cos_sim, diag_emb, extra_stats


def dino_forward_loss(
    raw_images: torch.Tensor,
    enc_run: nn.Module,
    proj_run: nn.Module,
    ema: EMAEncoder,
    ema_projector: EMAEncoder,
    objective: nn.Module,
    masker: Any,
    mask_gen: torch.Generator,
    img_size: int,
    use_cls: bool,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    *,
    update_center: bool = True,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    dict[str, torch.Tensor],
]:
    """Run one DINO multi-view self-distillation forward step via `PredictionRelation`.

    Uses `encode_once_and_gather` to encode all student views (`V_g + V_l`) once with autograd and
    only the `V_g` global teacher views once under `torch.no_grad()` (derived from
    `rel.stop_gradient_target=True`).

    Returns:
        `(loss, pred_loss, reg_loss, cos_sim, diag_emb, extra_stats)` where `diag_emb` has shape
        `(B, D_enc)` (student first global view encoder features) for `latent_diagnostics`.
    """
    global_views, local_views = masker(raw_images, generator=mask_gen)
    rel = PredictionRelation(
        name="cross_view_dino",
        source="student_views",
        target="teacher_global_views",
        visibility="isolated",
        stop_gradient_target=True,
        stat_axes=(0, 1),
    )
    student_feats_holder: list[torch.Tensor] = []

    def _encode_student(views: tuple[list[torch.Tensor], list[torch.Tensor]]) -> torch.Tensor:
        g_views, l_views = views
        feats_views, z_views = encode_multiview(
            enc_run, proj_run, g_views, l_views, img_size=img_size, use_cls=use_cls
        )
        student_feats_holder.append(feats_views.detach())
        return z_views

    def _encode_teacher(g_views: list[torch.Tensor]) -> torch.Tensor:
        _, z_views = encode_multiview(
            ema, ema_projector, g_views, [], img_size=img_size, use_cls=use_cls
        )
        return z_views

    with autocast_context(device, amp_dtype, enabled=use_amp):
        encoded = encode_once_and_gather(
            node_encoders={
                rel.source: _encode_student,
                rel.target: _encode_teacher,
            },
            node_inputs={
                rel.source: (global_views, local_views),
                rel.target: global_views,
            },
            relations=(rel,),
        )

    student_z, teacher_z = encoded[rel.name]
    assert rel.stat_axes is not None
    loss, extra_stats = objective(
        student_z, teacher_z, update_center=update_center, stat_axes=rel.stat_axes
    )
    pred_loss = loss
    reg_loss = torch.zeros((), device=device, dtype=torch.float32)

    student_z_fp32 = student_z.detach().float()
    teacher_mean = teacher_z.detach().float().mean(dim=1, keepdim=True)
    cos_sim = F.cosine_similarity(
        student_z_fp32, teacher_mean.expand_as(student_z_fp32), dim=-1
    ).mean()
    diag_emb = student_feats_holder[0][:, 0].float()  # (B, D_enc)
    return loss, pred_loss, reg_loss, cos_sim, diag_emb, extra_stats


@torch.no_grad()
def validate(
    cfg: TrainConfig,
    val_loader: DataLoader[Any],
    encoder: nn.Module,
    predictor: nn.Module | None,
    projector: nn.Module | None,
    ema: EMAEncoder | None,
    objective: nn.Module,
    masker: Any,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    ema_projector: EMAEncoder | None = None,
) -> dict[str, float]:
    """Evaluate held-out validation loss and representation health without altering training RNG."""
    # Preserve RNG states so validation calls (including SIGReg/RDMReg random projections) never
    # alter the training RNG stream or exact-resume reproducibility.
    cpu_rng_state = torch.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(0)
    val_mask_gen = torch.Generator().manual_seed(0)

    is_masked = cfg.masking.name == "multiblock_2d"
    is_dino = (not is_masked) and (cfg.objective.name == "dino")
    independent_targets = bool(cfg.predictor.extra.get("independent_targets", False))
    use_cls = bool(getattr(encoder, "use_cls_token", True))

    modules_to_eval = [
        m for m in (encoder, predictor, projector, ema, ema_projector) if m is not None
    ]
    total_samples = 0
    sum_loss = 0.0
    sum_pred = 0.0
    sum_reg = 0.0
    sum_cos = 0.0
    sum_nmse = 0.0
    sum_r2 = 0.0
    residual_samples = 0
    fallback_nmse: float | None = None
    fallback_r2: float | None = None
    diag_batches: list[torch.Tensor] = []

    try:
        with ExitStack() as stack:
            for mod in modules_to_eval:
                stack.enter_context(eval_mode(mod))
            for batch_idx, batch in enumerate(val_loader):
                if batch_idx >= MAX_VAL_BATCHES:
                    break
                images = extract_images(batch).to(device, non_blocking=device.type == "cuda")
                bsz = images.size(0)
                if is_masked:
                    assert predictor is not None
                    px = gpu_normalize_pixels(images, img_size=cfg.encoder.img_size)
                    loss, pred_loss, reg_loss, cos_sim, diag_emb, batch_extra = (
                        masked_forward_loss(
                            pixels=px,
                            enc_run=encoder,
                            pred_run=predictor,
                            ema=ema,
                            objective=objective,
                            masker=masker,
                            mask_gen=val_mask_gen,
                            independent_targets=independent_targets,
                            device=device,
                            amp_dtype=amp_dtype,
                            use_amp=use_amp,
                            reg_weight=cfg.objective.weight,
                            compute_residuals=True,
                        )
                    )
                    if bsz >= 2:
                        sum_nmse += batch_extra["nmse"] * bsz
                        sum_r2 += batch_extra["r2"] * bsz
                        residual_samples += bsz
                    elif fallback_nmse is None:
                        fallback_nmse = batch_extra["nmse"]
                        fallback_r2 = batch_extra["r2"]
                elif is_dino:
                    assert projector is not None and ema is not None and ema_projector is not None
                    loss, pred_loss, reg_loss, cos_sim, diag_emb, _ = dino_forward_loss(
                        raw_images=images,
                        enc_run=encoder,
                        proj_run=projector,
                        ema=ema,
                        ema_projector=ema_projector,
                        objective=objective,
                        masker=masker,
                        mask_gen=val_mask_gen,
                        img_size=cfg.encoder.img_size,
                        use_cls=use_cls,
                        device=device,
                        amp_dtype=amp_dtype,
                        use_amp=use_amp,
                        update_center=False,
                    )
                else:
                    assert projector is not None
                    loss, pred_loss, reg_loss, cos_sim, diag_emb, _ = multiview_forward_loss(
                        raw_images=images,
                        enc_run=encoder,
                        proj_run=projector,
                        objective=objective,
                        masker=masker,
                        mask_gen=val_mask_gen,
                        img_size=cfg.encoder.img_size,
                        use_cls=use_cls,
                        device=device,
                        amp_dtype=amp_dtype,
                        use_amp=use_amp,
                        reg_weight=cfg.objective.weight,
                    )
                total_samples += bsz
                sum_loss += float(loss.item()) * bsz
                sum_pred += float(pred_loss.item()) * bsz
                sum_reg += float(reg_loss.item()) * bsz
                sum_cos += float(cos_sim.item()) * bsz
                diag_batches.append(diag_emb.cpu())
    finally:
        torch.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state(cuda_rng_state, device)

    if total_samples == 0:
        return {}
    all_diag = torch.cat(diag_batches, dim=0)
    report = diagnose_training_step(all_diag)
    metrics: dict[str, float] = {
        "val_loss": sum_loss / total_samples,
        "val_pred_loss": sum_pred / total_samples,
        "val_reg_loss": sum_reg / total_samples,
        "val_cos_sim": sum_cos / total_samples,
        "val_eff_rank": report.effective_rank,
        "val_emb_std": report.emb_std,
        "val_isotropy": report.isotropy,
        "val_top1_energy": report.top1_energy,
    }
    if is_masked:
        if residual_samples > 0:
            metrics["val_nmse"] = sum_nmse / residual_samples
            metrics["val_r2"] = sum_r2 / residual_samples
        elif fallback_nmse is not None and fallback_r2 is not None:
            metrics["val_nmse"] = fallback_nmse
            metrics["val_r2"] = fallback_r2
    return metrics


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point for unified Image JEPA pretraining."""
    cfg = resolve_config(parse_config_cli(TrainConfig, argv))

    if cfg.encoder.modules:
        import_encoder_modules(cfg.encoder.modules)

    rank, world_size, dist_device = init_distributed()
    distributed = world_size > 1
    is_main = rank == 0

    try:
        torch.manual_seed(cfg.system.seed)
        enable_fast_math()
        device = dist_device if distributed else pick_device(cfg.system.device)
        use_amp, amp_dtype, use_scaler = resolve_amp(cfg.system.amp, device)
        strategy = str(cfg.encoder.extra.get("dist_strategy", "ddp")).lower()
        grad_checkpointing = bool(cfg.encoder.extra.get("grad_checkpointing", False))

        if distributed and cfg.data.batch_size % world_size != 0:
            raise SystemExit(
                f"data.batch_size ({cfg.data.batch_size}) must be divisible by "
                f"world_size ({world_size})."
            )
        rank_batch = cfg.data.batch_size // world_size if distributed else cfg.data.batch_size

        train_ds, val_ds = make_datasets(cfg)
        is_iterable = isinstance(train_ds, IterableDataset)
        shuffle_rng = torch.Generator()
        dist_sampler: DistributedSampler[Any] | None = None
        pin_memory = device.type == "cuda"
        if is_iterable:
            train_loader: DataLoader[Any] = DataLoader(
                train_ds,
                batch_size=rank_batch,
                drop_last=True,
                num_workers=cfg.data.num_workers,
                pin_memory=pin_memory,
            )
            steps_per_epoch = int(cfg.objective.extra.get("steps_per_epoch", 1000))
        elif distributed:
            dist_sampler = DistributedSampler(
                train_ds,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                drop_last=True,
            )
            train_loader = DataLoader(
                train_ds,
                batch_size=rank_batch,
                sampler=dist_sampler,
                drop_last=True,
                num_workers=cfg.data.num_workers,
                pin_memory=pin_memory,
            )
            steps_per_epoch = len(train_loader)
        else:
            train_loader = DataLoader(
                train_ds,
                batch_size=rank_batch,
                sampler=RandomSampler(train_ds, generator=shuffle_rng),
                drop_last=True,
                num_workers=cfg.data.num_workers,
                pin_memory=pin_memory,
                generator=torch.Generator(),
            )
            steps_per_epoch = len(train_loader)
        if not is_iterable and steps_per_epoch == 0:
            raise SystemExit(
                f"data.batch_size={cfg.data.batch_size} is larger than the training dataset "
                f"({len(train_ds)} samples)."
            )

        val_loader: DataLoader[Any] | None = None
        if val_ds is not None:
            val_loader = DataLoader(
                val_ds,
                batch_size=min(rank_batch, len(val_ds)),
                shuffle=False,
                drop_last=False,
                num_workers=cfg.data.num_workers,
                pin_memory=pin_memory,
            )

        # Build orthogonal components from registries.
        raw_encoder = build_encoder(cfg.encoder).to(device)
        is_masked = cfg.masking.name == "multiblock_2d"
        is_dino = (not is_masked) and (cfg.objective.name == "dino")
        use_cls = bool(getattr(raw_encoder, "use_cls_token", True))
        ema_projector: EMAEncoder | None = None
        if is_masked:
            grid_size = getattr(
                raw_encoder, "grid_size", cfg.encoder.img_size // cfg.encoder.patch_size
            )
            masker = build_masker(cfg.masking, grid_size=grid_size)
            raw_predictor: nn.Module | None = build_predictor(cfg.predictor).to(device)
            objective = build_objective(cfg.objective, online_encoder=raw_encoder).to(device)
            ema: EMAEncoder | None = objective if isinstance(objective, EMAEncoder) else None
            raw_projector: nn.Module | None = None
        else:
            masker = build_masker(cfg.masking, global_size=cfg.encoder.img_size)
            raw_predictor = None
            use_projector = bool(cfg.objective.extra.get("use_projector", True))
            if use_projector:
                proj_dim = int(cfg.objective.extra["proj_dim"])
                proj_hidden = int(cfg.objective.extra["proj_hidden_dim"])
                raw_projector = MLPProjector(
                    raw_encoder.embed_dim,
                    proj_dim,
                    hidden_dim=proj_hidden,
                    relu_out=(cfg.objective.name == "rdmreg"),
                    use_bn=bool(cfg.objective.extra.get("use_bn", not is_dino)),
                    cosine_out=bool(cfg.objective.extra.get("cosine_out", is_dino)),
                ).to(device)
            else:
                raw_projector = nn.Identity().to(device)
            if is_dino:
                ema = EMAEncoder(raw_encoder).to(device)
                ema_projector = EMAEncoder(raw_projector).to(device)
                objective = build_objective(
                    {
                        **cfg.objective.extra,
                        "objective": cfg.objective.name,
                        "out_dim": int(cfg.objective.extra["proj_dim"]),
                    }
                ).to(device)
            else:
                ema = None
                objective = build_objective(cfg.objective).to(device)

        total_steps = cfg.epochs * steps_per_epoch
        mask_gen = torch.Generator().manual_seed(cfg.system.seed + 1)

        data_fp = dataset_fingerprint(
            cfg.data.path or None,
            source=cfg.data.source,
            split=cfg.data.split,
            num_samples=None if is_iterable else len(train_ds),
        )
        start_epoch = 1
        global_step = 0
        wsd_cooldown_start_step: int | None = None
        is_wsd_cooldown = bool(cfg.objective.extra.get("wsd_cooldown", False))
        resume_ckpt: dict[str, Any] | None = None
        if cfg.resume is not None:
            resume_ckpt = torch.load(cfg.resume, map_location=device)
            start_epoch, global_step, wsd_cooldown_start_step = validate_pretrain_resume(
                resume_ckpt,
                cfg,
                CHECKPOINT_FORMAT,
                RESUME_FREE_KEYS,
                is_wsd_cooldown=is_wsd_cooldown,
                dataset_fingerprint=data_fp,
            )
            raw_encoder.load_state_dict(resume_ckpt["encoder"])
            if raw_predictor is not None and "predictor" in resume_ckpt:
                raw_predictor.load_state_dict(resume_ckpt["predictor"])
            if raw_projector is not None and "projector" in resume_ckpt:
                raw_projector.load_state_dict(resume_ckpt["projector"])
            if ema is not None and "target" in resume_ckpt:
                ema.target.load_state_dict(resume_ckpt["target"])
            if ema_projector is not None and "target_projector" in resume_ckpt:
                ema_projector.target.load_state_dict(resume_ckpt["target_projector"])
            if is_dino and "objective" in resume_ckpt:
                objective.load_state_dict(resume_ckpt["objective"])

        mp_dtype = amp_dtype if use_amp else None
        use_fp8 = cfg.system.amp == "fp8"
        encoder = wrap_distributed(
            raw_encoder,
            device=device,
            distributed=distributed,
            strategy=strategy,
            mp_dtype=mp_dtype,
            grad_checkpointing=grad_checkpointing,
            static_graph=True,
            fp8=use_fp8,
            fp8_recipe=cfg.system.fp8_recipe,
        )
        predictor = (
            wrap_distributed(
                raw_predictor,
                device=device,
                distributed=distributed,
                strategy=strategy,
                mp_dtype=mp_dtype,
                grad_checkpointing=grad_checkpointing,
                fp8=use_fp8,
                fp8_recipe=cfg.system.fp8_recipe,
            )
            if raw_predictor is not None
            else None
        )
        projector: nn.Module | None = None
        if raw_projector is not None:
            if (
                distributed
                and strategy == "ddp"
                and any(
                    isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
                    for m in raw_projector.modules()
                )
            ):
                raw_projector = nn.SyncBatchNorm.convert_sync_batchnorm(raw_projector)
            has_proj_params = any(p.requires_grad for p in raw_projector.parameters())
            projector = wrap_distributed(
                raw_projector,
                device=device,
                distributed=distributed and has_proj_params,
                strategy=strategy,
                mp_dtype=mp_dtype,
                grad_checkpointing=False,
                static_graph=True,
            )

        trainable_modules: list[nn.Module] = [encoder]
        if predictor is not None:
            trainable_modules.append(predictor)
        if projector is not None:
            trainable_modules.append(projector)
        optimizer = build_optimizer(trainable_modules, cfg.optim, device=device)
        trainable_params = [p for group in optimizer.param_groups for p in group["params"]]
        scaler = make_grad_scaler(use_scaler)

        if resume_ckpt is not None:
            load_optimizer_state_dict(optimizer, resume_ckpt["optimizer"])
            if scaler is not None and "scaler" in resume_ckpt:
                scaler.load_state_dict(resume_ckpt["scaler"])

        lr_schedule = make_lr_schedule(
            cfg.optim,
            total_steps,
            steps_per_epoch,
            cooldown_start_step=wsd_cooldown_start_step,
            decay_frac=float(cfg.objective.extra.get("wsd_decay_frac", 0.2)),
            decay_type=str(cfg.objective.extra.get("wsd_decay_type", "cosine")),
        )

        save_dir = Path(cfg.save_dir) if cfg.save_dir else None
        if save_dir is not None and is_main:
            save_dir.mkdir(parents=True, exist_ok=True)
            prepare_save_dir(save_dir, cfg.resume, global_step)
            save_config(cfg, save_dir / "config.json")

        # Compile AFTER resume and distributed wrapping so checkpoints stay clean.
        compile_mode = "default" if cfg.system.compile else "none"
        enc_run = maybe_compile(encoder, compile_mode)
        pred_run = maybe_compile(predictor, compile_mode) if predictor is not None else None
        proj_run = maybe_compile(projector, compile_mode) if projector is not None else None

        provenance: dict[str, object] = {
            **run_metadata(device),
            "data_source": cfg.data.source,
            "data_path": cfg.data.path,
            "world_size": world_size,
            "dataset_fingerprint": data_fp,
        }

        independent_targets = bool(cfg.predictor.extra.get("independent_targets", False))

        for epoch in range(start_epoch, cfg.epochs + 1):
            epoch_seed = seed_epoch(cfg.system.seed, epoch, shuffle_rng)
            if dist_sampler is not None:
                dist_sampler.set_epoch(epoch_seed)
            mask_gen.manual_seed(epoch_seed + 1 + rank)

            encoder.train()
            if predictor is not None:
                predictor.train()
            if projector is not None:
                projector.train()
            if is_dino:
                objective.train()

            step_in_epoch = 0
            t_window = time.perf_counter()
            imgs_window = 0

            for batch in train_loader:
                if is_iterable and step_in_epoch >= steps_per_epoch:
                    break
                images = extract_images(batch).to(device, non_blocking=pin_memory)

                lr = lr_schedule(global_step)
                wd = compute_wd(global_step, total_steps, cfg.optim)
                apply_lr_wd(optimizer, lr, wd)

                should_log = is_main and (
                    (cfg.log_every > 0 and (global_step + 1) % cfg.log_every == 0)
                    or step_in_epoch + 1 == steps_per_epoch
                )
                profiler = StepProfiler(device) if should_log and cfg.log_diagnostics else None
                with profiler.stage("forward") if profiler else nullcontext():
                    momentum: float | None = None
                    if is_masked:
                        assert pred_run is not None
                        px = gpu_normalize_pixels(images, img_size=cfg.encoder.img_size)
                        loss, pred_loss, reg_loss, cos_sim, diag_emb, extra_stats = (
                            masked_forward_loss(
                                pixels=px,
                                enc_run=enc_run,
                                pred_run=pred_run,
                                ema=ema,
                                objective=objective,
                                masker=masker,
                                mask_gen=mask_gen,
                                independent_targets=independent_targets,
                                device=device,
                                amp_dtype=amp_dtype,
                                use_amp=use_amp,
                                reg_weight=cfg.objective.weight,
                                gather_reg=distributed,
                            )
                        )
                    elif is_dino:
                        assert proj_run is not None and ema is not None and ema_projector is not None
                        loss, pred_loss, reg_loss, cos_sim, diag_emb, extra_stats = dino_forward_loss(
                            raw_images=images,
                            enc_run=enc_run,
                            proj_run=proj_run,
                            ema=ema,
                            ema_projector=ema_projector,
                            objective=objective,
                            masker=masker,
                            mask_gen=mask_gen,
                            img_size=cfg.encoder.img_size,
                            use_cls=use_cls,
                            device=device,
                            amp_dtype=amp_dtype,
                            use_amp=use_amp,
                            update_center=True,
                        )
                    else:
                        assert proj_run is not None
                        loss, pred_loss, reg_loss, cos_sim, diag_emb, extra_stats = (
                            multiview_forward_loss(
                                raw_images=images,
                                enc_run=enc_run,
                                proj_run=proj_run,
                                objective=objective,
                                masker=masker,
                                mask_gen=mask_gen,
                                img_size=cfg.encoder.img_size,
                                use_cls=use_cls,
                                device=device,
                                amp_dtype=amp_dtype,
                                use_amp=use_amp,
                                reg_weight=cfg.objective.weight,
                                gather_reg=distributed,
                            )
                        )

                with profiler.stage("backward_update") if profiler else nullcontext():
                    optimizer.zero_grad(set_to_none=True)
                    max_norm = cfg.optim.grad_clip if cfg.optim.grad_clip > 0 else float("inf")
                    if scaler is not None and scaler.is_enabled():
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        norm_t = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm)
                        grad_norm = float(
                            (norm_t.full_tensor() if hasattr(norm_t, "full_tensor") else norm_t).item()
                        )
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        norm_t = torch.nn.utils.clip_grad_norm_(trainable_params, max_norm)
                        grad_norm = float(
                            (norm_t.full_tensor() if hasattr(norm_t, "full_tensor") else norm_t).item()
                        )
                        optimizer.step()

                    if ema is not None:
                        momentum = linear_ema_momentum(
                            global_step,
                            total_steps,
                            start=cfg.objective.ema_start,
                            end=cfg.objective.ema_end,
                        )
                        update_ema(ema, encoder, momentum)
                        if ema_projector is not None and projector is not None:
                            update_ema(ema_projector, projector, momentum)

                global_step += 1
                step_in_epoch += 1
                imgs_window += images.size(0) * world_size

                if should_log:
                    synchronize(device)
                    elapsed = max(time.perf_counter() - t_window, 1e-6)
                    img_per_s = imgs_window / elapsed
                    logged_extra = {
                        k: float(v.detach().item()) if isinstance(v, torch.Tensor) else float(v)
                        for k, v in extra_stats.items()
                    }
                    record: dict[str, object] = {
                        "epoch": epoch,
                        "step": global_step,
                        "loss": float(loss.item()),
                        "pred_loss": float(pred_loss.item()),
                        "reg_loss": float(reg_loss.item()),
                        "cos_sim": float(cos_sim.item()),
                        "grad_norm": grad_norm,
                        **training_log_metrics(diag_emb, profiler),
                        "lr": lr,
                        "wd": wd,
                        "img_per_s": round(img_per_s, 1),
                        **logged_extra,
                    }
                    if momentum is not None:
                        record["momentum"] = momentum
                    extra_msg = (
                        f"momentum={momentum:.5f}"
                        if momentum is not None
                        else f"reg={record['reg_loss']:.4f}"
                    )
                    print(
                        f"epoch {epoch:02d}/{cfg.epochs} step {global_step:05d} | "
                        f"loss={record['loss']:.4f} pred={record['pred_loss']:.4f} {extra_msg} "
                        f"cos={record['cos_sim']:.3f} grad={grad_norm:.2f} "
                        f"eff_rank={record['eff_rank']:.2f} std={record['emb_std']:.3f} "
                        f"lr={lr:.2e} {img_per_s:.1f} img/s"
                    )
                    if save_dir is not None:
                        append_jsonl(save_dir / "metrics.jsonl", record)
                    t_window = time.perf_counter()
                    imgs_window = 0

            if val_loader is not None and cfg.eval_every > 0 and epoch % cfg.eval_every == 0:
                use_fsdp2 = distributed and strategy == "fsdp2"
                if use_fsdp2 or is_main:
                    val_enc = encoder if use_fsdp2 else unwrap_model(encoder)
                    val_pred = (
                        None
                        if predictor is None
                        else (predictor if use_fsdp2 else unwrap_model(predictor))
                    )
                    val_proj = (
                        None
                        if projector is None
                        else (projector if use_fsdp2 else unwrap_model(projector))
                    )
                    val_metrics = validate(
                        cfg=cfg,
                        val_loader=val_loader,
                        encoder=val_enc,
                        predictor=val_pred,
                        projector=val_proj,
                        ema=ema,
                        objective=objective,
                        masker=masker,
                        device=device,
                        amp_dtype=amp_dtype,
                        use_amp=use_amp,
                        ema_projector=ema_projector,
                    )
                    if val_metrics and is_main:
                        res_msg = (
                            f" val_nmse={val_metrics['val_nmse']:.3f}"
                            f" val_r2={val_metrics['val_r2']:.3f}"
                            if "val_nmse" in val_metrics
                            else ""
                        )
                        print(
                            f"epoch {epoch:02d}/{cfg.epochs} val | "
                            f"val_loss={val_metrics['val_loss']:.4f} "
                            f"val_pred={val_metrics['val_pred_loss']:.4f} "
                            f"val_cos={val_metrics['val_cos_sim']:.3f}{res_msg} "
                            f"val_eff_rank={val_metrics['val_eff_rank']:.2f} "
                            f"val_std={val_metrics['val_emb_std']:.3f}"
                        )
                        if save_dir is not None:
                            append_jsonl(
                                save_dir / "metrics.jsonl",
                                {"epoch": epoch, "step": global_step, **val_metrics},
                            )

            if save_dir is not None:
                enc_state = full_state_dict(encoder)
                pred_state = full_state_dict(predictor) if predictor is not None else None
                proj_state = full_state_dict(projector) if projector is not None else None
                opt_state = full_optimizer_state_dict(optimizer)
                if is_main:
                    payload: dict[str, object] = {
                        "format": CHECKPOINT_FORMAT,
                        "config": to_dict(cfg),
                        "encoder": enc_state,
                        "optimizer": opt_state,
                        "epoch": epoch,
                        "global_step": global_step,
                        "provenance": provenance,
                    }
                    if pred_state is not None:
                        payload["predictor"] = pred_state
                    if proj_state is not None:
                        payload["projector"] = proj_state
                    if ema is not None:
                        payload["target"] = ema.target.state_dict()
                    if ema_projector is not None:
                        payload["target_projector"] = ema_projector.target.state_dict()
                    if is_dino:
                        payload["objective"] = objective.state_dict()
                    if scaler is not None and scaler.is_enabled():
                        payload["scaler"] = scaler.state_dict()
                    if wsd_cooldown_start_step is not None:
                        payload["wsd_cooldown_start_step"] = wsd_cooldown_start_step
                    torch.save(payload, save_dir / f"epoch_{epoch:02d}.pt")
                    prune_checkpoints(save_dir, keep_last=cfg.keep_last)

        if save_dir is not None:
            export_mod = ema.target if ema is not None else encoder
            export_pretrained_bundle(
                export_mod,
                save_dir,
                cfg.encoder,
                kind="encoder",
                metadata={
                    "recipe": "pretrain_image",
                    "objective": cfg.objective.name,
                    "epoch": cfg.epochs,
                    "global_step": global_step,
                },
                rank=rank,
            )
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
