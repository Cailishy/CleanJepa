"""Unified Video JEPA pretraining recipe (V-JEPA 3D masking, EMA / SIGReg / RDMReg, Muon + WSD).

Composes orthogonal CleanJepa primitives from registries (`build_encoder`, `build_predictor`,
`build_masker`, `build_objective`, `build_video_dataset`, `build_optimizer`, `build_lr_schedule`)
using typed `TrainConfig` YAML presets and dotted CLI overrides (`parse_config_cli`) around a
flat, explicit PyTorch training loop:

  1. **V-JEPA 3D masked prediction + EMA** (`masking.name=multiblock_3d`, `objective.name=ema`):
     V-JEPA (Bardes et al., 2024) and V-JEPA 2 (Assran et al., 2025). Encodes visible 3D tubelets
     with `VideoViTEncoder`, predicts masked 3D tubelet embeddings via `MaskedPredictor`, regresses
     against layer-normalized `EMAEncoder` targets with L1 loss, and updates the target encoder
     with a linear momentum schedule alongside AdamW or Muon and Cosine / WSD schedules.

  2. **V-JEPA 3D masked prediction + Anti-Collapse** (`masking.name=multiblock_3d`,
     `objective.name=sigreg|rdmreg|vicreg|visreg|svreg`):
     Trains without an EMA teacher by pairing masked 3D tubelet prediction with `SIGReg` (LeJEPA,
     Balestriero & LeCun, 2025), `RDMReg` (Rectified LpJEPA, via non-negative `MLPProjector`), or
     `VICReg` (Bardes et al., 2022) applied to projected clip representations.

  3. **Two-stage WSD cooldown** (`optim.schedule=wsd`):
     Train Stage 1 on a constant plateau (`--set objective.extra.wsd_decay_frac=0.0`), then resume
     into Stage 2 (`--resume <ckpt> --epochs <total> --set objective.extra.wsd_cooldown=true`)
     to decay smoothly from `optim.lr` to `optim.min_lr` over the remaining epochs.

Differences from the official code (`facebookresearch/jepa` / `facebookresearch/vjepa2`):
  - `configs/vjepa_vit_l.yaml` and `configs/vjepa_vit_s_wsd.yaml` sample one `MultiBlock3DMasker`
    mask group per step; setting `masking.extra.groups` enables multi-group masking (one full
    teacher pass, per-group context/predictor with `mask_group=g`, equal-weighted per-group L1).
  - Supports 3D sin-cos position embeddings (`pos_embed_type=sincos`, optional `uniform_power`)
    and `norm_eps=1e-6`.
  - Compile-safe static mask lengths (`fixed_context_len`, `fixed_target_len`) auto-populate only
    for legacy single-group masking.
  - Linear LR warmup starts from `lr / warmup_steps`, grad clipping uses one global norm, and
    runs single-device or `torchrun` DDP/FSDP2 without SLURM plumbing.

Examples:
  # V-JEPA ViT-S/16 with Muon + WSD on a local video folder
  python recipes/pretrain_video.py --config configs/vjepa_vit_s_wsd.yaml --data.path /path/to/videos

  # Stage 2 WSD cooldown resume from a Stage 1 plateau checkpoint
  python recipes/pretrain_video.py --config configs/vjepa_vit_s_wsd.yaml \\
      --data.path /path/to/videos --resume runs/vjepa_stage1/epoch_80.pt --epochs 100 \\
      --set objective.extra.wsd_cooldown=true --save_dir runs/vjepa_cooldown

  # Fast CPU smoke run on built-in synthetic moving-shape videos
  python recipes/pretrain_video.py --config configs/vjepa_vit_s_wsd.yaml \\
      --data.source synthetic --data.batch_size 4 --data.num_workers 0 \\
      --encoder.num_frames 4 --encoder.tubelet_size 2 --encoder.img_size 32 \\
      --encoder.patch_size 8 --encoder.embed_dim 32 --encoder.depth 1 --encoder.heads 4 \\
      --predictor.pred_dim 16 --predictor.depth 1 --predictor.heads 4 \\
      --masking.num_targets 4 --masking.min_keep 2 --system.amp none --epochs 2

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
    all_gather_with_grad,
    analyze_reuse,
    build_encoder,
    build_objective,
    build_predictor,
    cleanup_distributed,
    diagnose_training_step,
    enable_fast_math,
    eval_mode,
    gather_tokens,
    gpu_normalize_pixels,
    import_encoder_modules,
    init_distributed,
    maybe_compile,
    pick_device,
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
from cleanjepa.data import build_video_dataset, gpu_video_random_resized_crop, split_episodes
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

CHECKPOINT_FORMAT = "cleanjepa.pretrain_video/v1"
RESUME_FREE_KEYS = PRETRAIN_RESUME_FREE_KEYS
MAX_VAL_BATCHES = 20


def default_fixed_mask_lens_3d(
    num_tokens: int,
    num_targets: int,
    target_scale: tuple[float, float] = (0.15, 0.2),
    min_keep: int = 10,
) -> tuple[int, int]:
    """Choose compile-safe 3D `(fixed_context_len, fixed_target_len)` with `Mc + Mt <= N`.

    In `MultiBlock3DMasker`, `fixed_target_len` is the total union target token count `Mt`.
    Using conservative fractions of the expected visible and masked token counts keeps tensor
    shapes constant across steps so `torch.compile` runs with zero recompilations.
    """
    k = max(1, num_targets)
    p_mask = 1.0 - (1.0 - float(target_scale[0])) ** k
    raw_mc = int(round(num_tokens * (1.0 - p_mask) * 0.55))
    keep_floor = min(max(1, min_keep), max(1, num_tokens // 2))
    fixed_context_len = max(1, min(num_tokens - 1, max(keep_floor, raw_mc)))

    raw_mt = int(round(num_tokens * p_mask * 0.65))
    fixed_target_len = max(1, min(num_tokens - fixed_context_len, raw_mt))
    return fixed_context_len, fixed_target_len


def resolve_config(cfg: TrainConfig) -> TrainConfig:
    """Validate and resolve derived 3D video architecture, masking, and WSD defaults."""
    validate_pretrain_config(cfg)
    if cfg.masking.name != "multiblock_3d":
        raise ValueError(
            f"pretrain_video.py requires masking.name='multiblock_3d', got {cfg.masking.name!r}."
        )

    if cfg.encoder.name == "video_vit":
        if cfg.encoder.num_frames % cfg.encoder.tubelet_size != 0:
            raise ValueError(
                f"encoder.num_frames ({cfg.encoder.num_frames}) must be divisible by "
                f"encoder.tubelet_size ({cfg.encoder.tubelet_size})."
            )
        if cfg.encoder.img_size % cfg.encoder.patch_size != 0:
            raise ValueError(
                f"encoder.img_size ({cfg.encoder.img_size}) must be divisible by "
                f"encoder.patch_size ({cfg.encoder.patch_size})."
            )
        t_grid = cfg.encoder.num_frames // cfg.encoder.tubelet_size
        h_grid = cfg.encoder.img_size // cfg.encoder.patch_size
        w_grid = cfg.encoder.img_size // cfg.encoder.patch_size
        num_tokens = t_grid * h_grid * w_grid
        if cfg.predictor.name == "masked":
            cfg.predictor.num_tokens = num_tokens
            if cfg.encoder.extra.get("pos_embed_type") == "sincos":
                cfg.predictor.extra.setdefault("pos_embed_type", "sincos")
            if cfg.predictor.extra.get("pos_embed_type") == "sincos":
                cfg.predictor.extra["grid_size"] = [t_grid, h_grid, w_grid]
                if "uniform_power" in cfg.encoder.extra:
                    cfg.predictor.extra.setdefault(
                        "uniform_power", cfg.encoder.extra["uniform_power"]
                    )
    else:
        num_tokens = cfg.predictor.num_tokens

    cfg.predictor.embed_dim = cfg.encoder.embed_dim

    groups = cfg.masking.extra.get("groups")
    if groups is not None:
        if not isinstance(groups, (list, tuple)) or not groups:
            raise ValueError(
                f"masking.extra.groups must be a non-empty list of mappings, got {groups!r}."
            )
        if (
            cfg.masking.extra.get("fixed_context_len") is not None
            or cfg.masking.extra.get("fixed_target_len") is not None
        ):
            raise ValueError(
                "masking.extra.fixed_context_len and fixed_target_len cannot be used with "
                "masking.extra.groups."
            )
        if cfg.predictor.name == "masked" and cfg.predictor.num_mask_tokens < len(groups):
            raise ValueError(
                f"predictor.num_mask_tokens ({cfg.predictor.num_mask_tokens}) must be >= "
                f"len(masking.extra.groups) ({len(groups)})."
            )
    elif cfg.system.compile:
        default_mc, default_mt = default_fixed_mask_lens_3d(
            num_tokens,
            cfg.masking.num_targets,
            cfg.masking.target_scale,
            cfg.masking.min_keep,
        )
        cfg.masking.extra.setdefault("fixed_context_len", default_mc)
        cfg.masking.extra.setdefault("fixed_target_len", default_mt)

    if cfg.objective.name != "ema":
        use_projector = bool(cfg.objective.extra.get("use_projector", True))
        if cfg.objective.name == "rdmreg" and not use_projector:
            raise ValueError(
                "objective.name='rdmreg' requires objective.extra.use_projector=true to produce "
                "non-negative embeddings via rep_relu."
            )
        default_proj_dim = cfg.predictor.pred_dim or cfg.encoder.embed_dim
        proj_dim = int(cfg.objective.extra.get("proj_dim", default_proj_dim))
        proj_hidden = int(cfg.objective.extra.get("proj_hidden_dim", cfg.predictor.mlp_dim))
        cfg.objective.extra["use_projector"] = use_projector
        cfg.objective.extra["proj_dim"] = proj_dim
        cfg.objective.extra["proj_hidden_dim"] = proj_hidden

    return cfg


def make_datasets(cfg: TrainConfig) -> tuple[Dataset[Any], Dataset[Any] | None]:
    """Build training and optional held-out validation video datasets via `build_video_dataset`."""
    common_kwargs: dict[str, object] = {
        "num_frames": cfg.encoder.num_frames,
        "frameskip": cfg.data.frameskip,
        "img_size": cfg.encoder.img_size,
    }
    train_ds = build_video_dataset(cfg.data, **common_kwargs)
    if cfg.eval_every <= 0 or isinstance(train_ds, IterableDataset):
        return train_ds, None

    if cfg.data.source == "video_folder" and cfg.data.path and cfg.data.split != "val":
        val_dir = Path(cfg.data.path) / "val"
        if val_dir.is_dir():
            val_ds = build_video_dataset(cfg.data, split="val", **common_kwargs)
            if len(val_ds) > 0:
                return train_ds, val_ds

    # HDF5 episodes: hold out whole episodes, as `split_episodes` does for the world-model recipes.
    # Clip windows overlap, so a random split of windows would validate on frames trained on.
    window_episodes = getattr(train_ds, "window_episodes", None)
    if window_episodes is not None:
        episodes = set(window_episodes.tolist())
        if len(episodes) < 2:
            return train_ds, None
        train_eps, val_eps = split_episodes(episodes, 0.1, seed=0)
        train_split = build_video_dataset(cfg.data, episodes=train_eps, **common_kwargs)
        if len(train_split) >= cfg.data.batch_size:
            return train_split, build_video_dataset(cfg.data, episodes=val_eps, **common_kwargs)
        return train_ds, None

    total = len(train_ds)
    if total >= cfg.data.batch_size + 2:
        val_count = min(max(2, int(total * 0.1)), total - cfg.data.batch_size)
        perm = torch.randperm(total, generator=torch.Generator().manual_seed(0)).tolist()
        val_indices = perm[:val_count]
        train_indices = perm[val_count:]
        return Subset(train_ds, train_indices), Subset(train_ds, val_indices)

    return train_ds, None


def extract_clips(batch: Any) -> torch.Tensor:
    """Unpack `(clips, labels)` or a raw video tensor into `(B, T, C, H, W)` layout."""
    clips = batch[0] if isinstance(batch, (tuple, list)) else batch
    if isinstance(clips, dict):
        clips = clips["pixels"]
    if not isinstance(clips, torch.Tensor):
        raise TypeError(f"Expected video Tensor batch, got {type(clips).__name__}")
    if clips.ndim != 5:
        raise ValueError(f"Expected 5D video batch (B, T, C, H, W), got shape {tuple(clips.shape)}")
    if clips.shape[-1] in (1, 3) and clips.shape[2] not in (1, 3):
        clips = clips.permute(0, 1, 4, 2, 3).contiguous()
    return clips


def video_forward_loss(
    clips_btchw: torch.Tensor,
    enc_run: nn.Module,
    pred_run: nn.Module,
    proj_run: nn.Module | None,
    ema: EMAEncoder | None,
    objective: nn.Module,
    masker: Any,
    mask_gen: torch.Generator,
    img_size: int,
    random_crop: bool,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    reg_weight: float,
    gather_reg: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
    """Run one 3D masked video JEPA step across single or grouped masks.

    Args:
        clips_btchw: `(B, T, C, H, W)` uint8 or float32 video batch on `device`.

    Returns:
        `(loss, pred_loss, reg_loss, cos_sim, diag_emb, extra_stats)` with `diag_emb` `(B, D)`.
    """
    clips = clips_btchw
    if random_crop:
        clips = gpu_video_random_resized_crop(clips, img_size, layout="btchw", generator=mask_gen)
    video = gpu_normalize_pixels(clips, img_size=img_size).permute(0, 2, 1, 3, 4).contiguous()

    mask_out = masker(video.size(0), generator=mask_gen, device=device)
    mask_groups = [mask_out] if isinstance(mask_out, tuple) else mask_out
    relations = [
        PredictionRelation(
            name=f"group_{g}",
            source="context",
            target="teacher" if ema is not None else "online",
            source_indices=ctx_idx,
            target_indices=tgt_idx,
            visibility="full",
            stop_gradient_target=ema is not None,
        )
        for g, (ctx_idx, tgt_idx) in enumerate(mask_groups)
    ]

    with autocast_context(device, amp_dtype, enabled=use_amp):
        if ema is not None:
            with torch.no_grad():
                h = ema(video)  # (B, N, D)
        else:
            h = enc_run(video)  # (B, N, D)
        h_norm = F.layer_norm(h.float(), (h.size(-1),))

        reuse = analyze_reuse(relations, include_plans=False)
        rel_by_name = {rel.name: rel for rel in relations}
        ctx_by_name: dict[str, torch.Tensor] = {}
        if any(len(group) > 1 for group in reuse.projection_groups):
            from cleanjepa import MaskedPredictor, VideoViTEncoder

            raw_enc, raw_pred = unwrap_model(enc_run), unwrap_model(pred_run)
            if type(raw_enc) is VideoViTEncoder and type(raw_pred) is MaskedPredictor:
                for group in reuse.projection_groups:
                    if len(group) > 1:
                        group_ctx = enc_run(
                            video,
                            mask_indices=[rel_by_name[name].source_indices for name in group],
                        )
                        for name, ctx_tensor in zip(group, group_ctx, strict=True):
                            ctx_by_name[name] = ctx_tensor

        group_losses: list[torch.Tensor] = []
        group_cos_sims: list[torch.Tensor] = []
        for group_idx, rel in enumerate(relations):
            tgt = resolve_target(
                gather_tokens(h_norm, rel.target_indices),
                stop_gradient=rel.stop_gradient_target,
            )
            ctx = ctx_by_name.get(rel.name)
            if ctx is None:
                ctx = enc_run(video, mask_indices=rel.source_indices)
            pred = pred_run(
                ctx,
                rel.source_indices,
                rel.target_indices,
                mask_group=group_idx,
                independent_targets=rel.visibility == "isolated",
                context_reads_target=rel.context_reads_target,
            )
            group_losses.append(F.l1_loss(pred.float(), tgt))
            group_cos_sims.append(
                F.cosine_similarity(pred.detach().float(), tgt.detach().float(), dim=-1).mean()
            )
        pred_loss = torch.stack(group_losses).mean()
        if ema is None:
            z_clip = proj_run(h.mean(dim=1))  # (B, D_proj)
            reg_emb = all_gather_with_grad(z_clip) if gather_reg else z_clip
            reg_loss, extra_stats = call_regularizer(objective, reg_emb)
            loss = pred_loss + reg_weight * reg_loss
        else:
            reg_loss = torch.zeros((), device=device, dtype=torch.float32)
            extra_stats = {}
            loss = pred_loss

    cos_sim = torch.stack(group_cos_sims).mean()
    return loss, pred_loss, reg_loss, cos_sim, h.detach().float().mean(dim=1), extra_stats


@torch.no_grad()
def validate(
    cfg: TrainConfig,
    val_loader: DataLoader[Any],
    encoder: nn.Module,
    predictor: nn.Module,
    projector: nn.Module | None,
    ema: EMAEncoder | None,
    objective: nn.Module,
    masker: Any,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
) -> dict[str, float]:
    """Evaluate held-out validation loss and representation health without altering training RNG."""
    cpu_rng_state = torch.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(0)
    val_mask_gen = torch.Generator().manual_seed(0)

    modules_to_eval = [m for m in (encoder, predictor, projector, ema) if m is not None]
    total_samples = 0
    sum_loss = 0.0
    sum_pred = 0.0
    sum_reg = 0.0
    sum_cos = 0.0
    diag_batches: list[torch.Tensor] = []

    try:
        with ExitStack() as stack:
            for mod in modules_to_eval:
                stack.enter_context(eval_mode(mod))
            for batch_idx, batch in enumerate(val_loader):
                if batch_idx >= MAX_VAL_BATCHES:
                    break
                clips = extract_clips(batch).to(device, non_blocking=device.type == "cuda")
                bsz = clips.size(0)
                loss, pred_loss, reg_loss, cos_sim, diag_emb, _ = video_forward_loss(
                    clips_btchw=clips,
                    enc_run=encoder,
                    pred_run=predictor,
                    proj_run=projector,
                    ema=ema,
                    objective=objective,
                    masker=masker,
                    mask_gen=val_mask_gen,
                    img_size=cfg.encoder.img_size,
                    random_crop=False,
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
    return {
        "val_loss": sum_loss / total_samples,
        "val_pred_loss": sum_pred / total_samples,
        "val_reg_loss": sum_reg / total_samples,
        "val_cos_sim": sum_cos / total_samples,
        "val_eff_rank": report.effective_rank,
        "val_emb_std": report.emb_std,
        "val_isotropy": report.isotropy,
        "val_top1_energy": report.top1_energy,
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point for unified Video JEPA pretraining."""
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
        grid_3d = (
            int(getattr(raw_encoder, "t_grid", cfg.encoder.num_frames // cfg.encoder.tubelet_size)),
            int(getattr(raw_encoder, "h_grid", cfg.encoder.img_size // cfg.encoder.patch_size)),
            int(getattr(raw_encoder, "w_grid", cfg.encoder.img_size // cfg.encoder.patch_size)),
        )
        masker = build_masker(cfg.masking, grid_size=grid_3d)
        raw_predictor = build_predictor(cfg.predictor).to(device)
        objective = build_objective(cfg.objective, online_encoder=raw_encoder).to(device)
        ema: EMAEncoder | None = objective if isinstance(objective, EMAEncoder) else None

        raw_projector: nn.Module | None = None
        if ema is None:
            use_projector = bool(cfg.objective.extra.get("use_projector", True))
            if use_projector:
                proj_dim = int(cfg.objective.extra["proj_dim"])
                proj_hidden = int(cfg.objective.extra["proj_hidden_dim"])
                raw_projector = MLPProjector(
                    raw_encoder.embed_dim,
                    proj_dim,
                    hidden_dim=proj_hidden,
                    relu_out=(cfg.objective.name == "rdmreg"),
                ).to(device)
            else:
                raw_projector = nn.Identity().to(device)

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
            raw_predictor.load_state_dict(resume_ckpt["predictor"])
            if raw_projector is not None and "projector" in resume_ckpt:
                raw_projector.load_state_dict(resume_ckpt["projector"])
            if ema is not None and "target" in resume_ckpt:
                ema.target.load_state_dict(resume_ckpt["target"])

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
        predictor = wrap_distributed(
            raw_predictor,
            device=device,
            distributed=distributed,
            strategy=strategy,
            mp_dtype=mp_dtype,
            grad_checkpointing=grad_checkpointing,
            static_graph=True,
            fp8=use_fp8,
            fp8_recipe=cfg.system.fp8_recipe,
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
            )

        trainable_modules: list[nn.Module] = [encoder, predictor]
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
        pred_run = maybe_compile(predictor, compile_mode)
        proj_run = maybe_compile(projector, compile_mode) if projector is not None else None

        provenance: dict[str, object] = {
            **run_metadata(device),
            "data_source": cfg.data.source,
            "data_path": cfg.data.path,
            "world_size": world_size,
            "dataset_fingerprint": data_fp,
        }
        random_crop = bool(cfg.masking.extra.get("random_crop", False))

        for epoch in range(start_epoch, cfg.epochs + 1):
            epoch_seed = seed_epoch(cfg.system.seed, epoch, shuffle_rng)
            if dist_sampler is not None:
                dist_sampler.set_epoch(epoch_seed)
            mask_gen.manual_seed(epoch_seed + 1 + rank)

            encoder.train()
            predictor.train()
            if projector is not None:
                projector.train()

            step_in_epoch = 0
            t_window = time.perf_counter()
            clips_window = 0

            for batch in train_loader:
                if is_iterable and step_in_epoch >= steps_per_epoch:
                    break
                clips = extract_clips(batch).to(device, non_blocking=pin_memory)

                lr = lr_schedule(global_step)
                wd = compute_wd(global_step, total_steps, cfg.optim)
                apply_lr_wd(optimizer, lr, wd)

                should_log = is_main and (
                    (cfg.log_every > 0 and (global_step + 1) % cfg.log_every == 0)
                    or step_in_epoch + 1 == steps_per_epoch
                )
                profiler = StepProfiler(device) if should_log and cfg.log_diagnostics else None
                with profiler.stage("forward") if profiler else nullcontext():
                    loss, pred_loss, reg_loss, cos_sim, diag_emb, extra_stats = video_forward_loss(
                        clips_btchw=clips,
                        enc_run=enc_run,
                        pred_run=pred_run,
                        proj_run=proj_run,
                        ema=ema,
                        objective=objective,
                        masker=masker,
                        mask_gen=mask_gen,
                        img_size=cfg.encoder.img_size,
                        random_crop=random_crop,
                        device=device,
                        amp_dtype=amp_dtype,
                        use_amp=use_amp,
                        reg_weight=cfg.objective.weight,
                        gather_reg=distributed,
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

                    momentum: float | None = None
                    if ema is not None:
                        momentum = linear_ema_momentum(
                            global_step,
                            total_steps,
                            start=cfg.objective.ema_start,
                            end=cfg.objective.ema_end,
                        )
                        update_ema(ema, encoder, momentum)

                global_step += 1
                step_in_epoch += 1
                clips_window += clips.size(0) * world_size

                if should_log:
                    synchronize(device)
                    elapsed = max(time.perf_counter() - t_window, 1e-6)
                    clips_per_s = clips_window / elapsed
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
                        "clips_per_s": round(clips_per_s, 1),
                        **extra_stats,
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
                        f"lr={lr:.2e} {clips_per_s:.1f} clips/s"
                    )
                    if save_dir is not None:
                        append_jsonl(save_dir / "metrics.jsonl", record)
                    t_window = time.perf_counter()
                    clips_window = 0

            if val_loader is not None and cfg.eval_every > 0 and epoch % cfg.eval_every == 0:
                use_fsdp2 = distributed and strategy == "fsdp2"
                if use_fsdp2 or is_main:
                    val_enc = encoder if use_fsdp2 else unwrap_model(encoder)
                    val_pred = predictor if use_fsdp2 else unwrap_model(predictor)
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
                    )
                    if val_metrics and is_main:
                        print(
                            f"epoch {epoch:02d}/{cfg.epochs} val | "
                            f"val_loss={val_metrics['val_loss']:.4f} "
                            f"val_pred={val_metrics['val_pred_loss']:.4f} "
                            f"val_cos={val_metrics['val_cos_sim']:.3f} "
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
                pred_state = full_state_dict(predictor)
                proj_state = full_state_dict(projector) if projector is not None else None
                opt_state = full_optimizer_state_dict(optimizer)
                if is_main:
                    payload: dict[str, object] = {
                        "format": CHECKPOINT_FORMAT,
                        "config": to_dict(cfg),
                        "encoder": enc_state,
                        "predictor": pred_state,
                        "optimizer": opt_state,
                        "epoch": epoch,
                        "global_step": global_step,
                        "provenance": provenance,
                    }
                    if proj_state is not None:
                        payload["projector"] = proj_state
                    if ema is not None:
                        payload["target"] = ema.target.state_dict()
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
                    "recipe": "pretrain_video",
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
