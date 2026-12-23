"""Train H-JEPA (`cleanjepa.models.HJEPAWorldModel`): end-to-end hierarchical latent world models.

Implements end-to-end training for H-JEPA (Zhang, Terver, Rabbat, LeCun, and Balestriero,
"H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning",
arXiv:2610.06805; official code: https://github.com/kevinghst/H-JEPA) and its HWM ablation
baseline (identity upper encoders with no upper-level regularizer).

Each training clip is a Level-1 HDF5 trajectory window long enough to populate full state windows
at the top level (`model.required_level1_steps(rollout_steps)`). `model.encode_hierarchical` lifts
Level-1 frames and actions up through levels `2 .. N` (skipping discarded Level-1 frames when
`sparse_level1_encode=True`), randomly crops each level to `history_size + rollout_steps`, and
optimizes the sum of per-level prediction and anti-collapse losses jointly end-to-end.

Presets:
  - `hjepa` (default): 2-level end-to-end H-JEPA (`latent_mlp` upper encoder, SIGReg on all levels,
    `lr=5e-5` on Level 1, `upper_lr=1e-5` on upper levels).
  - `hwm`: HWM ablation baseline (`identity` upper encoder, no upper-level regularizer).
  - `toy`: compact 2-level configuration for the 16x16 toy-square world (`frameskip=1`).

Examples:

  python recipes/train_hjepa.py --config configs/hjepa_l2.yaml --data /path/to/pusht_c1.h5
  python recipes/train_hjepa.py --data CleanJepa/toy-square/toy.h5 --preset toy --epochs 10 --save-dir runs/hjepa_toy
  python recipes/eval_plan.py --env toy --ckpt runs/hjepa_toy/epoch_10.pt --planner hjepa

Remaining differences from the official code:
  - Level 1 uses CleanJepa's `ViTEncoder` (CLS token) and `JEPAWorldModel`; upper levels reuse
    CleanJepa's `ARPredictor`, `MLPProjector`, and `ActionEmbedder` (no `einops` or Hydra/Lightning).
  - Single visual stream only (no proprioception fusion encoder or DROID inverse-dynamics loss).
  - Supports CleanJepa's `SIGReg`, `RDMReg`, `VICReg`, `VISReg`, and `SVReg` in FP32 under AMP,
    and saves standard `cleanjepa.wm/v1` (`.pt`) plus `cleanjepa/v2` (`pretrained/`) bundles.
  - Validation holds out whole episodes (or `--val-group-key` demonstration groups) from the same
    HDF5 file via `split_episodes` and evaluates deterministic center crops on every level.
"""

from __future__ import annotations

import argparse
import math
import time
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, RandomSampler
from torch.utils.data.distributed import DistributedSampler

from cleanjepa import (
    HJEPAWorldModel,
    RDMReg,
    SIGReg,
    SVReg,
    VICReg,
    VISReg,
    all_gather_with_grad,
    cleanup_distributed,
    enable_determinism,
    enable_fast_math,
    eval_mode,
    file_fingerprint,
    gpu_normalize_pixels,
    hjepa_level_losses,
    import_encoder_modules,
    init_distributed,
    latent_diagnostics,
    make_adamw,
    maybe_compile,
    rollout_mse,
    run_metadata,
)
from cleanjepa.checkpoint import build_world_model, check_format, save_world_model
from cleanjepa.configs import load_config_mapping
from cleanjepa.data import HDF5TrajectoryDataset, episode_groups, resolve_data, split_episodes
from cleanjepa.training import (
    append_jsonl,
    autocast_context,
    export_pretrained_bundle,
    prepare_save_dir,
    prune_checkpoints,
    resolve_amp,
    seed_epoch,
    validate_parser_choices,
    validate_world_model_resume,
    warmup_cosine,
)

DEFAULT_REG_WEIGHT = {"sigreg": 0.09, "rdmreg": 0.5, "vicreg": 0.09, "visreg": 0.5, "svreg": 0.5, "none": 0.0}
RESUME_FREE_ARGS = {
    "config", "preset", "data", "num_workers", "compile", "save_dir", "resume", "log_every",
    "keep_last", "deterministic", "val_batches", "encoder_module",
}  # fmt: skip
LEGACY_ARGS: dict[str, object] = {
    "val_group_key": "",
    "grad_clip_per_level": False,
    "sparse_level1": True,
    "sigreg_quadrature": "trapezoid",
}
PRESETS: dict[str, dict[str, object]] = {
    "hjepa": {
        "upper_encoder": "latent_mlp",
        "reg": "sigreg",
        "upper_reg": "sigreg",
    },
    "hwm": {
        "upper_encoder": "identity",
        "reg": "sigreg",
        "upper_reg": "none",
        "upper_reg_weight": 0.0,
    },
    "toy": {
        "frameskip": 1, "history_size": 3, "upper_history_size": 3, "img_size": 16, "patch_size": 4,
        "embed_dim": 64, "enc_depth": 4, "enc_heads": 4, "pred_depth": 2, "pred_heads": 4,
        "pred_mlp_dim": 128, "projector_hidden": 128, "num_levels": 2, "strides": [2], "windows": [1],
        "upper_embed_dim": 64, "upper_action_dim": 4, "upper_encoder": "latent_mlp",
        "upper_encoder_hidden": 128, "upper_pred_depth": 2, "upper_pred_heads": 4,
        "upper_pred_mlp_dim": 128, "action_encoder_dim": 32, "action_encoder_heads": 2,
        "action_queue_size": 256, "lr": 3e-4, "upper_lr": 1e-4,
    },
}


def _parse_int_list(value: str | Sequence[int], count: int, name: str) -> list[int]:
    if isinstance(value, str):
        parts = [int(x.strip()) for x in value.split(",") if x.strip()]
    else:
        parts = [int(x) for x in value]
    if len(parts) == 1 and count > 1:
        parts = parts * count
    if len(parts) != count:
        raise ValueError(f"{name} needs 1 or {count} values for num_levels={count + 1}, got {parts}")
    if any(x < 1 for x in parts):
        raise ValueError(f"{name} values must be >= 1, got {parts}")
    return parts


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train H-JEPA hierarchical latent world models.")
    p.add_argument("--config", type=str, default=None, help="Flat YAML config file; CLI flags override it.")
    p.add_argument("--preset", choices=sorted(PRESETS), default=None, help="Method preset (hjepa, hwm, toy).")
    p.add_argument("--data", type=str, default=None, help="HDF5 file: local path or <owner>/<repo>/<file> on the Hub.")
    p.add_argument("--encoder-module", action="append", default=[], metavar="MODULE")
    # Level 1 architecture
    p.add_argument("--encoder", type=str, default="vit")
    p.add_argument("--dinov2-model", type=str, default="dinov2_vits14")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--patch-size", type=int, default=14)
    p.add_argument("--embed-dim", type=int, default=192)
    p.add_argument("--enc-depth", type=int, default=12)
    p.add_argument("--enc-heads", type=int, default=3)
    p.add_argument("--history-size", type=int, default=3)
    p.add_argument("--head", choices=["direct", "residual"], default="direct")
    p.add_argument("--pred-depth", type=int, default=4)
    p.add_argument("--pred-heads", type=int, default=8)
    p.add_argument("--pred-mlp-dim", type=int, default=1024)
    p.add_argument("--projector-hidden", type=int, default=2048)
    p.add_argument("--projector-act", choices=["gelu", "silu"], default="gelu")
    # Hierarchy (levels 2 .. N)
    p.add_argument("--num-levels", type=int, default=2, help="Total hierarchy levels (>= 2).")
    p.add_argument("--strides", type=str, default="2", help="Comma-separated temporal strides for levels 2..N (or single int).")
    p.add_argument("--windows", type=str, default="1", help="Comma-separated state window sizes for levels 2..N (or single int).")
    p.add_argument("--upper-embed-dim", type=int, default=None, help="Upper-level latent width (default: --embed-dim).")
    p.add_argument("--upper-action-dim", type=int, default=4, help="Macro-action dimension at levels 2..N.")
    p.add_argument("--upper-history-size", type=int, default=None, help="Upper-level history size (default: --history-size).")
    p.add_argument("--upper-encoder", choices=["latent_mlp", "identity"], default="latent_mlp")
    p.add_argument("--upper-encoder-hidden", type=int, default=384)
    p.add_argument("--upper-encoder-final-ln", action="store_true")
    p.add_argument("--upper-pred-depth", type=int, default=6)
    p.add_argument("--upper-pred-heads", type=int, default=16)
    p.add_argument("--upper-pred-mlp-dim", type=int, default=2048)
    p.add_argument("--action-encoder-dim", type=int, default=64)
    p.add_argument("--action-encoder-heads", type=int, default=2)
    p.add_argument("--action-encoder-layers", type=int, default=1)
    p.add_argument("--action-queue-size", type=int, default=4000)
    p.add_argument("--rollout-steps", type=int, default=1, help="Future steps predicted per level (1 = teacher forcing).")
    p.add_argument("--rollout-weight", type=float, default=1.0)
    p.add_argument("--dense-level1", dest="sparse_level1", action="store_false", default=True,
                   help="Encode every Level-1 frame instead of only frames read by kept crops.")  # fmt: skip
    # Regularizers
    p.add_argument("--reg", choices=sorted(DEFAULT_REG_WEIGHT), default="sigreg")
    p.add_argument("--reg-weight", type=float, default=None)
    p.add_argument("--upper-reg", choices=sorted(DEFAULT_REG_WEIGHT), default="sigreg")
    p.add_argument("--upper-reg-weight", type=float, default=None)
    p.add_argument("--sigreg-quadrature", choices=["trapezoid", "hermite"], default="trapezoid")
    # Optimization & data
    p.add_argument("--frameskip", type=int, default=5)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--val-split-seed", type=int, default=0)
    p.add_argument("--val-group-key", type=str, default="")
    p.add_argument("--val-batches", type=int, default=20)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-5, help="Level-1 learning rate.")
    p.add_argument("--upper-lr", type=float, default=1e-5, help="Upper-level learning rate (levels 2..N).")
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--grad-clip-per-level", action="store_true", help="Clip each level's parameter group independently.")
    p.add_argument("--amp", choices=["none", "bf16"], default="none")
    p.add_argument("--compile", choices=["none", "default", "reduce-overhead"], default="none")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--save-dir", type=str, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--keep-last", type=int, default=0)

    known = {action.dest for action in p._actions}
    prelim = p.parse_args(argv)
    defaults: dict[str, object] = {}
    if prelim.config:
        yaml_cfg = load_config_mapping(prelim.config)
        unknown = sorted(set(yaml_cfg) - known)
        if unknown:
            p.error(f"Unknown keys in {prelim.config}: {unknown}")
        defaults.update(yaml_cfg)
    preset_name = prelim.preset or defaults.get("preset")
    if preset_name:
        preset_vals = dict(PRESETS[str(preset_name)])
        # YAML overrides preset defaults, and explicit CLI flags win over both.
        merged = {**preset_vals, **defaults}
        defaults = merged
    if defaults:
        p.set_defaults(**defaults)
    args = p.parse_args(argv)
    validate_parser_choices(p, args)

    if not args.data:
        p.error("--data is required (pass on CLI or in --config).")
    if args.num_levels < 2:
        p.error(f"--num-levels must be >= 2 for H-JEPA, got {args.num_levels}.")
    if args.rollout_steps < 1 or args.rollout_weight < 0:
        p.error("--rollout-steps must be >= 1 and --rollout-weight >= 0.")
    try:
        args.strides = _parse_int_list(args.strides, args.num_levels - 1, "--strides")
        args.windows = _parse_int_list(args.windows, args.num_levels - 1, "--windows")
    except ValueError as exc:
        p.error(str(exc))

    args.arch = "hjepa"
    if args.upper_embed_dim is None:
        args.upper_embed_dim = args.embed_dim
    if args.upper_history_size is None:
        args.upper_history_size = args.history_size
    if args.reg_weight is None:
        args.reg_weight = DEFAULT_REG_WEIGHT[args.reg]
    if args.upper_reg_weight is None:
        args.upper_reg_weight = DEFAULT_REG_WEIGHT[args.upper_reg]
    if args.upper_encoder == "identity" and (args.upper_embed_dim != args.embed_dim or any(w != 1 for w in args.windows)):
        p.error("--upper-encoder identity requires --upper-embed-dim == --embed-dim and all --windows == 1.")
    return args


def _build_reg(name: str, quadrature: str, device: torch.device) -> nn.Module | None:
    if name == "sigreg":
        return SIGReg(quadrature=quadrature).to(device)
    if name == "rdmreg":
        return RDMReg().to(device)
    if name == "vicreg":
        return VICReg().to(device)
    if name == "visreg":
        return VISReg().to(device)
    if name == "svreg":
        return SVReg().to(device)
    return None


class HJEPAStep(nn.Module):
    """One DDP-compatible H-JEPA forward pass across all hierarchy levels."""

    def __init__(
        self,
        model: HJEPAWorldModel,
        rollout_steps: int,
        rollout_weight: float,
        sparse_level1: bool,
        reg_fns: dict[int, nn.Module | None],
        reg_weights: dict[int, float],
        distributed: bool,
    ):
        super().__init__()
        self.model = model
        self.rollout_steps = rollout_steps
        self.rollout_weight = rollout_weight
        self.sparse_level1 = sparse_level1
        self.reg_fns = reg_fns
        self.reg_weights = reg_weights
        self.distributed = distributed

    def forward(
        self, pixels: torch.Tensor, actions: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        encoded = self.model.encode_hierarchical(
            pixels,
            actions,
            rollout_steps=self.rollout_steps,
            sparse_level1_encode=self.sparse_level1,
        )
        return hjepa_level_losses(
            self.model,
            encoded,
            rollout_steps=self.rollout_steps,
            rollout_weight=self.rollout_weight,
            reg_fns=self.reg_fns,
            reg_weights=self.reg_weights,
            gather_fn=all_gather_with_grad if self.distributed else None,
        )


@torch.no_grad()
def validate(
    model: HJEPAWorldModel,
    loader: DataLoader,
    rollout_steps: int,
    rollout_weight: float,
    img_size: int,
    device: torch.device,
    amp: tuple[bool, torch.dtype],
    max_batches: int,
) -> dict[str, float]:
    """Evaluate per-level prediction loss, Level-1 rollout MSE, and latent health on held-out episodes."""
    totals: dict[str, float] = {}
    samples = 0
    per_level_embs: dict[int, list[torch.Tensor]] = {lvl: [] for lvl in range(1, model.num_levels + 1)}
    # Deterministic zero-offset crops for reproducible validation across epochs.
    fixed_crops = {lvl: 0 for lvl in range(1, model.num_levels + 1)}
    with eval_mode(model):
        for i, batch in enumerate(loader):
            if max_batches > 0 and i >= max_batches:
                break
            pixels = batch["pixels"].to(device, non_blocking=True)
            if pixels.dtype == torch.uint8:
                pixels = gpu_normalize_pixels(pixels, img_size=img_size)
            actions = batch["action"].to(device, non_blocking=True)
            with autocast_context(device, amp[1], enabled=amp[0]):
                encoded = model.encode_hierarchical(
                    pixels, actions, rollout_steps=rollout_steps, sparse_level1_encode=False, crop_starts=fixed_crops
                )
                _, stats = hjepa_level_losses(model, encoded, rollout_steps=rollout_steps, rollout_weight=rollout_weight)
                l1_roll = rollout_mse(model, pixels[:, : model.history_size + 1], actions[:, : model.history_size + 1])
            bs = pixels.size(0)
            for k, v in stats.items():
                totals[f"val_{k}"] = totals.get(f"val_{k}", 0.0) + float(v.item()) * bs
            for k, v in l1_roll.items():
                totals[f"val_{k}"] = totals.get(f"val_{k}", 0.0) + float(v.item()) * bs
            for lvl in range(1, model.num_levels + 1):
                per_level_embs[lvl].append(encoded[lvl]["emb"].detach().float().cpu())
            samples += bs
    if samples == 0:
        return {}
    metrics = {k: v / samples for k, v in totals.items()}
    for lvl, chunks in per_level_embs.items():
        if chunks:
            diag = latent_diagnostics(torch.cat(chunks, dim=0).reshape(-1, model.get_level(lvl).embed_dim))
            metrics[f"val_emb_std_l{lvl}"] = float(diag["emb_std"].item())
            metrics[f"val_eff_rank_l{lvl}"] = float(diag["eff_rank"].item())
    return metrics


def check_resume(
    ckpt: dict,
    args: argparse.Namespace,
    action_stats: dict[str, torch.Tensor] | None,
    steps_per_epoch: int,
    data_fingerprint: dict[str, object] | None = None,
) -> None:
    """Refuse to resume if any experiment setting or dataset fingerprint changed."""
    validate_world_model_resume(
        ckpt, vars(args), action_stats, steps_per_epoch, data_fingerprint,
        free=RESUME_FREE_ARGS, legacy=LEGACY_ARGS,
    )  # fmt: skip


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    rank, world_size, device = init_distributed()
    main_rank = rank == 0
    torch.manual_seed(args.seed + rank)
    if args.deterministic:
        enable_determinism()
    else:
        enable_fast_math()

    use_amp, amp_dtype, _ = resolve_amp(args.amp, device)
    import_encoder_modules(args.encoder_module)

    # Compute the required Level-1 sequence length for the full hierarchy before opening the dataset.
    tmp_model = build_world_model(vars(args), action_dim=1, device="cpu")
    assert isinstance(tmp_model, HJEPAWorldModel)
    req_steps = tmp_model.required_level1_steps(args.rollout_steps)
    del tmp_model

    data_path, data_source = resolve_data(args.data)
    hdf5_kwargs = {
        "num_steps": req_steps,
        "frameskip": args.frameskip,
        "img_size": args.img_size,
        "return_uint8": device.type == "cuda",
    }
    dataset = HDF5TrajectoryDataset(data_path, **hdf5_kwargs)
    val_dataset = None
    if args.val_fraction > 0:
        groups = episode_groups(data_path, args.val_group_key) if args.val_group_key else None
        train_eps, val_eps = split_episodes(dataset.all_episodes, args.val_fraction, args.val_split_seed, groups)
        dataset = HDF5TrajectoryDataset(data_path, episodes=train_eps, **hdf5_kwargs)
        val_dataset = HDF5TrajectoryDataset(data_path, episodes=val_eps, **hdf5_kwargs)

    action_dim = dataset.action_dim
    action_stats = {"mean": dataset.act_mean, "std": dataset.act_std}
    data_fingerprint = file_fingerprint(data_path)
    provenance = {**run_metadata(device), "data_source": data_source}

    effective_batch = min(args.batch_size, max(1, len(dataset) // max(world_size, 1)))
    sampler: DistributedSampler | RandomSampler
    if world_size > 1:
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
    else:
        sampler = RandomSampler(dataset, generator=torch.Generator())
    loader = DataLoader(
        dataset,
        batch_size=effective_batch,
        sampler=sampler,
        drop_last=len(dataset) >= effective_batch * world_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=min(args.batch_size, len(val_dataset)),
            shuffle=False,
            drop_last=False,
            num_workers=args.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        if val_dataset is not None and len(val_dataset) > 0
        else None
    )

    model = build_world_model(vars(args), action_dim=action_dim, device=device)
    assert isinstance(model, HJEPAWorldModel)

    reg_fns: dict[int, nn.Module | None] = {1: _build_reg(args.reg, args.sigreg_quadrature, device)}
    reg_weights: dict[int, float] = {1: float(args.reg_weight)}
    for lvl in range(2, model.num_levels + 1):
        reg_fns[lvl] = _build_reg(args.upper_reg, args.sigreg_quadrature, device)
        reg_weights[lvl] = float(args.upper_reg_weight)

    # Per-level optimizer parameter groups (matching H-JEPA: level1 lr vs upper-level lr).
    param_groups = [
        {"params": [p for p in model.level1.parameters() if p.requires_grad], "lr": args.lr, "name": "level1"},
    ]
    for lvl in range(2, model.num_levels + 1):
        lvl_params = [p for p in model.get_level(lvl).parameters() if p.requires_grad]
        if lvl_params:
            param_groups.append({"params": lvl_params, "lr": args.upper_lr, "name": f"level{lvl}"})
    optimizer = make_adamw(param_groups, lr=args.lr, weight_decay=args.weight_decay, device=device)
    total_steps = args.epochs * max(1, len(loader))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, warmup_cosine(total_steps, max(1, total_steps // 20)))

    start_epoch = 1
    global_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        try:
            check_format(ckpt)
        except ValueError as exc:
            raise SystemExit(f"--resume: {exc}") from exc
        if "optimizer" not in ckpt:
            raise SystemExit(f"--resume: {args.resume} has no optimizer state; resume from a training checkpoint.")
        check_resume(ckpt, args, action_stats, len(loader), data_fingerprint)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        global_step = int(ckpt.get("global_step", (start_epoch - 1) * len(loader)))
        if main_rank:
            print(f"[CleanJepa H-JEPA] resumed from {args.resume} (next epoch={start_epoch}, step={global_step})")

    if args.compile != "none":
        model.level1.encoder = maybe_compile(model.level1.encoder, mode=args.compile)
        model.level1.predictor = maybe_compile(model.level1.predictor, mode=args.compile)

    step_module: nn.Module = HJEPAStep(
        model,
        rollout_steps=args.rollout_steps,
        rollout_weight=args.rollout_weight,
        sparse_level1=args.sparse_level1,
        reg_fns=reg_fns,
        reg_weights=reg_weights,
        distributed=world_size > 1,
    )
    if world_size > 1:
        step_module = DDP(step_module, device_ids=[device.index] if device.type == "cuda" else None)

    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir is not None and main_rank:
        prepare_save_dir(save_dir, args.resume, global_step)

    if main_rank:
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"[CleanJepa H-JEPA] levels={model.num_levels} strides={args.strides} windows={args.windows} "
            f"req_steps={req_steps} params={n_params / 1e6:.2f}M samples={len(dataset)} device={device}"
        )

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            epoch_seed = seed_epoch(args.seed + rank, epoch)
            if isinstance(sampler, DistributedSampler):
                sampler.set_epoch(epoch)
            else:
                sampler.generator.manual_seed(epoch_seed)

            model.train()
            t0 = time.perf_counter()
            running: dict[str, float] = {}
            steps_in_epoch = 0

            for batch in loader:
                pixels = batch["pixels"].to(device, non_blocking=True)
                if pixels.dtype == torch.uint8:
                    pixels = gpu_normalize_pixels(pixels, img_size=args.img_size)
                actions = batch["action"].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with autocast_context(device, amp_dtype, enabled=use_amp):
                    loss, stats = step_module(pixels, actions)
                if not math.isfinite(float(loss.item())):
                    raise RuntimeError(f"Non-finite loss {loss.item()} at epoch {epoch}, step {global_step + 1}")
                loss.backward()
                if args.grad_clip > 0:
                    if args.grad_clip_per_level:
                        for group in optimizer.param_groups:
                            params = [p for p in group["params"] if p.grad is not None]
                            if params:
                                nn.utils.clip_grad_norm_(params, args.grad_clip)
                    else:
                        nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                scheduler.step()
                global_step += 1
                steps_in_epoch += 1

                running["loss"] = running.get("loss", 0.0) + float(loss.item())
                for k, v in stats.items():
                    running[k] = running.get(k, 0.0) + float(v.item())

                if main_rank and args.log_every > 0 and global_step % args.log_every == 0:
                    print(
                        f"epoch {epoch:03d} | step {global_step:06d} | loss {loss.item():.4f} | "
                        f"l1 {stats['loss_l1'].item():.4f} | l2 {stats['loss_l2'].item():.4f}"
                    )

            val_metrics = (
                validate(
                    model,
                    val_loader,
                    args.rollout_steps,
                    args.rollout_weight,
                    args.img_size,
                    device,
                    (use_amp, amp_dtype),
                    args.val_batches,
                )
                if val_loader is not None and main_rank
                else {}
            )
            if main_rank:
                dt = time.perf_counter() - t0
                row: dict[str, object] = {
                    "epoch": epoch,
                    "step": global_step,
                    "seconds": round(dt, 3),
                    **{k: v / max(1, steps_in_epoch) for k, v in running.items()},
                    **val_metrics,
                }
                summary = f"[CleanJepa H-JEPA] epoch {epoch:03d}/{args.epochs:03d} | loss={row['loss']:.4f}"
                if "val_pred_loss_l1" in val_metrics:
                    summary += f" | val_l1={val_metrics['val_pred_loss_l1']:.4f} | val_l2={val_metrics['val_pred_loss_l2']:.4f}"
                print(f"{summary} | {dt:.1f}s")
                if save_dir is not None:
                    append_jsonl(save_dir / "metrics.jsonl", row)
                    save_world_model(
                        save_dir / f"epoch_{epoch:02d}.pt",
                        model,
                        vars(args),
                        action_stats,
                        optimizer=optimizer,
                        epoch=epoch,
                        global_step=global_step,
                        provenance=provenance,
                        data_fingerprint=data_fingerprint,
                        extra={"scheduler": scheduler.state_dict(), "steps_per_epoch": len(loader)},
                    )
                    if args.keep_last > 0:
                        prune_checkpoints(save_dir, keep_last=args.keep_last)

        if save_dir is not None and main_rank:
            export_pretrained_bundle(
                model, save_dir, vars(args), kind="world_model", subdir="pretrained",
                metadata={"action_stats": action_stats, "data_fingerprint": data_fingerprint},
            )  # fmt: skip
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
