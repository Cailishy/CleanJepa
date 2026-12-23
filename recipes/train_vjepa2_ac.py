"""Single-file V-JEPA 2-AC recipe: an action-conditioned predictor on a frozen encoder.

Follows the action-conditioned post-training of V-JEPA 2 (Assran et al., 2025; official code
facebookresearch/vjepa2, `app/vjepa_droid/train.py` with `configs/train/vitg16/droid-256px-8f.yaml`):
  - A frozen encoder maps every frame of a clip to N patch tokens, layer-normed (normalize_reps).
  - `ACPredictor` (cleanjepa.models.ac_predictor) interleaves one action token per frame with the
    patch tokens and attends block-causally over frames, with 3D RoPE.
  - Loss = teacher-forcing L1 + rollout L1 (loss_exp = 1): the predictor predicts all T - 1 next
    frames from the true frames in one pass, and separately rolls out `auto_steps` frames from the
    first frame, feeding its own predictions back (auto_steps = 2 in the official config).
  - AdamW (betas 0.9/0.999, weight decay 0.04, none on biases and norms), and a warmup-stable-decay
    LR: linear from 7.5e-5 to 4.25e-4 over the first 15/315 of training, constant, then linear to 0
    over the last 15/315. No gradient clipping.
  - Planning: CEM over action sequences with the L1 energy between the final predicted tokens and
    the goal frame's tokens (`VJEPA2ACWorldModel.goal_cost`), through `build_planner`.

Frozen encoders (--encoder):
  - vjepa: a `VideoViTEncoder`, from the EMA target (or the online encoder, for objectives without
    one) of a `recipes/pretrain_video.py` checkpoint with --encoder-ckpt. Each frame is repeated over one tubelet, as the official code does with the
    V-JEPA 2 encoder; the positional embedding of the first tubelet slot is kept.
  - vit: the `ViTEncoder` of a `recipes/train_wm.py` checkpoint, its patch tokens before the projector.
  - dinov2: a frozen DINOv2 backbone from torch.hub (`FrozenDINOv2Encoder`).
Without --encoder-ckpt, vjepa and vit are randomly initialized and frozen (for tests and ablations).

Differences from the official code:
  - Encoder: a small CleanJepa encoder (or DINOv2) instead of the pretrained V-JEPA 2 ViT-g, and a
    much smaller predictor (official: width 1024, depth 24, 16 heads).
  - No end-effector state tokens: `ACPredictor` supports them (state_dim > 0), but the toy world and
    the LeWM HDF5 files have no proprioception that the planners could roll forward. The official
    planner integrates the pose with the planned arm actions instead.
  - RoPE pairs share one frequency; the official code tiles frequencies across pairs, a bug it keeps
    for compatibility with the released weights.
  - CEM uses `CEMSolver` (fixed elites mean and std, no momentum, Gaussian samples) instead of the
    official momentum CEM with per-axis action limits and a gripper dimension.
  - No extrinsics tokens, data augmentation, activation checkpointing, or multi-GPU training.
  - Data: HDF5 trajectories at a fixed frameskip instead of DROID videos at 4 fps; actions are the
    dataset's (normalized) actions, not end-effector deltas.

--data is a local HDF5 file or <owner>/<repo>/<file> of a Hugging Face dataset (`resolve_data`).
--plan-episodes plans in the toy square world (`cleanjepa.worlds.toy`) after training, so it needs
toy-world data (the HDF5 attribute `world` is `cleanjepa.toy`).

Examples:
  python recipes/train_vjepa.py --data CleanJepa/toy-square/toy.h5 --frameskip 1 --img-size 16 \
      --patch-size 4 --save-dir runs/vjepa_toy
  python recipes/train_vjepa2_ac.py --data CleanJepa/toy-square/toy.h5 --frameskip 1 --encoder vjepa \
      --encoder-ckpt runs/vjepa_toy/vjepa_epoch_10.pt --save-dir runs/vjepa2_ac --plan-episodes 64
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, RandomSampler

from cleanjepa import (
    ACPredictor,
    FrozenDINOv2Encoder,
    VideoViTEncoder,
    ViTEncoder,
    VJEPA2ACWorldModel,
    build_planner,
    enable_determinism,
    enable_fast_math,
    eval_mode,
    file_fingerprint,
    gpu_normalize_pixels,
    load_world_model,
    make_adamw,
    maybe_compile,
    run_metadata,
)
from cleanjepa import build_encoder as build_registered_encoder
from cleanjepa.data import HDF5TrajectoryDataset, episode_groups, resolve_data, split_episodes
from cleanjepa.training import (
    append_jsonl,
    autocast_context,
    export_pretrained_bundle,
    make_grad_scaler,
    prepare_save_dir,
    resolve_amp,
    resume_mismatches,
    seed_epoch,
)
from cleanjepa.worlds.toy import render, step

CHECKPOINT_FORMAT = "cleanjepa.vjepa2_ac/v1"
# Settings that may differ on resume because they do not change the experiment. A moved encoder
# checkpoint is compared by its fingerprint instead of its path.
RESUME_FREE_ARGS = {
    "data", "encoder_ckpt", "num_workers", "compile", "save_dir", "resume", "log_every", "deterministic",
    "val_batches", "plan_episodes", "plan_horizon", "plan_samples", "plan_iters", "planner",
}  # fmt: skip
# Values that checkpoints saved before a setting existed were trained with.
LEGACY_ARGS: dict[str, object] = {"val_group_key": ""}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="V-JEPA 2-AC: action-conditioned predictor on a frozen encoder.")
    p.add_argument("--data", type=str, required=True,
                   help="HDF5 trajectory file: a local path or <owner>/<repo>/<file> of a Hugging Face dataset.")
    p.add_argument("--num-frames", type=int, default=4, help="Clip length T; the rollout context is T - 1 frames.")
    p.add_argument("--frameskip", type=int, default=5)
    p.add_argument("--val-fraction", type=float, default=0.1,
                   help="Share of episodes (or of --val-group-key groups) held out for validation (0 = none).")
    p.add_argument("--val-split-seed", type=int, default=0)
    p.add_argument("--val-group-key", type=str, default="",
                   help="Hold out whole groups of episodes that start alike in this column (e.g. state, for the "
                        "replays of one demonstration in LeWM's Push-T file); empty: every episode alone.")  # fmt: skip
    p.add_argument("--val-batches", type=int, default=20)
    # Frozen encoder
    p.add_argument("--encoder", choices=["vjepa", "vit", "dinov2"], default="vjepa")
    p.add_argument("--encoder-ckpt", type=str, default=None, help="pretrain_video.py (vjepa) or train_wm.py (vit) checkpoint.")
    p.add_argument("--dinov2-model", type=str, default="dinov2_vits14")
    p.add_argument("--img-size", type=int, default=224, help="Random or DINOv2 encoders.")
    p.add_argument("--patch-size", type=int, default=14, help="Random encoders.")
    p.add_argument("--tubelet-size", type=int, default=2, help="Random vjepa encoder.")
    p.add_argument("--enc-dim", type=int, default=192, help="Random encoder width.")
    p.add_argument("--enc-depth", type=int, default=6, help="Random encoder depth.")
    p.add_argument("--enc-heads", type=int, default=3, help="Random encoder heads.")
    # Predictor and loss
    p.add_argument("--pred-dim", type=int, default=192)
    p.add_argument("--pred-depth", type=int, default=6)
    p.add_argument("--pred-heads", type=int, default=4)
    p.add_argument("--auto-steps", type=int, default=2, help="Rollout steps of the rollout loss (official: 2).")
    p.add_argument("--loss-exp", type=float, default=1.0, help="|error|^p / p; 1 = L1 (official).")
    p.add_argument("--no-normalize-reps", action="store_true", help="Skip the layer norm of tokens and predictions.")
    # Optimization and runtime
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=4.25e-4)
    p.add_argument("--start-lr", type=float, default=7.5e-5)
    p.add_argument("--final-lr", type=float, default=0.0)
    p.add_argument("--warmup-frac", type=float, default=15 / 315)
    p.add_argument("--anneal-frac", type=float, default=15 / 315)
    p.add_argument("--weight-decay", type=float, default=0.04)
    p.add_argument("--amp", choices=["none", "bf16", "fp16"], default="none")
    p.add_argument("--compile", choices=["none", "default", "reduce-overhead"], default="none")
    p.add_argument("--seed", type=int, default=239)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--save-dir", type=str, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--log-every", type=int, default=50)
    # Planning check in the toy world after training (toy-world data only)
    p.add_argument("--plan-episodes", type=int, default=0, help="Toy-world tasks to plan and execute after training.")
    p.add_argument("--plan-horizon", type=int, default=3)
    p.add_argument("--plan-samples", type=int, default=300)
    p.add_argument("--plan-iters", type=int, default=10)
    p.add_argument("--planner", choices=["cem", "mppi", "grad"], default="cem")
    args = p.parse_args(argv)

    if args.num_frames < 2 or not 1 <= args.auto_steps <= args.num_frames - 1:
        raise SystemExit(f"Need --num-frames >= 2 and 1 <= --auto-steps <= num_frames - 1, got {args.num_frames}, {args.auto_steps}.")
    if args.plan_episodes and args.frameskip != 1:
        raise SystemExit("--plan-episodes executes one toy-world step per model step and needs --frameskip 1.")
    if args.encoder_ckpt and args.encoder == "dinov2":
        raise SystemExit("--encoder-ckpt loads vjepa or vit encoders; dinov2 comes from torch.hub.")
    return args


def build_encoder(args: argparse.Namespace) -> nn.Module:
    """Frozen frame encoder; sets args.img_size to the size it expects."""
    if args.encoder == "dinov2":
        return FrozenDINOv2Encoder(model_name=args.dinov2_model, img_size=args.img_size)
    if args.encoder == "vit":
        if args.encoder_ckpt:
            wm, cfg, _ = load_world_model(args.encoder_ckpt)
            args.img_size = cfg["img_size"]
            return wm.encoder
        return ViTEncoder(args.img_size, args.patch_size, embed_dim=args.enc_dim, depth=args.enc_depth, heads=args.enc_heads)
    if args.encoder_ckpt:
        ckpt = torch.load(args.encoder_ckpt, map_location="cpu")
        cfg = dict(ckpt["config"]["encoder"])
        args.img_size = cfg["img_size"]
        # Single frames fill one tubelet slot, so the encoder is rebuilt with one temporal position.
        enc = build_registered_encoder({**cfg, "encoder": "video_vit", "num_frames": cfg["tubelet_size"]})
        state = dict(ckpt.get("target") or ckpt["encoder"])
        if "pos_embed" in state:  # Learned or sincos: keep the positional embedding of the first slot.
            state["pos_embed"] = state["pos_embed"][:, : enc.num_tokens]
        enc.load_state_dict(state)
        return enc
    return VideoViTEncoder(args.tubelet_size, args.img_size, args.patch_size, args.tubelet_size,
                           embed_dim=args.enc_dim, depth=args.enc_depth, heads=args.enc_heads)  # fmt: skip


def encoder_config(encoder: nn.Module) -> dict[str, object]:
    """Resolved config for the frozen encoder, stored in checkpoints for generic loading."""
    if isinstance(encoder, VideoViTEncoder):
        blocks = encoder.blocks
        return {
            "name": "video_vit",
            "num_frames": int(encoder.t_grid * encoder.tubelet_size),
            "img_size": int(encoder.h_grid * encoder.patch_size),
            "patch_size": int(encoder.patch_size),
            "tubelet_size": int(encoder.tubelet_size),
            "in_chans": int(encoder.tubelet_embed.in_channels),
            "embed_dim": int(encoder.embed_dim),
            "depth": len(blocks),
            "heads": int(encoder.heads),
            "mlp_ratio": (
                float(blocks[0].mlp[0].out_features) / float(encoder.embed_dim) if blocks else 4.0
            ),
            "pos_embed_type": str(encoder.pos_embed_type),
            "norm_eps": float(encoder.norm_eps),
            "uniform_power": bool(encoder.uniform_power),
            "rope_theta": float(encoder.rope_theta),
            "num_register_tokens": int(encoder.num_register_tokens),
            "use_triton_rope": bool(encoder.use_triton_rope),
        }
    if isinstance(encoder, ViTEncoder):
        blocks = encoder.blocks
        return {
            "name": "vit",
            "img_size": int(encoder.img_size),
            "patch_size": int(encoder.patch_size),
            "in_chans": int(encoder.patch_embed.in_channels),
            "embed_dim": int(encoder.embed_dim),
            "depth": len(blocks),
            "heads": int(blocks[0].heads) if blocks else 1,
            "mlp_ratio": (
                float(blocks[0].mlp[0].out_features) / float(encoder.embed_dim) if blocks else 4.0
            ),
            "use_cls_token": bool(encoder.use_cls_token),
            "pos_embed_type": str(encoder.pos_embed_type),
            "norm_eps": float(encoder.norm_eps),
            "num_register_tokens": int(encoder.num_register_tokens),
        }
    if isinstance(encoder, FrozenDINOv2Encoder):
        return {
            "name": "dinov2",
            "dinov2_model": str(encoder.model_name),
            "img_size": int(encoder.img_size),
        }
    raise TypeError(f"Unsupported V-JEPA 2-AC encoder {type(encoder).__name__}.")


def predictor_config(
    encoder: nn.Module, action_dim: int, args: argparse.Namespace, predictor: ACPredictor
) -> dict[str, object]:
    """Resolved config for the ACPredictor, stored in checkpoints and the v2 predictor bundle."""
    grid = (encoder.h_grid, encoder.w_grid) if isinstance(encoder, VideoViTEncoder) else encoder.grid_size
    return {
        "name": "ac",
        "embed_dim": int(encoder.embed_dim),
        "action_dim": int(action_dim),
        "grid_size": list(grid) if isinstance(grid, tuple) else int(grid),
        "state_dim": 0,
        "pred_dim": int(args.pred_dim),
        "depth": int(args.pred_depth),
        "heads": int(args.pred_heads),
        "mlp_ratio": 4.0,
        "rope_layout": str(getattr(predictor, "rope_layout", "interleaved")),
    }


def wsd_lambda(total_steps: int, warmup_steps: int, anneal_steps: int, start: float, final: float):
    """Warmup-stable-decay LR multiplier for LambdaLR, as the official WSDSchedule (LR of step s + 1)."""

    def f(i: int) -> float:
        s = i + 1
        if s < warmup_steps:
            return start + (1.0 - start) * s / max(1, warmup_steps)
        if s < total_steps - anneal_steps:
            return 1.0
        return 1.0 + (final - 1.0) * (s - (total_steps - anneal_steps)) / max(1, anneal_steps)

    return f


def ac_losses(
    model: VJEPA2ACWorldModel, h: torch.Tensor, actions: torch.Tensor, auto_steps: int, loss_exp: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Teacher-forcing and rollout losses of one clip batch.

    Args:
        model: World model.
        h: (B, T, N, D) target tokens of frames 0..T-1.
        actions: (B, T, A) actions, actions[:, t] moving frame t to t + 1.
        auto_steps: Rollout length R <= T - 1 of the rollout loss.
        loss_exp: Exponent p of the loss mean(|error|^p) / p.

    Returns:
        (teacher-forcing loss, rollout loss), FP32 scalars.
    """
    T = h.size(1)
    z_tf = model.predict(h[:, :-1], actions[:, : T - 1])  # (B, T - 1, N, D): frames 1..T-1 from true frames.
    # The rollout starts from the true frame 0 and the teacher-forced frame 1, then feeds back its own frames.
    z = torch.cat([h[:, :1], z_tf[:, :1]], dim=1)
    for n in range(1, auto_steps):
        z = torch.cat([z, model.predict(z, actions[:, : n + 1])[:, -1:]], dim=1)
    z_ar = z[:, 1:]  # (B, R, N, D): frames 1..R

    def loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return (pred.float() - target.float()).abs().pow(loss_exp).mean() / loss_exp

    return loss(z_tf, h[:, 1:]), loss(z_ar, h[:, 1 : 1 + z_ar.size(1)])


def prepare_pixels(pixels: torch.Tensor, args: argparse.Namespace) -> torch.Tensor:
    """Normalize a (B, T, C, H, W) batch on its device the way the frozen encoder was trained."""
    if pixels.dtype == torch.uint8:
        return gpu_normalize_pixels(pixels, img_size=args.img_size)
    return pixels  # HDF5 floats on CPU are already normalized by the dataset.


@torch.no_grad()
def validate(model: VJEPA2ACWorldModel, loader: DataLoader, args: argparse.Namespace, device: torch.device, amp) -> dict[str, float]:
    """Held-out teacher-forcing and rollout losses, and the loss of copying the last frame.

    Means over the clips in the first `args.val_batches` batches, each batch weighted by its clip count.
    """
    totals: dict[str, float] = {}
    batches = clips = 0
    with eval_mode(model):
        for batch in loader:
            if batches >= args.val_batches:
                break
            pixels = prepare_pixels(batch["pixels"].to(device), args)
            actions = batch["action"].to(device)
            with autocast_context(device, amp[1], enabled=amp[0]):
                h = model.encode_pixels(pixels)
                tf, ar = ac_losses(model, h, actions, args.auto_steps, args.loss_exp)
            copy = (h[:, :-1].float() - h[:, 1:].float()).abs().pow(args.loss_exp).mean() / args.loss_exp
            for k, v in (("val_tf_loss", tf), ("val_rollout_loss", ar), ("val_copy_loss", copy)):
                totals[k] = totals.get(k, 0.0) + v.item() * pixels.size(0)
            batches += 1
            clips += pixels.size(0)
    return {k: v / max(clips, 1) for k, v in totals.items()}


def toy_world(path: str) -> dict[str, float]:
    """The toy square world that wrote `path`: its `step_size` and frame `size` (HDF5 attributes).

    Raises:
        SystemExit: The file is not toy-world data, so plans cannot run in `cleanjepa.worlds.toy`.
    """
    import h5py

    with h5py.File(path, "r") as f:
        if f.attrs.get("world") != "cleanjepa.toy":
            raise SystemExit("--plan-episodes plans in the toy square world and needs its data (CleanJepa/toy-square/toy.h5).")
        return {"step_size": float(f.attrs["step_size"]), "size": int(f.attrs["size"])}


@torch.no_grad()
def plan_toy(
    model: VJEPA2ACWorldModel,
    args: argparse.Namespace,
    world: dict[str, float],
    action_stats: tuple[torch.Tensor, torch.Tensor],
    device: torch.device,
) -> dict[str, float]:
    """Plan open-loop from a start frame to a goal frame in the toy world, then execute the plan.

    Each task starts at a uniform position and walks `plan_horizon` uniform random actions, so its
    goal is reachable in `plan_horizon` steps. Planned actions are normalized like the training
    actions and are mapped back with the dataset's `action_stats` (mean, std) before they run.

    Returns the mean per-axis distance |pos_final - pos_goal| of the executed plans and of doing
    nothing (zero actions), in units of the [0, 1] world.
    """
    g = torch.Generator().manual_seed(args.val_split_seed + 2_000_003)
    E, K, step_size = args.plan_episodes, args.plan_horizon, world["step_size"]
    pos = [torch.rand(E, 2, generator=g)]
    walk = torch.rand(E, K, 2, generator=g) * 2 - 1
    for t in range(K):
        pos.append(step(pos[-1], walk[:, t], step_size))
    pos = torch.stack(pos, dim=1)  # (E, K + 1, 2)
    # Frames as the dataset stores them (uint8 at its size), resized and normalized like a batch.
    pixels = prepare_pixels(render(pos, world["size"], dtype=torch.uint8).to(device), args)  # (E, K + 1, 3, H, W)
    planner = build_planner(args.planner, model, K, args.plan_samples, args.plan_iters)
    plans = torch.cat([
        planner.plan(pixels[i : i + 16, :1], pixels[i : i + 16, -1:], action_dim=2).cpu()
        for i in range(0, E, 16)
    ])  # fmt: skip
    mean, std = action_stats
    final = pos[:, 0]
    for t in range(K):
        final = step(final, plans[:, t] * std + mean, step_size)
    goal = pos[:, -1]
    return {"plan_error": (final - goal).abs().mean().item(), "noop_error": (pos[:, 0] - goal).abs().mean().item()}


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    if args.deterministic:
        enable_determinism()
    else:
        enable_fast_math()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype, use_scaler = resolve_amp(args.amp, device)

    encoder = build_encoder(args)  # Resolves args.img_size before the datasets are built.
    encoder_fingerprint = file_fingerprint(args.encoder_ckpt) if args.encoder_ckpt else None

    val_dataset = None
    data_path, data_source = resolve_data(args.data)
    hdf5 = {"num_steps": args.num_frames, "frameskip": args.frameskip, "img_size": args.img_size,
            "return_uint8": device.type == "cuda"}  # fmt: skip
    dataset = HDF5TrajectoryDataset(data_path, **hdf5)
    if args.val_fraction > 0:
        groups = episode_groups(data_path, args.val_group_key) if args.val_group_key else None
        train_eps, val_eps = split_episodes(dataset.all_episodes, args.val_fraction, args.val_split_seed, groups)
        dataset = HDF5TrajectoryDataset(data_path, episodes=train_eps, **hdf5)
        val_dataset = HDF5TrajectoryDataset(data_path, episodes=val_eps, **hdf5)
    action_dim = dataset.action_dim
    toy = toy_world(data_path) if args.plan_episodes else None
    data_fingerprint = file_fingerprint(data_path)
    provenance = {**run_metadata(), "data_source": data_source}

    shuffle_rng = torch.Generator()
    loader = DataLoader(dataset, batch_size=args.batch_size, sampler=RandomSampler(dataset, generator=shuffle_rng),
                        generator=torch.Generator(), drop_last=True, num_workers=args.num_workers,
                        pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0)  # fmt: skip
    if len(loader) == 0:
        raise SystemExit(f"--batch-size {args.batch_size} is larger than the dataset ({len(dataset)} clips).")
    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    grid = (encoder.h_grid, encoder.w_grid) if isinstance(encoder, VideoViTEncoder) else encoder.grid_size
    predictor = ACPredictor(encoder.embed_dim, action_dim, grid, pred_dim=args.pred_dim, depth=args.pred_depth,
                            heads=args.pred_heads)  # fmt: skip
    model = VJEPA2ACWorldModel(encoder, predictor, history_size=args.num_frames - 1,
                               normalize_reps=not args.no_normalize_reps).to(device)  # fmt: skip
    predictor_cfg = predictor_config(encoder, action_dim, args, predictor)
    model_config = {
        "arch": "vjepa2_ac",
        "encoder": encoder_config(encoder),
        "predictor": predictor_cfg,
        "history_size": int(model.history_size),
        "normalize_reps": bool(model.normalize_reps),
    }
    action_stats = {"mean": dataset.act_mean, "std": dataset.act_std}

    params = [p for p in model.predictor.parameters()]
    groups = [
        {"params": [p for n, p in model.predictor.named_parameters() if not n.endswith("bias") and p.ndim > 1]},
        {"params": [p for n, p in model.predictor.named_parameters() if n.endswith("bias") or p.ndim <= 1], "weight_decay": 0.0},
    ]
    optimizer = make_adamw(groups, lr=args.lr, weight_decay=args.weight_decay, device=device)
    total_steps = args.epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, wsd_lambda(
        total_steps, int(args.warmup_frac * total_steps), int(args.anneal_frac * total_steps),
        args.start_lr / args.lr, args.final_lr / args.lr))  # fmt: skip
    scaler = make_grad_scaler(use_scaler)

    start_epoch, global_step = 1, 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        if ckpt.get("format") != CHECKPOINT_FORMAT:
            raise SystemExit(f"--resume: expected a {CHECKPOINT_FORMAT} checkpoint, got {ckpt.get('format')!r}.")
        changed = resume_mismatches(ckpt["args"], vars(args), free=RESUME_FREE_ARGS, legacy=LEGACY_ARGS)
        if changed:
            key, saved, current = changed[0]
            raise SystemExit(f"--resume mismatch: checkpoint has {key}={saved!r}, but this run has {key}={current!r}.")
        for name, saved, current in (("dataset file", ckpt["data_fingerprint"], data_fingerprint),
                                     ("encoder checkpoint", ckpt["encoder_fingerprint"], encoder_fingerprint),
                                     ("steps per epoch", ckpt["steps_per_epoch"], len(loader))):  # fmt: skip
            if saved != current:
                raise SystemExit(f"--resume mismatch: the {name} changed ({saved} != {current}).")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if scaler is not None and "scaler" in ckpt:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch, global_step = ckpt["epoch"] + 1, ckpt["global_step"]
        print(f"[CleanJepa] resumed from {args.resume} (next epoch={start_epoch}, global_step={global_step})")

    if args.compile != "none":
        # After --resume, so the checkpoint keys carry no `_orig_mod.` prefix.
        model.predictor = maybe_compile(model.predictor, mode=args.compile)

    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir is not None:
        prepare_save_dir(save_dir, args.resume, global_step)
        append_jsonl(save_dir / "runs.jsonl", {"start_step": global_step, "args": vars(args), "data_fingerprint": data_fingerprint,
                                               "encoder_fingerprint": encoder_fingerprint, **provenance})  # fmt: skip
    metrics_path = save_dir / "metrics.jsonl" if save_dir is not None else None
    n_params = sum(p.numel() for p in params) / 1e6
    print(f"[CleanJepa] device={device} amp={args.amp} encoder={args.encoder} predictor_params={n_params:.2f}M "
          f"tokens_per_frame={predictor.num_tokens} steps={total_steps}")  # fmt: skip

    for epoch in range(start_epoch, args.epochs + 1):
        seed_epoch(args.seed, epoch, shuffle_rng)  # Resume repeats the same shuffling as an unbroken run.
        model.train()
        t0 = time.time()
        for batch_idx, batch in enumerate(loader, start=1):
            pixels = prepare_pixels(batch["pixels"].to(device, non_blocking=True), args)
            actions = batch["action"].to(device, non_blocking=True)
            with autocast_context(device, amp_dtype, enabled=use_amp):
                h = model.encode_pixels(pixels)  # (B, T, N, D), no gradient: the encoder is frozen.
                tf_loss, ar_loss = ac_losses(model, h, actions, args.auto_steps, args.loss_exp)
                loss = tf_loss + ar_loss

            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            lr_used = scheduler.get_last_lr()[0]
            scheduler.step()
            global_step += 1

            if batch_idx % args.log_every == 0 or batch_idx == len(loader):
                print(f"epoch {epoch:02d}/{args.epochs} step {batch_idx:04d}/{len(loader)} | loss={loss.item():.4f} "
                      f"tf={tf_loss.item():.4f} rollout={ar_loss.item():.4f} lr={lr_used:.2e}")  # fmt: skip
                if metrics_path is not None:
                    append_jsonl(metrics_path, {"epoch": epoch, "step": global_step, "loss": round(loss.item(), 6),
                                                "tf_loss": round(tf_loss.item(), 6), "rollout_loss": round(ar_loss.item(), 6),
                                                "lr": lr_used})  # fmt: skip

        summary = f"epoch {epoch:02d} done in {time.time() - t0:.1f}s"
        if val_loader is not None:
            val = validate(model, val_loader, args, device, (use_amp, amp_dtype))
            summary += " | " + " ".join(f"{k}={v:.4f}" for k, v in val.items())
            if metrics_path is not None:
                append_jsonl(metrics_path, {"epoch": epoch, "step": global_step, **{k: round(v, 6) for k, v in val.items()}})
        print(summary)

        if save_dir is not None:
            payload = {
                "format": CHECKPOINT_FORMAT,
                "action_dim": int(model.action_dim),
                "model": {k.replace("._orig_mod.", "."): v for k, v in model.state_dict().items()},
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "args": vars(args),
                "data_fingerprint": data_fingerprint, "encoder_fingerprint": encoder_fingerprint,
                "provenance": provenance, "steps_per_epoch": len(loader), "epoch": epoch, "global_step": global_step,
                "model_config": model_config, "action_stats": action_stats,
            }  # fmt: skip
            if scaler is not None:
                payload["scaler"] = scaler.state_dict()
            torch.save(payload, save_dir / f"epoch_{epoch:02d}.pt")

    if save_dir is not None:
        export_pretrained_bundle(
            model.predictor, save_dir, predictor_cfg, kind="predictor", subdir="pretrained",
            metadata={
                "encoder": args.encoder,
                "num_frames": args.num_frames,
                "frameskip": args.frameskip,
                "data_fingerprint": data_fingerprint,
                "encoder_fingerprint": encoder_fingerprint,
                "action_stats": {"mean": dataset.act_mean, "std": dataset.act_std},
            },
        )  # fmt: skip

    if args.plan_episodes:
        result = plan_toy(model, args, toy, (dataset.act_mean, dataset.act_std), device)
        print("[CleanJepa] toy planning: " + " ".join(f"{k}={v:.4f}" for k, v in result.items()))
        if metrics_path is not None:
            append_jsonl(metrics_path, {"step": global_step, "planner": args.planner, **result})


if __name__ == "__main__":
    main()
