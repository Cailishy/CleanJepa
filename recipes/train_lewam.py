"""Train LeWAM (`cleanjepa.models.LeWAM`): a JEPA world model and goal-conditioned policy in one network.

LeWAM (Fu, Siebert, Halicki, Balestriero 2026, arXiv:2610.12818; official code
https://github.com/MinghaoFu/lewam). Each sample is a start frame of an episode with

  - its history: `--history-size` frames spaced `--history-stride` apart, the newest being the start
    frame (frames before the episode start repeat its first frame and are masked as padding);
  - the next `--num-actions-pred` actions (zero and masked past the episode's last frame);
  - the next `--num-states-pred` frames, one every `--frameskip` steps (clamped to the last frame and
    masked past it);
  - for `--goal-type sampled`, a goal frame h ~ U{1..h_max} model steps ahead (clamped to the last
    frame) and the horizon h / h_max; for `terminal`, the episode's last frame.

All frames go through the encoder in one batch. The loss is
`w_act * policy loss + w_dyn * dynamics loss + w_reg * SIGReg`, where SIGReg is averaged over the
latent groups (each history frame, each predicted state, the goal), as in the official default.
The learning rate warms up linearly for `--warmup-epochs` and then follows a cosine to 0, stepped
once per epoch as in the official code.

Presets: `gr` (goal reaching, the defaults: sampled goals, history spaced `--frameskip` apart) and `tc`
(task completion / behavior cloning: no goal, every-frame history), with the official epochs, batch
sizes, and learning rates.

  python recipes/train_lewam.py --data /path/to/pusht.h5 --preset gr --save-dir runs/lewam_pusht
  python recipes/train_lewam.py --data CleanJepa/grid9-l1-maze/grid_l1.h5 --preset gr --frameskip 1 \\
      --img-size 72 --patch-size 8 --save-dir runs/lewam_grid9_l1
  python recipes/eval_plan.py --env grid9-l1 --ckpt runs/lewam_grid9_l1/epoch_50.pt --planner lewam

Remaining differences from the official code:

- Encoder: CleanJepa's `ViTEncoder` (CLS token) with the BatchNorm projector, i.e. the official `vit`
  backbone built from CleanJepa's ViT rather than the Hugging Face one. The official default
  `resnet18dp` (ResNet18 with GroupNorm, a 202-pixel random crop, and a 32-keypoint spatial softmax)
  and the frozen DINOv3 backbone are not ported.
- One camera view: no multi-view tokens, view embeddings, or per-view goals.
- Validation holds out whole episodes (`--val-fraction`), or whole `--val-group-key` groups such as the
  noisy replays of one demonstration; the official code holds out 10% of the start
  frames of the same episodes. A checkpoint is written every epoch; there is no `lewam_best.pt`.
- SIGReg: the grouped form only, with one draw of random projections shared by all groups in a step
  (the official code draws per group), computed in FP32 under AMP. No `sigreg_proj_dim` projection
  (official default 0).
- Not ported (all off by default in the official config): the inverse-dynamics auxiliary head
  (`w_idm`), per-group learning rates, the `zstd_floor` collapse stop, encoder activation
  checkpointing, and `terminal_state=success` (episodes end at their last frame).
- Actions are normalized as in the official code (mean and unbiased std over rows without NaN,
  std 1 for constant dimensions) but kept in float32 (official: float16); a NaN action becomes 0.
- Goal horizons come from a generator seeded by (epoch seed, sample index), not a worker's global RNG,
  so a resumed run draws the same goals.
- The last short batch of an epoch is dropped; frames are resized to `--img-size`.
- Data: CleanJepa / stable-worldmodel HDF5 files with `episode_idx` (or `ep_idx`) and `step_idx`
  columns, read directly (no decompressed copy).
"""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler

from cleanjepa import (
    LeWAM,
    SIGReg,
    ViTEncoder,
    enable_determinism,
    enable_fast_math,
    eval_mode,
    file_fingerprint,
    gpu_normalize_pixels,
    make_adamw,
    maybe_compile,
    run_metadata,
)
from cleanjepa.checkpoint import check_format, save_world_model
from cleanjepa.data import episode_groups, resolve_data, split_episodes
from cleanjepa.training import (
    append_jsonl,
    autocast_context,
    export_pretrained_bundle,
    prepare_save_dir,
    resolve_amp,
    seed_epoch,
    validate_parser_choices,
    validate_world_model_resume,
)

# Settings that may differ on resume because they do not change the experiment.
RESUME_FREE_ARGS = {"data", "num_workers", "compile", "save_dir", "resume", "log_every", "deterministic", "val_batches",
                    "preset"}  # fmt: skip
# Values that checkpoints saved before a setting existed were trained with.
LEGACY_ARGS: dict[str, object] = {"val_group_key": ""}
PRESETS: dict[str, dict[str, object]] = {
    # Goal reaching: goals sampled up to h_max model steps ahead, history spaced one model step apart.
    "gr": {"goal_type": "sampled", "history_stride": None, "epochs": 50, "warmup_epochs": 5, "batch_size": 128,
           "lr": 1.5e-4},
    # Task completion: goal-blind behavior cloning with an every-frame history.
    "tc": {"goal_type": "none", "history_stride": 1, "epochs": 120, "warmup_epochs": 10, "batch_size": 64,
           "lr": 1e-4},
}  # fmt: skip


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train LeWAM (world model and policy in one JEPA).")
    p.add_argument("--preset", choices=sorted(PRESETS), default=None, help="Official protocol defaults; flags override.")
    # Data
    p.add_argument("--data", type=str, required=True, help="HDF5 file: a local path or <owner>/<repo>/<file> on the Hub.")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--frameskip", type=int, default=5, help="Environment steps per model step.")
    p.add_argument("--val-fraction", type=float, default=0.1, help="Share of episodes (or of --val-group-key groups) held out (0 = none).")
    p.add_argument("--val-split-seed", type=int, default=0)
    p.add_argument("--val-group-key", type=str, default="",
                   help="Hold out whole groups of episodes that start alike in this column (e.g. state, for the "
                        "replays of one demonstration in LeWM's Push-T file); empty: every episode alone.")  # fmt: skip
    p.add_argument("--val-batches", type=int, default=20)
    # Encoder (ViT, CLS token)
    p.add_argument("--patch-size", type=int, default=14)
    p.add_argument("--embed-dim", type=int, default=192, help="ViT width (ViT-tiny: 192).")
    p.add_argument("--enc-depth", type=int, default=12)
    p.add_argument("--enc-heads", type=int, default=3)
    # LeWAM
    p.add_argument("--z-dim", type=int, default=192)
    p.add_argument("--proj-hidden", type=int, default=384)
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--n-flow-steps", type=int, default=8)
    p.add_argument("--num-actions-pred", type=int, default=10)
    p.add_argument("--num-states-pred", type=int, default=1)
    p.add_argument("--action-head", choices=["flow", "mse"], default="flow")
    p.add_argument("--state-head", choices=["flow", "mse"], default="mse")
    p.add_argument("--history-size", type=int, default=2)
    p.add_argument("--history-stride", type=int, default=None, help="Frames between history frames (default: frameskip).")
    p.add_argument("--goal-type", choices=["none", "terminal", "sampled"], default="sampled")
    p.add_argument("--h-max", type=int, default=10, help="Largest sampled goal horizon, in model steps.")
    p.add_argument("--flow-alpha-act", type=float, default=1.0)
    p.add_argument("--flow-alpha-state", type=float, default=None, help="Default: --flow-alpha-act.")
    # Optimization
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--steps-per-epoch", type=int, default=0, help="Cap on training batches per epoch (0 = one pass).")
    p.add_argument("--p-drop-goal", type=float, default=0.0, help="Per-sample goal dropout.")
    p.add_argument("--w-act", type=float, default=1.0)
    p.add_argument("--w-dyn", type=float, default=1.0)
    p.add_argument("--w-reg", type=float, default=0.04)
    p.add_argument("--amp", choices=["none", "bf16"], default="none")
    p.add_argument("--compile", choices=["none", "default", "reduce-overhead"], default="none")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--num-workers", type=int, default=4)
    # Checkpoints and logging
    p.add_argument("--save-dir", type=str, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--log-every", type=int, default=50)
    args = p.parse_args(argv)
    if args.preset:
        # Presets replace the parser defaults, so an explicit flag still wins on the re-parse.
        p.set_defaults(**PRESETS[args.preset])
        args = p.parse_args(argv)
    validate_parser_choices(p, args)

    # Resolve defaults before training so checkpoints record the values that were used.
    args.arch = "lewam"
    if args.history_stride is None:
        args.history_stride = args.frameskip
    if args.flow_alpha_state is None:
        args.flow_alpha_state = args.flow_alpha_act
    if not 1 <= args.history_stride <= args.frameskip:
        # Imagined rollouts slide latents one model step apart into the history.
        p.error(f"--history-stride {args.history_stride} must be in 1..frameskip ({args.frameskip}).")
    if args.num_actions_pred < args.num_states_pred * args.frameskip:
        p.error("--num-actions-pred must cover num_states_pred * frameskip actions.")
    return args


class LeWAMWindows(Dataset):
    """Training samples of LeWAM from an HDF5 trajectory file (see the module docstring).

    Args:
        path: HDF5 file with `pixels` (N, H, W, 3) uint8, `action` (N, A), `episode_idx` (or `ep_idx`), `step_idx`.
        history_len, history_stride: History frames H and their spacing in steps.
        num_actions, num_states, frameskip: Actions K, future frames Q, and steps per model step.
        goal_type, h_max: Goal sampling ("none", "terminal", "sampled") and the largest horizon in model steps.
        episodes: Episode ids to keep (None: all). Action statistics always cover the whole file.

    Each item is a dict: `history` (H, 3, h, w) uint8, `history_pad` (H,) bool, `action` (K, A),
    `action_valid` (K,), `next` (Q, 3, h, w) uint8, `next_valid` (Q,), `goal` (3, h, w) uint8 (empty for
    "none"), `h_norm` () float.
    """

    def __init__(
        self, path: str, history_len: int, history_stride: int, num_actions: int, num_states: int, frameskip: int,
        goal_type: str, h_max: int, episodes: list[int] | None = None,
    ):
        import h5py
        import hdf5plugin  # noqa: F401
        import numpy as np

        self.path, self._file, self._file_pid = path, None, None
        self.history_len, self.history_stride = history_len, history_stride
        self.num_actions, self.num_states, self.frameskip = num_actions, num_states, frameskip
        self.goal_type, self.h_max = goal_type, h_max
        self.epoch_seed = 0
        with h5py.File(path, "r") as f:
            ep = f["episode_idx" if "episode_idx" in f else "ep_idx"][:]
            step = f["step_idx"][:]
            raw = torch.from_numpy(f["action"][:]).float()
        self.all_episodes = np.unique(ep)

        # Official action statistics: rows without NaN, unbiased std, constant dimensions get std 1.
        rows = raw[~torch.isnan(raw).any(dim=1)]
        mean, std = rows.mean(0), rows.std(0)
        std[std == 0] = 1.0
        self.act_mean, self.act_std = mean, std
        self.actions = torch.nan_to_num((raw - mean) / std, nan=0.0)  # (N, A)

        # Episodes are runs of consecutive rows of one episode id with consecutive steps.
        breaks = np.flatnonzero((ep[1:] != ep[:-1]) | (step[1:] != step[:-1] + 1)) + 1
        run_starts = np.concatenate([[0], breaks])
        run_lengths = np.diff(np.concatenate([run_starts, [len(ep)]]))
        keep = None if episodes is None else set(int(e) for e in episodes)
        frame_start, ep_start, to_terminal = [], [], []
        for s, length in zip(run_starts.tolist(), run_lengths.tolist(), strict=True):
            if keep is not None and int(ep[s]) not in keep:
                continue
            terminal = length - 1
            t = np.arange(max(0, terminal - frameskip + 1))  # starts at least one model step before the end
            frame_start.append(s + t)
            ep_start.append(np.full(t.size, s))
            to_terminal.append(terminal - t)
        if not frame_start or sum(a.size for a in frame_start) == 0:
            raise ValueError(f"{path} has no episode longer than frameskip={frameskip} steps.")
        self.frame_start, self.ep_start, self.to_terminal = (
            torch.from_numpy(np.concatenate(a).astype(np.int64)) for a in (frame_start, ep_start, to_terminal)
        )

    def set_epoch(self, epoch_seed: int) -> None:
        """Seed the goal-horizon draws of the next pass (each item from (epoch_seed, index))."""
        self.epoch_seed = int(epoch_seed)

    def __getstate__(self) -> dict:
        # An open HDF5 handle must not be shared with DataLoader workers.
        return {**self.__dict__, "_file": None, "_file_pid": None}

    def __len__(self) -> int:
        return self.frame_start.numel()

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        start, first, left = int(self.frame_start[i]), int(self.ep_start[i]), int(self.to_terminal[i])
        H, K, Q, fs = self.history_len, self.num_actions, self.num_states, self.frameskip

        hist_rows = [r for r in (start - k * self.history_stride for k in range(H - 1, -1, -1)) if r >= first]
        n_pad = H - len(hist_rows)
        hist_rows = [hist_rows[0]] * n_pad + hist_rows  # repeat the first frame before the episode start

        n_valid = min(K, left)
        action = torch.zeros(K, self.actions.shape[1])
        action[:n_valid] = self.actions[start : start + n_valid]
        action_valid = (torch.arange(K) < n_valid).float()

        offsets = [q * fs for q in range(1, Q + 1)]
        next_rows = [start + min(o, left) for o in offsets]
        next_valid = torch.tensor([float(o <= left) for o in offsets])

        goal_rows, h_norm = [], 0.0
        if self.goal_type == "terminal":
            goal_rows = [start + left]
        elif self.goal_type == "sampled":
            gen = torch.Generator().manual_seed(self.epoch_seed * 1_000_003 + i)
            h = min(int(torch.randint(1, self.h_max + 1, (1,), generator=gen)), max(1, left // fs))
            goal_rows, h_norm = [start + min(h * fs, left)], h / self.h_max

        frames = self._frames(hist_rows + next_rows + goal_rows)  # (H + Q + G, 3, h, w)
        return {
            "history": frames[:H], "history_pad": torch.arange(H) < n_pad,
            "action": action, "action_valid": action_valid,
            "next": frames[H : H + Q], "next_valid": next_valid,
            "goal": frames[H + Q] if goal_rows else torch.zeros(0, dtype=torch.uint8),
            "h_norm": torch.tensor(h_norm),
        }  # fmt: skip

    def _frames(self, rows: list[int]) -> torch.Tensor:
        """Rows of `pixels` (any order, repeats allowed) -> (len(rows), 3, h, w) uint8, one sorted read."""
        pid = os.getpid()
        if self._file is None or self._file_pid != pid:
            import h5py
            import hdf5plugin  # noqa: F401

            # Reopen per worker PID so a forked DataLoader worker never shares a parent HDF5 handle.
            self._file = h5py.File(self.path, "r")
            self._file_pid = pid
        unique = sorted(set(rows))
        px = torch.from_numpy(self._file["pixels"][unique]).permute(0, 3, 1, 2)  # (M, 3, h, w)
        where = {r: j for j, r in enumerate(unique)}
        return px[[where[r] for r in rows]]


def encode_batch(
    model: LeWAM, batch: dict[str, torch.Tensor], img_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Encode history, future, and goal frames in one pass (shared BatchNorm statistics, as in the official code).

    Returns:
        z_history (B, H, z), state_target (B, Q, z), z_goal (B, z) or None.
    """
    hist, nxt = batch["history"].to(device), batch["next"].to(device)
    B, H, Q = hist.shape[0], hist.shape[1], nxt.shape[1]
    parts = [hist.flatten(0, 1), nxt.flatten(0, 1)]
    if model.goal_cond:
        parts.append(batch["goal"].to(device))
    z = model.encode(gpu_normalize_pixels(torch.cat(parts), img_size=img_size))  # (B * (H + Q [+ 1]), z)
    z_goal = z[B * (H + Q) :] if model.goal_cond else None
    return z[: B * H].reshape(B, H, -1), z[B * H : B * (H + Q)].reshape(B, Q, -1), z_goal


def batch_loss(
    model: LeWAM, reg_fn: SIGReg, batch: dict[str, torch.Tensor], args: argparse.Namespace, device: torch.device,
    train: bool,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Total loss of one batch and its logged terms (act, state, reg, zstd)."""
    z_history, state_target, z_goal = encode_batch(model, batch, args.img_size, device)
    B = z_history.shape[0]
    goal_keep = None
    if train and model.goal_cond and args.p_drop_goal > 0:
        goal_keep = torch.rand(B, device=device) >= args.p_drop_goal
    h_norm = batch["h_norm"].to(device).float() if model.use_horizon else None
    loss_act, loss_state = model.loss(
        z_history, batch["history_pad"].to(device), batch["action"].to(device), batch["action_valid"].to(device),
        state_target, batch["next_valid"].to(device), z_goal=z_goal, h_norm=h_norm, goal_keep=goal_keep,
    )  # fmt: skip
    loss = args.w_act * loss_act + args.w_dyn * loss_state
    terms = {"act": loss_act.detach(), "state": loss_state.detach()}
    if args.w_reg > 0:
        # One SIGReg per latent group (history frame, predicted state, goal), averaged: (B, G, z) -> G groups.
        groups = [z_history, state_target] + ([z_goal[:, None]] if z_goal is not None else [])
        loss_reg = reg_fn(torch.cat(groups, dim=1))
        loss = loss + args.w_reg * loss_reg
        terms["reg"] = loss_reg.detach()
    if state_target.shape[1]:
        terms["zstd"] = state_target.detach().float().reshape(-1, state_target.shape[-1]).std(0).mean()
    return loss, terms


@torch.no_grad()
def validate(
    model: LeWAM, reg_fn: SIGReg, loader: DataLoader, args: argparse.Namespace, device: torch.device,
    amp: tuple[bool, torch.dtype],
) -> dict[str, float]:
    """Mean loss terms over the first `--val-batches` held-out batches, weighted by batch size."""
    totals: dict[str, float] = {}
    n = 0
    # Fixed flow draws and goals, so every epoch is validated on the same samples and noise.
    torch.manual_seed(args.val_split_seed)
    loader.dataset.set_epoch(args.val_split_seed)
    with eval_mode(model):
        for i, batch in enumerate(loader):
            if i >= args.val_batches:
                break
            with autocast_context(device, amp[1], enabled=amp[0]):
                _, terms = batch_loss(model, reg_fn, batch, args, device, train=False)
            size = batch["action"].shape[0]
            for k, v in terms.items():
                totals[f"val_{k}"] = totals.get(f"val_{k}", 0.0) + v.item() * size
            n += size
    return {k: v / max(n, 1) for k, v in totals.items()}


def check_resume(ckpt: dict, args: argparse.Namespace, action_stats: dict, steps_per_epoch: int, fingerprint: dict) -> None:
    """Refuse a resume that would change the experiment (settings, dataset, or epoch length)."""
    validate_world_model_resume(
        ckpt, vars(args), action_stats, steps_per_epoch, fingerprint,
        free=RESUME_FREE_ARGS, legacy=LEGACY_ARGS, require_recorded_stats=True,
    )  # fmt: skip


def lr_scale(epoch: int, warmup_epochs: int, epochs: int) -> float:
    """LR multiplier of 0-based `epoch`: linear warmup, then cosine decay to 0 (official schedule)."""
    if epoch < warmup_epochs:
        return (epoch + 1) / warmup_epochs
    return 0.5 * (1 + math.cos(math.pi * (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)))


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    if args.deterministic:
        enable_determinism()
    else:
        enable_fast_math()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype, _ = resolve_amp(args.amp, device)

    data_path, data_source = resolve_data(args.data)
    windows = {
        "history_len": args.history_size, "history_stride": args.history_stride, "num_actions": args.num_actions_pred,
        "num_states": args.num_states_pred, "frameskip": args.frameskip, "goal_type": args.goal_type, "h_max": args.h_max,
    }  # fmt: skip
    dataset = LeWAMWindows(data_path, **windows)
    val_dataset = None
    if args.val_fraction > 0:
        groups = episode_groups(data_path, args.val_group_key) if args.val_group_key else None
        train_eps, val_eps = split_episodes(dataset.all_episodes, args.val_fraction, args.val_split_seed, groups)
        dataset = LeWAMWindows(data_path, episodes=train_eps, **windows)
        val_dataset = LeWAMWindows(data_path, episodes=val_eps, **windows)
    action_stats = {"mean": dataset.act_mean, "std": dataset.act_std}
    data_fingerprint = file_fingerprint(data_path)
    provenance = {**run_metadata(), "data_source": data_source}

    # Workers are recreated every epoch (not persistent), so each copy of the dataset sees set_epoch.
    shuffle_rng = torch.Generator()
    num_samples = len(dataset) if not args.steps_per_epoch else min(len(dataset), args.steps_per_epoch * args.batch_size)
    sampler = RandomSampler(dataset, num_samples=num_samples, generator=shuffle_rng)
    loader = DataLoader(dataset, batch_size=min(args.batch_size, num_samples), sampler=sampler, drop_last=True,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda")  # fmt: skip
    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(val_dataset, batch_size=min(args.batch_size, len(val_dataset)), shuffle=False,
                                num_workers=args.num_workers, pin_memory=device.type == "cuda")  # fmt: skip

    encoder = ViTEncoder(img_size=args.img_size, patch_size=args.patch_size, embed_dim=args.embed_dim,
                         depth=args.enc_depth, heads=args.enc_heads)  # fmt: skip
    model = LeWAM(
        encoder, dataset.actions.shape[1], frameskip=args.frameskip, z_dim=args.z_dim, proj_hidden=args.proj_hidden,
        d_model=args.d_model, n_heads=args.n_heads, depth=args.depth, dropout=args.dropout,
        n_flow_steps=args.n_flow_steps, num_actions_pred=args.num_actions_pred, num_states_pred=args.num_states_pred,
        history_len=args.history_size, goal_type=args.goal_type, action_head=args.action_head,
        state_head=args.state_head, flow_alpha_act=args.flow_alpha_act, flow_alpha_state=args.flow_alpha_state,
    ).to(device)  # fmt: skip
    reg_fn = SIGReg().to(device)
    optimizer = make_adamw(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, device=device)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda e: lr_scale(e, args.warmup_epochs, args.epochs))

    start_epoch, global_step = 1, 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        try:
            check_format(ckpt)
        except ValueError as exc:
            raise SystemExit(f"--resume: {exc}") from exc
        if "optimizer" not in ckpt:
            raise SystemExit(f"--resume: {args.resume} has no optimizer state (an inference-only export).")
        check_resume(ckpt, args, action_stats, len(loader), data_fingerprint)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch, global_step = int(ckpt["epoch"]) + 1, int(ckpt["global_step"])
        print(f"[CleanJepa] resumed from {args.resume} (next epoch={start_epoch}, global_step={global_step})")
    if args.compile != "none":
        # After --resume: compiled modules prefix their state_dict keys with `_orig_mod.`.
        model.encoder = maybe_compile(model.encoder, mode=args.compile)

    save_dir = Path(args.save_dir) if args.save_dir else None
    if save_dir is not None:
        prepare_save_dir(save_dir, args.resume, global_step)
        append_jsonl(save_dir / "runs.jsonl", {"start_step": global_step, "args": vars(args),
                                               "data_fingerprint": data_fingerprint, **provenance})  # fmt: skip
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[CleanJepa] LeWAM device={device} amp={args.amp} params={n_params:.2f}M goal_type={args.goal_type} "
          f"windows={len(dataset)} steps/epoch={len(loader)}")  # fmt: skip

    for epoch in range(start_epoch, args.epochs + 1):
        # Seed each epoch from (seed, epoch): a resumed run repeats the shuffling, goals, dropout, flow
        # draws, and SIGReg projections of an uninterrupted one.
        dataset.set_epoch(seed_epoch(args.seed, epoch, shuffle_rng))
        model.train()
        t0, lr_used = time.time(), scheduler.get_last_lr()[0]
        for step, batch in enumerate(loader, start=1):
            with autocast_context(device, amp_dtype, enabled=use_amp):
                loss, terms = batch_loss(model, reg_fn, batch, args, device, train=True)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            global_step += 1
            if step % args.log_every == 0 or step == len(loader):
                record = {"epoch": epoch, "step": global_step, "loss": round(loss.item(), 6), "lr": lr_used,
                          **{k: round(v.item(), 6) for k, v in terms.items()}}  # fmt: skip
                print(" ".join(f"{k}={v}" for k, v in record.items()))
                if save_dir is not None:
                    append_jsonl(save_dir / "metrics.jsonl", record)
        scheduler.step()  # per epoch, as in the official code

        msg = f"epoch {epoch:02d} done in {time.time() - t0:.1f}s"
        if val_loader is not None:
            val = validate(model, reg_fn, val_loader, args, device, (use_amp, amp_dtype))
            msg += " | " + " ".join(f"{k}={v:.4f}" for k, v in val.items())
            if save_dir is not None:
                append_jsonl(save_dir / "metrics.jsonl", {"epoch": epoch, "step": global_step,
                                                          **{k: round(v, 6) for k, v in val.items()}})  # fmt: skip
        print(msg)
        if save_dir is not None:
            save_world_model(
                save_dir / f"epoch_{epoch:02d}.pt", model, vars(args), action_stats, optimizer=optimizer, epoch=epoch,
                global_step=global_step, provenance=provenance, data_fingerprint=data_fingerprint,
                extra={"scheduler": scheduler.state_dict(), "steps_per_epoch": len(loader)},
            )  # fmt: skip

    if save_dir is not None:
        export_pretrained_bundle(
            model, save_dir, vars(args), kind="world_model", subdir="pretrained",
            metadata={"action_stats": action_stats, "data_fingerprint": data_fingerprint},
        )  # fmt: skip


if __name__ == "__main__":
    main()
