#!/usr/bin/env python3
"""Proprioceptive JEPA sidecar for Microduck on slippery ice, built purely with CleanJepa.

Inspired by `jepad` (proprioceptive JEPA sidecar for Pollen Robotics' Microduck biped) and
LeJEPA/SIGReg + SADL ("On the Demand-Supply Geometry of Representation Collapse", arXiv:2611.21596).

How it works:
  1. `train-jepa`: Collects nominal flat-ground (`mu in [0.75, 1.25]`) proprioceptive trajectories
     from Pollen Robotics' official `velstand.onnx` walker in MuJoCo Warp, then trains a compact
     `cleanjepa.JEPAWorldModel` (`LatentMLPEncoder` + `MLPProjector` + `ActionEmbedder` +
     `ARPredictor`) regularized with `cleanjepa.SIGReg` + `cleanjepa.SADL`.
  2. Online at 50 Hz, `ProprioJEPASidecar` tracks prediction surprise `S_t = ||z_t - z_hat_t||_2 /
     tau99` normalized by the calm flat-ground 99th percentile `tau99`. On flat ground `S_t < 1.0x`;
     the instant the duck steps onto ice or experiences an asymmetric slip fault, `S_t` spikes.
  3. `train-adapter`: Freezes both `velstand.onnx` and `JEPAWorldModel`, and trains a tiny
     zero-harm surprise-gated residual leg controller (`JEPAResidualPolicy`) fed by `(obs, z_t,
     z_t - z_hat_t, S_t)`. On flat ground the gate stays at `0.0` (zero harm); on ice it activates
     to stabilize the gait.
  4. `eval` / `render`: Evaluates Stock vs CleanJepa-Reflex (zero extra RL) vs CleanJepa-Residual
     across Flat, Tile, Ice, and Unseen OOD Wet Sock (asymmetric left-foot ice), and renders a
     side-by-side comparison MP4 with a live surprise & leg-reflex HUD.

Prerequisites (optional, only needed when running simulation subcommands):
  - Clone https://github.com/pollen-robotics/microduck_rl and run `uv sync`
  - Install CleanJepa into that environment: `uv pip install -e /path/to/CleanJepa --no-deps`
  - `velstand.onnx` is auto-downloaded from `pollen-robotics/microduck-policies` on Hugging Face
    unless `--velstand-onnx` is passed explicitly.

Example workflow (single CUDA GPU):
  python examples/microduck_ice/microduck_ice_jepa.py train-jepa --microduck-rl /path/to/microduck_rl
  python examples/microduck_ice/microduck_ice_jepa.py train-adapter --microduck-rl /path/to/microduck_rl
  python examples/microduck_ice/microduck_ice_jepa.py eval --microduck-rl /path/to/microduck_rl
  MUJOCO_GL=egl python examples/microduck_ice/microduck_ice_jepa.py render --microduck-rl /path/to/microduck_rl
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from cleanjepa import (
    SADL,
    JEPAWorldModel,
    LatentMLPEncoder,
    SIGReg,
    cosine_lr,
    effective_rank,
    latent_diagnostics,
    make_adamw,
    pick_device,
)

# Microduck MuJoCo scene collision geom indices (pollen-robotics/microduck_rl).
LEFT_FOOT_GEOM = 50
RIGHT_FOOT_GEOM = 117


def build_proprio_world_model(
    obs_dim: int = 65,
    action_dim: int = 15,
    enc_dim: int = 128,
    enc_hidden: int = 256,
    embed_dim: int = 64,
    history_size: int = 8,
    predictor_depth: int = 2,
    predictor_heads: int = 4,
    predictor_dim_head: int = 16,
    predictor_mlp_dim: int = 128,
    projector_hidden_dim: int = 128,
) -> JEPAWorldModel:
    """Construct a compact proprioceptive `cleanjepa.JEPAWorldModel` using `LatentMLPEncoder`.

    Args:
        obs_dim: Per-step proprioceptive observation vector width.
        action_dim: Action vector width `A`.
        enc_dim: Pre-projector encoder width `De`.
        enc_hidden: Hidden width of `LatentMLPEncoder`.
        embed_dim: Projected latent width `D`.
        history_size: Causal context window `H` of `ARPredictor`.
        predictor_depth: Number of AdaLN Transformer blocks in `ARPredictor`.
        predictor_heads: Number of attention heads in `ARPredictor`.
        predictor_dim_head: Per-head width in `ARPredictor`.
        predictor_mlp_dim: FFN width in `ARPredictor`.
        projector_hidden_dim: Hidden width of `MLPProjector`.

    Returns:
        Configured `cleanjepa.JEPAWorldModel`.
    """
    encoder = LatentMLPEncoder(obs_dim, hidden_dim=enc_hidden, output_dim=enc_dim, final_ln=False)
    return JEPAWorldModel(
        encoder=encoder,
        action_dim=action_dim,
        embed_dim=embed_dim,
        history_size=history_size,
        representation="cls",
        head_mode="direct",
        predictor_depth=predictor_depth,
        predictor_heads=predictor_heads,
        predictor_dim_head=predictor_dim_head,
        predictor_mlp_dim=predictor_mlp_dim,
        projector_hidden_dim=projector_hidden_dim,
        dropout=0.0,
    )


class ProprioJEPASidecar:
    """Stateful streaming wrapper around a trained proprioceptive `JEPAWorldModel`.

    Maintains a rolling `H`-step latent/action buffer for `B` parallel robots and outputs:
      - `z_cur`: `(B, D)` current projected proprioceptive state
      - `err_vec`: `(B, D)` prediction discrepancy `z_cur - z_pred` (zero during warmup)
      - `surprise`: `(B,)` normalized prediction surprise `||z_cur - z_pred||_2 / tau99`
      - `surprise_ema`: `(B,)` exponentially smoothed surprise for chatter-free gating

    Args:
        wm: Trained `JEPAWorldModel` in eval mode.
        obs_mean: `(obs_dim,)` normalization mean from nominal flat-ground data.
        obs_std: `(obs_dim,)` normalization std from nominal flat-ground data.
        tau99: Scalar 99th-percentile calm-walk prediction error (`> 0`).
        num_envs: Batch size `B` of parallel environments.
        action_dim: Action dimension `A`.
        ema_alpha: EMA smoothing weight for `surprise_ema` in `(0, 1]`.
    """

    def __init__(
        self,
        wm: JEPAWorldModel,
        obs_mean: torch.Tensor,
        obs_std: torch.Tensor,
        tau99: float,
        num_envs: int,
        action_dim: int,
        ema_alpha: float = 0.20,
    ):
        if tau99 <= 0.0:
            raise ValueError(f"tau99 must be positive, got {tau99}")
        self.wm = wm
        self.obs_mean = obs_mean
        self.obs_std = obs_std.clamp_min(1e-3)
        self.tau99 = float(tau99)
        self.ema_alpha = float(ema_alpha)
        self.history_size = wm.history_size
        self.embed_dim = wm.embed_dim
        self.action_dim = action_dim
        device = obs_mean.device
        self.z_hist = torch.zeros(num_envs, self.history_size, self.embed_dim, device=device)
        self.a_hist = torch.zeros(num_envs, self.history_size, action_dim, device=device)
        self.step_count = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.surprise_ema = torch.zeros(num_envs, device=device)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Clear streaming buffers for all envs or a subset `env_ids`."""
        if env_ids is None:
            self.z_hist.zero_()
            self.a_hist.zero_()
            self.step_count.zero_()
            self.surprise_ema.zero_()
        else:
            self.z_hist[env_ids] = 0.0
            self.a_hist[env_ids] = 0.0
            self.step_count[env_ids] = 0
            self.surprise_ema[env_ids] = 0.0

    @torch.no_grad()
    def observe(
        self, obs: torch.Tensor, *, update_ema: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode current observation and compute one-step prediction surprise.

        Args:
            obs: `(B, obs_dim)` raw proprioceptive observations.
            update_ema: Commit the updated EMA to `self.surprise_ema`. Pass `False` when peeking
                at a boundary observation (e.g. GAE value bootstrapping) that will be observed again
                at the start of the next rollout.

        Returns:
            Tuple `(obs_norm, z_cur, err_vec, surprise, surprise_ema)` with shapes
            `(B, obs_dim)`, `(B, D)`, `(B, D)`, `(B,)`, `(B,)`.
        """
        obs_norm = (obs - self.obs_mean) / self.obs_std
        _, z_cur = self.wm.encode_features(obs_norm[:, None, :])  # (B, 1, D)
        z_cur = z_cur[:, 0]  # (B, D)

        ready = self.step_count >= self.history_size
        act_emb = self.wm.encode_actions(self.a_hist)
        z_pred = self.wm.predict(self.z_hist, act_emb)[:, -1]  # (B, D)

        err_vec = torch.where(ready[:, None], z_cur - z_pred, torch.zeros_like(z_cur))
        surprise = torch.where(ready, err_vec.norm(dim=-1) / self.tau99, torch.zeros_like(self.surprise_ema))
        a = self.ema_alpha
        next_ema = torch.where(
            ready, (1.0 - a) * self.surprise_ema + a * surprise, torch.zeros_like(self.surprise_ema)
        )
        if update_ema:
            self.surprise_ema = next_ema
        return obs_norm, z_cur, err_vec, surprise, next_ema

    def push(self, z_cur: torch.Tensor, action: torch.Tensor) -> None:
        """Append `(z_cur, action)` to the rolling window after choosing `action`."""
        self.z_hist = torch.roll(self.z_hist, shifts=-1, dims=1)
        self.a_hist = torch.roll(self.a_hist, shifts=-1, dims=1)
        self.z_hist[:, -1] = z_cur
        self.a_hist[:, -1] = action
        self.step_count += 1


class JEPAResidualPolicy(nn.Module):
    """Zero-harm surprise-gated residual leg controller fed by `ProprioJEPASidecar`.

    Actor head weights and biases are zero-initialized so at initialization `mean == 0`, and
    `surprise_gate(s_ema)` is strictly `0.0` below `lo` (exact zero harm on calm flat ground).

    Args:
        obs_dim: Normalized proprioception dimension.
        embed_dim: Latent dimension `D` of the JEPA sidecar.
        num_leg_joints: Number of leg joints receiving residual offsets (10 for Microduck).
        hidden_dim: Hidden MLP width for actor and critic.
        max_delta: Maximum per-joint residual offset in radians.
    """

    def __init__(
        self,
        obs_dim: int,
        embed_dim: int,
        num_leg_joints: int = 10,
        hidden_dim: int = 128,
        max_delta: float = 0.45,
        extra_dims: int = 0,
    ):
        super().__init__()
        in_dim = obs_dim + 2 * embed_dim + 2 + extra_dims  # [obs_norm, z_cur, err_vec, S_t, s_ema, *extra]
        self.max_delta = float(max_delta)
        self.extra_dims = int(extra_dims)
        self.actor_net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.actor_head = nn.Linear(hidden_dim, num_leg_joints)
        nn.init.zeros_(self.actor_head.weight)
        nn.init.zeros_(self.actor_head.bias)
        self.log_std = nn.Parameter(torch.full((num_leg_joints,), -1.8))

        self.critic_net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    @staticmethod
    def surprise_gate(s_ema: torch.Tensor, lo: float = 0.90, hi: float = 1.25) -> torch.Tensor:
        """Piecewise-linear zero-harm gate in `[0, 1]`: `0` for `s_ema <= lo`, `1` for `s_ema >= hi`."""
        return ((s_ema - lo) / (hi - lo)).clamp(0.0, 1.0)

    @staticmethod
    def build_features(
        obs_norm: torch.Tensor,
        z_cur: torch.Tensor,
        err_vec: torch.Tensor,
        surprise: torch.Tensor,
        surprise_ema: torch.Tensor,
        extra: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Pack sidecar signals into policy input `(B, obs_dim + 2 * D + 2 [+ extra_dims])`."""
        parts = [
            obs_norm,
            z_cur,
            err_vec,
            surprise[:, None].clamp(0.0, 6.0),
            surprise_ema[:, None].clamp(0.0, 6.0),
        ]
        if extra is not None:
            parts.append(extra.float() if extra.ndim == 2 else extra[:, None].float())
        return torch.cat(parts, dim=-1)

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute residual action mean, std, and state value: `(B, F) -> (B, L), (B, L), (B,)`."""
        mean = self.max_delta * torch.tanh(self.actor_head(self.actor_net(feat)))
        std = self.log_std.clamp(-3.5, -0.5).exp().expand_as(mean)
        val = self.critic_net(feat).squeeze(-1)
        return mean, std, val


def train_proprio_jepa(
    obs_all: torch.Tensor,
    act_all: torch.Tensor,
    *,
    device: torch.device,
    embed_dim: int = 64,
    history_size: int = 8,
    total_steps: int = 1500,
    batch_size: int = 256,
    base_lr: float = 1e-3,
    sigreg_weight: float = 0.1,
    sadl_weight: float = 0.1,
    log_every: int = 300,
) -> tuple[JEPAWorldModel, torch.Tensor, torch.Tensor, dict[str, float]]:
    """Train a proprioceptive `JEPAWorldModel` using `SIGReg` + `SADL` on trajectory tensors.

    Args:
        obs_all: `(N, T, obs_dim)` proprioceptive observation trajectories.
        act_all: `(N, T, action_dim)` applied action trajectories.
        device: Target PyTorch device.
        embed_dim: Projected latent width `D`.
        history_size: Causal predictor context window `H`.
        total_steps: Number of AdamW gradient updates.
        batch_size: Minibatch size `B`.
        base_lr: Peak cosine learning rate.
        sigreg_weight: Weight on `cleanjepa.SIGReg`.
        sadl_weight: Weight on `cleanjepa.SADL`.
        log_every: Print interval (0 disables logging).

    Returns:
        `(wm, obs_mean, obs_std, metrics)` with trained `JEPAWorldModel` in eval mode.
    """
    obs_all = obs_all.to(device)
    act_all = act_all.to(device)
    obs_mean = obs_all.mean(dim=(0, 1))
    obs_std = obs_all.std(dim=(0, 1)).clamp_min(1e-3)
    obs_norm = (obs_all - obs_mean) / obs_std

    n_envs, seq_len, obs_dim = obs_norm.shape
    action_dim = act_all.size(-1)
    window_len = history_size + 1
    if n_envs < 2:
        raise ValueError(f"Need at least 2 trajectories for train/val split, got {n_envs}")
    if seq_len < window_len:
        raise ValueError(f"Trajectory length T={seq_len} must be >= history_size + 1 = {window_len}")

    n_val = max(1, min(32, n_envs // 8))
    obs_tr, act_tr = obs_norm[:-n_val], act_all[:-n_val]
    obs_va = obs_norm[-n_val:]

    wm = build_proprio_world_model(
        obs_dim=obs_dim,
        action_dim=action_dim,
        embed_dim=embed_dim,
        history_size=history_size,
    ).to(device)
    sigreg = SIGReg(num_proj=256, quadrature="trapezoid").to(device)
    sadl = SADL(sigreg).to(device)
    opt = make_adamw(wm.parameters(), lr=base_lr, device=device, weight_decay=1e-4)

    wm.train()
    last_loss = 0.0
    last_pred = 0.0
    last_reg = 0.0
    last_sadl = 0.0
    warmup = min(100, max(1, total_steps // 10))
    offs = torch.arange(window_len, device=device)

    for step in range(1, total_steps + 1):
        lr = cosine_lr(step - 1, total_steps, base_lr=base_lr, warmup_steps=warmup, min_lr=1e-5)
        for pg in opt.param_groups:
            pg["lr"] = lr

        env_idx = torch.randint(0, obs_tr.size(0), (batch_size,), device=device)
        t_start = torch.randint(0, seq_len - window_len + 1, (batch_size,), device=device)
        o_win = obs_tr[env_idx[:, None], t_start[:, None] + offs[None, :]]  # (B, H+1, obs_dim)
        a_win = act_tr[env_idx[:, None], t_start[:, None] + offs[None, :]]  # (B, H+1, A)

        feat, emb = wm.encode_features(o_win)  # (B, H+1, De), (B, H+1, D)
        act_emb = wm.encode_actions(a_win[:, :-1])  # (B, H, D)
        pred_emb = wm.predict(emb[:, :-1], act_emb)  # (B, H, D)

        pred_loss = F.mse_loss(pred_emb, emb[:, 1:])
        reg_loss = sigreg(emb)
        sadl_loss, _ = sadl(feat, emb, reg_loss)
        loss = pred_loss + sigreg_weight * reg_loss + sadl_weight * sadl_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
        opt.step()

        last_loss = float(loss.item())
        last_pred = float(pred_loss.item())
        last_reg = float(reg_loss.item())
        last_sadl = float(sadl_loss.item())
        if log_every > 0 and (step % log_every == 0 or step == 1):
            print(
                f"  step {step:4d}/{total_steps} | loss={last_loss:.4f} "
                f"pred={last_pred:.4f} sigreg={last_reg:.4f} sadl={last_sadl:.4f}"
            )

    wm.eval()
    with torch.no_grad():
        _, va_emb = wm.encode_features(obs_va[:, : min(64, seq_len)])
        flat_va = va_emb.reshape(-1, embed_dim)
        diag = latent_diagnostics(flat_va)
        erank = float(effective_rank(flat_va))

    metrics = {
        "loss": last_loss,
        "pred_loss": last_pred,
        "sigreg_loss": last_reg,
        "sadl_loss": last_sadl,
        "eff_rank": erank,
        "emb_std": float(diag["emb_std"]),
        "emb_min_std": float(diag["emb_min_std"]),
    }
    return wm, obs_mean, obs_std, metrics


# ---------------------------------------------------------------------------
# Lazy MuJoCo / Microduck simulator helpers (imported only for sim commands)
# ---------------------------------------------------------------------------


def _import_microduck_sim(microduck_rl_dir: str) -> tuple[Any, Any]:
    """Lazily import `velstand_bench` and `mjlab_microduck.layout` from a `microduck_rl` checkout."""
    scripts_dir = Path(microduck_rl_dir).expanduser().resolve() / "scripts"
    if not scripts_dir.is_dir():
        raise FileNotFoundError(
            f"Could not find scripts/ under --microduck-rl={microduck_rl_dir!r}. "
            "Clone https://github.com/pollen-robotics/microduck_rl and pass its path."
        )
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import velstand_bench as vb  # type: ignore[import-not-found]
    from mjlab_microduck import layout  # type: ignore[import-not-found]

    return vb, layout


def _resolve_velstand_onnx(onnx_path: str | None, cache_dir: Path) -> str:
    """Return a local `velstand.onnx` path, downloading from Hugging Face Hub if omitted."""
    if onnx_path:
        return str(Path(onnx_path).expanduser().resolve())
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id="pollen-robotics/microduck-policies",
        filename="velstand.onnx",
        local_dir=str(cache_dir),
    )


def _set_friction(
    env: Any,
    mu_floor: float | torch.Tensor,
    mu_left: float | None = None,
    mu_right: float | None = None,
    env_ids: torch.Tensor | None = None,
) -> None:
    """Override MuJoCo Warp sliding/torsional/rolling friction across all or selected environments."""
    f = env.sim.model.geom_friction.clone()
    rows = slice(None) if env_ids is None else env_ids
    mu = mu_floor[:, None] if isinstance(mu_floor, torch.Tensor) else mu_floor
    f[rows, :, 0] = mu
    f[rows, :, 1] = mu * 0.005
    f[rows, :, 2] = mu * 0.0001
    if mu_left is not None:
        f[rows, LEFT_FOOT_GEOM, 0] = mu_left
    if mu_right is not None:
        f[rows, RIGHT_FOOT_GEOM, 0] = mu_right
    env.sim.model.geom_friction[:] = f


def _collect_nominal_trajectories(
    env: Any,
    base_policy: nn.Module,
    bench: Any,
    *,
    num_steps: int = 340,
    warmup_drop: int = 20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collect nominal flat-ground (`mu in [0.75, 1.25]`) proprioception trajectories."""
    n_envs, dev = env.num_envs, env.device
    env.reset()
    mu = torch.empty(n_envs, device=dev).uniform_(0.75, 1.25)
    _set_friction(env, mu)

    body = torch.zeros(n_envs, 6, device=dev)
    tw = torch.zeros(n_envs, 3, device=dev)
    tw[:, 0].uniform_(-0.15, 0.35)
    tw[:, 1].uniform_(-0.10, 0.10)
    tw[:, 2].uniform_(-0.70, 0.70)
    bench.set_commands(tw, body)
    obs = bench.refresh_obs()["actor"]

    obs_buf = torch.zeros(n_envs, num_steps, obs.size(-1), device=dev)
    act_buf = torch.zeros(n_envs, num_steps, 15, device=dev)
    noisy = torch.arange(n_envs, device=dev) >= (n_envs // 2)

    with torch.no_grad():
        for t in range(num_steps):
            if t > 0 and t % 80 == 0:
                tw[:, 0].uniform_(-0.15, 0.35)
                tw[:, 1].uniform_(-0.10, 0.10)
                tw[:, 2].uniform_(-0.70, 0.70)
            bench.set_commands(tw, body)
            act = base_policy(obs)
            if t >= 15:
                act = torch.where(noisy[:, None], act + torch.randn_like(act) * 0.06, act)
            obs_buf[:, t] = obs
            act_buf[:, t] = act
            obs = env.step(act)[0]["actor"]

    return obs_buf[:, warmup_drop:], act_buf[:, warmup_drop:]


def _load_sidecar_checkpoint(path: Path, device: torch.device) -> tuple[JEPAWorldModel, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    wm = build_proprio_world_model(
        obs_dim=cfg["obs_dim"],
        action_dim=cfg["action_dim"],
        enc_dim=cfg["enc_dim"],
        embed_dim=cfg["embed_dim"],
        history_size=cfg["history_size"],
    ).to(device)
    wm.load_state_dict(ckpt["wm_state"])
    wm.eval()
    return wm, ckpt


def cmd_train_jepa(args: argparse.Namespace) -> None:
    """Collect flat-ground trajectories, train CleanJepa sidecar, and calibrate `tau99`."""
    torch.manual_seed(args.seed)
    dev = pick_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vb, _ = _import_microduck_sim(args.microduck_rl)
    onnx_path = _resolve_velstand_onnx(args.velstand_onnx, out_dir)

    t0 = time.time()
    env = vb.build_env(args.num_envs, str(dev), seed=args.seed)
    base_policy = vb.OnnxMLP(onnx_path, str(dev))
    bench = vb.Bench(env)
    print(f"[1/3] Microduck env ready ({args.num_envs} envs) in {time.time() - t0:.1f}s")

    obs_all, act_all = _collect_nominal_trajectories(env, base_policy, bench)
    print(f"[2/3] Collected nominal flat data: obs={tuple(obs_all.shape)}, act={tuple(act_all.shape)}")

    t1 = time.time()
    wm, obs_mean, obs_std, metrics = train_proprio_jepa(
        obs_all,
        act_all,
        device=dev,
        embed_dim=args.embed_dim,
        history_size=args.history_size,
        total_steps=args.steps,
    )
    print(
        f"[3/3] Trained CleanJepa JEPAWorldModel ({sum(p.numel() for p in wm.parameters()):,} params) "
        f"in {time.time() - t1:.1f}s | eff_rank={metrics['eff_rank']:.1f}/{args.embed_dim} "
        f"emb_min_std={metrics['emb_min_std']:.3f}"
    )

    # Calibrate tau99 on calm flat ground (mu=1.0).
    env.reset()
    _set_friction(env, 1.0)
    body = torch.zeros(args.num_envs, 6, device=dev)
    tw = torch.tensor([[0.25, 0.0, 0.40]], device=dev).expand(args.num_envs, 3)
    bench.set_commands(tw, body)
    obs = bench.refresh_obs()["actor"]
    sidecar = ProprioJEPASidecar(wm, obs_mean, obs_std, tau99=1.0, num_envs=args.num_envs, action_dim=15)
    raw_errs: list[torch.Tensor] = []
    with torch.no_grad():
        for t in range(250):
            bench.set_commands(tw, body)
            _, z_cur, _, err, _ = sidecar.observe(obs)
            if t >= wm.history_size:
                raw_errs.append(err)
            act = base_policy(obs)
            sidecar.push(z_cur, act)
            obs = env.step(act)[0]["actor"]
    tau99 = float(torch.quantile(torch.stack(raw_errs, dim=1).reshape(-1), 0.99).item())
    print(f"Calibrated flat-ground tau99 = {tau99:.4f}")

    ckpt_path = out_dir / "jepa_sidecar.pt"
    torch.save(
        {
            "wm_state": wm.state_dict(),
            "obs_mean": obs_mean.cpu(),
            "obs_std": obs_std.cpu(),
            "tau99": tau99,
            "metrics": metrics,
            "config": {
                "obs_dim": int(obs_all.size(-1)),
                "action_dim": 15,
                "enc_dim": 128,
                "embed_dim": args.embed_dim,
                "history_size": args.history_size,
            },
        },
        ckpt_path,
    )
    print(f"Saved CleanJepa sidecar -> {ckpt_path}")
    env.close()


def cmd_train_adapter(args: argparse.Namespace) -> None:
    """Train the zero-harm surprise-gated residual leg adapter with PPO."""
    torch.manual_seed(args.seed)
    dev = pick_device(args.device)
    out_dir = Path(args.out_dir)
    vb, layout = _import_microduck_sim(args.microduck_rl)
    onnx_path = _resolve_velstand_onnx(args.velstand_onnx, out_dir)

    wm, jepa_ckpt = _load_sidecar_checkpoint(out_dir / "jepa_sidecar.pt", dev)
    for p in wm.parameters():
        p.requires_grad_(False)
    obs_mean = jepa_ckpt["obs_mean"].to(dev)
    obs_std = jepa_ckpt["obs_std"].to(dev)
    tau99 = float(jepa_ckpt["tau99"])
    cfg = jepa_ckpt["config"]

    n_envs = args.num_envs
    env = vb.build_env(n_envs, str(dev), seed=args.seed)
    base_policy = vb.OnnxMLP(onnx_path, str(dev))
    bench = vb.Bench(env)
    leg_idx = torch.tensor(list(layout.LEGS), dtype=torch.long, device=dev)

    adapter = JEPAResidualPolicy(cfg["obs_dim"], cfg["embed_dim"], len(leg_idx), hidden_dim=128).to(dev)
    opt = make_adamw(adapter.parameters(), lr=3e-4, device=dev, weight_decay=1e-5)
    sidecar = ProprioJEPASidecar(wm, obs_mean, obs_std, tau99, n_envs, action_dim=15)

    body = torch.zeros(n_envs, 6, device=dev)
    tw = torch.zeros(n_envs, 3, device=dev)

    def sample_terrains(ids: torch.Tensor | None = None) -> None:
        n = n_envs if ids is None else ids.numel()
        if n == 0:
            return
        u = torch.rand(n, device=dev)
        mu = torch.where(
            u < 0.70,
            torch.empty(n, device=dev).uniform_(0.06, 0.16),
            torch.where(
                u < 0.85,
                torch.empty(n, device=dev).uniform_(0.16, 0.35),
                torch.empty(n, device=dev).uniform_(0.80, 1.20),
            ),
        )
        _set_friction(env, mu, env_ids=ids)

    def reset_subset(ids: torch.Tensor) -> None:
        if ids.numel() == 0:
            return
        env.reset(env_ids=ids)
        tw[ids, 0] = torch.empty(ids.numel(), device=dev).uniform_(0.10, 0.35)
        tw[ids, 1] = torch.empty(ids.numel(), device=dev).uniform_(-0.08, 0.08)
        tw[ids, 2] = torch.empty(ids.numel(), device=dev).uniform_(-0.70, 0.70)

    reset_subset(torch.arange(n_envs, device=dev))
    sample_terrains()
    bench.set_commands(tw, body)
    obs = bench.refresh_obs()["actor"]
    prev_delta = torch.zeros(n_envs, len(leg_idx), device=dev)

    rollout_steps = 24
    feat_dim = cfg["obs_dim"] + 2 * cfg["embed_dim"] + 2
    t0 = time.time()

    for it in range(1, args.iters + 1):
        b_feat = torch.zeros(rollout_steps, n_envs, feat_dim, device=dev)
        b_act = torch.zeros(rollout_steps, n_envs, len(leg_idx), device=dev)
        b_logp = torch.zeros(rollout_steps, n_envs, device=dev)
        b_val = torch.zeros(rollout_steps, n_envs, device=dev)
        b_rew = torch.zeros(rollout_steps, n_envs, device=dev)
        b_done = torch.zeros(rollout_steps, n_envs, device=dev)
        b_gate = torch.zeros(rollout_steps, n_envs, device=dev)
        falls = 0

        for t in range(rollout_steps):
            bench.set_commands(tw, body)
            with torch.no_grad():
                o_n, z_cur, err_vec, s_cur, s_ema = sidecar.observe(obs)
                gate = JEPAResidualPolicy.surprise_gate(s_ema)
                feat = JEPAResidualPolicy.build_features(o_n, z_cur, err_vec, s_cur, s_ema)
                mean, std, val = adapter(feat)
                dist = torch.distributions.Normal(mean, std)
                raw_delta = dist.sample()
                logp = dist.log_prob(raw_delta).sum(dim=-1)

                delta_leg = gate[:, None] * raw_delta.clamp(-adapter.max_delta, adapter.max_delta)
                a_cmd = base_policy(obs).clone()
                a_cmd[:, leg_idx] += delta_leg
                sidecar.push(z_cur, a_cmd)

                next_obs = env.step(a_cmd)[0]["actor"]
                z_pos = bench.robot.data.root_link_pos_w[:, 2]
                g_b = bench.robot.data.projected_gravity_b
                lin_v = bench.robot.data.root_link_lin_vel_b
                ang_v = bench.robot.data.root_link_ang_vel_b

                fell = (z_pos < 0.082) | (g_b[:, 2] > -0.58)
                done = fell | (sidecar.step_count >= 300)

                rew = (
                    2.0 * (-g_b[:, 2]).clamp(0.0, 1.0)
                    + 2.2 * torch.exp(-((lin_v[:, 0] - tw[:, 0]) ** 2 + (lin_v[:, 1] - tw[:, 1]) ** 2) / 0.04)
                    + 1.2 * torch.exp(-((ang_v[:, 2] - tw[:, 2]) ** 2) / 0.20)
                    - 1.5 * (g_b[:, 0].square() + g_b[:, 1].square())
                    - 0.05 * (ang_v[:, 0].square() + ang_v[:, 1].square())
                    - 0.15 * delta_leg.square().sum(dim=-1)
                    - 0.25 * (delta_leg - prev_delta).square().sum(dim=-1)
                    - 6.0 * fell.float()
                )
                prev_delta = delta_leg

                b_feat[t], b_act[t], b_logp[t], b_val[t], b_rew[t], b_done[t], b_gate[t] = (
                    feat,
                    raw_delta,
                    logp,
                    val,
                    rew,
                    done.float(),
                    gate,
                )
                falls += int(fell.sum().item())

                if done.any():
                    d_ids = done.nonzero(as_tuple=False).squeeze(-1)
                    reset_subset(d_ids)
                    sample_terrains(d_ids)
                    bench.set_commands(tw, body)
                    next_obs[d_ids] = bench.refresh_obs()["actor"][d_ids]
                    sidecar.reset(d_ids)
                    prev_delta[d_ids] = 0.0
                obs = next_obs

        with torch.no_grad():
            o_n, z_cur, err_vec, s_cur, s_ema = sidecar.observe(obs, update_ema=False)
            _, _, last_val = adapter(JEPAResidualPolicy.build_features(o_n, z_cur, err_vec, s_cur, s_ema))
            adv = torch.zeros_like(b_rew)
            gae = torch.zeros(n_envs, device=dev)
            for t in reversed(range(rollout_steps)):
                nv = last_val if t == rollout_steps - 1 else b_val[t + 1]
                nt = 1.0 - b_done[t]
                gae = (b_rew[t] + 0.985 * nv * nt - b_val[t]) + 0.985 * 0.95 * nt * gae
                adv[t] = gae
            ret = adv + b_val

        f_feat = b_feat.reshape(-1, feat_dim)
        f_act = b_act.reshape(-1, len(leg_idx))
        f_logp = b_logp.reshape(-1)
        f_adv = (adv.reshape(-1) - adv.mean()) / (adv.std() + 1e-8)
        f_ret = ret.reshape(-1)
        f_gate = b_gate.reshape(-1)

        for _ in range(4):
            perm = torch.randperm(f_feat.size(0), device=dev)
            for start in range(0, f_feat.size(0), 1024):
                idx = perm[start : start + 1024]
                mean, std, val = adapter(f_feat[idx])
                dist = torch.distributions.Normal(mean, std)
                ratio = (dist.log_prob(f_act[idx]).sum(dim=-1) - f_logp[idx]).exp()
                w = f_gate[idx].clamp_min(0.05)
                pg = -(torch.minimum(ratio * f_adv[idx], ratio.clamp(0.8, 1.2) * f_adv[idx]) * w).mean()
                loss = pg + 0.5 * F.mse_loss(val, f_ret[idx]) - 0.003 * dist.entropy().sum(dim=-1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                opt.step()

        if it % 20 == 0 or it == 1:
            print(
                f"iter {it:3d}/{args.iters} ({time.time() - t0:5.1f}s) | "
                f"rew={b_rew.mean().item():+.3f} | falls={falls:3d} | gate={b_gate.mean().item():.2f}"
            )

    save_path = out_dir / "jepa_ice_adapter.pt"
    torch.save({"adapter_state": adapter.state_dict(), "leg_idx": leg_idx.cpu(), "max_delta": adapter.max_delta}, save_path)
    print(f"Saved zero-harm ice adapter -> {save_path}")
    env.close()


def cmd_eval(args: argparse.Namespace) -> None:
    """Evaluate Stock vs CleanJepa-Reflex vs CleanJepa-Residual across terrains."""
    dev = pick_device(args.device)
    out_dir = Path(args.out_dir)
    vb, _ = _import_microduck_sim(args.microduck_rl)
    onnx_path = _resolve_velstand_onnx(args.velstand_onnx, out_dir)

    wm, jepa_ckpt = _load_sidecar_checkpoint(out_dir / "jepa_sidecar.pt", dev)
    obs_mean = jepa_ckpt["obs_mean"].to(dev)
    obs_std = jepa_ckpt["obs_std"].to(dev)
    tau99 = float(jepa_ckpt["tau99"])
    cfg = jepa_ckpt["config"]

    adp_ckpt = torch.load(out_dir / "jepa_ice_adapter.pt", map_location=dev, weights_only=False)
    leg_idx = adp_ckpt["leg_idx"].to(dev)
    adapter = JEPAResidualPolicy(cfg["obs_dim"], cfg["embed_dim"], len(leg_idx), 128, adp_ckpt["max_delta"]).to(dev)
    adapter.load_state_dict(adp_ckpt["adapter_state"])
    adapter.eval()

    n_envs = args.num_envs
    env = vb.build_env(n_envs, str(dev), seed=args.seed)
    base_policy = vb.OnnxMLP(onnx_path, str(dev))
    bench = vb.Bench(env)

    def run_one(mode: str, mf: float, ml: float | None, mr: float | None) -> tuple[float, float, float, float]:
        env.reset()
        _set_friction(env, mf, mu_left=ml, mu_right=mr)
        body = torch.zeros(n_envs, 6, device=dev)
        tw_base = torch.tensor([[args.vx, 0.0, args.wz]], device=dev).expand(n_envs, 3)
        bench.set_commands(tw_base, body)
        o = bench.refresh_obs()["actor"]
        sidecar = ProprioJEPASidecar(wm, obs_mean, obs_std, tau99, n_envs, action_dim=15)

        fallen = torch.zeros(n_envs, dtype=torch.bool, device=dev)
        vx_sum = torch.zeros(n_envs, device=dev)
        d_rms_sum = 0.0
        s_sum = 0.0
        with torch.no_grad():
            for _ in range(args.eval_steps):
                o_n, zc, ev, sc, se = sidecar.observe(o)
                gate = JEPAResidualPolicy.surprise_gate(se)
                if mode == "reflex":
                    scale = (1.0 - 0.65 * gate)[:, None]
                    bench.set_commands(tw_base * scale, body)
                    ac = base_policy(bench.refresh_obs()["actor"])
                    d_rms = 0.0
                elif mode == "jepa":
                    bench.set_commands(tw_base, body)
                    mean, _, _ = adapter(JEPAResidualPolicy.build_features(o_n, zc, ev, sc, se))
                    delta = gate[:, None] * mean
                    ac = base_policy(o).clone()
                    ac[:, leg_idx] += delta
                    d_rms = float(delta.pow(2).mean().sqrt().item())
                else:
                    bench.set_commands(tw_base, body)
                    ac = base_policy(o)
                    d_rms = 0.0
                sidecar.push(zc, ac)
                o = env.step(ac)[0]["actor"]
                fallen |= (bench.robot.data.root_link_pos_w[:, 2] < 0.082) | (
                    bench.robot.data.projected_gravity_b[:, 2] > -0.58
                )
                vx_sum += bench.robot.data.root_link_lin_vel_b[:, 0]
                d_rms_sum += d_rms
                s_sum += float(sc.mean().item())
        return (
            float((~fallen).float().mean().item() * 100.0),
            float((vx_sum / args.eval_steps).mean().item()),
            d_rms_sum / args.eval_steps,
            s_sum / args.eval_steps,
        )

    terrains = [
        ("Flat (mu=1.00)", 1.00, None, None),
        ("Tile (mu=0.25)", 0.25, None, None),
        ("Ice  (mu=0.12)", 0.12, None, None),
        ("Ice  (mu=0.08)", 0.08, None, None),
        ("WetSock (L=0.10, R=1.0)", 1.00, 0.10, 1.00),
    ]
    print(f"\n=== Evaluation (N={n_envs}, {args.eval_steps / 50:.1f}s, vx={args.vx}, wz={args.wz}) ===")
    for label, mf, ml, mr in terrains:
        s0, v0, _, _ = run_one("stock", mf, ml, mr)
        s1, v1, _, _ = run_one("reflex", mf, ml, mr)
        s2, v2, d2, sur2 = run_one("jepa", mf, ml, mr)
        print(
            f"{label:24s} | Stock: {s0:5.1f}% (vx={v0:+.3f}) | "
            f"Reflex: {s1:5.1f}% (vx={v1:+.3f}) | "
            f"CleanJepa: {s2:5.1f}% (vx={v2:+.3f}, da={d2:.4f}, S={sur2:.2f}x)"
        )
    env.close()


def _load_hud_font(size: int) -> Any:
    from PIL import ImageFont

    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if os.path.exists(candidate):
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def cmd_render(args: argparse.Namespace) -> None:
    """Render a side-by-side Stock vs CleanJepa comparison MP4 on slippery ice."""
    import mediapy  # type: ignore[import-not-found]
    import numpy as np
    from PIL import Image, ImageDraw

    dev = pick_device(args.device)
    out_dir = Path(args.out_dir)
    vb, _ = _import_microduck_sim(args.microduck_rl)
    onnx_path = _resolve_velstand_onnx(args.velstand_onnx, out_dir)

    wm, jepa_ckpt = _load_sidecar_checkpoint(out_dir / "jepa_sidecar.pt", dev)
    obs_mean, obs_std, tau99 = jepa_ckpt["obs_mean"].to(dev), jepa_ckpt["obs_std"].to(dev), float(jepa_ckpt["tau99"])
    cfg = jepa_ckpt["config"]
    adp_ckpt = torch.load(out_dir / "jepa_ice_adapter.pt", map_location=dev, weights_only=False)
    leg_idx = adp_ckpt["leg_idx"].to(dev)
    adapter = JEPAResidualPolicy(cfg["obs_dim"], cfg["embed_dim"], len(leg_idx), 128, adp_ckpt["max_delta"]).to(dev)
    adapter.load_state_dict(adp_ckpt["adapter_state"])
    adapter.eval()
    base_policy = vb.OnnxMLP(onnx_path, str(dev))

    font_hdr = _load_hud_font(15)
    font_sm = _load_hud_font(13)

    def draw_hud(frame: Any, title: str, accent: tuple[int, int, int], s_val: float, d_rms: float, fallen: bool, vx: float) -> Any:
        img = Image.fromarray(frame)
        draw = ImageDraw.Draw(img, "RGBA")
        w, h = img.size
        draw.rectangle([0, 0, w, 44], fill=(12, 16, 24, 215))
        draw.rectangle([0, 0, 6, 44], fill=(*accent, 255))
        draw.text((16, 13), f"{title}  |  Ice (mu={args.mu:.2f})", fill=(245, 248, 255, 255), font=font_hdr)
        if fallen:
            bg, txt = (210, 48, 48, 240), "FALLEN"
        elif s_val >= 1.15:
            bg, txt = (230, 145, 25, 240), "SLIP DETECTED"
        else:
            bg, txt = (34, 175, 95, 240), "NOMINAL"
        draw.rectangle([w - 148, 8, w - 12, 36], fill=bg)
        draw.text((w - 138, 14), txt, fill=(255, 255, 255, 255), font=font_sm)

        draw.rectangle([0, h - 50, w, h], fill=(12, 16, 24, 215))
        bx0, by0, bx1, by1 = 16, h - 22, 206, h - 10
        draw.text((16, h - 42), f"JEPA Surprise: {s_val:.2f}x", fill=(220, 230, 245, 255), font=font_sm)
        draw.rectangle([bx0, by0, bx1, by1], fill=(45, 52, 66, 255))
        fw = int((bx1 - bx0) * min(max(s_val / 3.0, 0.0), 1.0))
        col = (34, 197, 94, 255) if s_val < 1.0 else ((245, 158, 11, 255) if s_val < 1.8 else (239, 68, 68, 255))
        if fw > 0:
            draw.rectangle([bx0, by0, bx0 + fw, by1], fill=col)
        tx = bx0 + int((bx1 - bx0) / 3.0)
        draw.line([(tx, by0 - 2), (tx, by1 + 2)], fill=(255, 255, 255, 230), width=2)
        draw.text(
            (230, h - 42),
            f"Leg Reflex da: {d_rms:.3f} rad",
            fill=(165, 230, 255, 255) if d_rms > 0.02 else (150, 160, 175, 255),
            font=font_sm,
        )
        draw.text((230, h - 22), f"Forward vx: {vx:+.2f} m/s", fill=(220, 230, 245, 255), font=font_sm)
        return np.asarray(img)

    def rollout_panel(mode: str) -> list[Any]:
        viewer = {"height": 420, "width": 560, "distance": 0.80, "elevation": -16.0}
        env = vb.build_env(1, str(dev), seed=args.seed, render_mode="rgb_array", viewer=viewer)
        bench = vb.Bench(env)
        try:
            env.sim.mj_model.geom_rgba[0] = np.array([0.72, 0.88, 0.98, 1.0], dtype=np.float32)
        except Exception:
            pass
        env.reset()
        _set_friction(env, args.mu)
        w, x, y, z = env.scene["robot"].data.root_link_quat_w[0].tolist()
        yaw = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        env._offline_renderer._cfg.azimuth = yaw + 130.0

        body = torch.zeros(1, 6, device=dev)
        tw = torch.tensor([[args.vx, 0.0, args.wz]], device=dev)
        bench.set_commands(tw, body)
        o = bench.refresh_obs()["actor"]
        sidecar = ProprioJEPASidecar(wm, obs_mean, obs_std, tau99, num_envs=1, action_dim=15)
        fallen = False
        frames = []
        title = "CleanJepa (SIGReg + SADL)" if mode == "jepa" else "Stock velstand (No JEPA)"
        accent = (56, 189, 248) if mode == "jepa" else (248, 113, 113)
        with torch.no_grad():
            for _ in range(args.render_steps):
                bench.set_commands(tw, body)
                o_n, zc, ev, sc, se = sidecar.observe(o)
                gate = JEPAResidualPolicy.surprise_gate(se)
                if mode == "jepa":
                    mean, _, _ = adapter(JEPAResidualPolicy.build_features(o_n, zc, ev, sc, se))
                    delta = gate[:, None] * mean
                    ac = base_policy(o).clone()
                    ac[:, leg_idx] += delta
                    d_rms = float(delta.pow(2).mean().sqrt().item())
                else:
                    ac = base_policy(o)
                    d_rms = 0.0
                sidecar.push(zc, ac)
                o = env.step(ac)[0]["actor"]
                if bench.robot.data.root_link_pos_w[0, 2].item() < 0.082 or bench.robot.data.projected_gravity_b[0, 2].item() > -0.58:
                    fallen = True
                vx_now = float(bench.robot.data.root_link_lin_vel_b[0, 0].item())
                frames.append(draw_hud(env.render(), title, accent, float(sc.item()), d_rms, fallen, vx_now))
        env.close()
        return frames

    f_stock = rollout_panel("stock")
    f_jepa = rollout_panel("jepa")
    divider = np.full((f_stock[0].shape[0], 4, 3), 30, dtype=np.uint8)
    combined = [np.concatenate([a, divider, b], axis=1) for a, b in zip(f_stock, f_jepa, strict=True)]
    video_path = Path(args.video_out) if args.video_out else out_dir / "microduck_cleanjepa_ice.mp4"
    mediapy.write_video(str(video_path), combined, fps=50)
    print(f"Wrote side-by-side comparison video -> {video_path} ({len(combined)} frames @ 50fps)")


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    p = argparse.ArgumentParser(description="Microduck slippery-ice proprioceptive JEPA sidecar (CleanJepa).")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--microduck-rl", required=True, help="Path to local pollen-robotics/microduck_rl clone.")
        sp.add_argument("--velstand-onnx", default=None, help="Path to velstand.onnx (auto-downloads from HF if omitted).")
        sp.add_argument("--out-dir", default="runs/microduck_ice", help="Directory for checkpoints and rendered video.")
        sp.add_argument("--device", default="auto", help="PyTorch device (e.g. cuda, cpu, auto).")
        sp.add_argument("--seed", type=int, default=0, help="Random seed.")

    sp_j = sub.add_parser("train-jepa", help="Collect nominal flat trajectories and train CleanJepa sidecar.")
    add_common(sp_j)
    sp_j.add_argument("--num-envs", type=int, default=256)
    sp_j.add_argument("--embed-dim", type=int, default=64)
    sp_j.add_argument("--history-size", type=int, default=8)
    sp_j.add_argument("--steps", type=int, default=1500)

    sp_a = sub.add_parser("train-adapter", help="Train zero-harm surprise-gated residual leg adapter.")
    add_common(sp_a)
    sp_a.add_argument("--num-envs", type=int, default=512)
    sp_a.add_argument("--iters", type=int, default=220)

    sp_e = sub.add_parser("eval", help="Evaluate Stock vs CleanJepa-Reflex vs CleanJepa-Residual.")
    add_common(sp_e)
    sp_e.add_argument("--num-envs", type=int, default=512)
    sp_e.add_argument("--eval-steps", type=int, default=300)
    sp_e.add_argument("--vx", type=float, default=0.25)
    sp_e.add_argument("--wz", type=float, default=0.40)

    sp_r = sub.add_parser("render", help="Render side-by-side Stock vs CleanJepa ice comparison video.")
    add_common(sp_r)
    sp_r.add_argument("--mu", type=float, default=0.10, help="Ice sliding friction coefficient.")
    sp_r.add_argument("--vx", type=float, default=0.25)
    sp_r.add_argument("--wz", type=float, default=0.35)
    sp_r.add_argument("--render-steps", type=int, default=260)
    sp_r.add_argument("--video-out", default=None, help="Output MP4 path.")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.cmd == "train-jepa":
        cmd_train_jepa(args)
    elif args.cmd == "train-adapter":
        cmd_train_adapter(args)
    elif args.cmd == "eval":
        cmd_eval(args)
    elif args.cmd == "render":
        cmd_render(args)


if __name__ == "__main__":
    main()
