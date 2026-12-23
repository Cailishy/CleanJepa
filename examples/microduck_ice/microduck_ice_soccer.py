#!/usr/bin/env python3
"""Microduck Ice Soccer: walking, kicking a soccer ball, and sticking the landing on slippery ice.

Extends `examples/microduck_ice/microduck_ice_jepa.py` by combining Pollen Robotics' official walking policy
(`velstand.onnx`) and right-foot kicking policy (`ball_kick_right.onnx`) with the same frozen
CleanJepa proprioceptive sidecar (`JEPAWorldModel(LatentMLPEncoder(...))` + `SIGReg` + `SADL`).

Why kicking on ice is hard:
  - On grippy flat ground (`mu = 1.00`), `ball_kick_right.onnx` kicks a 70 mm / 15 g soccer ball
    over 2 meters and stays standing ~100% of the time.
  - On slippery ice (`mu = 0.10-0.14`), lifting the kicking leg causes the support foot to shoot
    out immediately: the stock policy slips and falls on almost every kick.
  - Conditioning `JEPAResidualPolicy(..., extra_dims=1)` on `(obs, z_t, z_t - z_hat_t, S_t, s_ema,
    is_kicking)` gated by CleanJepa surprise stabilizes both the approach and the one-legged kick
    recoil on ice while remaining silent on grippy flat ground.

Example workflow (reusing `jepa_sidecar.pt` from `examples/microduck_ice/microduck_ice_jepa.py train-jepa`):
  python examples/microduck_ice/microduck_ice_soccer.py train-soccer --microduck-rl /path/to/microduck_rl
  python examples/microduck_ice/microduck_ice_soccer.py eval --microduck-rl /path/to/microduck_rl
  MUJOCO_GL=egl python examples/microduck_ice/microduck_ice_soccer.py render --microduck-rl /path/to/microduck_rl
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from cleanjepa import make_adamw, pick_device

# Allow running directly as `python examples/microduck_ice/microduck_ice_soccer.py`.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from microduck_ice_jepa import (  # noqa: E402
    JEPAResidualPolicy,
    ProprioJEPASidecar,
    _import_microduck_sim,
    _load_hud_font,
    _load_sidecar_checkpoint,
    _resolve_velstand_onnx,
    _set_friction,
)

# Soccer ball geom index in the Microduck + MICRODUCK_BALL_CFG MuJoCo scene.
BALL_GEOM_INDEX = 123
# Nominal ball offset in robot body frame for right-foot kick (matches microduck_ball_kick_env_cfg).
KICK_OFFSET_X = 0.092
KICK_OFFSET_Y = -0.042


def ball_in_body_frame(
    robot_pos_xy: torch.Tensor,
    robot_quat_wxyz: torch.Tensor,
    ball_pos_xy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Transform world-frame ball XY position into the robot's heading (yaw) frame.

    Args:
        robot_pos_xy: `(B, 2)` robot root XY in world frame.
        robot_quat_wxyz: `(B, 4)` robot root quaternion `(w, x, y, z)`.
        ball_pos_xy: `(B, 2)` ball center XY in world frame.

    Returns:
        `(dx, dy)` each of shape `(B,)` in the robot body frame (`+x` forward, `+y` left).
    """
    w, x, y, z = (
        robot_quat_wxyz[:, 0],
        robot_quat_wxyz[:, 1],
        robot_quat_wxyz[:, 2],
        robot_quat_wxyz[:, 3],
    )
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    rel = ball_pos_xy - robot_pos_xy
    dx = rel[:, 0] * cy + rel[:, 1] * sy
    dy = -rel[:, 0] * sy + rel[:, 1] * cy
    return dx, dy


def _resolve_kick_onnx(onnx_path: str | None, cache_dir: Path) -> str:
    if onnx_path:
        return str(Path(onnx_path).expanduser().resolve())
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        repo_id="pollen-robotics/microduck-policies",
        filename="ball_kick_right.onnx",
        local_dir=str(cache_dir),
    )


def _build_soccer_env(
    num_envs: int,
    device: str,
    seed: int = 0,
    render_mode: str | None = None,
    viewer: dict[str, Any] | None = None,
) -> Any:
    """Build Microduck `velstand` MuJoCo Warp env augmented with the official soccer ball entity."""
    from mjlab.envs import ManagerBasedRlEnv  # type: ignore[import-not-found]
    from mjlab_microduck.robot.microduck_constants import (  # type: ignore[import-not-found]
        MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG,
        MICRODUCK_BALL_CFG,
    )
    from mjlab_microduck.tasks.backlash import (
        make_backlash_variant,  # type: ignore[import-not-found]
    )
    from mjlab_microduck.tasks.microduck_velstand_env_cfg import (  # type: ignore[import-not-found]
        make_microduck_velstand_env_cfg,
    )

    cfg = make_microduck_velstand_env_cfg(play=False, rough=False)
    cfg = make_backlash_variant(cfg, MICRODUCK_ALLCOLLISIONS_BACKLASH_ROBOT_CFG)
    cfg.scene.entities["ball"] = MICRODUCK_BALL_CFG
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    cfg.episode_length_s = 1e5
    for k in ("fallen_too_long", "time_out", "fell_over"):
        cfg.terminations.pop(k, None)
    for k in ("push_robot", "topple_push"):
        cfg.events.pop(k, None)
    for k in ("prone_init_prob", "fell_over_disable", "terrain_levels"):
        cfg.curriculum.pop(k, None)
    for k in [k for k, c in cfg.curriculum.items() if (c.params or {}).get("event_name") in ("push_robot", "topple_push")]:
        cfg.curriculum.pop(k)
    cfg.events["random_prone_init"].params.update(prone_prob=0.0, crouch_prob=0.0)
    for c in cfg.commands.values():
        c.resampling_time_range = (1e6, 1e6)
    for k, v in (viewer or {}).items():
        setattr(cfg.viewer, k, v)
    env = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode=render_mode)
    env.common_step_counter = 10**9
    return env


def _set_soccer_friction(
    env: Any, mu_floor: float | torch.Tensor, env_ids: torch.Tensor | None = None
) -> None:
    """Apply icy floor/foot friction while keeping the soccer ball surface grippy against the shoe."""
    _set_friction(env, mu_floor, env_ids=env_ids)
    f = env.sim.model.geom_friction.clone()
    rows = slice(None) if env_ids is None else env_ids
    f[rows, BALL_GEOM_INDEX, 0] = 0.5
    f[rows, BALL_GEOM_INDEX, 1] = 0.002
    f[rows, BALL_GEOM_INDEX, 2] = 0.0001
    env.sim.model.geom_friction[:] = f


def _place_ball_relative(
    env: Any,
    dx: float | torch.Tensor,
    dy: float | torch.Tensor,
    env_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    robot, ball = env.scene["robot"], env.scene["ball"]
    dev = env.device
    ids = torch.arange(env.num_envs, device=dev) if env_ids is None else env_ids
    n = ids.numel()
    rpos = robot.data.root_link_pos_w[ids]
    q = robot.data.root_link_quat_w[ids]
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    cy, sy = torch.cos(yaw), torch.sin(yaw)
    dx_t = dx if isinstance(dx, torch.Tensor) else torch.full((n,), float(dx), device=dev)
    dy_t = dy if isinstance(dy, torch.Tensor) else torch.full((n,), float(dy), device=dev)
    pose = torch.zeros(n, 7, device=dev)
    pose[:, 0] = rpos[:, 0] + dx_t * cy - dy_t * sy
    pose[:, 1] = rpos[:, 1] + dx_t * sy + dy_t * cy
    pose[:, 2] = 0.036
    pose[:, 3] = 1.0
    ball.write_root_link_pose_to_sim(pose, env_ids=ids)
    ball.write_root_link_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=ids)
    env.sim.forward()
    return pose[:, :2].clone()


def cmd_train_soccer(args: argparse.Namespace) -> None:
    """Train the zero-harm CleanJepa Ice Soccer residual adapter (walk-up + kick + landing)."""
    torch.manual_seed(args.seed)
    dev = pick_device(args.device)
    out_dir = Path(args.out_dir)
    vb, layout = _import_microduck_sim(args.microduck_rl)
    walk_onnx = _resolve_velstand_onnx(args.velstand_onnx, out_dir)
    kick_onnx = _resolve_kick_onnx(args.kick_onnx, out_dir)

    wm, jepa_ckpt = _load_sidecar_checkpoint(out_dir / "jepa_sidecar.pt", dev)
    for p in wm.parameters():
        p.requires_grad_(False)
    obs_mean, obs_std, tau99 = jepa_ckpt["obs_mean"].to(dev), jepa_ckpt["obs_std"].to(dev), float(jepa_ckpt["tau99"])
    cfg = jepa_ckpt["config"]

    n_envs = args.num_envs
    env = _build_soccer_env(n_envs, str(dev), seed=args.seed)
    bench = vb.Bench(env)
    robot, ball = env.scene["robot"], env.scene["ball"]
    walk_policy = vb.OnnxMLP(walk_onnx, str(dev))
    kick_policy = vb.OnnxMLP(kick_onnx, str(dev))
    leg_idx = torch.tensor(list(layout.LEGS), dtype=torch.long, device=dev)

    adapter = JEPAResidualPolicy(
        cfg["obs_dim"], cfg["embed_dim"], len(leg_idx), hidden_dim=128, max_delta=0.65, extra_dims=1
    ).to(dev)
    opt = make_adamw(adapter.parameters(), lr=4e-4, weight_decay=1e-5, device=dev)
    sidecar = ProprioJEPASidecar(wm, obs_mean, obs_std, tau99, n_envs, action_dim=15)

    body = torch.zeros(n_envs, 6, device=dev)
    tw = torch.zeros(n_envs, 3, device=dev)
    phase = torch.zeros(n_envs, dtype=torch.long, device=dev)  # 0=approach, 1=settle, 2=kick, 3=recover
    timer = torch.zeros(n_envs, dtype=torch.long, device=dev)
    ep_steps = torch.zeros(n_envs, dtype=torch.long, device=dev)
    prev_delta = torch.zeros(n_envs, len(leg_idx), device=dev)
    kicked_flag = torch.zeros(n_envs, dtype=torch.bool, device=dev)

    def sample_terrains(ids: torch.Tensor | None = None) -> None:
        n = n_envs if ids is None else ids.numel()
        if n == 0:
            return
        u = torch.rand(n, device=dev)
        mu = torch.where(
            u < 0.80,
            torch.empty(n, device=dev).uniform_(0.09, 0.18),
            torch.empty(n, device=dev).uniform_(0.85, 1.15),
        )
        _set_soccer_friction(env, mu, env_ids=ids)

    def reset_subset(ids: torch.Tensor) -> None:
        if ids.numel() == 0:
            return
        env.reset(env_ids=ids)
        n = ids.numel()
        stand_drill = torch.rand(n, device=dev) < 0.45
        dx = torch.where(stand_drill, torch.full((n,), KICK_OFFSET_X, device=dev), torch.empty(n, device=dev).uniform_(0.18, 0.30))
        dy = torch.full((n,), KICK_OFFSET_Y, device=dev) + torch.empty(n, device=dev).uniform_(-0.015, 0.015)
        _place_ball_relative(env, dx, dy, env_ids=ids)
        phase[ids] = torch.where(stand_drill, torch.ones(n, dtype=torch.long, device=dev), torch.zeros(n, dtype=torch.long, device=dev))
        timer[ids] = 0
        ep_steps[ids] = 0
        prev_delta[ids] = 0.0
        kicked_flag[ids] = False
        sidecar.reset(ids)

    reset_subset(torch.arange(n_envs, device=dev))
    sample_terrains()

    rollout_steps = 24
    feat_dim = cfg["obs_dim"] + 2 * cfg["embed_dim"] + 3
    t0 = time.time()

    for it in range(1, args.iters + 1):
        b_feat = torch.zeros(rollout_steps, n_envs, feat_dim, device=dev)
        b_act = torch.zeros(rollout_steps, n_envs, len(leg_idx), device=dev)
        b_logp = torch.zeros(rollout_steps, n_envs, device=dev)
        b_val = torch.zeros(rollout_steps, n_envs, device=dev)
        b_rew = torch.zeros(rollout_steps, n_envs, device=dev)
        b_done = torch.zeros(rollout_steps, n_envs, device=dev)
        b_gate = torch.zeros(rollout_steps, n_envs, device=dev)
        falls, hits = 0, 0

        for t in range(rollout_steps):
            dx, dy = ball_in_body_frame(robot.data.root_link_pos_w[:, :2], robot.data.root_link_quat_w, ball.data.root_link_pos_w[:, :2])
            err_x, err_y = dx - KICK_OFFSET_X, dy - KICK_OFFSET_Y

            lined = (phase == 0) & (dx > 0.065) & (dx < 0.125) & (dy > -0.072) & (dy < -0.012) & (ep_steps >= 10)
            phase = torch.where(lined, torch.ones_like(phase), phase)
            timer = torch.where(lined, torch.zeros_like(timer), timer)
            to_kick = (phase == 1) & (timer >= 15)
            phase = torch.where(to_kick, torch.full_like(phase, 2), phase)
            timer = torch.where(to_kick, torch.zeros_like(timer), timer)
            to_rec = (phase == 2) & (timer >= 50)
            phase = torch.where(to_rec, torch.full_like(phase, 3), phase)
            timer = torch.where(to_rec, torch.zeros_like(timer), timer)

            tw[:, 0] = torch.where(phase == 0, (1.6 * err_x).clamp(-0.06, 0.28), torch.zeros_like(err_x))
            tw[:, 1] = torch.where(phase == 0, (1.6 * err_y).clamp(-0.08, 0.08), torch.zeros_like(err_y))
            tw[:, 2] = torch.where(phase == 0, (1.8 * torch.atan2(err_y, err_x.clamp_min(0.08))).clamp(-0.5, 0.5), torch.zeros_like(err_x))
            bench.set_commands(tw, body)
            o_cmd = bench.refresh_obs()["actor"]

            with torch.no_grad():
                o_n, zc, ev, sc, se = sidecar.observe(o_cmd)
                is_kick = phase == 2
                gate = JEPAResidualPolicy.surprise_gate(torch.maximum(se, 0.85 * sc), lo=0.88, hi=1.20)
                feat = JEPAResidualPolicy.build_features(o_n, zc, ev, sc, se, extra=is_kick)

                mean, std, val = adapter(feat)
                dist = torch.distributions.Normal(mean, std)
                raw_delta = dist.sample()
                logp = dist.log_prob(raw_delta).sum(dim=-1)
                delta_leg = gate[:, None] * raw_delta.clamp(-adapter.max_delta, adapter.max_delta)

                a_cmd = torch.where(is_kick[:, None], kick_policy(o_cmd), walk_policy(o_cmd)).clone()
                a_cmd[:, leg_idx] += delta_leg
                sidecar.push(zc, a_cmd)
                env.step(a_cmd)
                timer += 1
                ep_steps += 1

                g_b = robot.data.projected_gravity_b
                lin_v = robot.data.root_link_lin_vel_b
                ang_v = robot.data.root_link_ang_vel_b
                ball_v = ball.data.root_link_lin_vel_w[:, :2].norm(dim=-1)
                fell = (robot.data.root_link_pos_w[:, 2] < 0.082) | (g_b[:, 2] > -0.58)
                done = fell | (ep_steps >= 280) | ((phase == 3) & (timer >= 70))

                approach_r = torch.where(
                    phase == 0,
                    2.5 * torch.exp(-((lin_v[:, 0] - tw[:, 0]) ** 2 + (lin_v[:, 1] - tw[:, 1]) ** 2) / 0.03)
                    + 1.5 * lin_v[:, 0].clamp(0.0, 0.25) / 0.25,
                    torch.zeros_like(ball_v),
                )
                kick_r = torch.where(phase >= 2, 4.0 * ball_v.clamp(0.0, 1.2) / 1.2, torch.zeros_like(ball_v))
                hit_now = (phase >= 2) & (ball_v > 0.35) & (~kicked_flag) & (~fell)
                kicked_flag |= hit_now
                hits += int(hit_now.sum().item())

                rew = (
                    2.4 * (-g_b[:, 2]).clamp(0.0, 1.0)
                    + approach_r
                    + kick_r
                    + 3.0 * hit_now.float()
                    - 1.8 * (g_b[:, 0].square() + g_b[:, 1].square())
                    - 0.08 * (ang_v[:, 0].square() + ang_v[:, 1].square())
                    - 0.12 * delta_leg.square().sum(dim=-1)
                    - 0.25 * (delta_leg - prev_delta).square().sum(dim=-1)
                    - 8.0 * fell.float()
                )
                prev_delta = delta_leg
                b_feat[t], b_act[t], b_logp[t], b_val[t], b_rew[t], b_done[t], b_gate[t] = (
                    feat, raw_delta, logp, val, rew, done.float(), gate
                )
                falls += int(fell.sum().item())
                if done.any():
                    d_ids = done.nonzero(as_tuple=False).squeeze(-1)
                    reset_subset(d_ids)
                    sample_terrains(d_ids)

        with torch.no_grad():
            bench.set_commands(tw, body)
            o_n, zc, ev, sc, se = sidecar.observe(bench.refresh_obs()["actor"], update_ema=False)
            _, _, last_val = adapter(JEPAResidualPolicy.build_features(o_n, zc, ev, sc, se, extra=phase == 2))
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
            print(f"iter {it:3d}/{args.iters} ({time.time() - t0:5.1f}s) | rew={b_rew.mean().item():+.3f} | falls={falls:3d} | hits={hits:3d}")

    save_path = out_dir / "jepa_ice_soccer_adapter.pt"
    torch.save({"adapter_state": adapter.state_dict(), "leg_idx": leg_idx.cpu(), "max_delta": adapter.max_delta}, save_path)
    print(f"Saved CleanJepa Ice Soccer adapter -> {save_path}")
    env.close()


def cmd_eval(args: argparse.Namespace) -> None:
    """Evaluate Stock vs CleanJepa on Flat & Ice soccer kicks."""
    dev = pick_device(args.device)
    out_dir = Path(args.out_dir)
    vb, _ = _import_microduck_sim(args.microduck_rl)
    walk_policy = vb.OnnxMLP(_resolve_velstand_onnx(args.velstand_onnx, out_dir), str(dev))
    kick_policy = vb.OnnxMLP(_resolve_kick_onnx(args.kick_onnx, out_dir), str(dev))

    wm, jepa_ckpt = _load_sidecar_checkpoint(out_dir / "jepa_sidecar.pt", dev)
    obs_mean, obs_std, tau99 = jepa_ckpt["obs_mean"].to(dev), jepa_ckpt["obs_std"].to(dev), float(jepa_ckpt["tau99"])
    cfg = jepa_ckpt["config"]
    adp_ckpt = torch.load(out_dir / "jepa_ice_soccer_adapter.pt", map_location=dev, weights_only=False)
    leg_idx = adp_ckpt["leg_idx"].to(dev)
    adapter = JEPAResidualPolicy(cfg["obs_dim"], cfg["embed_dim"], len(leg_idx), 128, adp_ckpt["max_delta"], extra_dims=1).to(dev)
    adapter.load_state_dict(adp_ckpt["adapter_state"])
    adapter.eval()

    n_envs = args.num_envs
    env = _build_soccer_env(n_envs, str(dev), seed=args.seed)
    bench = vb.Bench(env)
    robot, ball = env.scene["robot"], env.scene["ball"]
    body = torch.zeros(n_envs, 6, device=dev)
    tw = torch.zeros(n_envs, 3, device=dev)

    print(f"\n=== Microduck Ice Soccer Evaluation (N={n_envs}) ===")
    for label, mu in [("Flat Kick (mu=1.00)", 1.00), ("Ice Kick  (mu=0.14)", 0.14), ("Ice Kick  (mu=0.12)", 0.12), ("Ice Kick  (mu=0.10)", 0.10)]:
        for mode in ("stock", "jepa"):
            env.reset()
            _set_soccer_friction(env, mu)
            b0 = _place_ball_relative(env, KICK_OFFSET_X, KICK_OFFSET_Y)
            bench.set_commands(tw, body)
            o = bench.refresh_obs()["actor"]
            sidecar = ProprioJEPASidecar(wm, obs_mean, obs_std, tau99, n_envs, action_dim=15)
            fell = torch.zeros(n_envs, dtype=torch.bool, device=dev)
            pv = torch.zeros(n_envs, device=dev)
            with torch.no_grad():
                for t in range(140):
                    bench.set_commands(tw, body)
                    on, zc, ev, sc, se = sidecar.observe(o)
                    is_k = torch.full((n_envs,), 15 <= t < 65, dtype=torch.bool, device=dev)
                    ac = (kick_policy(o) if 15 <= t < 65 else walk_policy(o)).clone()
                    if mode == "jepa":
                        g = JEPAResidualPolicy.surprise_gate(torch.maximum(se, 0.85 * sc), lo=0.88, hi=1.20)
                        mean, _, _ = adapter(JEPAResidualPolicy.build_features(on, zc, ev, sc, se, extra=is_k))
                        ac[:, leg_idx] += g[:, None] * mean
                    sidecar.push(zc, ac)
                    o = env.step(ac)[0]["actor"]
                    fell |= (robot.data.root_link_pos_w[:, 2] < 0.082) | (robot.data.projected_gravity_b[:, 2] > -0.58)
                    pv = torch.maximum(pv, ball.data.root_link_lin_vel_w[:, :2].norm(dim=-1))
            disp = (ball.data.root_link_pos_w[:, :2] - b0).norm(dim=-1)
            hit = pv > 0.30
            clean = hit & (~fell)
            print(
                f"{label} | {mode:5s} | surv={(~fell).float().mean() * 100:5.1f}% | "
                f"hit={hit.float().mean() * 100:5.1f}% | kick+stand={clean.float().mean() * 100:5.1f}% | "
                f"dist={disp.mean():.2f}m"
            )
    env.close()


def cmd_render(args: argparse.Namespace) -> None:
    """Render a side-by-side Stock vs CleanJepa Ice Soccer comparison MP4."""
    import mediapy  # type: ignore[import-not-found]
    import numpy as np
    from PIL import Image, ImageDraw

    dev = pick_device(args.device)
    out_dir = Path(args.out_dir)
    vb, _ = _import_microduck_sim(args.microduck_rl)
    walk_policy = vb.OnnxMLP(_resolve_velstand_onnx(args.velstand_onnx, out_dir), str(dev))
    kick_policy = vb.OnnxMLP(_resolve_kick_onnx(args.kick_onnx, out_dir), str(dev))

    wm, jepa_ckpt = _load_sidecar_checkpoint(out_dir / "jepa_sidecar.pt", dev)
    obs_mean, obs_std, tau99 = jepa_ckpt["obs_mean"].to(dev), jepa_ckpt["obs_std"].to(dev), float(jepa_ckpt["tau99"])
    cfg = jepa_ckpt["config"]
    adp_ckpt = torch.load(out_dir / "jepa_ice_soccer_adapter.pt", map_location=dev, weights_only=False)
    leg_idx = adp_ckpt["leg_idx"].to(dev)
    adapter = JEPAResidualPolicy(cfg["obs_dim"], cfg["embed_dim"], len(leg_idx), 128, adp_ckpt["max_delta"], extra_dims=1).to(dev)
    adapter.load_state_dict(adp_ckpt["adapter_state"])
    adapter.eval()

    font_hdr, font_sm = _load_hud_font(15), _load_hud_font(13)
    viewer = {"height": 420, "width": 580, "distance": 1.00, "elevation": -18.0}
    env = _build_soccer_env(1, str(dev), seed=args.seed, render_mode="rgb_array", viewer=viewer)
    bench = vb.Bench(env)
    robot, ball = env.scene["robot"], env.scene["ball"]
    try:
        env.sim.mj_model.geom_rgba[0] = np.array([0.72, 0.88, 0.98, 1.0], dtype=np.float32)
    except Exception:
        pass
    body, tw = torch.zeros(1, 6, device=dev), torch.zeros(1, 3, device=dev)

    def rollout_panel(mode: str) -> list[Any]:
        torch.manual_seed(args.seed)
        env.reset()
        _set_soccer_friction(env, args.mu)
        b0 = _place_ball_relative(env, KICK_OFFSET_X, KICK_OFFSET_Y)
        w, x, y, z = robot.data.root_link_quat_w[0].tolist()
        yaw = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        env._offline_renderer._cfg.azimuth = yaw + 115.0
        bench.set_commands(tw, body)
        o = bench.refresh_obs()["actor"]
        sidecar = ProprioJEPASidecar(wm, obs_mean, obs_std, tau99, 1, action_dim=15)
        fallen = False
        frames = []
        title = "CleanJepa (SIGReg + SADL)" if mode == "jepa" else "Stock ball_kick (No JEPA)"
        accent = (56, 189, 248) if mode == "jepa" else (248, 113, 113)
        with torch.no_grad():
            for t in range(args.render_steps):
                bench.set_commands(tw, body)
                on, zc, ev, sc, se = sidecar.observe(o)
                is_k = 15 <= t < 65
                ac = (kick_policy(o) if is_k else walk_policy(o)).clone()
                d_rms = 0.0
                if mode == "jepa":
                    g = JEPAResidualPolicy.surprise_gate(torch.maximum(se, 0.85 * sc), lo=0.88, hi=1.20)
                    mean, _, _ = adapter(JEPAResidualPolicy.build_features(on, zc, ev, sc, se, extra=torch.tensor([is_k], device=dev)))
                    d = g[:, None] * mean
                    ac[:, leg_idx] += d
                    d_rms = float(d.pow(2).mean().sqrt().item())
                sidecar.push(zc, ac)
                o = env.step(ac)[0]["actor"]
                if robot.data.root_link_pos_w[0, 2].item() < 0.082 or robot.data.projected_gravity_b[0, 2].item() > -0.58:
                    fallen = True
                bdist = float((ball.data.root_link_pos_w[0, :2] - b0[0]).norm().item())
                img = Image.fromarray(env.render())
                draw = ImageDraw.Draw(img, "RGBA")
                iw, ih = img.size
                draw.rectangle([0, 0, iw, 44], fill=(12, 16, 24, 215))
                draw.rectangle([0, 0, 6, 44], fill=(*accent, 255))
                draw.text((16, 13), f"{title}  |  Ice Kick (mu={args.mu:.2f})", fill=(245, 248, 255, 255), font=font_hdr)
                st_txt, st_col = ("FALLEN", (210, 48, 48)) if fallen else (("KICKING!", (37, 99, 235)) if is_k else (("STUCK LANDING", (22, 163, 74)) if t >= 65 else ("READY", (34, 175, 95))))
                draw.rectangle([iw - 156, 8, iw - 12, 36], fill=(*st_col, 240))
                draw.text((iw - 146, 14), st_txt, fill=(255, 255, 255, 255), font=font_sm)
                draw.rectangle([0, ih - 50, iw, ih], fill=(12, 16, 24, 215))
                draw.text((16, ih - 42), f"JEPA Surprise: {sc.item():.2f}x", fill=(220, 230, 245, 255), font=font_sm)
                draw.text((230, ih - 42), f"Leg Reflex da: {d_rms:.3f} rad", fill=(165, 230, 255, 255) if d_rms > 0.02 else (150, 160, 175, 255), font=font_sm)
                draw.text((230, ih - 22), f"Ball Roll: {bdist:.2f} m", fill=(250, 220, 115, 255), font=font_sm)
                frames.append(np.asarray(img))
        return frames

    f_stock, f_jepa = rollout_panel("stock"), rollout_panel("jepa")
    env.close()
    div = np.full((f_stock[0].shape[0], 4, 3), 30, dtype=np.uint8)
    combined = [np.concatenate([a, div, b], axis=1) for a, b in zip(f_stock, f_jepa, strict=True)]
    video_path = Path(args.video_out) if args.video_out else out_dir / "microduck_cleanjepa_ice_soccer.mp4"
    mediapy.write_video(str(video_path), combined, fps=50)
    print(f"Wrote side-by-side Ice Soccer video -> {video_path} ({len(combined)} frames @ 50fps)")


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    p = argparse.ArgumentParser(description="Microduck slippery-ice soccer with CleanJepa sidecar.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--microduck-rl", required=True, help="Path to local pollen-robotics/microduck_rl clone.")
        sp.add_argument("--velstand-onnx", default=None, help="Path to velstand.onnx (auto-downloads if omitted).")
        sp.add_argument("--kick-onnx", default=None, help="Path to ball_kick_right.onnx (auto-downloads if omitted).")
        sp.add_argument("--out-dir", default="runs/microduck_ice", help="Directory containing jepa_sidecar.pt.")
        sp.add_argument("--device", default="auto")
        sp.add_argument("--seed", type=int, default=0)

    sp_t = sub.add_parser("train-soccer", help="Train zero-harm CleanJepa Ice Soccer adapter.")
    add_common(sp_t)
    sp_t.add_argument("--num-envs", type=int, default=256)
    sp_t.add_argument("--iters", type=int, default=260)

    sp_e = sub.add_parser("eval", help="Evaluate Stock vs CleanJepa on Flat and Ice kicks.")
    add_common(sp_e)
    sp_e.add_argument("--num-envs", type=int, default=256)

    sp_r = sub.add_parser("render", help="Render side-by-side Ice Soccer comparison MP4.")
    add_common(sp_r)
    sp_r.add_argument("--mu", type=float, default=0.12)
    sp_r.add_argument("--render-steps", type=int, default=160)
    sp_r.add_argument("--video-out", default=None)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.cmd == "train-soccer":
        cmd_train_soccer(args)
    elif args.cmd == "eval":
        cmd_eval(args)
    elif args.cmd == "render":
        cmd_render(args)


if __name__ == "__main__":
    main()
