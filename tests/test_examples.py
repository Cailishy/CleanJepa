"""CPU known-answer tests for CleanJepa example scripts."""

from __future__ import annotations

import importlib.util
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import cleanjepa as cj
from cleanjepa.models.vit import TransformerBlock

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def _load_example_module(name: str = "microduck_ice/microduck_ice_jepa"):
    path = EXAMPLES / f"{name}.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_proprio_jepa_trains_with_sigreg_and_sadl() -> None:
    """CleanJepa proprioceptive world model trains cleanly on synthetic trajectories."""
    mod = _load_example_module()
    torch.manual_seed(0)

    # Synthetic linear-dynamics proprioception: o_{t+1} = 0.85 * o_t + A @ a_t + noise
    n_envs, seq_len, obs_dim, act_dim = 16, 20, 12, 4
    proj = torch.randn(act_dim, obs_dim) * 0.3
    obs = torch.zeros(n_envs, seq_len, obs_dim)
    act = torch.randn(n_envs, seq_len, act_dim) * 0.5
    obs[:, 0] = torch.randn(n_envs, obs_dim)
    for t in range(seq_len - 1):
        obs[:, t + 1] = 0.85 * obs[:, t] + act[:, t] @ proj + 0.02 * torch.randn(n_envs, obs_dim)

    wm, obs_mean, obs_std, metrics = mod.train_proprio_jepa(
        obs,
        act,
        device=torch.device("cpu"),
        embed_dim=16,
        history_size=4,
        total_steps=25,
        batch_size=32,
        log_every=0,
    )
    assert obs_mean.shape == (obs_dim,)
    assert obs_std.shape == (obs_dim,)
    assert metrics["loss"] == metrics["loss"]  # finite
    assert metrics["eff_rank"] > 2.0
    assert metrics["emb_min_std"] > 0.05
    assert wm.embed_dim == 16 and wm.history_size == 4


def test_zero_harm_surprise_gate_and_zero_init_policy() -> None:
    """Surprise gate is strictly 0 below lo, linear in [lo, hi], and policy init outputs 0."""
    mod = _load_example_module()
    s = torch.tensor([0.0, 0.5, 0.90, 1.075, 1.25, 3.0])
    gate = mod.JEPAResidualPolicy.surprise_gate(s, lo=0.90, hi=1.25)
    expected = torch.tensor([0.0, 0.0, 0.0, 0.5, 1.0, 1.0])
    torch.testing.assert_close(gate, expected, atol=1e-6, rtol=0.0)

    policy = mod.JEPAResidualPolicy(obs_dim=12, embed_dim=16, num_leg_joints=10, hidden_dim=32)
    feat = torch.randn(5, 12 + 2 * 16 + 2)
    mean, std, val = policy(feat)
    torch.testing.assert_close(mean, torch.zeros(5, 10), atol=0.0, rtol=0.0)
    assert std.shape == (5, 10) and (std > 0).all()
    assert val.shape == (5,)


def test_streaming_sidecar_warmup_exact_surprise_and_reset() -> None:
    """ProprioJEPASidecar outputs exact zero during H warmup steps and exact ||z - z_hat|| / tau99 after."""
    mod = _load_example_module()
    torch.manual_seed(1)
    obs_dim, act_dim, embed_dim, history_size = 10, 4, 8, 3
    wm = mod.build_proprio_world_model(
        obs_dim=obs_dim,
        action_dim=act_dim,
        enc_dim=16,
        enc_hidden=16,
        embed_dim=embed_dim,
        history_size=history_size,
        predictor_depth=1,
        predictor_heads=2,
        predictor_dim_head=8,
        predictor_mlp_dim=16,
        projector_hidden_dim=16,
    ).eval()

    tau99 = 2.0
    sidecar = mod.ProprioJEPASidecar(
        wm,
        obs_mean=torch.zeros(obs_dim),
        obs_std=torch.ones(obs_dim),
        tau99=tau99,
        num_envs=2,
        action_dim=act_dim,
        ema_alpha=0.5,
    )

    for _step in range(history_size):
        o = torch.randn(2, obs_dim)
        _, z_cur, err_vec, s_cur, s_ema = sidecar.observe(o)
        torch.testing.assert_close(err_vec, torch.zeros_like(err_vec))
        torch.testing.assert_close(s_cur, torch.zeros(2))
        torch.testing.assert_close(s_ema, torch.zeros(2))
        sidecar.push(z_cur, torch.randn(2, act_dim))

    # Next tick (step == history_size): peeking with update_ema=False must return the exact
    # next EMA without mutating sidecar.surprise_ema (avoids double-updating at GAE bootstrap).
    o_next = torch.randn(2, obs_dim)
    _, z_peek, err_peek, s_peek, ema_peek = sidecar.observe(o_next, update_ema=False)
    torch.testing.assert_close(sidecar.surprise_ema, torch.zeros(2))

    _, z_cur, err_vec, s_cur, s_ema = sidecar.observe(o_next)
    with torch.no_grad():
        z_pred_ref = wm.predict(sidecar.z_hist, wm.encode_actions(sidecar.a_hist))[:, -1]
    expected_err = z_cur - z_pred_ref
    expected_s = expected_err.norm(dim=-1) / tau99
    torch.testing.assert_close(z_peek, z_cur, atol=0.0, rtol=0.0)
    torch.testing.assert_close(err_peek, expected_err, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(s_peek, expected_s, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(ema_peek, 0.5 * expected_s, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(err_vec, expected_err, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(s_cur, expected_s, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(s_ema, 0.5 * expected_s, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(sidecar.surprise_ema, s_ema, atol=0.0, rtol=0.0)

    # Partial reset clears only env 0
    sidecar.reset(torch.tensor([0]))
    assert sidecar.step_count.tolist() == [0, history_size]
    assert sidecar.surprise_ema[0].item() == 0.0
    assert sidecar.surprise_ema[1].item() == s_ema[1].item()


def test_example_cli_parser() -> None:
    """CLI parses all four subcommands cleanly."""
    mod = _load_example_module()
    parser = mod.build_parser()
    for sub in ("train-jepa", "train-adapter", "eval", "render"):
        args = parser.parse_args([sub, "--microduck-rl", "/tmp/microduck_rl"])
        assert args.cmd == sub


def test_ice_soccer_body_frame_and_phase_features() -> None:
    """ball_in_body_frame rotates world offsets by exact yaw, and extra_dims=1 zero-inits cleanly."""
    soccer = _load_example_module("microduck_ice/microduck_ice_soccer")

    # Robot at (1, 2) facing +90 deg (+y world); ball at (1, 3) is +1.0 m straight ahead in body frame.
    c45 = 0.5**0.5
    robot_xy = torch.tensor([[1.0, 2.0], [0.0, 0.0]])
    quat = torch.tensor([[c45, 0.0, 0.0, c45], [1.0, 0.0, 0.0, 0.0]])
    ball_xy = torch.tensor([[1.0, 3.0], [0.092, -0.042]])
    dx, dy = soccer.ball_in_body_frame(robot_xy, quat, ball_xy)
    torch.testing.assert_close(dx, torch.tensor([1.0, 0.092]), atol=1e-5, rtol=0.0)
    torch.testing.assert_close(dy, torch.tensor([0.0, -0.042]), atol=1e-5, rtol=0.0)

    mod = _load_example_module()
    pol = mod.JEPAResidualPolicy(obs_dim=12, embed_dim=8, num_leg_joints=10, hidden_dim=32, extra_dims=1)
    feat = mod.JEPAResidualPolicy.build_features(
        torch.randn(3, 12),
        torch.randn(3, 8),
        torch.randn(3, 8),
        torch.ones(3),
        torch.ones(3),
        extra=torch.tensor([False, True, False]),
    )
    assert feat.shape == (3, 12 + 16 + 3)
    mean, _, _ = pol(feat)
    torch.testing.assert_close(mean, torch.zeros(3, 10), atol=0.0, rtol=0.0)

    parser = soccer.build_parser()
    for sub in ("train-soccer", "eval", "render"):
        args = parser.parse_args([sub, "--microduck-rl", "/tmp/microduck_rl"])
        assert args.cmd == sub


def test_proprio_jepa_exact_window_length_and_min_trajectories() -> None:
    """train_proprio_jepa accepts T == history_size + 1 and rejects too-short or single-env data."""
    mod = _load_example_module()
    torch.manual_seed(0)
    obs = torch.randn(4, 5, 8)
    act = torch.randn(4, 5, 3)

    _, _, _, metrics = mod.train_proprio_jepa(
        obs,
        act,
        device=torch.device("cpu"),
        embed_dim=8,
        history_size=4,
        total_steps=3,
        batch_size=4,
        log_every=0,
    )
    assert metrics["loss"] == metrics["loss"]

    with pytest.raises(ValueError, match="history_size \\+ 1"):
        mod.train_proprio_jepa(obs[:, :4], act[:, :4], device=torch.device("cpu"), history_size=4, total_steps=1)
    with pytest.raises(ValueError, match="at least 2 trajectories"):
        mod.train_proprio_jepa(obs[:1], act[:1], device=torch.device("cpu"), history_size=4, total_steps=1)


def test_set_friction_env_ids_only_updates_reset_envs() -> None:
    """Per-env friction randomization leaves active (non-reset) environments untouched."""
    mod = _load_example_module()
    soccer = _load_example_module("microduck_ice/microduck_ice_soccer")

    init = torch.ones(4, 128, 3)
    env = SimpleNamespace(sim=SimpleNamespace(model=SimpleNamespace(geom_friction=init.clone())))
    ids = torch.tensor([1, 3])
    mu = torch.tensor([0.10, 0.20])
    mod._set_friction(env, mu, env_ids=ids)
    torch.testing.assert_close(env.sim.model.geom_friction[0], init[0])
    torch.testing.assert_close(env.sim.model.geom_friction[2], init[2])
    torch.testing.assert_close(env.sim.model.geom_friction[1, :, 0], torch.full((128,), 0.10))
    torch.testing.assert_close(env.sim.model.geom_friction[3, :, 0], torch.full((128,), 0.20))

    env_soccer = SimpleNamespace(sim=SimpleNamespace(model=SimpleNamespace(geom_friction=init.clone())))
    soccer._set_soccer_friction(env_soccer, mu, env_ids=ids)
    torch.testing.assert_close(env_soccer.sim.model.geom_friction[0], init[0])
    torch.testing.assert_close(env_soccer.sim.model.geom_friction[2], init[2])
    torch.testing.assert_close(env_soccer.sim.model.geom_friction[1, 0, 0], torch.tensor(0.10))
    torch.testing.assert_close(
        env_soccer.sim.model.geom_friction[1, soccer.BALL_GEOM_INDEX, 0], torch.tensor(0.5)
    )


def test_v2_express_masked_demo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Masked showcase: EMA re-encode, patch/block isolation, leaks, and shared-prefix parity."""
    mod = _load_example_module("v2_express/masked/demo")
    targets: list[torch.Tensor] = []
    orig = mod.F.smooth_l1_loss
    monkeypatch.setattr(mod.F, "smooth_l1_loss", lambda p, t: (targets.append(t), orig(p, t))[1])
    out = mod.main(["--device", "cpu", "--steps", "2"])
    monkeypatch.undo()
    assert len(targets) == 2 and not torch.equal(targets[0], targets[1]) and not targets[-1].requires_grad
    assert mod.PatchEncoder.__module__ == mod.__name__ and mod.PreNormBlock.__module__ == mod.__name__
    assert out["plan_strategy"] == "shared_prefix" and out["target_var"] > 0.0
    assert out["r2"] == pytest.approx(1.0 - out["nmse"], abs=1e-5) and torch.isfinite(torch.tensor(out["final_loss"]))
    with pytest.raises(SystemExit):
        mod.main(["--device", "cpu", "--steps", "0"])

    torch.manual_seed(0)
    B, Mc, K, Mb, D = 4, 6, 3, 3, 32
    enc, pred_net = mod.PatchEncoder(dim=D), mod.BlockPredictor(16, dim=D)
    teacher, images = cj.EMAEncoder(enc), torch.randn(B, 3, 16, 16)
    ctx_idx = torch.arange(Mc).unsqueeze(0).expand(B, -1)
    tgt_blocks = torch.arange(Mc, Mc + K * Mb).reshape(1, K, Mb).expand(B, -1, -1)
    img_pert = images.clone()
    img_pert[:, :, 8:] = torch.randn_like(images[:, :, 8:])
    assert cj.check_visibility(lambda x: cj.gather_tokens(enc(x), ctx_idx), (images,), (img_pert,), grad_input_index=0).passed
    graph = mod.build_masked_graph(ctx_idx, tgt_blocks)
    (plan,) = cj.plan_execution(graph)
    assert plan.strategy == "shared_prefix" and plan.can_share_prefix
    nodes, inputs = {"context": enc, "teacher": teacher}, {"context": images, "teacher": images}
    mask = cj.visibility_attention_mask(Mc, Mb, visibility=plan.visibility)
    def _enc() -> tuple[torch.Tensor, torch.Tensor]:
        mat = cj.encode_once_and_gather(nodes, inputs, graph)
        return mat["block_0"][0], torch.stack([mat[r.name][1] for r in plan.relations], dim=1)
    def _loop() -> tuple[torch.Tensor, torch.Tensor]:
        ctx, tgt = _enc()
        pos = pred_net.pos.expand(B, -1, -1)
        pref, outs = ctx + cj.gather_tokens(pos, ctx_idx), []
        for k in range(K):
            x = torch.cat([pref, pred_net.mask_token + cj.gather_tokens(pos, tgt_blocks[:, k])], 1)
            for blk in pred_net.blocks:
                x = blk(x, attn_mask=mask)
            outs.append(pred_net.out_norm(x[:, Mc:]))
        pred = torch.stack(outs, dim=1)
        return pred, F.smooth_l1_loss(pred, tgt)
    def _planned() -> tuple[torch.Tensor, torch.Tensor]:
        ctx, tgt = _enc()
        pred = pred_net(ctx, ctx_idx, tgt_blocks, plan=plan)
        return pred, F.smooth_l1_loss(pred, tgt)
    assert cj.check_step_equivalence(_loop, _planned, [*enc.parameters(), *pred_net.parameters()]).passed
    ctx_p = cj.gather_tokens(enc(images), ctx_idx).detach()
    pert = tgt_blocks.clone()
    pert[:, 1] = tgt_blocks[:, 2].flip(1)
    def _vis(fn) -> bool:
        return cj.check_visibility(fn, (ctx_p, tgt_blocks), (ctx_p, pert), grad_input_index=0).passed
    assert _vis(lambda c, b: pred_net(c, ctx_idx, b, plan=plan)[:, 0])
    assert not _vis(lambda c, b: pred_net(c, ctx_idx, b, visibility="full")[:, 0])
    bn = nn.BatchNorm1d(D)
    assert not _vis(lambda c, b: bn(pred_net(c, ctx_idx, b, plan=plan).reshape(-1, D)).reshape(B, K, Mb, D)[:, 0])


def test_v2_express_multiview_demo() -> None:
    """Multi-view showcase: view/stat-axes isolation, pooled leaks, and differentiable mean."""
    mod = _load_example_module("v2_express/multiview/demo")
    out = mod.main(["--device", "cpu", "--steps", "2"])
    assert mod.ViewEncoder.__module__ == mod.__name__
    assert out["num_global"] < out["num_views"] and out["stat_axes"] == [0]
    assert out["emb_std"] > 0.0 and out["eff_rank"] > 1.0 and torch.isfinite(torch.tensor(out["final_loss"]))
    with pytest.raises(SystemExit):
        mod.main(["--device", "cpu", "--steps", "0"])

    torch.manual_seed(1)
    B, V, Vg, in_dim, D = 8, 4, 2, 16, 24
    views = torch.randn(B, V, in_dim)
    pert = views.clone()
    pert[:, 1] = torch.randn_like(views[:, 1])
    enc = mod.ViewEncoder(in_dim, D)
    rel = mod.build_multiview_relation(B, V, Vg, torch.device("cpu"))
    assert rel.stat_axes == (0,) and not rel.stop_gradient_target
    bn_enc = nn.Sequential(nn.Linear(in_dim, D), nn.BatchNorm1d(D), nn.GELU(), nn.Linear(D, D))
    def _vis(fn) -> bool:
        return cj.check_visibility(fn, (views,), (pert,), grad_input_index=0).passed
    def _gvar(g: torch.Tensor) -> torch.Tensor:
        return g.var(dim=0, unbiased=False)
    assert _vis(lambda x: enc(x)[:, 0])
    assert not _vis(lambda x: bn_enc(x.reshape(B * V, in_dim)).reshape(B, V, D)[:, 0])
    assert _vis(lambda x: cj.reduce_stat_axes(enc(x), rel.stat_axes, _gvar)[0])
    assert not _vis(lambda x: cj.reduce_stat_axes(enc(x), (0, 1), _gvar)[0])
    def _anchor(r: cj.PredictionRelation) -> tuple[torch.Tensor, torch.Tensor]:
        z_all, z_g = cj.encode_once_and_gather({"views": enc}, {"views": views}, [r])[r.name]
        return z_all, (z_all - z_g.mean(dim=1, keepdim=True)).square().mean()
    det = replace(rel, stop_gradient_target=True)
    assert not cj.check_step_equivalence(lambda: _anchor(rel), lambda: _anchor(det), list(enc.parameters())).passed


def test_v2_express_action_demo() -> None:
    """Action showcase: causal/BN/stop-grad controls and independent causal loop parity."""
    mod = _load_example_module("v2_express/action/demo")
    out = mod.main(["--device", "cpu", "--steps", "2"])
    assert mod.ActionDynamics.__module__ == mod.__name__
    assert out["plan_strategy"] == "shared_prefix" and out["branch_max_diff"] > 1e-4
    assert torch.isfinite(torch.tensor(out["final_loss"]))
    with pytest.raises(SystemExit):
        mod.main(["--device", "cpu", "--steps", "0"])

    torch.manual_seed(2)
    B, T, P, obs_dim, act_dim, D = 4, 5, 2, 16, 4, 24
    model = mod.ActionDynamics(obs_dim, act_dim, D, max_steps=T - 1, depth=2)
    assert all(isinstance(b, TransformerBlock) for b in model.blocks)
    obs, act_a = torch.randn(B, T, obs_dim), torch.randn(B, T - 1, act_dim)
    obs_pert, act_b = obs.clone(), act_a.clone()
    obs_pert[:, P:], act_b[:, P:] = torch.randn_like(obs[:, P:]), torch.randn_like(act_b[:, P:])
    (plan,) = cj.plan_execution(mod.build_action_graph(act_a, act_b))
    conds = [r.condition for r in plan.relations if r.condition is not None]
    bn_obs = nn.Sequential(nn.Linear(obs_dim, D), nn.BatchNorm1d(D), nn.GELU())
    def _vis(fn) -> bool:
        return cj.check_visibility(fn, (obs, conds[0]), (obs_pert, conds[1]), grad_input_index=0).passed
    assert _vis(lambda o, a: model.predict(model.encode(o[:, :-1]), a, visibility=plan.visibility)[:, :P])
    assert not _vis(lambda o, a: model.predict(model.encode(o[:, :-1]), a, visibility="full")[:, :P])
    assert not _vis(lambda o, a: model.predict(
        bn_obs(o[:, :-1].reshape(B * (T - 1), obs_dim)).reshape(B, T - 1, D), a, visibility=plan.visibility)[:, :P])
    with torch.no_grad():
        h = model.encode(obs[:, :-1])
        pa, pb = model.predict(h, conds[0], visibility=plan.visibility), model.predict(h, conds[1], visibility=plan.visibility)
        torch.testing.assert_close(pa[:, :P], pb[:, :P], atol=1e-6, rtol=1e-5)
        assert not torch.allclose(pa[:, P:], pb[:, P:], atol=1e-4, rtol=1e-4)
    br_acts, br_tgt = torch.stack([c[:, P:] for c in conds], dim=1), torch.randn(B, 2, T - 1 - P, D)
    def _loop() -> tuple[torch.Tensor, torch.Tensor]:
        z = model.encode(obs[:, :-1])
        pred = torch.stack([model.predict(z, c, visibility=plan.visibility)[:, P:] for c in conds], dim=1)
        return pred, F.mse_loss(pred, br_tgt)
    def _shared() -> tuple[torch.Tensor, torch.Tensor]:
        z = model.encode(obs[:, :-1])
        pred = model.predict_branches(z[:, :P], conds[0][:, :P], z[:, P:].unsqueeze(1).expand(-1, 2, -1, -1), br_acts, plan=plan)
        return pred, F.mse_loss(pred, br_tgt)
    assert cj.check_step_equivalence(_loop, _shared, list(model.parameters())).passed
    def _step(stop: bool) -> tuple[torch.Tensor, torch.Tensor]:
        z = model.encode(obs)
        p = model.predict(z[:, :-1], conds[0], visibility=plan.visibility)
        return p, F.mse_loss(p, cj.resolve_target(z[:, 1:], stop_gradient=stop))
    assert not cj.check_step_equivalence(
        lambda: _step(plan.stop_gradient_target), lambda: _step(not plan.stop_gradient_target),
        list(model.parameters())).passed


def test_v2_understand_diagnostics_and_cost_sweep() -> None:
    """CleanJepa 2.0 Milestone 2 separates collapse from healthy runs and scales monotonically with K."""
    mod = _load_example_module("v2_express/understand")

    diag = mod.diagnose_collapse_vs_healthy(torch.device("cpu"), steps=25)
    assert diag["collapsed"]["target_var"] < diag["healthy"]["target_var"]
    assert diag["collapsed"]["emb_std"] < diag["healthy"]["emb_std"] * 0.5
    assert diag["healthy"]["eff_rank"] > 3.0
    assert diag["healthy"]["r2"] > 0.3

    sweep = mod.sweep_target_blocks_cost(torch.device("cpu"), blocks=(1, 2, 4), repeats=2)["sweep"]
    mflops = [row["pred_forward_mflops"] for row in sweep]
    assert mflops[0] < mflops[1] < mflops[2]
    assert all(row["shared_prefix_mflops"] <= row["pred_forward_mflops"] for row in sweep)
    assert all(row["limiting_stage"] in {"encode", "predict", "loss", "backward", "step"} for row in sweep)


def test_v2_execute_shared_prefix_equivalence_across_two_workloads() -> None:
    """CleanJepa 2.0 Milestone 3 compares all 4 execution paths with exact gradient parity."""
    mod = _load_example_module("v2_express/execute")

    for vis in ("isolated", "causal", "full"):
        row = mod.verify_and_benchmark_workload(
            torch.device("cpu"),
            visibility=vis,
            batch_size=2,
            prefix_len=6,
            num_branches=3,
            branch_len=3,
            dim=16,
            depth=2,
            repeats=2,
        )
        expected = {"folded"} if vis == "full" else {"folded", "packed_masked", "shared_prefix"}
        assert row["equivalence"].keys() == expected
        assert row["timings"].keys() == expected | {"loop"}
        assert row["isolation_passed"]
        assert row["plan_strategy"] == ("folded_batch" if vis == "full" else "shared_prefix")
        for eq in row["equivalence"].values():
            assert eq["passed"] and eq["max_grad_delta"] < 1e-5
        for timing in row["timings"].values():
            assert 0 < timing["p10_ms"] <= timing["median_ms"] <= timing["p90_ms"]
        if vis != "full":
            assert row["analytical_flops_ratio"] > 1
            assert row["analytical_mflops"]["shared_prefix"] < row["analytical_mflops"]["packed_masked"]
            folded = row["timings"]["folded"]["median_ms"]
            shared = row["timings"]["shared_prefix"]["median_ms"]
            assert row["speedup_vs_folded"]["shared_prefix"] == pytest.approx(folded / shared)
