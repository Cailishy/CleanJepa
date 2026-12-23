"""Known-answer, checkpoint, training/resume, and hierarchical planning tests for H-JEPA."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from helpers import _load_recipe, _NormalizedDataset, _placeholder_data

from cleanjepa import (
    HierarchicalLevel,
    HierarchicalPlanner,
    HJEPAWorldModel,
    JEPAWorldModel,
    LatentMLPEncoder,
    SequenceActionEncoder,
    SIGReg,
    SVReg,
    VISReg,
    ViTEncoder,
    build_planner,
    check_visibility,
    decreasing_horizon_schedule,
    file_fingerprint,
    from_pretrained,
    hierarchical_horizon_schedules,
    hjepa_level_losses,
)
from cleanjepa.checkpoint import load_world_model, save_world_model
from cleanjepa.training import export_pretrained_bundle

REPO_ROOT = Path(__file__).resolve().parents[1]


def _tiny_hjepa(
    num_levels: int = 2,
    strides: tuple[int, ...] = (2,),
    windows: tuple[int, ...] = (1,),
    encoder_type: str = "latent_mlp",
    embed_dim: int = 16,
    upper_embed_dim: int = 16,
    action_dim: int = 2,
    upper_action_dim: int = 4,
    history_size: int = 3,
    queue_size: int = 32,
) -> HJEPAWorldModel:
    torch.manual_seed(0)
    enc = ViTEncoder(img_size=16, patch_size=4, embed_dim=embed_dim, depth=1, heads=4)
    level1 = JEPAWorldModel(
        enc,
        action_dim=action_dim,
        embed_dim=embed_dim,
        history_size=history_size,
        representation="cls",
        head_mode="direct",
        predictor_depth=1,
        predictor_heads=4,
        predictor_dim_head=8,
        predictor_mlp_dim=32,
        projector_hidden_dim=32,
    )
    uppers: list[HierarchicalLevel] = []
    prev_dim = embed_dim
    for idx in range(num_levels - 1):
        uppers.append(
            HierarchicalLevel(
                input_dim=prev_dim,
                embed_dim=upper_embed_dim,
                action_dim=upper_action_dim,
                temporal_stride=strides[idx],
                temporal_window_size=windows[idx],
                history_size=history_size,
                encoder_type=encoder_type,
                encoder_hidden_dim=32,
                predictor_depth=1,
                predictor_heads=4,
                predictor_dim_head=8,
                predictor_mlp_dim=32,
                projector_hidden_dim=32,
                action_encoder_dim=16,
                action_encoder_heads=2,
                action_encoder_layers=1,
                action_queue_size=queue_size,
            )
        )
        prev_dim = upper_embed_dim
    return HJEPAWorldModel(level1, uppers)


def test_required_level1_steps_and_horizon_schedules_known_answers():
    # 2 levels: H=3, R=1 -> L2=4; stride=2, window=1 -> L1 = (4 - 1) * 2 + 1 = 7.
    m2 = _tiny_hjepa(num_levels=2, strides=(2,), windows=(1,), history_size=3)
    assert m2.required_level1_steps(rollout_steps=1) == 7
    assert m2.required_level1_steps(rollout_steps=2) == (5 - 1) * 2 + 1

    # 3 levels: H=3, R=1 -> L3=4 -> L2=7 -> L1=13.
    m3 = _tiny_hjepa(num_levels=3, strides=(2, 2), windows=(1, 1), history_size=3)
    assert m3.required_level1_steps(rollout_steps=1) == 13

    # With window=3, stride=3, L2=4 -> L1 = (4 - 1) * 3 + 3 = 12 (matches H-JEPA ARCHITECTURE.md).
    mw = _tiny_hjepa(num_levels=2, strides=(3,), windows=(3,), history_size=3)
    assert mw.required_level1_steps(rollout_steps=1) == 12

    # Known-answer decreasing horizon schedules (exact match to H-JEPA / stable-worldmodel).
    assert decreasing_horizon_schedule(6, 3) == [3, 3, 2, 2, 1, 1]
    assert decreasing_horizon_schedule(5, 3) == [3, 2, 2, 1, 1]
    assert decreasing_horizon_schedule(3, 5) == [5, 3, 1]
    assert decreasing_horizon_schedule(1, 5) == [5]

    # Recursive 3-level schedule: L3 decays first; L2 holds pre_decay until L3 hits 1, then decays.
    sched = hierarchical_horizon_schedules(
        eval_budget=12,
        replanning_interval=2,
        level_horizons=[4, 2, 3],
        pre_decay_horizons=[2, 2],
    )
    assert sched[3] == [3, 3, 2, 2, 1, 1]  # tail_start = 4
    assert sched[2] == [2, 2, 2, 2, 2, 1]  # tail of length 2 from horizon 2 -> [2, 1], tail_start = 5
    assert sched[1] == [2, 2, 2, 2, 2, 4]  # tail of length 1 from horizon 4 -> [4]


def test_chunk_states_and_actions_exact_alignment_and_padding():
    lvl = HierarchicalLevel(
        input_dim=4,
        embed_dim=4,
        action_dim=2,
        temporal_stride=2,
        temporal_window_size=3,
        history_size=2,
        predictor_depth=1,
        predictor_heads=2,
        predictor_dim_head=4,
        predictor_mlp_dim=8,
        projector_hidden_dim=8,
        action_encoder_dim=8,
        action_encoder_heads=2,
    )
    # 7 lower steps valued 0..6: starts for (stride=2, window=3) are [0, 2, 4].
    states = torch.arange(7, dtype=torch.float32).reshape(1, 7, 1).expand(1, 7, 4)
    chunks = lvl.chunk_states(states)
    assert chunks.shape == (1, 3, 3, 4)
    assert chunks[0, :, :, 0].tolist() == [[0.0, 1.0, 2.0], [2.0, 3.0, 4.0], [4.0, 5.0, 6.0]]

    # Action chunk t aligns with the last state of state chunk t: starts [2, 4, 6], stride=2.
    # Chunk 0 -> [2, 3], Chunk 1 -> [4, 5], Chunk 2 -> [6, PAD(0)].
    actions = torch.arange(1, 8, dtype=torch.float32).reshape(1, 7, 1).expand(1, 7, 4)
    act_chunks, mask = lvl.chunk_actions(actions, num_chunks=3)
    assert act_chunks.shape == (1, 3, 2, 4)
    assert act_chunks[0, :, :, 0].tolist() == [[3.0, 4.0], [5.0, 6.0], [7.0, 0.0]]
    assert mask[0].tolist() == [[False, False], [False, False], [False, True]]


def test_sparse_level1_encode_matches_dense_bit_for_bit():
    # 3 levels with stride=2, window=1 -> L1=13, so crops discard several Level-1 frames.
    model = _tiny_hjepa(num_levels=3, strides=(2, 2), windows=(1, 1), history_size=2)
    model.eval()
    torch.manual_seed(7)
    pixels = torch.randn(2, model.required_level1_steps(1) + 2, 3, 16, 16)
    actions = torch.randn(2, pixels.size(1), 2)
    fixed = {1: 1, 2: 1, 3: 0}

    dense = model.encode_hierarchical(pixels, actions, sparse_level1_encode=False, crop_starts=fixed)
    sparse = model.encode_hierarchical(pixels, actions, sparse_level1_encode=True, crop_starts=fixed)
    for lvl in (1, 2, 3):
        assert torch.allclose(dense[lvl]["emb"], sparse[lvl]["emb"], atol=1e-6)
        assert torch.allclose(dense[lvl]["act_emb"], sparse[lvl]["act_emb"], atol=1e-6)


def test_end_to_end_gradients_hwm_and_action_queue():
    # H-JEPA: upper-level loss must backprop through lower-level visual encoder and upper action encoder.
    model = _tiny_hjepa(num_levels=2, strides=(2,), windows=(1,), queue_size=6)
    pixels = torch.randn(4, model.required_level1_steps(1), 3, 16, 16)
    actions = torch.randn(4, pixels.size(1), 2)
    encoded = model.encode_hierarchical(pixels, actions, rollout_steps=1)

    # Check queue ring-buffer cap (4 samples inserted, then 4 more -> capped at 6).
    assert model.upper_levels[0].get_latent_action_queue().shape == (4, 4)
    model.encode_hierarchical(pixels, actions, rollout_steps=1)
    assert model.upper_levels[0].get_latent_action_queue().shape == (6, 4)

    loss, stats = hjepa_level_losses(
        model,
        encoded,
        rollout_steps=1,
        reg_fns={1: SIGReg(num_proj=16), 2: SIGReg(num_proj=16)},
        reg_weights={1: 0.09, 2: 0.09},
    )
    assert loss.dtype == torch.float32 and math.isfinite(loss.item())
    assert {"pred_loss_l1", "pred_loss_l2", "reg_loss_l1", "reg_loss_l2"} <= set(stats)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.level1.encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.upper_levels[0].encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.upper_levels[0].predictor.parameters())
    # Step 2: after AdaLN-Zero gates open on step 1, upper action_encoder also receives gradients.
    opt.step()
    opt.zero_grad(set_to_none=True)
    enc2 = model.encode_hierarchical(pixels, actions, rollout_steps=1)
    loss2, _ = hjepa_level_losses(model, enc2, rollout_steps=1)
    loss2.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.upper_levels[0].action_encoder.parameters())

    # HWM baseline: identity upper encoder, no upper SIGReg.
    hwm = _tiny_hjepa(num_levels=2, encoder_type="identity")
    assert isinstance(hwm.upper_levels[0].encoder, torch.nn.Identity)
    px_r2 = torch.randn(4, hwm.required_level1_steps(2), 3, 16, 16)
    act_r2 = torch.randn(4, px_r2.size(1), 2)
    enc_hwm = hwm.encode_hierarchical(px_r2, act_r2, rollout_steps=2)
    loss_hwm, stats_hwm = hjepa_level_losses(
        hwm, enc_hwm, rollout_steps=2, reg_fns={1: SIGReg(num_proj=16), 2: None}, reg_weights={1: 0.09, 2: 0.0}
    )
    assert "rollout_loss_l1" in stats_hwm and "rollout_loss_l2" in stats_hwm
    assert "reg_loss_l2" not in stats_hwm and math.isfinite(loss_hwm.item())


@pytest.mark.parametrize("mixed_regs", [False, True])
def test_hjepa_bf16_autocast_forward_backward_finite(mixed_regs):
    model = _tiny_hjepa(num_levels=2, strides=(2,), windows=(1,), queue_size=8).train()
    pixels = torch.randn(2, model.required_level1_steps(1), 3, 16, 16)
    actions = torch.randn(2, pixels.size(1), 2)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        encoded = model.encode_hierarchical(pixels, actions, rollout_steps=1)
        loss, stats = hjepa_level_losses(
            model,
            encoded,
            rollout_steps=1,
            reg_fns={1: VISReg(), 2: SVReg()} if mixed_regs else {1: SIGReg(num_proj=16), 2: SIGReg(num_proj=16)},
            reg_weights={1: 0.09, 2: 0.09},
        )
    assert torch.isfinite(loss).all()
    assert {"pred_loss_l1", "pred_loss_l2", "reg_loss_l1", "reg_loss_l2"} <= set(stats)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(grad).all() for grad in grads)
    assert any(p.grad is not None for p in model.upper_levels[0].encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.level1.encoder.parameters())


def test_hierarchical_planner_bf16_costs_stay_fp32():
    model = _tiny_hjepa(num_levels=2, strides=(2,), windows=(1,), queue_size=8)
    planner = HierarchicalPlanner(
        model, horizon=2, upper_horizon=2, num_samples=4, n_steps=2, amp="bf16", seed=0
    )
    seen: list[tuple[torch.dtype, torch.dtype]] = []
    original = planner._score_states

    def spy(pred_states, goal_target, *, cost_last_n):
        seen.append((pred_states.dtype, goal_target.dtype))
        return original(pred_states, goal_target, cost_last_n=cost_last_n)

    planner._score_states = spy  # type: ignore[method-assign]
    init_px = torch.randn(2, 1, 3, 16, 16)
    goal_px = torch.randn(2, 1, 3, 16, 16)
    actions = planner.plan(init_px, goal_px, action_dim=2, steps_taken=0, eval_budget=6)
    assert torch.isfinite(actions).all()
    assert seen and all(pair == (torch.float32, torch.float32) for pair in seen)


def test_hjepa_checkpoint_v1_and_v2_round_trip_with_dynamic_queue(tmp_path):
    model = _tiny_hjepa(num_levels=2, strides=(2,), windows=(1,), queue_size=16)
    pixels = torch.randn(3, model.required_level1_steps(1), 3, 16, 16)
    actions = torch.randn(3, pixels.size(1), 2)
    # Populate latent_action_queue to shape (3, 4) — smaller than queue_size=16!
    model.encode_hierarchical(pixels, actions)
    assert model.upper_levels[0].latent_action_queue.shape == (3, 4)

    args = {
        "arch": "hjepa", "encoder": "vit", "img_size": 16, "patch_size": 4, "embed_dim": 16,
        "enc_depth": 1, "enc_heads": 4, "history_size": 3, "head": "direct", "pred_depth": 1,
        "pred_heads": 4, "pred_dim_head": 8, "pred_mlp_dim": 32, "projector_hidden": 32, "num_levels": 2, "strides": [2],
        "windows": [1], "upper_embed_dim": 16, "upper_action_dim": 4, "upper_history_size": 3,
        "upper_encoder": "latent_mlp", "upper_encoder_hidden": 32, "upper_pred_depth": 1,
        "upper_pred_heads": 4, "upper_pred_mlp_dim": 32, "action_encoder_dim": 16,
        "action_encoder_heads": 2, "action_encoder_layers": 1, "action_queue_size": 16,
        "reg": "sigreg", "frameskip": 1,
    }  # fmt: skip
    stats = {"mean": torch.zeros(2), "std": torch.ones(2)}
    path = tmp_path / "hjepa.pt"
    save_world_model(path, model, args, stats)
    loaded, _, saved = load_world_model(path)
    assert isinstance(loaded, HJEPAWorldModel) and loaded.num_levels == 2
    assert saved is not None and torch.equal(saved["std"], stats["std"])
    assert loaded.upper_levels[0].latent_action_queue.shape == (3, 4)
    assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in model.state_dict().items())

    run = tmp_path / "run"
    run.mkdir()
    export_pretrained_bundle(model, run, args, kind="world_model", subdir="pretrained")
    reloaded, bundle = from_pretrained(run / "pretrained", return_config=True)
    assert isinstance(reloaded, HJEPAWorldModel) and bundle["kind"] == "world_model"
    assert reloaded.upper_levels[0].latent_action_queue.shape == (3, 4)
    assert all(torch.equal(v, reloaded.state_dict()[k]) for k, v in model.state_dict().items())

    # Loading a CPU FP32 state_dict into a target model preserves its buffer dtype and device.
    fp64_model = _tiny_hjepa(num_levels=2, strides=(2,), windows=(1,), queue_size=16).to(torch.float64)
    fp64_model.load_state_dict(model.state_dict())
    assert fp64_model.upper_levels[0].latent_action_queue.shape == (3, 4)
    assert fp64_model.upper_levels[0].latent_action_queue.dtype == torch.float64
    meta_lvl = _tiny_hjepa(num_levels=2, strides=(2,), windows=(1,), queue_size=16).upper_levels[0].to("meta")
    meta_lvl._load_from_state_dict(
        {"latent_action_queue": model.upper_levels[0].latent_action_queue.clone()},
        "", {}, False, [], [], [],
    )
    assert meta_lvl.latent_action_queue.shape == (3, 4)
    assert meta_lvl.latent_action_queue.device.type == "meta"


def test_hierarchical_planner_and_cost_ladder_and_action_cost():
    model = _tiny_hjepa(num_levels=3, strides=(2, 2), windows=(1, 1), history_size=2, queue_size=16)
    # Populate queues so queue-based initialization and 2%-98% quantile clipping are exercised.
    px_train = torch.randn(6, model.required_level1_steps(1), 3, 16, 16)
    act_train = torch.randn(6, px_train.size(1), 2)
    model.encode_hierarchical(px_train, act_train)

    init_px = torch.randn(2, 1, 3, 16, 16)
    goal_px = torch.randn(2, 1, 3, 16, 16)

    # 3-level hierarchical planning with cross-level action cost and decreasing schedule.
    planner = HierarchicalPlanner(
        model,
        horizon=2,
        upper_horizon=2,
        num_samples=4,
        n_steps=4,
        action_cost_weight=0.2,
        predictor_context="train",
        receding_horizon=1,
        action_block=1,
        seed=0,
    )
    act = planner.plan(init_px, goal_px, action_dim=2, steps_taken=0, eval_budget=6)
    assert act.shape == (2, 2, 2) and torch.isfinite(act).all()
    # Late in the budget, upper levels reach horizon 1 and are skipped cleanly.
    act_late = planner.plan(init_px, goal_px, action_dim=2, steps_taken=5, eval_budget=6)
    assert act_late.shape == (2, 1, 2) and torch.isfinite(act_late).all()

    # Cost-ladder mode (Level-1 planning scored in Level-3 latent space via dense projection).
    ladder = build_planner("hjepa", model, horizon=2, num_samples=4, n_steps=3, cost_level=3, seed=0)
    act_ladder = ladder.plan(init_px, goal_px, action_dim=2)
    assert act_ladder.shape == (2, 2, 2) and torch.isfinite(act_ladder).all()

    # Model requires_grad flags must be restored after planning.
    assert all(p.requires_grad for p in model.parameters())


def test_hjepa_costs_sum_like_official_criterion():
    # H-JEPA's `JEPA.criterion` and `_action_cost` sum the squared error over the scored steps and the
    # channels; averaging over channels would rescale the state cost against the action cost by D / A.
    import torch.nn.functional as F

    model = _tiny_hjepa(num_levels=2, strides=(2,), windows=(1,), history_size=2, queue_size=16)
    planner = HierarchicalPlanner(model, horizon=2, num_samples=4, n_steps=1, intermediate_cost_weight=0.5)
    torch.manual_seed(0)
    pred, goal = torch.randn(2, 4, 3, 16), torch.randn(2, 1, 1, 16)

    def official(cost_last_n, intermediate_weight):
        cost = F.mse_loss(pred[:, :, -cost_last_n:], goal.expand_as(pred[:, :, -cost_last_n:]), reduction="none")
        if intermediate_weight != 1.0 and cost_last_n > 1:
            weights = cost.new_ones(cost_last_n)
            weights[:-1] = intermediate_weight
            cost = cost * weights.view(1, 1, -1, 1)
        return cost.sum(dim=(2, 3))

    for n in (1, 2, 3):
        assert torch.allclose(planner._score_states(pred, goal, cost_last_n=n), official(n, 0.5))
        level = model.upper_levels[0]
        assert torch.allclose(level.goal_cost(pred, goal, cost_last_n=n, intermediate_weight=0.5), official(n, 0.5))

    # A two-step target with cost_last_n = 3 scores the last two predicted steps against it.
    goal2 = torch.randn(2, 1, 2, 16)
    expected = ((pred[:, :, -2:] - goal2).square() * torch.tensor([0.5, 1.0]).reshape(1, 1, 2, 1)).sum(dim=(-2, -1))
    assert torch.allclose(planner._score_states(pred, goal2, cost_last_n=3), expected)


@pytest.mark.parametrize("mixed_regs", [False, True])
def test_train_hjepa_config_end_to_end_exact_resume_and_eval_plan(monkeypatch, tmp_path, mixed_regs):
    train_hjepa = _load_recipe("train_hjepa")
    eval_plan = _load_recipe("eval_plan")
    monkeypatch.setattr(train_hjepa, "HDF5TrajectoryDataset", _NormalizedDataset)

    # Verify the shipped YAML preset parses cleanly.
    cfg_args = train_hjepa.parse_args(["--config", str(REPO_ROOT / "configs" / "hjepa_l2.yaml"), "--data", "x.h5"])
    assert (cfg_args.arch, cfg_args.num_levels, cfg_args.strides, cfg_args.windows) == ("hjepa", 2, [2], [1])
    assert (cfg_args.lr, cfg_args.upper_lr, cfg_args.upper_encoder) == (5e-5, 1e-5, "latent_mlp")
    # A YAML value outside a flag's choices is refused like the flag itself: fp16 has no GradScaler here.
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("amp: fp16\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        train_hjepa.parse_args(["--config", str(bad_yaml), "--data", "x.h5"])

    data = _placeholder_data(tmp_path)
    common = [
        "--data", data, "--preset", "toy", "--embed-dim", "16", "--enc-depth", "1", "--enc-heads", "4",
        "--pred-depth", "1", "--pred-heads", "4", "--pred-mlp-dim", "32", "--projector-hidden", "32",
        "--upper-embed-dim", "16", "--upper-encoder-hidden", "32", "--upper-pred-depth", "1",
        "--upper-pred-heads", "4", "--upper-pred-mlp-dim", "32", "--action-encoder-dim", "16",
        "--batch-size", "4", "--num-workers", "0", "--epochs", "2", "--seed", "0", "--grad-clip-per-level",
    ]  # fmt: skip

    if mixed_regs:
        common.extend(["--reg", "visreg", "--upper-reg", "svreg"])
        args = train_hjepa.parse_args(common)
        assert args.reg_weight == args.upper_reg_weight == 0.5

    full_dir = tmp_path / "full"
    train_hjepa.main([*common, "--save-dir", str(full_dir)])
    rows = [json.loads(line) for line in (full_dir / "metrics.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and all(math.isfinite(r["loss"]) and "val_pred_loss_l2" in r for r in rows)

    if mixed_regs:
        for key in ("visreg_scale_l1", "visreg_shape_l1", "visreg_center_l1", "svreg_floor_l2", "svreg_proj_std_l2"):
            assert all(math.isfinite(row[key]) for row in rows)

    # --deterministic seeds the run and then switches kernels (patched: the switch is process-wide).
    switched = []
    monkeypatch.setattr(train_hjepa, "enable_determinism", lambda: switched.append(torch.initial_seed()))
    train_hjepa.main([*common, "--epochs", "1", "--deterministic", "--save-dir", str(tmp_path / "deterministic")])
    assert switched == [0]

    # Exact resume from epoch 1 must reproduce epoch 2 weights bit-for-bit.
    resumed_dir = tmp_path / "resumed"
    train_hjepa.main([*common, "--resume", str(full_dir / "epoch_01.pt"), "--save-dir", str(resumed_dir)])
    full_sd = torch.load(full_dir / "epoch_02.pt", map_location="cpu")["model"]
    resumed_sd = torch.load(resumed_dir / "epoch_02.pt", map_location="cpu")["model"]
    assert all(torch.equal(full_sd[k], resumed_sd[k]) for k in full_sd)

    # Changing an experiment setting on resume must be refused.
    with pytest.raises(SystemExit, match="upper_lr"):
        train_hjepa.main(
            [*common, "--upper-lr", "0.005", "--resume", str(full_dir / "epoch_01.pt"), "--save-dir", str(tmp_path / "bad")]
        )

    # Exported cleanjepa/v2 bundle reloads bit-identically via from_pretrained.
    reloaded, bundle = from_pretrained(full_dir / "pretrained", return_config=True)
    assert isinstance(reloaded, HJEPAWorldModel) and bundle["kind"] == "world_model"
    assert set(bundle["metadata"]["action_stats"]) == {"mean", "std"}
    assert bundle["metadata"]["data_fingerprint"] == file_fingerprint(data)
    assert all(torch.equal(full_sd[k], reloaded.state_dict()[k]) for k in full_sd)

    # Closed-loop planning evaluation through eval_plan.py with --planner hjepa on toy world.
    outputs = []
    for name, ckpt in (("pt", full_dir / "epoch_02.pt"), ("v2", full_dir / "pretrained")):
        out = tmp_path / f"plan_{name}.json"
        eval_plan.main(
            ["--env", "toy", "--ckpt", str(ckpt), "--planner", "hjepa",
             "--num-eval", "2", "--horizon", "2", "--upper-horizon", "2", "--budget", "4",
             "--num-samples", "4", "--n-steps", "2", "--device", "cpu", "--out", str(out)]
        )  # fmt: skip
        outputs.append(json.loads(out.read_text()))
    result, v2_result = outputs
    assert result["metrics"]["success_rate"] >= 0.0
    assert result["config"]["planner"] == "hjepa"
    assert result["config"]["max_batch"] is None and result["config"]["compile_rollout"] is False
    assert result["metrics"].keys() == v2_result["metrics"].keys()
    for key, value in result["metrics"].items():
        if key != "plan_ms":
            assert value == pytest.approx(v2_result["metrics"][key], abs=1e-6), key

    # --max-batch and --compile-rollout match the unchunked eager eval_plan.py run on CPU.
    chunked_out = tmp_path / "plan_chunked.json"
    eval_plan.main(
        ["--env", "toy", "--ckpt", str(full_dir / "epoch_02.pt"), "--planner", "hjepa",
         "--num-eval", "2", "--horizon", "2", "--upper-horizon", "2", "--budget", "4",
         "--num-samples", "4", "--n-steps", "2", "--max-batch", "3", "--compile-rollout",
         "--device", "cpu", "--out", str(chunked_out)]
    )  # fmt: skip
    chunked_result = json.loads(chunked_out.read_text())
    assert chunked_result["config"]["max_batch"] == 3 and chunked_result["config"]["compile_rollout"] is True
    for key, value in result["metrics"].items():
        if key != "plan_ms":
            assert chunked_result["metrics"][key] == pytest.approx(value, abs=1e-5), key


def test_latent_mlp_and_sequence_action_encoder_shapes_and_validation():
    mlp = LatentMLPEncoder(16, hidden_dim=32, output_dim=8, final_ln=True)
    assert mlp.embed_dim == 8
    assert mlp(torch.randn(2, 5, 16)).shape == (2, 5, 8)
    with pytest.raises(ValueError, match="return_tokens='cls'"):
        mlp(torch.randn(2, 16), return_tokens="patches")

    # LatentMLPEncoder plugs directly into JEPAWorldModel for vector/proprioceptive states.
    wm = JEPAWorldModel(
        encoder=LatentMLPEncoder(12, hidden_dim=24, output_dim=16),
        action_dim=4,
        embed_dim=8,
        history_size=3,
        representation="cls",
        predictor_depth=1,
        predictor_heads=2,
        predictor_dim_head=8,
        predictor_mlp_dim=16,
        projector_hidden_dim=16,
    ).eval()
    obs = torch.randn(2, 4, 12)
    acts = torch.randn(2, 3, 4)
    feat, emb = wm.encode_features(obs)
    assert feat.shape == (2, 4, 16) and emb.shape == (2, 4, 8)
    pred = wm.predict(emb[:, :-1], wm.encode_actions(acts))
    assert pred.shape == (2, 3, 8)
    roll = wm.rollout(emb[:, :2], torch.randn(2, 4, 4))
    assert roll.shape == (2, 5, 8)

    seq = SequenceActionEncoder(input_dim=16, output_dim=4, d_model=16, nhead=2, max_chunk=4)
    x = torch.randn(2, 3, 4, 16)
    mask = torch.zeros(2, 3, 4, dtype=torch.bool)
    mask[:, -1, -1] = True
    assert seq(x, padding_mask=mask).shape == (2, 3, 4)
    with pytest.raises(ValueError, match="exceeds max_chunk"):
        seq(torch.randn(1, 1, 5, 16))


def test_hierarchical_planner_known_answer_additive_dynamics_and_goal_anchoring():
    # Exact additive dynamics at both levels: s_{t+1} = s_t + a_t, with identity upper encoder and
    # stride=2. Level 2 plans 2 macro-steps (horizon=2) from start=(0,0) to goal=(4, -2), producing
    # an intermediate subgoal near (2, -1); Level 1 plans 2 primitive steps summing to that subgoal.
    class _LinearLevel(torch.nn.Module):
        def __init__(self, stride: int = 1):
            super().__init__()
            self.history_size = 1
            self.embed_dim = 2
            self.action_dim = 2
            self.temporal_stride = stride
            self.temporal_window_size = 1
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def encode_pixels(self, pixels: torch.Tensor) -> torch.Tensor:
            return pixels[:, :, 0, 0, :2]

        def encode_states(self, lower_emb: torch.Tensor, *, stride: int | None = None) -> torch.Tensor:
            s = self.temporal_stride if stride is None else int(stride)
            return lower_emb[:, ::s]

        def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
            return actions

        def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
            return emb + act_emb

        def get_latent_action_queue(self) -> torch.Tensor | None:
            return None

    # Subclass HJEPAWorldModel lightly with exact additive levels so we test exact numerical targets.
    class _ExactHJEPA(HJEPAWorldModel):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.level1 = _LinearLevel(stride=1)
            self.upper_levels = torch.nn.ModuleList([_LinearLevel(stride=2)])

    model = _ExactHJEPA()
    start = torch.zeros(1, 1, 3, 2, 2)
    goal = torch.zeros(1, 1, 3, 2, 2)
    goal[0, 0, 0, 0, 0] = 4.0
    goal[0, 0, 0, 0, 1] = -2.0

    # With upper_horizon=1 (skipped) or cost_level=2: Level 1 must sum its 2 actions to (4, -2).
    planner_direct = HierarchicalPlanner(
        model, horizon=2, upper_horizon=2, num_samples=2, n_steps=80, lr=0.2, cost_level=2, seed=0
    )
    act_direct = planner_direct.plan(start, goal, action_dim=2)
    reached_direct = act_direct.sum(dim=1)  # (1, 2)
    assert torch.allclose(reached_direct, torch.tensor([[4.0, -2.0]]), atol=5e-2)

    # Full 2-level hierarchical planning with upper_horizon=2, num_subgoals=1:
    # Level 2 optimizes 2 steps from (0, 0) to (4, -2); Level 1 reaches Level 2's first waypoint.
    planner_h = HierarchicalPlanner(
        model, horizon=2, upper_horizon=2, num_samples=4, n_steps=80, lr=0.2, seed=0
    )
    act_h = planner_h.plan(start, goal, action_dim=2)
    # Two-step Level-1 displacement moves clearly along the direction toward (4, -2).
    disp = act_h.sum(dim=1)[0]
    assert disp[0] > 0.5 and disp[1] < -0.25

    # Goal anchoring: even when Level 2 runs 0 GD steps (its own rollout stays at (0, 0)),
    # num_subgoals == upper_horizon (2) anchors the final subgoal to the true goal (4, -2),
    # so 4 Level-1 steps (stride=2 -> 2 upper steps) must still land on (4, -2).
    planner_anchor = HierarchicalPlanner(
        model, horizon=4, upper_horizon=2, num_subgoals=2, cost_last_n=1,
        num_samples=1, n_steps=[100, 0], lr=0.2, seed=0,
    )
    act_anchor = planner_anchor.plan(start, goal, action_dim=2)
    assert torch.allclose(act_anchor.sum(dim=1), torch.tensor([[4.0, -2.0]]), atol=5e-2)

    # Exact max_batch parity on additive dynamics across multiple tasks and non-dividing chunks.
    start_b = torch.zeros(2, 1, 3, 2, 2)
    goal_b = torch.zeros(2, 1, 3, 2, 2)
    goal_b[0, 0, 0, 0, :2] = torch.tensor([4.0, -2.0])
    goal_b[1, 0, 0, 0, :2] = torch.tensor([-3.0, 1.5])
    ref_direct = HierarchicalPlanner(
        model, horizon=2, upper_horizon=2, num_samples=5, n_steps=80, lr=0.2, cost_level=2, seed=7
    ).plan(start_b, goal_b, action_dim=2)
    for mb in (1, 3, 7):
        chunked = HierarchicalPlanner(
            model, horizon=2, upper_horizon=2, num_samples=5, n_steps=80, lr=0.2, cost_level=2,
            max_batch=mb, seed=7,
        ).plan(start_b, goal_b, action_dim=2)
        assert torch.equal(chunked, ref_direct)
    assert torch.allclose(ref_direct.sum(dim=1), torch.tensor([[4.0, -2.0], [-3.0, 1.5]]), atol=5e-2)
    # Also verify bit-exact parity when post-step exploration noise is active.
    ref_noisy = HierarchicalPlanner(
        model, horizon=2, upper_horizon=2, num_samples=5, n_steps=15, lr=0.2, cost_level=2, action_noise=0.05, seed=7
    ).plan(start_b, goal_b, action_dim=2)
    chunked_noisy = HierarchicalPlanner(
        model, horizon=2, upper_horizon=2, num_samples=5, n_steps=15, lr=0.2, cost_level=2, action_noise=0.05,
        max_batch=3, seed=7,
    ).plan(start_b, goal_b, action_dim=2)
    assert torch.equal(chunked_noisy, ref_noisy)


def test_hierarchical_planner_max_batch_parity_compile_fallback_and_validation():
    model = _tiny_hjepa(num_levels=3, strides=(2, 2), windows=(1, 1), history_size=2, queue_size=16)
    # Open AdaLN-zero gates across every level so candidate actions produce distinct costs.
    torch.manual_seed(1)
    for mod in model.modules():
        if hasattr(mod, "ada"):
            torch.nn.init.normal_(mod.ada[-1].weight, std=0.2)
    px_train = torch.randn(6, model.required_level1_steps(1), 3, 16, 16)
    act_train = torch.randn(6, px_train.size(1), 2)
    model.encode_hierarchical(px_train, act_train)
    model.eval()

    for bad in (0, -1, -8):
        with pytest.raises(ValueError, match="max_batch"):
            HierarchicalPlanner(model, max_batch=bad)
        with pytest.raises(ValueError, match="max_batch"):
            build_planner("hjepa", model, horizon=2, num_samples=4, n_steps=2, max_batch=bad)

    init_px = torch.randn(2, 2, 3, 16, 16)
    goal_px = torch.randn(2, 1, 3, 16, 16)
    past = torch.randn(2, 1, 2)

    common = dict(
        horizon=2,
        upper_horizon=2,
        num_samples=5,
        n_steps=4,
        action_cost_weight=0.2,
        action_noise=0.02,
        predictor_context="train",
        seed=0,
    )
    ref = HierarchicalPlanner(model, **common).plan(init_px, goal_px, action_dim=2, past_actions=past)

    # Track batch sizes seen by predict() to verify max_batch bounds every rollout call.
    seen_batches: list[int] = []
    orig_predicts = [model.get_level(lvl).predict for lvl in range(1, model.num_levels + 1)]
    for lvl, orig in enumerate(orig_predicts, start=1):
        def _wrap(fn):
            def spy(emb, act_emb):
                seen_batches.append(emb.size(0))
                return fn(emb, act_emb)
            return spy
        model.get_level(lvl).predict = _wrap(orig)  # type: ignore[method-assign]

    try:
        # max_batch=3 does not divide num_samples=5 or B*S=10; max_batch=1 is smaller than B=2.
        for mb in (3, 1):
            seen_batches.clear()
            planner = HierarchicalPlanner(model, max_batch=mb, compile_rollout=True, **common)
            got = planner.plan(init_px, goal_px, action_dim=2, past_actions=past)
            assert seen_batches and max(seen_batches) <= mb
            assert planner._compiled_rollouts == {}  # CPU stayed eager.
            torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)
    finally:
        for lvl, orig in enumerate(orig_predicts, start=1):
            model.get_level(lvl).predict = orig  # type: ignore[method-assign]

    # build_planner forwards max_batch and compile_rollout and matches eager unchunked planning.
    built_ref = build_planner("hjepa", model, horizon=2, num_samples=5, n_steps=3, upper_horizon=2, seed=4)
    built_chunked = build_planner(
        "hjepa", model, horizon=2, num_samples=5, n_steps=3, upper_horizon=2,
        max_batch=3, compile_rollout=True, seed=4,
    )
    assert built_chunked.max_batch == 3 and built_chunked.compile_rollout is True
    torch.testing.assert_close(
        built_chunked.plan(init_px, goal_px, action_dim=2, past_actions=past),
        built_ref.plan(init_px, goal_px, action_dim=2, past_actions=past),
        rtol=1e-5,
        atol=1e-5,
    )
    assert built_chunked._compiled_rollouts == {}


def test_hierarchical_planner_subgoal_alignment_and_past_actions_validation():
    class _AdditiveSubgoalLevel(torch.nn.Module):
        def __init__(self, stride: int = 1, state_scale: float = 1.0):
            super().__init__()
            self.history_size = 1
            self.embed_dim = 2
            self.action_dim = 2
            self.temporal_stride = stride
            self.temporal_window_size = 1
            self.state_scale = state_scale
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def encode_pixels(self, pixels: torch.Tensor) -> torch.Tensor:
            return pixels[:, :, 0, 0, :2]

        def encode_states(self, lower_emb: torch.Tensor, *, stride: int | None = None) -> torch.Tensor:
            s = self.temporal_stride if stride is None else int(stride)
            return lower_emb[:, ::s]

        def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
            return actions

        def encode_macro_actions(
            self,
            lower_act: torch.Tensor,
            *,
            num_chunks: int,
            stride: int | None = None,
            update_queue: bool = True,
        ) -> tuple[torch.Tensor, None]:
            s = self.temporal_stride if stride is None else int(stride)
            chunks = [lower_act[:, c * s : (c + 1) * s].sum(dim=1) for c in range(num_chunks)]
            return torch.stack(chunks, dim=1), None

        def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
            return emb + self.state_scale * act_emb

        def get_latent_action_queue(self) -> torch.Tensor | None:
            return None

    class _ExactHJEPA(HJEPAWorldModel):
        def __init__(self, l1_state_scale: float = 1.0):
            torch.nn.Module.__init__(self)
            self.level1 = _AdditiveSubgoalLevel(stride=1, state_scale=l1_state_scale)
            self.upper_levels = torch.nn.ModuleList([_AdditiveSubgoalLevel(stride=2, state_scale=1.0)])

    start = torch.zeros(1, 1, 3, 2, 2)
    goal = torch.zeros(1, 1, 3, 2, 2)
    goal[0, 0, 0, 0, :2] = torch.tensor([4.0, -2.0])

    # Default horizon=4 with stride=2 produces two upper states [z_2, z_4], while num_subgoals=1
    # targets only the first upper waypoint z_2 = (2, -1). Actions [0:2] must hit (2, -1) directly.
    act_state = HierarchicalPlanner(
        _ExactHJEPA(), horizon=4, upper_horizon=2, num_subgoals=1, cost_last_n=1,
        num_samples=1, n_steps=120, lr=0.2, seed=0,
    ).plan(start, goal, action_dim=2)
    assert torch.allclose(act_state[:, :2].sum(dim=1), torch.tensor([[2.0, -1.0]]), atol=5e-2)
    assert torch.allclose(act_state[:, 2:], torch.zeros(1, 2, 2), atol=1e-6)

    # Reverse mismatch (horizon=2 -> [z_2], num_subgoals=2 -> [g_2=(0,0), g_4=(4,-2)]):
    # Level 1 must align z_2 with g_2=(0, 0), not with the later anchored goal g_4=(4, -2).
    act_short = HierarchicalPlanner(
        _ExactHJEPA(), horizon=2, upper_horizon=2, num_subgoals=2, cost_last_n=1,
        num_samples=1, n_steps=[100, 0], lr=0.2, seed=0,
    ).plan(start, goal, action_dim=2)
    assert torch.allclose(act_short.sum(dim=1), torch.zeros(1, 2), atol=1e-6)

    # Macro-action alignment (state_scale=0 isolates action_cost_weight): horizon=4 -> [A_0, A_1],
    # num_subgoals=1 targets A_0 = (2, -1), so actions [0:2] sum to (2, -1) and [2:4] stay 0.
    act_macro = HierarchicalPlanner(
        _ExactHJEPA(l1_state_scale=0.0), horizon=4, upper_horizon=2, num_subgoals=1, cost_last_n=1,
        action_cost_weight=1.0, num_samples=1, n_steps=120, lr=0.2, seed=0,
    ).plan(start, goal, action_dim=2)
    assert torch.allclose(act_macro[:, :2].sum(dim=1), torch.tensor([[2.0, -1.0]]), atol=5e-2)
    assert torch.allclose(act_macro[:, 2:], torch.zeros(1, 2, 2), atol=1e-6)

    # H > 1 with past_actions=None zero-pads (H - 1) past transitions and matches explicit zeros;
    # mismatched past_actions shapes raise ValueError.
    model = _tiny_hjepa(num_levels=2, strides=(2,), windows=(1,), history_size=3, queue_size=8).eval()
    init_h3 = torch.randn(2, 3, 3, 16, 16)
    goal_1 = torch.randn(2, 1, 3, 16, 16)
    common = dict(horizon=2, upper_horizon=2, num_samples=3, n_steps=2, predictor_context="train", seed=0)
    plan_none = HierarchicalPlanner(model, **common).plan(init_h3, goal_1, action_dim=2, past_actions=None)
    plan_zero = HierarchicalPlanner(model, **common).plan(
        init_h3, goal_1, action_dim=2, past_actions=torch.zeros(2, 2, 2)
    )
    assert plan_none.shape == (2, 2, 2)
    assert torch.equal(plan_none, plan_zero)
    for bad_len in (1, 3):
        with pytest.raises(ValueError, match="past_actions"):
            HierarchicalPlanner(model, **common).plan(
                init_h3, goal_1, action_dim=2, past_actions=torch.zeros(2, bad_len, 2)
            )


@pytest.mark.parametrize("stride,window", [(2, 2), (3, 3)])
def test_project_states_up_causal_alignment_with_encode_all_levels(stride, window):
    model = _tiny_hjepa(num_levels=2, strides=(stride,), windows=(window,), history_size=2).eval()
    torch.manual_seed(11)
    horizon = 4
    rollout_px = torch.randn(2, 1 + horizon, 3, 16, 16)

    with torch.no_grad():
        s_stream = model.level1.encode_pixels(rollout_px).unsqueeze(1)  # (B, 1, 1 + K, D)
        proj_dense = model.project_states_up(s_stream, from_level=1, to_level=2, dense=True)
        proj_strided = model.project_states_up(s_stream, from_level=1, to_level=2, dense=False)

        # Dense projection preserves length (1 + K) and matches encode_all_levels causally at every step.
        assert proj_dense.shape == (2, 1, 1 + horizon, 16)
        for t in range(1 + horizon):
            expected = model.encode_all_levels(rollout_px[:, : t + 1])[2]  # (B, 1, D)
            torch.testing.assert_close(proj_dense[:, 0, t : t + 1, :], expected, atol=1e-6, rtol=1e-5)

        # Strided projection matches encode_all_levels at indices 0, stride, 2*stride, ...
        expected_strided_len = horizon // stride + 1
        assert proj_strided.shape == (2, 1, expected_strided_len, 16)
        for m in range(expected_strided_len):
            expected = model.encode_all_levels(rollout_px[:, : m * stride + 1])[2]
            torch.testing.assert_close(proj_strided[:, 0, m : m + 1, :], expected, atol=1e-6, rtol=1e-5)

        # Short horizons (K < window) still produce K predicted states after index 0 under dense=True.
        short_stream = s_stream[:, :, :2, :]  # K = 1 < window
        proj_short = model.project_states_up(short_stream, from_level=1, to_level=2, dense=True)
        assert proj_short.shape == (2, 1, 2, 16)
        torch.testing.assert_close(
            proj_short[:, 0, 0:1, :], model.encode_all_levels(rollout_px[:, :1])[2], atol=1e-6, rtol=1e-5
        )
        torch.testing.assert_close(
            proj_short[:, 0, 1:2, :], model.encode_all_levels(rollout_px[:, :2])[2], atol=1e-6, rtol=1e-5
        )


@pytest.mark.parametrize("windows", [(1, 3), (2, 2), (2, 3)])
def test_project_states_up_multilevel_per_level_padding_and_causality(windows):
    strides = (2, 2)
    model = _tiny_hjepa(num_levels=3, strides=strides, windows=windows, history_size=2).eval()
    torch.manual_seed(17)
    init_px = torch.randn(2, 1, 3, 16, 16)

    with torch.no_grad():
        s0 = model.level1.encode_pixels(init_px)  # (B, 1, D)
        l3_init = model.encode_all_levels(init_px)[3]  # (B, 1, D)

        for horizon in (1, 2, 4):
            stream = torch.cat([s0, torch.randn(2, horizon, 16)], dim=1).unsqueeze(1)  # (B, 1, 1 + K, D)
            proj_dense = model.project_states_up(stream, from_level=1, to_level=3, dense=True)
            assert proj_dense.shape == (2, 1, 1 + horizon, 16)
            # Single-token l3_init vs multi-token projection differs slightly in FP32 GEMM rounding.
            torch.testing.assert_close(proj_dense[:, 0, 0:1, :], l3_init, atol=1e-5, rtol=1e-5)

            # Composing single-step projections 1->2->3 equals direct 1->3 projection.
            via_l2_dense = model.project_states_up(
                model.project_states_up(stream, from_level=1, to_level=2, dense=True),
                from_level=2,
                to_level=3,
                dense=True,
            )
            torch.testing.assert_close(proj_dense, via_l2_dense, atol=1e-6, rtol=1e-6)

            proj_strided = model.project_states_up(stream, from_level=1, to_level=3, dense=False)
            expected_len = (horizon // strides[0]) // strides[1] + 1
            assert proj_strided.shape == (2, 1, expected_len, 16)
            torch.testing.assert_close(proj_strided[:, 0, 0:1, :], l3_init, atol=1e-5, rtol=1e-5)
            via_l2_strided = model.project_states_up(
                model.project_states_up(stream, from_level=1, to_level=2, dense=False),
                from_level=2,
                to_level=3,
                dense=False,
            )
            torch.testing.assert_close(proj_strided, via_l2_strided, atol=1e-6, rtol=1e-6)

        # Strict causality: perturbing future states past index k must not change projected[:, :, :k+1].
        stream = torch.cat([s0, torch.randn(2, 4, 16)], dim=1).unsqueeze(1)
        perturbed = stream.clone()
        perturbed[:, :, 3:, :] += 5.0
        base_out = model.project_states_up(stream, from_level=1, to_level=3, dense=True)
        pert_out = model.project_states_up(perturbed, from_level=1, to_level=3, dense=True)
        assert torch.equal(base_out[:, :, :3, :], pert_out[:, :, :3, :])

    # Gradient causality and deliberate future-leakage control for the projected initial state.
    grad_stream = torch.cat([s0, torch.randn(2, 5, 16)], dim=1).unsqueeze(1)
    future_perturbed = grad_stream.clone()
    future_perturbed[:, :, 1:, :] = torch.randn_like(future_perturbed[:, :, 1:, :])
    probe = torch.randn(2, 1, 1, 16)

    def _proj_init(x: torch.Tensor, dense: bool) -> torch.Tensor:
        return model.project_states_up(x, from_level=1, to_level=3, dense=dense)[:, :, :1, :]

    def _unpadded_init(x: torch.Tensor, dense: bool) -> torch.Tensor:
        cur = x.reshape(x.size(0) * x.size(1), x.size(2), x.size(3))
        stride_override = 1 if dense else None
        for upper in model.upper_levels:
            cur = upper.encode_states(cur, stride=stride_override)
        return cur.reshape(x.size(0), x.size(1), cur.size(1), cur.size(2))[:, :, :1, :]

    for dense in (True, False):
        vis = check_visibility(
            _proj_init, (grad_stream, dense), (future_perturbed, dense), grad_input_index=0
        )
        assert vis.passed and vis.max_output_delta == 0.0 and vis.max_grad_delta == 0.0

        leaf = grad_stream.detach().clone().requires_grad_(True)
        (grad,) = torch.autograd.grad((_proj_init(leaf, dense) * probe).sum(), leaf)
        assert grad[:, :, :1, :].abs().max().item() > 1e-4
        assert torch.equal(grad[:, :, 1:, :], torch.zeros_like(grad[:, :, 1:, :]))

        # Control: omitting causal front-padding leaks future states and gradients into index 0.
        leak_vis = check_visibility(
            _unpadded_init, (grad_stream, dense), (future_perturbed, dense), grad_input_index=0
        )
        assert not leak_vis.passed and leak_vis.max_output_delta > 1e-4
        assert leak_vis.max_grad_delta is not None and leak_vis.max_grad_delta > 1e-4

        leak_leaf = grad_stream.detach().clone().requires_grad_(True)
        (leak_grad,) = torch.autograd.grad(
            (_unpadded_init(leak_leaf, dense) * probe).sum(), leak_leaf
        )
        assert leak_grad[:, :, 1:, :].abs().max().item() > 1e-4


def test_project_actions_up_causal_alignment_dense_strided_and_multilevel():
    model = _tiny_hjepa(num_levels=3, strides=(2, 2), windows=(2, 3), history_size=2).eval()
    torch.manual_seed(23)

    with torch.no_grad():
        for from_level, act_dim in ((1, 2), (2, 4)):
            lower_mod = model.get_level(from_level)
            upper_mod = model.upper_levels[from_level - 1]
            stride = upper_mod.temporal_stride

            # Include K=1 (< w) and K=4 (>= w) to check both short and multi-chunk horizons.
            for horizon in (1, 4):
                actions = torch.randn(2, 3, horizon, act_dim)  # (B, S, K, A)
                act_emb = lower_mod.encode_actions(actions)  # (B, S, K, D_lower)

                pooled_dense = model.project_actions_up(
                    actions, from_level=from_level, num_states=1 + horizon, dense=True
                )
                assert pooled_dense.shape == (2, 3, horizon, upper_mod.action_dim)
                for t in range(horizon):
                    single_chunk = act_emb[:, :, t : t + 1, :].reshape(6, 1, 1, -1)
                    mask = torch.zeros(6, 1, 1, dtype=torch.bool)
                    expected = upper_mod.action_encoder(single_chunk, padding_mask=mask).reshape(
                        2, 3, upper_mod.action_dim
                    )
                    torch.testing.assert_close(pooled_dense[:, :, t, :], expected, atol=1e-6, rtol=1e-5)

                pooled_strided = model.project_actions_up(
                    actions, from_level=from_level, num_states=1 + horizon, dense=False
                )
                n_strided = horizon // stride
                assert pooled_strided.shape == (2, 3, n_strided, upper_mod.action_dim)
                for c in range(n_strided):
                    chunk = act_emb[:, :, c * stride : (c + 1) * stride, :].reshape(6, 1, stride, -1)
                    mask = torch.zeros(6, 1, stride, dtype=torch.bool)
                    expected = upper_mod.action_encoder(chunk, padding_mask=mask).reshape(
                        2, 3, upper_mod.action_dim
                    )
                    torch.testing.assert_close(pooled_strided[:, :, c, :], expected, atol=1e-6, rtol=1e-5)


def test_project_up_window_one_behavior_preserved():
    model = _tiny_hjepa(num_levels=3, strides=(2, 2), windows=(1, 1), history_size=2).eval()
    torch.manual_seed(31)
    states = torch.randn(2, 3, 5, 16)
    actions = torch.randn(2, 3, 4, 2)

    with torch.no_grad():
        for dense in (False, True):
            stride = 1 if dense else None
            ref = states.reshape(6, 5, 16)
            for upper in model.upper_levels:
                ref = upper.encode_states(ref, stride=stride)
            ref = ref.reshape(2, 3, ref.size(1), ref.size(2))
            got = model.project_states_up(states, from_level=1, to_level=3, dense=dense)
            assert torch.equal(got, ref)

            act_emb = model.level1.encode_actions(actions)
            act_emb = torch.cat([act_emb, act_emb.new_zeros(2, 3, 1, act_emb.size(-1))], dim=2)
            s_act = 1 if dense else model.upper_levels[0].temporal_stride
            n_chunks = (5 - 1) // s_act + 1
            ref_act, _ = model.upper_levels[0].encode_macro_actions(
                act_emb.reshape(6, 5, -1), num_chunks=n_chunks, stride=s_act, update_queue=False
            )
            ref_act = ref_act.reshape(2, 3, n_chunks, model.upper_levels[0].action_dim)[:, :, :-1, :]
            got_act = model.project_actions_up(actions, from_level=1, num_states=5, dense=dense)
            assert torch.equal(got_act, ref_act)


def test_hierarchical_planner_with_temporal_window_gt_1_and_short_horizons():
    torch.manual_seed(0)
    init_px = torch.randn(1, 1, 3, 16, 16)
    goal_px = torch.randn(1, 1, 3, 16, 16)

    # 1. 2-level w=2 under eval_budget: late step skips L2 and decays L1 to horizon=1 (< w).
    m2 = _tiny_hjepa(num_levels=2, strides=(2,), windows=(2,), history_size=2).eval()
    p2 = HierarchicalPlanner(
        m2, horizon=2, upper_horizon=2, num_samples=2, n_steps=2, action_cost_weight=0.2, seed=0
    )
    act_early = p2.plan(init_px, goal_px, action_dim=2, steps_taken=0, eval_budget=6)
    act_late = p2.plan(init_px, goal_px, action_dim=2, steps_taken=5, eval_budget=6)
    assert act_early.shape == (1, 2, 2) and torch.isfinite(act_early).all()
    assert act_late.shape == (1, 1, 2) and torch.isfinite(act_late).all()

    # 2. 2-level w=3 with cost_level=2 and horizon=2 (< w) succeeds, while strided horizon < stride
    # still reports the genuine stride mismatch.
    m2w3 = _tiny_hjepa(num_levels=2, strides=(3,), windows=(3,), history_size=2).eval()
    act_w3 = HierarchicalPlanner(
        m2w3, horizon=2, upper_horizon=2, num_samples=2, n_steps=2, cost_level=2, seed=0
    ).plan(init_px, goal_px, action_dim=2)
    assert act_w3.shape == (1, 2, 2) and torch.isfinite(act_w3).all()
    with pytest.raises(ValueError, match="temporal_stride=3"):
        HierarchicalPlanner(
            m2w3, horizon=2, upper_horizon=2, num_samples=2, n_steps=1, seed=0
        ).plan(init_px, goal_px, action_dim=2)

    # 3. 3-level models with w > 1 on level 3 (and on both upper levels): cost_level=3 with short
    # horizons and full eval_budget lifecycle (early, mid, late steps) with action_cost_weight > 0.
    for windows in ((1, 3), (2, 2)):
        m3 = _tiny_hjepa(num_levels=3, strides=(2, 2), windows=windows, history_size=2).eval()
        for h in (1, 2):
            act_c3 = HierarchicalPlanner(
                m3, horizon=h, upper_horizon=2, num_samples=2, n_steps=2, cost_level=3, seed=0
            ).plan(init_px, goal_px, action_dim=2)
            assert act_c3.shape == (1, h, 2) and torch.isfinite(act_c3).all()
        p3 = HierarchicalPlanner(
            m3, horizon=2, upper_horizon=2, num_samples=2, n_steps=2, action_cost_weight=0.2, seed=0
        )
        for step, exp_h in ((0, 2), (3, 2), (5, 1)):
            act_step = p3.plan(init_px, goal_px, action_dim=2, steps_taken=step, eval_budget=6)
            assert act_step.shape == (1, exp_h, 2) and torch.isfinite(act_step).all()

    # 4. Known-answer closed-form check with a mean-pooling window=2 upper encoder:
    # s_0 = (0, 0), s_1 = a_0 -> padded [0, 0, a_0] -> dense idx 1 is 0.5 * a_0.
    # Reaching goal=(2, -1) in horizon=1 requires a_0 = (4, -2).
    class _MeanWindowLevel(torch.nn.Module):
        def __init__(self, stride: int = 1, window: int = 1):
            super().__init__()
            self.history_size = 1
            self.embed_dim = 2
            self.action_dim = 2
            self.temporal_stride = stride
            self.temporal_window_size = window
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def encode_pixels(self, pixels: torch.Tensor) -> torch.Tensor:
            return pixels[:, :, 0, 0, :2]

        def encode_states(self, lower_emb: torch.Tensor, *, stride: int | None = None) -> torch.Tensor:
            s = self.temporal_stride if stride is None else int(stride)
            w = self.temporal_window_size
            starts = torch.arange(0, lower_emb.size(1) - w + 1, s, device=lower_emb.device)
            windows = torch.stack([lower_emb[:, st : st + w] for st in starts.tolist()], dim=1)
            return windows.mean(dim=2)

        def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
            return actions

        def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
            return emb + act_emb

        def get_latent_action_queue(self) -> torch.Tensor | None:
            return None

    class _ExactWindowHJEPA(HJEPAWorldModel):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.level1 = _MeanWindowLevel(stride=1, window=1)
            self.upper_levels = torch.nn.ModuleList([_MeanWindowLevel(stride=2, window=2)])

    start = torch.zeros(1, 1, 3, 2, 2)
    goal = torch.zeros(1, 1, 3, 2, 2)
    goal[0, 0, 0, 0, :2] = torch.tensor([2.0, -1.0])
    act_exact = HierarchicalPlanner(
        _ExactWindowHJEPA(), horizon=1, upper_horizon=2, num_samples=1, n_steps=150, lr=0.2, cost_level=2, seed=0
    ).plan(start, goal, action_dim=2)
    assert torch.allclose(act_exact[:, 0], torch.tensor([[4.0, -2.0]]), atol=5e-2)
