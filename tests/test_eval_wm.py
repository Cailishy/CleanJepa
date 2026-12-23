"""cleanjepa.checkpoint (world-model checkpoint loading), the planning worlds and MPC policy, and
recipes/eval_plan.py (planning evaluation in Grid9 and swm; the toy world is in test_toy.py)."""

import json
import sys
import types

import pytest
import torch
from helpers import _load_recipe, _NormalizedDataset, _placeholder_data, _toy_args, _train

from cleanjepa import file_fingerprint
from cleanjepa.accel import IMAGENET_MEAN, IMAGENET_STD
from cleanjepa.checkpoint import (
    CHECKPOINT_FORMAT,
    build_world_model,
    check_format,
    export_world_model,
    load_world_model,
    resolve_config,
    save_world_model,
)
from cleanjepa.data import split_episodes
from cleanjepa.hub import load_world_model_for_eval
from cleanjepa.planners import MPCPolicy
from cleanjepa.results import wilson
from cleanjepa.training import export_pretrained_bundle
from cleanjepa.worlds import Grid9PlanningWorld
from cleanjepa.worlds.swm import STATE_CALLABLES, HDF5EvalDataset, SwmPolicyAdapter, select_starts

TINY_CFG = {
    "embed_dim": 32, "enc_depth": 1, "enc_heads": 4, "history_size": 3, "rep": "cls", "head": "direct",
    "pred_depth": 1, "pred_heads": 2, "reg": "sigreg",
}  # fmt: skip


@pytest.mark.parametrize("factorized", [False, True])
def test_eval_restores_predictor_topology(monkeypatch, tmp_path, factorized):
    extra = [*_toy_args(tmp_path), "--rep", "patches", "--epochs", "1", "--save-dir", str(tmp_path)]
    _train(monkeypatch, _load_recipe("train_wm"), *extra, *(["--factorized"] if factorized else []))

    path = tmp_path / "epoch_01.pt"
    model, _, stats = load_world_model(str(path), torch.device("cpu"))
    assert model.predictor.factorized is factorized
    assert set(stats) == {"mean", "std"}

    # Checkpoints written before these fields (and the format version) existed must still load.
    ckpt = torch.load(path, map_location="cpu")
    del ckpt["action_stats"], ckpt["args"]["factorized"], ckpt["args_resolved"], ckpt["format"]
    torch.save(ckpt, path)
    model, _, stats = load_world_model(str(path), torch.device("cpu"))
    assert model.predictor.factorized is False
    assert stats is None


def test_checkpoint_format_versions():
    check_format({"format": CHECKPOINT_FORMAT})
    check_format({})  # Saved before the format version existed: read as v1.
    with pytest.raises(ValueError, match="Unsupported checkpoint format 'cleanjepa.wm/v2'"):
        check_format({"format": "cleanjepa.wm/v2"})


def test_load_world_model_applies_legacy_defaults(tmp_path):
    # An old --synthetic checkpoint: unresolved image sizes (224, 14) that trained at (56, 7), and
    # no projector_act, factorized, or no_projector flags.
    # A patch model, because the factorized default only exists for the token predictor.
    torch.manual_seed(0)
    old = {**TINY_CFG, "rep": "patches"}
    trained = build_world_model({**old, "img_size": 56, "patch_size": 7, "projector_act": "silu"}, 2)
    args = {**old, "synthetic": True, "img_size": 224, "patch_size": 14}
    path = tmp_path / "old.pt"
    torch.save({"model": trained.state_dict(), "args": args}, path)

    model, cfg, stats = load_world_model(str(path))
    assert (cfg["img_size"], cfg["patch_size"]) == (56, 7) and stats is None
    assert isinstance(model.projector.net[2], torch.nn.SiLU) and model.predictor.factorized is False
    assert not model.training and model.action_encoder.net[0].in_features == 2
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in trained.state_dict().items())

    # Resolved or non-synthetic configs keep their recorded sizes, even the old defaults; explicit
    # sizes in an old synthetic run were used as given.
    assert resolve_config({"args": args, "args_resolved": True}) == {**args, "img_size": 224, "patch_size": 14}
    assert resolve_config({"args": {**args, "synthetic": False}})["img_size"] == 224
    assert resolve_config({"args": {**args, "img_size": 28}})["img_size"] == 28
    assert resolve_config({"args": {**TINY_CFG, "synthetic": True}})["patch_size"] == 7  # Missing = default.


def _write_eval_h5(path, lengths=(28, 10), episode_ids=(7, 3), size=8):
    """Episodes as contiguous rows; pixel values and states encode the row index."""
    import h5py
    import numpy as np

    rows = sum(lengths)
    with h5py.File(path, "w") as f:
        f["episode_idx"] = np.repeat(episode_ids, lengths)
        f["step_idx"] = np.concatenate([np.arange(n) for n in lengths])
        f["action"] = np.zeros((rows, 2), dtype=np.float32)
        f["pixels"] = np.arange(rows, dtype=np.uint8)[:, None, None, None] * np.ones((1, size, size, 3), np.uint8)
        f["state"] = np.arange(rows * 7, dtype=np.float32).reshape(rows, 7)
        f["proprio"] = np.arange(rows * 4, dtype=np.float32).reshape(rows, 4)
    return str(path)


def test_select_starts_matches_lewm_sampler():
    np = pytest.importorskip("numpy")
    # Episode 5 has steps 0..3 (valid starts 0..2 for goal_offset 1), episode 9 steps 0..2 (valid 0..1).
    episodes = np.array([5, 5, 5, 5, 9, 9, 9])
    steps = np.array([0, 1, 2, 3, 0, 1, 2])
    # Valid rows are [0, 1, 2, 4, 5]. LeWM samples from range(len(valid) - 1), so asking for 4 of them
    # returns the first four for every seed and never the last valid row 5.
    for seed in range(5):
        rows, eps, starts = select_starts(episodes, steps, goal_offset=1, num_eval=4, seed=seed)
        assert rows.tolist() == [0, 1, 2, 4]
        assert eps.tolist() == [5, 5, 5, 9] and starts.tolist() == [0, 1, 2, 0]

    rows, _, _ = select_starts(episodes, steps, goal_offset=1, num_eval=2, seed=42)
    valid = np.array([0, 1, 2, 4, 5])
    assert rows.tolist() == np.sort(valid[np.random.default_rng(42).choice(4, size=2, replace=False)]).tolist()
    with pytest.raises(ValueError, match="Only 4 selectable start states"):
        select_starts(episodes, steps, goal_offset=1, num_eval=5, seed=0)
    # Drawn from episode 9 only, the valid rows are [4, 5], and the sampler again skips the last one.
    for seed in range(5):
        rows, eps, _ = select_starts(episodes, steps, goal_offset=1, num_eval=1, seed=seed, episodes=[9])
        assert rows.tolist() == [4] and eps.tolist() == [9]
    with pytest.raises(ValueError, match="Only 1 selectable start states"):
        select_starts(episodes, steps, goal_offset=1, num_eval=2, seed=0, episodes=[9])


def test_hdf5_eval_dataset_serves_exact_rows(tmp_path):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    np = pytest.importorskip("numpy")
    # Episode 7 occupies rows 0..5, episode 3 rows 6..9.
    ds = HDF5EvalDataset(_write_eval_h5(tmp_path / "eval.h5", lengths=(6, 4)))
    assert ds.column_names == ["pixels", "state", "proprio", "action"]

    # world.evaluate asks for steps start .. start + goal_offset of each episode.
    chunks = ds.load_chunk(np.array([3, 7]), np.array([1, 2]), np.array([4, 4]))
    assert len(chunks) == 2
    for chunk, want in zip(chunks, [[7, 8, 9], [2, 3]], strict=True):
        px = chunk["pixels"]
        assert isinstance(px, torch.Tensor) and px.dtype == torch.uint8 and px.shape == (len(want), 3, 8, 8)
        assert px[:, 0, 0, 0].tolist() == want and px[:, 2, 7, 7].tolist() == want
        assert torch.equal(chunk["state"], torch.tensor(want, dtype=torch.float32)[:, None] * 7 + torch.arange(7.0))
        assert chunk["proprio"].shape == (len(want), 4) and chunk["action"].shape == (len(want), 2)
    with pytest.raises(IndexError, match="Episode 3 has 4 steps"):
        ds.load_chunk(np.array([3]), np.array([2]), np.array([5]))

    # The row of (episode, step) is computed as offset + step, so shuffled rows must be refused.
    bad = tmp_path / "bad.h5"
    with h5py.File(bad, "w") as f:
        f["episode_idx"] = np.array([0, 0, 1])
        f["step_idx"] = np.array([1, 0, 0])
        f["pixels"] = np.zeros((3, 8, 8, 3), np.uint8)
        f["state"] = np.zeros((3, 7), np.float32)
    with pytest.raises(ValueError, match="contiguous"):
        HDF5EvalDataset(str(bad))


class _StubPlanner:
    """Returns plan[b, t, k] = 100 * call + 10 * t + k for every batch item and records its inputs."""

    def __init__(self, horizon):
        self.horizon, self.calls = horizon, []

    def plan(self, init_pixels, goal_pixels, action_dim):
        self.calls.append((init_pixels, goal_pixels))
        t = torch.arange(self.horizon, dtype=torch.float32)[:, None]
        k = torch.arange(action_dim, dtype=torch.float32)
        return (100.0 * len(self.calls) + 10.0 * t + k).expand(init_pixels.size(0), -1, -1)


def _fake_env(num_envs, raw_dim):
    return types.SimpleNamespace(
        num_envs=num_envs,
        action_space=types.SimpleNamespace(shape=(num_envs, raw_dim)),
        single_action_space=types.SimpleNamespace(shape=(raw_dim,)),
    )


def test_mpc_policy_in_swm_buffers_denormalizes_and_skips_finished_envs():
    np = pytest.importorskip("numpy")
    mean, std = torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])
    planner = _StubPlanner(horizon=3)
    # Blocks of 2 raw 2-D actions; 2 of the 3 planned blocks are kept, so 4 env steps per plan.
    policy = MPCPolicy(planner, mean, std, img_size=8, action_block=2, receding_horizon=2)
    adapter = SwmPolicyAdapter(policy, action_dim=2)
    with pytest.raises(ValueError, match="3 dims"):
        adapter.set_env(_fake_env(3, 3))
    adapter.set_env(_fake_env(3, 2))

    pixels = np.zeros((3, 2, 8, 8, 3), np.uint8)
    pixels[0, -1] = 255  # Env 0's newest frame is white; its older frame stays black.
    info = {"pixels": pixels, "goal": np.zeros((3, 1, 8, 8, 3), np.uint8)}

    def expected(call):
        # Raw step 2t + j is (k = 2j, 2j + 1) of block t, de-normalized with the checkpoint's stats.
        steps = [[100.0 * call + 10 * t + 2 * j + d for d in range(2)] for t in range(2) for j in range(2)]
        return np.array(steps) * std.numpy() + mean.numpy()  # (4, 2)

    first = expected(1)
    for step in range(4):
        out = adapter.get_action(info)
        assert out.shape == (3, 2) and out.dtype == np.float32
        np.testing.assert_allclose(out, np.repeat(first[step][None], 3, axis=0), rtol=1e-6)
    assert len(planner.calls) == 1
    init, goal = planner.calls[0]
    assert init.shape == (3, 1, 3, 8, 8) and goal.shape == (3, 1, 3, 8, 8)
    imagenet_mean, imagenet_std = torch.tensor(IMAGENET_MEAN), torch.tensor(IMAGENET_STD)
    white = (1 - imagenet_mean) / imagenet_std
    assert torch.allclose(init[0, 0, :, 0, 0], white) and torch.allclose(init[1, 0, :, 0, 0], -imagenet_mean / imagenet_std)
    assert torch.allclose(goal[:, 0, :, 3, 3], (-imagenet_mean / imagenet_std).expand(3, 3))

    # The buffers are empty: envs 0 and 2 replan together, env 1 has terminated and gets NaN.
    info["terminated"] = np.array([False, True, False])
    second = expected(2)
    for step in range(4):
        out = adapter.get_action(info)
        assert np.isnan(out[1]).all()
        np.testing.assert_allclose(out[[0, 2]], np.repeat(second[step][None], 2, axis=0), rtol=1e-6)
    assert len(planner.calls) == 2 and planner.calls[1][0].shape[0] == 2
    assert torch.allclose(planner.calls[1][0][0, 0, :, 0, 0], white)  # Env 0 is still the first row.

    info["terminated"] = np.array([True, True, True])
    assert np.isnan(adapter.get_action(info)).all() and len(planner.calls) == 2


def _fake_swm(record):
    """A stand-in for stable_worldmodel that drives the policy the way World.evaluate does."""
    import numpy as np

    class World:
        def __init__(self, env_name, num_envs, image_shape, max_episode_steps):
            record.update(env_name=env_name, num_envs=num_envs, image_shape=image_shape, max_steps=max_episode_steps)
            self.envs = _fake_env(num_envs, 2)

        def set_policy(self, policy):
            self.policy = policy
            policy.set_env(self.envs)

        def evaluate(self, dataset, episodes_idx, start_steps, goal_offset, eval_budget, callables, video):
            assert self.envs.num_envs == len(episodes_idx) and video is None
            record.update(episodes=list(episodes_idx), starts=list(start_steps), callables=callables)
            starts = np.asarray(start_steps)
            chunks = dataset.load_chunk(np.asarray(episodes_idx), starts, starts + goal_offset + 1)
            assert all("state" in c and len(c["state"]) == goal_offset + 1 for c in chunks)
            pixels = np.stack([c["pixels"][:1].permute(0, 2, 3, 1).numpy() for c in chunks])  # (E, 1, H, W, C)
            goal = np.stack([c["pixels"][-1:].permute(0, 2, 3, 1).numpy() for c in chunks])
            terminated = np.zeros(len(chunks), dtype=bool)
            for t in range(eval_budget):
                action = self.policy.get_action({"pixels": pixels, "goal": goal, "terminated": terminated.copy()})
                assert action.shape == (len(chunks), 2)
                assert np.isfinite(action[~terminated]).all() and np.isnan(action[terminated]).all()
                terminated[0] |= t == 1  # Task 0 reaches its goal at step 1.
            return {"success_rate": 100.0 * terminated.mean(), "episode_successes": terminated, "seeds": None}

    return types.SimpleNamespace(World=World)


def test_eval_plan_swm_dry_run_and_closed_loop(monkeypatch, tmp_path, capsys):
    pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    pytest.importorskip("numpy")
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    _train(monkeypatch, train_wm, "--data", _placeholder_data(tmp_path), "--epochs", "1", "--save-dir", str(tmp_path / "real"))
    # A checkpoint of the removed --synthetic flag (in-memory toy data, no action statistics).
    (tmp_path / "synthetic").mkdir()
    legacy = torch.load(tmp_path / "real" / "epoch_01.pt", map_location="cpu")
    legacy["args"]["synthetic"], legacy["action_stats"] = True, None
    torch.save(legacy, tmp_path / "synthetic" / "epoch_01.pt")

    # Steps 0..2 of the 28-step episode have a goal 25 steps later, and LeWM's sampler can pick two of
    # them; the 10-step episode is too short.
    data = _write_eval_h5(tmp_path / "data.h5")
    eval_plan, out = _load_recipe("eval_plan"), tmp_path / "result.json"

    def run(run_name, num_eval, *extra):
        argv = ["--env", "pusht", "--ckpt", str(tmp_path / run_name / "epoch_01.pt"), "--data", data]
        eval_plan.main([*argv, "--num-eval", num_eval, "--out", str(out), *extra])

    capsys.readouterr()
    run("real", "2", "--dry-run")
    result = json.loads(out.read_text())
    assert result["schema"] == "cleanjepa.result/v1" and result["status"] == "preflight_only"
    assert result["kind"] == "plan_swm_preflight" and result["has_action_stats"] is True and result["metrics"] == {}
    assert result["config"]["tasks"] == {"rows": [0, 1], "episodes": [7, 7], "start_steps": [0, 1]}
    assert result["config"]["goal_offset"] == 25 and result["config"]["topk"] == 30 and result["data"]["fingerprint"]
    assert "No rollouts were run" in capsys.readouterr().out

    with pytest.raises(SystemExit, match="Only 2 selectable start states"):
        run("real", "3", "--dry-run")
    with pytest.raises(SystemExit, match="synthetic"):
        run("synthetic", "2", "--dry-run")
    model = types.SimpleNamespace(action_dim=10)
    world = types.SimpleNamespace(action_dim=2, action_block=5)
    eval_plan.check_compatible({"frameskip": 5}, model, world)
    with pytest.raises(SystemExit, match="frameskip"):
        eval_plan.check_compatible({"frameskip": 1}, model, world)
    with pytest.raises(SystemExit, match="action_dim"):
        eval_plan.check_compatible({"frameskip": 5}, model, types.SimpleNamespace(action_dim=3, action_block=5))

    # Without --dry-run the swm World runs the tasks; a fake module checks the wiring end to end.
    record = {}
    monkeypatch.setitem(sys.modules, "stable_worldmodel", _fake_swm(record))
    run("real", "2", "--num-samples", "4", "--topk", "2", "--n-steps", "1", "--budget", "6")
    assert record["env_name"] == "swm/PushT-v1" and record["num_envs"] == 2 and record["max_steps"] == 12
    assert record["image_shape"] == (224, 224) and record["episodes"] == [7, 7] and record["starts"] == [0, 1]
    assert record["callables"] == STATE_CALLABLES
    result = json.loads(out.read_text())
    assert result["kind"] == "plan_swm" and result["episode_successes"] == [True, False]
    assert result["metrics"]["success_rate"] == 0.5 and result["metrics"]["plan_ms"] > 0
    assert result["metrics"]["random/success_rate"] == 0.5
    # Each plan covers 5 blocks x 5 steps = 25 env steps, so 6 steps need a single planner call.
    assert result["planner_calls"] == 1

    # Omitting --ckpt runs only the uniform random baseline on swm worlds.
    base_out = tmp_path / "random_only.json"
    eval_plan.main([
        "--env", "pusht", "--data", str(data), "--num-eval", "2", "--goal-offset", "5",
        "--budget", "6", "--out", str(base_out),
    ])
    base_result = json.loads(base_out.read_text())
    assert base_result["config"]["planner"] is None
    assert base_result["metrics"] == {"random/success_rate": 0.5}
    with pytest.raises(SystemExit):
        eval_plan.parse_args(["--env", "pusht", "--data", str(data), "--held-out"])


def test_eval_plan_held_out_draws_tasks_from_validation_episodes(monkeypatch, tmp_path, capsys):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    np = pytest.importorskip("numpy")
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    _train(monkeypatch, train_wm, "--data", _placeholder_data(tmp_path), "--epochs", "1", "--save-dir", str(tmp_path))
    # Six 27-step episodes (two starts each with a goal 25 steps later), replays of two demonstrations:
    # episodes 0, 2, and 4 start from the state of row 0, episodes 1, 3, and 5 from that of row 27.
    data = _write_eval_h5(tmp_path / "data.h5", lengths=(27,) * 6, episode_ids=range(6))
    with h5py.File(data, "r+") as f:
        state = f["state"][:]
        state[::27] = state[[0, 27] * 3]
        f["state"][...] = state
    eval_plan, out = _load_recipe("eval_plan"), tmp_path / "result.json"
    runs = iter(range(10))

    def held_out_tasks(**changes):
        """Episodes of the --held-out tasks, as if the checkpoint had trained on `data` with these settings."""
        payload = torch.load(tmp_path / "epoch_01.pt", map_location="cpu")
        payload["args"].update(val_fraction=0.5, val_split_seed=0, val_group_key="state")
        payload["data_fingerprint"] = file_fingerprint(data)
        for key, value in changes.items():
            (payload if key == "data_fingerprint" else payload["args"])[key] = value
        ckpt = tmp_path / f"trained_on_data_{next(runs)}.pt"
        torch.save(payload, ckpt)
        argv = ["--env", "pusht", "--ckpt", str(ckpt), "--data", data, "--num-eval", "3", "--held-out", "--dry-run"]
        eval_plan.main([*argv, "--out", str(out)])
        result = json.loads(out.read_text())
        assert result["config"]["held_out"] is True
        return result["config"]["tasks"]["episodes"]

    def tasks_from(episodes):
        """Episodes of the tasks that LeWM's sampler (seed 42) draws from these episodes only."""
        return select_starts(np.repeat(range(6), 27), np.tile(range(27), 6), 25, 3, 42, episodes)[1].tolist()

    # The same split must come from a v2 bundle's config + metadata without loading weights.
    model, cfg, stats = load_world_model(tmp_path / "epoch_01.pt")
    v2_cfg = {**cfg, "val_fraction": 0.5, "val_split_seed": 0, "val_group_key": "state"}
    bundle = export_pretrained_bundle(
        model, tmp_path / "v2_run", v2_cfg, kind="world_model",
        metadata={"action_stats": stats, "data_fingerprint": file_fingerprint(data)},
    )  # fmt: skip
    v2_out = tmp_path / "v2_plan.json"
    eval_plan.main([
        "--env", "pusht", "--ckpt", str(bundle), "--data", data, "--num-eval", "3",
        "--held-out", "--dry-run", "--out", str(v2_out),
    ])  # fmt: skip
    v2_result = json.loads(v2_out.read_text())
    assert v2_result["config"]["held_out"] is True
    assert v2_result["config"]["tasks"]["episodes"] == held_out_tasks()

    # Half of the two demonstrations is held out: the one drawn first, demonstrations ordered by first episode.
    held = int(torch.randperm(2, generator=torch.Generator().manual_seed(0))[0])
    assert held_out_tasks() == tasks_from([held, held + 2, held + 4]) != tasks_from(None)
    # A checkpoint split without groups held out 3 of the 6 episodes, whichever demonstration they replay.
    assert held_out_tasks(val_group_key="") == tasks_from(split_episodes(range(6), 0.5)[1])
    with pytest.raises(SystemExit, match="another file"):
        held_out_tasks(data_fingerprint={"size": 0, "sampled_sha256": "0"})
    with pytest.raises(SystemExit, match="held out no episodes"):
        held_out_tasks(val_fraction=0.0)
    with pytest.raises(SystemExit, match="no column 'pos'"):
        held_out_tasks(val_group_key="pos")
    with pytest.raises(SystemExit):
        eval_plan.parse_args(["--env", "grid9-l1", "--held-out"])
    assert "--held-out applies to the swm worlds" in capsys.readouterr().err


def test_held_out_episodes_reads_v2_bundle(tmp_path):
    eval_plan = _load_recipe("eval_plan")
    data = _write_eval_h5(tmp_path / "data.h5", lengths=(28, 10))
    cfg = {"val_fraction": 0.5, "val_split_seed": 0, "val_group_key": "state"}
    fingerprint = file_fingerprint(data)
    pt = tmp_path / "epoch.pt"
    torch.save({"args": cfg, "data_fingerprint": fingerprint}, pt)
    bundle = tmp_path / "pretrained"
    bundle.mkdir()
    (bundle / "config.json").write_text(
        json.dumps({"format": "cleanjepa/v2", "kind": "world_model", "config": cfg,
                    "metadata": {"data_fingerprint": fingerprint}}),
        encoding="utf-8",
    )

    expected = eval_plan.held_out_episodes(str(pt), data)
    assert eval_plan.held_out_episodes(str(bundle), data) == expected
    other = _write_eval_h5(tmp_path / "other.h5", lengths=(20, 10))
    with pytest.raises(SystemExit, match="another file"):
        eval_plan.held_out_episodes(str(bundle), other)


def _small_cfg(**overrides):
    """Smallest config `build_world_model` accepts for a ViT-encoder CLS world model."""
    cfg = {
        "img_size": 56,
        "patch_size": 7,
        "embed_dim": 32,
        "enc_depth": 2,
        "enc_heads": 2,
        "history_size": 2,
        "rep": "cls",
        "head": "direct",
        "pred_depth": 1,
        "pred_heads": 2,
    }
    cfg.update(overrides)
    return cfg


def test_save_world_model_round_trip(tmp_path):
    cfg = _small_cfg()
    model = build_world_model(cfg, action_dim=6)
    stats = {"mean": torch.randn(3), "std": torch.rand(3) + 0.5}
    path = tmp_path / "epoch_3.pt"
    # `args` still holds the unresolved 224/14 defaults that `resolve_config`'s legacy branch
    # compensates for; the writer must record the encoder's true 56/7 instead.
    save_world_model(path, model, {**cfg, "img_size": 224, "patch_size": 14}, stats, epoch=3, global_step=42)

    payload = torch.load(path)
    assert payload["format"] == CHECKPOINT_FORMAT
    check_format(payload)
    assert payload["args_resolved"] is True
    assert payload["pixel_norm"] == "imagenet"
    assert payload["epoch"] == 3 and payload["global_step"] == 42
    assert "optimizer" not in payload

    loaded, out_cfg, out_stats = load_world_model(path)
    for key, value in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value)
    assert (out_cfg["img_size"], out_cfg["patch_size"]) == (56, 7)
    assert torch.equal(out_stats["mean"], stats["mean"])
    assert torch.equal(out_stats["std"], stats["std"])


def test_load_world_model_for_eval_accepts_pt_and_v2(tmp_path):
    from cleanjepa.training import export_pretrained_bundle

    cfg = _small_cfg()
    stats = {"mean": torch.randn(3), "std": torch.rand(3) + 0.5}
    model = build_world_model(cfg, action_dim=6)
    pt = tmp_path / "epoch_3.pt"
    save_world_model(pt, model, cfg, stats)
    bundle = export_pretrained_bundle(
        model, tmp_path / "run", cfg, kind="world_model", metadata={"action_stats": stats}
    )

    pt_model, pt_cfg, pt_stats = load_world_model_for_eval(pt)
    v2_model, v2_cfg, v2_stats = load_world_model_for_eval(bundle)
    assert all(torch.equal(v, v2_model.state_dict()[k]) for k, v in pt_model.state_dict().items())
    assert pt_cfg["img_size"] == v2_cfg["img_size"] == 56
    assert torch.equal(pt_stats["mean"], stats["mean"]) and torch.equal(v2_stats["mean"], stats["mean"])
    assert torch.equal(pt_stats["std"], stats["std"]) and torch.equal(v2_stats["std"], stats["std"])


def test_eval_plan_v2_bundle_matches_pt(tmp_path):
    from cleanjepa.training import export_pretrained_bundle

    eval_plan = _load_recipe("eval_plan")
    torch.manual_seed(0)
    cfg = {**TINY_CFG, "img_size": 24, "patch_size": 8, "frameskip": 1, "data": "grid_l1.h5"}
    model = build_world_model(cfg, 2)
    stats = {"mean": torch.zeros(2), "std": torch.full((2,), 0.5)}
    pt = tmp_path / "grid9.pt"
    save_world_model(pt, model, cfg, stats)
    bundle = export_pretrained_bundle(
        model, tmp_path / "run", cfg, kind="world_model", metadata={"action_stats": stats}
    )

    base = ["--env", "grid9-l1", "--num-eval", "4", "--num-samples", "8", "--n-steps", "2",
            "--budget", "3", "--device", "cpu"]  # fmt: skip
    outputs = []
    for name, ckpt in (("pt", pt), ("v2", bundle)):
        out = tmp_path / f"{name}.json"
        eval_plan.main([*base, "--ckpt", str(ckpt), "--out", str(out)])
        outputs.append(json.loads(out.read_text()))

    a, b = outputs
    assert a["config"]["model"]["img_size"] == b["config"]["model"]["img_size"] == 24
    assert a["episode_successes"] == b["episode_successes"]
    assert a["metrics"].keys() == b["metrics"].keys()
    for key, value in a["metrics"].items():
        if key != "plan_ms":
            assert value == pytest.approx(b["metrics"][key], abs=1e-6), key


def test_save_world_model_preserves_topology_and_activation_flags(tmp_path):
    cfg = _small_cfg(rep="patches", pool=2, factorized=True, projector_act="gelu")
    model = build_world_model(cfg, action_dim=2)
    save_world_model(tmp_path / "epoch_0.pt", model, cfg)
    loaded, out_cfg, _ = load_world_model(tmp_path / "epoch_0.pt")
    # Joint and factorized predictors share state_dict keys and shapes; only the saved flag keeps
    # the reload from silently running the wrong attention topology.
    assert loaded.predictor.factorized is True
    assert out_cfg["factorized"] is True
    # The projector activation has no parameters to detect; only the saved flag records it.
    assert isinstance(loaded.projector.net[2], torch.nn.GELU)
    assert out_cfg["projector_act"] == "gelu"


def test_save_world_model_rejects_incomplete_args(tmp_path):
    model = build_world_model(_small_cfg(), action_dim=2)
    incomplete = {k: v for k, v in _small_cfg().items() if k not in ("pred_depth", "enc_heads")}
    with pytest.raises(ValueError) as err:
        save_world_model(tmp_path / "epoch_0.pt", model, incomplete)
    message = str(err.value)
    assert "pred_depth" in message and "enc_heads" in message
    assert not (tmp_path / "epoch_0.pt").exists()


def test_save_world_model_rejects_model_without_action_encoder(tmp_path):
    with pytest.raises(ValueError, match="action_encoder"):
        save_world_model(tmp_path / "epoch_0.pt", torch.nn.Linear(4, 4), _small_cfg())


def test_save_world_model_records_optimizer_state(tmp_path):
    cfg = _small_cfg()
    model = build_world_model(cfg, action_dim=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    save_world_model(tmp_path / "epoch_0.pt", model, cfg, optimizer=optimizer)
    payload = torch.load(tmp_path / "epoch_0.pt")
    assert payload["optimizer"] == optimizer.state_dict()


def test_failed_save_world_model_keeps_previous_checkpoint(tmp_path, monkeypatch):
    cfg = _small_cfg()
    model = build_world_model(cfg, action_dim=2)
    path = tmp_path / "epoch_1.pt"
    save_world_model(path, model, cfg, epoch=1)

    def disk_full(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(torch, "save", disk_full)
    with pytest.raises(RuntimeError, match="disk full"):
        save_world_model(path, model, cfg, epoch=2)

    # The previous checkpoint is intact and no temp file is left behind (its name also never
    # matches the `epoch_*.pt` glob `prepare_save_dir` uses to detect another run).
    assert torch.load(path)["epoch"] == 1
    assert [p.name for p in sorted(tmp_path.iterdir())] == ["epoch_1.pt"]


def test_save_world_model_overwrite_leaves_single_checkpoint(tmp_path):
    cfg = _small_cfg()
    model = build_world_model(cfg, action_dim=2)
    path = tmp_path / "epoch_0.pt"
    save_world_model(path, model, cfg)
    save_world_model(path, model, cfg, epoch=1)
    assert [p.name for p in sorted(tmp_path.iterdir())] == ["epoch_0.pt"]
    assert torch.load(path)["epoch"] == 1


def test_save_world_model_strips_compile_prefixes(tmp_path):
    # torch.compile renames a submodule's parameters to `<name>._orig_mod.*`; a checkpoint must still
    # load into the plain modules load_world_model builds.
    cfg = _small_cfg()
    model = build_world_model(cfg, action_dim=2)
    reference = {k: v.clone() for k, v in model.state_dict().items()}

    class Compiled(torch.nn.Module):
        """Names parameters as torch.compile's wrapper does. A real torch.compile would import
        dynamo, which on PyTorch 2.1 patches Optimizer.step and silences step hooks in later tests."""

        def __init__(self, module):
            super().__init__()
            self._orig_mod = module

    model.encoder = Compiled(model.encoder)
    model.action_encoder = Compiled(model.action_encoder)
    assert any("._orig_mod." in k for k in model.state_dict())
    save_world_model(tmp_path / "epoch_0.pt", model, cfg)
    loaded, _, _ = load_world_model(tmp_path / "epoch_0.pt")
    assert loaded.state_dict().keys() == reference.keys()
    assert all(torch.equal(loaded.state_dict()[k], v) for k, v in reference.items())


def test_save_world_model_adds_recipe_state_without_replacing_keys(tmp_path):
    cfg = _small_cfg()
    model = build_world_model(cfg, action_dim=2)
    save_world_model(tmp_path / "epoch_0.pt", model, cfg, extra={"steps_per_epoch": 7})
    assert torch.load(tmp_path / "epoch_0.pt")["steps_per_epoch"] == 7
    with pytest.raises(ValueError, match="model"):
        save_world_model(tmp_path / "epoch_1.pt", model, cfg, extra={"model": {}})


def test_export_world_model_keeps_inference_state_only(tmp_path):
    cfg = _small_cfg()
    model = build_world_model(cfg, action_dim=2).eval()
    stats = {"mean": torch.randn(1), "std": torch.rand(1) + 0.5}
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.encode_pixels(torch.rand(1, 1, 3, 56, 56)).sum().backward()
    optimizer.step()  # Non-empty optimizer state, as in a real training checkpoint.
    src, dst = tmp_path / "epoch_5.pt", tmp_path / "export" / "wm.pt"
    save_world_model(src, model, cfg, stats, optimizer=optimizer, epoch=5, global_step=50,
                     provenance={"git_commit": "abc"}, extra={"scheduler": {"last_epoch": 50}, "steps_per_epoch": 10})
    export_world_model(src, dst)

    payload = torch.load(dst)
    assert set(payload) == {
        "format", "model", "args", "action_dim", "action_stats", "data_fingerprint", "provenance",
        "args_resolved", "pixel_norm", "epoch", "global_step",
    }
    assert payload["provenance"] == {"git_commit": "abc"} and payload["epoch"] == 5
    assert dst.stat().st_size < src.stat().st_size

    # Same weights and the same latent predictions as the training checkpoint.
    a, _, _ = load_world_model(src)
    b, out_cfg, out_stats = load_world_model(dst)
    assert out_cfg == load_world_model(src)[1]
    assert torch.equal(out_stats["mean"], stats["mean"])
    pixels = torch.rand(2, 2, 3, 56, 56)
    assert torch.equal(a.encode_pixels(pixels), b.encode_pixels(pixels))


def test_export_world_model_strips_compile_prefixes_and_resolves_legacy_sizes(tmp_path):
    # A pre-versioning synthetic checkpoint: compiled-module key names, no format key, and the
    # unresolved 224/14 defaults for a run that trained at 56/7.
    cfg = _small_cfg()
    model = build_world_model(cfg, action_dim=2)
    state = {f"encoder._orig_mod.{k[len('encoder.'):]}" if k.startswith("encoder.") else k: v
             for k, v in model.state_dict().items()}  # fmt: skip
    legacy = {"model": state, "args": {**cfg, "img_size": 224, "patch_size": 14, "synthetic": True}}
    torch.save(legacy, tmp_path / "old.pt")

    export_world_model(tmp_path / "old.pt", tmp_path / "new.pt")
    payload = torch.load(tmp_path / "new.pt")
    assert payload["format"] == CHECKPOINT_FORMAT and payload["args_resolved"] is True
    assert (payload["args"]["img_size"], payload["args"]["patch_size"]) == (56, 7)
    loaded, _, _ = load_world_model(tmp_path / "new.pt")
    for key, value in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value)


def test_export_world_model_refuses_unknown_format(tmp_path):
    torch.save({"format": "cleanjepa.wm/v99", "model": {}, "args": {}}, tmp_path / "future.pt")
    with pytest.raises(ValueError, match="Unsupported checkpoint format"):
        export_world_model(tmp_path / "future.pt", tmp_path / "out.pt")
    assert not (tmp_path / "out.pt").exists()


class _WorldPolicy:
    """A policy that reads the world's state through `fn(world) -> (B, A)` raw actions."""

    def __init__(self, world, fn):
        self.world, self.fn = world, fn

    def set_goal(self, goal_frames):
        pass

    def act(self, frames, active):
        return self.fn(self.world)

    def record(self, executed):
        pass


def _grid9_oracle(level):
    """Greedy shortest-path moves (exact in the deterministic L0 and L1 worlds)."""
    from cleanjepa.worlds.grid9 import ACTIONS, shortest_paths

    dist = shortest_paths(level)

    def policy(world, goal):
        nxt = world.agent[:, None] + ACTIONS[1:]  # (B, 4, 2)
        inside = ((nxt >= 0) & (nxt < 9)).all(-1)
        idx = nxt.clamp(0, 8)[..., 0] * 9 + nxt.clamp(0, 8)[..., 1]
        to_goal = dist[idx, (goal[:, 0] * 9 + goal[:, 1])[:, None]].masked_fill(~inside, float("inf"))
        return to_goal.argmin(dim=1) + 1

    return policy, dist


@pytest.mark.parametrize("level", ["l0", "l1"])
def test_grid9_oracle_reaches_every_goal_in_the_fewest_moves(level):
    from cleanjepa.worlds.grid9 import ACTIONS

    tasks = Grid9PlanningWorld(level, 200, walk=12, seed=0)
    start, goal = tasks.start, tasks.goal_cell
    gap = (goal - start.agent).abs().sum(1)
    assert gap.min() >= 4 and gap.max() <= 12

    oracle, dist = _grid9_oracle(level)
    fewest = dist[start.agent[:, 0] * 9 + start.agent[:, 1], goal[:, 0] * 9 + goal[:, 1]].long()
    out = tasks.rollout(_WorldPolicy(tasks, lambda t: ACTIONS[oracle(t.world, goal)].float()), budget=40)
    assert out["success"].all() and torch.equal(out["steps"], fewest) and out["final_l1"].max() == 0

    # Staying never succeeds: every goal starts at least 4 cells away.
    still = tasks.rollout(_WorldPolicy(tasks, lambda t: torch.zeros(200, 2)), budget=5)
    assert not still["success"].any() and torch.equal(still["final_l1"], gap.float())


def _recorded_walks(tasks, spare=0):
    """One recorded walk per L0 task from its start to its goal, rows first.

    Returns frames (B, T, 3, 72, 72) uint8, moves (B, T) indices of ACTIONS, and the walk lengths (B,) in
    moves, where T is the longest walk plus 1 + `spare` frames; after its walk an episode stays at the goal.
    """
    from cleanjepa.worlds import Grid9World

    gap = tasks.goal_cell - tasks.start.agent  # (B, 2)
    rows, fewest = gap[:, 0].abs(), gap.abs().sum(1)
    down, right = 1 + (gap[:, 0] > 0).long(), 3 + (gap[:, 1] > 0).long()
    world = Grid9World("l0", tasks.num_tasks)
    world.agent = tasks.start.agent.clone()
    frames, moves = [], []
    for t in range(int(fewest.max()) + 1 + spare):
        frames.append(world.render())
        moves.append(torch.where(t < rows, down, torch.where(t < fewest, right, 0)))
        world.step(moves[-1])
    return torch.stack(frames, 1), torch.stack(moves, 1), fewest


def test_lookup_policy_replays_the_recorded_way_to_each_goal():
    """Each task has one recorded walk from its start to its goal, so the lookup takes exactly as many moves."""
    from cleanjepa.worlds import LookupPolicy, thumbnails
    from cleanjepa.worlds.grid9 import ACTIONS

    B = 8
    tasks = Grid9PlanningWorld("l0", B, seed=0)
    frames, moves, fewest = _recorded_walks(tasks, spare=2)
    assert fewest.min() < fewest.max()
    frames = thumbnails(frames.flatten(0, 1)).reshape(B, -1, 243)
    # Padding that would win if it were used: the start, then the goal one frame later, by a move away from the goal.
    for b in range(B):
        end = int(fewest[b]) + 1
        frames[b, end], frames[b, end + 1] = frames[b, 0], frames[b, end - 1]
        moves[b, end] = int(moves[b, 0]) + (1 if moves[b, 0] % 2 else -1)  # The opposite move.

    budget = int(fewest.max())
    lookup = LookupPolicy(frames, ACTIONS[moves].float(), fewest + 1, budget, torch.Generator().manual_seed(0))
    out = tasks.rollout(lookup, budget=budget)
    assert out["success"].all() and torch.equal(out["steps"], fewest)
    each = torch.arange(B)
    gap = lookup.to_goal[each, each, fewest] - lookup.time[fewest]  # Between each goal frame and the end of its walk.
    assert gap.max() < lookup.TIE  # They are identical, but in float32 rounding puts them further apart than that.


def test_lookup_policy_prefers_the_shortest_stretch_that_fits_and_draws_ties():
    """Three recorded ways lead from the start to the goal, and a fourth, shorter one ends close to it."""
    from cleanjepa.worlds import LookupPolicy, thumbnails

    start, other, near, goal = 0, 80, 250, 255  # Gray levels: each frame is one 8 x 8 square.
    episodes = [[start, other, other, goal], [start, other, goal], [start, other, goal], [start, near]]
    gray = torch.tensor([e + [goal] * (4 - len(e)) for e in episodes], dtype=torch.uint8)  # (E, T), padded with the goal
    frames = gray[:, :, None, None, None].expand(-1, -1, 3, 8, 8)
    actions = torch.arange(4.0)[:, None, None].expand(-1, 4, 1)  # (E, T, 1), each action is the number of its episode.
    lengths, generator = torch.tensor([len(e) for e in episodes]), torch.Generator().manual_seed(0)
    policy = LookupPolicy(thumbnails(frames.flatten(0, 1)).reshape(4, 4, 3), actions, lengths, 3, generator)

    B = 64
    now, active = frames[0, 0].expand(B, -1, -1, -1), torch.ones(B, dtype=torch.bool)
    policy.set_goal(frames[0, 3].expand(B, -1, -1, -1))
    for _ in range(2):  # With 3 and with 2 steps left, the two-step ways share the tasks.
        assert set(policy.act(now, active).flatten().tolist()) == {1.0, 2.0}
    assert (policy.act(now, active) == 3).all()  # With 1 step left, only the one-step way fits.


def test_eval_plan_grid9_reports_the_lookup_baseline(tmp_path):
    """With a training file that records a walk to every goal, the lookup solves every task; without --data it is not run."""
    h5py = pytest.importorskip("h5py")
    from cleanjepa.worlds import thumbnails
    from cleanjepa.worlds.grid9 import ACTIONS

    frames, moves, fewest = _recorded_walks(Grid9PlanningWorld("l0", 4, seed=0))
    lengths = fewest + 1  # Episodes of different lengths, stored end to end.
    keep = torch.arange(frames.size(1)) < lengths[:, None]  # (B, T)
    data = tmp_path / "walks.h5"
    with h5py.File(data, "w") as f:
        f["pixels"] = frames[keep].permute(0, 2, 3, 1).numpy()  # (N, H, W, 3)
        f["action"] = ACTIONS[moves[keep]].float().numpy()
        f["ep_len"], f["ep_offset"] = lengths.numpy(), (lengths.cumsum(0) - lengths).numpy()

    eval_plan, out = _load_recipe("eval_plan"), tmp_path / "plan.json"
    loaded = eval_plan.load_recording(str(data))
    assert torch.equal(loaded[0][keep], thumbnails(frames[keep])) and torch.equal(loaded[1][keep], ACTIONS[moves[keep]].float())
    assert torch.equal(loaded[2], lengths)
    eval_plan.main(["--env", "grid9-l0", "--num-eval", "4", "--budget", "12", "--data", str(data), "--out", str(out)])
    result = json.loads(out.read_text())
    assert set(result["metrics"]) == {"random/success_rate", "lookup/success_rate"}
    assert result["metrics"]["lookup/success_rate"] == 1.0
    assert result["config"]["lookup_data"]["path"] == str(data) and result["config"]["lookup_data"]["fingerprint"]
    # Without a model there is nothing to pair: the outcomes of both baselines and their intervals.
    chance = result["random/episode_successes"]
    assert result["lookup/episode_successes"] == [True] * 4 and "episode_successes" not in result
    assert len(chance) == 4 and result["metrics"]["random/success_rate"] == sum(chance) / 4
    assert result["uncertainty"]["ci95"]["lookup/success_rate"] == pytest.approx([0.5101, 1.0], abs=1e-4)
    assert result["uncertainty"]["ci95"]["random/success_rate"] == list(wilson(sum(chance), 4))
    assert result["uncertainty"]["paired_p"] == {}

    eval_plan.main(["--env", "grid9-l0", "--num-eval", "4", "--budget", "12", "--out", str(out)])
    result = json.loads(out.read_text())
    assert set(result["metrics"]) == {"random/success_rate"} and "lookup_data" not in result["config"]


def test_load_recording_reads_lewm_files(tmp_path):
    """LeWM's rows name their episode and step; the lookup reads them as padded episodes in order of id."""
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    from cleanjepa.worlds import thumbnails

    data = _write_eval_h5(tmp_path / "data.h5")  # Episode 7 is rows 0..27, episode 3 rows 28..37; row r is gray r.
    actions = torch.arange(76.0).reshape(38, 2)
    with h5py.File(data, "r+") as f:
        f["action"][...] = actions.numpy()
        pixels = torch.from_numpy(f["pixels"][:]).permute(0, 3, 1, 2)  # (38, 3, 8, 8)
    eval_plan = _load_recipe("eval_plan")
    frames, recorded, lengths = eval_plan.load_recording(data, pool=4)
    assert frames.shape == (2, 28, 12) and torch.equal(lengths, torch.tensor([10, 28]))
    assert torch.equal(frames[0, :10], thumbnails(pixels[28:], 4)) and torch.equal(frames[1], thumbnails(pixels[:28], 4))
    assert torch.equal(recorded[0, :10], actions[28:]) and torch.equal(recorded[1], actions[:28])

    frames, recorded, lengths = eval_plan.load_recording(data, pool=4, skip=[7])
    assert frames.shape == (1, 10, 12) and torch.equal(lengths, torch.tensor([10]))
    assert torch.equal(frames[0], thumbnails(pixels[28:], 4)) and torch.equal(recorded[0], actions[28:])
    with pytest.raises(SystemExit, match="8x8"):
        eval_plan.load_recording(data, pool=4, size=224)


def _write_walks(path, walks, length=12):
    """A LeWM-format file of walks on a line, for `_walking_swm`.

    Args:
        walks: {episode id: (start, move)}: the episode starts at position `start` and moves by `move`
            at every step. A frame shows position p as gray level 8p, the state is the position, and
            the action of an episode's last step is NaN, as in LeWM's files.
    """
    import h5py
    import numpy as np

    steps = np.tile(np.arange(length), len(walks))
    start, move = (np.repeat([walk[i] for walk in walks.values()], length) for i in (0, 1))
    position = (start + move * steps).astype(np.float32)
    action = np.stack([move, np.zeros(len(move))], 1).astype(np.float32)
    action[steps == length - 1] = np.nan
    with h5py.File(path, "w") as f:
        f["episode_idx"], f["step_idx"] = np.repeat(list(walks), length), steps
        f["state"], f["action"] = position[:, None], action
        f["pixels"] = (8 * position).astype(np.uint8)[:, None, None, None] * np.ones((1, 8, 8, 3), np.uint8)
    return str(path)


def _walking_swm():
    """A stand-in for stable_worldmodel whose envs walk on a line, like the episodes of `_write_walks`.

    An action (a, _) moves an env by round(a); an env succeeds once it stands where its goal row was.
    """
    import numpy as np

    def frames(position):  # (num_envs,) -> (num_envs, 1, 8, 8, 3) uint8, as swm's info dict holds them.
        gray = np.clip(8 * position, 0, 255).astype(np.uint8)
        return gray[:, None, None, None, None] * np.ones((1, 1, 8, 8, 3), np.uint8)

    class World:
        def __init__(self, env_name, num_envs, image_shape, max_episode_steps):
            self.envs = _fake_env(num_envs, 2)

        def set_policy(self, policy):
            self.policy = policy
            policy.set_env(self.envs)

        def evaluate(self, dataset, episodes_idx, start_steps, goal_offset, eval_budget, callables, video):
            starts = np.asarray(start_steps)
            chunks = dataset.load_chunk(np.asarray(episodes_idx), starts, starts + goal_offset + 1)
            position = np.array([float(c["state"][0, 0]) for c in chunks])
            goal = np.array([float(c["state"][-1, 0]) for c in chunks])
            done = np.zeros(len(chunks), dtype=bool)
            for _ in range(eval_budget):
                info = {"pixels": frames(position), "goal": frames(goal), "terminated": done.copy()}
                action = self.policy.get_action(info)
                assert np.isfinite(action[~done]).all()
                position = np.where(done, position, position + np.round(np.nan_to_num(action[:, 0])))
                done |= position == goal
            return {"episode_successes": done, "seeds": None}

    return types.SimpleNamespace(World=World)


def test_eval_plan_swm_reports_the_lookup_baseline(monkeypatch, tmp_path, capsys):
    """Every task's way to its goal is recorded, so the lookup solves them all; it runs only with --lookup."""
    pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    pytest.importorskip("numpy")
    data = _write_walks(tmp_path / "walks.h5", {0: (0, 1), 1: (30, -1), 2: (0, 1), 3: (30, -1)})
    monkeypatch.setitem(sys.modules, "stable_worldmodel", _walking_swm())
    eval_plan, out = _load_recipe("eval_plan"), tmp_path / "plan.json"
    argv = ["--env", "pusht", "--data", data, "--num-eval", "4", "--goal-offset", "5", "--budget", "6", "--out", str(out)]

    eval_plan.main([*argv, "--lookup", "--lookup-pool", "4", "--img-size", "8"])
    result = json.loads(out.read_text())
    assert result["metrics"]["lookup/success_rate"] == 1.0 and result["config"]["lookup_pool"] == 4
    assert result["config"]["lookup_data"]["fingerprint"] == result["data"]["fingerprint"]

    eval_plan.main(argv)
    assert set(json.loads(out.read_text())["metrics"]) == {"random/success_rate"}
    with pytest.raises(SystemExit, match="same size"):
        eval_plan.main([*argv, "--lookup", "--lookup-pool", "4"])  # The envs render 224 x 224 frames.
    with pytest.raises(SystemExit):
        eval_plan.parse_args(["--env", "grid9-l1", "--lookup"])
    assert "--lookup applies to the swm worlds" in capsys.readouterr().err


def test_eval_plan_held_out_lookup_copies_only_trained_episodes(monkeypatch, tmp_path):
    """The episodes held out from training walk down and the others up, so under --held-out the lookup fails."""
    pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    pytest.importorskip("numpy")
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    _train(monkeypatch, train_wm, "--data", _placeholder_data(tmp_path), "--epochs", "1", "--save-dir", str(tmp_path))
    held = split_episodes(range(4), 0.5)[1]
    data = _write_walks(tmp_path / "walks.h5", {e: (30, -1) if e in held else (0, 1) for e in range(4)})
    payload = torch.load(tmp_path / "epoch_01.pt", map_location="cpu")
    payload["args"].update(val_fraction=0.5, val_split_seed=0, val_group_key="")
    payload["data_fingerprint"] = file_fingerprint(data)
    torch.save(payload, tmp_path / "trained_on_walks.pt")
    monkeypatch.setitem(sys.modules, "stable_worldmodel", _walking_swm())
    eval_plan, out = _load_recipe("eval_plan"), tmp_path / "plan.json"

    def run(*extra):
        eval_plan.main([
            "--env", "pusht", "--ckpt", str(tmp_path / "trained_on_walks.pt"), "--data", data, "--num-eval", "4",
            "--goal-offset", "5", "--budget", "6", "--lookup", "--lookup-pool", "4", "--img-size", "8",
            "--num-samples", "4", "--topk", "2", "--n-steps", "1", "--out", str(out), *extra,
        ])  # fmt: skip
        result = json.loads(out.read_text())
        return result["metrics"]["lookup/success_rate"], set(result["config"]["tasks"]["episodes"])

    # Without --held-out, tasks walk both ways, and the lookup copies the held-out episodes too.
    solved, episodes = run()
    assert solved == 1.0 and episodes & set(held) and episodes - set(held)
    solved, episodes = run("--held-out")
    assert solved == 0.0 and episodes <= set(held)  # Every episode it may copy walks up.


def _scripted_swm(outcomes):
    """A stand-in for stable_worldmodel where the k-th policy evaluated solves the tasks `outcomes[k]` (B,) bool."""
    import numpy as np

    script = iter(outcomes)

    class World:
        def __init__(self, env_name, num_envs, image_shape, max_episode_steps):
            self.envs = _fake_env(num_envs, 2)

        def set_policy(self, policy):
            policy.set_env(self.envs)

        def evaluate(self, **kwargs):
            return {"episode_successes": np.array(next(script)), "seeds": None}

    return types.SimpleNamespace(World=World)


def test_eval_plan_reports_the_uncertainty_its_tasks_leave(monkeypatch, tmp_path, capsys):
    """Of 8 tasks, random actions solve one, the lookup four, and the model seven, so every answer is known."""
    pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    pytest.importorskip("numpy")
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    _train(monkeypatch, train_wm, "--data", _placeholder_data(tmp_path), "--epochs", "1", "--save-dir", str(tmp_path))
    data = _write_walks(tmp_path / "walks.h5", {e: (0, 1) for e in range(8)})
    chance, copied, planned = ([task in solved for task in range(8)] for solved in ((6,), range(4), range(7)))
    monkeypatch.setitem(sys.modules, "stable_worldmodel", _scripted_swm([chance, copied, planned]))
    eval_plan, out = _load_recipe("eval_plan"), tmp_path / "plan.json"
    capsys.readouterr()
    eval_plan.main([
        "--env", "pusht", "--ckpt", str(tmp_path / "epoch_01.pt"), "--data", data, "--num-eval", "8",
        "--goal-offset", "5", "--lookup", "--lookup-pool", "4", "--img-size", "8", "--out", str(out),
    ])  # fmt: skip
    result = json.loads(out.read_text())
    assert result["random/episode_successes"] == chance and result["lookup/episode_successes"] == copied
    assert result["episode_successes"] == planned
    assert [result["metrics"][name] for name in ("random/success_rate", "lookup/success_rate", "success_rate")] == [0.125, 0.5, 0.875]
    ci95 = result["uncertainty"]["ci95"]
    assert ci95["random/success_rate"] == pytest.approx([0.0224, 0.4709], abs=1e-4)  # 1 of 8.
    assert ci95["lookup/success_rate"] == pytest.approx([0.2152, 0.7848], abs=1e-4)  # 4 of 8.
    assert ci95["success_rate"] == pytest.approx([0.5291, 0.9776], abs=1e-4)  # 7 of 8, the mirror image of 1 of 8.
    # Only the model solves tasks 0 to 5 against random actions (6 to 0), and tasks 4 to 6 against the lookup (3 to 0).
    assert result["uncertainty"]["paired_p"] == {"random/success_rate": 2 / 2**6, "lookup/success_rate": 2 / 2**3}
    printed = capsys.readouterr().out.splitlines()
    assert f"{'random/success_rate':28s} 0.1250 (0.02 to 0.47)" in printed
    assert f"{'success_rate':28s} 0.8750 (0.53 to 0.98)" in printed
    assert f"{'p vs random/success_rate':28s} 0.031" in printed and f"{'p vs lookup/success_rate':28s} 0.25" in printed


def test_grid9_push_tasks_move_the_block():
    from cleanjepa.worlds.grid9 import sample_tasks

    start, goal = sample_tasks("l3", 100, walk=12, min_dist=2, generator=torch.Generator().manual_seed(0))
    assert (goal.block - start.block).abs().sum(1).min() >= 2
    assert torch.equal(goal.target(), goal.block)
    assert Grid9PlanningWorld("l3", 4).protocol["min_dist"] == 2


def test_grid9_mpc_policy_maps_plans_to_moves():
    """A fixed normalized plan becomes a discrete move, and the history records the executed move."""

    class Planner:
        def __init__(self):
            self.calls = []

        def plan(self, init_pixels, goal_pixels, action_dim, past_actions):
            self.calls.append((init_pixels.clone(), past_actions.clone()))
            return torch.tensor([[[0.1, 0.4]]]).expand(init_pixels.size(0), 3, action_dim)

    mean, std = torch.tensor([0.0, 0.1]), torch.tensor([1.0, 2.0])
    tasks = Grid9PlanningWorld("l0", 1)
    tasks.start.agent = torch.tensor([[4, 4]])
    tasks.goal_cell = torch.tensor([[0, 8]])
    planner = Planner()
    policy = MPCPolicy(planner, mean, std, img_size=72, history_size=2, rest_action=tasks.rest_action)
    out = tasks.rollout(policy, budget=2)
    # Raw action (0.1, 0.9): columns dominate, so every step moves right.
    assert tasks.world.agent.tolist() == [[4, 6]] and torch.equal(out["steps"], torch.tensor([2]))

    (frames0, past0), (frames1, past1) = planner.calls
    assert torch.equal(frames0[:, 0], frames0[:, 1])  # The start frame, repeated.
    assert torch.allclose(past0, ((torch.zeros(2) - mean) / std).reshape(1, 1, 2))  # The stay move.
    assert torch.equal(frames1[:, 0], frames0[:, 1]) and not torch.equal(frames1[:, 1], frames1[:, 0])
    assert torch.allclose(past1, ((torch.tensor([0.0, 1.0]) - mean) / std).reshape(1, 1, 2))  # Executed: right.


def test_mpc_policy_plans_only_active_tasks_with_an_empty_buffer():
    """Finished tasks are never planned; a receding horizon of 2 replans every second step."""

    class Planner:
        def __init__(self):
            self.sizes = []

        def plan(self, init_pixels, goal_pixels, action_dim, past_actions=None):
            self.sizes.append(init_pixels.size(0))
            step = torch.arange(1.0, 4.0)[None, :, None]  # Plan step t is the action t + 1.
            return step.expand(init_pixels.size(0), 3, action_dim) + len(self.sizes) * 10

    policy = MPCPolicy(Planner(), torch.zeros(1), torch.ones(1), img_size=8, receding_horizon=2)
    policy.set_goal(torch.zeros(3, 3, 8, 8, dtype=torch.uint8))
    frames = torch.zeros(3, 3, 8, 8, dtype=torch.uint8)
    on = torch.tensor([True, True, True])
    assert policy.act(frames, on)[:, 0].tolist() == [11.0, 11.0, 11.0]
    assert policy.act(frames, torch.tensor([True, False, True]))[:, 0].isnan().tolist() == [False, True, False]
    assert policy.act(frames, torch.tensor([True, False, True]))[[0, 2], 0].tolist() == [21.0, 21.0]
    assert policy.planner.sizes == [3, 2]


def test_mpc_policy_warm_start_carries_the_unexecuted_tail():
    class WarmPlanner:
        supports_warm_start = True

        def __init__(self):
            self.inits = []

        def plan(self, init_pixels, goal_pixels, action_dim, init_mean=None):
            self.inits.append(None if init_mean is None else init_mean.clone())
            return torch.arange(1.0, 4.0)[None, :, None].expand(init_pixels.size(0), 3, action_dim)

    planner = WarmPlanner()
    policy = MPCPolicy(
        planner, torch.zeros(2), torch.ones(2), img_size=8, receding_horizon=1, warm_start=True
    )
    policy.set_goal(torch.zeros(2, 3, 8, 8, dtype=torch.uint8))
    frames = torch.zeros(2, 3, 8, 8, dtype=torch.uint8)
    on = torch.ones(2, dtype=torch.bool)
    policy.act(frames, on)
    policy.act(frames, on)
    assert planner.inits[0] is None
    torch.testing.assert_close(planner.inits[1], torch.tensor([[[2.0, 2.0], [3.0, 3.0]]]).expand(2, -1, -1))

    with pytest.raises(ValueError, match="warm_start"):
        MPCPolicy(_StubPlanner(horizon=3), torch.zeros(2), torch.ones(2), img_size=8, warm_start=True)


def test_eval_plan_grid9_writes_a_result(tmp_path):
    eval_plan = _load_recipe("eval_plan")
    torch.manual_seed(0)
    args = {**TINY_CFG, "img_size": 24, "patch_size": 8, "frameskip": 1, "data": "grid_l1.h5"}
    path = tmp_path / "grid9.pt"
    stats = {"mean": torch.zeros(2), "std": torch.full((2,), 0.5)}
    save_world_model(path, build_world_model(args, 2), args, stats)

    for ckpt in (None, path):
        out = tmp_path / "plan.json"
        argv = ["--env", "grid9-l1", "--num-eval", "4", "--num-samples", "8", "--n-steps", "2",
                "--budget", "3", "--device", "cpu", "--out", str(out)] + (["--ckpt", str(ckpt)] if ckpt else [])  # fmt: skip
        eval_plan.main(argv)
        result = json.loads(out.read_text())
        assert result["schema"] == "cleanjepa.result/v1" and result["kind"] == "plan_grid9"
        assert result["data"]["world"] == "cleanjepa.grid9.l1"
        assert result["config"]["level"] == "l1" and result["config"]["min_dist"] == 4
        assert result["config"]["warm_start"] is False
        assert result["config"]["amp"] == "none"
        metrics = result["metrics"]
        if ckpt is None:
            assert set(metrics) == {"random/success_rate"} and result["config"]["planner"] is None
        else:
            assert set(metrics) == {"success_rate", "random/success_rate", "final_l1", "plan_ms"}
            assert metrics["success_rate"] in {0.0, 0.25, 0.5, 0.75, 1.0} and metrics["plan_ms"] > 0
            assert result["config"]["model"]["img_size"] == 24 and result["config"]["train_data"] == "grid_l1.h5"
            assert len(result["episode_successes"]) == 4

    warm_out = tmp_path / "warm.json"
    eval_plan.main(["--env", "grid9-l1", "--ckpt", str(path), "--num-eval", "4", "--num-samples", "8",
                    "--n-steps", "2", "--budget", "3", "--device", "cpu", "--warm-start", "--amp", "bf16",
                    "--out", str(warm_out)])  # fmt: skip
    warm = json.loads(warm_out.read_text())
    assert warm["config"]["warm_start"] is True and warm["config"]["amp"] == "bf16"
    assert warm["metrics"]["success_rate"] in {0.0, 0.25, 0.5, 0.75, 1.0}

    mppi_out = tmp_path / "mppi.json"
    eval_plan.main(["--env", "grid9-l1", "--ckpt", str(path), "--planner", "mppi", "--num-eval", "4",
                    "--num-samples", "8", "--n-steps", "2", "--budget", "3", "--device", "cpu",
                    "--mppi-noise-std", "0.25", "--amp", "bf16", "--out", str(mppi_out)])  # fmt: skip
    mppi = json.loads(mppi_out.read_text())
    assert mppi["config"]["mppi_noise_std"] == 0.25 and mppi["config"]["amp"] == "bf16"

    # A toy checkpoint's 2-D actions fit Grid9, but a frameskip-5 one does not.
    args5 = {**args, "frameskip": 5}
    save_world_model(path, build_world_model(args5, 10), args5, {"mean": torch.zeros(2), "std": torch.ones(2)})
    with pytest.raises(SystemExit, match="frameskip=5"):
        eval_plan.main(["--env", "grid9-l1", "--ckpt", str(path), "--device", "cpu"])


def test_eval_plan_imports_the_encoder_module_a_checkpoint_needs(monkeypatch, tmp_path):
    from cleanjepa.models.encoders import ENCODERS

    (tmp_path / "cleanjepa_eval_plugin.py").write_text(
        "from cleanjepa.models import register_encoder\n"
        "from cleanjepa.models.encoders import ENCODERS\n"
        "register_encoder('eval-plugin', ENCODERS['vit'])\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    args = {**TINY_CFG, "img_size": 24, "patch_size": 8, "frameskip": 1, "data": "grid_l1.h5",
            "encoder": "eval-plugin", "encoder_module": ["cleanjepa_eval_plugin"]}  # fmt: skip
    path = tmp_path / "plugin.pt"
    save_world_model(path, build_world_model({**args, "encoder": "vit"}, 2), args, None)
    eval_plan = _load_recipe("eval_plan")
    argv = ["--env", "grid9-l1", "--ckpt", str(path), "--device", "cpu", "--dry-run"]
    try:
        with pytest.raises(ValueError, match="--encoder-module cleanjepa_eval_plugin"):
            eval_plan.main(argv)
        eval_plan.main([*argv, "--encoder-module", "cleanjepa_eval_plugin", "--out", str(tmp_path / "r.json")])
        assert json.loads((tmp_path / "r.json").read_text())["config"]["model"]["encoder"] == "eval-plugin"
    finally:
        ENCODERS.pop("eval-plugin", None)
        sys.modules.pop("cleanjepa_eval_plugin", None)


def test_eval_plan_world_defaults():
    eval_plan = _load_recipe("eval_plan")
    grid9 = eval_plan.parse_args(["--env", "grid9-l1"])
    assert (grid9.num_samples, grid9.n_steps, grid9.topk, grid9.horizon, grid9.budget) == (200, 5, 20, 8, 25)
    toy = eval_plan.parse_args(["--env", "toy", "--reach-steps", "4"])
    assert (toy.num_eval, toy.num_samples, toy.n_steps, toy.horizon, toy.budget, toy.seed) == (100, 300, 30, 4, 8, 0)
    assert toy.warm_start is False
    assert eval_plan.parse_args(["--env", "toy", "--warm-start"]).warm_start is True
    with pytest.raises(SystemExit):
        eval_plan.parse_args(["--env", "toy", "--planner", "mppi", "--warm-start"])
    assert toy.amp == "none" and toy.mppi_noise_std == 1.0
    cem = eval_plan.parse_args(["--env", "toy", "--planner", "cem", "--amp", "bf16", "--warm-start"])
    assert cem.amp == "bf16" and cem.warm_start is True
    mppi = eval_plan.parse_args(
        ["--env", "toy", "--planner", "mppi", "--amp", "bf16", "--mppi-noise-std", "0.25"]
    )
    assert mppi.amp == "bf16" and mppi.mppi_noise_std == 0.25
    swm = eval_plan.parse_args(["--env", "pusht", "--data", "x.h5", "--ckpt", "x.pt"])
    assert (swm.topk, swm.horizon, swm.receding_horizon, swm.action_block, swm.budget, swm.seed) == (30, 5, 5, 5, 50, 42)
    with pytest.raises(SystemExit):
        eval_plan.parse_args(["--env", "pusht", "--ckpt", "x.pt"])  # swm needs --data


def test_eval_plan_far_goals_are_distant_and_solvable(capsys):
    from cleanjepa.worlds.grid9 import shortest_paths

    eval_plan = _load_recipe("eval_plan")
    far = eval_plan.parse_args(["--env", "grid9-l0", "--far"])
    assert far.far and (far.walk, far.min_dist, far.budget) == (200, 12, 16)
    assert far.warm_start and far.planner == "cem"
    tasks = Grid9PlanningWorld("l0", 50, far.walk, far.min_dist, far.seed)
    start, goal = tasks.start.agent, tasks.goal_cell
    fewest = shortest_paths("l0")[start[:, 0] * 9 + start[:, 1], goal[:, 0] * 9 + goal[:, 1]]
    assert fewest.min() >= 12 and fewest.max() <= far.budget

    for env in eval_plan.FAR_ENVS:
        args = eval_plan.parse_args(["--env", env, "--far"])
        assert (args.walk, args.min_dist) == (200, 12)
        assert args.budget == (16 if env == "grid9-l0" else 25)
    mppi = eval_plan.parse_args(["--env", "grid9-l1", "--planner", "mppi", "--far"])
    assert (mppi.walk, mppi.min_dist, mppi.budget, mppi.warm_start) == (200, 12, 25, False)
    for env in sorted(set(eval_plan.GRID9_ENVS) - set(eval_plan.FAR_ENVS)):
        with pytest.raises(SystemExit):
            eval_plan.parse_args(["--env", env, "--far"])
        assert f"--far is not defined for {env}" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        eval_plan.parse_args(["--env", "toy", "--far"])
    assert "--far applies to --env grid9-<level> only" in capsys.readouterr().err


def test_eval_plan_rejects_amp_for_the_direct_planner():
    eval_plan = _load_recipe("eval_plan")
    args = eval_plan.parse_args(["--env", "toy", "--planner", "direct", "--amp", "bf16"])
    model = types.SimpleNamespace(intent_actor=object())
    with pytest.raises(SystemExit, match="does not apply"):
        eval_plan.make_planner(args, model, {}, torch.device("cpu"))


def test_grid9_policy_gives_lewam_the_history_padding_and_goal_steps():
    """Before the first move the repeated start frames are padding; the goal horizon counts down per move."""
    from cleanjepa.planners import LeWAMPlanner

    class Recorder(LeWAMPlanner):
        def __init__(self):
            self.calls = []

        def plan(self, init_pixels, goal_pixels, action_dim=None, past_actions=None, history_pad=None, steps_to_goal=None):
            self.calls.append((history_pad.tolist(), steps_to_goal.tolist()))
            return torch.zeros(init_pixels.size(0), 1, 2)

    tasks = Grid9PlanningWorld("l0", 2)
    tasks.goal_cell = torch.full((2, 2), -1)  # Never reached.
    planner = Recorder()
    policy = MPCPolicy(planner, torch.zeros(2), torch.ones(2), img_size=72, history_size=3, goal_steps=2)
    tasks.rollout(policy, budget=3)
    assert planner.calls == [
        ([[True, True, False]] * 2, [2.0, 2.0]),
        ([[True, False, False]] * 2, [1.0, 1.0]),
        ([[False, False, False]] * 2, [1.0, 1.0]),  # never below one step
    ]


def test_lewam_checkpoint_round_trip(tmp_path):
    """A LeWAM checkpoint rebuilds the same model; train_wm checkpoints without `arch` stay JEPAWorldModels."""
    from cleanjepa import LeWAM

    args = {
        "arch": "lewam", "embed_dim": 32, "enc_depth": 1, "enc_heads": 4, "img_size": 28, "patch_size": 7,
        "frameskip": 2, "z_dim": 16, "proj_hidden": 32, "d_model": 16, "n_heads": 2, "depth": 1, "dropout": 0.0,
        "n_flow_steps": 2, "num_actions_pred": 4, "num_states_pred": 1, "history_size": 2, "goal_type": "sampled",
        "action_head": "flow", "state_head": "mse", "flow_alpha_act": 1.0, "flow_alpha_state": 1.0, "h_max": 10,
    }  # fmt: skip
    model = build_world_model(args, 3)
    path = tmp_path / "lewam.pt"
    save_world_model(path, model, args, {"mean": torch.zeros(3), "std": torch.ones(3)})
    loaded, cfg, _ = load_world_model(path)
    assert isinstance(loaded, LeWAM) and loaded.action_raw_dim == 3 and loaded.frameskip == 2
    assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in model.state_dict().items())
    with pytest.raises(ValueError, match="z_dim"):
        save_world_model(path, model, {k: v for k, v in args.items() if k != "z_dim"})
    with pytest.raises(ValueError, match="arch"):
        build_world_model({**args, "arch": "other"}, 3)
    assert not isinstance(build_world_model(TINY_CFG, 2), LeWAM)


def test_swm_random_actions_shape_bounds_and_determinism():
    """SwmPlanningWorld.random_actions returns deterministic, finite (B, A) actions within bounds."""
    import numpy as np

    from cleanjepa.worlds.swm import SwmPlanningWorld

    world = SwmPlanningWorld.__new__(SwmPlanningWorld)
    world.rows = np.arange(5)
    world.action_dim = 3
    world.action_low = torch.tensor([-2.5, 0.0, -1.0], dtype=torch.float32)
    world.action_high = torch.tensor([1.5, 4.0, 1.0], dtype=torch.float32)

    a1 = world.random_actions(torch.Generator().manual_seed(0))
    a2 = world.random_actions(torch.Generator().manual_seed(0))
    a3 = world.random_actions(torch.Generator().manual_seed(1))

    assert a1.shape == (5, 3)
    assert a1.dtype == torch.float32
    assert torch.isfinite(a1).all()
    assert (a1 >= world.action_low).all()
    assert (a1 <= world.action_high).all()
    assert torch.equal(a1, a2)
    assert not torch.equal(a1, a3)

    # SwmPolicyAdapter must mask terminated envs with NaN even when RandomPolicy returns finite actions.
    import types

    from cleanjepa.worlds.planning import RandomPolicy
    from cleanjepa.worlds.swm import SwmPolicyAdapter

    world.rows = np.arange(2)
    adapter = SwmPolicyAdapter(RandomPolicy(world, torch.Generator().manual_seed(0)), action_dim=3)
    adapter.set_env(
        types.SimpleNamespace(
            num_envs=2,
            action_space=types.SimpleNamespace(shape=(2, 3)),
            single_action_space=types.SimpleNamespace(shape=(3,)),
        )
    )
    info = {
        "pixels": np.zeros((2, 1, 8, 8, 3), dtype=np.uint8),
        "goal": np.zeros((2, 1, 8, 8, 3), dtype=np.uint8),
        "terminated": np.array([False, True]),
    }
    act = adapter.get_action(info)
    assert act.shape == (2, 3)
    assert np.isfinite(act[0]).all()
    assert np.isnan(act[1]).all()


def test_swm_planning_world_ignores_nan_terminal_actions(tmp_path):
    """SwmPlanningWorld computes finite [action_low, action_high] bounds when terminal actions are NaN."""
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    import numpy as np

    from cleanjepa.worlds.swm import SwmPlanningWorld

    path = tmp_path / "pusht_nan.h5"
    # 3 episodes x 10 steps; terminal step of every episode stores NaN actions, as in LeWM *_c1.h5 files.
    n_eps, ep_len = 3, 10
    ep_idx = np.repeat(np.arange(n_eps, dtype=np.int64), ep_len)
    step_idx = np.tile(np.arange(ep_len, dtype=np.int64), n_eps)
    actions = np.tile(np.array([[-1.5, 2.0], [3.0, -0.5]], dtype=np.float32), (n_eps * ep_len // 2, 1))
    actions[step_idx == ep_len - 1] = np.nan
    with h5py.File(path, "w") as f:
        f.create_dataset("episode_idx", data=ep_idx)
        f.create_dataset("step_idx", data=step_idx)
        f.create_dataset("action", data=actions)

    world = SwmPlanningWorld("pusht", str(path), num_tasks=2, goal_offset=3, action_block=1, seed=0)
    torch.testing.assert_close(world.action_low, torch.tensor([-1.5, -0.5]))
    torch.testing.assert_close(world.action_high, torch.tensor([3.0, 2.0]))
    sample = world.random_actions(torch.Generator().manual_seed(0))
    assert sample.shape == (2, 2) and torch.isfinite(sample).all()
    assert (sample >= world.action_low).all() and (sample <= world.action_high).all()

    all_nan = tmp_path / "all_nan.h5"
    with h5py.File(all_nan, "w") as f:
        f.create_dataset("episode_idx", data=ep_idx)
        f.create_dataset("step_idx", data=step_idx)
        f.create_dataset("action", data=np.full_like(actions, np.nan))
    with pytest.raises(ValueError, match="no finite actions"):
        SwmPlanningWorld("pusht", str(all_nan), num_tasks=2, goal_offset=3, action_block=1, seed=0)
