"""Frozen Eyes adapter, frozen-backbone, checkpoint, and train_wm integration tests."""

from __future__ import annotations

import json
import math
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from helpers import (
    _load_recipe,
    _NormalizedDataset,
    _placeholder_data,
    _toy_args,
    _toy_h5,
    _train,
)
from torch.utils.data import DataLoader

from cleanjepa import (
    FrozenEyesAdapter,
    FrozenFeatureDataset,
    JEPAWorldModel,
    ViTEncoder,
    build_frozen_feature_cache,
    from_pretrained,
    frozen_cache_key,
    gpu_normalize_pixels,
)
from cleanjepa.checkpoint import load_world_model, save_world_model
from cleanjepa.configs import WorldModelConfig, load_config
from cleanjepa.training import export_pretrained_bundle

REPO_ROOT = Path(__file__).resolve().parents[1]


def _model(
    state_dim: int = 16, frozen_readout: str = "grid", frozen_adapter: str = "mlp", **kwargs
) -> JEPAWorldModel:
    torch.manual_seed(0)
    return JEPAWorldModel(
        ViTEncoder(img_size=28, patch_size=7, embed_dim=32, depth=1, heads=4),
        action_dim=2,
        embed_dim=state_dim,
        history_size=3,
        representation="cls",
        frozen_eyes=True,
        frozen_readout=frozen_readout,
        frozen_grid=2,
        frozen_adapter=frozen_adapter,
        frozen_adapter_hidden=32,
        predictor_depth=1,
        predictor_heads=4,
        projector_hidden_dim=32,
        predictor_head="linear",
        **kwargs,
    )


def _frozen_args(readout: str = "grid", adapter: str = "mlp") -> dict:
    return {
        "arch": "jepa", "encoder": "vit", "img_size": 28, "patch_size": 7, "embed_dim": 32,
        "enc_depth": 1, "enc_heads": 4, "state_dim": 16, "history_size": 3, "rep": "cls",
        "head": "direct", "pred_depth": 1, "pred_heads": 4, "reg": "sigreg", "frozen_eyes": True,
        "frozen_readout": readout, "frozen_grid": 2, "frozen_adapter": adapter,
        "frozen_adapter_hidden": 32, "predictor_head": "linear",
    }  # fmt: skip


def test_frozen_eyes_bf16_autocast_forward_backward_finite():
    model = _model().train()
    pixels = torch.randn(2, 4, 3, 28, 28)
    actions = torch.randn(2, 4, 2)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        _, emb = model.encode_features(pixels)
        pred = model.predict(emb[:, :3], model.encode_actions(actions[:, :3]))
        loss = (pred.float() - emb[:, 1:4].float()).pow(2).mean()
    assert torch.isfinite(emb.float()).all() and torch.isfinite(pred.float()).all()
    assert torch.isfinite(loss).all()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(grad).all() for grad in grads)
    assert not any(p.grad is not None for p in model.encoder.parameters())


def test_frozen_eyes_grid_readout_known_values():
    # 4x4 patch tokens valued by row-major index; 2x2 pooling averages each quadrant.
    values = torch.arange(16, dtype=torch.float32).reshape(16, 1)
    grid = FrozenEyesAdapter(1, 2, readout="grid", grid=2, mode="linear")
    expected = torch.tensor([[2.5, 4.5, 10.5, 12.5]])  # TL, TR, BL, BR
    assert torch.allclose(grid.read(values[None]), expected)
    mean = FrozenEyesAdapter(1, 2, readout="mean", mode="linear")
    assert torch.allclose(mean.read(values[None]), values.mean(dim=0, keepdim=True))
    # A 1x1 grid is global average pooling, so grid and mean agree there.
    one = FrozenEyesAdapter(1, 2, readout="grid", grid=1, mode="linear")
    assert torch.allclose(one.read(values[None]), mean.read(values[None]))
    # The encoder's known grid size avoids inferring it from a symbolic token count.
    known = FrozenEyesAdapter(1, 2, readout="grid", grid=2, mode="linear", input_grid=4)
    assert torch.allclose(known.read(values[None]), expected)
    with pytest.raises(ValueError, match="square patch grid"):
        FrozenEyesAdapter(1, 2, readout="grid", grid=2, mode="linear", input_grid=3).read(values[None])


def test_frozen_eyes_adapter_readouts_and_zero_initialized_mlp():
    features = torch.randn(5, 16, 8)
    grid = FrozenEyesAdapter(8, 4, readout="grid", grid=2, mode="linear")
    mean = FrozenEyesAdapter(8, 4, readout="mean", mode="linear")
    cls = FrozenEyesAdapter(8, 4, readout="cls", mode="linear")
    assert grid.feature_dim == 32 and mean.feature_dim == 8 and cls.feature_dim == 8
    assert grid(features).shape == (5, 4)
    assert mean(features).shape == (5, 4)
    assert cls(torch.randn(5, 8)).shape == (5, 4)

    mlp = FrozenEyesAdapter(8, 4, readout="grid", grid=2, mode="mlp", hidden=12)
    x = mlp.read(features)
    # The residual MLP output starts at zero, so the initial map is exactly the affine map.
    assert torch.equal(mlp(features), mlp.linear(mlp.norm(x)))
    with pytest.raises(ValueError, match="Unsupported readout"):
        FrozenEyesAdapter(8, 4, readout="bogus")
    with pytest.raises(ValueError, match="square patch grid"):
        grid(torch.randn(2, 15, 8))


def test_frozen_eyes_model_keeps_encoder_frozen_and_trains_adapter():
    model = _model()
    assert model.frozen_eyes and isinstance(model.projector, FrozenEyesAdapter)
    assert all(not p.requires_grad for p in model.encoder.parameters())
    assert not model.encoder.training
    model.train()
    assert not model.encoder.training

    pixels = torch.randn(2, 5, 3, 28, 28)
    actions = torch.randn(2, 5, 2)
    feat, emb = model.encode_features(pixels)
    assert feat.shape == (2, 5, 16, 32) and emb.shape == (2, 5, 16)
    pred = model.predict(emb[:, :3], model.encode_actions(actions[:, :3]))
    assert pred.shape == (2, 3, 16)
    rollout = model.rollout(emb[:, :3], actions[:, :4])
    assert rollout.shape == (2, 5, 16)

    loss = (pred - emb[:, 1:4]).pow(2).mean() + rollout[:, 3:].pow(2).mean()
    loss.backward()
    for module in (model.projector, model.pred_input, model.predictor, model.pred_head):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters())
    assert not any(p.grad is not None for p in model.encoder.parameters())

    # An optimizer step updates the adapter but leaves every frozen encoder tensor bit-identical.
    encoder_before = {key: value.clone() for key, value in model.encoder.state_dict().items()}
    torch.optim.AdamW(model.parameters(), lr=0.01).step()
    assert all(torch.equal(value, model.encoder.state_dict()[key]) for key, value in encoder_before.items())


def test_frozen_eyes_cached_readout_matches_online_forward_and_gradients():
    model = _model().eval()  # no predictor dropout: compare the two readout paths, not masks
    pixels = torch.randn(2, 4, 3, 28, 28)
    actions = torch.randn(2, 4, 2)
    readout = model.frozen_encoder_readout(pixels)
    assert readout.shape == (2, 4, 4 * 32)  # 2x2 grid over 4x4 patches, 32-d encoder

    feat, emb_online = model.encode_features(pixels)
    pred_online = model.predict(emb_online[:, :3], model.encode_actions(actions[:, :3]))
    loss_online = pred_online.square().mean() + emb_online.square().mean()
    loss_online.backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}

    model.zero_grad(set_to_none=True)
    emb_cached = model.encode_cached_features(readout)
    pred_cached = model.predict(emb_cached[:, :3], model.encode_actions(actions[:, :3]))
    loss_cached = pred_cached.square().mean() + emb_cached.square().mean()
    loss_cached.backward()

    torch.testing.assert_close(emb_cached, emb_online, atol=1e-6, rtol=0)
    torch.testing.assert_close(loss_cached, loss_online, atol=1e-6, rtol=0)
    for name, value in grads.items():
        torch.testing.assert_close(model.get_parameter(name).grad, value, atol=1e-5, rtol=0, msg=name)


@pytest.mark.parametrize("readout", ["cls", "mean", "grid"])
@pytest.mark.parametrize("adapter", ["linear", "mlp"])
def test_frozen_eyes_v2_round_trip_all_readouts_and_adapters(tmp_path, readout, adapter):
    model = _model(frozen_readout=readout, frozen_adapter=adapter)
    args = _frozen_args(readout, adapter)
    run = tmp_path / f"run_{readout}_{adapter}"
    export_pretrained_bundle(model, run, args, kind="world_model", subdir="pretrained")
    reloaded, bundle = from_pretrained(run / "pretrained", return_config=True)
    assert isinstance(reloaded.projector, FrozenEyesAdapter)
    assert (reloaded.projector.readout, reloaded.projector.mode) == (readout, adapter)
    assert bundle["config"]["frozen_readout"] == readout
    assert bundle["config"]["frozen_adapter"] == adapter
    assert all(torch.equal(value, reloaded.state_dict()[key]) for key, value in model.state_dict().items())


def test_frozen_eyes_checkpoint_round_trip_and_v2(tmp_path):
    model = _model()
    args = _frozen_args()
    stats = {"mean": torch.zeros(2), "std": torch.ones(2)}
    path = tmp_path / "frozen.pt"
    save_world_model(path, model, args, stats)
    loaded, cfg, saved = load_world_model(path)
    assert isinstance(loaded.projector, FrozenEyesAdapter) and loaded.embed_dim == 16
    assert saved is not None and torch.equal(saved["std"], stats["std"])
    assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in model.state_dict().items())

    # from_pretrained reads the v2 bundle exported by train_wm.
    run = tmp_path / "run"
    run.mkdir()
    export_pretrained_bundle(model, run, args, kind="world_model", subdir="pretrained")
    reloaded, bundle = from_pretrained(run / "pretrained", return_config=True)
    assert isinstance(reloaded, JEPAWorldModel) and isinstance(reloaded.projector, FrozenEyesAdapter)
    assert bundle["kind"] == "world_model" and bundle["config"]["state_dim"] == 16
    assert all(torch.equal(v, reloaded.state_dict()[k]) for k, v in model.state_dict().items())


def test_frozen_eyes_preset_and_config_parse(monkeypatch):
    train_wm = _load_recipe("train_wm")

    def parse(*argv):
        monkeypatch.setattr(sys, "argv", ["train_wm.py", "--data", "x.h5", *argv])
        return train_wm.parse_args()

    preset = parse("--preset", "frozen-eyes")
    assert preset.frozen_eyes and preset.encoder == "dinov2"
    assert (preset.embed_dim, preset.state_dim) == (384, 192)
    assert (preset.frozen_readout, preset.frozen_grid, preset.frozen_adapter) == ("grid", 2, "mlp")
    assert (preset.predictor_head, preset.rollout_steps) == ("linear", 5)
    assert parse("--preset", "frozen-eyes", "--frozen-cache-dir", "cache").frozen_cache_dir == "cache"
    cfg = load_config(WorldModelConfig, REPO_ROOT / "configs" / "wm_frozen_eyes.yaml")
    assert cfg.model.frozen_eyes and cfg.model.state_dim == 192
    assert cfg.model.rollout_steps == 5
    with pytest.raises(SystemExit):
        parse("--frozen-eyes", "--rep", "patches")
    with pytest.raises(SystemExit):
        parse("--frozen-eyes", "--no-projector")
    with pytest.raises(SystemExit):
        parse("--frozen-eyes", "--sadl-weight", "0.01")
    with pytest.raises(SystemExit):
        parse("--frozen-cache-dir", "cache")


def test_frozen_eyes_train_wm_rollout_resume_and_v2(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    common = [
        "--data", _placeholder_data(tmp_path),
        "--frozen-eyes", "--state-dim", "16", "--frozen-adapter-hidden", "32",
        "--predictor-head", "linear", "--rollout-steps", "2", "--epochs", "3",
    ]  # fmt: skip
    _train(monkeypatch, train_wm, *common, "--save-dir", str(tmp_path / "full"))
    ckpt = torch.load(tmp_path / "full" / "epoch_02.pt", map_location="cpu")
    assert ckpt["args"]["frozen_eyes"] is True
    assert ckpt["args"]["state_dim"] == 16 and ckpt["args"]["rollout_steps"] == 2
    rows = [json.loads(line) for line in (tmp_path / "full" / "metrics.jsonl").read_text().splitlines()]
    assert any("rollout_loss" in row and math.isfinite(row["rollout_loss"]) for row in rows)

    _train(monkeypatch, train_wm, *common, "--resume", str(tmp_path / "full" / "epoch_02.pt"),
           "--save-dir", str(tmp_path / "resumed"))  # fmt: skip
    full, resumed = (
        torch.load(tmp_path / name / "epoch_03.pt", map_location="cpu")["model"]
        for name in ("full", "resumed")
    )
    assert all(torch.equal(full[key], resumed[key]) for key in full)

    exported, bundle = from_pretrained(tmp_path / "full" / "pretrained", return_config=True)
    assert isinstance(exported.projector, FrozenEyesAdapter)
    assert bundle["config"]["frozen_eyes"] is True
    assert all(torch.equal(v, exported.state_dict()[k]) for k, v in full.items())


def test_frozen_eyes_frame_cache_shares_overlapping_frame_rows(tmp_path):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    from cleanjepa.data import HDF5TrajectoryDataset

    assert h5py  # the dataset opens the file through h5py
    path = _toy_h5(tmp_path / "toy.h5", episodes=4, steps=12, size=28)
    dataset = HDF5TrajectoryDataset(str(path), num_steps=4, frameskip=1, img_size=28)
    model = _model().eval()
    config = {
        **_frozen_args(),
        "frameskip": 1,
        "encoder_module": (),
        "dinov2_model": "dinov2_vits14",
    }
    key = frozen_cache_key(model, {"path": str(path)}, None, len(dataset), dataset.num_steps, config)
    cache = tmp_path / "cache"
    build_frozen_feature_cache(model, dataset, cache, key, batch_size=8, num_workers=2)

    metadata = json.loads((cache / "metadata.json").read_text())
    assert metadata["format"] == "cleanjepa.frozen_features/v2"
    assert metadata["layout"] == "frames"
    mapping = np.load(cache / "window_frames.npy")
    assert mapping.shape == (len(dataset), dataset.num_steps)
    assert metadata["shape"][0] == len(np.unique(mapping))
    assert metadata["shape"][0] < len(dataset) * dataset.num_steps

    wrapped = FrozenFeatureDataset(dataset, cache, key)
    for index in (0, len(dataset) // 2, len(dataset) - 1):
        expected = model.frozen_encoder_readout(dataset[index]["pixels"].unsqueeze(0))[0]
        # The cache encodes frames in batches and `expected` encodes one window, so the two
        # matmuls can round differently; an absolute bound alone is too tight near 1.
        torch.testing.assert_close(wrapped[index]["features"], expected, atol=1e-6, rtol=1e-5)


def test_frozen_eyes_frame_cache_matches_online_training(monkeypatch, tmp_path):
    pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    train_wm = _load_recipe("train_wm")
    path = _toy_h5(tmp_path / "overlap.h5", episodes=4, steps=12, size=28)
    common = [
        "--data", path, "--frameskip", "1",
        "--frozen-eyes", "--state-dim", "16", "--frozen-adapter-hidden", "32",
        "--predictor-head", "linear", "--rollout-steps", "2",
        "--epochs", "2", "--batch-size", "8",
    ]  # fmt: skip
    _train(monkeypatch, train_wm, *common, "--save-dir", str(tmp_path / "online"))
    cache = tmp_path / "cache"
    _train(monkeypatch, train_wm, *common, "--frozen-cache-dir", str(cache),
           "--save-dir", str(tmp_path / "cached"))  # fmt: skip
    metadata = json.loads((cache / "metadata.json").read_text())
    assert metadata["layout"] == "frames"
    assert metadata["shape"][0] < metadata["window_count"] * metadata["steps"]

    online = torch.load(tmp_path / "online" / "epoch_02.pt", map_location="cpu")["model"]
    cached = torch.load(tmp_path / "cached" / "epoch_02.pt", map_location="cpu")["model"]
    for key, value in online.items():
        torch.testing.assert_close(cached[key], value, atol=1e-5, rtol=0, msg=key)

    _train(monkeypatch, train_wm, *common, "--frozen-cache-dir", str(cache),
           "--resume", str(tmp_path / "cached" / "epoch_01.pt"),
           "--save-dir", str(tmp_path / "resumed"))  # fmt: skip
    resumed = torch.load(tmp_path / "resumed" / "epoch_02.pt", map_location="cpu")["model"]
    assert all(torch.equal(cached[key], resumed[key]) for key in cached)


def test_frozen_eyes_feature_cache_matches_online_and_resumes(monkeypatch, tmp_path):
    train_wm = _load_recipe("train_wm")
    eval_plan = _load_recipe("eval_plan")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    common = [
        "--data", _placeholder_data(tmp_path), "--frameskip", "1",
        "--frozen-eyes", "--state-dim", "16", "--frozen-adapter-hidden", "32",
        "--predictor-head", "linear", "--rollout-steps", "2", "--epochs", "2", "--val-fraction", "0.1",
    ]  # fmt: skip
    cache = tmp_path / "cache"
    _train(monkeypatch, train_wm, *common, "--save-dir", str(tmp_path / "online"))
    _train(monkeypatch, train_wm, *common, "--frozen-cache-dir", str(cache),
           "--save-dir", str(tmp_path / "cached"))  # fmt: skip
    assert (cache / "features.npy").is_file() and (cache / "metadata.json").is_file()

    online = torch.load(tmp_path / "online" / "epoch_02.pt", map_location="cpu")["model"]
    cached = torch.load(tmp_path / "cached" / "epoch_02.pt", map_location="cpu")["model"]
    for key, value in online.items():
        torch.testing.assert_close(cached[key], value, atol=1e-5, rtol=0, msg=key)

    # Resuming a cached run reuses the cache and reproduces epoch 2 exactly.
    _train(monkeypatch, train_wm, *common, "--frozen-cache-dir", str(cache),
           "--resume", str(tmp_path / "cached" / "epoch_01.pt"), "--save-dir", str(tmp_path / "resumed"))  # fmt: skip
    resumed = torch.load(tmp_path / "resumed" / "epoch_02.pt", map_location="cpu")["model"]
    assert all(torch.equal(cached[key], resumed[key]) for key in cached)

    # The resulting checkpoint still evaluates online through the raw-frame path.
    out = tmp_path / "plan.json"
    eval_plan.main(
        ["--env", "toy", "--ckpt", str(tmp_path / "cached" / "epoch_02.pt"), "--planner", "cem",
         "--num-eval", "2", "--horizon", "2", "--budget", "2", "--num-samples", "4",
         "--n-steps", "2", "--device", "cpu", "--out", str(out)]
    )  # fmt: skip
    assert json.loads(out.read_text())["metrics"]["success_rate"] >= 0.0

    # A cache built for another readout or different random encoder weights is refused.
    with pytest.raises(ValueError, match="different dataset, split, encoder, or readout"):
        _train(monkeypatch, train_wm, *common, "--frozen-readout", "mean", "--frozen-cache-dir", str(cache),
               "--epochs", "1", "--save-dir", str(tmp_path / "stale"))  # fmt: skip
    with pytest.raises(ValueError, match="different dataset, split, encoder, or readout"):
        _train(monkeypatch, train_wm, *common, "--seed", "7", "--frozen-cache-dir", str(cache),
               "--epochs", "1", "--save-dir", str(tmp_path / "stale_seed"))  # fmt: skip


def test_frozen_eyes_planning_rollout_with_eval_plan(monkeypatch, tmp_path):
    eval_plan = _load_recipe("eval_plan")
    train_wm = _load_recipe("train_wm")
    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _NormalizedDataset)
    run = tmp_path / "run"
    _train(
        monkeypatch, train_wm, *_toy_args(tmp_path),
        "--frozen-eyes", "--state-dim", "16", "--frozen-adapter-hidden", "32",
        "--predictor-head", "linear", "--rollout-steps", "2", "--epochs", "1",
        "--save-dir", str(run),
    )  # fmt: skip
    out = tmp_path / "plan.json"
    eval_plan.main(
        ["--env", "toy", "--ckpt", str(run / "epoch_01.pt"), "--planner", "cem",
         "--num-eval", "2", "--horizon", "2", "--budget", "2", "--num-samples", "4",
         "--n-steps", "2", "--device", "cpu", "--out", str(out)]
    )  # fmt: skip
    result = json.loads(out.read_text())
    assert result["metrics"]["success_rate"] >= 0.0
    assert result["config"]["env"] == "toy"


def test_frozen_eyes_uint8_hdf5_workers_cache_matches_online(monkeypatch, tmp_path):
    pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    from cleanjepa.data import HDF5TrajectoryDataset

    # Store 16x16 raw uint8 frames while training at img_size=28 so the cache path exercises
    # uint8 normalization, bilinear resizing, and worker reads over a real HDF5 file.
    path = _toy_h5(tmp_path / "uint8_16.h5", episodes=6, steps=10, size=16)
    dataset = HDF5TrajectoryDataset(str(path), num_steps=4, frameskip=1, img_size=28, return_uint8=True)
    float_dataset = HDF5TrajectoryDataset(str(path), num_steps=4, frameskip=1, img_size=28, return_uint8=False)

    # Open the HDF5 handle in the parent first to verify workers and pickling stay safe afterwards.
    sample = dataset[0]
    assert sample["pixels"].dtype == torch.uint8
    assert sample["pixels"].shape == (4, 3, 16, 16)
    unpickled_ds = pickle.loads(pickle.dumps(dataset))
    assert torch.equal(unpickled_ds[0]["pixels"], sample["pixels"])

    model = _model().eval()
    config = {**_frozen_args(), "frameskip": 1, "encoder_module": (), "dinov2_model": "dinov2_vits14"}
    key = frozen_cache_key(model, {"path": str(path)}, None, len(dataset), dataset.num_steps, config)
    cache = tmp_path / "cache"
    build_frozen_feature_cache(model, dataset, cache, key, batch_size=8, num_workers=2)

    metadata = json.loads((cache / "metadata.json").read_text())
    assert metadata["layout"] == "frames"
    assert metadata["shape"][0] < len(dataset) * dataset.num_steps
    assert list(cache.glob("*.tmp")) == []

    wrapped = FrozenFeatureDataset(dataset, cache, key)
    payload = pickle.dumps(wrapped)
    assert len(payload) < wrapped.features.nbytes
    assert torch.equal(pickle.loads(payload)[0]["features"], wrapped[0]["features"])

    loader = DataLoader(wrapped, batch_size=8, shuffle=False, num_workers=2)
    offset = 0
    for batch in loader:
        assert batch["pixels"].dtype == torch.uint8
        online_uint8 = model.frozen_encoder_readout(gpu_normalize_pixels(batch["pixels"], img_size=28))
        torch.testing.assert_close(batch["features"], online_uint8, atol=1e-6, rtol=0)
        float_pixels = torch.stack([float_dataset[i]["pixels"] for i in range(offset, offset + batch["pixels"].size(0))])
        online_float = model.frozen_encoder_readout(float_pixels)
        torch.testing.assert_close(batch["features"], online_float, atol=1e-5, rtol=0)
        offset += batch["pixels"].size(0)
    assert offset == len(dataset)

    # Short train_wm run forcing return_uint8=True on real HDF5 with num_workers=2 matches online.
    train_wm = _load_recipe("train_wm")
    seen_uint8: list[bool] = []

    def _uint8_hdf5(*args, **kwargs):
        kwargs["return_uint8"] = True
        ds = HDF5TrajectoryDataset(*args, **kwargs)
        seen_uint8.append(ds.return_uint8)
        return ds

    monkeypatch.setattr(train_wm, "HDF5TrajectoryDataset", _uint8_hdf5)
    common = [
        "--data", path, "--frameskip", "1", "--num-workers", "2", "--val-fraction", "0.2",
        "--frozen-eyes", "--state-dim", "16", "--frozen-adapter-hidden", "32",
        "--predictor-head", "linear", "--rollout-steps", "2",
        "--epochs", "2", "--batch-size", "8",
    ]  # fmt: skip
    _train(monkeypatch, train_wm, *common, "--save-dir", str(tmp_path / "online"))
    train_cache = tmp_path / "train_cache"
    _train(
        monkeypatch, train_wm, *common, "--frozen-cache-dir", str(train_cache),
        "--save-dir", str(tmp_path / "cached"),
    )  # fmt: skip
    assert seen_uint8 and all(seen_uint8)
    assert list(train_cache.glob("*.tmp")) == []
    online_ckpt = torch.load(tmp_path / "online" / "epoch_02.pt", map_location="cpu")
    cached_ckpt = torch.load(tmp_path / "cached" / "epoch_02.pt", map_location="cpu")
    assert cached_ckpt["args"]["num_workers"] == 2
    for name, value in online_ckpt["model"].items():
        torch.testing.assert_close(cached_ckpt["model"][name], value, atol=1e-5, rtol=0, msg=name)


def test_frozen_eyes_resume_uses_checkpoint_encoder_and_refuses_stale_cache(monkeypatch, tmp_path):
    pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    train_wm = _load_recipe("train_wm")
    path = _toy_h5(tmp_path / "resume.h5", episodes=6, steps=10, size=28)
    common = [
        "--data", path, "--frameskip", "1",
        "--frozen-eyes", "--state-dim", "16", "--frozen-adapter-hidden", "32",
        "--predictor-head", "linear", "--rollout-steps", "2",
        "--epochs", "2", "--batch-size", "8",
    ]  # fmt: skip
    fresh_cache = tmp_path / "fresh_cache"
    _train(
        monkeypatch, train_wm, *common, "--frozen-cache-dir", str(fresh_cache),
        "--save-dir", str(tmp_path / "fresh"),
    )  # fmt: skip
    fresh_meta = json.loads((fresh_cache / "metadata.json").read_text())

    # Simulate resuming a checkpoint whose frozen encoder differs from a fresh --seed 0 init.
    ckpt_path = tmp_path / "nonfresh_epoch_01.pt"
    ckpt = torch.load(tmp_path / "fresh" / "epoch_01.pt", map_location="cpu")
    for key, tensor in ckpt["model"].items():
        if key.startswith("encoder.") and tensor.is_floating_point():
            ckpt["model"][key] = tensor + 0.25
    torch.save(ckpt, ckpt_path)

    # Reusing the fresh-encoder cache must be refused with a clear encoder-weight mismatch error.
    with pytest.raises(ValueError, match=r"different dataset, split, encoder, or readout.*encoder_weights"):
        _train(
            monkeypatch, train_wm, *common, "--resume", str(ckpt_path),
            "--frozen-cache-dir", str(fresh_cache), "--save-dir", str(tmp_path / "stale_resume"),
        )  # fmt: skip

    # Building into a new cache dir uses the resumed checkpoint's encoder and matches online resume.
    resumed_cache = tmp_path / "resumed_cache"
    _train(
        monkeypatch, train_wm, *common, "--resume", str(ckpt_path),
        "--save-dir", str(tmp_path / "resumed_online"),
    )  # fmt: skip
    _train(
        monkeypatch, train_wm, *common, "--resume", str(ckpt_path),
        "--frozen-cache-dir", str(resumed_cache), "--save-dir", str(tmp_path / "resumed_cached"),
    )  # fmt: skip
    resumed_meta = json.loads((resumed_cache / "metadata.json").read_text())
    assert resumed_meta["key"]["encoder_weights"] != fresh_meta["key"]["encoder_weights"]

    fresh_end = torch.load(tmp_path / "fresh" / "epoch_02.pt", map_location="cpu")["model"]
    resumed_online = torch.load(tmp_path / "resumed_online" / "epoch_02.pt", map_location="cpu")["model"]
    resumed_cached = torch.load(tmp_path / "resumed_cached" / "epoch_02.pt", map_location="cpu")["model"]
    for name, value in resumed_online.items():
        torch.testing.assert_close(resumed_cached[name], value, atol=1e-5, rtol=0, msg=name)
    assert not torch.allclose(resumed_cached["projector.linear.weight"], fresh_end["projector.linear.weight"])

    # A second resume against the checkpoint-encoder cache reuses it without rebuilding.
    stat_before = (resumed_cache / "features.npy").stat()
    _train(
        monkeypatch, train_wm, *common, "--resume", str(ckpt_path),
        "--frozen-cache-dir", str(resumed_cache), "--save-dir", str(tmp_path / "resumed_cached_again"),
    )  # fmt: skip
    stat_after = (resumed_cache / "features.npy").stat()
    assert (stat_before.st_ino, stat_before.st_mtime_ns) == (stat_after.st_ino, stat_after.st_mtime_ns)
    resumed_again = torch.load(tmp_path / "resumed_cached_again" / "epoch_02.pt", map_location="cpu")["model"]
    assert all(torch.equal(resumed_cached[k], resumed_again[k]) for k in resumed_cached)


@pytest.mark.parametrize("layout", ["frames", "windows"])
def test_frozen_eyes_cache_atomic_rename_and_partial_cleanup(monkeypatch, tmp_path, layout):
    if layout == "frames":
        pytest.importorskip("h5py")
        pytest.importorskip("hdf5plugin")
        from cleanjepa.data import HDF5TrajectoryDataset

        path = _toy_h5(tmp_path / "atomic.h5", episodes=4, steps=10, size=28)
        dataset = HDF5TrajectoryDataset(str(path), num_steps=4, frameskip=1, img_size=28)
    else:
        path = _placeholder_data(tmp_path)
        dataset = _NormalizedDataset(path, num_steps=4, frameskip=1, img_size=28, return_uint8=False)

    model = _model().eval()
    config = {**_frozen_args(), "frameskip": 1, "encoder_module": (), "dinov2_model": "dinov2_vits14"}
    key = frozen_cache_key(model, {"path": str(path)}, None, len(dataset), 4, config)
    cache = tmp_path / f"cache_{layout}"

    # 1. Mid-build failure removes all .tmp files and commits no final files.
    orig_readout = model.frozen_encoder_readout
    calls = 0

    def _failing_readout(pixels):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected mid-build failure")
        return orig_readout(pixels)

    monkeypatch.setattr(model, "frozen_encoder_readout", _failing_readout)
    with pytest.raises(RuntimeError, match="injected mid-build failure"):
        build_frozen_feature_cache(model, dataset, cache, key, batch_size=4)
    assert list(cache.glob("*.tmp")) == []
    assert not (cache / "features.npy").exists()
    assert not (cache / "window_frames.npy").exists()
    assert not (cache / "metadata.json").exists()
    with pytest.raises(ValueError, match="no frozen-feature cache"):
        FrozenFeatureDataset(dataset, cache, key)

    # 2. Failure right before committing metadata.json cleans up metadata.json.tmp and leaves no valid cache.
    monkeypatch.setattr(model, "frozen_encoder_readout", orig_readout)
    orig_replace = os.replace

    def _failing_metadata_replace(src, dst):
        if Path(dst).name == "metadata.json":
            raise OSError("injected metadata commit failure")
        return orig_replace(src, dst)

    monkeypatch.setattr(os, "replace", _failing_metadata_replace)
    with pytest.raises(OSError, match="injected metadata commit failure"):
        build_frozen_feature_cache(model, dataset, cache, key, batch_size=4)
    assert list(cache.glob("*.tmp")) == []
    assert not (cache / "metadata.json").exists()
    with pytest.raises(ValueError, match="no frozen-feature cache"):
        FrozenFeatureDataset(dataset, cache, key)

    # 3. Subsequent clean build recovers and matches online readouts.
    monkeypatch.setattr(os, "replace", orig_replace)
    build_frozen_feature_cache(model, dataset, cache, key, batch_size=4)
    assert list(cache.glob("*.tmp")) == []
    wrapped = FrozenFeatureDataset(dataset, cache, key)
    expected = model.frozen_encoder_readout(dataset[0]["pixels"].unsqueeze(0))[0]
    torch.testing.assert_close(wrapped[0]["features"], expected, atol=1e-6, rtol=1e-5)

    # 4. A frame cache missing window_frames.npy is treated as partial and rebuilt cleanly.
    if layout == "frames":
        del wrapped  # Release both memory maps before removing cache files on Windows.
        (cache / "window_frames.npy").unlink()
        with pytest.raises(ValueError, match="no frozen-feature cache"):
            FrozenFeatureDataset(dataset, cache, key)
        build_frozen_feature_cache(model, dataset, cache, key, batch_size=4)
        assert (cache / "window_frames.npy").is_file()
        assert list(cache.glob("*.tmp")) == []
        rebuilt = FrozenFeatureDataset(dataset, cache, key)
        torch.testing.assert_close(rebuilt[0]["features"], expected, atol=1e-6, rtol=1e-5)


def test_encoder_weights_digest_handles_bfloat16():
    from cleanjepa.data.frozen_cache import _encoder_weights_digest

    enc_a = torch.nn.Linear(4, 4).to(torch.bfloat16)
    enc_b = torch.nn.Linear(4, 4).to(torch.bfloat16)
    with torch.no_grad():
        enc_b.weight.copy_(enc_a.weight)
        enc_b.bias.copy_(enc_a.bias)
    d_a = _encoder_weights_digest(enc_a)
    assert len(d_a) == 64 and d_a == _encoder_weights_digest(enc_b)
    with torch.no_grad():
        enc_b.weight[0, 0] += 1.0
    assert _encoder_weights_digest(enc_b) != d_a
