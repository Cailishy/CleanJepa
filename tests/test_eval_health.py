"""Known-answer latent geometry/drift and end-to-end tests for recipes/eval_health.py."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from helpers import _load_recipe, _tiny_encoder

from cleanjepa import (
    HJEPAWorldModel,
    JEPAWorldModel,
    LeWAM,
    VideoViTEncoder,
    ViTEncoder,
    file_fingerprint,
    latent_geometry,
    noise_invariance,
    rollout_drift,
)
from cleanjepa.checkpoint import build_world_model, save_world_model
from cleanjepa.hub import save_pretrained
from cleanjepa.training import export_pretrained_bundle


def test_latent_geometry_known_answers():
    torch.manual_seed(0)
    collapsed = torch.randn(128, 1) @ torch.ones(1, 8)
    ranked = latent_geometry(collapsed)
    assert ranked["effective_rank"].item() == pytest.approx(1.0, abs=1e-5)
    assert ranked["top1_energy"].item() == pytest.approx(1.0, abs=1e-5)
    assert ranked["top10_energy"].item() == pytest.approx(1.0, abs=1e-5)
    assert ranked["isotropy"].item() < 0.1

    torch.manual_seed(0)
    isotropic = latent_geometry(torch.randn(2048, 8))
    assert isotropic["effective_rank"].item() > 5.0
    assert isotropic["top1_energy"].item() < 0.3
    assert isotropic["isotropy"].item() > 0.5


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="requires MPS")
def test_mps_spectral_diagnostics() -> None:
    x = torch.cat([torch.eye(4), -torch.eye(4)])
    stats = latent_geometry(x.to("mps"))
    assert stats["effective_rank"].device.type == "mps"
    assert stats["effective_rank"].item() == pytest.approx(4.0)
    assert stats["top1_energy"].item() == pytest.approx(0.25)


def test_noise_invariance_known_answers():
    torch.manual_seed(0)
    x = torch.randn(16, 4)
    same = noise_invariance(x, x.clone())
    assert same["cosine"].item() == pytest.approx(1.0, abs=1e-6)
    assert same["mse"].item() == pytest.approx(0.0, abs=1e-7)
    different = noise_invariance(x, x + 1.0)
    assert different["cosine"].item() < 1.0 and different["mse"].item() > 0.0


def test_rollout_drift_known_answers():
    gt = torch.zeros(1, 4, 2)
    gt[0, :, 0] = torch.arange(4.0)
    same = rollout_drift(gt.clone(), gt, init_steps=1)
    assert same["mse_mean"].item() == pytest.approx(0.0, abs=1e-7)
    assert same["cosine_step_1"].item() == pytest.approx(1.0, abs=1e-6)
    assert same["identity_mse_mean"].item() > 0.0
    assert "identity_mse_step_3" in same


def test_random_baseline_is_a_fresh_init():
    # The random baseline must look like a newly built model: norms at the identity, no trained
    # parameter left, and embeddings on the scale of a fresh encoder (not shrunk by N(0, 0.02) norms).
    random_copy = _load_recipe("eval_health")._random_copy
    torch.manual_seed(0)
    fresh = ViTEncoder(img_size=32, patch_size=8, embed_dim=32, depth=2, heads=4).eval()
    trained = ViTEncoder(img_size=32, patch_size=8, embed_dim=32, depth=2, heads=4)
    with torch.no_grad():
        for p in trained.parameters():
            p.add_(torch.randn_like(p))
    baseline = random_copy(trained)

    assert not any(torch.equal(p, q) for p, q in zip(trained.parameters(), baseline.parameters(), strict=True))
    norms = [m for m in baseline.modules() if isinstance(m, torch.nn.LayerNorm)]
    assert norms and all(bool((m.weight == 1).all() and (m.bias == 0).all()) for m in norms)

    x = torch.randn(8, 3, 32, 32)
    with torch.no_grad():
        ratio = (baseline(x).std() / fresh(x).std()).item()
    assert 0.5 < ratio < 2.0


def _recipe_run(tmp_path, ckpt, *extra):
    out = tmp_path / "health.json"
    _load_recipe("eval_health").main(["--ckpt", str(ckpt), "--out", str(out), *extra])
    return json.loads(out.read_text())


def test_eval_health_encoder_bundle_end_to_end(tmp_path):
    encoder = ViTEncoder(img_size=32, patch_size=8, embed_dim=16, depth=1, heads=2)
    cfg = {"encoder": "vit", "img_size": 32, "patch_size": 8, "embed_dim": 16, "depth": 1,
           "heads": 2, "use_cls_token": True}  # fmt: skip
    bundle = save_pretrained(encoder, tmp_path / "encoder", cfg, kind="encoder")
    result = _recipe_run(
        tmp_path, bundle, "--synthetic", "--num-samples", "8", "--img-size", "32", "--batch-size", "4"
    )
    assert result["schema"] == "cleanjepa.result/v1" and result["kind"] == "health_encoder"
    assert "geometry/effective_rank" in result["metrics"]
    assert "noise/cosine" in result["metrics"]
    assert "random/geometry/effective_rank" in result["metrics"]

    pt = tmp_path / "encoder.pt"
    torch.save(
        {"format": "cleanjepa.pretrain_image/v1", "config": {"encoder": cfg}, "encoder": encoder.state_dict()},
        pt,
    )
    pt_result = _recipe_run(
        tmp_path, pt, "--synthetic", "--num-samples", "8", "--img-size", "32", "--batch-size", "4"
    )
    assert pt_result["kind"] == "health_encoder"
    for key, value in result["metrics"].items():
        assert pt_result["metrics"][key] == pytest.approx(value, abs=1e-6), key


def test_eval_health_world_model_end_to_end(tmp_path):
    # build_world_model (used by load_world_model) keeps the architecture's default MLP widths.
    model = JEPAWorldModel(_tiny_encoder(), action_dim=2, embed_dim=32, history_size=2,
                           predictor_depth=1, predictor_heads=4).eval()  # fmt: skip
    args = {"arch": "jepa", "embed_dim": 32, "history_size": 2, "rep": "cls", "head": "direct",
            "pred_depth": 1, "pred_heads": 4, "img_size": 28, "patch_size": 7, "enc_depth": 2,
            "enc_heads": 4, "frameskip": 1}  # fmt: skip
    path = tmp_path / "wm.pt"
    stats = {"mean": torch.zeros(2), "std": torch.ones(2)}
    save_world_model(path, model, args, stats)
    result = _recipe_run(
        tmp_path, path, "--synthetic-video", "--num-samples", "4", "--frames", "4", "--img-size", "28", "--batch-size", "2"
    )
    assert result["kind"] == "health_world_model"
    assert "rollout/mse_step_1" in result["metrics"]
    assert "rollout/identity_mse_step_1" in result["metrics"]
    assert "random/rollout/mse_step_1" in result["metrics"]

    bundle = export_pretrained_bundle(
        model, tmp_path / "v2_run", args, kind="world_model", metadata={"action_stats": stats}
    )
    v2_result = _recipe_run(
        tmp_path, bundle, "--synthetic-video", "--num-samples", "4", "--frames", "4", "--img-size", "28", "--batch-size", "2"
    )
    assert v2_result["kind"] == "health_world_model"
    for key, value in result["metrics"].items():
        assert v2_result["metrics"][key] == pytest.approx(value, abs=1e-6), key


def _write_toy_h5(path: Path, *, num_episodes: int = 4, ep_len: int = 10, size: int = 28) -> Path:
    """Write a contiguous HDF5 trajectory file with non-zero action stats and terminal NaN actions."""
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    np = pytest.importorskip("numpy")

    rows = num_episodes * ep_len
    rng = np.random.default_rng(0)
    ep_idx = np.repeat(np.arange(num_episodes, dtype=np.int64), ep_len)
    step_idx = np.tile(np.arange(ep_len, dtype=np.int64), num_episodes)
    pixels = rng.integers(0, 256, size=(rows, size, size, 3), dtype=np.uint8)
    actions = np.stack(
        [10.0 + 2.0 * np.sin(np.arange(rows, dtype=np.float32)), -5.0 + 4.0 * np.cos(np.arange(rows, dtype=np.float32))],
        axis=-1,
    ).astype(np.float32)
    actions[step_idx == ep_len - 1] = np.nan
    state = np.arange(rows * 2, dtype=np.float32).reshape(rows, 2)
    with h5py.File(path, "w") as f:
        f["episode_idx"] = ep_idx
        f["step_idx"] = step_idx
        f["pixels"] = pixels
        f["action"] = actions
        f["state"] = state
    return path


def _assert_matched_random_keys(metrics: dict[str, float]) -> None:
    base = {k for k in metrics if not k.startswith("random/")}
    rand = {k.removeprefix("random/") for k in metrics if k.startswith("random/")}
    assert base and base == rand
    assert all(math.isfinite(v) for v in metrics.values())


def test_eval_health_real_image_folder_and_hdf5_frames_end_to_end(tmp_path: Path) -> None:
    torch.manual_seed(0)
    encoder = ViTEncoder(img_size=32, patch_size=8, embed_dim=16, depth=1, heads=2)
    cfg = {
        "encoder": "vit", "img_size": 32, "patch_size": 8, "embed_dim": 16, "depth": 1,
        "heads": 2, "use_cls_token": True,
    }  # fmt: skip
    bundle = save_pretrained(encoder, tmp_path / "encoder", cfg, kind="encoder")

    # Build a class-structured image folder using pure-PyTorch .pt uint8 tensors (works without Pillow).
    folder = tmp_path / "images"
    gen = torch.Generator().manual_seed(0)
    for cls_name in ("cat", "dog"):
        cls_dir = folder / cls_name
        cls_dir.mkdir(parents=True)
        for idx in range(6):
            img = torch.randint(0, 256, (3, 24, 24), dtype=torch.uint8, generator=gen)
            torch.save(img, cls_dir / f"img_{idx}.pt")

    res_a = _recipe_run(
        tmp_path, bundle, "--data", str(folder), "--num-samples", "6", "--batch-size", "4", "--seed", "0", "--device", "cpu"
    )
    res_b = _recipe_run(
        tmp_path, bundle, "--data", str(folder), "--num-samples", "6", "--batch-size", "4", "--seed", "0", "--device", "cpu"
    )
    assert res_a["schema"] == "cleanjepa.result/v1" and res_a["kind"] == "health_encoder"
    assert res_a["config"]["synthetic"] is False and res_a["config"]["data_source"] == "imagefolder"
    assert res_a["config"]["num_samples"] == 6
    assert res_a["data"]["source"] == "imagefolder" and res_a["data"]["num_samples"] == 6
    fp = res_a["data"]["fingerprint"]
    assert fp["num_files"] == 12 and fp["total_bytes"] > 0 and len(fp["manifest_sha256"]) == 64
    _assert_matched_random_keys(res_a["metrics"])
    assert "geometry/effective_rank" in res_a["metrics"] and "noise/cosine" in res_a["metrics"]
    assert res_a["metrics"] == res_b["metrics"] and res_a["data"]["fingerprint"] == res_b["data"]["fingerprint"]

    # Adding a file changes the folder manifest fingerprint.
    torch.save(torch.zeros(3, 24, 24, dtype=torch.uint8), folder / "cat" / "extra.pt")
    res_c = _recipe_run(
        tmp_path, bundle, "--data", str(folder), "--num-samples", "6", "--batch-size", "4", "--seed", "0", "--device", "cpu"
    )
    assert res_c["data"]["fingerprint"]["num_files"] == 13
    assert res_c["data"]["fingerprint"]["manifest_sha256"] != fp["manifest_sha256"]

    # Image encoder can also evaluate single frames from an HDF5 file with file_fingerprint provenance.
    h5_path = _write_toy_h5(tmp_path / "frames.h5", num_episodes=2, ep_len=6, size=24)
    res_h5 = _recipe_run(
        tmp_path, bundle, "--data", str(h5_path), "--num-samples", "6", "--batch-size", "3", "--seed", "0", "--device", "cpu"
    )
    assert res_h5["kind"] == "health_encoder" and res_h5["data"]["source"] == "hdf5"
    assert res_h5["data"]["fingerprint"] == file_fingerprint(h5_path)
    _assert_matched_random_keys(res_h5["metrics"])

    # Video encoder can evaluate clips from an HDF5 file via build_video_dataset.
    vid_enc = VideoViTEncoder(img_size=16, patch_size=8, num_frames=4, tubelet_size=2, embed_dim=16, depth=1, heads=2)
    vid_cfg = {
        "encoder": "video_vit", "img_size": 16, "patch_size": 8, "num_frames": 4,
        "tubelet_size": 2, "embed_dim": 16, "depth": 1, "heads": 2,
    }  # fmt: skip
    vid_bundle = save_pretrained(vid_enc, tmp_path / "video_encoder", vid_cfg, kind="encoder")
    res_vid = _recipe_run(
        tmp_path, vid_bundle, "--data", str(h5_path), "--num-samples", "4", "--batch-size", "2", "--seed", "0", "--device", "cpu"
    )
    assert res_vid["kind"] == "health_encoder" and res_vid["config"]["modality"] == "video"
    assert res_vid["data"]["source"] == "hdf5" and res_vid["data"]["fingerprint"] == file_fingerprint(h5_path)
    _assert_matched_random_keys(res_vid["metrics"])


def test_eval_health_real_hdf5_world_model_action_stats_and_held_out(tmp_path: Path) -> None:
    h5_path = _write_toy_h5(tmp_path / "toy.h5", num_episodes=4, ep_len=10, size=28)
    fp = file_fingerprint(h5_path)

    torch.manual_seed(0)
    model = JEPAWorldModel(
        _tiny_encoder(), action_dim=2, embed_dim=32, history_size=2, predictor_depth=1, predictor_heads=4
    ).eval()
    args = {
        "arch": "jepa", "embed_dim": 32, "history_size": 2, "rep": "cls", "head": "direct",
        "pred_depth": 1, "pred_heads": 4, "img_size": 28, "patch_size": 7, "enc_depth": 2,
        "enc_heads": 4, "frameskip": 1, "val_fraction": 0.5, "val_split_seed": 0, "val_group_key": "",
    }  # fmt: skip
    # Distinct checkpoint action_stats (intentionally different from dataset sample mean/std).
    stats = {"mean": torch.tensor([10.0, -5.0]), "std": torch.tensor([2.0, 4.0])}
    pt_path = tmp_path / "wm.pt"
    save_world_model(pt_path, model, args, stats, data_fingerprint=fp)
    v2_bundle = export_pretrained_bundle(
        model, tmp_path / "v2_run", args, kind="world_model",
        metadata={"action_stats": stats, "data_fingerprint": fp},
    )  # fmt: skip

    common = ["--data", str(h5_path), "--num-samples", "6", "--frames", "4", "--batch-size", "3", "--seed", "0", "--device", "cpu"]
    pt_res = _recipe_run(tmp_path, pt_path, *common)
    pt_res_repeat = _recipe_run(tmp_path, pt_path, *common)
    v2_res = _recipe_run(tmp_path, v2_bundle, *common)

    assert pt_res["schema"] == "cleanjepa.result/v1" and pt_res["kind"] == "health_world_model"
    assert pt_res["config"]["synthetic"] is False and pt_res["config"]["frameskip"] == 1
    assert pt_res["data"]["source"] == "hdf5" and pt_res["data"]["fingerprint"] == fp
    assert pt_res["data"]["action_norm"] == "checkpoint" and pt_res["data"]["held_out"] is False
    assert pt_res["data"]["num_samples"] == 6
    _assert_matched_random_keys(pt_res["metrics"])
    assert "rollout/mse_step_1" in pt_res["metrics"] and "rollout/identity_mse_mean" in pt_res["metrics"]
    assert pt_res["metrics"] == pt_res_repeat["metrics"]
    for key, value in pt_res["metrics"].items():
        assert v2_res["metrics"][key] == pytest.approx(value, abs=1e-6), key

    # --held-out evaluates only the validation episodes and matches across .pt and v2 bundle.
    pt_held = _recipe_run(tmp_path, pt_path, *common, "--held-out")
    v2_held = _recipe_run(tmp_path, v2_bundle, *common, "--held-out")
    assert pt_held["data"]["held_out"] is True and pt_held["data"]["num_episodes"] == 2
    assert pt_held["config"]["held_out"] is True
    for key, value in pt_held["metrics"].items():
        assert v2_held["metrics"][key] == pytest.approx(value, abs=1e-6), key

    # --held-out refuses a different HDF5 file whose fingerprint does not match training provenance.
    other_h5 = _write_toy_h5(tmp_path / "other.h5", num_episodes=4, ep_len=8, size=28)
    with pytest.raises(SystemExit, match="another file"):
        _recipe_run(tmp_path, pt_path, "--data", str(other_h5), "--held-out", "--device", "cpu")

    # Known-answer check: _load_hdf5_trajectories normalizes raw HDF5 actions using checkpoint action_stats.
    eval_health = _load_recipe("eval_health")
    h5py = pytest.importorskip("h5py")
    np = pytest.importorskip("numpy")
    exact_h5 = tmp_path / "exact.h5"
    with h5py.File(exact_h5, "w") as f:
        f["episode_idx"] = np.zeros(5, dtype=np.int64)
        f["step_idx"] = np.arange(5, dtype=np.int64)
        f["pixels"] = np.zeros((5, 28, 28, 3), dtype=np.uint8)
        # Raw actions [12, -1] with stats mean=[10, -5], std=[2, 4] -> normalized [1.0, 1.0].
        f["action"] = np.tile(np.array([[12.0, -1.0]], dtype=np.float32), (5, 1))
    parsed = eval_health.parse_args(["--ckpt", str(pt_path), "--data", str(exact_h5), "--num-samples", "2", "--frames", "4"])
    _, norm_actions, meta = eval_health._load_hdf5_trajectories(
        parsed, model, {"action_stats": stats}, args, img_size=28, frames=4, frameskip=1
    )
    assert meta["action_norm"] == "checkpoint"
    torch.testing.assert_close(norm_actions, torch.ones_like(norm_actions), rtol=0, atol=1e-6)


def test_eval_health_real_data_validation_errors(tmp_path: Path) -> None:
    eval_health = _load_recipe("eval_health")
    with pytest.raises(SystemExit):
        eval_health.parse_args(["--ckpt", "m.pt", "--data", "x.h5", "--synthetic"])
    with pytest.raises(SystemExit):
        eval_health.parse_args(["--ckpt", "m.pt", "--synthetic", "--held-out"])
    with pytest.raises(SystemExit):
        eval_health.parse_args(["--ckpt", "m.pt", "--data", "x.h5", "--frameskip", "0"])

    # Mismatched --frameskip against a world model's action_dim fails with a clear error.
    h5_path = _write_toy_h5(tmp_path / "toy.h5", num_episodes=2, ep_len=12, size=28)
    model = JEPAWorldModel(
        _tiny_encoder(), action_dim=2, embed_dim=32, history_size=2, predictor_depth=1, predictor_heads=4
    ).eval()
    wm_args = {
        "arch": "jepa", "embed_dim": 32, "history_size": 2, "rep": "cls", "head": "direct",
        "pred_depth": 1, "pred_heads": 4, "img_size": 28, "patch_size": 7, "enc_depth": 2,
        "enc_heads": 4, "frameskip": 1,
    }  # fmt: skip
    pt_path = tmp_path / "wm.pt"
    save_world_model(pt_path, model, wm_args, {"mean": torch.zeros(2), "std": torch.ones(2)})
    with pytest.raises(SystemExit, match="action_dim"):
        _recipe_run(tmp_path, pt_path, "--data", str(h5_path), "--frameskip", "2", "--device", "cpu")

    # --held-out on an image encoder fails clearly.
    encoder = ViTEncoder(img_size=32, patch_size=8, embed_dim=16, depth=1, heads=2)
    enc_cfg = {"encoder": "vit", "img_size": 32, "patch_size": 8, "embed_dim": 16, "depth": 1, "heads": 2}
    bundle = save_pretrained(encoder, tmp_path / "enc", enc_cfg, kind="encoder")
    with pytest.raises(SystemExit, match="--held-out"):
        _recipe_run(tmp_path, bundle, "--data", str(h5_path), "--held-out", "--device", "cpu")


def _health_pt_and_v2_round_trip(tmp_path, model, args, stats, *, img_size, frames, action_dim):
    eval_health = _load_recipe("eval_health")
    assert eval_health._history_size(model) == model.history_size
    assert eval_health._action_dim(model) == action_dim
    pt = tmp_path / "model.pt"
    save_world_model(pt, model, args, stats)
    v2 = export_pretrained_bundle(
        model, tmp_path / "v2", args, kind="world_model", metadata={"action_stats": stats}
    )
    results = []
    for name, ckpt in (("pt", pt), ("v2", v2)):
        out = tmp_path / f"{name}.json"
        eval_health.main(
            ["--ckpt", str(ckpt), "--synthetic-video", "--num-samples", "4", "--frames", str(frames),
             "--img-size", str(img_size), "--batch-size", "2", "--device", "cpu", "--out", str(out)]
        )  # fmt: skip
        results.append(json.loads(out.read_text()))
    pt_result, v2_result = results
    assert pt_result["kind"] == v2_result["kind"] == "health_world_model"
    assert "rollout/identity_mse_step_1" in pt_result["metrics"]
    assert "random/geometry/effective_rank" in pt_result["metrics"]
    assert all(math.isfinite(value) for value in pt_result["metrics"].values())
    assert set(pt_result["metrics"]) == set(v2_result["metrics"])
    for key, value in pt_result["metrics"].items():
        assert v2_result["metrics"][key] == pytest.approx(value, abs=1e-6), key


def test_eval_health_hjepa_pt_and_v2_paths(tmp_path):
    args = {
        "arch": "hjepa", "encoder": "vit", "img_size": 16, "patch_size": 4, "embed_dim": 16,
        "enc_depth": 1, "enc_heads": 4, "history_size": 3, "head": "direct", "pred_depth": 1,
        "pred_heads": 4, "pred_dim_head": 8, "pred_mlp_dim": 32, "projector_hidden": 32,
        "num_levels": 2, "strides": [2], "windows": [1], "upper_embed_dim": 16,
        "upper_action_dim": 4, "upper_history_size": 3, "upper_encoder": "latent_mlp",
        "upper_encoder_hidden": 32, "upper_pred_depth": 1, "upper_pred_heads": 4,
        "upper_pred_mlp_dim": 32, "action_encoder_dim": 16, "action_encoder_heads": 2,
        "action_encoder_layers": 1, "action_queue_size": 16, "reg": "sigreg", "frameskip": 1,
    }  # fmt: skip
    model = build_world_model(args, action_dim=2).eval()
    assert isinstance(model, HJEPAWorldModel)
    stats = {"mean": torch.zeros(2), "std": torch.ones(2)}
    _health_pt_and_v2_round_trip(
        tmp_path, model, args, stats, img_size=16, frames=4, action_dim=2
    )


def test_eval_health_lewam_pt_and_v2_paths(tmp_path):
    args = {
        "arch": "lewam", "embed_dim": 32, "enc_depth": 1, "enc_heads": 4, "img_size": 28,
        "patch_size": 7, "frameskip": 2, "z_dim": 16, "proj_hidden": 32, "d_model": 16,
        "n_heads": 2, "depth": 1, "dropout": 0.0, "n_flow_steps": 2, "num_actions_pred": 4,
        "num_states_pred": 1, "history_size": 2, "goal_type": "sampled", "action_head": "flow",
        "state_head": "mse", "flow_alpha_act": 1.0, "flow_alpha_state": 1.0, "h_max": 10,
    }  # fmt: skip
    model = build_world_model(args, action_dim=3).eval()
    assert isinstance(model, LeWAM)
    stats = {"mean": torch.zeros(3), "std": torch.ones(3)}
    _health_pt_and_v2_round_trip(
        tmp_path, model, args, stats, img_size=28, frames=4, action_dim=6
    )


def test_eval_health_vjepa2_ac_uses_inferred_img_size_without_flag(tmp_path):
    from cleanjepa.checkpoint import VJEPA2AC_CHECKPOINT_FORMAT
    from cleanjepa.models.ac_predictor import ACPredictor, VJEPA2ACWorldModel

    enc = VideoViTEncoder(
        img_size=16, patch_size=8, tubelet_size=2, num_frames=2, embed_dim=16, depth=1, heads=2
    )
    pred = ACPredictor(embed_dim=16, action_dim=2, grid_size=(2, 2), pred_dim=16, depth=1, heads=2)
    vac = VJEPA2ACWorldModel(enc, pred, history_size=2).eval()
    ckpt = tmp_path / "vac_16.pt"
    torch.save(
        {
            "format": VJEPA2AC_CHECKPOINT_FORMAT,
            "model": vac.state_dict(),
            "args": {
                "img_size": 16, "patch_size": 8, "tubelet_size": 2, "enc_dim": 16, "enc_depth": 1,
                "enc_heads": 2, "pred_dim": 16, "pred_depth": 1, "pred_heads": 2,
                "history_size": 2, "frameskip": 1,
            },
            "action_dim": 2,
            "action_stats": {"mean": torch.zeros(2), "std": torch.ones(2)},
        },
        ckpt,
    )
    # Omit --img-size (defaults to 32); VideoViTEncoder has no .img_size attr so _world_metrics
    # must use the inferred img_size=16 instead of falling back to args.img_size=32.
    result = _recipe_run(
        tmp_path, ckpt, "--synthetic-video", "--num-samples", "4", "--frames", "4", "--batch-size", "2"
    )
    assert result["kind"] == "health_world_model"
    assert result["config"]["img_size"] == 16
    _assert_matched_random_keys(result["metrics"])
