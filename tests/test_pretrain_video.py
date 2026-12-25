"""End-to-end and known-answer CPU tests for `pretrain_video.py`, Muon/WSD, and video benchmark."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from helpers import _check_training_diagnostics, _load_recipe, _toy_h5

from cleanjepa import from_pretrained
from cleanjepa.configs import TrainConfig, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _tiny_video_args(
    preset: str,
    save_dir: Path,
    *extra_tokens: str,
    **extra_overrides: object,
) -> list[str]:
    args = [
        "--config",
        str(REPO_ROOT / "configs" / preset),
        "--data.source",
        "synthetic",
        "--data.batch_size",
        "4",
        "--data.num_workers",
        "0",
        "--encoder.num_frames",
        "4",
        "--encoder.tubelet_size",
        "2",
        "--encoder.img_size",
        "32",
        "--encoder.patch_size",
        "8",
        "--encoder.embed_dim",
        "32",
        "--encoder.depth",
        "1",
        "--encoder.heads",
        "4",
        "--predictor.embed_dim",
        "32",
        "--predictor.pred_dim",
        "16",
        "--predictor.depth",
        "1",
        "--predictor.heads",
        "4",
        "--predictor.mlp_dim",
        "64",
        "--masking.num_targets",
        "4",
        "--masking.min_keep",
        "2",
        "--set",
        "masking.extra.random_crop=false",
        "--optim.warmup_epochs",
        "1",
        "--system.amp",
        "none",
        "--system.device",
        "cpu",
        "--system.seed",
        "0",
        "--epochs",
        "2",
        "--log_every",
        "1",
        "--eval_every",
        "1",
        "--save_dir",
        str(save_dir),
    ]
    for key, val in extra_overrides.items():
        args.extend([f"--{key}", str(val)])
    args.extend(extra_tokens)
    return args


def test_hdf5_validation_holds_out_whole_episodes(tmp_path: Path) -> None:
    # Clip windows of one episode overlap; validation must not see an episode training sees.
    path = _toy_h5(tmp_path / "toy.h5", episodes=20, steps=16, size=28)
    cfg = TrainConfig()
    cfg.data.source, cfg.data.path, cfg.data.batch_size, cfg.data.frameskip = "hdf5", path, 8, 1
    cfg.encoder.num_frames, cfg.encoder.img_size, cfg.eval_every = 4, 28, 1

    train, val = _load_recipe("pretrain_video").make_datasets(cfg)

    train_eps, val_eps = set(train.window_episodes.tolist()), set(val.window_episodes.tolist())
    assert val_eps and not train_eps & val_eps
    assert train_eps | val_eps == set(range(20))
    assert len(val_eps) == 2  # 10% of the episodes


def _video_cfg(source: str, path: str | Path, batch_size: int = 8) -> TrainConfig:
    cfg = TrainConfig()
    cfg.data.source, cfg.data.path, cfg.data.batch_size = source, str(path), batch_size
    cfg.data.frameskip, cfg.encoder.num_frames, cfg.encoder.img_size, cfg.eval_every = 1, 4, 28, 1
    return cfg


def test_hdf5_single_episode_does_not_split_overlapping_windows(tmp_path: Path) -> None:
    make_datasets = _load_recipe("pretrain_video").make_datasets
    # One 16-step episode yields 13 overlapping windows; return val=None instead of a random split.
    one_ep = _toy_h5(tmp_path / "one.h5", episodes=1, steps=16, size=28)
    train, val = make_datasets(_video_cfg("hdf5", one_ep, batch_size=8))
    assert val is None and len(train) == 13 and set(train.window_episodes.tolist()) == {0}
    # Healthy control: two 16-step episodes can hold out one whole episode (>= 8 train windows).
    two_ep = _toy_h5(tmp_path / "two.h5", episodes=2, steps=16, size=28)
    tr2, va2 = make_datasets(_video_cfg("hdf5", two_ep, batch_size=8))
    assert va2 is not None
    tr_eps, va_eps = set(tr2.window_episodes.tolist()), set(va2.window_episodes.tolist())
    assert tr_eps and va_eps and tr_eps.isdisjoint(va_eps)


def test_video_folder_split_layout_prevents_leak_and_preserves_unsplit(tmp_path: Path) -> None:
    make_datasets = _load_recipe("pretrain_video").make_datasets
    # Missing or empty requested train/ next to populated val/ must fail instead of falling back.
    split_root = tmp_path / "explicit"
    (split_root / "val").mkdir(parents=True)
    (split_root / "val" / "video.avi").write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="train"):
        make_datasets(_video_cfg("video_folder", split_root, batch_size=1))

    (split_root / "train").mkdir()
    with pytest.raises(FileNotFoundError, match="empty"):
        make_datasets(_video_cfg("video_folder", split_root, batch_size=1))

    # Healthy controls: explicit train/ + val/, flat directory, and class-only directory.
    (split_root / "train" / "tr.avi").write_bytes(b"")
    tr, va = make_datasets(_video_cfg("video_folder", split_root, batch_size=1))
    assert tr.root == split_root / "train" and va is not None and va.root == split_root / "val"
    assert [p.name for p, _ in tr.samples] == ["tr.avi"]
    assert [p.name for p, _ in va.samples] == ["video.avi"]
    (split_root / "val" / "video.avi").unlink()
    with pytest.raises(FileNotFoundError, match="empty"):
        make_datasets(_video_cfg("video_folder", split_root, batch_size=1))

    flat = tmp_path / "flat"
    flat.mkdir()
    (flat / "a.avi").write_bytes(b"")
    flat_tr, flat_va = make_datasets(_video_cfg("video_folder", flat, batch_size=4))
    assert flat_tr.root == flat and flat_tr.classes == ["unlabeled"] and flat_va is None

    cls_only = tmp_path / "classes"
    for cls in ("walk", "run"):
        (cls_only / cls).mkdir(parents=True)
        (cls_only / cls / f"{cls}.avi").write_bytes(b"")
    cls_tr, cls_va = make_datasets(_video_cfg("video_folder", cls_only, batch_size=4))
    assert cls_tr.root == cls_only and cls_tr.classes == ["run", "walk"] and cls_va is None


def test_video_presets_and_compile_fixed_mask_lengths() -> None:
    mod = _load_recipe("pretrain_video")

    # Known-answer 3D fixed-length invariant: Mc >= 1, Mt >= 1, Mc + Mt <= N.
    cases = ((1568, 8, 10), (1568, 4, 10), (32, 4, 2), (16, 2, 2))
    for num_tokens, k, min_keep in cases:
        mc, mt = mod.default_fixed_mask_lens_3d(num_tokens, k, (0.15, 0.2), min_keep)
        assert mc >= 1 and mt >= 1 and mc + mt <= num_tokens

    # Check V-JEPA presets resolve 3D sin-cos grid_size and compile fixed lengths cleanly.
    for preset, exp_opt, exp_sched in (
        ("vjepa_vit_l.yaml", "adamw", "cosine"),
        ("vjepa_vit_s_wsd.yaml", "muon", "wsd"),
    ):
        cfg = load_config(TrainConfig, REPO_ROOT / "configs" / preset)
        mod.resolve_config(cfg)
        assert cfg.optim.optimizer == exp_opt
        assert cfg.optim.schedule == exp_sched
        assert cfg.predictor.num_tokens == 1568
        assert cfg.predictor.extra["pos_embed_type"] == "sincos"
        assert cfg.predictor.extra["grid_size"] == [8, 14, 14]
        assert "fixed_context_len" not in cfg.masking.extra

        cfg.system.compile = True
        mod.resolve_config(cfg)
        mc = cfg.masking.extra["fixed_context_len"]
        mt = cfg.masking.extra["fixed_target_len"]
        assert mc >= 10 and mt >= 10 and mc + mt <= 1568

    # Check LeJEPA Muon+WSD image preset.
    img_mod = _load_recipe("pretrain_image")
    muon_cfg = img_mod.resolve_config(
        load_config(TrainConfig, REPO_ROOT / "configs" / "lejepa_muon_wsd.yaml")
    )
    assert muon_cfg.optim.optimizer == "muon"
    assert muon_cfg.optim.schedule == "wsd"
    assert muon_cfg.objective.name == "sigreg"


def test_pretrain_video_vjepa_ema_muon_wsd_end_to_end(tmp_path: Path) -> None:
    mod = _load_recipe("pretrain_video")
    save_dir = tmp_path / "vjepa_muon_wsd"
    mod.main(
        _tiny_video_args(
            "vjepa_vit_s_wsd.yaml",
            save_dir,
            "--set",
            "masking.extra.random_crop=true",
            keep_last=1,
        )
    )

    assert not (save_dir / "epoch_01.pt").exists()
    ckpt = torch.load(save_dir / "epoch_02.pt", map_location="cpu")
    assert ckpt["format"] == mod.CHECKPOINT_FORMAT
    assert ckpt["config"]["optim"]["optimizer"] == "muon"
    assert ckpt["config"]["optim"]["schedule"] == "wsd"
    assert {"encoder", "predictor", "target", "optimizer", "config", "provenance"} <= set(ckpt)
    assert "projector" not in ckpt

    # Final-epoch cleanjepa/v2 export loads bit-identically to the EMA target VideoViTEncoder.
    loaded = from_pretrained(save_dir / "pretrained")
    for k, v in loaded.state_dict().items():
        assert torch.equal(v, ckpt["target"][k]), f"Exported weight mismatch in {k}"

    rows = _read_jsonl(save_dir / "metrics.jsonl")
    train_rows = [r for r in rows if "loss" in r]
    val_rows = [r for r in rows if "val_loss" in r]
    assert len(train_rows) >= 2 and len(val_rows) == 2
    for row in train_rows:
        assert math.isfinite(float(row["loss"]))
        assert math.isfinite(float(row["grad_norm"]))
        assert float(row["eff_rank"]) > 1.0
        assert float(row["emb_std"]) > 0.0
        assert 0.998 <= float(row["momentum"]) <= 1.0
    for row in val_rows:
        assert math.isfinite(float(row["val_loss"]))


@pytest.mark.parametrize("objective_name", ["sigreg", "rdmreg"])
def test_pretrain_video_anti_collapse_no_ema(tmp_path: Path, objective_name: str) -> None:
    mod = _load_recipe("pretrain_video")
    save_dir = tmp_path / f"vjepa_{objective_name}"
    weight = "0.05" if objective_name == "sigreg" else "0.5"
    mod.main(
        _tiny_video_args(
            "vjepa_vit_l.yaml",
            save_dir,
            "--set",
            "objective.extra.proj_dim=16",
            "--set",
            "objective.extra.proj_hidden_dim=32",
            **{
                "objective.name": objective_name,
                "objective.weight": weight,
                "objective.num_proj": "32",
            },
        )
    )

    ckpt = torch.load(save_dir / "epoch_02.pt", map_location="cpu")
    assert ckpt["format"] == mod.CHECKPOINT_FORMAT
    assert ckpt["config"]["objective"]["name"] == objective_name
    assert "encoder" in ckpt and "predictor" in ckpt and "projector" in ckpt
    assert "target" not in ckpt

    loaded = from_pretrained(save_dir / "pretrained")
    for k, v in loaded.state_dict().items():
        assert torch.equal(v, ckpt["encoder"][k]), f"Exported weight mismatch in {k}"

    rows = _read_jsonl(save_dir / "metrics.jsonl")
    train_rows = [r for r in rows if "loss" in r]
    assert len(train_rows) >= 2
    for row in train_rows:
        assert math.isfinite(float(row["loss"]))
        assert math.isfinite(float(row["reg_loss"]))
        assert "momentum" not in row
        assert float(row["eff_rank"]) > 1.0
        if objective_name == "rdmreg":
            assert 0.0 < float(row["rdm_active_frac"]) <= 1.0


@pytest.mark.parametrize("preset", ["vjepa_vit_l.yaml", "vjepa_vit_s_wsd.yaml"])
def test_pretrain_video_exact_resume(tmp_path: Path, preset: str) -> None:
    mod = _load_recipe("pretrain_video")
    full_dir = tmp_path / f"full_{preset}"
    resumed_dir = tmp_path / f"resumed_{preset}"

    mod.main(_tiny_video_args(preset, full_dir, epochs=2))
    mod.main(
        _tiny_video_args(
            preset,
            resumed_dir,
            epochs=2,
            log_diagnostics=True,
            resume=str(full_dir / "epoch_01.pt"),
        )
    )

    full_ckpt = torch.load(full_dir / "epoch_02.pt", map_location="cpu")
    res_ckpt = torch.load(resumed_dir / "epoch_02.pt", map_location="cpu")
    assert full_ckpt["global_step"] == res_ckpt["global_step"]
    for part in ("encoder", "predictor", "target"):
        for key in full_ckpt[part]:
            assert torch.allclose(
                full_ckpt[part][key], res_ckpt[part][key], atol=1e-6, rtol=0.0
            ), f"Weight mismatch in {part}.{key}"

    full_e2 = [
        r for r in _read_jsonl(full_dir / "metrics.jsonl") if r["epoch"] == 2 and "loss" in r
    ]
    res_e2 = [
        r for r in _read_jsonl(resumed_dir / "metrics.jsonl") if r["epoch"] == 2 and "loss" in r
    ]
    assert len(full_e2) == len(res_e2) and len(full_e2) > 0
    for r_f, r_r in zip(full_e2, res_e2, strict=True):
        assert r_f["step"] == r_r["step"]
        assert float(r_f["loss"]) == pytest.approx(float(r_r["loss"]), abs=1e-6)
        assert float(r_f["lr"]) == pytest.approx(float(r_r["lr"]), abs=1e-12)


def test_pretrain_video_wsd_two_stage_cooldown(tmp_path: Path) -> None:
    mod = _load_recipe("pretrain_video")
    stage1_dir = tmp_path / "stage1"
    stage2_dir = tmp_path / "stage2"

    # Stage 1: warmup (1 epoch) + stable plateau (1 epoch) with wsd_decay_frac=0.0.
    mod.main(
        _tiny_video_args(
            "vjepa_vit_s_wsd.yaml",
            stage1_dir,
            "--set",
            "objective.extra.wsd_decay_frac=0.0",
            **{"optim.lr": "1e-3", "optim.min_lr": "1e-5", "epochs": "2"},
        )
    )
    s1_rows = [r for r in _read_jsonl(stage1_dir / "metrics.jsonl") if "loss" in r]
    s1_e2 = [r for r in s1_rows if r["epoch"] == 2]
    assert s1_e2 and all(float(r["lr"]) == pytest.approx(1e-3) for r in s1_e2)

    # Stage 2: resume from stage 1 plateau into 1-epoch cooldown down to exact min_lr.
    mod.main(
        _tiny_video_args(
            "vjepa_vit_s_wsd.yaml",
            stage2_dir,
            "--set",
            "objective.extra.wsd_cooldown=true",
            "--set",
            "objective.extra.wsd_decay_type=cosine",
            **{
                "optim.lr": "1e-3",
                "optim.min_lr": "1e-5",
                "epochs": "3",
                "resume": str(stage1_dir / "epoch_02.pt"),
            },
        )
    )
    s2_rows = [r for r in _read_jsonl(stage2_dir / "metrics.jsonl") if "loss" in r]
    assert len(s2_rows) > 1
    lrs = [float(r["lr"]) for r in s2_rows]
    # Monotonically decreasing from below peak lr to exact min_lr on the last cooldown step.
    assert lrs[0] < 1e-3
    assert all(lrs[i] >= lrs[i + 1] for i in range(len(lrs) - 1))
    assert lrs[-1] == pytest.approx(1e-5, abs=1e-10)

    s2_ckpt = torch.load(stage2_dir / "epoch_03.pt", map_location="cpu")
    s1_ckpt = torch.load(stage1_dir / "epoch_02.pt", map_location="cpu")
    assert s2_ckpt["wsd_cooldown_start_step"] == s1_ckpt["global_step"]

    # Cooldown must refuse when epochs <= checkpoint epoch or when unrelated config changes.
    with pytest.raises(SystemExit, match="cooldown requires epochs"):
        mod.main(
            _tiny_video_args(
                "vjepa_vit_s_wsd.yaml",
                tmp_path / "bad_ep",
                "--set",
                "objective.extra.wsd_cooldown=true",
                **{"optim.lr": "1e-3", "epochs": "2", "resume": str(stage1_dir / "epoch_02.pt")},
            )
        )
    with pytest.raises(SystemExit, match="mismatch"):
        mod.main(
            _tiny_video_args(
                "vjepa_vit_s_wsd.yaml",
                tmp_path / "bad_lr",
                "--set",
                "objective.extra.wsd_cooldown=true",
                **{"optim.lr": "2e-3", "epochs": "3", "resume": str(stage1_dir / "epoch_02.pt")},
            )
        )


def test_pretrain_image_lejepa_muon_wsd_end_to_end(tmp_path: Path) -> None:
    mod = _load_recipe("pretrain_image")
    save_dir = tmp_path / "lejepa_muon_wsd"
    args = [
        "--config",
        str(REPO_ROOT / "configs" / "lejepa_muon_wsd.yaml"),
        "--data.source",
        "synthetic",
        "--data.batch_size",
        "8",
        "--data.num_workers",
        "0",
        "--encoder.img_size",
        "32",
        "--encoder.patch_size",
        "8",
        "--encoder.embed_dim",
        "32",
        "--encoder.depth",
        "1",
        "--encoder.heads",
        "4",
        "--predictor.pred_dim",
        "32",
        "--predictor.mlp_dim",
        "64",
        "--set",
        "objective.extra.proj_dim=32",
        "--set",
        "objective.extra.proj_hidden_dim=64",
        "--masking.num_global_views",
        "2",
        "--masking.num_local_views",
        "2",
        "--objective.num_proj",
        "32",
        "--optim.warmup_epochs",
        "1",
        "--system.amp",
        "none",
        "--system.device",
        "cpu",
        "--system.seed",
        "0",
        "--epochs",
        "2",
        "--log_every",
        "1",
        "--eval_every",
        "1",
        "--save_dir",
        str(save_dir),
    ]
    mod.main(args)

    ckpt = torch.load(save_dir / "epoch_02.pt", map_location="cpu")
    assert ckpt["config"]["optim"]["optimizer"] == "muon"
    assert ckpt["config"]["optim"]["schedule"] == "wsd"
    assert "encoder" in ckpt and "projector" in ckpt and "target" not in ckpt
    rows = [r for r in _read_jsonl(save_dir / "metrics.jsonl") if "loss" in r]
    assert rows and all(math.isfinite(float(r["loss"])) for r in rows)


@pytest.mark.parametrize("amp", ["none", "bf16"])
def test_bench_speed_video_pretrain_smoke(tmp_path: Path, amp: str) -> None:
    out = tmp_path / f"bench_video_{amp}.json"
    argv = [
        "--mode",
        "video_pretrain",
        "--amp",
        amp,
        "--num-frames",
        "4",
        "--tubelet-size",
        "2",
        "--img-size",
        "32",
        "--patch-size",
        "8",
        "--embed-dim",
        "32",
        "--enc-depth",
        "1",
        "--enc-heads",
        "4",
        "--pred-depth",
        "1",
        "--pred-heads",
        "4",
        "--pred-dim",
        "16",
        "--batch-size",
        "4",
        "--num-targets",
        "4",
        "--warmup",
        "0",
        "--steps",
        "2",
        "--out",
        str(out),
    ]
    _load_recipe("bench_speed").main(argv)
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["mode"] == "video_pretrain"
    assert result["method"] == "vjepa"
    assert result["p10_ms"] <= result["median_ms"] <= result["p90_ms"]
    assert result["clips_per_s"] > 0.0 and result["frames_per_s"] > 0.0
    assert result["params_m"] >= 0.0
    assert "peak_memory_mb" in result and "provenance" in result


def test_pretrain_video_grad_checkpointing_parity(tmp_path: Path) -> None:
    mod = _load_recipe("pretrain_video")
    plain_dir = tmp_path / "plain"
    ckpt_dir = tmp_path / "grad_ckpt"

    mod.main(_tiny_video_args("vjepa_vit_l.yaml", plain_dir, epochs=1))
    mod.main(
        _tiny_video_args(
            "vjepa_vit_l.yaml",
            ckpt_dir,
            "--set",
            "encoder.extra.grad_checkpointing=true",
            epochs=1,
        )
    )

    plain_state = torch.load(plain_dir / "epoch_01.pt", map_location="cpu")["encoder"]
    ckpt_state = torch.load(ckpt_dir / "epoch_01.pt", map_location="cpu")["encoder"]
    assert plain_state.keys() == ckpt_state.keys()
    for key in plain_state:
        assert torch.allclose(plain_state[key], ckpt_state[key], atol=1e-5, rtol=0.0), (
            f"Activation checkpointing mismatch in {key}"
        )


def test_pretrain_video_multigroup_projection_reuse() -> None:
    import torch.nn.functional as F

    from cleanjepa import (
        EMAEncoder,
        MaskedPredictor,
        VideoViTEncoder,
        check_step_equivalence,
        gather_tokens,
        gpu_normalize_pixels,
    )

    mod = _load_recipe("pretrain_video")
    torch.manual_seed(0)
    enc = VideoViTEncoder(
        num_frames=4,
        img_size=16,
        patch_size=8,
        tubelet_size=2,
        embed_dim=16,
        depth=1,
        heads=2,
    )
    pred = MaskedPredictor(
        num_tokens=8,
        enc_dim=16,
        pred_dim=8,
        depth=1,
        heads=2,
        num_mask_tokens=2,
    )
    ema = EMAEncoder(enc)
    with torch.no_grad():
        for p in ema.target.parameters():
            p.mul_(0.8)

    clips = torch.rand(2, 4, 3, 16, 16)
    mask_groups = [
        (torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]]), torch.tensor([[4, 5], [5, 6]])),
        (torch.tensor([[2, 3, 4, 5], [0, 3, 4, 7]]), torch.tensor([[0, 1], [1, 2]])),
    ]

    def fixed_masker(batch_size: int, **_: object) -> list[tuple[torch.Tensor, torch.Tensor]]:
        assert batch_size == 2
        return mask_groups

    def ref_step() -> tuple[torch.Tensor, torch.Tensor]:
        video = gpu_normalize_pixels(clips, img_size=16).permute(0, 2, 1, 3, 4).contiguous()
        with torch.no_grad():
            h = ema(video)
        h_norm = F.layer_norm(h.float(), (h.size(-1),))
        losses = []
        for g, (ctx_idx, tgt_idx) in enumerate(mask_groups):
            ctx = enc(video, mask_indices=ctx_idx)
            tgt = gather_tokens(h_norm, tgt_idx).detach()
            out = pred(ctx, ctx_idx, tgt_idx, mask_group=g)
            losses.append(F.l1_loss(out.float(), tgt))
        return h.detach().float().mean(dim=1), torch.stack(losses).mean()

    tubelet_calls = 0

    def _count_tubelet(_m: torch.nn.Module, _inp: object, _out: object) -> None:
        nonlocal tubelet_calls
        tubelet_calls += 1

    def opt_step() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal tubelet_calls
        tubelet_calls = 0
        hook = enc.tubelet_embed.register_forward_hook(_count_tubelet)
        try:
            loss, _, _, _, diag_emb, _ = mod.video_forward_loss(
                clips_btchw=clips,
                enc_run=enc,
                pred_run=pred,
                proj_run=None,
                ema=ema,
                objective=ema,
                masker=fixed_masker,
                mask_gen=torch.Generator().manual_seed(0),
                img_size=16,
                random_crop=False,
                device=torch.device("cpu"),
                amp_dtype=torch.float32,
                use_amp=False,
                reg_weight=0.0,
            )
        finally:
            hook.remove()
        return diag_emb, loss

    params = [*enc.parameters(), *pred.parameters()]
    check = check_step_equivalence(ref_step, opt_step, params, atol=1e-5, rtol=1e-4)
    assert check.passed, (
        f"Multi-group video step mismatch: out={check.max_output_delta}, "
        f"loss={check.max_loss_delta}, grad={check.max_grad_delta}"
    )
    assert tubelet_calls == 1


def test_pretrain_video_diagnostics(tmp_path: Path) -> None:
    mod = _load_recipe("pretrain_video")

    def make_args(path: Path, **kw: object) -> list[str]:
        return _tiny_video_args("vjepa_vit_l.yaml", path, **kw)

    _check_training_diagnostics(mod.main, make_args, tmp_path)
