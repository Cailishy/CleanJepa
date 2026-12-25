"""End-to-end and known-answer CPU tests for `pretrain_image.py`, presets, and `bench_speed.py`."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from helpers import _check_training_diagnostics, _load_recipe

from cleanjepa import from_pretrained
from cleanjepa.configs import OptimConfig, TrainConfig, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def _tiny_ijepa_args(save_dir: Path, **extra_overrides: object) -> list[str]:
    args = [
        "--config",
        str(REPO_ROOT / "configs" / "ijepa_vit_b.yaml"),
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
        "--predictor.embed_dim",
        "32",
        "--predictor.pred_dim",
        "16",
        "--predictor.depth",
        "1",
        "--predictor.heads",
        "4",
        "--masking.num_targets",
        "2",
        "--masking.min_keep",
        "2",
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
    return args


def _tiny_multiview_args(preset: str, save_dir: Path, **extra_overrides: object) -> list[str]:
    args = [
        "--config",
        str(REPO_ROOT / "configs" / preset),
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
    for key, val in extra_overrides.items():
        args.extend([f"--{key}", str(val)])
    return args


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_schedules_known_answers() -> None:
    mod = _load_recipe("pretrain_image")
    optim = OptimConfig(
        lr=1e-3,
        min_lr=1e-5,
        weight_decay=0.04,
        weight_decay_end=0.4,
        warmup_epochs=2,
        schedule="cosine",
    )
    # 10 steps/epoch, 10 epochs -> total 100 steps, warmup 20 steps.
    assert mod.make_lr_schedule(optim, 100, 10)(0) == pytest.approx(1e-3 * 1 / 20)
    assert mod.make_lr_schedule(optim, 100, 10)(19) == pytest.approx(1e-3)
    # Midpoint of cosine decay (step 20 + 40 = 60): exact mean of lr and min_lr.
    assert mod.make_lr_schedule(optim, 100, 10)(60) == pytest.approx(0.5 * (1e-3 + 1e-5))
    assert mod.make_lr_schedule(optim, 100, 10)(100) == pytest.approx(1e-5)

    # Constant schedule holds peak lr after warmup.
    const_opt = OptimConfig(lr=5e-4, warmup_epochs=1, schedule="constant")
    assert mod.make_lr_schedule(const_opt, 40, 4)(0) == pytest.approx(5e-4 * 0.25)
    assert mod.make_lr_schedule(const_opt, 40, 4)(39) == pytest.approx(5e-4)

    # Weight decay cosine from 0.04 to 0.40 over 100 steps.
    assert mod.compute_wd(49, 100, optim) == pytest.approx(0.5 * (0.04 + 0.4))
    assert mod.compute_wd(99, 100, optim) == pytest.approx(0.4)
    flat_opt = OptimConfig(weight_decay=0.05, weight_decay_end=0.05)
    assert mod.compute_wd(37, 100, flat_opt) == pytest.approx(0.05)


def test_multiview_loss_closed_form_and_no_stopgrad() -> None:
    # Verify exact LeJEPA invariance MSE and symmetric gradients across views (no stop-grad).
    z0 = torch.tensor([[1.0, -1.0, 2.0, 0.0]], requires_grad=True)
    z1 = torch.tensor([[3.0, 1.0, -2.0, 4.0]], requires_grad=True)
    z_views = torch.stack([z0, z1], dim=1)  # (B=1, V=2, D=4)
    z_mean = z_views[:, :2].mean(dim=1, keepdim=True)
    pred_loss = (z_views - z_mean).square().mean()

    expected = ((z0.detach() - z1.detach()) / 2.0).square().mean()
    assert torch.allclose(pred_loss, expected, atol=1e-7)

    pred_loss.backward()
    assert z0.grad is not None and z1.grad is not None
    assert z0.grad.abs().sum().item() > 0.0
    # Without stop-gradient, both global views receive equal and opposite gradients.
    assert torch.allclose(z0.grad, -z1.grad, atol=1e-7)


def test_presets_load_and_resolve_and_validate() -> None:
    mod = _load_recipe("pretrain_image")

    ijepa_cfg = mod.resolve_config(
        load_config(TrainConfig, REPO_ROOT / "configs" / "ijepa_vit_b.yaml")
    )
    assert ijepa_cfg.masking.name == "multiblock_2d"
    assert ijepa_cfg.objective.name == "ema"
    assert ijepa_cfg.encoder.extra["use_cls_token"] is False
    assert ijepa_cfg.encoder.extra["pos_embed_type"] == "sincos"
    assert ijepa_cfg.encoder.extra["norm_eps"] == pytest.approx(1e-6)
    assert ijepa_cfg.predictor.extra["independent_targets"] is True

    lejepa_cfg = mod.resolve_config(
        load_config(TrainConfig, REPO_ROOT / "configs" / "lejepa_vit_s.yaml")
    )
    assert lejepa_cfg.masking.name == "multiview"
    assert lejepa_cfg.objective.name == "sigreg"
    assert lejepa_cfg.encoder.extra["use_cls_token"] is True
    assert lejepa_cfg.objective.extra["use_projector"] is True

    rdm_cfg = mod.resolve_config(
        load_config(TrainConfig, REPO_ROOT / "configs" / "rdmreg_vit_s.yaml")
    )
    assert rdm_cfg.masking.name == "multiview"
    assert rdm_cfg.objective.name == "rdmreg"
    assert rdm_cfg.objective.p == pytest.approx(1.0)
    assert rdm_cfg.objective.extra["use_projector"] is True

    svreg_cfg = mod.resolve_config(
        load_config(TrainConfig, REPO_ROOT / "configs" / "svreg_vit_s.yaml")
    )
    assert svreg_cfg.masking.name == "multiview"
    assert svreg_cfg.objective.name == "svreg"
    assert svreg_cfg.objective.weight == pytest.approx(1.0)
    assert svreg_cfg.objective.extra["use_projector"] is True

    dino_cfg = mod.resolve_config(
        load_config(TrainConfig, REPO_ROOT / "configs" / "dino_vit_s.yaml")
    )
    assert dino_cfg.masking.name == "multiview"
    assert dino_cfg.objective.name == "dino"
    assert dino_cfg.encoder.extra["use_cls_token"] is True
    assert dino_cfg.objective.extra["use_projector"] is True
    assert dino_cfg.objective.extra["proj_dim"] == 2048
    assert dino_cfg.objective.extra["use_bn"] is False
    assert dino_cfg.objective.extra["cosine_out"] is True
    assert dino_cfg.objective.extra["teacher_temp"] == pytest.approx(0.04)
    assert dino_cfg.objective.extra["student_temp"] == pytest.approx(0.1)
    assert dino_cfg.objective.extra["center_momentum"] == pytest.approx(0.9)
    assert dino_cfg.masking.extra["local_size"] == 96

    # Invalid combinations are rejected loudly.
    bad_ema = TrainConfig()
    bad_ema.masking.name = "multiview"
    bad_ema.objective.name = "ema"
    with pytest.raises(ValueError, match="NO EMA"):
        mod.resolve_config(bad_ema)

    bad_rdm = TrainConfig()
    bad_rdm.masking.name = "multiview"
    bad_rdm.objective.name = "rdmreg"
    bad_rdm.objective.extra["use_projector"] = False
    with pytest.raises(ValueError, match="use_projector"):
        mod.resolve_config(bad_rdm)

    bad_dino_mask = TrainConfig()
    bad_dino_mask.masking.name = "multiblock_2d"
    bad_dino_mask.objective.name = "dino"
    with pytest.raises(ValueError, match="multiview"):
        mod.resolve_config(bad_dino_mask)

    bad_dino_proj = TrainConfig()
    bad_dino_proj.masking.name = "multiview"
    bad_dino_proj.objective.name = "dino"
    bad_dino_proj.objective.extra["use_projector"] = False
    with pytest.raises(ValueError, match="use_projector"):
        mod.resolve_config(bad_dino_proj)


def test_compile_mode_auto_sets_safe_fixed_mask_lengths() -> None:
    mod = _load_recipe("pretrain_image")

    # Known-answer checks across standard and tiny grids: Mc + K * Mb <= N.
    cases = ((196, 4, 10), (256, 4, 10), (64, 4, 10), (16, 2, 2), (4, 2, 1))
    for num_patches, k, min_keep in cases:
        mc, mb = mod.default_fixed_mask_lens(num_patches, k, (0.15, 0.2), min_keep)
        assert mc >= 1 and mb >= 1
        assert mc + k * mb <= num_patches

    # Non-compiled I-JEPA leaves fixed lengths unset; compiled I-JEPA auto-fills them.
    eager_cfg = load_config(TrainConfig, REPO_ROOT / "configs" / "ijepa_vit_b.yaml")
    eager_cfg.system.compile = False
    mod.resolve_config(eager_cfg)
    assert "fixed_context_len" not in eager_cfg.masking.extra
    assert "fixed_target_len" not in eager_cfg.masking.extra

    comp_cfg = load_config(TrainConfig, REPO_ROOT / "configs" / "ijepa_vit_b.yaml")
    comp_cfg.system.compile = True
    mod.resolve_config(comp_cfg)
    mc = comp_cfg.masking.extra["fixed_context_len"]
    mb = comp_cfg.masking.extra["fixed_target_len"]
    assert mc == 69 and mb == 29 and mc + 4 * mb <= 196

    # Explicit user overrides are preserved under compile=True.
    custom_cfg = load_config(TrainConfig, REPO_ROOT / "configs" / "ijepa_vit_b.yaml")
    custom_cfg.system.compile = True
    custom_cfg.masking.extra["fixed_context_len"] = 64
    custom_cfg.masking.extra["fixed_target_len"] = 30
    mod.resolve_config(custom_cfg)
    assert custom_cfg.masking.extra["fixed_context_len"] == 64
    assert custom_cfg.masking.extra["fixed_target_len"] == 30


def test_pretrain_image_ijepa_fixed_mask_lengths_end_to_end(tmp_path: Path) -> None:
    mod = _load_recipe("pretrain_image")
    save_dir = tmp_path / "ijepa_fixed"
    args = _tiny_ijepa_args(save_dir, epochs=1)
    args.extend(
        [
            "--set",
            "masking.extra.fixed_context_len=6",
            "--set",
            "masking.extra.fixed_target_len=2",
        ]
    )
    mod.main(args)
    ckpt = torch.load(save_dir / "epoch_01.pt", map_location="cpu")
    assert ckpt["config"]["masking"]["extra"]["fixed_context_len"] == 6
    assert ckpt["config"]["masking"]["extra"]["fixed_target_len"] == 2
    rows = _read_jsonl(save_dir / "metrics.jsonl")
    train_rows = [r for r in rows if "loss" in r]
    assert train_rows and all(math.isfinite(float(r["loss"])) for r in train_rows)


def test_pretrain_image_ijepa_end_to_end_and_keep_last(tmp_path: Path) -> None:
    mod = _load_recipe("pretrain_image")
    save_dir = tmp_path / "ijepa_run"
    mod.main(_tiny_ijepa_args(save_dir, keep_last=1))

    # keep_last=1 prunes epoch_01.pt and keeps epoch_02.pt.
    assert not (save_dir / "epoch_01.pt").exists()
    ckpt_path = save_dir / "epoch_02.pt"
    assert ckpt_path.exists()
    assert (save_dir / "config.json").exists()

    ckpt = torch.load(ckpt_path, map_location="cpu")
    assert ckpt["format"] == mod.CHECKPOINT_FORMAT
    assert ckpt["epoch"] == 2 and ckpt["global_step"] > 0
    assert {"encoder", "predictor", "target", "optimizer", "config", "provenance"} <= set(ckpt)
    assert "projector" not in ckpt
    assert "dataset_fingerprint" in ckpt["provenance"]

    # Online encoder and EMA target diverge slightly after updates (EMA lags online).
    assert any(
        not torch.equal(ckpt["encoder"][k], ckpt["target"][k])
        for k in ckpt["encoder"]
        if ckpt["encoder"][k].is_floating_point()
    )

    # Final-epoch cleanjepa/v2 export loads bit-identically to the EMA target encoder.
    pretrained_dir = save_dir / "pretrained"
    assert (pretrained_dir / "config.json").exists()
    assert (pretrained_dir / "model.safetensors").exists()
    loaded = from_pretrained(pretrained_dir)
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
        assert 0.996 <= float(row["momentum"]) <= 1.0
    for row in val_rows:
        assert math.isfinite(float(row["val_loss"]))
        assert float(row["val_eff_rank"]) > 1.0
        assert math.isfinite(float(row["val_nmse"]))
        assert math.isfinite(float(row["val_r2"]))
        assert float(row["val_r2"]) == pytest.approx(1.0 - float(row["val_nmse"]), abs=1e-5)


def test_pretrain_image_imagefolder_temp_tensors(tmp_path: Path) -> None:
    # Exercise ImageFolderDataset (.pt tensors, zero Pillow dep) + directory fingerprint.
    data_root = tmp_path / "imgfolder"
    gen = torch.Generator().manual_seed(7)
    for cls_idx in range(2):
        cls_dir = data_root / "train" / f"class_{cls_idx}"
        cls_dir.mkdir(parents=True)
        for sample_idx in range(10):
            img = torch.randint(0, 256, (3, 32, 32), dtype=torch.uint8, generator=gen)
            torch.save(img, cls_dir / f"img_{sample_idx:02d}.pt")

    mod = _load_recipe("pretrain_image")
    save_dir = tmp_path / "imgfolder_run"
    args = _tiny_ijepa_args(save_dir, epochs=1)
    # Replace synthetic with imagefolder pointing to data_root.
    idx = args.index("--data.source")
    args[idx + 1] = "imagefolder"
    args.extend(["--data.path", str(data_root)])
    mod.main(args)

    ckpt = torch.load(save_dir / "epoch_01.pt", map_location="cpu")
    fp = ckpt["provenance"]["dataset_fingerprint"]
    assert fp["dir_files"] == 20 and len(fp["dir_sha256"]) == 64


@pytest.mark.parametrize(
    ("preset", "objective_name", "extra_args"),
    [
        ("lejepa_vit_s.yaml", "sigreg", {}),
        ("rdmreg_vit_s.yaml", "rdmreg", {}),
        ("visreg_vit_s.yaml", "visreg", {}),
        ("svreg_vit_s.yaml", "svreg", {}),
        ("lejepa_vit_s.yaml", "vicreg", {"objective.name": "vicreg", "objective.weight": "0.04"}),
    ],
)
def test_pretrain_image_lejepa_and_rdmreg_no_ema(
    tmp_path: Path, preset: str, objective_name: str, extra_args: dict[str, str]
) -> None:
    mod = _load_recipe("pretrain_image")
    save_dir = tmp_path / f"run_{objective_name}"
    mod.main(_tiny_multiview_args(preset, save_dir, **extra_args))

    ckpt = torch.load(save_dir / "epoch_02.pt", map_location="cpu")
    assert ckpt["format"] == mod.CHECKPOINT_FORMAT
    assert ckpt["config"]["objective"]["name"] == objective_name
    assert "encoder" in ckpt and "projector" in ckpt
    # Multi-view anti-collapse modes use NO EMA teacher and NO masked predictor.
    assert "target" not in ckpt and "predictor" not in ckpt

    # Final-epoch cleanjepa/v2 export loads bit-identically to the online encoder.
    loaded = from_pretrained(save_dir / "pretrained")
    for k, v in loaded.state_dict().items():
        assert torch.equal(v, ckpt["encoder"][k]), f"Exported weight mismatch in {k}"

    rows = _read_jsonl(save_dir / "metrics.jsonl")
    train_rows = [r for r in rows if "loss" in r]
    val_rows = [r for r in rows if "val_loss" in r]
    assert len(train_rows) >= 2 and len(val_rows) == 2
    for row in train_rows:
        assert math.isfinite(float(row["loss"]))
        assert math.isfinite(float(row["pred_loss"]))
        assert math.isfinite(float(row["reg_loss"]))
        assert "momentum" not in row
        assert float(row["eff_rank"]) > 1.0
        assert float(row["emb_std"]) > 0.0
        if objective_name == "rdmreg":
            assert 0.0 < float(row["rdm_active_frac"]) <= 1.0
        if objective_name == "vicreg":
            assert math.isfinite(float(row["vicreg_std"]))
            assert math.isfinite(float(row["vicreg_cov"]))


@pytest.mark.parametrize("mode", ["ijepa", "lejepa", "lejepa_lars"])
def test_pretrain_image_exact_resume(tmp_path: Path, mode: str) -> None:
    mod = _load_recipe("pretrain_image")
    full_dir = tmp_path / f"{mode}_full"
    resumed_dir = tmp_path / f"{mode}_resumed"

    def make_args(save_dir: Path, **extra: object) -> list[str]:
        if mode == "ijepa":
            return _tiny_ijepa_args(save_dir, **extra)
        if mode == "lejepa_lars":
            extra["optim.optimizer"] = "lars"
        return _tiny_multiview_args("lejepa_vit_s.yaml", save_dir, **extra)

    # Continuous 2-epoch run.
    mod.main(make_args(full_dir, epochs=2))

    # Resumed epoch 2 starting from epoch_01.pt of the continuous run.
    mod.main(
        make_args(resumed_dir, epochs=2, log_diagnostics=True, resume=str(full_dir / "epoch_01.pt"))
    )

    full_ckpt = torch.load(full_dir / "epoch_02.pt", map_location="cpu")
    resumed_ckpt = torch.load(resumed_dir / "epoch_02.pt", map_location="cpu")
    assert full_ckpt["global_step"] == resumed_ckpt["global_step"]

    parts = ("encoder", "predictor", "target") if mode == "ijepa" else ("encoder", "projector")
    for part in parts:
        for key in full_ckpt[part]:
            assert torch.allclose(
                full_ckpt[part][key], resumed_ckpt[part][key], atol=1e-6, rtol=0.0
            ), f"Weight mismatch in {part}.{key}"

    # Step-by-step losses for epoch 2 must match within <= 1e-6.
    full_e2 = [
        r for r in _read_jsonl(full_dir / "metrics.jsonl") if r["epoch"] == 2 and "loss" in r
    ]
    resumed_e2 = [
        r for r in _read_jsonl(resumed_dir / "metrics.jsonl") if r["epoch"] == 2 and "loss" in r
    ]
    assert len(full_e2) == len(resumed_e2) and len(full_e2) > 0
    for r_full, r_res in zip(full_e2, resumed_e2, strict=True):
        assert r_full["step"] == r_res["step"]
        assert float(r_full["loss"]) == pytest.approx(float(r_res["loss"]), abs=1e-6)
        assert float(r_full["pred_loss"]) == pytest.approx(float(r_res["pred_loss"]), abs=1e-6)


def test_pretrain_image_resume_rejects_mismatched_config(tmp_path: Path) -> None:
    mod = _load_recipe("pretrain_image")
    base_dir = tmp_path / "base"
    mod.main(_tiny_ijepa_args(base_dir, epochs=1))
    ckpt_path = base_dir / "epoch_01.pt"

    with pytest.raises(SystemExit, match="mismatch"):
        mod.main(
            _tiny_ijepa_args(
                tmp_path / "bad_lr",
                epochs=1,
                resume=str(ckpt_path),
                **{"optim.lr": "5e-4"},
            )
        )

    with pytest.raises(SystemExit, match="mismatch"):
        mod.main(
            _tiny_ijepa_args(
                tmp_path / "bad_seed",
                epochs=1,
                resume=str(ckpt_path),
                **{"system.seed": "99"},
            )
        )

    # Unknown checkpoint format is also refused loudly.
    bad_ckpt = torch.load(ckpt_path, map_location="cpu")
    bad_ckpt["format"] = "cleanjepa.unknown/v99"
    bad_path = tmp_path / "bad_fmt.pt"
    torch.save(bad_ckpt, bad_path)
    with pytest.raises(SystemExit, match="format mismatch"):
        mod.main(_tiny_ijepa_args(tmp_path / "bad_fmt_run", epochs=1, resume=str(bad_path)))


def test_pretrain_image_resume_into_wsd_cooldown_from_empty_objective_extra(tmp_path: Path) -> None:
    mod = _load_recipe("pretrain_image")
    stage1_dir = tmp_path / "stage1"
    stage2_dir = tmp_path / "stage2"

    mod.main(_tiny_ijepa_args(stage1_dir, epochs=1, **{"optim.schedule": "wsd"}))
    mod.main(
        _tiny_ijepa_args(
            stage2_dir,
            epochs=2,
            resume=str(stage1_dir / "epoch_01.pt"),
            **{"optim.schedule": "wsd"},
        )
        + ["--set", "objective.extra.wsd_cooldown=true"]
    )
    assert (stage2_dir / "epoch_02.pt").is_file()


@pytest.mark.parametrize(
    "method, independent, triton",
    [("ijepa", False, False), ("ijepa", True, False), ("lejepa", False, False),
     ("rdmreg", False, False), ("lejepa", False, True), ("rdmreg", False, True)],
)
@pytest.mark.parametrize("amp", ["none", "bf16"])
def test_bench_speed_image_pretrain_smoke(
    tmp_path: Path, method: str, independent: bool, triton: bool, amp: str
) -> None:
    out = tmp_path / f"bench_{method}_{amp}.json"
    argv = [
        "--mode",
        "image_pretrain",
        "--method",
        method,
        "--amp",
        amp,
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
        "--projector-hidden-dim",
        "64",
        "--batch-size",
        "4",
        "--num-targets",
        "2",
        "--num-global-views",
        "2",
        "--num-local-views",
        "2",
        "--num-proj",
        "32",
        "--warmup",
        "0",
        "--steps",
        "2",
        "--out",
        str(out),
    ]
    argv.extend(["--device", "cpu"])
    if triton:
        argv.append("--use-triton")
    if independent:
        argv.append("--independent-targets")
    _load_recipe("bench_speed").main(argv)
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["mode"] == "image_pretrain"
    assert result["method"] == method
    assert result["config"]["independent_targets"] is independent
    assert result["config"]["use_triton"] is triton
    assert result["regularizer_kernel"] == (None if method == "ijepa" else "torch")
    assert result["p10_ms"] <= result["median_ms"] <= result["p90_ms"]
    assert result["images_per_s"] > 0.0
    assert result["params_m"] >= 0.0
    assert "peak_memory_mb" in result and "provenance" in result


def test_pretrain_image_grad_checkpointing_parity(tmp_path: Path) -> None:
    mod = _load_recipe("pretrain_image")
    plain_dir = tmp_path / "plain"
    ckpt_dir = tmp_path / "grad_ckpt"

    mod.main(_tiny_ijepa_args(plain_dir, epochs=1))
    ckpt_args = _tiny_ijepa_args(ckpt_dir, epochs=1)
    ckpt_args.extend(["--set", "encoder.extra.grad_checkpointing=true"])
    mod.main(ckpt_args)

    plain_state = torch.load(plain_dir / "epoch_01.pt", map_location="cpu")["encoder"]
    ckpt_state = torch.load(ckpt_dir / "epoch_01.pt", map_location="cpu")["encoder"]
    assert plain_state.keys() == ckpt_state.keys()
    for key in plain_state:
        assert torch.allclose(plain_state[key], ckpt_state[key], atol=1e-5, rtol=0.0), (
            f"Activation checkpointing mismatch in {key}"
        )


def test_pretrain_image_masked_relations_shared_prefix_and_val_residuals() -> None:
    from torch.utils.data import DataLoader

    from cleanjepa import EMAEncoder, MaskedPredictor, MultiBlock2DMasker, ViTEncoder

    mod = _load_recipe("pretrain_image")
    torch.manual_seed(0)
    enc = ViTEncoder(img_size=32, patch_size=8, embed_dim=32, depth=1, heads=4, use_cls_token=False)
    pred = MaskedPredictor(
        num_tokens=16, enc_dim=32, pred_dim=16, depth=2, heads=4,
        independent_targets=True, context_reads_target=False,
    )
    ema = EMAEncoder(enc)
    masker = MultiBlock2DMasker(grid_size=4, num_targets=2, min_keep=2)
    pixels = torch.randn(4, 3, 32, 32)
    gen = torch.Generator().manual_seed(0)

    loss, pred_loss, reg_loss, cos_sim, diag_emb, extra = mod.masked_forward_loss(
        pixels=pixels,
        enc_run=enc,
        pred_run=pred,
        ema=ema,
        objective=ema,
        masker=masker,
        mask_gen=gen,
        independent_targets=True,
        device=torch.device("cpu"),
        amp_dtype=torch.float32,
        use_amp=False,
        reg_weight=0.0,
        compute_residuals=True,
    )
    assert math.isfinite(float(loss.item()))
    assert torch.equal(loss, pred_loss) and float(reg_loss.item()) == 0.0
    assert math.isfinite(float(cos_sim.item()))
    assert diag_emb.shape == (4, 32)
    assert math.isfinite(extra["nmse"]) and math.isfinite(extra["r2"])
    assert extra["r2"] == pytest.approx(1.0 - extra["nmse"], abs=1e-5)

    loss.backward()
    assert enc.patch_embed.weight.grad is not None
    assert pred.out_proj.weight.grad is not None

    # validate() reports val_nmse/val_r2 without altering CPU RNG state or train mode.
    cfg = mod.resolve_config(load_config(TrainConfig, REPO_ROOT / "configs" / "ijepa_vit_b.yaml"))
    cfg.encoder.img_size = 32
    cfg.encoder.patch_size = 8
    val_loader = DataLoader(torch.rand(8, 3, 32, 32), batch_size=4)
    rng_before = torch.get_rng_state()
    enc.train()
    pred.train()
    val_metrics = mod.validate(
        cfg=cfg,
        val_loader=val_loader,
        encoder=enc,
        predictor=pred,
        projector=None,
        ema=ema,
        objective=ema,
        masker=masker,
        device=torch.device("cpu"),
        amp_dtype=torch.float32,
        use_amp=False,
    )
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert enc.training and pred.training
    assert math.isfinite(val_metrics["val_nmse"]) and math.isfinite(val_metrics["val_r2"])
    assert val_metrics["val_r2"] == pytest.approx(1.0 - val_metrics["val_nmse"], abs=1e-5)


@pytest.mark.parametrize("gather_reg", [False, True])
def test_multiview_forward_loss_fp32_anchor_grads_and_per_view_stats(
    monkeypatch: pytest.MonkeyPatch, gather_reg: bool
) -> None:
    mod = _load_recipe("pretrain_image")
    z_fp32 = torch.tensor(
        [
            [[128.0, -128.0], [131.0, -131.0], [134.0, -134.0]],
            [[134.0, -134.0], [137.0, -137.0], [140.0, -140.0]],
        ],
        dtype=torch.float32,
    )
    z_bf16 = z_fp32.to(torch.bfloat16).requires_grad_(True)

    def fixed_views(
        images: torch.Tensor, *, generator: torch.Generator | None = None
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        return [images, images], [images]

    def var_reg(emb: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        var = emb.var(dim=0, correction=0).mean()
        return var, {"var": var.detach()}

    monkeypatch.setattr(mod, "encode_multiview", lambda *_, **__: (z_bf16.detach(), z_bf16))

    loss, pred_loss, reg_loss, cos_sim, diag_emb, extra = mod.multiview_forward_loss(
        raw_images=torch.zeros(2, 3, 4, 4),
        enc_run=torch.nn.Identity(),
        proj_run=torch.nn.Identity(),
        objective=var_reg,
        masker=fixed_views,
        mask_gen=torch.Generator().manual_seed(0),
        img_size=4,
        use_cls=True,
        device=torch.device("cpu"),
        amp_dtype=torch.bfloat16,
        use_amp=True,
        reg_weight=0.5,
        gather_reg=gather_reg,
    )

    assert all(t.dtype == torch.float32 for t in (loss, pred_loss, reg_loss, cos_sim, diag_emb))
    assert pred_loss.item() == pytest.approx(8.25, abs=1e-6)
    assert reg_loss.item() == pytest.approx(9.0, abs=1e-6)
    assert loss.item() == pytest.approx(12.75, abs=1e-6)
    assert cos_sim.item() == pytest.approx(1.0, abs=1e-6)
    assert extra["var"] == pytest.approx(9.0, abs=1e-6)
    torch.testing.assert_close(diag_emb, z_fp32[:, 0], atol=1e-6, rtol=0.0)

    loss.backward()
    assert z_bf16.grad is not None
    expected_grad = torch.tensor([
        [[-0.875, 0.875], [-0.375, 0.375], [0.5, -0.5]],
        [[-0.375, 0.375], [0.125, -0.125], [1.0, -1.0]],
    ])
    torch.testing.assert_close(z_bf16.grad.float(), expected_grad, atol=1e-6, rtol=0.0)

    bf16_mean = z_bf16.detach()[:, :2].mean(dim=1, keepdim=True).float()
    bf16_pred = (z_fp32 - bf16_mean).square().mean()
    assert bf16_pred.item() == pytest.approx(7.0, abs=1e-6)
    assert abs(pred_loss.item() - bf16_pred.item()) == pytest.approx(1.25, abs=1e-6)

    z_det = z_fp32.clone().requires_grad_(True)
    det_pred = (z_det - z_det[:, :2].mean(dim=1, keepdim=True).detach()).square().mean()
    det_reg, _ = mod.call_regularizer(var_reg, z_det)
    (det_pred + 0.5 * det_reg).backward()
    assert z_det.grad is not None
    expected_det = torch.tensor([
        [[-0.5, 0.5], [0.0, 0.0], [0.5, -0.5]],
        [[0.0, 0.0], [0.5, -0.5], [1.0, -1.0]],
    ])
    torch.testing.assert_close(z_det.grad, expected_det, atol=1e-6, rtol=0.0)
    grad_gap = (z_bf16.grad.float()[:, :2] - z_det.grad[:, :2]).abs().max().item()
    assert grad_gap == pytest.approx(0.375, abs=1e-6)

    pooled_reg, _ = mod.call_regularizer(var_reg, z_fp32.reshape(-1, 2))
    assert pooled_reg.item() == pytest.approx(15.0, abs=1e-6)
    assert abs(reg_loss.item() - pooled_reg.item()) == pytest.approx(6.0, abs=1e-6)


@pytest.mark.parametrize("use_ema", [True, False])
@pytest.mark.parametrize("crt", [False, True])
def test_masked_forward_loss_independent_matches_eager(use_ema: bool, crt: bool) -> None:
    import copy

    import torch.nn.functional as F

    from cleanjepa import EMAEncoder, MaskedPredictor, VICReg, ViTEncoder

    mod = _load_recipe("pretrain_image")
    torch.manual_seed(0)
    pixels = torch.randn(2, 3, 16, 16)
    ctx_idx = torch.tensor([[0, 1, 2], [3, 4, 5]])
    tgt_blocks = [torch.tensor([[6, 7], [8, 9]]), torch.tensor([[10, 11], [12, 13]])]

    def fixed_masker(batch_size: int, **kw: object) -> tuple[torch.Tensor, list[torch.Tensor]]:
        assert batch_size == 2 and kw["return_blocks"] is True
        return ctx_idx, tgt_blocks

    enc = ViTEncoder(img_size=16, patch_size=4, embed_dim=8, depth=1, heads=2, use_cls_token=False)
    pred = MaskedPredictor(
        16, 8, pred_dim=8, depth=2, heads=2, independent_targets=True, context_reads_target=crt
    )
    ema = EMAEncoder(enc) if use_ema else None
    if ema is not None:
        with torch.no_grad():
            ema.target.patch_embed.weight.mul_(0.5)
    enc_ref, pred_ref, ema_ref = copy.deepcopy(enc), copy.deepcopy(pred), copy.deepcopy(ema)
    objective: torch.nn.Module = ema if ema is not None else VICReg()
    reg_weight = 0.0 if use_ema else 0.25

    loss, pred_loss, reg_loss, _, _, _ = mod.masked_forward_loss(
        pixels, enc, pred, ema, objective, fixed_masker, torch.Generator().manual_seed(0),
        independent_targets=True, device=torch.device("cpu"), amp_dtype=torch.float32,
        use_amp=False, reg_weight=reg_weight,
    )
    loss.backward()

    h_ref = (ema_ref if ema_ref is not None else enc_ref)(pixels, return_tokens="patches")
    hn = F.layer_norm(h_ref.float(), (8,))
    tgt_ref = torch.stack([hn.gather(1, b.unsqueeze(-1).expand(-1, -1, 8)) for b in tgt_blocks], 1)
    ctx_ref = enc_ref(pixels, mask_indices=ctx_idx, return_tokens="patches")
    preds_ref = [
        pred_ref(ctx_ref, ctx_idx, b, independent_targets=False, context_reads_target=crt)
        for b in tgt_blocks
    ]
    pred_loss_ref = F.smooth_l1_loss(torch.stack(preds_ref, dim=1).float(), tgt_ref)
    reg_loss_ref = torch.zeros(()) if use_ema else objective(h_ref.mean(dim=1))[0]
    loss_ref = pred_loss_ref + reg_weight * reg_loss_ref
    loss_ref.backward()

    for got, ref in ((loss, loss_ref), (pred_loss, pred_loss_ref), (reg_loss, reg_loss_ref)):
        assert torch.allclose(got, ref, atol=1e-5, rtol=1e-4)
    assert enc.pos_embed.grad is not None and pred.out_proj.weight.grad is not None
    if use_ema:
        assert ema is not None and all(p.grad is None for p in ema.target.parameters())
        assert enc.pos_embed.grad[:, 6:14].abs().max().item() == 0.0
    else:
        assert enc.pos_embed.grad[:, 6:14].abs().max().item() > 0.0
    for m_a, m_b in ((enc, enc_ref), (pred, pred_ref)):
        for (k, p), (_, p_r) in zip(m_a.named_parameters(), m_b.named_parameters(), strict=True):
            assert (p.grad is None) == (p_r.grad is None), k
            if p.grad is not None and p_r.grad is not None:
                assert torch.allclose(p.grad, p_r.grad, atol=1e-5, rtol=1e-4), k


def _tiny_dino_args(save_dir: Path, **extra_overrides: object) -> list[str]:
    args = [
        "--config",
        str(REPO_ROOT / "configs" / "dino_vit_s.yaml"),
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
        "--set",
        "objective.extra.proj_dim=32",
        "--set",
        "objective.extra.proj_hidden_dim=64",
        "--masking.num_global_views",
        "2",
        "--masking.num_local_views",
        "2",
        "--set",
        "masking.extra.local_size=16",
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
    return args


def test_dino_loss_known_answer_gradients_and_center_update() -> None:
    from cleanjepa.regularizers import DINOLoss, build_objective, list_objectives

    assert "dino" in list_objectives()
    built = build_objective(
        {
            "objective": "dino",
            "out_dim": 2,
            "teacher_temp": 0.5,
            "student_temp": 1.0,
            "center_momentum": 0.9,
        }
    )
    assert isinstance(built, DINOLoss)

    # Hand-computed 2 global + 1 local views (V_g=2, V_s=3, B=1, D=2).
    teacher_out = torch.tensor([[[0.5, 0.0], [0.0, 0.5]]], dtype=torch.float32, requires_grad=True)
    student_out = torch.tensor(
        [[[2.0, -2.0], [0.0, 0.0], [1.0, 0.0]]], dtype=torch.float32, requires_grad=True
    )
    loss, stats = built(student_out, teacher_out, update_center=True)

    p0 = math.e / (math.e + 1.0)
    p1 = 1.0 / (math.e + 1.0)
    ce_01 = math.log(2.0)
    ce_02 = math.log(math.e + 1.0) - p0
    ce_10 = math.log(math.exp(2.0) + math.exp(-2.0)) - (2.0 * p1 - 2.0 * p0)
    ce_12 = math.log(math.e + 1.0) - p1
    expected_loss = (ce_01 + ce_02 + ce_10 + ce_12) / 4.0
    assert loss.dtype == torch.float32
    assert loss.item() == pytest.approx(expected_loss, abs=1e-6)

    # Control: including same-view diagonal pairs (0, 0) and (1, 1) yields a distinct loss.
    ce_00 = math.log(math.exp(2.0) + math.exp(-2.0)) - (2.0 * p0 - 2.0 * p1)
    ce_11 = math.log(2.0)
    all_pairs_loss = (ce_00 + ce_01 + ce_02 + ce_10 + ce_11 + ce_12) / 6.0
    assert abs(loss.item() - all_pairs_loss) > 0.1

    # Stop-gradient on teacher_out; exact gradient on student_out[:, 1] (only pairs with g=0).
    loss.backward()
    assert teacher_out.grad is None
    assert student_out.grad is not None
    assert student_out.grad.abs().sum().item() > 0.0
    expected_grad_s1 = torch.tensor([(0.5 - p0) / 4.0, (0.5 - p1) / 4.0], dtype=torch.float32)
    torch.testing.assert_close(student_out.grad[0, 1], expected_grad_s1, atol=1e-6, rtol=0.0)

    # Exact EMA center update and lightweight detached 0-D tensor stats (zero hot-path .item()).
    expected_center = torch.tensor([[0.025, 0.025]], dtype=torch.float32)
    torch.testing.assert_close(built.center, expected_center, atol=1e-6, rtol=0.0)
    expected_entropy = -(p0 * math.log(p0) + p1 * math.log(p1))
    for key in ("teacher_entropy", "center_norm"):
        assert isinstance(stats[key], torch.Tensor)
        assert stats[key].ndim == 0
        assert stats[key].dtype == torch.float32
        assert not stats[key].requires_grad
    assert stats["teacher_entropy"].item() == pytest.approx(expected_entropy, abs=1e-6)
    assert stats["center_norm"].item() == pytest.approx(math.hypot(0.025, 0.025), abs=1e-6)

    # Explicit stat_axes=(0, 1) and (1, 0) produce identical center updates.
    built_axes_a = DINOLoss(2, teacher_temp=0.5, student_temp=1.0, center_momentum=0.9)
    built_axes_b = DINOLoss(2, teacher_temp=0.5, student_temp=1.0, center_momentum=0.9)
    built_axes_a(student_out.detach(), teacher_out.detach(), update_center=True, stat_axes=(0, 1))
    built_axes_b(student_out.detach(), teacher_out.detach(), update_center=True, stat_axes=(1, 0))
    torch.testing.assert_close(built_axes_a.center, expected_center, atol=1e-6, rtol=0.0)
    torch.testing.assert_close(built_axes_b.center, expected_center, atol=1e-6, rtol=0.0)

    # update_center=False and eval() mode both leave center untouched.
    center_before = built.center.clone()
    built(student_out.detach(), teacher_out.detach(), update_center=False)
    assert torch.equal(built.center, center_before)
    built.eval()
    built(student_out.detach(), teacher_out.detach(), update_center=True)
    assert torch.equal(built.center, center_before)
    built.train()

    # FP32 computation under CPU bfloat16 autocast.
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        bf16_loss, _ = built(
            student_out.detach().to(torch.bfloat16),
            teacher_out.detach().to(torch.bfloat16),
            update_center=False,
        )
    assert bf16_loss.dtype == torch.float32
    assert built.center.dtype == torch.float32

    # Boundary validation rejects bad hyperparameters, shapes, and stat_axes.
    with pytest.raises(ValueError, match="out_dim"):
        DINOLoss(0)
    with pytest.raises(ValueError, match="teacher_temp"):
        DINOLoss(4, teacher_temp=0.0)
    with pytest.raises(ValueError, match="student_temp"):
        DINOLoss(4, student_temp=-0.1)
    with pytest.raises(ValueError, match="center_momentum"):
        DINOLoss(4, center_momentum=1.0)
    with pytest.raises(ValueError, match="V_s"):
        built(torch.zeros(1, 1, 2), torch.zeros(1, 1, 2))
    with pytest.raises(ValueError, match="feature dim"):
        built(torch.zeros(1, 3, 4), torch.zeros(1, 2, 4))
    for bad_axes in ((), (0,), (2,), (0, 2), (0, 0)):
        with pytest.raises(ValueError, match="stat_axes"):
            built(student_out.detach(), teacher_out.detach(), stat_axes=bad_axes)


def test_mlp_projector_bn_free_cosine_head() -> None:
    import torch.nn.functional as F

    from cleanjepa import MLPProjector

    torch.manual_seed(0)
    default_proj = MLPProjector(16, 8, hidden_dim=32)
    assert set(default_proj.state_dict()) == {
        "net.0.weight",
        "net.0.bias",
        "net.1.weight",
        "net.1.bias",
        "net.1.running_mean",
        "net.1.running_var",
        "net.1.num_batches_tracked",
        "net.3.weight",
        "net.3.bias",
    }

    proj = MLPProjector(16, 8, hidden_dim=32, use_bn=False, cosine_out=True)
    assert not any(isinstance(m, torch.nn.BatchNorm1d) for m in proj.modules())
    assert set(proj.state_dict()) == {"net.0.weight", "net.0.bias", "net.2.weight"}

    # Outputs lie strictly in [-1, 1] and match manual L2-normalized linear projection.
    x_2d = torch.randn(6, 16) * 50.0
    y_2d = proj(x_2d)
    assert y_2d.shape == (6, 8)
    assert y_2d.min().item() >= -1.0 - 1e-6 and y_2d.max().item() <= 1.0 + 1e-6

    x_3d = torch.randn(2, 3, 16) * 25.0
    y_3d = proj(x_3d)
    assert y_3d.shape == (2, 3, 8)
    assert y_3d.min().item() >= -1.0 - 1e-6 and y_3d.max().item() <= 1.0 + 1e-6

    with torch.no_grad():
        h_manual = proj.net[1](proj.net[0](x_2d))
        expected = F.linear(
            F.normalize(h_manual, dim=-1),
            F.normalize(proj.net[2].weight, dim=-1),
        )
    torch.testing.assert_close(y_2d, expected, atol=1e-6, rtol=0.0)

    # Hidden-feature scale invariance: arbitrary positive scaling of h leaves logits identical.
    for scale in (0.01, 100.0):
        hook = proj.net[1].register_forward_hook(lambda _m, _inp, out, s=scale: out * s)
        try:
            scaled_y = proj(x_2d)
        finally:
            hook.remove()
        torch.testing.assert_close(scaled_y, y_2d, atol=1e-6, rtol=0.0)

    # Weight-scale invariance vs unbounded control on default projector.
    with torch.no_grad():
        proj.net[2].weight.mul_(50.0)
        default_proj.net[3].weight.mul_(50.0)
    y_after_w_scale = proj(x_2d)
    torch.testing.assert_close(y_after_w_scale, y_2d, atol=1e-6, rtol=0.0)
    assert default_proj(x_2d).abs().max().item() > 1.0

    # Non-zero gradients flow to input and every projector parameter.
    x_grad = torch.randn(6, 16, requires_grad=True)
    loss = (proj(x_grad) - torch.randn(6, 8)).square().mean()
    loss.backward()
    assert x_grad.grad is not None and x_grad.grad.abs().sum().item() > 0.0
    for name, param in proj.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert param.grad.abs().sum().item() > 0.0, f"Zero gradient for {name}"


@pytest.mark.parametrize("local_size", [16, 8])
@pytest.mark.parametrize(
    "device_name",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires CUDA"
    ))],
)
def test_dino_forward_loss_step_equivalence(local_size: int, device_name: str) -> None:
    from compare_dino import reference_dino

    from cleanjepa import (
        EMAEncoder,
        MLPProjector,
        MultiViewGenerator,
        ViTEncoder,
        check_step_equivalence,
    )
    from cleanjepa.regularizers import DINOLoss

    mod = _load_recipe("pretrain_image")
    device = torch.device(device_name)
    torch.manual_seed(0)
    enc = ViTEncoder(img_size=16, patch_size=4, embed_dim=16, depth=1, heads=2, use_cls_token=True).to(device)
    proj = MLPProjector(16, 12, hidden_dim=32, use_bn=False, cosine_out=True).to(device)
    ema = EMAEncoder(enc)
    ema_proj = EMAEncoder(proj)
    with torch.no_grad():
        for p in ema.target.parameters():
            p.mul_(0.7)
        for p in ema_proj.target.parameters():
            p.mul_(0.7)

    dino_loss = DINOLoss(out_dim=12, teacher_temp=0.04, student_temp=0.1, center_momentum=0.9).to(device)
    center_init = torch.linspace(-0.2, 0.2, 12, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        dino_loss.center.copy_(center_init)

    masker = MultiViewGenerator(
        global_size=16, local_size=local_size, num_global_views=2, num_local_views=2
    )
    raw_images = torch.rand(4, 3, 16, 16, device=device)
    enc.train()
    proj.train()
    dino_loss.train()

    logits = []
    proj.register_forward_hook(lambda _m, _args, out: logits.append(out.detach()))
    ema_proj.register_forward_hook(lambda _m, _args, out: logits.append(out.detach()))
    stats = {}

    def run(forward):
        dino_loss.center.copy_(center_init)
        logits.clear()
        loss, _, _, _, diag, extra = forward(
            raw_images, enc, proj, ema, ema_proj, dino_loss, masker,
            torch.Generator().manual_seed(123), 16, True, device,
            torch.float32, False,
        )
        stats.clear()
        stats.update(extra)
        output = torch.cat([t.flatten() for t in (*logits, diag, dino_loss.center)])
        return output, loss

    params = [*enc.parameters(), *proj.parameters()]
    check = check_step_equivalence(
        lambda: run(reference_dino), lambda: run(mod.dino_forward_loss),
        params, atol=1e-5, rtol=1e-4,
    )
    assert check.passed, (
        f"DINO step mismatch: out={check.max_output_delta}, "
        f"loss={check.max_loss_delta}, grad={check.max_grad_delta}"
    )
    assert set(stats) == {"teacher_entropy", "center_norm"}
    for stat in stats.values():
        assert isinstance(stat, torch.Tensor) and stat.ndim == 0 and not stat.requires_grad

    # Teacher EMA targets never receive gradients, and center updates match EMA of global views.
    assert all(p.grad is None for p in (*ema.target.parameters(), *ema_proj.target.parameters()))
    expected_center = (
        0.9 * center_init + 0.1 * logits[1].mean(dim=0, keepdim=True)
    )
    torch.testing.assert_close(dino_loss.center, expected_center, atol=1e-6, rtol=0.0)


def test_pretrain_image_dino_end_to_end_and_exact_resume(tmp_path: Path) -> None:
    mod = _load_recipe("pretrain_image")
    full_dir = tmp_path / "dino_full"
    resumed_dir = tmp_path / "dino_resumed"

    # Continuous 2-epoch run.
    mod.main(_tiny_dino_args(full_dir, epochs=2))

    # Resumed epoch 2 starting from epoch_01.pt of the continuous run.
    mod.main(_tiny_dino_args(resumed_dir, epochs=2, resume=str(full_dir / "epoch_01.pt")))

    full_ckpt = torch.load(full_dir / "epoch_02.pt", map_location="cpu")
    resumed_ckpt = torch.load(resumed_dir / "epoch_02.pt", map_location="cpu")
    assert full_ckpt["format"] == mod.CHECKPOINT_FORMAT
    assert full_ckpt["config"]["objective"]["name"] == "dino"
    assert full_ckpt["config"]["objective"]["extra"]["use_bn"] is False
    assert full_ckpt["config"]["objective"]["extra"]["cosine_out"] is True
    assert not any("running_mean" in k for k in full_ckpt["projector"])
    assert "net.2.bias" not in full_ckpt["projector"]
    assert full_ckpt["config"]["masking"]["extra"]["local_size"] == 16
    assert full_ckpt["global_step"] == resumed_ckpt["global_step"]
    assert {
        "encoder",
        "projector",
        "target",
        "target_projector",
        "objective",
        "optimizer",
        "config",
        "provenance",
    } <= set(full_ckpt)
    assert "predictor" not in full_ckpt

    # Online and EMA target weights diverge after training updates, and center is populated.
    assert any(
        not torch.equal(full_ckpt["encoder"][k], full_ckpt["target"][k])
        for k in full_ckpt["encoder"]
        if full_ckpt["encoder"][k].is_floating_point()
    )
    assert any(
        not torch.equal(full_ckpt["projector"][k], full_ckpt["target_projector"][k])
        for k in full_ckpt["projector"]
        if full_ckpt["projector"][k].is_floating_point()
    )
    assert full_ckpt["objective"]["center"].shape == (1, 32)
    assert full_ckpt["objective"]["center"].abs().sum().item() > 0.0

    # Final-epoch cleanjepa/v2 export loads bit-identically to the EMA teacher encoder.
    loaded = from_pretrained(full_dir / "pretrained")
    for k, v in loaded.state_dict().items():
        assert torch.equal(v, full_ckpt["target"][k]), f"Exported weight mismatch in {k}"

    # Exact epoch-boundary resume: weights, EMA targets, and DINOLoss.center all match.
    for part in ("encoder", "projector", "target", "target_projector", "objective"):
        assert full_ckpt[part].keys() == resumed_ckpt[part].keys()
        for key in full_ckpt[part]:
            assert torch.allclose(
                full_ckpt[part][key], resumed_ckpt[part][key], atol=1e-6, rtol=0.0
            ), f"Weight/state mismatch in {part}.{key}"

    rows = _read_jsonl(full_dir / "metrics.jsonl")
    train_rows = [r for r in rows if "loss" in r]
    val_rows = [r for r in rows if "val_loss" in r]
    assert len(train_rows) >= 2 and len(val_rows) == 2
    for row in train_rows:
        assert math.isfinite(float(row["loss"]))
        assert math.isfinite(float(row["teacher_entropy"]))
        assert math.isfinite(float(row["center_norm"]))
        assert 0.996 <= float(row["momentum"]) <= 1.0
        assert float(row["eff_rank"]) > 1.0
        assert float(row["emb_std"]) > 0.0
    for row in val_rows:
        assert math.isfinite(float(row["val_loss"]))
        assert float(row["val_eff_rank"]) > 1.0

    full_e2 = [r for r in train_rows if r["epoch"] == 2]
    resumed_e2 = [
        r for r in _read_jsonl(resumed_dir / "metrics.jsonl") if r["epoch"] == 2 and "loss" in r
    ]
    assert len(full_e2) == len(resumed_e2) and len(full_e2) > 0
    for r_full, r_res in zip(full_e2, resumed_e2, strict=True):
        assert r_full["step"] == r_res["step"]
        assert float(r_full["loss"]) == pytest.approx(float(r_res["loss"]), abs=1e-6)
        assert float(r_full["teacher_entropy"]) == pytest.approx(
            float(r_res["teacher_entropy"]), abs=1e-6
        )
        assert float(r_full["center_norm"]) == pytest.approx(
            float(r_res["center_norm"]), abs=1e-6
        )


@pytest.mark.parametrize("use_cls", [True, False])
def test_encode_multiview_multires_step_equivalence_and_fallbacks(use_cls: bool) -> None:
    from cleanjepa import (
        MLPProjector,
        ViTEncoder,
        check_step_equivalence,
        gpu_normalize_pixels,
    )

    mod = _load_recipe("pretrain_image")
    torch.manual_seed(0)
    enc = ViTEncoder(
        img_size=32, patch_size=8, embed_dim=16, depth=2, heads=2, use_cls_token=use_cls
    )
    proj = MLPProjector(16, 12, hidden_dim=32)
    enc.train()
    proj.train()
    proj_init_buffers = {name: buf.clone() for name, buf in proj.named_buffers()}

    gen = torch.Generator().manual_seed(42)
    bsz = 3
    global_views = [torch.rand(bsz, 3, 32, 32, generator=gen) for _ in range(2)]
    local_views = [torch.rand(bsz, 3, 16, 16, generator=gen) for _ in range(4)]
    num_views = len(global_views) + len(local_views)
    target = torch.randn(bsz, num_views, 12, generator=gen)

    def _restore_buffers() -> None:
        with torch.no_grad():
            for name, buf in proj.named_buffers():
                buf.copy_(proj_init_buffers[name])

    def _encode_single(view: torch.Tensor) -> torch.Tensor:
        px = gpu_normalize_pixels(view)
        if use_cls:
            return enc(px, return_tokens="cls")
        return enc(px, return_tokens="patches").mean(dim=1)

    def ref_step() -> tuple[torch.Tensor, torch.Tensor]:
        _restore_buffers()
        seq_feats = [_encode_single(v) for v in (*global_views, *local_views)]
        feats = torch.cat(seq_feats, dim=0)  # (V * B, D_enc)
        z = proj(feats)  # (V * B, D_proj)
        feats_views = feats.reshape(num_views, bsz, -1).transpose(0, 1)
        z_views = z.reshape(num_views, bsz, -1).transpose(0, 1)
        loss = (z_views.float() - target).square().mean()
        return torch.cat([feats_views, z_views], dim=-1), loss

    def opt_step() -> tuple[torch.Tensor, torch.Tensor]:
        _restore_buffers()
        feats_views, z_views = mod.encode_multiview(
            enc, proj, global_views, local_views, img_size=32, use_cls=use_cls
        )
        loss = (z_views.float() - target).square().mean()
        return torch.cat([feats_views, z_views], dim=-1), loss

    params = [*enc.parameters(), *proj.parameters()]
    check = check_step_equivalence(ref_step, opt_step, params, atol=1e-5, rtol=1e-4)
    assert check.passed, (
        f"encode_multiview mismatch: out={check.max_output_delta}, "
        f"loss={check.max_loss_delta}, grad={check.max_grad_delta}"
    )

    # Confirm one batched encoder call per distinct resolution (2x32 and 4x16, no upsampling).
    seen_shapes: list[tuple[int, ...]] = []
    hook = enc.register_forward_hook(lambda _m, inp, _out: seen_shapes.append(tuple(inp[0].shape)))
    try:
        with torch.no_grad():
            mod.encode_multiview(enc, proj, global_views, local_views, img_size=32, use_cls=use_cls)
    finally:
        hook.remove()
    assert seen_shapes == [(2 * bsz, 3, 32, 32), (4 * bsz, 3, 16, 16)]

    # Interleaved view resolutions preserve exact original view ordering.
    enc.eval()
    proj.eval()
    interleaved_g = [global_views[0], local_views[0]]
    interleaved_l = [torch.rand(bsz, 3, 24, 16, generator=gen), global_views[1]]
    with torch.no_grad():
        got_f, got_z = mod.encode_multiview(
            enc, proj, interleaved_g, interleaved_l, img_size=32, use_cls=use_cls
        )
        ref_f = torch.stack([_encode_single(v) for v in (*interleaved_g, *interleaved_l)], dim=1)
        ref_z = proj(ref_f.transpose(0, 1).reshape(-1, 16)).reshape(4, bsz, 12).transpose(0, 1)
        torch.testing.assert_close(got_f, ref_f, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(got_z, ref_z, atol=1e-5, rtol=1e-4)

    # Non-ViT encoder falls back cleanly to single-batch resize to img_size.
    class _FixedSizeEncoder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[tuple[int, ...]] = []

        def forward(self, pixels: torch.Tensor, return_tokens: str = "cls") -> torch.Tensor:
            assert pixels.shape[-2:] == (32, 32)
            self.calls.append(tuple(pixels.shape))
            pooled = pixels.mean(dim=(-2, -1))
            if return_tokens == "cls":
                return pooled
            return pooled.unsqueeze(1)

    fixed_enc = _FixedSizeEncoder()
    with torch.no_grad():
        fb_f, fb_z = mod.encode_multiview(
            fixed_enc, torch.nn.Identity(), global_views, local_views, img_size=32, use_cls=use_cls
        )
    assert fixed_enc.calls == [(num_views * bsz, 3, 32, 32)]
    assert fb_f.shape == (bsz, num_views, 3)
    assert torch.equal(fb_f, fb_z)


@pytest.mark.parametrize("method", ["dino", "lejepa"])
def test_pretrain_image_multires_dino_and_lejepa_end_to_end(tmp_path: Path, method: str) -> None:
    mod = _load_recipe("pretrain_image")
    save_dir = tmp_path / f"multires_{method}"
    if method == "dino":
        args = _tiny_dino_args(save_dir, epochs=1)
    else:
        args = _tiny_multiview_args("lejepa_vit_s.yaml", save_dir, epochs=1) + [
            "--set",
            "masking.extra.local_size=16",
        ]

    mod.main(args)
    ckpt = torch.load(save_dir / "epoch_01.pt", map_location="cpu")
    assert ckpt["config"]["encoder"]["img_size"] == 32
    assert ckpt["config"]["masking"]["extra"]["local_size"] == 16
    assert ("target" in ckpt) == (method == "dino")

    rows = _read_jsonl(save_dir / "metrics.jsonl")
    train_rows = [r for r in rows if "loss" in r]
    val_rows = [r for r in rows if "val_loss" in r]
    assert train_rows and val_rows
    for row in train_rows:
        assert math.isfinite(float(row["loss"]))
        assert float(row["eff_rank"]) > 1.0
        assert float(row["emb_std"]) > 0.0
    for row in val_rows:
        assert math.isfinite(float(row["val_loss"]))
        assert float(row["val_eff_rank"]) > 1.0


def test_pretrain_image_diagnostics(tmp_path: Path) -> None:
    mod = _load_recipe("pretrain_image")
    _check_training_diagnostics(mod.main, _tiny_ijepa_args, tmp_path)


def test_dino_paired_comparison(tmp_path: Path) -> None:
    from compare_dino import main

    data = tmp_path / "images"
    output = tmp_path / "pair"
    gen = torch.Generator().manual_seed(19)
    for split in ("train", "val"):
        for label in ("a", "b"):
            folder = data / split / label
            folder.mkdir(parents=True)
            for i in range(4):
                image = torch.randint(256, (3, 32, 32), dtype=torch.uint8, generator=gen)
                torch.save(image, folder / f"{i}.pt")

    args = _tiny_dino_args(output, **{"data.source": "imagefolder", "data.path": data})
    (data / "val/b").rename(data / "val/c")
    with pytest.raises(ValueError, match="class mappings"):
        main(args)
    (data / "val/c").rename(data / "val/b")
    main(args)
    checkpoints = []
    for arm in ("reference", "v2"):
        result = json.loads((output / arm / "result.json").read_text())
        assert result["schema"] == "cleanjepa.result/v1"
        assert result["kind"] == f"dino_{arm}"
        assert result["data"]["train"] == result["data"]["val"] == 8
        assert result["data"]["fingerprint"]["dir_files"] == 16
        metrics = result["metrics"]
        assert 0 <= metrics["probe_top1"] <= 100
        assert metrics["img_per_s"] > 0 and metrics["ms_per_step"] > 0
        assert "peak_allocated_mib" not in metrics
        for key in ("eff_rank", "emb_std", "isotropy", "loss"):
            assert math.isfinite(metrics[key])
        checkpoints.append(torch.load(output / arm / "epoch_02.pt", map_location="cpu"))
    for key in ("encoder", "projector", "target", "target_projector", "objective", "optimizer"):
        torch.testing.assert_close(checkpoints[0][key], checkpoints[1][key], atol=1e-5, rtol=1e-4)
