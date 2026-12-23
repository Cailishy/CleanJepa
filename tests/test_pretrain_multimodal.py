"""End-to-end and known-answer CPU tests for `pretrain_multimodal.py` and `vljepa_base.yaml`."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
from helpers import _load_recipe

from cleanjepa import (
    MultimodalJEPA,
    SIGReg,
    TextTransformerEncoder,
    VideoViTEncoder,
    ViTEncoder,
    from_pretrained,
)
from cleanjepa.configs import TrainConfig, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _tiny_vljepa_args(
    save_dir: Path,
    *extra_tokens: str,
    **extra_overrides: object,
) -> list[str]:
    args = [
        "--config",
        str(REPO_ROOT / "configs" / "vljepa_base.yaml"),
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
        "32",
        "--predictor.depth",
        "1",
        "--predictor.heads",
        "4",
        "--predictor.mlp_dim",
        "64",
        "--set",
        "predictor.extra.latent_dim=32",
        "--set",
        "predictor.extra.text_embed_dim=32",
        "--set",
        "predictor.extra.text_depth=1",
        "--set",
        "predictor.extra.text_heads=4",
        "--set",
        "predictor.extra.text_vocab_size=256",
        "--set",
        "predictor.extra.text_max_seq_len=16",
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
    args.extend(extra_tokens)
    return args


def test_cross_modal_alignment_loss_known_answers() -> None:
    mod = _load_recipe("pretrain_multimodal")
    eye = torch.eye(4)

    # Four orthogonal pairs: every diagonal logit is 1/temperature and every off-diagonal is 0.
    expected = -math.log(math.e / (math.e + 3))
    loss = mod.cross_modal_alignment_loss(eye, eye, temperature=1.0)
    assert loss.item() == pytest.approx(expected)
    # A one-step row permutation puts every true pair against a zero logit and one wrong pair
    # against e; the symmetric loss is log(e + 3).
    rolled = eye[[1, 2, 3, 0]]
    assert mod.cross_modal_alignment_loss(eye, rolled, 1.0).item() == pytest.approx(
        math.log(math.e + 3)
    )
    assert mod.cross_modal_alignment_loss(eye, eye, 1.0) == loss
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        amp_loss = mod.cross_modal_alignment_loss(eye.to(torch.bfloat16), eye.to(torch.bfloat16), 1.0)
    assert amp_loss.dtype == torch.float32
    assert amp_loss.item() == pytest.approx(expected)
    with pytest.raises(ValueError, match="same batch size"):
        mod.cross_modal_alignment_loss(eye, eye[:3], 1.0)
    with pytest.raises(ValueError, match="temperature"):
        mod.cross_modal_alignment_loss(eye, eye, 0.0)


def test_multimodal_forward_loss_alignment_term_and_gradients() -> None:
    mod = _load_recipe("pretrain_multimodal")
    torch.manual_seed(0)
    model = MultimodalJEPA(
        ViTEncoder(img_size=16, patch_size=8, embed_dim=16, depth=1, heads=4),
        TextTransformerEncoder(vocab_size=64, max_seq_len=8, embed_dim=16, depth=1, heads=4),
        latent_dim=16,
        pred_dim=16,
        pred_depth=1,
        pred_heads=4,
        projector_hidden=32,
    )
    pixels = torch.randn(4, 3, 16, 16)
    input_ids = torch.randint(1, 64, (4, 8))
    attention_mask = torch.ones_like(input_ids)
    common = {
        "pixels": pixels,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "model_run": model,
        "ema": None,
        "objective": SIGReg(num_proj=8),
        "bidirectional": True,
        "device": torch.device("cpu"),
        "amp_dtype": torch.bfloat16,
        "use_amp": False,
        "reg_weight": 0.09,
    }
    loss0, _, _, _, _, _, _, _, stats0 = mod.multimodal_forward_loss(align_weight=0.0, **common)
    assert "align_loss" not in stats0
    model.zero_grad(set_to_none=True)
    loss1, _, _, _, _, _, _, _, stats1 = mod.multimodal_forward_loss(align_weight=0.5, **common)
    assert "align_loss" in stats1 and float(stats1["align_loss"]) > 0
    assert loss1.item() > loss0.item()
    loss1.backward()
    for encoder in (model.vision_encoder, model.text_encoder):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in encoder.parameters())


def test_retrieval_r1_known_answers() -> None:
    mod = _load_recipe("pretrain_multimodal")

    # Orthogonal identity pairs: exact 100.0% recall in both directions.
    eye = torch.eye(6)
    assert mod.compute_retrieval_r1(eye, eye) == (100.0, 100.0)

    # Shifted / anti-aligned pairs: 0.0% recall in both directions.
    shifted = torch.roll(eye, shifts=1, dims=0)
    assert mod.compute_retrieval_r1(eye, shifted) == (0.0, 0.0)

    # Collapsed constant embeddings must score 0.0% under conservative tie-breaking.
    collapsed = torch.ones(6, 4)
    assert mod.compute_retrieval_r1(collapsed, collapsed) == (0.0, 0.0)

    # Half matched, half swapped: exact 50.0% in both directions.
    perm = torch.tensor([0, 1, 2, 4, 3, 5])
    r_i2t, r_t2i = mod.compute_retrieval_r1(eye, eye[perm])
    assert r_i2t == pytest.approx(4 / 6 * 100.0)
    assert r_t2i == pytest.approx(4 / 6 * 100.0)


def test_vljepa_preset_loads_and_validates() -> None:
    mod = _load_recipe("pretrain_multimodal")
    cfg = mod.resolve_config(
        load_config(TrainConfig, REPO_ROOT / "configs" / "vljepa_base.yaml")
    )
    assert cfg.encoder.name == "vit"
    assert cfg.objective.name == "sigreg"
    assert cfg.optim.optimizer == "muon"
    assert cfg.optim.schedule == "wsd"
    assert cfg.predictor.extra["latent_dim"] == 256
    assert cfg.predictor.extra["text_vocab_size"] == 8192
    assert cfg.predictor.extra["bidirectional"] is True
    assert cfg.encoder.extra["grad_checkpointing"] is False
    assert cfg.objective.extra["align_weight"] == 0.0
    assert cfg.objective.extra["align_temp"] == 0.07
    assert cfg.objective.extra["align_learnable_temp"] is False

    bad_obj = TrainConfig()
    bad_obj.objective.name = "dsreg"
    with pytest.raises(ValueError, match="Unsupported multimodal objective"):
        mod.resolve_config(bad_obj)


def test_pretrain_multimodal_sigreg_muon_wsd_and_keep_last(tmp_path: Path) -> None:
    mod = _load_recipe("pretrain_multimodal")
    save_dir = tmp_path / "vljepa_sigreg"
    mod.main(_tiny_vljepa_args(save_dir, keep_last=1))

    assert not (save_dir / "epoch_01.pt").exists()
    ckpt = torch.load(save_dir / "epoch_02.pt", map_location="cpu")
    assert ckpt["format"] == mod.CHECKPOINT_FORMAT
    assert ckpt["config"]["optim"]["optimizer"] == "muon"
    assert ckpt["config"]["optim"]["schedule"] == "wsd"
    assert {"model", "optimizer", "config", "tokenizer", "provenance"} <= set(ckpt)
    assert "target" not in ckpt
    assert ckpt["tokenizer"]["type"] == "simple_hash"
    assert ckpt["tokenizer"]["vocab_size"] == 256

    # Final-epoch cleanjepa/v2 export saves the vision encoder bit-identically.
    loaded = from_pretrained(save_dir / "pretrained")
    for k, v in loaded.state_dict().items():
        assert torch.equal(v, ckpt["model"][f"vision_encoder.{k}"]), (
            f"Exported vision weight mismatch in {k}"
        )

    rows = _read_jsonl(save_dir / "metrics.jsonl")
    train_rows = [r for r in rows if "loss" in r]
    val_rows = [r for r in rows if "val_loss" in r]
    assert len(train_rows) >= 2 and len(val_rows) == 2
    assert "align_loss" not in train_rows[0]
    for row in train_rows:
        assert math.isfinite(float(row["loss"]))
        assert math.isfinite(float(row["pred_loss"]))
        assert math.isfinite(float(row["reg_loss"]))
        assert float(row["eff_rank"]) > 1.0
        assert 0.0 <= float(row["i2t_r1"]) <= 100.0
        assert 0.0 <= float(row["t2i_r1"]) <= 100.0
    for row in val_rows:
        assert math.isfinite(float(row["val_loss"]))
        assert float(row["val_eff_rank"]) > 1.0
        assert 0.0 <= float(row["val_i2t_r1"]) <= 100.0
        assert 0.0 <= float(row["val_t2i_r1"]) <= 100.0


def test_pretrain_multimodal_ema_adamw_end_to_end(tmp_path: Path) -> None:
    mod = _load_recipe("pretrain_multimodal")
    save_dir = tmp_path / "vljepa_ema"
    mod.main(
        _tiny_vljepa_args(
            save_dir,
            **{
                "objective.name": "ema",
                "objective.ema_start": "0.99",
                "objective.extra.align_weight": "0.1",
                "optim.optimizer": "adamw",
                "optim.schedule": "cosine",
            },
        )
    )

    ckpt = torch.load(save_dir / "epoch_02.pt", map_location="cpu")
    assert ckpt["format"] == mod.CHECKPOINT_FORMAT
    assert "model" in ckpt and "target" in ckpt
    assert any(
        not torch.equal(ckpt["model"][k], ckpt["target"][k])
        for k in ckpt["model"]
        if ckpt["model"][k].is_floating_point()
    )
    loaded = from_pretrained(save_dir / "pretrained")
    for k, v in loaded.state_dict().items():
        assert torch.equal(v, ckpt["target"][f"vision_encoder.{k}"]), (
            f"Exported EMA vision weight mismatch in {k}"
        )
    rows = [r for r in _read_jsonl(save_dir / "metrics.jsonl") if "loss" in r]
    assert rows and all(0.99 <= float(r["momentum"]) <= 1.0 for r in rows)
    assert all(math.isfinite(float(r["align_loss"])) for r in rows)


def test_pretrain_multimodal_activation_checkpointing_parity(tmp_path: Path) -> None:
    mod = _load_recipe("pretrain_multimodal")
    plain_dir = tmp_path / "plain"
    ckpt_dir = tmp_path / "grad_ckpt"

    mod.main(_tiny_vljepa_args(plain_dir, epochs=1))
    mod.main(
        _tiny_vljepa_args(
            ckpt_dir,
            "--set",
            "encoder.extra.grad_checkpointing=true",
            epochs=1,
        )
    )

    plain_state = torch.load(plain_dir / "epoch_01.pt", map_location="cpu")["model"]
    ckpt_state = torch.load(ckpt_dir / "epoch_01.pt", map_location="cpu")["model"]
    assert plain_state.keys() == ckpt_state.keys()
    for key in plain_state:
        assert torch.allclose(plain_state[key], ckpt_state[key], atol=1e-5, rtol=0.0), (
            f"Activation checkpointing mismatch in {key}"
        )


@pytest.mark.parametrize("mode", ["sigreg_muon", "ema_adamw"])
def test_pretrain_multimodal_exact_resume(tmp_path: Path, mode: str) -> None:
    mod = _load_recipe("pretrain_multimodal")
    full_dir = tmp_path / f"{mode}_full"
    resumed_dir = tmp_path / f"{mode}_resumed"

    overrides: dict[str, object] = {}
    if mode == "ema_adamw":
        overrides = {
            "objective.name": "ema",
            "optim.optimizer": "adamw",
            "optim.schedule": "cosine",
        }

    mod.main(_tiny_vljepa_args(full_dir, epochs=2, **overrides))
    mod.main(
        _tiny_vljepa_args(
            resumed_dir,
            epochs=2,
            resume=str(full_dir / "epoch_01.pt"),
            **overrides,
        )
    )

    full_ckpt = torch.load(full_dir / "epoch_02.pt", map_location="cpu")
    res_ckpt = torch.load(resumed_dir / "epoch_02.pt", map_location="cpu")
    assert full_ckpt["global_step"] == res_ckpt["global_step"]
    parts = ("model", "target") if mode == "ema_adamw" else ("model",)
    for part in parts:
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
        assert float(r_f["pred_loss"]) == pytest.approx(float(r_r["pred_loss"]), abs=1e-6)


def test_pretrain_multimodal_resume_rejects_mismatch(tmp_path: Path) -> None:
    mod = _load_recipe("pretrain_multimodal")
    base_dir = tmp_path / "base"
    mod.main(_tiny_vljepa_args(base_dir, epochs=1))
    ckpt_path = base_dir / "epoch_01.pt"

    with pytest.raises(SystemExit, match="mismatch"):
        mod.main(
            _tiny_vljepa_args(
                tmp_path / "bad_lr",
                epochs=1,
                resume=str(ckpt_path),
                **{"optim.lr": "1e-3"},
            )
        )

    bad_ckpt = torch.load(ckpt_path, map_location="cpu")
    bad_ckpt["format"] = "cleanjepa.unknown/v99"
    bad_path = tmp_path / "bad_fmt.pt"
    torch.save(bad_ckpt, bad_path)
    with pytest.raises(SystemExit, match="format mismatch"):
        mod.main(_tiny_vljepa_args(tmp_path / "bad_fmt_run", epochs=1, resume=str(bad_path)))


def _tiny_video_vljepa_args(
    save_dir: Path,
    *extra_tokens: str,
    **extra_overrides: object,
) -> list[str]:
    args = [
        "--config",
        str(REPO_ROOT / "configs" / "vljepa_video.yaml"),
        "--data.source",
        "synthetic_video",
        "--data.batch_size",
        "16",
        "--data.num_workers",
        "0",
        "--encoder.num_frames",
        "4",
        "--encoder.tubelet_size",
        "2",
        "--encoder.img_size",
        "16",
        "--encoder.patch_size",
        "8",
        "--encoder.embed_dim",
        "16",
        "--encoder.depth",
        "1",
        "--encoder.heads",
        "4",
        "--predictor.embed_dim",
        "16",
        "--predictor.pred_dim",
        "16",
        "--predictor.depth",
        "1",
        "--predictor.heads",
        "4",
        "--predictor.mlp_dim",
        "32",
        "--set",
        "predictor.extra.latent_dim=16",
        "--set",
        "predictor.extra.text_embed_dim=16",
        "--set",
        "predictor.extra.text_depth=1",
        "--set",
        "predictor.extra.text_heads=4",
        "--set",
        "predictor.extra.text_vocab_size=128",
        "--set",
        "predictor.extra.text_max_seq_len=8",
        "--objective.num_proj",
        "16",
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
        "2",
        "--eval_every",
        "1",
        "--save_dir",
        str(save_dir),
    ]
    for key, val in extra_overrides.items():
        args.extend([f"--{key}", str(val)])
    args.extend(extra_tokens)
    return args


def test_vljepa_video_preset_loads_and_validates() -> None:
    mod = _load_recipe("pretrain_multimodal")
    cfg = mod.resolve_config(
        load_config(TrainConfig, REPO_ROOT / "configs" / "vljepa_video.yaml")
    )
    assert cfg.encoder.name == "video_vit"
    assert (cfg.encoder.num_frames, cfg.encoder.tubelet_size) == (16, 2)
    assert cfg.data.source == "video_jsonl"
    assert cfg.objective.extra["align_weight"] == 0.10
    assert cfg.objective.extra["align_temp"] == 0.07
    assert cfg.objective.extra["align_learnable_temp"] is False

    image_model = load_config(TrainConfig, REPO_ROOT / "configs" / "vljepa_base.yaml")
    image_model.data.source = "synthetic_video"
    with pytest.raises(ValueError, match="need encoder.name='video_vit'"):
        mod.resolve_config(image_model)

    video_model = load_config(TrainConfig, REPO_ROOT / "configs" / "vljepa_video.yaml")
    video_model.data.source = "jsonl"
    with pytest.raises(ValueError, match="needs data.source='video_jsonl'"):
        mod.resolve_config(video_model)


def test_pretrain_multimodal_video_end_to_end_and_export(tmp_path: Path) -> None:
    mod = _load_recipe("pretrain_multimodal")
    save_dir = tmp_path / "vljepa_video"
    mod.main(_tiny_video_vljepa_args(save_dir))

    ckpt = torch.load(save_dir / "epoch_02.pt", map_location="cpu")
    assert ckpt["config"]["encoder"]["name"] == "video_vit"
    assert ckpt["config"]["objective"]["extra"]["align_weight"] == 0.10
    assert ckpt["tokenizer"]["type"] == "simple_hash"
    rows = _read_jsonl(save_dir / "metrics.jsonl")
    train_rows = [row for row in rows if "loss" in row]
    val_rows = [row for row in rows if "val_loss" in row]
    assert len(train_rows) >= 2 and len(val_rows) == 2
    for row in train_rows:
        assert math.isfinite(float(row["loss"]))
        assert math.isfinite(float(row["align_loss"]))
        assert 0.0 <= float(row["i2t_r1"]) <= 100.0
        assert 0.0 <= float(row["t2i_r1"]) <= 100.0
    for row in val_rows:
        assert math.isfinite(float(row["val_loss"]))
        assert 0.0 <= float(row["val_i2t_r1"]) <= 100.0
        assert 0.0 <= float(row["val_t2i_r1"]) <= 100.0
        assert 0.0 <= float(row["val_direct_i2t_r1"]) <= 100.0
        assert 0.0 <= float(row["val_direct_t2i_r1"]) <= 100.0

    loaded = from_pretrained(save_dir / "pretrained")
    assert isinstance(loaded, VideoViTEncoder)
    for key, value in loaded.state_dict().items():
        assert torch.equal(value, ckpt["model"][f"vision_encoder.{key}"]), (
            f"Exported video weight mismatch in {key}"
        )

    # The trained video checkpoint evaluates through the same retrieval recipe.
    eval_retrieval = _load_recipe("eval_retrieval")
    result = eval_retrieval.main(
        ["--ckpt", str(save_dir / "epoch_02.pt"), "--synthetic", "--synthetic-samples", "8",
         "--synthetic-classes", "4", "--batch-size", "4", "--device", "cpu"]
    )  # fmt: skip
    assert result["data"]["source"] == "synthetic_video"
    assert result["data"]["video"] is True and result["data"]["num_frames"] == 4
    assert result["config"]["video"] is True
    assert math.isfinite(result["metrics"]["i2t_r1"])
    assert math.isfinite(result["metrics"]["random/i2t_r1"])


def test_pretrain_multimodal_video_resume_exact(tmp_path: Path) -> None:
    mod = _load_recipe("pretrain_multimodal")
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    mod.main(_tiny_video_vljepa_args(full))
    mod.main(
        _tiny_video_vljepa_args(
            resumed, "--resume", str(full / "epoch_01.pt")
        )
    )
    full_state = torch.load(full / "epoch_02.pt", map_location="cpu")["model"]
    resumed_state = torch.load(resumed / "epoch_02.pt", map_location="cpu")["model"]
    assert all(torch.equal(full_state[key], resumed_state[key]) for key in full_state)


def test_pretrain_and_retrieve_from_a_video_jsonl_manifest(tmp_path: Path) -> None:
    from cleanjepa.data.video import SyntheticVideoDataset

    mod = _load_recipe("pretrain_multimodal")
    clips = SyntheticVideoDataset(num_samples=8, num_frames=4, img_size=16, num_classes=2, seed=3)
    records = []
    for i in range(len(clips)):
        clip, label = clips[i]
        path = tmp_path / f"clip_{i}.pt"
        torch.save(clip, path)
        records.append({"video": path.name, "text": f"motion {label}", "label": label})
    manifest = tmp_path / "video_pairs.jsonl"
    manifest.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")

    save_dir = tmp_path / "video_jsonl"
    mod.main(
        _tiny_video_vljepa_args(
            save_dir,
            "--data.source",
            "video_jsonl",
            "--data.path",
            str(manifest),
            "--data.batch_size",
            "4",
            "--epochs",
            "1",
        )
    )
    ckpt = torch.load(save_dir / "epoch_01.pt", map_location="cpu")
    assert ckpt["config"]["data"]["source"] == "video_jsonl"
    assert ckpt["config"]["data"]["path"] == str(manifest)

    eval_retrieval = _load_recipe("eval_retrieval")
    result = eval_retrieval.main(
        ["--ckpt", str(save_dir / "epoch_01.pt"), "--data-source", "video_jsonl",
         "--data", str(manifest), "--batch-size", "4", "--device", "cpu"]
    )  # fmt: skip
    assert result["data"]["source"] == "video_jsonl"
    assert result["data"]["video"] is True and result["data"]["num_frames"] == 4
    assert math.isfinite(result["metrics"]["i2t_r1"])
    assert math.isfinite(result["metrics"]["t2i_medr"])


def test_pretrain_multimodal_rejects_bad_alignment_config() -> None:
    mod = _load_recipe("pretrain_multimodal")
    base = REPO_ROOT / "configs" / "vljepa_base.yaml"

    negative = load_config(TrainConfig, base)
    negative.objective.extra["align_weight"] = -0.1
    with pytest.raises(ValueError, match="align_weight"):
        mod.resolve_config(negative)

    zero_temp = load_config(TrainConfig, base)
    zero_temp.objective.extra["align_temp"] = 0.0
    with pytest.raises(ValueError, match="align_temp"):
        mod.resolve_config(zero_temp)


def test_pretrain_multimodal_resume_treats_old_alignment_defaults_as_off(
    tmp_path: Path,
) -> None:
    mod = _load_recipe("pretrain_multimodal")
    old_dir = tmp_path / "old"
    mod.main(_tiny_vljepa_args(old_dir, epochs=2))
    old_ckpt = old_dir / "epoch_01.pt"
    payload = torch.load(old_ckpt, map_location="cpu")
    del payload["config"]["objective"]["extra"]["align_weight"]
    del payload["config"]["objective"]["extra"]["align_temp"]
    torch.save(payload, old_ckpt)

    # A checkpoint from before the option existed trained with alignment off: resume is allowed.
    new_dir = tmp_path / "new"
    mod.main(_tiny_vljepa_args(new_dir, epochs=2, resume=str(old_ckpt)))
    assert (new_dir / "epoch_02.pt").exists()

    # Changing alignment on resume is still a real experiment change and is refused.
    with pytest.raises(SystemExit, match="align_weight"):
        mod.main(
            _tiny_vljepa_args(
                tmp_path / "changed",
                epochs=2,
                resume=str(old_ckpt),
                **{"objective.extra.align_weight": "0.1"},
            )
        )

    # Toggling align_learnable_temp on an older checkpoint (missing key -> False) is also refused.
    del payload["config"]["objective"]["extra"]["align_learnable_temp"]
    torch.save(payload, old_ckpt)
    new_compat_dir = tmp_path / "compat_no_key"
    mod.main(_tiny_vljepa_args(new_compat_dir, epochs=2, resume=str(old_ckpt)))
    assert (new_compat_dir / "epoch_02.pt").exists()

    with pytest.raises(SystemExit, match="align_learnable_temp"):
        mod.main(
            _tiny_vljepa_args(
                tmp_path / "toggled_learnable",
                epochs=2,
                resume=str(old_ckpt),
                **{"objective.extra.align_learnable_temp": "true"},
            )
        )


def test_learnable_logit_scale_known_answers_and_gradients() -> None:
    mod = _load_recipe("pretrain_multimodal")
    logit_scale = mod.LogitScale(align_temp=0.07)
    assert logit_scale.logit_scale.dtype == torch.float32
    assert math.exp(float(logit_scale.logit_scale.item())) == pytest.approx(1.0 / 0.07, rel=1e-6)
    assert float(logit_scale().item()) == pytest.approx(0.07, rel=1e-6)

    # Upper clamping at log(100) prevents temperature from collapsing below 0.01.
    with torch.no_grad():
        logit_scale.logit_scale.fill_(math.log(500.0))
    clamped_temp = logit_scale()
    assert clamped_temp.dtype == torch.float32
    assert float(clamped_temp.item()) == pytest.approx(0.01, rel=1e-6)

    # Reset to init and verify FP32 loss and non-zero gradients through multimodal_forward_loss.
    logit_scale = mod.LogitScale(align_temp=0.07)
    torch.manual_seed(0)
    model = MultimodalJEPA(
        ViTEncoder(img_size=16, patch_size=8, embed_dim=16, depth=1, heads=4),
        TextTransformerEncoder(vocab_size=64, max_seq_len=8, embed_dim=16, depth=1, heads=4),
        latent_dim=16,
        pred_dim=16,
        pred_depth=1,
        pred_heads=4,
        projector_hidden=32,
    )
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        loss, _, _, _, _, _, _, _, stats = mod.multimodal_forward_loss(
            pixels=torch.randn(4, 3, 16, 16),
            input_ids=torch.randint(1, 64, (4, 8)),
            attention_mask=torch.ones(4, 8, dtype=torch.long),
            model_run=model,
            ema=None,
            objective=SIGReg(num_proj=8),
            bidirectional=True,
            device=torch.device("cpu"),
            amp_dtype=torch.bfloat16,
            use_amp=True,
            reg_weight=0.09,
            align_weight=0.1,
            align_temp=0.07,
            logit_scale=logit_scale,
        )
    assert stats["align_temp"] == pytest.approx(0.07, rel=1e-6)
    loss.backward()
    assert logit_scale.logit_scale.grad is not None
    assert float(logit_scale.logit_scale.grad.abs().item()) > 0.0


def test_pretrain_multimodal_learnable_temp_train_and_exact_resume(tmp_path: Path) -> None:
    mod = _load_recipe("pretrain_multimodal")
    full, resumed = tmp_path / "full_lt", tmp_path / "resumed_lt"
    overrides = {
        "objective.extra.align_weight": "0.1",
        "objective.extra.align_temp": "0.07",
        "objective.extra.align_learnable_temp": "true",
    }
    mod.main(_tiny_vljepa_args(full, **overrides))
    mod.main(_tiny_vljepa_args(resumed, resume=str(full / "epoch_01.pt"), **overrides))

    full_ckpt = torch.load(full / "epoch_02.pt", map_location="cpu")
    resumed_ckpt = torch.load(resumed / "epoch_02.pt", map_location="cpu")
    assert full_ckpt["config"]["objective"]["extra"]["align_learnable_temp"] is True
    assert "logit_scale" in full_ckpt
    assert "logit_scale" in resumed_ckpt
    assert torch.equal(
        full_ckpt["logit_scale"]["logit_scale"],
        resumed_ckpt["logit_scale"]["logit_scale"],
    )
    assert all(
        torch.equal(full_ckpt["model"][k], resumed_ckpt["model"][k]) for k in full_ckpt["model"]
    )
    # Optimizer updated logit_scale away from its initial log(1 / 0.07) value.
    assert float(full_ckpt["logit_scale"]["logit_scale"].item()) != pytest.approx(
        math.log(1.0 / 0.07), abs=1e-7
    )

    rows = _read_jsonl(full / "metrics.jsonl")
    train_rows = [r for r in rows if "loss" in r]
    assert all(math.isfinite(float(r["align_temp"])) and float(r["align_temp"]) > 0 for r in train_rows)

    # Toggling align_learnable_temp off on resume must be rejected.
    with pytest.raises(SystemExit, match="align_learnable_temp"):
        mod.main(
            _tiny_vljepa_args(
                tmp_path / "toggled_off",
                resume=str(full / "epoch_01.pt"),
                **{
                    "objective.extra.align_weight": "0.1",
                    "objective.extra.align_temp": "0.07",
                    "objective.extra.align_learnable_temp": "false",
                },
            )
        )


def test_sync_and_clip_grads_syncs_logit_scale_and_matches_joint_clip(monkeypatch) -> None:
    mod = _load_recipe("pretrain_multimodal")
    p_model = torch.nn.Parameter(torch.zeros(2))
    p_model.grad = torch.tensor([3.0, 0.0])
    scale_mod = mod.LogitScale(0.07)
    scale_mod.logit_scale.grad = torch.tensor(4.0)

    reduced: list[tuple[torch.Tensor, object]] = []

    def _fake_all_reduce(tensor: torch.Tensor, op: object = None) -> None:
        reduced.append((tensor.clone(), op))
        tensor.mul_(0.5)

    monkeypatch.setattr(torch.distributed, "all_reduce", _fake_all_reduce)
    # After all_reduce halves 4.0 -> 2.0, joint norm is hypot(3.0, 2.0) = sqrt(13) ~= 3.60555.
    # Clipping at max_norm=1.0 scales both gradients by 1 / (sqrt(13) + 1e-6).
    norm = mod._sync_and_clip_grads(
        [p_model], scale_mod, max_norm=1.0, distributed=True, fsdp2=True
    )
    expected_norm = math.hypot(3.0, 2.0)
    assert len(reduced) == 1 and reduced[0][1] == torch.distributed.ReduceOp.AVG
    assert norm == pytest.approx(expected_norm, rel=1e-6)
    expected_coef = 1.0 / (expected_norm + 1e-6)
    assert p_model.grad.tolist() == pytest.approx([3.0 * expected_coef, 0.0], rel=1e-6)
    assert float(scale_mod.logit_scale.grad.item()) == pytest.approx(2.0 * expected_coef, rel=1e-6)
