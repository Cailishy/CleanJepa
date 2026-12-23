"""Known-answer tests for `cleanjepa.probes` and end-to-end tests for `recipes/eval_probe.py`."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch
from helpers import _load_recipe
from torch.utils.data import DataLoader, TensorDataset

from cleanjepa import VideoViTEncoder, ViTEncoder
from cleanjepa.accel import gpu_normalize_pixels
from cleanjepa.probes import (
    AttentiveProbe,
    DenseLinearProbe,
    attentive_probe_evaluate,
    eval_dense_probe,
    extract_features,
    extract_patch_grids,
    extract_token_features,
    knn_evaluate,
    linear_probe_evaluate,
    train_dense_probe,
)
from cleanjepa.results import SCHEMA, load_results


def test_knn_evaluate_perfect_unit_norm_clusters_and_chunk_invariance():
    # Six orthogonal unit-norm class centers in R^12 with tiny isotropic perturbations.
    gen = torch.Generator().manual_seed(0)
    num_classes, dim = 6, 12
    centers = torch.eye(dim)[:num_classes]  # (6, 12), mutually orthogonal unit vectors

    train_feats, train_labels = [], []
    val_feats, val_labels = [], []
    for cls in range(num_classes):
        noise_tr = 0.05 * torch.randn(10, dim, generator=gen)
        noise_va = 0.05 * torch.randn(5, dim, generator=gen)
        train_feats.append(torch.nn.functional.normalize(centers[cls] + noise_tr, dim=-1))
        train_labels.append(torch.full((10,), cls, dtype=torch.long))
        val_feats.append(torch.nn.functional.normalize(centers[cls] + noise_va, dim=-1))
        val_labels.append(torch.full((5,), cls, dtype=torch.long))

    tr_x, tr_y = torch.cat(train_feats), torch.cat(train_labels)
    va_x, va_y = torch.cat(val_feats), torch.cat(val_labels)

    for chunk_size in (1, 7, 1024):
        out = knn_evaluate(tr_x, tr_y, va_x, va_y, k=5, temperature=0.07, chunk_size=chunk_size)
        assert out["top1"] == 100.0
        assert out["top5"] == 100.0

    # Cosine similarity is invariant to arbitrary positive scaling of feature norms.
    scaled = knn_evaluate(tr_x * 37.0, tr_y, va_x * 0.01, va_y, k=5, temperature=0.07)
    assert scaled == {"top1": 100.0, "top5": 100.0}


def test_knn_evaluate_matches_hand_computed_temperature_weighted_voting():
    # Query is e_0 = (1, 0). Three unit-norm training points:
    #   - class 1 at cos = 0.99
    #   - two class 0 points at cos = 0.70
    # Class 1 vote: exp(0.99 / T); class 0 vote: 2 * exp(0.70 / T).
    # Threshold where votes tie: exp(0.29 / T) = 2 => T* = 0.29 / ln(2) ~= 0.4184.
    def unit_at_cos(c: float, sign: float = 1.0) -> list[float]:
        return [c, sign * math.sqrt(1.0 - c * c)]

    train_feats = torch.tensor(
        [
            unit_at_cos(0.99, +1.0),
            unit_at_cos(0.70, +1.0),
            unit_at_cos(0.70, -1.0),
        ],
        dtype=torch.float32,
    )
    train_labels = torch.tensor([1, 0, 0], dtype=torch.long)
    val_feats = torch.tensor([[1.0, 0.0]], dtype=torch.float32)

    # Below T*: single close neighbor (class 1) outweighs two farther neighbors (class 0).
    sharp = knn_evaluate(
        train_feats, train_labels, val_feats, torch.tensor([1]), k=3, temperature=0.05
    )
    assert sharp["top1"] == 100.0

    # Above T*: two class-0 neighbors outweigh the single closer class-1 neighbor.
    flat = knn_evaluate(
        train_feats, train_labels, val_feats, torch.tensor([0]), k=3, temperature=10.0
    )
    assert flat["top1"] == 100.0
    flat_wrong = knn_evaluate(
        train_feats, train_labels, val_feats, torch.tensor([1]), k=3, temperature=10.0
    )
    assert flat_wrong["top1"] == 0.0

    # Hand-computed top-1 vs top-5 ranking across 6 distinct classes:
    # Query e_0 has similarities to classes 0..5 of [0.95, 0.90, 0.85, 0.80, 0.75, 0.50].
    # Ranking is strictly 0 > 1 > 2 > 3 > 4 > 5.
    sims = [0.95, 0.90, 0.85, 0.80, 0.75, 0.50]
    six_train = torch.tensor([unit_at_cos(s) for s in sims], dtype=torch.float32)
    six_labels = torch.arange(6, dtype=torch.long)
    # Three queries with ground-truth labels: 0 (rank 1), 1 (rank 2), 5 (rank 6).
    three_val = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=torch.float32)
    three_labels = torch.tensor([0, 1, 5], dtype=torch.long)
    res = knn_evaluate(six_train, six_labels, three_val, three_labels, k=6, temperature=0.07)
    assert res["top1"] == pytest.approx(100.0 / 3.0)
    assert res["top5"] == pytest.approx(200.0 / 3.0)


def test_linear_probe_evaluate_separable_deterministic_and_odd_batch():
    gen = torch.Generator().manual_seed(7)
    num_classes, dim = 6, 12
    centers = torch.eye(dim)[:num_classes] * 5.0

    train_feats, train_labels = [], []
    val_feats, val_labels = [], []
    for cls in range(num_classes):
        train_feats.append(centers[cls] + 0.1 * torch.randn(16, dim, generator=gen))
        train_labels.append(torch.full((16,), cls, dtype=torch.long))
        val_feats.append(centers[cls] + 0.1 * torch.randn(6, dim, generator=gen))
        val_labels.append(torch.full((6,), cls, dtype=torch.long))

    tr_x, tr_y = torch.cat(train_feats), torch.cat(train_labels)
    va_x, va_y = torch.cat(val_feats), torch.cat(val_labels)

    # Global RNG state must remain untouched by linear_probe_evaluate.
    torch.manual_seed(1234)
    before_state = torch.get_rng_state().clone()
    out1 = linear_probe_evaluate(
        tr_x, tr_y, va_x, va_y, num_classes=num_classes, epochs=30, lr=0.1, batch_size=32, seed=42
    )
    after_state = torch.get_rng_state().clone()
    assert torch.equal(before_state, after_state)

    out2 = linear_probe_evaluate(
        tr_x, tr_y, va_x, va_y, num_classes=num_classes, epochs=30, lr=0.1, batch_size=32, seed=42
    )
    assert out1 == out2
    assert out1["top1"] == 100.0
    assert out1["top5"] == 100.0
    assert math.isfinite(out1["val_loss"]) and out1["val_loss"] < 0.05

    # Trailing 1-sample batch (N_train % batch_size == 1) must not crash BatchNorm1d.
    odd = linear_probe_evaluate(
        tr_x[:17],
        tr_y[:17],
        va_x,
        va_y,
        num_classes=num_classes,
        epochs=5,
        lr=0.1,
        batch_size=8,
        seed=0,
    )
    assert math.isfinite(odd["val_loss"]) and 0.0 <= odd["top1"] <= 100.0


def test_extract_features_pools_eval_mode_uint8_and_bf16():
    torch.manual_seed(0)
    enc = ViTEncoder(img_size=16, patch_size=8, embed_dim=16, depth=1, heads=2, dropout=0.5)
    enc.train()

    imgs_u8 = torch.randint(0, 256, (10, 3, 16, 16), dtype=torch.uint8)
    labels = torch.arange(10, dtype=torch.long) % 3
    loader = DataLoader(TensorDataset(imgs_u8, labels), batch_size=4, shuffle=False)

    mean_feats, out_labels = extract_features(enc, loader, device="cpu", pool="mean", amp="none")
    # eval_mode must restore the encoder back to train mode.
    assert enc.training is True
    assert mean_feats.shape == (10, 16) and mean_feats.dtype == torch.float32
    assert torch.equal(out_labels, labels)

    # Exact numerical match against manual eval forward pass on normalized pixels.
    norm_px = gpu_normalize_pixels(imgs_u8, img_size=16)
    with torch.no_grad():
        enc.eval()
        ref_mean = enc(norm_px, return_tokens="patches").mean(dim=1)
        ref_cls = enc(norm_px, return_tokens="cls")
        ref_all = enc(norm_px, return_tokens="all")
        ref_concat = torch.cat([ref_all[:, 0], ref_all[:, 1:].mean(dim=1)], dim=-1)
        enc.train()

    assert torch.allclose(mean_feats, ref_mean, atol=1e-5)

    cls_feats, _ = extract_features(enc, loader, device="cpu", pool="cls", amp="none")
    assert torch.allclose(cls_feats, ref_cls, atol=1e-5)

    concat_feats, _ = extract_features(enc, loader, device="cpu", pool="concat", amp="none")
    assert concat_feats.shape == (10, 32)
    assert torch.allclose(concat_feats, ref_concat, atol=1e-5)

    # Mapping batches with channel-last (B, H, W, C) uint8 tensors also work identically.
    hwc_batches = [
        {"pixels": imgs_u8[i : i + 4].permute(0, 2, 3, 1), "label": labels[i : i + 4]}
        for i in range(0, 10, 4)
    ]
    hwc_feats, hwc_labels = extract_features(enc, hwc_batches, device="cpu", pool="mean")
    assert torch.allclose(hwc_feats, ref_mean, atol=1e-5)
    assert torch.equal(hwc_labels, labels)

    # CPU bf16 autocast returns FP32 features close to FP32 reference.
    bf16_feats, _ = extract_features(enc, loader, device="cpu", pool="mean", amp="bf16")
    assert bf16_feats.dtype == torch.float32
    assert torch.allclose(bf16_feats, ref_mean, atol=5e-2, rtol=5e-2)

    # ViTEncoder(use_cls_token=False) supports pool="mean" and rejects pool="cls".
    no_cls = ViTEncoder(
        img_size=16, patch_size=8, embed_dim=16, depth=1, heads=2, use_cls_token=False
    )
    feats_no_cls, _ = extract_features(no_cls, loader, device="cpu", pool="mean")
    assert feats_no_cls.shape == (10, 16)
    with pytest.raises(ValueError, match="use_cls_token"):
        extract_features(no_cls, loader, device="cpu", pool="cls")

    # FrozenDINOv2Encoder supports return_tokens="all" so extract_features(..., pool="concat") works.
    from cleanjepa.models.dinov2 import FrozenDINOv2Encoder

    class _FakeDINO(torch.nn.Module):
        embed_dim = 16

        def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            b = x.size(0)
            return {
                "x_norm_clstoken": torch.ones(b, 16) * 2.0,
                "x_norm_patchtokens": torch.ones(b, 4, 16) * 5.0,
            }

    dino = FrozenDINOv2Encoder(img_size=28, backbone=_FakeDINO(), embed_dim=16)
    dino_loader = DataLoader(
        TensorDataset(torch.randint(0, 256, (4, 3, 28, 28), dtype=torch.uint8), torch.arange(4)),
        batch_size=2,
    )
    dino_concat, _ = extract_features(dino, dino_loader, device="cpu", pool="concat")
    assert dino_concat.shape == (4, 32)
    torch.testing.assert_close(dino_concat[:, :16], torch.full((4, 16), 2.0))
    torch.testing.assert_close(dino_concat[:, 16:], torch.full((4, 16), 5.0))


def test_last_layers_flow_through_pooled_token_and_dense_extraction():
    encoder = ViTEncoder(img_size=16, patch_size=8, embed_dim=24, depth=2, heads=2).eval()
    images = torch.randn(2, 3, 16, 16)
    batches = [(images, torch.tensor([0, 1]))]
    expected = encoder(images, return_tokens="patches", n_last_blocks=2)
    pooled, _ = extract_features(encoder, batches, last_n_layers=2)
    tokens, _ = extract_token_features(encoder, batches, last_n_layers=2)
    grids, _ = extract_patch_grids(encoder, batches, last_n_layers=2)
    assert torch.equal(pooled, expected.mean(dim=1))
    assert torch.equal(tokens, expected)
    assert torch.equal(grids, expected.reshape(2, 2, 2, 48))


@pytest.mark.parametrize("layers", [1, 2])
def test_eval_probe_recipe_synthetic_end_to_end(tmp_path, layers):
    out_file = tmp_path / "probe_result.json"
    repo_root = Path(__file__).resolve().parents[1]
    cmd = [
        sys.executable,
        str(repo_root / "recipes" / "eval_probe.py"),
        "--synthetic",
        "--synthetic-classes",
        "4",
        "--synthetic-train-samples",
        "48",
        "--synthetic-val-samples",
        "24",
        "--img-size",
        "16",
        "--patch-size",
        "8",
        "--embed-dim",
        "32",
        "--depth",
        str(layers),
        "--heads",
        "2",
        "--probe-epochs",
        "10",
        "--attentive-epochs",
        "5",
        "--device",
        "cpu",
        "--seed",
        "0",
        "--out",
        str(out_file),
    ]
    if layers > 1:
        cmd.extend(["--probe", "all", "--last-n-layers", str(layers)])
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert out_file.is_file()

    loaded = load_results([out_file])
    assert len(loaded) == 1
    res = loaded[0]
    assert res["schema"] == SCHEMA
    assert res["kind"] == "eval_probe"
    assert res["config"]["last_n_layers"] == layers
    assert res["data"]["source"] == "synthetic"
    assert res["data"]["num_classes"] == 4

    metrics = res["metrics"]
    for prefix in ("", "random/"):
        for key in (
            "knn_top1",
            "knn_top5",
            "linear_top1",
            "linear_top5",
            "linear_val_loss",
            "attentive_top1",
            "attentive_top5",
            "attentive_val_loss",
            "effective_rank",
            "emb_std",
            "emb_min_std",
        ):
            full_key = f"{prefix}{key}"
            assert full_key in metrics, f"missing metric {full_key}"
            assert math.isfinite(metrics[full_key])
    assert 0.0 <= metrics["knn_top1"] <= 100.0
    assert 0.0 <= metrics["random/knn_top1"] <= 100.0
    assert 0.0 <= metrics["linear_top1"] <= 100.0
    assert 0.0 <= metrics["random/linear_top1"] <= 100.0


def test_eval_probe_loads_pretrain_image_ijepa_and_hub_checkpoints(monkeypatch, tmp_path):
    eval_probe = _load_recipe("eval_probe")
    device = torch.device("cpu")

    # 1. pretrain_image.py checkpoint with distinct online encoder vs EMA target weights.
    torch.manual_seed(1)
    online_enc = ViTEncoder(
        img_size=16, patch_size=8, embed_dim=24, depth=1, heads=2, use_cls_token=False
    )
    torch.manual_seed(2)
    target_enc = ViTEncoder(
        img_size=16, patch_size=8, embed_dim=24, depth=1, heads=2, use_cls_token=False
    )
    pretrain_ckpt = tmp_path / "pretrain_epoch_01.pt"
    torch.save(
        {
            "format": "cleanjepa.pretrain_image/v1",
            "config": {
                "encoder": {
                    "name": "vit",
                    "img_size": 16,
                    "patch_size": 8,
                    "embed_dim": 24,
                    "depth": 1,
                    "heads": 2,
                }
            },
            "encoder": online_enc.state_dict(),
            "target": target_enc.state_dict(),
        },
        pretrain_ckpt,
    )

    auto_enc, _ = eval_probe.load_encoder_checkpoint(str(pretrain_ckpt), device, which="auto")
    assert all(
        torch.equal(auto_enc.state_dict()[k], target_enc.state_dict()[k])
        for k in target_enc.state_dict()
    )
    enc_only, _ = eval_probe.load_encoder_checkpoint(str(pretrain_ckpt), device, which="encoder")
    assert all(
        torch.equal(enc_only.state_dict()[k], online_enc.state_dict()[k])
        for k in online_enc.state_dict()
    )

    # End-to-end eval_probe.main on that checkpoint with --synthetic.
    out_json = tmp_path / "pretrain_probe.json"
    eval_probe.main(
        [
            "--ckpt",
            str(pretrain_ckpt),
            "--synthetic",
            "--synthetic-train-samples",
            "32",
            "--synthetic-val-samples",
            "16",
            "--probe-epochs",
            "5",
            "--device",
            "cpu",
            "--out",
            str(out_json),
        ]
    )
    parsed = json.loads(out_json.read_text())
    assert parsed["schema"] == SCHEMA
    assert "knn_top1" in parsed["metrics"] and "random/knn_top1" in parsed["metrics"]

    # 2. cleanjepa/v2 directory via cleanjepa.hub.from_pretrained contract:
    #    both single-encoder bundle and kind="jepa" ModuleDict bundle with nested bundle["config"].
    bundle_dir = tmp_path / "v2_bundle"
    bundle_dir.mkdir()
    jepa_bundle_dir = tmp_path / "v2_jepa_bundle"
    jepa_bundle_dir.mkdir()
    calls: list[tuple[str, torch.device, bool]] = []
    enc_spec = {
        "name": "vit",
        "img_size": 16,
        "patch_size": 8,
        "embed_dim": 24,
        "depth": 1,
        "heads": 2,
        "extra": {"use_cls_token": False},
    }

    def fake_from_pretrained(
        source, *, device="cpu", revision=None, strict=True, return_config=False
    ):
        calls.append((source, torch.device(device), return_config))
        if source == str(jepa_bundle_dir):
            bundle = {
                "format": "cleanjepa/v2",
                "kind": "jepa",
                "config": {"encoder": enc_spec, "predictor": {"name": "masked"}},
            }
            mod = torch.nn.ModuleDict({"encoder": online_enc, "target_encoder": target_enc})
            return (mod, bundle) if return_config else mod
        bundle = {
            "format": "cleanjepa/v2",
            "kind": "encoder",
            "config": enc_spec,
        }
        return (target_enc, bundle) if return_config else target_enc

    fake_hub = types.ModuleType("cleanjepa.hub")
    fake_hub.from_pretrained = fake_from_pretrained
    monkeypatch.setitem(sys.modules, "cleanjepa.hub", fake_hub)

    loaded_v2, cfg_v2 = eval_probe.load_encoder_checkpoint(str(bundle_dir), device)
    assert calls[-1] == (str(bundle_dir), device, True)
    assert loaded_v2 is target_enc
    assert cfg_v2["embed_dim"] == 24 and cfg_v2["use_cls_token"] is False

    # kind="jepa" ModuleDict: auto & target prefer target_encoder, encoder selects online encoder.
    jepa_auto, jepa_cfg = eval_probe.load_encoder_checkpoint(
        str(jepa_bundle_dir), device, which="auto"
    )
    assert jepa_auto is target_enc
    assert jepa_cfg["embed_dim"] == 24 and jepa_cfg["use_cls_token"] is False

    jepa_target, _ = eval_probe.load_encoder_checkpoint(
        str(jepa_bundle_dir), device, which="target"
    )
    assert jepa_target is target_enc

    jepa_online, _ = eval_probe.load_encoder_checkpoint(
        str(jepa_bundle_dir), device, which="encoder"
    )
    assert jepa_online is online_enc

    # make_random_baseline_encoder rebuilds a matching architecture from unwrapped v2 config.
    rand_enc = eval_probe.make_random_baseline_encoder(jepa_auto, jepa_cfg, device, seed=99)
    assert isinstance(rand_enc, ViTEncoder)
    assert rand_enc.embed_dim == 24 and rand_enc.use_cls_token is False


def test_eval_probe_dispatches_to_build_image_dataset(monkeypatch, tmp_path):
    eval_probe = _load_recipe("eval_probe")
    seen_cfgs: list[dict[str, object]] = []

    def fake_build_image_dataset(cfg):
        seen_cfgs.append(dict(cfg))
        seed = 0 if cfg["split"] == "train" else 100
        return eval_probe.SyntheticClusterDataset(
            num_samples=24, img_size=int(cfg["img_size"]), num_classes=3, seed=seed
        )

    fake_vision = types.ModuleType("cleanjepa.data.vision")
    fake_vision.build_image_dataset = fake_build_image_dataset
    monkeypatch.setitem(sys.modules, "cleanjepa.data.vision", fake_vision)

    enc = ViTEncoder(img_size=16, patch_size=8, embed_dim=16, depth=1, heads=2)
    ckpt = tmp_path / "ckpt.pt"
    torch.save(
        {
            "format": "cleanjepa.pretrain_image/v1",
            "config": {
                "encoder": {
                    "name": "vit",
                    "img_size": 16,
                    "patch_size": 8,
                    "embed_dim": 16,
                    "depth": 1,
                    "heads": 2,
                    "extra": {"use_cls_token": True},
                }
            },
            "encoder": enc.state_dict(),
        },
        ckpt,
    )
    out_json = tmp_path / "imagefolder_probe.json"
    eval_probe.main(
        [
            "--ckpt",
            str(ckpt),
            "--data",
            str(tmp_path / "dataset"),
            "--data-source",
            "imagefolder",
            "--probe-epochs",
            "5",
            "--device",
            "cpu",
            "--out",
            str(out_json),
        ]
    )
    assert len(seen_cfgs) == 2
    assert seen_cfgs[0] == {
        "source": "imagefolder",
        "path": str(tmp_path / "dataset"),
        "split": "train",
        "img_size": 16,
    }
    assert seen_cfgs[1] == {
        "source": "imagefolder",
        "path": str(tmp_path / "dataset"),
        "split": "val",
        "img_size": 16,
    }
    res = json.loads(out_json.read_text())
    assert res["schema"] == SCHEMA and res["data"]["num_classes"] == 3


def test_attentive_probe_solves_localized_signal_where_mean_pooling_fails():
    # Each sample has N=8 tokens of dim D=12 (4 classes):
    #   - one randomly placed signal token:     [+3, 0, +4*e_c, 0...]
    #   - one randomly placed cancelling token: [-3, 0, -4*e_c, 0...]
    #   - remaining tokens are zero.
    # Because signal + cancelling token sum to exact zero, global mean pooling is identically
    # zero for every class and cannot beat chance (25%), while AttentiveProbe attends to the
    # salience key [+3, 0] and recovers 100.0% top-1 accuracy regardless of token position.
    def make_localized(num_samples: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        gen = torch.Generator().manual_seed(seed)
        n_tokens, dim, n_classes = 8, 12, 4
        tokens = torch.zeros(num_samples, n_tokens, dim)
        labels = torch.arange(num_samples, dtype=torch.long) % n_classes
        for i in range(num_samples):
            cls = int(labels[i].item())
            perm = torch.randperm(n_tokens, generator=gen)
            pos, anti_pos = int(perm[0].item()), int(perm[1].item())
            sig = torch.zeros(dim)
            sig[0] = 3.0
            sig[2 + cls] = 4.0
            tokens[i, pos] = sig
            tokens[i, anti_pos] = -sig
        return tokens, labels

    tr_tok, tr_y = make_localized(96, seed=0)
    va_tok, va_y = make_localized(32, seed=1)

    # Global mean pooling cancels the localized signal identically to zero.
    tr_mean, va_mean = tr_tok.mean(dim=1), va_tok.mean(dim=1)
    assert tr_mean.abs().max().item() == 0.0 and va_mean.abs().max().item() == 0.0
    knn_mean = knn_evaluate(tr_mean, tr_y, va_mean, va_y, k=5)
    lin_mean = linear_probe_evaluate(tr_mean, tr_y, va_mean, va_y, num_classes=4, epochs=20, seed=0)
    assert knn_mean["top1"] <= 25.0 + 1e-6
    assert lin_mean["top1"] <= 25.0 + 1e-6

    # AttentiveProbe solves the localized task to 100% and is deterministic without touching RNG.
    torch.manual_seed(777)
    before_rng = torch.get_rng_state().clone()
    att1 = attentive_probe_evaluate(
        tr_tok,
        tr_y,
        va_tok,
        va_y,
        num_classes=4,
        num_heads=3,
        depth=1,
        epochs=40,
        lr=1e-2,
        weight_decay=0.0,
        batch_size=32,
        seed=11,
    )
    assert torch.equal(before_rng, torch.get_rng_state())

    att2 = attentive_probe_evaluate(
        tr_tok,
        tr_y,
        va_tok,
        va_y,
        num_classes=4,
        num_heads=3,
        depth=1,
        epochs=40,
        lr=1e-2,
        weight_decay=0.0,
        batch_size=32,
        seed=11,
    )
    assert att1 == att2
    assert att1["top1"] == 100.0
    assert att1["top5"] == 100.0
    assert math.isfinite(att1["val_loss"]) and att1["val_loss"] < 0.05

    # Multi-depth AttentiveProbe produces expected logit shape and propagates gradients.
    probe = AttentiveProbe(embed_dim=12, num_classes=4, num_heads=3, depth=2)
    logits = probe(tr_tok[:4])
    assert logits.shape == (4, 4)
    logits.sum().backward()
    assert probe.query_token.grad is not None and probe.query_token.grad.abs().sum().item() > 0.0


def test_extract_token_features_image_and_video_encoders():
    torch.manual_seed(0)
    img_enc = ViTEncoder(img_size=16, patch_size=8, embed_dim=18, depth=1, heads=3, dropout=0.5)
    img_enc.train()
    imgs_u8 = torch.randint(0, 256, (6, 3, 16, 16), dtype=torch.uint8)
    labels = torch.arange(6, dtype=torch.long) % 3
    img_loader = DataLoader(TensorDataset(imgs_u8, labels), batch_size=3, shuffle=False)

    img_toks, out_y = extract_token_features(img_enc, img_loader, device="cpu", amp="none")
    assert img_enc.training is True  # eval_mode restored
    assert img_toks.shape == (6, 4, 18) and img_toks.dtype == torch.float32
    assert torch.equal(out_y, labels)
    with torch.no_grad():
        img_enc.eval()
        ref_img = img_enc(gpu_normalize_pixels(imgs_u8, img_size=16), return_tokens="patches")
    assert torch.allclose(img_toks, ref_img, atol=1e-5)

    # CPU bf16 autocast returns FP32 tokens close to FP32 reference.
    bf16_toks, _ = extract_token_features(img_enc, img_loader, device="cpu", amp="bf16")
    assert bf16_toks.dtype == torch.float32
    assert torch.allclose(bf16_toks, ref_img, atol=5e-2, rtol=5e-2)

    # 3D VideoViTEncoder with (B, T, 3, H, W) uint8 clips -> (N, t_grid * h_grid * w_grid, D).
    vid_enc = VideoViTEncoder(
        num_frames=4, img_size=16, patch_size=8, tubelet_size=2, embed_dim=18, depth=1, heads=3
    )
    vid_enc.train()
    clips_u8 = torch.randint(0, 256, (5, 4, 3, 16, 16), dtype=torch.uint8)
    vlabels = torch.arange(5, dtype=torch.long) % 2
    vid_loader = DataLoader(TensorDataset(clips_u8, vlabels), batch_size=2, shuffle=False)

    vid_toks, vout_y = extract_token_features(vid_enc, vid_loader, device="cpu")
    assert vid_enc.training is True
    assert vid_toks.shape == (5, 8, 18) and vid_toks.dtype == torch.float32
    assert torch.equal(vout_y, vlabels)

    norm_clips = gpu_normalize_pixels(clips_u8, img_size=16).permute(0, 2, 1, 3, 4)
    with torch.no_grad():
        vid_enc.eval()
        ref_vid = vid_enc(norm_clips)
    assert torch.allclose(vid_toks, ref_vid, atol=1e-5)

    # extract_features also supports VideoViTEncoder directly (mean-pooled over tubelet tokens).
    vid_pooled, _ = extract_features(vid_enc, vid_loader, device="cpu", pool="mean")
    assert torch.allclose(vid_pooled, ref_vid.mean(dim=1), atol=1e-5)


def test_eval_probe_recipe_synthetic_video_end_to_end(tmp_path):
    out_file = tmp_path / "video_probe.json"
    repo_root = Path(__file__).resolve().parents[1]
    cmd = [
        sys.executable,
        str(repo_root / "recipes" / "eval_probe.py"),
        "--synthetic-video",
        "--probe",
        "all",
        "--synthetic-classes",
        "4",
        "--synthetic-train-samples",
        "32",
        "--synthetic-val-samples",
        "16",
        "--num-frames",
        "4",
        "--tubelet-size",
        "2",
        "--img-size",
        "16",
        "--patch-size",
        "8",
        "--embed-dim",
        "24",
        "--depth",
        "1",
        "--heads",
        "3",
        "--probe-epochs",
        "5",
        "--attentive-epochs",
        "5",
        "--device",
        "cpu",
        "--seed",
        "0",
        "--out",
        str(out_file),
    ]
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr

    loaded = load_results([out_file])
    assert len(loaded) == 1
    res = loaded[0]
    assert res["schema"] == SCHEMA and res["kind"] == "eval_probe"
    assert res["data"]["source"] == "synthetic_video"
    assert res["data"]["num_frames"] == 4 and res["data"]["num_classes"] == 4

    metrics = res["metrics"]
    for prefix in ("", "random/"):
        for key in (
            "knn_top1",
            "linear_top1",
            "attentive_top1",
            "attentive_top5",
            "attentive_val_loss",
            "effective_rank",
        ):
            full_key = f"{prefix}{key}"
            assert full_key in metrics, f"missing {full_key}"
            assert math.isfinite(metrics[full_key])
    assert 0.0 <= metrics["attentive_top1"] <= 100.0
    assert 0.0 <= metrics["random/attentive_top1"] <= 100.0

    # --probe attentive runs only attentive probe + diagnostics (no knn/linear keys).
    eval_probe = _load_recipe("eval_probe")
    att_only = eval_probe.main(
        [
            "--synthetic-video",
            "--probe",
            "attentive",
            "--synthetic-train-samples",
            "16",
            "--synthetic-val-samples",
            "8",
            "--num-frames",
            "4",
            "--tubelet-size",
            "2",
            "--img-size",
            "16",
            "--patch-size",
            "8",
            "--embed-dim",
            "24",
            "--depth",
            "1",
            "--heads",
            "3",
            "--attentive-epochs",
            "3",
            "--device",
            "cpu",
        ]
    )
    att_metrics = att_only["metrics"]
    assert "attentive_top1" in att_metrics and "random/attentive_top1" in att_metrics
    assert "knn_top1" not in att_metrics and "linear_top1" not in att_metrics


def test_eval_probe_loads_pretrain_video_vjepa_and_build_video_dataset(monkeypatch, tmp_path):
    eval_probe = _load_recipe("eval_probe")
    device = torch.device("cpu")

    torch.manual_seed(10)
    online_vid = VideoViTEncoder(
        num_frames=4, img_size=16, patch_size=8, tubelet_size=2, embed_dim=24, depth=1, heads=3
    )
    torch.manual_seed(20)
    target_vid = VideoViTEncoder(
        num_frames=4, img_size=16, patch_size=8, tubelet_size=2, embed_dim=24, depth=1, heads=3
    )

    # 1. cleanjepa.pretrain_video/v1 checkpoint: auto prefers target, encoder selects online.
    video_ckpt = tmp_path / "pretrain_video_epoch_01.pt"
    torch.save(
        {
            "format": "cleanjepa.pretrain_video/v1",
            "config": {
                "encoder": {
                    "name": "video_vit",
                    "num_frames": 4,
                    "img_size": 16,
                    "patch_size": 8,
                    "tubelet_size": 2,
                    "embed_dim": 24,
                    "depth": 1,
                    "heads": 3,
                }
            },
            "encoder": online_vid.state_dict(),
            "target": target_vid.state_dict(),
        },
        video_ckpt,
    )
    loaded_auto, _ = eval_probe.load_encoder_checkpoint(str(video_ckpt), device, which="auto")
    assert isinstance(loaded_auto, VideoViTEncoder)
    assert all(
        torch.equal(loaded_auto.state_dict()[k], target_vid.state_dict()[k])
        for k in target_vid.state_dict()
    )
    loaded_enc, _ = eval_probe.load_encoder_checkpoint(str(video_ckpt), device, which="encoder")
    assert all(
        torch.equal(loaded_enc.state_dict()[k], online_vid.state_dict()[k])
        for k in online_vid.state_dict()
    )

    # 2. End-to-end dispatch to cleanjepa.data.video.build_video_dataset.
    seen_cfgs: list[dict[str, object]] = []

    def fake_build_video_dataset(cfg):
        seen_cfgs.append(dict(cfg))
        seed = 0 if cfg["split"] == "train" else 100
        return eval_probe.SyntheticVideoClusterDataset(
            num_samples=16,
            num_frames=int(cfg["num_frames"]),
            img_size=int(cfg["img_size"]),
            num_classes=3,
            seed=seed,
        )

    fake_video = types.ModuleType("cleanjepa.data.video")
    fake_video.build_video_dataset = fake_build_video_dataset
    monkeypatch.setitem(sys.modules, "cleanjepa.data.video", fake_video)

    out_json = tmp_path / "video_folder_probe.json"
    eval_probe.main(
        [
            "--ckpt",
            str(video_ckpt),
            "--data",
            str(tmp_path / "clips"),
            "--data-source",
            "video_folder",
            "--frameskip",
            "2",
            "--probe",
            "attentive",
            "--attentive-epochs",
            "4",
            "--device",
            "cpu",
            "--out",
            str(out_json),
        ]
    )
    assert seen_cfgs == [
        {
            "source": "video_folder",
            "path": str(tmp_path / "clips"),
            "split": "train",
            "num_frames": 4,
            "frameskip": 2,
            "img_size": 16,
        },
        {
            "source": "video_folder",
            "path": str(tmp_path / "clips"),
            "split": "val",
            "num_frames": 4,
            "frameskip": 2,
            "img_size": 16,
        },
    ]
    parsed = json.loads(out_json.read_text())
    assert parsed["schema"] == SCHEMA
    assert parsed["data"]["num_classes"] == 3 and parsed["data"]["num_frames"] == 4
    assert "attentive_top1" in parsed["metrics"] and "random/attentive_top1" in parsed["metrics"]


def test_eval_probe_loads_flat_string_encoder_config_v2_bundle_and_ckpt(tmp_path):
    from cleanjepa import save_pretrained

    eval_probe = _load_recipe("eval_probe")
    device = torch.device("cpu")

    torch.manual_seed(0)
    enc = ViTEncoder(
        img_size=16,
        patch_size=8,
        embed_dim=24,
        depth=1,
        heads=2,
        use_cls_token=False,
        pos_embed_type="sincos",
        norm_eps=1e-6,
    )
    flat_cfg = {
        "encoder": "vit",
        "img_size": 16,
        "patch_size": 8,
        "embed_dim": 24,
        "depth": 1,
        "heads": 2,
        "use_cls_token": False,
        "pos_embed_type": "sincos",
        "norm_eps": 1e-6,
    }

    # 1. Real cleanjepa/v2 directory bundle whose inner config has string "encoder": "vit".
    bundle_dir = tmp_path / "flat_v2_bundle"
    save_pretrained(enc, bundle_dir, config=flat_cfg, kind="encoder")
    loaded, loaded_cfg = eval_probe.load_encoder_checkpoint(str(bundle_dir), device)
    assert loaded_cfg["encoder"] == "vit" and loaded_cfg["embed_dim"] == 24
    assert all(torch.equal(loaded.state_dict()[k], enc.state_dict()[k]) for k in enc.state_dict())
    rand_enc = eval_probe.make_random_baseline_encoder(loaded, loaded_cfg, device, seed=5)
    assert isinstance(rand_enc, ViTEncoder) and rand_enc.use_cls_token is False

    # 2. .pt checkpoint whose top-level "config" is also a flat mapping with "encoder": "vit".
    flat_ckpt = tmp_path / "flat_ckpt.pt"
    torch.save(
        {"format": "cleanjepa.pretrain_image/v1", "config": flat_cfg, "encoder": enc.state_dict()},
        flat_ckpt,
    )
    loaded_pt, loaded_pt_cfg = eval_probe.load_encoder_checkpoint(str(flat_ckpt), device)
    assert loaded_pt_cfg["encoder"] == "vit" and loaded_pt_cfg["embed_dim"] == 24
    assert all(
        torch.equal(loaded_pt.state_dict()[k], enc.state_dict()[k]) for k in enc.state_dict()
    )


def test_eval_dense_probe_matches_hand_computed_metrics():
    # Identity 1x1 head on one-hot patch features: the prediction is the patch's hot index. With
    # default BatchNorm running stats (mean 0, var 1) the eval-mode norm only divides by
    # sqrt(1 + eps), so a weight of sqrt(1 + eps) makes the head an exact identity.
    eps = 1e-5
    probe = DenseLinearProbe(embed_dim=3, num_outputs=3)
    with torch.no_grad():
        probe.head.weight.copy_(torch.eye(3).reshape(3, 3, 1, 1) * math.sqrt(1.0 + eps))
        probe.head.bias.zero_()

    pred_map = torch.tensor([[0, 1], [1, 1]])
    grids = torch.nn.functional.one_hot(pred_map, 3).float().unsqueeze(0) * 4.0  # (1, 2, 2, 3)
    masks = torch.tensor([[[0, 1], [0, 255]]])  # (1, 2, 2); one ignored pixel
    out = eval_dense_probe(probe, grids, masks, task="classification", ignore_index=255)
    # Valid pixels: (0,0) 0->0, (0,1) 1->1, (1,0) 0->1. Confusion [[1, 1], [0, 1]] over classes
    # {0, 1}: IoU_0 = 1 / 2, IoU_1 = 1 / 2. Class 2 never appears, so it is left out of the mean.
    assert out["pixel_acc"] == pytest.approx(100.0 * 2 / 3)
    assert out["miou"] == pytest.approx(50.0)
    logits = grids[0].reshape(4, 3)[:3]  # valid pixels in raster order
    ref_loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 0]))
    assert out["val_loss"] == pytest.approx(float(ref_loss), rel=1e-4)

    # Regression: head copies channel 0. Targets equal it (R^2 = 1, RMSE = 0), then shift by +1:
    # SSE = 4 * 1, SST = sum((x - 1.5)^2) = 5 over x = 0..3, so R^2 = 1 - 4 / 5 and RMSE = 1.
    reg = DenseLinearProbe(embed_dim=2, num_outputs=1)
    with torch.no_grad():
        reg.head.weight.copy_(torch.tensor([1.0, 0.0]).reshape(1, 2, 1, 1) * math.sqrt(1.0 + eps))
        reg.head.bias.zero_()
    values = torch.arange(4.0).reshape(1, 2, 2)
    reg_grids = torch.stack([values, torch.zeros_like(values)], dim=-1)  # (1, 2, 2, 2)
    exact = eval_dense_probe(reg, reg_grids, values, task="regression")
    assert exact["r2"] == pytest.approx(1.0, abs=1e-6)
    assert exact["rmse"] == pytest.approx(0.0, abs=1e-5)
    shifted = eval_dense_probe(reg, reg_grids, values + 1.0, task="regression")
    assert shifted["r2"] == pytest.approx(0.2, abs=1e-5)
    assert shifted["rmse"] == pytest.approx(1.0, abs=1e-5)
    assert shifted["val_loss"] == pytest.approx(1.0, abs=1e-5)


def _make_block_grids(num_samples: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """4x4 patch grids with one 2x2 block of class 1 or 2 on background 0, plus 16x16 masks."""
    gen = torch.Generator().manual_seed(seed)
    patch_labels = torch.zeros(num_samples, 4, 4, dtype=torch.long)
    for i in range(num_samples):
        r, c = (int(v) for v in torch.randint(0, 3, (2,), generator=gen))
        patch_labels[i, r : r + 2, c : c + 2] = 1 + i % 2
    feats = torch.nn.functional.one_hot(patch_labels, 8).float() * 2.0  # (N, 4, 4, 8)
    grids = feats + 0.3 * torch.randn(feats.shape, generator=gen)
    masks = patch_labels.repeat_interleave(4, dim=1).repeat_interleave(4, dim=2)  # (N, 16, 16)
    return grids, masks


def test_dense_probe_needs_spatial_patch_structure():
    tr_grids, tr_masks = _make_block_grids(32, seed=0)
    va_grids, va_masks = _make_block_grids(32, seed=1)
    # Spatially collapsed control: every patch carries the image's mean patch embedding.
    tr_flat = tr_grids.mean(dim=(1, 2), keepdim=True).expand_as(tr_grids)
    va_flat = va_grids.mean(dim=(1, 2), keepdim=True).expand_as(va_grids)
    kwargs = {"num_outputs": 3, "epochs": 15, "lr": 5e-2, "weight_decay": 0.0, "batch_size": 16}

    torch.manual_seed(123)
    before_rng = torch.get_rng_state().clone()
    probe = train_dense_probe(tr_grids, tr_masks, seed=3, **kwargs)
    assert torch.equal(before_rng, torch.get_rng_state())
    again = train_dense_probe(tr_grids, tr_masks, seed=3, **kwargs)
    for key, value in probe.state_dict().items():
        assert torch.equal(value, again.state_dict()[key])

    spatial = eval_dense_probe(probe, va_grids, va_masks)
    flat_probe = train_dense_probe(tr_flat, tr_masks, seed=3, **kwargs)
    flat = eval_dense_probe(flat_probe, va_flat, va_masks)
    # Bilinear upsampling only blurs the block corners, so the per-patch head is near perfect.
    assert spatial["pixel_acc"] > 95.0 and spatial["miou"] > 85.0
    # One prediction per image cannot localize a block covering 25% of it: the best constant
    # guess is background (75% pixel accuracy, IoU 0.75 / 0 / 0 -> mIoU 25%).
    assert flat["pixel_acc"] < 80.0 and flat["miou"] < 40.0
    assert spatial["miou"] - flat["miou"] > 45.0

    # Dense regression on the same layout: target is the class index as a float "depth" map.
    tr_depth, va_depth = tr_masks.float(), va_masks.float()
    reg_kwargs = {**kwargs, "num_outputs": 1, "task": "regression", "norm": "layernorm"}
    reg = eval_dense_probe(
        train_dense_probe(tr_grids, tr_depth, **reg_kwargs), va_grids, va_depth, task="regression"
    )
    reg_flat = eval_dense_probe(
        train_dense_probe(tr_flat, tr_depth, **reg_kwargs), va_flat, va_depth, task="regression"
    )
    assert reg["r2"] > 0.7 and reg_flat["r2"] < 0.1
    assert reg["rmse"] < reg_flat["rmse"]


def test_extract_patch_grids_image_and_video_encoders_stay_frozen():
    torch.manual_seed(0)
    img_enc = ViTEncoder(img_size=16, patch_size=4, embed_dim=12, depth=1, heads=3)
    images = torch.randn(6, 3, 16, 16)
    masks = torch.randint(0, 3, (6, 16, 16))
    loader = DataLoader(TensorDataset(images, masks), batch_size=4, shuffle=False)

    grids, out_masks = extract_patch_grids(img_enc, loader, device="cpu")
    assert grids.shape == (6, 4, 4, 12) and grids.dtype == torch.float32
    assert not grids.requires_grad
    assert torch.equal(out_masks, masks)
    with torch.no_grad():
        ref = img_enc.eval()(images, return_tokens="patches").reshape(6, 4, 4, 12)
    assert torch.allclose(grids, ref, atol=1e-5)

    # Video tubelet tokens (t, h, w) are averaged over the temporal grid.
    vid_enc = VideoViTEncoder(
        num_frames=4, img_size=16, patch_size=4, tubelet_size=2, embed_dim=12, depth=1, heads=3
    )
    clips = torch.randn(5, 3, 4, 16, 16)  # (B, C, T, H, W)
    vid_loader = DataLoader(TensorDataset(clips, masks[:5]), batch_size=2, shuffle=False)
    vid_grids, _ = extract_patch_grids(vid_enc, vid_loader, device="cpu")
    with torch.no_grad():
        ref_vid = vid_enc.eval()(clips).reshape(5, 2, 4, 4, 12).mean(dim=1)
    assert vid_grids.shape == (5, 4, 4, 12)
    assert torch.allclose(vid_grids, ref_vid, atol=1e-5)

    probe = train_dense_probe(grids, out_masks, num_outputs=3, epochs=2, batch_size=4)
    assert probe(grids).shape == (6, 3, 4, 4)
    assert probe(grids, out_size=(16, 16)).shape == (6, 3, 16, 16)
    for enc in (img_enc, vid_enc):
        assert all(p.grad is None for p in enc.parameters())


@pytest.mark.parametrize("video", [False, True])
def test_eval_probe_recipe_dense_synthetic_end_to_end(tmp_path, video):
    out_file = tmp_path / "dense.json"
    repo_root = Path(__file__).resolve().parents[1]
    data_flags = (
        ["--synthetic-video", "--num-frames", "4", "--tubelet-size", "2"]
        if video
        else ["--synthetic"]
    )
    cmd = [
        sys.executable,
        str(repo_root / "recipes" / "eval_probe.py"),
        *data_flags,
        "--probe",
        "dense",
        "--synthetic-train-samples",
        "24",
        "--synthetic-val-samples",
        "12",
        "--img-size",
        "16",
        "--patch-size",
        "4",
        "--embed-dim",
        "24",
        "--depth",
        "1",
        "--heads",
        "2",
        "--dense-epochs",
        "3",
        "--device",
        "cpu",
        "--out",
        str(out_file),
    ]
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr

    (res,) = load_results([out_file])
    assert res["schema"] == SCHEMA and res["kind"] == "eval_probe"
    assert res["config"]["probe"] == "dense"
    assert res["data"]["source"] == ("synthetic_dense_video" if video else "synthetic_dense")
    assert res["data"]["num_classes"] == 4
    metrics = res["metrics"]
    for prefix in ("", "random/"):
        for key in ("dense_pixel_acc", "dense_miou", "dense_val_loss", "effective_rank"):
            assert math.isfinite(metrics[f"{prefix}{key}"])
        assert 0.0 <= metrics[f"{prefix}dense_pixel_acc"] <= 100.0
        assert 0.0 <= metrics[f"{prefix}dense_miou"] <= 100.0
    assert "linear_top1" not in metrics


def test_eval_probe_refuses_train_and_val_sets_that_are_the_same_data(tmp_path):
    # A folder without split subfolders resolves both splits to itself, and HDF5 files have no splits.
    eval_probe = _load_recipe("eval_probe")
    check = eval_probe._check_distinct_splits
    folder = types.SimpleNamespace(data_source="imagefolder", data=str(tmp_path), val_data=None, train_split="train", val_split="val")
    train, val = types.SimpleNamespace(root=tmp_path / "train"), types.SimpleNamespace(root=tmp_path / "val")
    check(train, val, folder)
    with pytest.raises(SystemExit, match="--val-data"):
        check(types.SimpleNamespace(root=tmp_path), types.SimpleNamespace(root=tmp_path), folder)
    hdf5 = types.SimpleNamespace(data_source="hdf5", data="a.h5", val_data=None, train_split="train", val_split="val")
    with pytest.raises(SystemExit, match="--val-data"):
        check(object(), object(), hdf5)
    hdf5.val_data = "b.h5"
    check(object(), object(), hdf5)


@pytest.mark.parametrize("source", ["imagefolder", "video_folder"])
def test_eval_probe_keeps_training_labels_when_validation_omits_a_class(tmp_path, source):
    eval_probe = _load_recipe("eval_probe")
    is_video = source == "video_folder"
    shape = (2, 3, 8, 8) if is_video else (3, 8, 8)
    for split, cls in (("train", "cat"), ("train", "dog"), ("val", "dog")):
        folder = tmp_path / split / cls
        folder.mkdir(parents=True)
        torch.save(torch.zeros(shape, dtype=torch.uint8), folder / "example.pt")

    args = eval_probe.parse_args(["--data", str(tmp_path), "--data-source", source])
    train, val, _ = eval_probe._build_datasets(args, 8, 2, is_video)
    _, train_labels = next(iter(DataLoader(train, batch_size=2)))
    _, val_labels = next(iter(DataLoader(val, batch_size=1)))

    # Frozen features separate cat and dog perfectly. The held-out dog must keep label 1.
    features = torch.eye(2)
    metrics = knn_evaluate(features, train_labels, features[1:], val_labels, k=1)
    assert metrics["top1"] == 100.0

    (tmp_path / "val" / "dog").rename(tmp_path / "val" / "fox")
    with pytest.raises(SystemExit, match="Validation classes absent from training: fox"):
        eval_probe._build_datasets(args, 8, 2, is_video)


def test_eval_probe_dense_rejects_datasets_without_masks():
    eval_probe = _load_recipe("eval_probe")
    args = eval_probe.parse_args(["--probe", "dense", "--data", "/does/not/matter"])
    with pytest.raises(SystemExit, match="per-pixel masks"):
        eval_probe._build_datasets(args, img_size=16, num_frames=4, is_video=False)

    ds = eval_probe.SyntheticDenseDataset(num_samples=6, img_size=8, num_classes=3, seed=0)
    image, mask = ds[0]
    assert image.shape == (3, 8, 8) and image.dtype == torch.uint8
    assert mask.shape == (8, 8) and mask.dtype == torch.long
    # One 4x4 foreground square of a class in [1, 3) on background 0.
    assert int((mask > 0).sum()) == 16 and set(mask.unique().tolist()) <= {0, 1, 2}


def test_knn_zero_vote_top5_and_sparse_labels_and_dense_probe_guards():
    # Unseen class 1 with k=1 neighbor in class 5 receives zero votes and must score 0% top-5.
    tr_f = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    tr_y = torch.tensor([5, 9])
    te_f = torch.tensor([[1.0, 0.0]])
    res = knn_evaluate(tr_f, tr_y, te_f, torch.tensor([1]), k=1)
    assert res == {"top1": 0.0, "top5": 0.0}

    # Sparse large label IDs evaluate without allocating a giant (chunk, max_label + 1) matrix.
    sparse_res = knn_evaluate(
        tr_f, torch.tensor([10, 1_000_000]), tr_f, torch.tensor([10, 1_000_000]), k=1
    )
    assert sparse_res == {"top1": 100.0, "top5": 100.0}

    # train_dense_probe skips all-ignore_index minibatches (no NaN loss / corrupted weights).
    grids = torch.randn(4, 2, 2, 8)
    all_ignored = torch.full((4, 2, 2), -100, dtype=torch.long)
    probe = train_dense_probe(grids, all_ignored, num_outputs=3, epochs=2, batch_size=2, ignore_index=-100)
    assert all(torch.isfinite(p).all() for p in probe.parameters())
    # eval_dense_probe moves probe to the requested device and restores original device afterwards.
    valid_y = torch.zeros(4, 2, 2, dtype=torch.long)
    out = eval_dense_probe(probe, grids, valid_y, ignore_index=-100, device="cpu")
    assert math.isfinite(out["val_loss"]) and next(probe.parameters()).device.type == "cpu"
