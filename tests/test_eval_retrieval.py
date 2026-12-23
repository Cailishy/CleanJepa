"""Known-answer tests for `cleanjepa.retrieval` and e2e tests for `recipes/eval_retrieval.py`."""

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
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cleanjepa import ViTEncoder
from cleanjepa.accel import gpu_normalize_pixels
from cleanjepa.results import SCHEMA, load_results
from cleanjepa.retrieval import (
    extract_multimodal_features,
    retrieval_evaluate,
    zeroshot_evaluate,
)


def test_retrieval_evaluate_identity_scale_and_chunk_invariance():
    n, dim = 12, 16
    feats = torch.eye(dim)[:n]  # 12 mutually orthogonal unit vectors

    for chunk_size in (1, 5, 1024):
        out = retrieval_evaluate(feats, feats, ks=(1, 5, 10), chunk_size=chunk_size)
        assert out == {
            "i2t_r1": 100.0,
            "t2i_r1": 100.0,
            "i2t_r5": 100.0,
            "t2i_r5": 100.0,
            "i2t_r10": 100.0,
            "t2i_r10": 100.0,
            "i2t_medr": 1.0,
            "t2i_medr": 1.0,
        }

    # Cosine retrieval is invariant to positive per-modality rescaling.
    scaled = retrieval_evaluate(feats * 17.0, feats * 0.03, ks=(1, 5, 10))
    assert scaled["i2t_r1"] == 100.0 and scaled["t2i_r1"] == 100.0
    assert scaled["i2t_medr"] == 1.0 and scaled["t2i_medr"] == 1.0


def test_retrieval_evaluate_permuted_anti_aligned_exact_ranks_and_tie_safe():
    n = 6
    vis = torch.eye(n)

    # 1. Anti-aligned (txt = -vis): true pair has cos = -1, all 5 others have cos = 0 => rank = 6.
    anti = retrieval_evaluate(vis, -vis, ks=(1, 5, 6))
    assert anti["i2t_r1"] == 0.0 and anti["t2i_r1"] == 0.0
    assert anti["i2t_r5"] == 0.0 and anti["t2i_r5"] == 0.0
    assert anti["i2t_r6"] == 100.0 and anti["t2i_r6"] == 100.0
    assert anti["i2t_medr"] == 6.0 and anti["t2i_medr"] == 6.0

    # 2. Cyclic permutation on orthogonal vectors: true pair has cos = 0, one other has cos = 1,
    #    four others tie at cos = 0 => pessimistic tie-safe rank = 6.
    perm_txt = torch.roll(vis, shifts=1, dims=0)
    permuted = retrieval_evaluate(vis, perm_txt, ks=(1, 5, 6))
    assert permuted["i2t_r1"] == 0.0 and permuted["t2i_r1"] == 0.0
    assert permuted["i2t_medr"] == 6.0 and permuted["t2i_medr"] == 6.0

    # 3. Hand-computed non-tied ranks [1, 2, 3, 4] via known cosine matrix:
    #    Choose 4 distinct 2D angles so each query i gets exact i2t rank i+1 against fixed gallery.
    #    Even simpler: construct 4 queries in R^4 with distinct norms/cosines against identity txt:
    #    Row 0: [0.9, 0.3, 0.2, 0.1] -> diag is largest  (rank 1)
    #    Row 1: [0.9, 0.5, 0.2, 0.1] -> 1 larger         (rank 2)
    #    Row 2: [0.9, 0.7, 0.4, 0.1] -> 2 larger         (rank 3)
    #    Row 3: [0.9, 0.7, 0.5, 0.1] -> 3 larger         (rank 4)
    q = torch.tensor(
        [
            [0.9, 0.3, 0.2, 0.1],
            [0.9, 0.5, 0.2, 0.1],
            [0.9, 0.7, 0.4, 0.1],
            [0.9, 0.7, 0.5, 0.1],
        ],
        dtype=torch.float32,
    )
    g = torch.eye(4, dtype=torch.float32)
    # Normalization scales each row by a positive constant, preserving exact per-row orderings.
    res = retrieval_evaluate(q, g, ks=(1, 2, 3, 4), chunk_size=2)
    assert res["i2t_r1"] == pytest.approx(25.0)
    assert res["i2t_r2"] == pytest.approx(50.0)
    assert res["i2t_r3"] == pytest.approx(75.0)
    assert res["i2t_r4"] == pytest.approx(100.0)
    assert res["i2t_medr"] == pytest.approx(2.5)

    # 4. Collapsed constant embeddings: all N=8 pairs tie at cos = 1.0 => pessimistic rank = 8,
    #    so a collapsed model never gets fake R@1 or R@5 credit.
    const = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(8, 1)
    collapsed = retrieval_evaluate(const, const, ks=(1, 5, 8))
    assert collapsed["i2t_r1"] == 0.0 and collapsed["t2i_r1"] == 0.0
    assert collapsed["i2t_r5"] == 0.0 and collapsed["t2i_r5"] == 0.0
    assert collapsed["i2t_r8"] == 100.0 and collapsed["t2i_r8"] == 100.0
    assert collapsed["i2t_medr"] == 8.0 and collapsed["t2i_medr"] == 8.0


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_retrieval_rejects_nonfinite_features(bad):
    feats = torch.eye(3)
    invalid = feats.clone()
    invalid[-1, 0] = bad
    labels = torch.arange(3)

    for vis, text in ((invalid, feats), (feats, invalid)):
        with pytest.raises(ValueError, match="finite"):
            retrieval_evaluate(vis, text, chunk_size=2)
        with pytest.raises(ValueError, match="finite"):
            zeroshot_evaluate(vis, labels, text, chunk_size=2)


def test_zeroshot_evaluate_orthogonal_prototypes_hand_ranking_and_tie_safe():
    gen = torch.Generator().manual_seed(0)
    num_classes, dim = 6, 12
    protos = torch.eye(dim)[:num_classes]

    vis_list, label_list = [], []
    for cls in range(num_classes):
        vis_list.append(protos[cls] + 0.05 * torch.randn(5, dim, generator=gen))
        label_list.append(torch.full((5,), cls, dtype=torch.long))
    vis = torch.cat(vis_list)
    labels = torch.cat(label_list)

    for chunk_size in (1, 7, 1024):
        out = zeroshot_evaluate(vis, labels, protos, chunk_size=chunk_size)
        assert out == {"zeroshot_top1": 100.0, "zeroshot_top5": 100.0}

    # Hand-computed 6-class ranking: similarities to classes 0..5 are strictly decreasing.
    def unit_at_cos(c: float) -> list[float]:
        return [c, math.sqrt(1.0 - c * c)]

    six_protos = torch.tensor(
        [unit_at_cos(s) for s in (0.95, 0.90, 0.85, 0.80, 0.75, 0.50)], dtype=torch.float32
    )
    three_vis = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=torch.float32)
    # Ground-truth classes ranked 1st, 2nd, and 6th -> top1 = 1/3, top5 = 2/3.
    three_y = torch.tensor([0, 1, 5], dtype=torch.long)
    ranked = zeroshot_evaluate(three_vis, three_y, six_protos)
    assert ranked["zeroshot_top1"] == pytest.approx(100.0 / 3.0)
    assert ranked["zeroshot_top5"] == pytest.approx(200.0 / 3.0)

    # Exact tie-safety: identical prototypes give rank = 6 for all queries -> 0% top1 and 0% top5.
    tied_protos = torch.tensor([[1.0, 0.0]]).repeat(6, 1)
    tied = zeroshot_evaluate(three_vis, three_y, tied_protos)
    assert tied == {"zeroshot_top1": 0.0, "zeroshot_top5": 0.0}


def test_extract_multimodal_features_predictor_eval_mode_and_bf16():
    class _StubMultimodal(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.vision_encoder = ViTEncoder(
                img_size=16, patch_size=8, embed_dim=16, depth=1, heads=2, dropout=0.5
            )
            self.vis_head = nn.Linear(16, 12)
            self.pred_head = nn.Linear(16, 12)
            self.txt_embed = nn.Embedding(32, 12, padding_idx=0)
            self.drop = nn.Dropout(0.5)

        def encode_vision_tokens(self, x: torch.Tensor) -> torch.Tensor:
            return self.vision_encoder(x, return_tokens="patches")

        def encode_vision(self, x: torch.Tensor) -> torch.Tensor:
            return self.vis_head(self.drop(self.encode_vision_tokens(x).mean(dim=1)))

        def predict_text_from_vision(self, vis_tokens: torch.Tensor) -> torch.Tensor:
            return self.pred_head(self.drop(vis_tokens.mean(dim=1)))

        def encode_text(
            self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
        ) -> torch.Tensor:
            emb = self.drop(self.txt_embed(input_ids))
            w = attention_mask.to(dtype=emb.dtype).unsqueeze(-1)
            return (emb * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)

    torch.manual_seed(0)
    model = _StubMultimodal()
    model.train()

    imgs = torch.randint(0, 256, (6, 3, 16, 16), dtype=torch.uint8)
    ids = torch.randint(1, 32, (6, 5), dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 0, 0]] * 6, dtype=torch.long)
    labels = torch.arange(6, dtype=torch.long) % 3
    loader = DataLoader(TensorDataset(imgs, ids, mask, labels), batch_size=3, shuffle=False)

    vis_pred, txt_f, out_y = extract_multimodal_features(
        model, loader, device="cpu", amp="none", use_predictor=True
    )
    assert model.training is True  # eval_mode restored
    assert vis_pred.shape == (6, 12) and txt_f.shape == (6, 12)
    assert vis_pred.dtype == torch.float32 and txt_f.dtype == torch.float32
    assert torch.equal(out_y, labels)

    # Exact numerical match against manual eval forward pass.
    norm_px = gpu_normalize_pixels(imgs, img_size=16)
    with torch.no_grad():
        model.eval()
        ref_pred = model.predict_text_from_vision(model.encode_vision_tokens(norm_px))
        ref_vis = model.encode_vision(norm_px)
        ref_txt = model.encode_text(ids, attention_mask=mask)
        model.train()
    assert torch.allclose(vis_pred, ref_pred, atol=1e-5)
    assert torch.allclose(txt_f, ref_txt, atol=1e-5)

    # use_predictor=False extracts direct encode_vision embeddings.
    vis_direct, _, _ = extract_multimodal_features(
        model, loader, device="cpu", use_predictor=False
    )
    assert torch.allclose(vis_direct, ref_vis, atol=1e-5)

    # Mapping batches without labels default labels to -1, and CPU bf16 returns FP32 close to ref.
    map_batches = [{"image": imgs, "input_ids": ids, "attention_mask": mask}]
    bf16_v, bf16_t, no_lbl = extract_multimodal_features(
        model, map_batches, device="cpu", amp="bf16", use_predictor=True
    )
    assert bf16_v.dtype == torch.float32 and bf16_t.dtype == torch.float32
    assert torch.all(no_lbl == -1)
    assert torch.allclose(bf16_v, ref_pred, atol=5e-2, rtol=5e-2)


def test_eval_retrieval_recipe_synthetic_end_to_end(tmp_path):
    out_file = tmp_path / "retrieval_result.json"
    repo_root = Path(__file__).resolve().parents[1]
    cmd = [
        sys.executable,
        str(repo_root / "recipes" / "eval_retrieval.py"),
        "--synthetic",
        "--synthetic-classes",
        "6",
        "--synthetic-samples",
        "24",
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
        "--vocab-size",
        "256",
        "--max-length",
        "12",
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
    assert out_file.is_file()

    loaded = load_results([out_file])
    assert len(loaded) == 1
    res = loaded[0]
    assert res["schema"] == SCHEMA
    assert res["kind"] == "eval_retrieval"
    assert res["data"]["source"] == "synthetic"
    assert res["data"]["num_classes"] == 6

    metrics = res["metrics"]
    for prefix in ("", "random/"):
        for key in (
            "i2t_r1",
            "i2t_r5",
            "i2t_r10",
            "t2i_r1",
            "t2i_r5",
            "t2i_r10",
            "i2t_medr",
            "t2i_medr",
            "zeroshot_top1",
            "zeroshot_top5",
            "vis_effective_rank",
            "txt_effective_rank",
        ):
            full_key = f"{prefix}{key}"
            assert full_key in metrics, f"missing {full_key}"
            assert math.isfinite(metrics[full_key])
    assert 0.0 <= metrics["i2t_r1"] <= 100.0
    assert 0.0 <= metrics["random/i2t_r1"] <= 100.0
    assert 0.0 <= metrics["zeroshot_top1"] <= 100.0
    assert 0.0 <= metrics["random/zeroshot_top1"] <= 100.0


def test_eval_retrieval_loads_checkpoint_and_dispatches_build_multimodal_dataset(
    monkeypatch, tmp_path
):
    eval_retrieval = _load_recipe("eval_retrieval")
    device = torch.device("cpu")

    class _FakeTextEncoder(nn.Module):
        def __init__(
            self,
            vocab_size=256,
            max_seq_len=12,
            embed_dim=16,
            depth=1,
            heads=2,
            norm_eps=1e-6,
            pad_token_id=0,
        ) -> None:
            super().__init__()
            self.embed_dim = embed_dim
            self.emb = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_token_id)

        def forward(self, input_ids, attention_mask=None):
            x = self.emb(input_ids)
            w = attention_mask.to(dtype=x.dtype).unsqueeze(-1)
            return (x * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)

    class _FakeMultimodalJEPA(nn.Module):
        def __init__(
            self,
            vision_encoder,
            text_encoder,
            latent_dim=16,
            pred_dim=16,
            pred_depth=1,
            pred_heads=2,
            projector_hidden=32,
            relu_out=False,
            norm_eps=1e-6,
        ) -> None:
            super().__init__()
            self.vision_encoder = vision_encoder
            self.text_encoder = text_encoder
            self.latent_dim = latent_dim
            self.v2t = nn.Linear(vision_encoder.embed_dim, latent_dim)
            self.t_proj = nn.Linear(text_encoder.embed_dim, latent_dim)

        def encode_vision_tokens(self, x):
            return self.vision_encoder(x, return_tokens="patches")

        def encode_vision(self, x):
            return self.v2t(self.encode_vision_tokens(x).mean(dim=1))

        def predict_text_from_vision(self, vis_tokens):
            return self.v2t(vis_tokens.mean(dim=1))

        def encode_text(self, input_ids, attention_mask=None):
            return self.t_proj(self.text_encoder(input_ids, attention_mask=attention_mask))

    fake_mm_mod = types.ModuleType("cleanjepa.models.multimodal")
    fake_mm_mod.TextTransformerEncoder = _FakeTextEncoder
    fake_mm_mod.MultimodalJEPA = _FakeMultimodalJEPA
    monkeypatch.setitem(sys.modules, "cleanjepa.models.multimodal", fake_mm_mod)

    from cleanjepa.data.multimodal import SimpleHashTokenizer, SyntheticMultimodalDataset

    seen_cfgs: list[dict[str, object]] = []

    def fake_build_multimodal_dataset(cfg):
        seen_cfgs.append(dict(cfg))
        return SyntheticMultimodalDataset(
            num_samples=16,
            img_size=int(cfg["img_size"]),
            num_classes=4,
            max_length=12,
            tokenizer=cfg["tokenizer"],
            seed=0,
        )

    fake_mm_data = types.ModuleType("cleanjepa.data.multimodal")
    fake_mm_data.SimpleHashTokenizer = SimpleHashTokenizer
    fake_mm_data.HFTokenizerAdapter = SimpleHashTokenizer
    fake_mm_data.build_multimodal_dataset = fake_build_multimodal_dataset
    monkeypatch.setitem(sys.modules, "cleanjepa.data.multimodal", fake_mm_data)

    cfg = {
        "encoder": {
            "name": "vit",
            "img_size": 16,
            "patch_size": 8,
            "embed_dim": 16,
            "depth": 1,
            "heads": 2,
        },
        "predictor": {
            "pred_dim": 16,
            "depth": 1,
            "heads": 2,
            "mlp_dim": 32,
            "extra": {
                "latent_dim": 16,
                "text_vocab_size": 256,
                "text_max_seq_len": 12,
                "text_embed_dim": 16,
                "text_depth": 1,
                "text_heads": 2,
                "text_pad_token_id": 0,
            },
        },
        "objective": {"name": "ema"},
    }
    tok_cfg = {"type": "simple_hash", "vocab_size": 256, "max_length": 12, "pad_token_id": 0}

    torch.manual_seed(1)
    online = eval_retrieval._build_multimodal_from_config(cfg, tok_cfg)
    torch.manual_seed(2)
    target = eval_retrieval._build_multimodal_from_config(cfg, tok_cfg)

    ckpt_path = tmp_path / "mm_epoch_01.pt"
    torch.save(
        {
            "format": "cleanjepa.pretrain_multimodal/v1",
            "config": cfg,
            "model": online.state_dict(),
            "target": target.state_dict(),
            "tokenizer": tok_cfg,
        },
        ckpt_path,
    )

    loaded_auto, _, _ = eval_retrieval.load_multimodal_checkpoint(
        str(ckpt_path), device, which="auto"
    )
    assert all(
        torch.equal(loaded_auto.state_dict()[k], online.state_dict()[k])
        for k in online.state_dict()
    )
    loaded_tgt, _, _ = eval_retrieval.load_multimodal_checkpoint(
        str(ckpt_path), device, which="target"
    )
    assert all(
        torch.equal(loaded_tgt.state_dict()[k], target.state_dict()[k])
        for k in target.state_dict()
    )

    out_json = tmp_path / "ckpt_retrieval.json"
    eval_retrieval.main(
        [
            "--ckpt",
            str(ckpt_path),
            "--data",
            str(tmp_path / "val.jsonl"),
            "--data-source",
            "jsonl",
            "--device",
            "cpu",
            "--ks",
            "5,10",
            "--out",
            str(out_json),
        ]
    )
    assert len(seen_cfgs) == 1
    assert seen_cfgs[0]["source"] == "jsonl"
    assert seen_cfgs[0]["path"] == str(tmp_path / "val.jsonl")
    assert seen_cfgs[0]["img_size"] == 16
    parsed = json.loads(out_json.read_text())
    assert parsed["schema"] == SCHEMA and parsed["kind"] == "eval_retrieval"
    # Without k = 1 the summary line reports the smallest requested cutoff.
    assert "i2t_r5" in parsed["metrics"] and "random/i2t_r10" in parsed["metrics"]
    assert "i2t_r1" not in parsed["metrics"]
    assert "zeroshot_top1" in parsed["metrics"] and "random/zeroshot_top1" in parsed["metrics"]


def test_eval_retrieval_builds_video_jsonl_dataset(tmp_path):
    eval_retrieval = _load_recipe("eval_retrieval")
    from cleanjepa.data.multimodal import SimpleHashTokenizer
    from cleanjepa.data.video import SyntheticVideoDataset

    clips = SyntheticVideoDataset(num_samples=3, num_frames=4, img_size=16, num_classes=2, seed=0)
    records = []
    for i in range(len(clips)):
        clip, label = clips[i]
        path = tmp_path / f"clip_{i}.pt"
        torch.save(clip, path)
        records.append({"video": path.name, "text": f"motion {label}", "label": label})
    manifest = tmp_path / "pairs.jsonl"
    manifest.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")

    args = eval_retrieval.parse_args(
        ["--data", str(manifest), "--data-source", "video_jsonl", "--batch-size", "2"]
    )
    tokenizer = SimpleHashTokenizer(vocab_size=128, max_length=8)
    dataset, data_meta, prompts = eval_retrieval._build_eval_dataset(
        args, img_size=16, num_frames=4, tokenizer=tokenizer
    )
    assert prompts is None
    assert data_meta["source"] == "video_jsonl"
    assert data_meta["video"] is True and data_meta["num_frames"] == 4
    clip, ids, mask, label = dataset[0]
    assert clip.shape == (4, 3, 16, 16) and clip.dtype == torch.uint8
    assert ids.shape == (8,) and mask.shape == (8,) and label == records[0]["label"]


def test_eval_retrieval_recipe_synthetic_video_end_to_end(tmp_path):
    out_file = tmp_path / "video_retrieval_result.json"
    repo_root = Path(__file__).resolve().parents[1]
    cmd = [
        sys.executable,
        str(repo_root / "recipes" / "eval_retrieval.py"),
        "--synthetic-video",
        "--synthetic-classes",
        "4",
        "--synthetic-samples",
        "16",
        "--img-size",
        "16",
        "--patch-size",
        "8",
        "--num-frames",
        "4",
        "--tubelet-size",
        "2",
        "--embed-dim",
        "16",
        "--depth",
        "1",
        "--heads",
        "4",
        "--vocab-size",
        "128",
        "--max-length",
        "8",
        "--batch-size",
        "8",
        "--device",
        "cpu",
        "--seed",
        "0",
        "--out",
        str(out_file),
    ]
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr
    result = load_results([out_file])[0]
    assert result["data"]["source"] == "synthetic_video"
    assert result["data"]["video"] is True and result["data"]["num_frames"] == 4
    assert result["config"]["video"] is True and result["config"]["num_frames"] == 4
    metrics = result["metrics"]
    for prefix in ("", "random/"):
        for key in (
            "i2t_r1",
            "i2t_r5",
            "i2t_r10",
            "t2i_r1",
            "t2i_r5",
            "t2i_r10",
            "i2t_medr",
            "t2i_medr",
            "zeroshot_top1",
            "zeroshot_top5",
            "vis_effective_rank",
            "txt_effective_rank",
        ):
            assert math.isfinite(metrics[f"{prefix}{key}"])
