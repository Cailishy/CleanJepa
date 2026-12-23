"""Known-answer tests for `cleanjepa.models.multimodal` (VL-JEPA multimodal primitives)."""

from __future__ import annotations

import pytest
import torch

from cleanjepa.configs import PredictorConfig
from cleanjepa.models import (
    PREDICTORS,
    VideoViTEncoder,
    ViTEncoder,
    build_predictor,
)
from cleanjepa.models.multimodal import (
    CrossModalPredictor,
    MultimodalJEPA,
    TextTransformerEncoder,
)


def test_text_transformer_encoder_strict_padding_isolation_and_zero_grad():
    torch.manual_seed(0)
    enc = TextTransformerEncoder(
        vocab_size=64,
        max_seq_len=16,
        embed_dim=32,
        depth=2,
        heads=4,
        norm_eps=1e-6,
        pad_token_id=0,
    ).eval()

    # norm_eps propagates to all LayerNorm layers (2 per block + final norm).
    lns = [m.eps for m in enc.modules() if isinstance(m, torch.nn.LayerNorm)]
    assert len(lns) == 5 and all(e == 1e-6 for e in lns)

    # Row 0: 3 valid tokens + 3 pads; Row 1: 5 valid + 1 pad; Row 2: all-pad edge case.
    ids_a = torch.tensor(
        [
            [5, 8, 12, 0, 0, 0],
            [3, 7, 9, 11, 14, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    mask = torch.tensor(
        [
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 0],
            [0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    # Put non-zero token IDs (40..55, never used in valid positions) into masked slots.
    ids_b = torch.tensor(
        [
            [5, 8, 12, 41, 42, 43],
            [3, 7, 9, 11, 14, 44],
            [45, 46, 47, 48, 49, 50],
        ],
        dtype=torch.long,
    )

    with torch.no_grad():
        pool_a = enc(ids_a, attention_mask=mask, return_tokens="pool")
        pool_b = enc(ids_b, attention_mask=mask, return_tokens="pool")
        tok_a = enc(ids_a, attention_mask=mask, return_tokens="tokens")
        tok_b = enc(ids_b, attention_mask=mask, return_tokens="tokens")
        pool_inferred = enc(ids_a, attention_mask=None, return_tokens="pool")

    assert pool_a.shape == (3, 32) and tok_a.shape == (3, 6, 32)
    assert torch.isfinite(pool_a).all() and torch.isfinite(tok_a).all()
    # Exact 0.0 difference when masked positions change.
    assert torch.equal(pool_a, pool_b)
    assert torch.equal(tok_a, tok_b)
    assert torch.equal(pool_a, pool_inferred)
    # Padded positions and all-pad row are exact zeros.
    assert torch.equal(tok_a[0, 3:], torch.zeros(3, 32))
    assert torch.equal(pool_a[2], torch.zeros(32))

    # Sanity check: changing a valid token DOES change the output.
    ids_changed = ids_a.clone()
    ids_changed[0, 1] = 20
    with torch.no_grad():
        assert not torch.allclose(enc(ids_changed, mask), pool_a, atol=1e-4)

    # Zero gradient on embeddings of token IDs appearing only at masked positions.
    enc.train()
    enc.zero_grad(set_to_none=True)
    enc(ids_b, attention_mask=mask).pow(2).mean().backward()
    emb_grad = enc.token_embed.weight.grad
    assert emb_grad is not None and torch.isfinite(emb_grad).all()
    assert torch.equal(emb_grad[41:51], torch.zeros(10, 32))
    assert emb_grad[5].abs().sum().item() > 0.0


def test_cross_modal_predictor_mask_isolation_queries_and_registry():
    torch.manual_seed(0)
    pred = CrossModalPredictor(
        context_dim=24,
        target_dim=16,
        pred_dim=32,
        depth=2,
        heads=4,
        num_query_tokens=1,
        norm_eps=1e-6,
    ).eval()

    ctx = torch.randn(2, 5, 24)
    ctx_mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)
    ctx_perturbed = ctx.clone()
    ctx_perturbed[0, 3:] += 100.0
    ctx_perturbed[1, 2:] -= 75.0

    with torch.no_grad():
        out_a = pred(ctx, context_mask=ctx_mask)
        out_b = pred(ctx_perturbed, context_mask=ctx_mask)
        out_q = pred(ctx, context_mask=ctx_mask, return_queries=True)
    assert out_a.shape == (2, 16) and out_q.shape == (2, 1, 16)
    assert torch.equal(out_a, out_b)
    assert torch.equal(out_a, out_q.squeeze(1))

    # Changing a valid context token changes output; masked positions receive exact zero gradient.
    ctx_grad_in = ctx.clone().requires_grad_(True)
    pred(ctx_grad_in, context_mask=ctx_mask).sum().backward()
    assert ctx_grad_in.grad is not None
    assert torch.equal(ctx_grad_in.grad[0, 3:], torch.zeros(2, 24))
    assert torch.equal(ctx_grad_in.grad[1, 2:], torch.zeros(3, 24))
    assert ctx_grad_in.grad[0, :3].abs().sum().item() > 0.0

    # 2D context auto-unsqueezes, and multi-query returns (B, Q, Dt).
    assert pred(torch.randn(2, 24)).shape == (2, 16)
    pred_multi = CrossModalPredictor(24, 16, pred_dim=32, depth=1, heads=4, num_query_tokens=3)
    assert pred_multi(ctx, context_mask=ctx_mask).shape == (2, 3, 16)

    # Registered in PREDICTORS and constructible via build_predictor.
    assert "cross_modal" in PREDICTORS
    built = build_predictor(
        PredictorConfig(
            name="cross_modal",
            embed_dim=24,
            pred_dim=32,
            depth=2,
            heads=4,
            extra={"target_dim": 16, "num_query_tokens": 2, "norm_eps": 1e-6},
        )
    )
    assert isinstance(built, CrossModalPredictor)
    assert built.context_dim == 24 and built.target_dim == 16 and built.num_query_tokens == 2


def test_multimodal_jepa_image_and_video_bidirectional_and_bf16():
    torch.manual_seed(0)
    vis_img = ViTEncoder(
        img_size=28,
        patch_size=7,
        embed_dim=32,
        depth=2,
        heads=4,
        use_cls_token=False,
        pos_embed_type="sincos",
        norm_eps=1e-6,
    )
    txt_enc = TextTransformerEncoder(
        vocab_size=64, max_seq_len=12, embed_dim=24, depth=2, heads=4
    )
    model = MultimodalJEPA(
        vis_img,
        txt_enc,
        latent_dim=16,
        pred_dim=24,
        pred_depth=2,
        pred_heads=4,
        projector_hidden=32,
        relu_out=True,
    )

    images = torch.randn(4, 3, 28, 28)
    ids = torch.tensor(
        [
            [1, 5, 9, 2, 0, 0],
            [1, 4, 8, 12, 2, 0],
            [1, 3, 2, 0, 0, 0],
            [1, 7, 11, 15, 19, 2],
        ],
        dtype=torch.long,
    )
    mask = (ids != 0).long()

    out = model(images, ids, attention_mask=mask)
    for key in ("z_vis", "z_txt", "pred_txt", "pred_vis"):
        assert out[key].shape == (4, 16) and torch.isfinite(out[key]).all()
    # relu_out=True guarantees non-negative projected latents for RDMReg.
    assert (out["z_vis"] >= 0.0).all() and (out["z_txt"] >= 0.0).all()

    # Bidirectional gradient flow across both vision and text encoders + predictors + projectors.
    loss = (
        (out["pred_txt"] - out["z_txt"]).pow(2).mean()
        + (out["pred_vis"] - out["z_vis"]).pow(2).mean()
    )
    loss.backward()
    for name, mod in (
        ("vision_encoder", model.vision_encoder),
        ("text_encoder", model.text_encoder),
        ("vision_projector", model.vision_projector),
        ("text_projector", model.text_projector),
        ("vision_to_text", model.vision_to_text),
        ("text_to_vision", model.text_to_vision),
    ):
        grad_norm = sum(
            p.grad.abs().sum().item() for p in mod.parameters() if p.grad is not None
        )
        assert grad_norm > 0.0, f"Expected non-zero gradients in {name}"

    # Padding invariance end-to-end through MultimodalJEPA in eval mode.
    model.eval()
    ids_pad_perturbed = ids.clone()
    ids_pad_perturbed[mask == 0] = 55
    with torch.no_grad():
        out_a = model(images, ids, attention_mask=mask)
        out_b = model(images, ids_pad_perturbed, attention_mask=mask)
    assert torch.equal(out_a["z_txt"], out_b["z_txt"])
    assert torch.equal(out_a["pred_vis"], out_b["pred_vis"])

    # 5D video support: VideoViTEncoder accepts both (B, C, T, H, W) and (B, T, C, H, W).
    vis_vid = VideoViTEncoder(
        num_frames=4,
        img_size=28,
        patch_size=7,
        tubelet_size=2,
        embed_dim=32,
        depth=1,
        heads=4,
        pos_embed_type="sincos",
        norm_eps=1e-6,
    )
    vid_model = MultimodalJEPA(
        vis_vid,
        TextTransformerEncoder(vocab_size=64, max_seq_len=12, embed_dim=24, depth=1, heads=4),
        latent_dim=16,
        pred_dim=24,
        pred_depth=1,
        pred_heads=4,
        projector_hidden=32,
    ).eval()
    vid_bcthw = torch.randn(2, 3, 4, 28, 28)
    vid_btchw = vid_bcthw.permute(0, 2, 1, 3, 4).contiguous()
    with torch.no_grad():
        o1 = vid_model(vid_bcthw, ids[:2], mask[:2])
        o2 = vid_model(vid_btchw, ids[:2], mask[:2])
    for key in ("z_vis", "z_txt", "pred_txt", "pred_vis"):
        assert o1[key].shape == (2, 16) and torch.equal(o1[key], o2[key])

    # BF16 autocast safety (PyTorch 2.1 CPU-compatible bfloat16).
    vid_model.train()
    vid_model.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        bf16_out = vid_model(vid_bcthw, ids[:2], mask[:2])
        bf16_loss = (
            (bf16_out["pred_txt"].float() - bf16_out["z_txt"].float()).pow(2).mean()
            + (bf16_out["pred_vis"].float() - bf16_out["z_vis"].float()).pow(2).mean()
        )
    assert torch.isfinite(bf16_loss)
    bf16_loss.backward()
    assert vid_model.vision_encoder.tubelet_embed.weight.grad is not None
    assert torch.isfinite(vid_model.vision_encoder.tubelet_embed.weight.grad).all()

    # Input validation guards.
    with pytest.raises(ValueError, match="Sequence length"):
        txt_enc(torch.ones(1, 20, dtype=torch.long))
    with pytest.raises(ValueError, match="4D"):
        model.encode_vision(vid_bcthw)
    with pytest.raises(ValueError, match="5D"):
        vid_model.encode_vision(images)


def test_multimodal_external_text_encoders_and_cross_modal_builder() -> None:
    from cleanjepa.models.multimodal import _build_cross_modal

    # _build_cross_modal must not require embed_dim when context_dim is supplied.
    cm = _build_cross_modal({"context_dim": 16, "target_dim": 12, "pred_dim": 16, "depth": 1, "heads": 2})
    assert cm.in_proj.in_features == 16 and cm.out_proj.out_features == 12

    vis = ViTEncoder(img_size=16, patch_size=8, embed_dim=16, depth=1, heads=2)

    # 2D external text encoder: forward drops token-length attention_mask cleanly.
    class _Ext2DText(torch.nn.Module):
        embed_dim = 16

        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(4, 16)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
            return self.proj(input_ids.float())

    mm2d = MultimodalJEPA(vis, _Ext2DText(), latent_dim=16, pred_dim=16, pred_depth=1, pred_heads=2, projector_hidden=32)
    out2d = mm2d(torch.randn(2, 3, 16, 16), torch.ones(2, 4, dtype=torch.long), attention_mask=torch.ones(2, 4, dtype=torch.long))
    assert out2d["pred_vis"].shape == (2, 16) and torch.isfinite(out2d["pred_vis"]).all()

    # 3D external text encoder: encode_text pools over valid (unmasked) tokens only.
    class _Ext3DText(torch.nn.Module):
        embed_dim = 16

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
            # First token is all 1.0, trailing pad tokens are 100.0.
            x = torch.full((input_ids.size(0), input_ids.size(1), 16), 100.0)
            x[:, 0] = 1.0
            return x

    mm3d = MultimodalJEPA(vis, _Ext3DText(), latent_dim=16, pred_dim=16, pred_depth=1, pred_heads=2, projector_hidden=32).eval()
    mask = torch.tensor([[1, 0, 0, 0], [1, 0, 0, 0]], dtype=torch.long)
    z_masked = mm3d.encode_text(torch.ones(2, 4, dtype=torch.long), attention_mask=mask)
    z_clean = mm3d.text_projector(torch.ones(2, 16))
    torch.testing.assert_close(z_masked, z_clean, atol=1e-6, rtol=1e-6)
