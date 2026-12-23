"""Known-answer CPU tests for `cleanjepa.masking` (2D/3D multi-block & multi-view)."""

from __future__ import annotations

import pytest
import torch

from cleanjepa.configs import MaskingConfig, TrainConfig, load_config
from cleanjepa.masking import (
    MASKERS,
    MultiBlock2DMasker,
    MultiBlock3DMasker,
    MultiViewGenerator,
    build_masker,
    list_maskers,
    register_masker,
)
from cleanjepa.models import MaskedPredictor, VideoViTEncoder, ViTEncoder


@pytest.mark.parametrize("grid_size", [14, 8, (6, 10), 4])
def test_multiblock_2d_exact_disjointness_bounds_and_block_geometry(
    grid_size: int | tuple[int, int],
) -> None:
    masker = MultiBlock2DMasker(grid_size=grid_size, num_targets=4, min_keep=4)
    h, w = (grid_size, grid_size) if isinstance(grid_size, int) else grid_size
    num_patches = h * w

    for seed in range(5):
        gen = torch.Generator().manual_seed(seed)
        ctx, blocks = masker(batch_size=4, generator=gen, return_blocks=True)

        assert ctx.dtype == torch.long
        assert ctx.ndim == 2 and ctx.shape[0] == 4
        assert len(blocks) == 4
        block_len = blocks[0].shape[1]
        for blk in blocks:
            assert blk.dtype == torch.long
            assert blk.shape == (4, block_len)

        # Verify each sample's context and union of target blocks are strictly disjoint.
        tgt_cat = torch.cat(blocks, dim=1)
        for b in range(4):
            ctx_list = ctx[b].tolist()
            tgt_list = tgt_cat[b].tolist()
            assert ctx_list == sorted(set(ctx_list)), "context indices must be sorted and unique"
            assert set(ctx_list).isdisjoint(set(tgt_list)), "context and targets must be disjoint"
            assert all(0 <= idx < num_patches for idx in ctx_list)
            assert all(0 <= idx < num_patches for idx in tgt_list)

            # Verify each target block is a contiguous 2D rectangle on the (h, w) grid.
            for blk in blocks:
                rows = [idx // w for idx in blk[b].tolist()]
                cols = [idx % w for idx in blk[b].tolist()]
                bh = max(rows) - min(rows) + 1
                bw = max(cols) - min(cols) + 1
                assert bh * bw == block_len
                expected = [
                    r * w + c
                    for r in range(min(rows), max(rows) + 1)
                    for c in range(min(cols), max(cols) + 1)
                ]
                assert blk[b].tolist() == expected


def test_multiblock_2d_reproducibility_and_concat_equivalence() -> None:
    masker = MultiBlock2DMasker(grid_size=14, num_targets=4, min_keep=10)

    ctx_a, tgt_a = masker(batch_size=6, generator=torch.Generator().manual_seed(123))
    ctx_b, tgt_b = masker(batch_size=6, generator=torch.Generator().manual_seed(123))
    ctx_c, blocks_c = masker(
        batch_size=6, generator=torch.Generator().manual_seed(123), return_blocks=True
    )
    ctx_d, tgt_d = masker(batch_size=6, generator=torch.Generator().manual_seed(456))

    assert torch.equal(ctx_a, ctx_b)
    assert torch.equal(tgt_a, tgt_b)
    assert torch.equal(ctx_a, ctx_c)
    assert torch.equal(tgt_a, torch.cat(blocks_c, dim=1))
    assert not (torch.equal(ctx_a, ctx_d) and torch.equal(tgt_a, tgt_d))


def test_multiblock_2d_fixed_batch_shapes_compile_friendly() -> None:
    # Both fixed_context_len and fixed_target_len keep shapes strictly constant across steps.
    for grid, ctx_len, tgt_len, k in [(14, 64, 30, 4), (14, 64, 29, 4), (4, 4, 2, 4)]:
        masker = MultiBlock2DMasker(
            grid_size=grid,
            num_targets=k,
            fixed_context_len=ctx_len,
            fixed_target_len=tgt_len,
            min_keep=ctx_len,
        )
        gen = torch.Generator().manual_seed(7)
        for _ in range(15):
            ctx, blocks = masker(batch_size=8, generator=gen, return_blocks=True)
            assert ctx.shape == (8, ctx_len)
            assert len(blocks) == k
            assert all(blk.shape == (8, tgt_len) for blk in blocks)
            tgt_cat = torch.cat(blocks, dim=1)
            for b in range(8):
                assert set(ctx[b].tolist()).isdisjoint(set(tgt_cat[b].tolist()))

    # Also verified through build_masker via both overrides and MaskingConfig.extra
    m_over = build_masker(
        MaskingConfig(name="multiblock_2d"),
        grid_size=14,
        fixed_context_len=64,
        fixed_target_len=30,
    )
    assert m_over.fixed_context_len == 64 and m_over.fixed_target_len == 30
    m_extra = build_masker(
        MaskingConfig(
            name="multiblock_2d",
            extra={"grid_size": 14, "fixed_context_len": 48, "fixed_target_len": 24},
        )
    )
    ctx_e, tgt_e = m_extra(4, generator=torch.Generator().manual_seed(3))
    assert ctx_e.shape == (4, 48) and tgt_e.shape == (4, 4 * 24)


def test_multiblock_2d_end_to_end_with_vit_and_masked_predictor() -> None:
    enc = ViTEncoder(img_size=32, patch_size=4, embed_dim=32, depth=1, heads=2, use_cls_token=False)
    pred = MaskedPredictor(num_tokens=enc.num_patches, enc_dim=32, pred_dim=16, depth=1, heads=2)
    masker = MultiBlock2DMasker(grid_size=enc.grid_size, num_targets=4, min_keep=4)

    pixels = torch.randn(3, 3, 32, 32)
    ctx_idx, tgt_idx = masker(3, generator=torch.Generator().manual_seed(0))
    ctx_tokens = enc(pixels, mask_indices=ctx_idx, return_tokens="patches")
    pred_tokens = pred(ctx_tokens, ctx_idx, tgt_idx)
    assert pred_tokens.shape == (3, tgt_idx.shape[1], 32)
    assert torch.isfinite(pred_tokens).all()


def test_multiblock_3d_known_answer_tubelet_disjointness_and_reproducibility() -> None:
    t_grid, h_grid, w_grid = 4, 8, 8
    num_tokens = t_grid * h_grid * w_grid
    masker = MultiBlock3DMasker(
        grid_size=(t_grid, h_grid, w_grid),
        num_targets=4,
        target_scale=(0.15, 0.2),
        temporal_scale=(1.0, 1.0),
        min_keep=10,
    )

    # Single clip with full temporal tubelets: union of ctx and tgt partitions all tokens,
    # and every masked spatial cell appears at every temporal slice t in [0, t_grid).
    ctx1, tgt1 = masker(batch_size=1, generator=torch.Generator().manual_seed(42))
    ctx2, tgt2 = masker(batch_size=1, generator=torch.Generator().manual_seed(42))
    assert torch.equal(ctx1, ctx2)
    assert torch.equal(tgt1, tgt2)

    ctx_set = set(ctx1[0].tolist())
    tgt_set = set(tgt1[0].tolist())
    assert ctx_set.isdisjoint(tgt_set)
    assert ctx_set | tgt_set == set(range(num_tokens))

    spatial_stride = h_grid * w_grid
    t0_spatial = {idx % spatial_stride for idx in tgt_set if idx < spatial_stride}
    for t in range(t_grid):
        t_spatial = {
            idx - t * spatial_stride
            for idx in tgt_set
            if t * spatial_stride <= idx < (t + 1) * spatial_stride
        }
        assert t_spatial == t0_spatial

    # Batched fixed-shape and disjointness check.
    ctx_b, tgt_b = masker(batch_size=4, generator=torch.Generator().manual_seed(99))
    assert ctx_b.shape[0] == 4 and tgt_b.shape[0] == 4
    for b in range(4):
        assert set(ctx_b[b].tolist()).isdisjoint(set(tgt_b[b].tolist()))


def test_multiblock_3d_fixed_lengths_and_video_vit_integration() -> None:
    enc = VideoViTEncoder(
        num_frames=4, img_size=24, patch_size=4, tubelet_size=2, embed_dim=32, depth=1, heads=2
    )
    pred = MaskedPredictor(num_tokens=enc.num_tokens, enc_dim=32, pred_dim=16, depth=1, heads=2)
    masker = MultiBlock3DMasker(
        grid_size=(enc.t_grid, enc.h_grid, enc.w_grid),
        num_targets=4,
        target_scale=(0.15, 0.15),
        temporal_scale=(0.5, 0.5),
        fixed_context_len=16,
        fixed_target_len=8,
        min_keep=16,
    )

    gen = torch.Generator().manual_seed(11)
    for _ in range(4):
        ctx_idx, tgt_idx = masker(batch_size=2, generator=gen)
        assert ctx_idx.shape == (2, 16)
        assert tgt_idx.shape == (2, 8)
        for b in range(2):
            assert set(ctx_idx[b].tolist()).isdisjoint(set(tgt_idx[b].tolist()))

    video = torch.randn(2, 3, 4, 24, 24)
    ctx_tokens = enc(video, mask_indices=ctx_idx)
    out = pred(ctx_tokens, ctx_idx, tgt_idx)
    assert out.shape == (2, 8, 32)
    assert torch.isfinite(out).all()


def test_multiview_generator_known_answer_identity_flip_and_reproducibility() -> None:
    # Build a horizontal ramp image: pixel[b, c, y, x] = x / (W - 1)
    B, C, H, W = 2, 3, 16, 16
    ramp = torch.linspace(0.0, 1.0, W).view(1, 1, 1, W).expand(B, C, H, W).clone()

    # Exact identity crop (scale=1, ratio=1, no flip)
    id_gen = MultiViewGenerator(
        num_global_views=1,
        num_local_views=0,
        global_size=H,
        global_scale=(1.0, 1.0),
        aspect_ratio=(1.0, 1.0),
        hflip_prob=0.0,
    )
    g_id, l_id = id_gen(ramp, generator=torch.Generator().manual_seed(0))
    assert len(g_id) == 1 and len(l_id) == 0
    assert torch.allclose(g_id[0], ramp, atol=1e-5)

    # Exact horizontal flip (scale=1, ratio=1, always flip)
    flip_gen = MultiViewGenerator(
        num_global_views=1,
        num_local_views=0,
        global_size=H,
        global_scale=(1.0, 1.0),
        aspect_ratio=(1.0, 1.0),
        hflip_prob=1.0,
    )
    g_flip, _ = flip_gen(ramp, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(g_flip[0], torch.flip(ramp, dims=[-1]), atol=1e-5)

    # Global + local views, uint8 scaling, and exact generator reproducibility
    uint8_imgs = torch.randint(0, 256, (3, 3, 32, 32), dtype=torch.uint8)
    mv = MultiViewGenerator(
        num_global_views=2,
        num_local_views=4,
        global_size=32,
        local_size=16,
        color_jitter=0.2,
    )
    g1, l1 = mv(uint8_imgs, generator=torch.Generator().manual_seed(77))
    g2, l2 = mv(uint8_imgs, generator=torch.Generator().manual_seed(77))
    g3, _ = mv(uint8_imgs, generator=torch.Generator().manual_seed(88))

    assert len(g1) == 2 and len(l1) == 4
    assert all(
        v.shape == (3, 3, 32, 32) and v.dtype == torch.float32 and v.is_contiguous() for v in g1
    )
    assert all(
        v.shape == (3, 3, 16, 16) and v.dtype == torch.float32 and v.is_contiguous() for v in l1
    )
    for a, b in zip(g1, g2, strict=True):
        assert torch.equal(a, b)
    for a, b in zip(l1, l2, strict=True):
        assert torch.equal(a, b)
    assert not torch.equal(g1[0], g3[0])

    # Fused same-resolution path (g_size == l_size): exact identity across all global + local views
    fused_id = MultiViewGenerator(
        num_global_views=2,
        num_local_views=3,
        global_size=H,
        local_size=H,
        global_scale=(1.0, 1.0),
        local_scale=(1.0, 1.0),
        aspect_ratio=(1.0, 1.0),
        hflip_prob=0.0,
    )
    fg, fl = fused_id(ramp, generator=torch.Generator().manual_seed(0))
    assert len(fg) == 2 and len(fl) == 3
    for v in fg + fl:
        assert v.is_contiguous()
        assert torch.allclose(v, ramp, atol=1e-5)


def test_masker_registry_and_config_compatibility(monkeypatch: pytest.MonkeyPatch) -> None:
    assert {"multiblock_2d", "multiblock_3d", "multiview"}.issubset(set(list_maskers()))

    # Build directly from MaskingConfig + runtime overrides
    m2d = build_masker(MaskingConfig(name="multiblock_2d", num_targets=3, min_keep=6), grid_size=8)
    assert isinstance(m2d, MultiBlock2DMasker)
    assert m2d.num_targets == 3 and m2d.grid_size == (8, 8)

    m3d = build_masker(MaskingConfig(name="multiblock_3d", num_targets=6), grid_size=(2, 6, 6))
    assert isinstance(m3d, MultiBlock3DMasker)
    assert m3d.num_targets == 6 and m3d.grid_size == (2, 6, 6)

    mv = build_masker(
        MaskingConfig(name="multiview", num_global_views=2, num_local_views=4), img_size=32
    )
    assert isinstance(mv, MultiViewGenerator)
    assert mv.num_global_views == 2 and mv.num_local_views == 4 and mv.global_size == (32, 32)

    # Build from all three repository YAML presets
    for preset, override in [
        ("configs/ijepa_vit_b.yaml", {"grid_size": 14}),
        ("configs/lejepa_vit_s.yaml", {"img_size": 224}),
        ("configs/vjepa_vit_l.yaml", {"grid_size": (8, 14, 14)}),
    ]:
        cfg = load_config(TrainConfig, preset)
        masker = build_masker(cfg.masking, **override)
        assert masker is not None

    # Duplicate and invalid registration checks (isolated via monkeypatch)
    monkeypatch.setitem(MASKERS, "custom_test_masker", lambda cfg: ("ok", cfg))
    assert build_masker({"masking": "custom_test_masker"})[0] == "ok"
    with pytest.raises(ValueError, match="already registered"):
        register_masker("custom_test_masker", lambda cfg: cfg)
    with pytest.raises(ValueError, match="must not be empty"):
        register_masker("", lambda cfg: cfg)
    with pytest.raises(ValueError, match="Unknown masker"):
        build_masker({"masking": "nonexistent_masker"})


def test_color_jitter_batch_uint8_clamps_without_wraparound():
    from cleanjepa.masking.multiview import color_jitter_batch

    bright = torch.full((8, 3, 8, 8), 250, dtype=torch.uint8)
    out = color_jitter_batch(
        bright, brightness=0.8, contrast=0.0, saturation=0.0, prob=1.0,
        generator=torch.Generator().manual_seed(0),
    )
    # Brightness factor lies in [0.2, 1.8], so 250 * factor lies in [50, 255] after clamping;
    # without clamping, >255 wraps modulo 256 down to values like 47.
    assert out.dtype == torch.uint8
    assert int(out.min().item()) >= 50
    assert int(out.max().item()) == 255
