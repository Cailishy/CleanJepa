"""Known-answer, variation, and failure-control CPU tests for grouped V-JEPA 3D masking."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from cleanjepa.configs import TrainConfig, from_dict, load_config, to_dict
from cleanjepa.masking import MultiBlock3DMasker, build_masker
from cleanjepa.masking.multiblock import _truncate_mask_indices

REPO_ROOT = Path(__file__).resolve().parent.parent


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _has_prefix_gap(c: list[int], t: list[int]) -> bool:
    bound = min(c[-1], t[-1])
    return {x for x in set(c) | set(t) if x <= bound} != set(range(bound + 1))


def _check_pair(ctx: torch.Tensor, tgt: torch.Tensor, bsz: int, n: int) -> None:
    assert ctx.dtype == tgt.dtype == torch.long and ctx.ndim == tgt.ndim == 2
    assert ctx.shape[0] == tgt.shape[0] == bsz and ctx.shape[1] + tgt.shape[1] <= n
    assert 1 <= ctx.shape[1] < n and 1 <= tgt.shape[1] < n
    for b in range(bsz):
        c, t = ctx[b].tolist(), tgt[b].tolist()
        assert c == sorted(set(c)) and t == sorted(set(t))
        assert 0 <= c[0] and c[-1] < n and 0 <= t[0] and t[-1] < n
        assert set(c).isdisjoint(set(t)) and not _has_prefix_gap(c, t)


def test_grouped_3d_known_answers() -> None:
    # (4, 6, 10), N=240: bt=int(4*0.5)=2, area=int(60*0.25)=15 -> bh=5, bw=3 -> 30 targets.
    g = {"num_blocks": 1, "spatial_scale": [0.25, 0.25], "temporal_scale": [0.5, 0.5],
         "aspect_ratio": [1.5, 1.5]}
    pairs = MultiBlock3DMasker((4, 6, 10), groups=[g])(1, generator=_gen(3))
    assert isinstance(pairs, list) and len(pairs) == 1
    ctx, tgt = pairs[0]
    _check_pair(ctx, tgt, 1, 240)
    assert ctx.shape == (1, 210) and tgt.shape == (1, 30)
    ts, hs, ws = zip(*[(i // 60, (i % 60) // 10, i % 10) for i in tgt[0].tolist()], strict=True)
    t0, t1, h0, h1, w0, w1 = min(ts), max(ts), min(hs), max(hs), min(ws), max(ws)
    assert (t1 - t0 + 1, h1 - h0 + 1, w1 - w0 + 1) == (2, 5, 3)
    assert tgt[0].tolist() == [
        t * 60 + h * 10 + w
        for t in range(t0, t1 + 1) for h in range(h0, h1 + 1) for w in range(w0, w1 + 1)
    ]
    # Temporal floor int(T*scale) clamped at 1 on (5, 4, 4), area=4 -> 2x2 per frame.
    base = {"num_blocks": 1, "spatial_scale": [0.25, 0.25], "aspect_ratio": [1.0, 1.0]}
    grps = [{**base, "temporal_scale": [0.5, 0.5]}, {**base, "temporal_scale": [0.05, 0.05]}]
    (_, t_half), (_, t_tiny) = MultiBlock3DMasker((5, 4, 4), groups=grps)(1, generator=_gen(0))
    assert t_half.shape == (1, 8) and t_tiny.shape == (1, 4)
    # Default temporal_scale=(1, 1) masks identical spatial cells across every temporal slice.
    g_tube = [{"num_blocks": 4, "spatial_scale": [0.15, 0.15]}]
    [(c_tube, t_tube)] = MultiBlock3DMasker((4, 8, 8), groups=g_tube)(1, generator=_gen(12))
    t_set = set(t_tube[0].tolist())
    assert set(c_tube[0].tolist()) | t_set == set(range(256))
    slices = [{i - t * 64 for i in t_set if t * 64 <= i < (t + 1) * 64} for t in range(4)]
    assert all(s == slices[0] for s in slices)
    mask = torch.tensor([[0, 1, 0, 1, 1, 0], [1, 0, 1, 1, 0, 0]], dtype=torch.bool)
    assert _truncate_mask_indices(mask, 3).tolist() == [[1, 3, 4], [0, 2, 3]]
    assert _truncate_mask_indices(mask, 1).tolist() == [[1], [0]]


def test_grouped_3d_variation_and_legacy_control() -> None:
    grp = {"num_blocks": 4, "spatial_scale": [0.15, 0.25], "temporal_scale": [0.5, 1.0]}
    m = MultiBlock3DMasker((4, 8, 8), groups=[grp, grp])
    p1 = m(6, generator=_gen(42), device="cpu")
    p2 = MultiBlock3DMasker(groups=[grp, grp])(6, grid_size=(4, 8, 8), generator=_gen(42))
    p3 = m(6, generator=_gen(43))
    assert len(p1) == 2
    for (c1, t1), (c2, t2) in zip(p1, p2, strict=True):
        _check_pair(c1, t1, 6, 256)
        assert torch.equal(c1, c2) and torch.equal(t1, t2)
        assert len({tuple(r.tolist()) for r in c1}) > 1 and len({tuple(r.tolist()) for r in t1}) > 1
    assert not (torch.equal(p1[0][0], p3[0][0]) and torch.equal(p1[0][1], p3[0][1]))
    assert not torch.equal(p1[0][0], p1[1][0]) and not torch.equal(p1[0][1], p1[1][1])
    # Control: legacy single-group returns a 2-tuple and random subsetting leaves prefix gaps.
    legacy = MultiBlock3DMasker((4, 8, 8), num_targets=4, target_scale=(0.2, 0.2), min_keep=1)
    outs = [legacy(8, generator=_gen(s)) for s in range(10)]
    assert all(isinstance(o, tuple) and len(o) == 2 for o in outs)
    assert any(_has_prefix_gap(c[b].tolist(), t[b].tolist()) for c, t in outs for b in range(8))


def test_vjepa_presets_and_two_group_masker() -> None:
    single = load_config(TrainConfig, REPO_ROOT / "configs" / "vjepa_vit_l.yaml")
    assert single.predictor.num_mask_tokens == 1 and single.masking.num_targets == 8
    assert "groups" not in single.masking.extra
    assert isinstance(build_masker(single.masking, grid_size=(2, 6, 6))(2), tuple)

    cfg = load_config(TrainConfig, REPO_ROOT / "configs" / "vjepa_vit_l_groups.yaml")
    assert from_dict(TrainConfig, to_dict(cfg)) == cfg
    assert cfg.encoder.extra["uniform_power"] is True and cfg.system.seed == 234
    assert cfg.predictor.heads == 16 and cfg.predictor.num_mask_tokens == 2
    assert cfg.save_dir == "runs/vjepa_vit_l_groups"
    keys = {"num_blocks", "spatial_scale", "temporal_scale", "aspect_ratio"}
    groups = cfg.masking.extra["groups"]
    assert [(g["num_blocks"], g["spatial_scale"], set(g)) for g in groups] == [
        (8, [0.15, 0.15], keys), (2, [0.7, 0.7], keys),
    ]
    masker, gen = build_masker(cfg.masking, grid_size=(8, 14, 14)), _gen(0)
    draws = [masker(4, generator=gen) for _ in range(10)]
    for ctx, tgt in (pair for draw in draws for pair in draw):
        _check_pair(ctx, tgt, 4, 1568)
    assert sum(cs.shape[1] for (cs, _), _ in draws) > sum(cl.shape[1] for _, (cl, _) in draws)


def test_grouped_3d_failure_controls() -> None:
    v = {"num_blocks": 2, "spatial_scale": [0.25, 0.25]}
    for bad in ("bad", v, 123, [123], [{"num_blocks": 2}], [{"spatial_scale": [0.25, 0.25]}],
                [{**v, "spacial_scale": [0.2, 0.2]}], [{**v, "max_keep": 10}],
                [{**v, "max_temporal_keep": 0.5}]):
        with pytest.raises(TypeError):
            MultiBlock3DMasker((2, 4, 4), groups=bad)
    with pytest.raises(TypeError):
        build_masker({"masking": "multiblock_3d", "groups": "bad"})
    for k, val in (("num_blocks", 0), ("num_blocks", True), ("spatial_scale", [0.0, 0.2]),
                   ("spatial_scale", [0.5, 0.2]), ("spatial_scale", [0.2, 1.2]),
                   ("spatial_scale", [float("nan"), 0.2]), ("temporal_scale", [0.5, 1.5]),
                   ("aspect_ratio", [0.0, 1.5])):
        with pytest.raises(ValueError):
            MultiBlock3DMasker((2, 4, 4), groups=[{**v, k: val}])
    full = {"num_blocks": 1, "spatial_scale": [1.0, 1.0], "aspect_ratio": [1.0, 1.0]}
    pack = {"num_blocks": 200, "spatial_scale": [0.5, 0.5], "aspect_ratio": [1.0, 1.0]}
    for match, fn in (
        ("at least one", lambda: MultiBlock3DMasker((2, 4, 4), groups=[])),
        ("not supported", lambda: MultiBlock3DMasker((2, 4, 4), fixed_context_len=8, groups=[v])),
        ("grid_size", lambda: MultiBlock3DMasker(groups=[v])(2)),
        ("batch_size", lambda: MultiBlock3DMasker((2, 4, 4), groups=[v])(0)),
        ("covers the entire", lambda: MultiBlock3DMasker((2, 4, 4), groups=[full])(2)),
        ("covered all", lambda: MultiBlock3DMasker((1, 2, 2), groups=[pack])(2, generator=_gen(0))),
    ):
        with pytest.raises(ValueError, match=match):
            fn()
