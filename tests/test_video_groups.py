"""CPU tests for multi-group V-JEPA support in `recipes/pretrain_video.py`."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from helpers import _load_recipe
from test_pretrain_video import _tiny_video_args
from torch import nn

from cleanjepa import EMAEncoder, MaskedPredictor, MLPProjector, SIGReg, VideoViTEncoder
from cleanjepa.configs import TrainConfig, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent
TINY_GROUPS: list[dict[str, Any]] = [
    {"num_blocks": 2, "spatial_scale": [0.15, 0.2], "temporal_scale": [1.0, 1.0]},
    {"num_blocks": 1, "spatial_scale": [0.45, 0.55], "aspect_ratio": [0.75, 1.5]},
]


def _tiny_models(n_tok: int = 2, seed: int = 0) -> tuple[nn.Module, MaskedPredictor, EMAEncoder]:
    torch.manual_seed(seed)
    enc = VideoViTEncoder(
        num_frames=4, tubelet_size=2, img_size=32, patch_size=8, embed_dim=32,
        depth=1, heads=4, pos_embed_type="sincos", norm_eps=1e-6,
    )
    pred = MaskedPredictor(
        num_tokens=enc.num_tokens, enc_dim=32, pred_dim=16, depth=1, heads=4,
        num_mask_tokens=n_tok, pos_embed_type="sincos", grid_size=(2, 4, 4), norm_eps=1e-6,
    )
    ema = EMAEncoder(enc)
    with torch.no_grad():
        for p in enc.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return enc, pred, ema


def _fwd(
    mod: Any, clips: torch.Tensor, enc: nn.Module, pred: Any, ema: Any, masker: Any, **kw: Any
) -> Any:
    return mod.video_forward_loss(
        clips, enc, pred, kw.get("proj"), ema, kw.get("objective", ema), masker,
        torch.Generator().manual_seed(0), 32, False, torch.device("cpu"), torch.bfloat16,
        kw.get("use_amp", False), kw.get("reg_weight", 0.0),
    )


def _count(m: nn.Module, buf: list[int], idx: int) -> Any:
    return m.register_forward_pre_hook(lambda *_: buf.__setitem__(idx, buf[idx] + 1))


def test_resolve_config_groups_and_compile_policy() -> None:
    mod, preset = _load_recipe("pretrain_video"), REPO_ROOT / "configs" / "vjepa_vit_l.yaml"
    cfg = load_config(TrainConfig, preset)
    cfg.masking.extra["groups"] = copy.deepcopy(TINY_GROUPS)
    with pytest.raises(ValueError, match="num_mask_tokens"):
        mod.resolve_config(cfg)
    cfg.predictor.num_mask_tokens, cfg.system.compile = 2, True
    mod.resolve_config(cfg)
    assert not {"fixed_context_len", "fixed_target_len"} & set(cfg.masking.extra)
    for patch, err in (
        ({"groups": copy.deepcopy(TINY_GROUPS), "fixed_context_len": 8}, "fixed_context_len"),
        ({"groups": copy.deepcopy(TINY_GROUPS), "fixed_target_len": 8}, "fixed_context_len"),
        ({"groups": []}, "masking.extra.groups"),
        ({"groups": "invalid"}, "masking.extra.groups"),
    ):
        bad = load_config(TrainConfig, preset)
        bad.predictor.num_mask_tokens = 2
        bad.masking.extra.update(patch)
        with pytest.raises(ValueError, match=err):
            mod.resolve_config(bad)


def test_two_group_reference_gradients_calls_weighting_and_mask_tokens() -> None:
    mod = _load_recipe("pretrain_video")
    enc, pred, ema = _tiny_models(n_tok=2, seed=3)
    enc_r, pred_r = copy.deepcopy(enc), copy.deepcopy(pred)
    enc_p, pred_p = copy.deepcopy(enc), copy.deepcopy(pred)
    clips = torch.rand(3, 4, 3, 32, 32, generator=torch.Generator().manual_seed(4))
    g0 = (torch.arange(10).expand(3, -1).clone(), torch.arange(10, 16).expand(3, -1).clone())
    g1 = (torch.arange(4).expand(3, -1).clone(), torch.arange(14, 32).expand(3, -1).clone())

    def two_g(*_a: Any, **_k: Any) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [g0, g1]

    # EMA call counts: 1 teacher, 2 context, 2 predictor passes with mask_group=[0, 1].
    counts, pred_groups = [0, 0], []
    hooks = [
        _count(ema, counts, 0), _count(enc.blocks[0], counts, 1),
        pred.register_forward_pre_hook(
            lambda _m, _a, kw: pred_groups.append(kw["mask_group"]), with_kwargs=True
        ),
    ]
    loss, pred_loss, _, cos_sim, *_ = _fwd(mod, clips, enc, pred, ema, two_g)
    for h in hooks:
        h.remove()
    assert (counts, pred_groups) == ([1, 2], [0, 1]) and torch.isfinite(cos_sim)

    # Hand-sized reference: equal group average (Mt=6 vs 18) and exact parameter gradients.
    video = mod.gpu_normalize_pixels(clips, img_size=32).permute(0, 2, 1, 3, 4).contiguous()
    with torch.no_grad():
        h_r = F.layer_norm(ema(video).float(), (32,))
    gt = mod.gather_tokens
    p0 = pred_r(enc_r(video, mask_indices=g0[0]), g0[0], g0[1], mask_group=0).float()
    p1 = pred_r(enc_r(video, mask_indices=g1[0]), g1[0], g1[1], mask_group=1).float()
    l0, l1 = F.l1_loss(p0, gt(h_r, g0[1])), F.l1_loss(p1, gt(h_r, g1[1]))
    loss_r = 0.5 * (l0 + l1)
    assert torch.allclose(loss, loss_r, atol=1e-6, rtol=0.0)
    assert abs(float(pred_loss.item()) - float(((6 * l0 + 18 * l1) / 24.0).item())) > 1e-4
    loss.backward()
    loss_r.backward()
    for m, mr in ((enc, enc_r), (pred, pred_r)):
        for p, pr in zip(m.parameters(), mr.parameters(), strict=True):
            assert (p.grad is None) == (pr.grad is None)
            if p.grad is not None:
                assert torch.allclose(p.grad, pr.grad, atol=1e-6, rtol=1e-5)
    g_mt = pred.mask_token.grad
    assert g_mt is not None and g_mt[0].abs().max() > 0 and g_mt[1].abs().max() > 0
    assert all(p.grad is None for p in ema.target.parameters())

    # Hand-computed unequal weighting (1 & 5 -> 3.0, not 4.0), tuple/list parity, bf16 FP32.
    def offset_pred(_c: Any, _ci: Any, ti: torch.Tensor, mask_group: int = 0, **_: Any) -> Any:
        return gt(h_r, ti) + (1.0 if mask_group == 0 else 5.0)

    assert float(_fwd(mod, clips, enc, offset_pred, ema, two_g)[1]) == pytest.approx(3.0, abs=1e-6)
    t_l = _fwd(mod, clips, enc, pred, ema, lambda _b, **_: g0)[0]
    assert torch.equal(t_l, _fwd(mod, clips, enc, pred, ema, lambda _b, **_: [g0])[0])
    l_bf, pl_bf, _, cs_bf, *_ = _fwd(mod, clips, enc, pred, ema, two_g, use_amp=True)
    assert l_bf.dtype == pl_bf.dtype == cs_bf.dtype == torch.float32

    # Mask-token isolation, non-EMA call counts (1 full + 2 masked, 1 reg), and 1-token boundary.
    with torch.no_grad():
        pred_p.mask_token[1].add_(torch.linspace(-2.0, 2.0, 16).view(1, -1))
    _fwd(mod, clips, enc_p, pred_p, ema, two_g)[0].backward()
    assert pred_p.mask_token.grad is not None
    assert torch.allclose(g_mt[0], pred_p.mask_token.grad[0], atol=1e-6, rtol=0.0)
    assert not torch.allclose(g_mt[1], pred_p.mask_token.grad[1], atol=1e-4)
    proj, reg, ne = MLPProjector(32, 16, hidden_dim=32), SIGReg(num_proj=32), [0, 0, 0]
    for i, m in enumerate((enc_p.blocks[0], proj, reg)):
        _count(m, ne, i)
    torch.manual_seed(0)
    ne_l, ne_p, ne_r, *_ = _fwd(
        mod, clips, enc_p, pred_p, None, two_g, proj=proj, objective=reg, reg_weight=0.05
    )
    assert ne == [3, 1, 1] and torch.allclose(ne_l, ne_p + 0.05 * ne_r, atol=1e-6)
    with pytest.raises(ValueError, match="mask_group"):
        _fwd(mod, clips, enc, _tiny_models(1, 3)[1], ema, two_g)


def test_two_group_main_resume(tmp_path: Path) -> None:
    mod, g_json = _load_recipe("pretrain_video"), json.dumps(TINY_GROUPS)
    base = ("--predictor.num_mask_tokens", "2", "--set", f"masking.extra.groups={g_json}")
    full_dir, res_dir = tmp_path / "full", tmp_path / "resumed"
    ckpt1 = str(full_dir / "epoch_01.pt")
    mod.main(_tiny_video_args("vjepa_vit_l.yaml", full_dir, *base))
    mod.main(_tiny_video_args("vjepa_vit_l.yaml", res_dir, *base, "--resume", ckpt1))
    ckpt2 = torch.load(full_dir / "epoch_02.pt", map_location="cpu")
    res2 = torch.load(res_dir / "epoch_02.pt", map_location="cpu")
    mt = ckpt2["predictor"]["mask_token"]
    assert ckpt2["config"]["predictor"]["num_mask_tokens"] == 2
    assert ckpt2["config"]["masking"]["extra"]["groups"] == TINY_GROUPS
    assert mt.shape == (2, 1, 16) and mt[0].abs().max() > 0 and mt[1].abs().max() > 0
    assert not torch.allclose(mt[0], mt[1], atol=1e-6)
    assert ckpt2["global_step"] == res2["global_step"]
    for part in ("encoder", "predictor", "target"):
        for k in ckpt2[part]:
            assert torch.allclose(ckpt2[part][k], res2[part][k], atol=1e-6, rtol=0.0)
    bad = (*base, "--resume", ckpt1, "--set", f"masking.extra.groups={json.dumps(TINY_GROUPS[:1])}")
    with pytest.raises(SystemExit, match="mismatch"):
        mod.main(_tiny_video_args("vjepa_vit_l.yaml", tmp_path / "bad", *bad))
