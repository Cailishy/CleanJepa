"""CPU tests for shared tubelet embedding across multi-group VideoViTEncoder calls."""

from __future__ import annotations

import copy

import pytest
import torch
from helpers import _FakeCompiled, _load_recipe

from cleanjepa import EMAEncoder, MaskedPredictor, MLPProjector, SIGReg, VideoViTEncoder
from cleanjepa.relations import check_visibility as chk_vis


def _enc(**kw) -> VideoViTEncoder:
    return VideoViTEncoder(4, 16, 8, 2, embed_dim=24, depth=2, heads=2, **kw)


def _count(fn, *mods):
    cs = [[] for _ in mods]
    hs = [m.register_forward_hook(lambda *_, i=i: cs[i].append(0)) for i, m in enumerate(mods)]
    try:
        return fn(), [len(c) for c in cs]
    finally:
        for h in hs:
            h.remove()


@pytest.mark.parametrize(("pos_type", "regs"), [("rope", 2), ("sincos", 2), ("learned", 0)])
def test_mask_list_matches_eager_grads_and_adamw(pos_type: str, regs: int) -> None:
    torch.manual_seed(0)
    enc = _enc(pos_embed_type=pos_type, num_register_tokens=regs)
    ref = copy.deepcopy(enc)
    opt, opt_r = [torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=0.1) for m in (enc, ref)]
    x = torch.randn(2, 3, 4, 16, 16, requires_grad=True)
    x_r = x.detach().clone().requires_grad_(True)
    ms = [torch.tensor([[0, 1, 2, 3, 4], [0, 2, 3, 4, 1]]), torch.tensor([[4, 6, 7], [1, 6, 7]])]
    mods = (enc.tubelet_embed, enc.blocks[0], ref.tubelet_embed)
    (outs, refs), cnt = _count(lambda: (enc(x, mask_indices=ms), [ref(x_r, m) for m in ms]), *mods)
    assert cnt == [1, 2, 2] and isinstance(outs, list) and torch.equal(outs[0], refs[0])
    assert torch.equal(outs[1], refs[1]) and torch.equal(enc(x.detach(), ms[0]), refs[0])
    w0, w1 = torch.randn_like(refs[0]), torch.randn_like(refs[1])
    loss, loss_r = [(a * w0).mean() + (b * w1).mean() for a, b in (outs, refs)]
    assert torch.allclose(loss, loss_r, atol=1e-6, rtol=0.0)
    for t, o in ((loss, opt), (loss_r, opt_r)):
        t.backward()
        o.step()
    gx, gxr = x.grad, x_r.grad
    assert gx is not None and gxr is not None and torch.allclose(gx, gxr, atol=1e-5)
    for p, pr in zip(enc.parameters(), ref.parameters(), strict=True):
        g, gr, s, sr = p.grad, pr.grad, opt.state[p], opt_r.state[pr]
        assert g is not None and gr is not None and torch.allclose(g, gr, atol=1e-5)
        assert torch.allclose(p, pr, atol=1e-5) and len(s) == len(sr) == 3
        assert all(torch.allclose(s[k], sr[k], atol=1e-5) for k in s)


def test_isolation_validation_and_recipe_dispatch() -> None:
    torch.manual_seed(1)
    enc = _enc(pos_embed_type="rope", num_register_tokens=2)
    v0 = torch.randn(2, 3, 4, 16, 16)
    v1 = v0.clone()
    v1[:, :, 2:4, 8:16, 8:16] += 3.0  # Tubelet 7: forbidden for m0, visible to m1.
    m = [torch.tensor([[0, 1, 2, 3, 4]] * 2), torch.tensor([[5, 6, 7]] * 2)]
    for i, ok in ((0, True), (1, False)):
        assert chk_vis(lambda v, i=i: enc(v, m)[i], (v0,), (v1,), grad_input_index=0).passed is ok
    for bad, exc in (([], ValueError), ([torch.tensor([0, 1])], ValueError), ("bad", TypeError)):
        with pytest.raises(exc):
            enc(v0, mask_indices=bad)  # type: ignore[arg-type]
    mod, enc_r = _load_recipe("pretrain_video"), _enc(dropout=0.1, pos_embed_type="sincos")
    pred_r = MaskedPredictor(8, 24, 16, 1, 2, 2, pos_embed_type="sincos", grid_size=(2, 2, 2))
    ema_r, clips = EMAEncoder(enc_r), torch.rand(2, 4, 3, 16, 16)
    masks = [(m[0], torch.tensor([[5, 6]] * 2)), (m[1], torch.tensor([[0, 1, 2, 3]] * 2))]
    mods = (enc_r.tubelet_embed, ema_r.target.tubelet_embed)
    class _User(torch.nn.Module):
        def forward(self, *a, **k):
            return enc_r(*a, **k)
    class _Stoch(MaskedPredictor):
        def forward(self, *a, **k):
            return super().forward(*a, **k) + 0.1 * torch.randn(1)
    def run(e, p, ema, proj=None, obj=None, rw=0.0):
        torch.manual_seed(9)
        args = (clips, e, p, proj, ema, obj or ema, lambda *_, **__: masks,
                torch.Generator(), 16, False, torch.device("cpu"), torch.bfloat16, False, rw)
        return _count(lambda: mod.video_forward_loss(*args), *mods)
    (l_opt, *_), c_opt = run(_FakeCompiled(enc_r), _FakeCompiled(pred_r), ema_r)
    (l_usr, *_), c_usr = run(_User(), pred_r, ema_r)
    assert c_opt == [1, 1] and c_usr == [2, 1] and torch.allclose(l_opt, l_usr, atol=1e-6)
    proj, reg = MLPProjector(24, 16, hidden_dim=32), SIGReg(num_proj=16)
    (l_ne, p_ne, r_ne, *_), c_ne = run(enc_r, pred_r, None, proj, reg, 0.05)
    (l_neu, *_), c_neu = run(_User(), pred_r, None, copy.deepcopy(proj), reg, 0.05)
    assert c_ne == [2, 0] and c_neu == [3, 0]
    assert torch.allclose(l_ne, l_neu, atol=1e-6) and torch.equal(l_ne, p_ne + 0.05 * r_ne)
    sp = _Stoch(8, 24, 16, 1, 2, 2, pos_embed_type="sincos", grid_size=(2, 2, 2))
    (l_st, *_), c_st = run(enc_r, sp, ema_r)
    assert c_st == [2, 1] and torch.equal(l_st, run(_User(), sp, ema_r)[0][0])
