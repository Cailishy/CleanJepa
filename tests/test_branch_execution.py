"""Branch execution parity tests for ARPredictor.predict_branches under training dropout."""

from __future__ import annotations

import copy

import pytest
import torch
from torch import nn

from cleanjepa.models.predictor import ARPredictor
from cleanjepa.systems import scaling


@pytest.mark.parametrize("K", [1, 4])
def test_ar_predictor_predict_branches_train_dropout_matches_independent_calls(K: int) -> None:
    torch.manual_seed(11)
    B, T_p, T_b, D = 2, 3, 2, 16
    pred_ref = ARPredictor(
        num_frames=T_p + T_b, embed_dim=D, depth=2, heads=2, dim_head=8, mlp_dim=32, dropout=0.3
    ).train()
    # Nonzero AdaLN modulation gates are required because zero-init gates hide dropout mismatch.
    with torch.no_grad():
        for blk in pred_ref.layers:
            nn.init.normal_(blk.ada[-1].weight, std=0.2)
            nn.init.normal_(blk.ada[-1].bias, std=0.2)
    pred_opt = copy.deepcopy(pred_ref).train()

    inputs_ref = tuple(
        torch.randn(*s, requires_grad=True)
        for s in ((B, T_p, D), (B, K, T_b, D), (B, T_p, D), (B, K, T_b, D))
    )
    inputs_opt = tuple(t.detach().clone().requires_grad_(True) for t in inputs_ref)
    prefix_ref, branches_ref, prefix_cond_ref, branch_cond_ref = inputs_ref
    target = torch.randn(B, K, T_b, D)

    opt_ref = torch.optim.AdamW(pred_ref.parameters(), lr=1e-2)
    opt_opt = torch.optim.AdamW(pred_opt.parameters(), lr=1e-2)

    rng_state = torch.get_rng_state()
    ref_branches = [
        pred_ref(
            torch.cat([prefix_ref, branches_ref[:, k]], dim=1),
            torch.cat([prefix_cond_ref, branch_cond_ref[:, k]], dim=1),
        )[:, T_p:]
        for k in range(K)
    ]
    out_ref = torch.stack(ref_branches, dim=1)
    loss_ref = (out_ref - target).square().mean()
    loss_ref.backward()

    torch.set_rng_state(rng_state)
    out_opt = pred_opt.predict_branches(*inputs_opt)
    loss_opt = (out_opt - target).square().mean()
    loss_opt.backward()

    # FP32 tolerances; under matched RNG both paths execute identical ops.
    torch.testing.assert_close(out_opt, out_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(loss_opt, loss_ref, atol=1e-6, rtol=1e-6)
    with torch.no_grad():
        out_diff_rng = pred_opt.predict_branches(*inputs_opt)
    assert not torch.allclose(out_diff_rng, out_opt, atol=1e-3)

    for inp_opt, inp_ref in zip(inputs_opt, inputs_ref, strict=True):
        assert inp_opt.grad is not None and inp_ref.grad is not None
        torch.testing.assert_close(inp_opt.grad, inp_ref.grad, atol=1e-6, rtol=1e-6)

    for p_opt, p_ref in zip(pred_opt.parameters(), pred_ref.parameters(), strict=True):
        assert p_opt.grad is not None and p_ref.grad is not None
        torch.testing.assert_close(p_opt.grad, p_ref.grad, atol=1e-6, rtol=1e-6)

    opt_ref.step()
    opt_opt.step()
    torch.testing.assert_close(pred_opt.state_dict(), pred_ref.state_dict(), atol=1e-6, rtol=1e-6)
    assert len(opt_opt.state_dict()["state"]) == len(list(pred_opt.parameters()))
    torch.testing.assert_close(opt_opt.state_dict(), opt_ref.state_dict(), atol=1e-6, rtol=1e-6)


def test_ar_predictor_predict_branches_checkpoint_count(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(17)
    pred = ARPredictor(5, 16, depth=2, heads=2, dim_head=8, mlp_dim=32, dropout=0.0).train()
    for blk in pred.layers:
        nn.init.normal_(blk.ada[-1].weight, std=0.2)
    inp = tuple(torch.randn(*s, requires_grad=True) for s in ((2, 3, 16), (2, 3, 2, 16)) * 2)
    calls, orig, tracked = [], scaling.checkpoint, [*pred.parameters(), *inp]
    monkeypatch.setattr(scaling, "checkpoint", lambda *a, **k: (calls.append(1), orig(*a, **k))[1])
    ref = pred.predict_branches(*inp)
    gr = torch.autograd.grad(ref.square().mean(), tracked)
    scaling.apply_activation_checkpointing(pred)
    opt = pred.predict_branches(*inp)
    assert len(calls) == 6
    torch.testing.assert_close(opt, ref, atol=1e-5, rtol=1e-4)
    go = torch.autograd.grad(opt.square().mean(), tracked)
    torch.testing.assert_close(go, gr, atol=1e-5, rtol=1e-4)
