"""Branch execution parity tests for ARPredictor, ragged branch transformers, and MaskedPredictor."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from cleanjepa import (
    MaskedPredictor,
    PredictionRelation,
    check_step_equivalence,
    check_visibility,
    visibility_attention_mask,
)
from cleanjepa.models.predictor import ARPredictor
from cleanjepa.models.vit import TransformerBlock
from cleanjepa.primitives import execute_ragged_branch_transformer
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


def _reference_ragged_transformer(
    blocks: nn.ModuleList,
    prefix: torch.Tensor,
    branches: list[torch.Tensor],
    *,
    visibility: str,
    context_reads_target: bool,
    norm: nn.Module | None = None,
    out_proj: nn.Module | None = None,
) -> list[torch.Tensor]:
    """Explicit eager reference for variable-length branches."""
    C = prefix.size(1)
    lengths = [b.size(1) for b in branches]

    def _head(x: torch.Tensor) -> torch.Tensor:
        if norm is not None:
            x = norm(x)
        if out_proj is not None:
            x = out_proj(x)
        return x

    if visibility == "full":
        packed = torch.cat(branches, dim=1)
        x = torch.cat([prefix, packed], dim=1) if C > 0 else packed
        for blk in blocks:
            x = blk(x)
        return list(_head(x[:, C:]).split(lengths, dim=1))

    outs: list[torch.Tensor] = []
    for b, m_k in zip(branches, lengths, strict=True):
        mask = (
            None
            if context_reads_target
            else visibility_attention_mask(C, m_k, visibility=visibility, device=prefix.device)
        )
        x = torch.cat([prefix, b], dim=1) if C > 0 else b
        for blk in blocks:
            x = blk(x) if mask is None else blk(x, attn_mask=mask)
        outs.append(_head(x[:, C:]))
    return outs


_RAGGED_MODES = [
    ("isolated", False),
    ("causal", False),
    ("isolated", True),
    ("full", True),
]
_RAGGED_LENGTHS = (5, 11, 5, 8)


@pytest.mark.parametrize("visibility,context_reads_target", _RAGGED_MODES)
@pytest.mark.parametrize("depth", [1, 3])
@pytest.mark.parametrize("skip_final", [True, False])
def test_execute_ragged_branch_transformer_equivalence_all_modes(
    visibility: str,
    context_reads_target: bool,
    depth: int,
    skip_final: bool,
) -> None:
    torch.manual_seed(21)
    B, C, D, D_out = 2, 6, 16, 12
    blocks = nn.ModuleList(TransformerBlock(D, heads=4, mlp_ratio=2.0) for _ in range(depth))
    norm = nn.LayerNorm(D)
    out_proj = nn.Linear(D, D_out)
    prefix = torch.randn(B, C, D, requires_grad=True)
    branches = [torch.randn(B, m, D, requires_grad=True) for m in _RAGGED_LENGTHS]
    targets = torch.randn(B, sum(_RAGGED_LENGTHS), D_out)
    tracked = [*blocks.parameters(), *norm.parameters(), *out_proj.parameters(), prefix, *branches]

    def _ref() -> tuple[torch.Tensor, torch.Tensor]:
        outs = _reference_ragged_transformer(
            blocks, prefix, branches, visibility=visibility,
            context_reads_target=context_reads_target, norm=norm, out_proj=out_proj,
        )
        cat = torch.cat(outs, dim=1)
        return cat, F.mse_loss(cat, targets)

    def _opt() -> tuple[torch.Tensor, torch.Tensor]:
        outs = execute_ragged_branch_transformer(
            blocks, prefix, branches, visibility=visibility,
            context_reads_target=context_reads_target, skip_final_prefix_mlp=skip_final,
            norm=norm, out_proj=out_proj,
        )
        assert [o.shape for o in outs] == [(B, m, D_out) for m in _RAGGED_LENGTHS]
        cat = torch.cat(outs, dim=1)
        return cat, F.mse_loss(cat, targets)

    eq = check_step_equivalence(_ref, _opt, tracked, atol=1e-5, rtol=1e-4)
    assert eq.passed, eq
    assert eq.max_output_delta < 1e-5
    assert eq.max_grad_delta < 1e-5


def test_execute_ragged_branch_transformer_visibility_and_leak_controls() -> None:
    torch.manual_seed(22)
    B, C, D = 2, 6, 16
    blocks = nn.ModuleList(TransformerBlock(D, heads=4, mlp_ratio=2.0) for _ in range(3))
    norm = nn.LayerNorm(D)
    out_proj = nn.Linear(D, 12)
    prefix = torch.randn(B, C, D)
    branches = [torch.randn(B, m, D) for m in _RAGGED_LENGTHS]
    branches_pert = [b.clone() for b in branches]
    branches_pert[1] = torch.randn_like(branches[1])

    for vis, crt in (("isolated", False), ("causal", False), ("isolated", True)):
        res = check_visibility(
            lambda p, *bs, v=vis, c=crt: execute_ragged_branch_transformer(
                blocks, p, bs, visibility=v, context_reads_target=c, norm=norm, out_proj=out_proj
            )[0],
            (prefix, *branches),
            (prefix, *branches_pert),
            grad_input_index=0,
        )
        assert res.passed, (vis, crt, res)

    # Deliberate leak control: visibility="full" couples branch 1 into branch 0 and prefix grad.
    leak = check_visibility(
        lambda p, *bs: execute_ragged_branch_transformer(
            blocks, p, bs, visibility="full", context_reads_target=True, norm=norm, out_proj=out_proj
        )[0],
        (prefix, *branches),
        (prefix, *branches_pert),
        grad_input_index=0,
    )
    assert not leak.passed
    assert leak.max_output_delta > 1e-4
    assert leak.max_grad_delta is not None and leak.max_grad_delta > 1e-4

    # Causal future-perturbation inside branch 0 vs isolated leak control.
    branches_future = [b.clone() for b in branches]
    branches_future[0][:, 2:] = torch.randn_like(branches[0][:, 2:])
    causal_ok = check_visibility(
        lambda p, *bs: execute_ragged_branch_transformer(
            blocks, p, bs, visibility="causal", norm=norm, out_proj=out_proj
        )[0][:, :2],
        (prefix, *branches),
        (prefix, *branches_future),
        grad_input_index=0,
    )
    assert causal_ok.passed

    iso_future_leak = check_visibility(
        lambda p, *bs: execute_ragged_branch_transformer(
            blocks, p, bs, visibility="isolated", norm=norm, out_proj=out_proj
        )[0][:, :2],
        (prefix, *branches),
        (prefix, *branches_future),
        grad_input_index=0,
    )
    assert not iso_future_leak.passed
    assert iso_future_leak.max_output_delta > 1e-4


def test_execute_ragged_branch_transformer_zero_padding_counts_fallbacks_and_errors() -> None:
    torch.manual_seed(23)
    B, C, D = 2, 6, 16
    total_m = sum(_RAGGED_LENGTHS)
    blocks = nn.ModuleList(TransformerBlock(D, heads=4, mlp_ratio=2.0) for _ in range(2))
    prefix = torch.randn(B, C, D)
    branches = [torch.randn(B, m, D) for m in _RAGGED_LENGTHS]

    def _trace_mlp(vis: str, crt: bool) -> tuple[list[int], list[int]]:
        tokens, calls = [0, 0], [0, 0]
        hooks = []
        def _make_hook(i: int):
            def _hook(_m: nn.Module, inp: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
                tokens[i] += inp[0].numel() // D
                calls[i] += 1

            return _hook

        for idx, blk in enumerate(blocks):
            hooks.append(blk.mlp.register_forward_hook(_make_hook(idx)))
        try:
            execute_ragged_branch_transformer(
                blocks, prefix, branches, visibility=vis, context_reads_target=crt
            )
        finally:
            for h in hooks:
                h.remove()
        return tokens, calls

    # Zero-padding single pass for isolated/causal (no padding to max_len=11) and final prefix skip.
    for vis in ("isolated", "causal"):
        toks, ncalls = _trace_mlp(vis, False)
        assert ncalls == [1, 1]
        assert toks == [B * (C + total_m), B * total_m]

    # Length-bucketed folded execution for context_reads_target=True: 3 buckets (5, 11, 8), not 4.
    toks_fold, calls_fold = _trace_mlp("isolated", True)
    assert calls_fold == [3, 3]
    assert toks_fold == [B * (4 * C + total_m), B * total_m]

    # Full visibility packs once and skips final prefix MLP.
    toks_full, calls_full = _trace_mlp("full", True)
    assert calls_full == [1, 1]
    assert toks_full == [B * (C + total_m), B * total_m]

    # Equal-length delegation + active dropout RNG parity fallback.
    eq_branches = [torch.randn(B, 4, D) for _ in range(3)]
    eq_out = execute_ragged_branch_transformer(blocks, prefix, eq_branches, visibility="isolated")
    eq_ref = _reference_ragged_transformer(
        blocks, prefix, eq_branches, visibility="isolated", context_reads_target=False
    )
    for o, r in zip(eq_out, eq_ref, strict=True):
        torch.testing.assert_close(o, r, atol=1e-5, rtol=1e-5)

    drop_blocks = nn.ModuleList(TransformerBlock(D, 4, 2.0, dropout=0.25) for _ in range(2)).train()
    p_grad = prefix.detach().clone().requires_grad_(True)
    b_grads = [b.detach().clone().requires_grad_(True) for b in branches]
    tgt = torch.randn(B, total_m, D)

    def _run_drop(use_opt: bool, vis: str, crt: bool) -> tuple[torch.Tensor, torch.Tensor]:
        torch.manual_seed(77)
        outs = (
            execute_ragged_branch_transformer(
                drop_blocks, p_grad, b_grads, visibility=vis, context_reads_target=crt
            )
            if use_opt
            else _reference_ragged_transformer(
                drop_blocks, p_grad, b_grads, visibility=vis, context_reads_target=crt
            )
        )
        cat = torch.cat(outs, dim=1)
        return cat, F.mse_loss(cat, tgt)

    for vis, crt in _RAGGED_MODES:
        assert check_step_equivalence(
            lambda v=vis, c=crt: _run_drop(False, v, c),
            lambda v=vis, c=crt: _run_drop(True, v, c),
            [*drop_blocks.parameters(), p_grad, *b_grads],
            atol=1e-6,
            rtol=1e-5,
        ).passed

    # Validation boundaries.
    with pytest.raises(ValueError, match="non-empty"):
        execute_ragged_branch_transformer(blocks, prefix, [])
    with pytest.raises(ValueError, match="must match prefix"):
        execute_ragged_branch_transformer(blocks, prefix, [torch.randn(B + 1, 4, D)])
    with pytest.raises(ValueError, match="Unknown backend"):
        execute_ragged_branch_transformer(blocks, prefix, branches, backend="bogus")


def test_masked_predictor_ragged_forward_and_forward_relations() -> None:
    torch.manual_seed(24)
    B, N, Mc, D, Dp = 2, 48, 6, 16, 24
    pred = MaskedPredictor(
        N, D, pred_dim=Dp, depth=3, heads=3, pos_embed_type="sincos", grid_size=(6, 8)
    )
    ctx = torch.randn(B, Mc, D, requires_grad=True)
    perm = torch.stack([torch.randperm(N) for _ in range(B)])
    ctx_idx = perm[:, :Mc]

    offset = Mc
    tgt_list: list[torch.Tensor] = []
    for m_k in _RAGGED_LENGTHS:
        tgt_list.append(perm[:, offset : offset + m_k])
        offset += m_k
    targets = torch.randn(B, sum(_RAGGED_LENGTHS), D)
    tracked = [*pred.parameters(), ctx]

    # 1. MaskedPredictor.forward with unequal-length Sequence[Tensor] matches sequential calls.
    for crt in (False, True):
        def _ref_seq(c: bool = crt) -> tuple[torch.Tensor, torch.Tensor]:
            outs = [
                pred(ctx, ctx_idx, blk, independent_targets=False, context_reads_target=c)
                for blk in tgt_list
            ]
            cat = torch.cat(outs, dim=1)
            return cat, F.mse_loss(cat, targets)

        def _opt_ragged(c: bool = crt) -> tuple[torch.Tensor, torch.Tensor]:
            outs = pred(ctx, ctx_idx, tgt_list, independent_targets=True, context_reads_target=c)
            assert isinstance(outs, list)
            assert [o.shape for o in outs] == [(B, m, D) for m in _RAGGED_LENGTHS]
            cat = torch.cat(outs, dim=1)
            return cat, F.mse_loss(cat, targets)

        eq = check_step_equivalence(_ref_seq, _opt_ragged, tracked, atol=1e-5, rtol=1e-4)
        assert eq.passed, (crt, eq)

    # Visibility isolation and deliberate leak control on MaskedPredictor.forward.
    tgt_pert = [t.clone() for t in tgt_list]
    tgt_pert[1] = perm[:, -_RAGGED_LENGTHS[1] :]
    c0 = ctx.detach()
    for crt in (False, True):
        vis_ok = check_visibility(
            lambda c_in, *blks, cr=crt: pred(
                c_in, ctx_idx, list(blks), independent_targets=True, context_reads_target=cr
            )[0],
            (c0, *tgt_list),
            (c0, *tgt_pert),
            grad_input_index=0,
        )
        assert vis_ok.passed, (crt, vis_ok)

    vis_leak = check_visibility(
        lambda c_in, *blks: pred(
            c_in, ctx_idx, list(blks), independent_targets=False, context_reads_target=True
        )[0],
        (c0, *tgt_list),
        (c0, *tgt_pert),
        grad_input_index=0,
    )
    assert not vis_leak.passed
    assert vis_leak.max_output_delta > 1e-4
    assert vis_leak.max_grad_delta is not None and vis_leak.max_grad_delta > 1e-4

    # 2. MaskedPredictor.forward_relations with unequal-length 2D relations matches sequential calls.
    for vis, crt in (("isolated", False), ("isolated", True), ("causal", False)):
        rels = [
            PredictionRelation(
                name=f"blk_{i}", source="ctx", target="tgt",
                source_indices=ctx_idx, target_indices=blk,
                group="targets", visibility=vis, context_reads_target=crt,
            )
            for i, blk in enumerate(tgt_list)
        ]

        def _ref_rel_seq(rel_seq: list[PredictionRelation] = rels) -> tuple[torch.Tensor, torch.Tensor]:
            outs = [pred.forward_relations(ctx, [r])[r.name] for r in rel_seq]
            cat = torch.cat(outs, dim=1)
            return cat, F.mse_loss(cat, targets)

        def _opt_rel_batched(rel_seq: list[PredictionRelation] = rels) -> tuple[torch.Tensor, torch.Tensor]:
            out_dict = pred.forward_relations(ctx, rel_seq)
            assert list(out_dict.keys()) == [r.name for r in rel_seq]
            cat = torch.cat(list(out_dict.values()), dim=1)
            return cat, F.mse_loss(cat, targets)

        eq_rel = check_step_equivalence(_ref_rel_seq, _opt_rel_batched, tracked, atol=1e-5, rtol=1e-4)
        assert eq_rel.passed, (vis, crt, eq_rel)

        rel_vis_ok = check_visibility(
            lambda c_in, *blks, v=vis, cr=crt: pred.forward_relations(
                c_in,
                [
                    PredictionRelation(
                        name=f"blk_{i}", source="ctx", target="tgt",
                        source_indices=ctx_idx, target_indices=blk,
                        group="targets", visibility=v, context_reads_target=cr,
                    )
                    for i, blk in enumerate(blks)
                ],
            )["blk_0"],
            (c0, *tgt_list),
            (c0, *tgt_pert),
            grad_input_index=0,
        )
        assert rel_vis_ok.passed, (vis, crt, rel_vis_ok)

    # Full visibility unequal-length 2D relations attend jointly (matches independent_targets=False)
    # and deliberately leak branch 1 into branch 0.
    full_rels = [
        PredictionRelation(
            name=f"full_{i}", source="ctx", target="tgt",
            source_indices=ctx_idx, target_indices=blk,
            group="targets", visibility="full",
        )
        for i, blk in enumerate(tgt_list)
    ]
    eq_full = check_step_equivalence(
        lambda: (
            (cat := torch.cat(pred(ctx, ctx_idx, tgt_list, independent_targets=False), dim=1)),
            F.mse_loss(cat, targets),
        ),
        lambda: (
            (cat := torch.cat(list(pred.forward_relations(ctx, full_rels).values()), dim=1)),
            F.mse_loss(cat, targets),
        ),
        tracked,
        atol=1e-5,
        rtol=1e-4,
    )
    assert eq_full.passed, eq_full

    full_rel_leak = check_visibility(
        lambda c_in, *blks: pred.forward_relations(
            c_in,
            [
                PredictionRelation(
                    name=f"full_{i}", source="ctx", target="tgt",
                    source_indices=ctx_idx, target_indices=blk,
                    group="targets", visibility="full",
                )
                for i, blk in enumerate(blks)
            ],
        )["full_0"],
        (c0, *tgt_list),
        (c0, *tgt_pert),
        grad_input_index=0,
    )
    assert not full_rel_leak.passed
    assert full_rel_leak.max_output_delta > 1e-4
    assert full_rel_leak.max_grad_delta is not None and full_rel_leak.max_grad_delta > 1e-4
