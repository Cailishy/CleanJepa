"""Known-answer tests for CleanJepa 2.0 execution primitives and optional Triton prefix attention."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from cleanjepa import (
    PredictionGraph,
    PredictionRelation,
    RDMReg,
    SIGReg,
    SVReg,
    VICReg,
    VISReg,
    check_step_equivalence,
    check_visibility,
    plan_execution,
    visibility_attention_mask,
)
from cleanjepa.models.vit import TransformerBlock
from cleanjepa.primitives import (
    VALID_ATTENTION_BACKENDS,
    _resolve_shared_prefix_backend,
    encode_once_and_gather,
    execute_branch_transformer,
    gather_tokens,
    reduce_stat_axes,
    resolve_target,
    shared_prefix_sdpa,
)
from cleanjepa.systems import scaling
from cleanjepa.systems.prefix_attn_kernel import (
    HAS_TRITON,
    fused_branch_prefix_attention,
)


def _naive_branch_prefix_sdpa(
    q_p: torch.Tensor,
    k_p: torch.Tensor,
    v_p: torch.Tensor,
    q_b: torch.Tensor,
    k_b: torch.Tensor,
    v_b: torch.Tensor,
    *,
    causal_prefix: bool,
    causal_branches: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Explicit K-loop reference for `shared_prefix_sdpa`."""
    C = q_p.size(2)
    K, M = q_b.size(1), q_b.size(3)
    out_p = (
        F.scaled_dot_product_attention(q_p, k_p, v_p, is_causal=causal_prefix)
        if C > 0
        else torch.empty_like(q_p)
    )
    mask: torch.Tensor | None = None
    if causal_branches and C > 0:
        mask = torch.cat(
            [
                torch.ones((M, C), dtype=torch.bool, device=q_b.device),
                torch.tril(torch.ones((M, M), dtype=torch.bool, device=q_b.device)),
            ],
            dim=1,
        )
    outs = []
    for k in range(K):
        k_cat = torch.cat([k_p, k_b[:, k]], dim=2) if C > 0 else k_b[:, k]
        v_cat = torch.cat([v_p, v_b[:, k]], dim=2) if C > 0 else v_b[:, k]
        if C == 0:
            out_k = F.scaled_dot_product_attention(q_b[:, k], k_cat, v_cat, is_causal=causal_branches)
        else:
            out_k = F.scaled_dot_product_attention(q_b[:, k], k_cat, v_cat, attn_mask=mask)
        outs.append(out_k)
    return out_p, torch.stack(outs, dim=1)


@pytest.mark.parametrize(
    "causal_prefix,causal_branches", [(False, False), (True, True), (True, False), (False, True)]
)
@pytest.mark.parametrize("prefix_len", [7, 0])
@pytest.mark.parametrize("backend", ["sdpa", "packed", "auto"])
def test_shared_prefix_sdpa_forward_and_all_six_gradients(
    causal_prefix: bool,
    causal_branches: bool,
    prefix_len: int,
    backend: str,
) -> None:
    torch.manual_seed(0)
    B, K, H, C, M, Dh = 2, 3, 4, prefix_len, 5, 16
    q_p = torch.randn(B, H, C, Dh, requires_grad=True)
    k_p = torch.randn(B, H, C, Dh, requires_grad=True)
    v_p = torch.randn(B, H, C, Dh, requires_grad=True)
    q_b = torch.randn(B, K, H, M, Dh, requires_grad=True)
    k_b = torch.randn(B, K, H, M, Dh, requires_grad=True)
    v_b = torch.randn(B, K, H, M, Dh, requires_grad=True)
    w_p = torch.randn(B, H, C, Dh)
    w_b = torch.randn(B, K, H, M, Dh)

    def _run(fn):
        op, ob = fn(
            q_p,
            k_p,
            v_p,
            q_b,
            k_b,
            v_b,
            causal_prefix=causal_prefix,
            causal_branches=causal_branches,
        )
        loss = (op * w_p).sum() + (ob * w_b).sum()
        packed = torch.cat([op.reshape(B, -1), ob.reshape(B, -1)], dim=1)
        return packed, loss

    eq = check_step_equivalence(
        lambda: _run(_naive_branch_prefix_sdpa),
        lambda: _run(lambda *a, **kw: shared_prefix_sdpa(*a, **kw, backend=backend)),
        [q_p, k_p, v_p, q_b, k_b, v_b],
        atol=1e-6,
        rtol=1e-5,
    )
    assert eq.passed
    assert eq.max_output_delta < 1e-6
    assert eq.max_grad_delta < 1e-5


@pytest.mark.parametrize("causal", [False, True])
def test_shared_prefix_sdpa_gradcheck_fp64(causal: bool) -> None:
    torch.manual_seed(11)
    B, K, H, C, M, Dh = 1, 2, 2, 3, 2, 4
    inputs = (
        torch.randn(B, H, C, Dh, dtype=torch.float64, requires_grad=True),
        torch.randn(B, H, C, Dh, dtype=torch.float64, requires_grad=True),
        torch.randn(B, H, C, Dh, dtype=torch.float64, requires_grad=True),
        torch.randn(B, K, H, M, Dh, dtype=torch.float64, requires_grad=True),
        torch.randn(B, K, H, M, Dh, dtype=torch.float64, requires_grad=True),
        torch.randn(B, K, H, M, Dh, dtype=torch.float64, requires_grad=True),
    )
    assert torch.autograd.gradcheck(
        lambda *args: shared_prefix_sdpa(
            *args, causal_prefix=causal, causal_branches=causal, backend="sdpa"
        ),
        inputs,
        eps=1e-6,
        atol=1e-5,
        rtol=1e-4,
    )
    # CPU fallback for fused_branch_prefix_attention matches use_triton=False identically.
    q_b, k_p, v_p, k_b, v_b = inputs[3], inputs[1], inputs[2], inputs[4], inputs[5]
    out_auto = fused_branch_prefix_attention(q_b, k_p, v_p, k_b, v_b, causal_branches=causal, use_triton=True)
    out_pt = fused_branch_prefix_attention(q_b, k_p, v_p, k_b, v_b, causal_branches=causal, use_triton=False)
    assert torch.equal(out_auto, out_pt)


def test_shared_prefix_sdpa_visibility_and_causal_leak_control() -> None:
    torch.manual_seed(1)
    B, K, H, C, M, Dh = 2, 3, 2, 6, 4, 8
    q_p = torch.randn(B, H, C, Dh)
    k_p = torch.randn(B, H, C, Dh)
    v_p = torch.randn(B, H, C, Dh)
    q_b = torch.randn(B, K, H, M, Dh)
    k_b = torch.randn(B, K, H, M, Dh)
    v_b = torch.randn(B, K, H, M, Dh)

    # Perturbing branch 1 must leave out_prefix and branch 0 (and their prefix grad) unchanged.
    q_b_pert = q_b.clone()
    k_b_pert = k_b.clone()
    v_b_pert = v_b.clone()
    q_b_pert[:, 1] = torch.randn_like(q_b[:, 1])
    k_b_pert[:, 1] = torch.randn_like(k_b[:, 1])
    v_b_pert[:, 1] = torch.randn_like(v_b[:, 1])

    iso = check_visibility(
        lambda kp, qb, kb, vb: shared_prefix_sdpa(q_p, kp, v_p, qb, kb, vb)[1][:, 0],
        (k_p, q_b, k_b, v_b),
        (k_p, q_b_pert, k_b_pert, v_b_pert),
        grad_input_index=0,
    )
    assert iso.passed

    # Perturbing future tokens in branch 0 leaves earlier branch tokens unchanged iff causal.
    k_b_fut = k_b.clone()
    v_b_fut = v_b.clone()
    k_b_fut[:, 0, :, 2:] = torch.randn_like(k_b[:, 0, :, 2:])
    v_b_fut[:, 0, :, 2:] = torch.randn_like(v_b[:, 0, :, 2:])

    causal_ok = check_visibility(
        lambda kp, kb, vb: shared_prefix_sdpa(
            q_p, kp, v_p, q_b, kb, vb, causal_prefix=True, causal_branches=True
        )[1][:, 0, :, :2],
        (k_p, k_b, v_b),
        (k_p, k_b_fut, v_b_fut),
        grad_input_index=0,
    )
    assert causal_ok.passed

    non_causal_control = check_visibility(
        lambda kp, kb, vb: shared_prefix_sdpa(
            q_p, kp, v_p, q_b, kb, vb, causal_prefix=False, causal_branches=False
        )[1][:, 0, :, :2],
        (k_p, k_b, v_b),
        (k_p, k_b_fut, v_b_fut),
        grad_input_index=0,
    )
    assert not non_causal_control.passed
    assert non_causal_control.max_output_delta > 1e-4


def _reference_k_loop_transformer(
    blocks: nn.ModuleList,
    prefix: torch.Tensor,
    branches: torch.Tensor,
    *,
    visibility: str,
    context_reads_target: bool,
    norm: nn.Module | None = None,
    out_proj: nn.Module | None = None,
) -> torch.Tensor:
    """Explicit K-pass (or joint for `full`) reference implementation."""
    B, C, _ = prefix.shape
    _, K, M, _ = branches.shape

    if visibility == "full":
        x = torch.cat([prefix, branches.flatten(1, 2)], dim=1) if C > 0 else branches.flatten(1, 2)
        for blk in blocks:
            x = blk(x)
        out = x[:, C:].reshape(B, K, M, -1)
    else:
        mask: torch.Tensor | None = None
        if not context_reads_target:
            mask = visibility_attention_mask(C, M, visibility=visibility, device=prefix.device)
        outs = []
        for k in range(K):
            x = torch.cat([prefix, branches[:, k]], dim=1) if C > 0 else branches[:, k]
            for blk in blocks:
                x = blk(x, attn_mask=mask)
            outs.append(x[:, C:])
        out = torch.stack(outs, dim=1)

    if norm is not None:
        out = norm(out)
    if out_proj is not None:
        out = out_proj(out)
    return out


@pytest.mark.parametrize(
    "visibility,context_reads_target",
    [
        ("isolated", False),
        ("causal", False),
        ("isolated", True),
        ("full", True),
    ],
)
@pytest.mark.parametrize("depth", [1, 3])
@pytest.mark.parametrize("skip_final", [True, False])
@pytest.mark.parametrize("backend", ["auto", "packed", "sdpa"])
def test_execute_branch_transformer_equivalence_all_modes(
    visibility: str,
    context_reads_target: bool,
    depth: int,
    skip_final: bool,
    backend: str,
) -> None:
    if context_reads_target and backend != "auto":
        return
    torch.manual_seed(2)
    B, C, K, M, D = 2, 6, 3, 4, 16
    blocks = nn.ModuleList(TransformerBlock(D, heads=4, mlp_ratio=2.0) for _ in range(depth))
    norm = nn.LayerNorm(D)
    out_proj = nn.Linear(D, 12)
    prefix = torch.randn(B, C, D, requires_grad=True)
    branches = torch.randn(B, K, M, D, requires_grad=True)
    targets = torch.randn(B, K, M, 12)
    tracked = [*blocks.parameters(), *norm.parameters(), *out_proj.parameters(), prefix, branches]

    def _ref():
        out = _reference_k_loop_transformer(
            blocks,
            prefix,
            branches,
            visibility=visibility,
            context_reads_target=context_reads_target,
            norm=norm,
            out_proj=out_proj,
        )
        return out, F.mse_loss(out, targets)

    def _opt():
        out = execute_branch_transformer(
            blocks,
            prefix,
            branches,
            visibility=visibility,
            context_reads_target=context_reads_target,
            skip_final_prefix_mlp=skip_final,
            backend=backend,
            norm=norm,
            out_proj=out_proj,
        )
        return out, F.mse_loss(out, targets)

    eq = check_step_equivalence(_ref, _opt, tracked, atol=1e-5, rtol=1e-4)
    assert eq.passed
    assert eq.max_output_delta < 1e-5
    assert eq.max_grad_delta < 1e-5


def test_execute_branch_transformer_packed_vs_sdpa_and_auto_dispatch() -> None:
    assert VALID_ATTENTION_BACKENDS == ("auto", "packed", "sdpa", "triton")
    # Deterministic auto-dispatch policy via select_shared_prefix_backend.
    assert (
        _resolve_shared_prefix_backend(
            "auto", batch_size=4, prefix_len=128, num_branches=8, branch_len=16,
            dim=256, num_heads=4, is_cuda=False,
        )
        == "packed"
    )
    assert (
        _resolve_shared_prefix_backend(
            "auto", batch_size=4, prefix_len=1568, num_branches=4, branch_len=256,
            dim=256, num_heads=4, is_cuda=False,
        )
        == "packed"
    )
    # High cross-branch overhead ratio (4.17x > 4.0x) switches off packed even at C + KM = 1280.
    assert (
        _resolve_shared_prefix_backend(
            "auto", batch_size=4, prefix_len=256, num_branches=16, branch_len=64,
            dim=256, num_heads=4, is_cuda=False,
        )
        == "sdpa"
    )
    # Sequence length C + KM = 3072 > 2592 switches off packed even with modest overhead ratio.
    assert (
        _resolve_shared_prefix_backend(
            "auto", batch_size=4, prefix_len=2048, num_branches=4, branch_len=256,
            dim=256, num_heads=4, is_cuda=False,
        )
        == "sdpa"
    )
    assert (
        _resolve_shared_prefix_backend(
            "auto", batch_size=4, prefix_len=64, num_branches=1, branch_len=16,
            dim=256, num_heads=4, is_cuda=False,
        )
        == "sdpa"
    )
    assert (
        _resolve_shared_prefix_backend(
            "auto", batch_size=4, prefix_len=0, num_branches=4, branch_len=16,
            dim=256, num_heads=4, is_cuda=False,
        )
        == "sdpa"
    )
    assert (
        _resolve_shared_prefix_backend(
            "sdpa", batch_size=4, prefix_len=128, num_branches=8, branch_len=16,
            dim=256, num_heads=4, is_cuda=False,
        )
        == "sdpa"
    )

    # Direct packed vs sdpa parity for both C > 0 and C == 0.
    torch.manual_seed(9)
    for prefix_len in (6, 0):
        B, K, M, D = 2, 3, 4, 16
        blocks = nn.ModuleList(TransformerBlock(D, heads=4, mlp_ratio=2.0) for _ in range(2))
        prefix = torch.randn(B, prefix_len, D, requires_grad=True)
        branches = torch.randn(B, K, M, D, requires_grad=True)
        targets = torch.randn(B, K, M, D)
        tracked = [*blocks.parameters(), prefix, branches]

        def _run_backend(
            vis: str,
            backend: str,
            blks: nn.ModuleList = blocks,
            pref: torch.Tensor = prefix,
            br: torch.Tensor = branches,
            tgt: torch.Tensor = targets,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out = execute_branch_transformer(blks, pref, br, visibility=vis, backend=backend)
            return out, F.mse_loss(out, tgt)

        for vis in ("isolated", "causal"):
            eq = check_step_equivalence(
                lambda v=vis, fn=_run_backend: fn(v, "sdpa"),
                lambda v=vis, fn=_run_backend: fn(v, "packed"),
                tracked,
                atol=1e-5,
                rtol=1e-4,
            )
            assert eq.passed, (prefix_len, vis, eq)


def test_execute_branch_transformer_visibility_and_leak_control() -> None:
    torch.manual_seed(3)
    B, C, K, M, D = 2, 6, 3, 4, 16
    blocks = nn.ModuleList(TransformerBlock(D, heads=4, mlp_ratio=2.0) for _ in range(3))
    prefix = torch.randn(B, C, D)
    branches = torch.randn(B, K, M, D)
    branches_pert = branches.clone()
    branches_pert[:, 1] = torch.randn_like(branches[:, 1])

    for vis, ctx_reads in [("isolated", False), ("causal", False), ("isolated", True)]:
        backends = ("packed", "sdpa") if not ctx_reads else ("auto",)
        for backend in backends:
            res = check_visibility(
                lambda p, b, v=vis, c=ctx_reads, bk=backend: execute_branch_transformer(
                    blocks, p, b, visibility=v, context_reads_target=c, backend=bk
                )[:, 0],
                (prefix, branches),
                (prefix, branches_pert),
                grad_input_index=0,
            )
            assert res.passed, (vis, ctx_reads, backend)

    # Deliberate leak control: visibility="full" couples branch 1 into branch 0 and prefix grad.
    leak = check_visibility(
        lambda p, b: execute_branch_transformer(
            blocks, p, b, visibility="full", context_reads_target=True
        )[:, 0],
        (prefix, branches),
        (prefix, branches_pert),
        grad_input_index=0,
    )
    assert not leak.passed
    assert leak.max_output_delta > 1e-4
    assert leak.max_grad_delta is not None and leak.max_grad_delta > 1e-4

    # Causal future-perturbation test vs isolated leak control.
    branches_future = branches.clone()
    branches_future[:, 0, 2:] = torch.randn_like(branches[:, 0, 2:])
    causal_future = check_visibility(
        lambda p, b: execute_branch_transformer(blocks, p, b, visibility="causal")[:, 0, :2],
        (prefix, branches),
        (prefix, branches_future),
        grad_input_index=0,
    )
    assert causal_future.passed

    iso_future_leak = check_visibility(
        lambda p, b: execute_branch_transformer(blocks, p, b, visibility="isolated")[:, 0, :2],
        (prefix, branches),
        (prefix, branches_future),
        grad_input_index=0,
    )
    assert not iso_future_leak.passed


def test_execute_branch_transformer_accepts_execution_plan_and_custom_block() -> None:
    torch.manual_seed(4)
    B, C, K, M, D = 2, 5, 3, 3, 16

    class _CustomAttn(nn.Module):
        def __init__(self, dim: int, num_heads: int) -> None:
            super().__init__()
            self.num_heads = num_heads
            self.qkv = nn.Linear(dim, 3 * dim)
            self.proj = nn.Linear(dim, dim)

    class _CustomBlock(nn.Module):
        def __init__(self, dim: int, num_heads: int) -> None:
            super().__init__()
            self.norm1 = nn.LayerNorm(dim)
            self.attn = _CustomAttn(dim, num_heads)
            self.norm2 = nn.LayerNorm(dim)
            self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

        def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
            bx, lx, dx = x.shape
            h = self.norm1(x)
            nh = self.attn.num_heads
            qkv = self.attn.qkv(h).reshape(bx, lx, 3, nh, dx // nh).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            x = x + self.attn.proj(a.transpose(1, 2).reshape(bx, lx, dx))
            return x + self.mlp(self.norm2(x))

    blocks = nn.ModuleList(_CustomBlock(D, num_heads=4) for _ in range(2))
    prefix = torch.randn(B, C, D, requires_grad=True)
    branches = torch.randn(B, K, M, D, requires_grad=True)
    (plan,) = plan_execution(
        [
            PredictionRelation(
                name=f"branch_{k}",
                source="history",
                target="future",
                group="rollouts",
                visibility="causal",
            )
            for k in range(K)
        ]
    )

    out_plan = execute_branch_transformer(blocks, prefix, branches, plan=plan)
    out_ref = _reference_k_loop_transformer(
        blocks, prefix, branches, visibility="causal", context_reads_target=False
    )
    torch.testing.assert_close(out_plan, out_ref, atol=1e-5, rtol=1e-5)


def test_execute_branch_transformer_token_counts_verify_prefix_reuse_and_final_skip() -> None:
    torch.manual_seed(6)
    B, C, K, M, D = 2, 6, 3, 4, 16
    blocks = nn.ModuleList(TransformerBlock(D, heads=4, mlp_ratio=2.0) for _ in range(2))
    prefix = torch.randn(B, C, D)
    branches = torch.randn(B, K, M, D)

    def _count_mlp_tokens(
        visibility: str, context_reads_target: bool, backend: str = "auto"
    ) -> list[int]:
        counts = [0, 0]
        hooks = []
        for idx, blk in enumerate(blocks):
            hooks.append(
                blk.mlp.register_forward_hook(
                    lambda _m, inp, _out, i=idx: counts.__setitem__(
                        i, counts[i] + inp[0].numel() // D
                    )
                )
            )
        try:
            execute_branch_transformer(
                blocks,
                prefix,
                branches,
                visibility=visibility,
                context_reads_target=context_reads_target,
                skip_final_prefix_mlp=True,
                backend=backend,
            )
        finally:
            for h in hooks:
                h.remove()
        return counts

    # Shared-prefix (both packed and two-phase sdpa): layer 0 processes B*(C + K*M), final skips B*C.
    for backend in ("packed", "sdpa"):
        assert _count_mlp_tokens("isolated", False, backend) == [B * (C + K * M), B * K * M]
        assert _count_mlp_tokens("causal", False, backend) == [B * (C + K * M), B * K * M]
    # Folded-batch: layer 0 processes B*K*(C + M), final layer skips B*K*C dead prefix tokens.
    assert _count_mlp_tokens("isolated", True) == [B * K * (C + M), B * K * M]
    # Joint: layer 0 processes B*(C + K*M), final layer skips B*C dead prefix tokens.
    assert _count_mlp_tokens("full", True) == [B * (C + K * M), B * K * M]


_BRANCH_MODES = [("isolated", False), ("causal", False), ("isolated", True), ("full", True)]


class _ScaledTransformerBlock(TransformerBlock):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__(dim, heads=heads, mlp_ratio=2.0)
        self.scale = nn.Parameter(torch.linspace(0.7, 1.3, dim))

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        return super().forward(x, attn_mask) * self.scale


@pytest.mark.parametrize("vis,crt", _BRANCH_MODES)
@pytest.mark.parametrize("mixed", [False, True])
def test_execute_branch_transformer_subclass_grad(vis: str, crt: bool, mixed: bool) -> None:
    torch.manual_seed(7)
    B, C, K, M, D = 2, 5, 3, 4, 16
    s0, s1 = _ScaledTransformerBlock(D, 4), _ScaledTransformerBlock(D, 4)
    blocks = nn.ModuleList(
        [TransformerBlock(D, 4, 2.0), s1, TransformerBlock(D, 4, 2.0)] if mixed else [s0, s1]
    )
    norm, out_proj = nn.LayerNorm(D), nn.Linear(D, 12)
    p, b = torch.randn(B, C, D, requires_grad=True), torch.randn(B, K, M, D, requires_grad=True)
    tgt = torch.randn(B, K, M, 12)
    tracked = [*blocks.parameters(), *norm.parameters(), *out_proj.parameters(), p, b]
    kw = dict(visibility=vis, context_reads_target=crt, norm=norm, out_proj=out_proj)

    def _eval(out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return out, F.mse_loss(out, tgt)

    assert check_step_equivalence(
        lambda: _eval(_reference_k_loop_transformer(blocks, p, b, **kw)),
        lambda: _eval(execute_branch_transformer(blocks, p, b, backend="packed", **kw)),
        tracked, atol=1e-6, rtol=1e-5,
    ).passed
    F.mse_loss(execute_branch_transformer(blocks, p, b, backend="sdpa", **kw), tgt).backward()
    checked = [s1] if mixed else [s0, s1]
    assert all(s.scale.grad is not None and s.scale.grad.abs().max() > 0 for s in checked)


@pytest.mark.parametrize("vis,crt", _BRANCH_MODES)
def test_execute_branch_transformer_active_dropout_matched_rng(vis: str, crt: bool) -> None:
    torch.manual_seed(8)
    B, C, K, M, D = 2, 5, 3, 4, 16
    blocks = nn.ModuleList(TransformerBlock(D, 4, 2.0, dropout=0.25) for _ in range(2)).train()
    p, b = torch.randn(B, C, D, requires_grad=True), torch.randn(B, K, M, D, requires_grad=True)
    tgt = torch.randn(B, K, M, D)
    kw = dict(visibility=vis, context_reads_target=crt)

    def _run(use_opt: bool, seed: int = 123) -> tuple[torch.Tensor, torch.Tensor]:
        torch.manual_seed(seed)
        out = (
            execute_branch_transformer(blocks, p, b, backend="packed", **kw)
            if use_opt else _reference_k_loop_transformer(blocks, p, b, **kw)
        )
        return out, F.mse_loss(out, tgt)

    assert check_step_equivalence(
        lambda: _run(False), lambda: _run(True), [*blocks.parameters(), p, b], atol=1e-6, rtol=1e-5
    ).passed
    assert not torch.allclose(_run(True, 123)[0], _run(True, 124)[0])


def test_execute_branch_transformer_hooks_and_nomask_blocks() -> None:
    torch.manual_seed(9)
    B, C, K, M, D = 2, 4, 3, 3, 16
    blocks = nn.ModuleList(TransformerBlock(D, 4, 2.0) for _ in range(2))
    p, b = torch.randn(B, C, D), torch.randn(B, K, M, D)
    seen: list[int] = []
    blocks[0].register_forward_pre_hook(lambda _m, x: (seen.append(0), (x[0] * 1.1,))[1])
    blocks[1].register_forward_hook(lambda _m, _i, y: (seen.append(1), y * 0.9)[1])
    kw = dict(visibility="isolated", context_reads_target=False)
    out = execute_branch_transformer(blocks, p, b, backend="packed", **kw)
    assert seen == [0, 1] * K
    torch.testing.assert_close(out, _reference_k_loop_transformer(blocks, p, b, **kw))
    lin = nn.Linear(D, D)
    for vis in ("full", "isolated"):
        out_lin = execute_branch_transformer([lin], p, b, visibility=vis, context_reads_target=True)
        torch.testing.assert_close(out_lin, lin(b))


def test_execute_branch_transformer_checkpoint_and_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(10)
    holder = nn.Module()
    holder.blocks = nn.ModuleList(TransformerBlock(16, 4, 2.0) for _ in range(2))
    p, b = torch.randn(2, 4, 16, requires_grad=True), torch.randn(2, 3, 3, 16, requires_grad=True)
    calls, seen, orig, tracked = [], [], scaling.checkpoint, [*holder.parameters(), p, b]
    monkeypatch.setattr(scaling, "checkpoint", lambda *a, **k: (calls.append(1), orig(*a, **k))[1])
    scaling.apply_activation_checkpointing(holder)
    for vis, crt, expected in [("isolated", False, 6), ("full", True, 2)]:
        kw = dict(visibility=vis, context_reads_target=crt)
        ref = _reference_k_loop_transformer(holder.blocks, p, b, **kw)
        calls.clear()
        opt = execute_branch_transformer(holder.blocks, p, b, backend="packed", **kw)
        assert len(calls) == expected
        torch.testing.assert_close(opt, ref)
        go = torch.autograd.grad(opt.square().mean(), tracked)
        torch.testing.assert_close(go, torch.autograd.grad(ref.square().mean(), tracked))
    scaling.remove_activation_checkpointing(holder)
    for reg in ("register_full_backward_pre_hook", "register_full_backward_hook"):
        with getattr(holder.blocks[0], reg)(lambda *_a: seen.append(1)):
            execute_branch_transformer(holder.blocks, p, b, backend="packed").sum().backward()
    assert len(seen) == 6


def test_execute_branch_transformer_checkpoint_folded(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(11)
    B, C, K, M, D = 2, 5, 3, 4, 16
    holder = nn.Module()
    holder.blocks = nn.ModuleList(TransformerBlock(D, 4, 2.0) for _ in range(2))
    p, b = torch.randn(B, C, D, requires_grad=True), torch.randn(B, K, M, D, requires_grad=True)
    tracked = [*holder.parameters(), p, b]
    kw = dict(visibility="isolated", context_reads_target=True)

    ref_out = execute_branch_transformer(holder.blocks, p, b, **kw)
    ref_grads = torch.autograd.grad(ref_out.square().mean(), tracked)

    calls: list[tuple[tuple[int, ...], int]] = []
    orig_ckpt = scaling.checkpoint

    def _spy_ckpt(fn, *args, **kwargs):
        calls.append((tuple(args[0].shape), kwargs.get("output_start", 0)))
        return orig_ckpt(fn, *args, **kwargs)

    monkeypatch.setattr(scaling, "checkpoint", _spy_ckpt)
    scaling.apply_activation_checkpointing(holder)
    ckpt_out = execute_branch_transformer(holder.blocks, p, b, **kw)
    ckpt_grads = torch.autograd.grad(ckpt_out.square().mean(), tracked)
    assert calls == [((B * K, C + M, D), 0), ((B * K, C + M, D), C)]
    torch.testing.assert_close(ckpt_out, ref_out)
    torch.testing.assert_close(ckpt_grads, ref_grads)

    scaling.remove_activation_checkpointing(holder)
    orig_fwd = holder.blocks[1].forward

    def _override(x: torch.Tensor) -> torch.Tensor:
        return orig_fwd(x) + 0.5

    holder.blocks[1].forward = _override  # type: ignore[method-assign]
    scaling.apply_activation_checkpointing(holder)
    calls.clear()
    over_out = execute_branch_transformer(holder.blocks, p, b, **kw)
    assert calls == [((B, C + M, D), 0)] * (2 * K)
    torch.testing.assert_close(over_out, ref_out + 0.5)


def test_gather_tokens_resolve_target_and_encode_once_and_gather() -> None:
    # Known-answer 2D and 3D token gathering.
    tokens = torch.arange(2 * 5 * 3, dtype=torch.float32).reshape(2, 5, 3)
    idx_2d = torch.tensor([[4, 1], [0, 3]])
    gathered_2d = gather_tokens(tokens, idx_2d)
    assert gathered_2d.shape == (2, 2, 3)
    assert torch.equal(gathered_2d[0, 0], tokens[0, 4])
    assert torch.equal(gathered_2d[1, 1], tokens[1, 3])

    idx_3d = torch.tensor([[[0, 2], [3, 4]], [[4, 1], [2, 0]]])
    gathered_3d = gather_tokens(tokens, idx_3d)
    assert gathered_3d.shape == (2, 2, 2, 3)
    assert torch.equal(gathered_3d[1, 0, 1], tokens[1, 1])

    # resolve_target honors stop_gradient flag.
    x = torch.randn(2, 4, requires_grad=True)
    assert not resolve_target(x, stop_gradient=True).requires_grad
    assert resolve_target(x, stop_gradient=False).requires_grad

    # encode_once_and_gather calls shared encoders once and respects stop_gradient_target.
    calls = {"ctx": 0, "tgt": 0}
    ctx_lin = nn.Linear(4, 4)
    tgt_lin = nn.Linear(4, 4)

    def enc_ctx(inp: torch.Tensor) -> torch.Tensor:
        calls["ctx"] += 1
        return ctx_lin(inp)

    def enc_tgt(inp: torch.Tensor) -> torch.Tensor:
        calls["tgt"] += 1
        return tgt_lin(inp)

    raw_ctx = torch.randn(2, 5, 4)
    raw_tgt = torch.randn(2, 5, 4)
    graph = PredictionGraph(
        tuple(
            PredictionRelation(
                name=f"blk_{k}",
                source="ctx",
                target="tgt",
                source_indices=idx_2d,
                target_indices=idx_3d[:, k],
                visibility="isolated",
                stop_gradient_target=True,
            )
            for k in range(2)
        )
    )
    out = encode_once_and_gather({"ctx": enc_ctx, "tgt": enc_tgt}, {"ctx": raw_ctx, "tgt": raw_tgt}, graph)
    assert calls == {"ctx": 1, "tgt": 1}
    assert list(out.keys()) == ["blk_0", "blk_1"]
    assert out["blk_0"][0].requires_grad
    assert not out["blk_0"][1].requires_grad

    # Symmetric multi-view relations share nodes as both source and stop-grad target.
    sym_calls = {"v0": 0, "v1": 0}
    shared_enc = nn.Linear(4, 4)

    def _make_counter(name: str):
        def _fn(inp: torch.Tensor) -> torch.Tensor:
            sym_calls[name] += 1
            return shared_enc(inp)

        return _fn

    sym_graph = PredictionGraph(
        (
            PredictionRelation("v0_to_v1", "v0", "v1", stop_gradient_target=True),
            PredictionRelation("v1_to_v0", "v1", "v0", stop_gradient_target=True),
        )
    )
    sym_out = encode_once_and_gather(
        {"v0": _make_counter("v0"), "v1": _make_counter("v1")},
        {"v0": torch.randn(3, 4), "v1": torch.randn(3, 4)},
        sym_graph,
    )
    assert sym_calls == {"v0": 1, "v1": 1}
    assert sym_out["v0_to_v1"][0].requires_grad and not sym_out["v0_to_v1"][1].requires_grad
    assert sym_out["v1_to_v0"][0].requires_grad and not sym_out["v1_to_v0"][1].requires_grad

    # Differentiable target (stop_gradient_target=False) keeps gradients flowing to target encoder.
    diff_rel = PredictionRelation("diff", "ctx", "tgt", stop_gradient_target=False)
    diff_out = encode_once_and_gather(
        {"ctx": ctx_lin, "tgt": tgt_lin}, {"ctx": raw_ctx, "tgt": raw_tgt}, [diff_rel]
    )
    assert diff_out["diff"][0].requires_grad and diff_out["diff"][1].requires_grad


def test_reduce_stat_axes_known_answer_and_regularizer_parity() -> None:
    # Hand-computed (B=2, V=2, D=2):
    # view 0 samples: [0, 0], [2, 4] -> biased var across B: [1.0, 4.0]
    # view 1 samples: [10, 0], [16, 8] -> biased var across B: [9.0, 16.0]
    x = torch.tensor(
        [
            [[0.0, 0.0], [10.0, 0.0]],
            [[2.0, 4.0], [16.0, 8.0]],
        ]
    )
    per_view_var = reduce_stat_axes(x, (0,), lambda g: g.var(dim=0, unbiased=False))
    expected_per_view = torch.tensor([[1.0, 4.0], [9.0, 16.0]])
    torch.testing.assert_close(per_view_var, expected_per_view, atol=1e-6, rtol=1e-6)

    # Pooled across (B, V): dim 0 values [0, 2, 10, 16] (mean 7, var 41.0);
    # dim 1 values [0, 4, 0, 8] (mean 3, var 11.0).
    pooled_var = reduce_stat_axes(x, (0, 1), lambda g: g.var(dim=0, unbiased=False))
    expected_pooled = torch.tensor([[41.0, 11.0]])
    torch.testing.assert_close(pooled_var, expected_pooled, atol=1e-6, rtol=1e-6)

    # View isolation check: perturbing view 1 leaves view 0 stats unchanged under stat_axes=(0,),
    # whereas stat_axes=(0, 1) leaks view 1 into view 0's statistics.
    x_pert = x.clone()
    x_pert[:, 1] = x_pert[:, 1] + 5.0
    assert check_visibility(
        lambda t: reduce_stat_axes(t, (0,), lambda g: g.var(dim=0, unbiased=False))[0],
        (x,),
        (x_pert,),
        grad_input_index=0,
    ).passed
    assert not check_visibility(
        lambda t: reduce_stat_axes(t, (0, 1), lambda g: g.var(dim=0, unbiased=False))[0],
        (x,),
        (x_pert,),
        grad_input_index=0,
    ).passed

    # Direct compatibility with CleanJepa regularizers (`VICReg`, `SIGReg`, `SVReg`).
    torch.manual_seed(5)
    z3 = torch.randn(6, 3, 8)
    vicreg = VICReg()
    loss_direct, _ = vicreg(z3)
    loss_reduced, _ = reduce_stat_axes(z3, (0,), vicreg)
    torch.testing.assert_close(loss_reduced, loss_direct, atol=1e-6, rtol=1e-6)

    sigreg = SIGReg(num_proj=32)
    torch.manual_seed(99)
    sig_direct = sigreg(z3)
    torch.manual_seed(99)
    sig_reduced = reduce_stat_axes(z3, (0,), sigreg)
    torch.testing.assert_close(sig_reduced, sig_direct, atol=1e-6, rtol=1e-6)

    # 4D (B, T, N, D) with stat_axes=(0, 1) matches SVReg(pool_time=True), and stat_axes=(0,) matches RDMReg & VISReg.
    z4 = torch.randn(4, 3, 2, 8)
    sv_pooled = SVReg(num_proj=32, pool_time=True)
    sv_plain = SVReg(num_proj=32, pool_time=False)
    torch.manual_seed(101)
    sv_direct, _ = sv_pooled(z4)
    torch.manual_seed(101)
    sv_reduced, _ = reduce_stat_axes(z4, (0, 1), sv_plain)
    torch.testing.assert_close(sv_reduced, sv_direct, atol=1e-6, rtol=1e-6)

    z4_pos = F.relu(z4)
    rdm = RDMReg(num_proj=32)
    torch.manual_seed(102)
    rdm_direct, _ = rdm(z4_pos)
    torch.manual_seed(102)
    rdm_reduced, _ = reduce_stat_axes(z4_pos, (0,), rdm)
    torch.testing.assert_close(rdm_reduced, rdm_direct, atol=1e-6, rtol=1e-6)

    visreg = VISReg(num_proj=32)
    torch.manual_seed(103)
    vis_direct, _ = visreg(z4)
    torch.manual_seed(103)
    vis_reduced, _ = reduce_stat_axes(z4, (0,), visreg)
    torch.testing.assert_close(vis_reduced, vis_direct, atol=1e-6, rtol=1e-6)

    # Negative axis indexing (-2 on 3D resolves to axis 1).
    view_axis_var = reduce_stat_axes(x, (-2,), lambda g: g.var(dim=0, unbiased=False))
    assert view_axis_var.shape == (2, 2)


def test_primitives_validation_boundaries() -> None:
    p = torch.randn(2, 2, 4, 8)
    b = torch.randn(2, 3, 2, 3, 8)
    with pytest.raises(ValueError, match="Unknown backend"):
        shared_prefix_sdpa(p, p, p, b, b, b, backend="invalid")
    with pytest.raises(ValueError, match="must match"):
        shared_prefix_sdpa(p, p, p, b[:, :, :1], b[:, :, :1], b[:, :, :1])

    blocks = nn.ModuleList([TransformerBlock(16, heads=4)])
    pref = torch.randn(2, 4, 16)
    br = torch.randn(2, 2, 3, 16)
    with pytest.raises(ValueError, match="context_reads_target=True"):
        execute_branch_transformer(blocks, pref, br, visibility="full", context_reads_target=False)
    with pytest.raises(ValueError, match="incompatible"):
        execute_branch_transformer(blocks, pref, br, visibility="causal", context_reads_target=True)

    with pytest.raises(ValueError, match="outside valid non-feature range"):
        reduce_stat_axes(torch.randn(2, 3, 4), (2,), lambda g: g)
    with pytest.raises(ValueError, match="Duplicate axis"):
        reduce_stat_axes(torch.randn(2, 3, 4), (0, -3), lambda g: g)
    with pytest.raises(TypeError, match="integer tensor"):
        gather_tokens(torch.randn(2, 4, 8), torch.zeros(2, 2))


@pytest.mark.skipif(
    not (HAS_TRITON and torch.cuda.is_available()),
    reason="Triton prefix-branch attention parity test requires CUDA + triton",
)
@pytest.mark.parametrize("causal_branches", [False, True])
@pytest.mark.parametrize("head_dim", [16, 32, 64, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_branch_prefix_attention_triton_cuda_parity(
    causal_branches: bool,
    head_dim: int,
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(42)
    device = torch.device("cuda")
    B, K, H, C, M = 2, 3, 4, 37, 19
    q_b = torch.randn(B, K, H, M, head_dim, device=device, dtype=dtype)
    k_p = torch.randn(B, H, C, head_dim, device=device, dtype=dtype)
    v_p = torch.randn(B, H, C, head_dim, device=device, dtype=dtype)
    k_b = torch.randn(B, K, H, M, head_dim, device=device, dtype=dtype)
    v_b = torch.randn(B, K, H, M, head_dim, device=device, dtype=dtype)
    grad_w = torch.randn_like(q_b)

    ref_in = [t.detach().clone().requires_grad_(True) for t in (q_b, k_p, v_p, k_b, v_b)]
    tri_in = [t.detach().clone().requires_grad_(True) for t in (q_b, k_p, v_p, k_b, v_b)]

    out_ref = fused_branch_prefix_attention(
        *ref_in, causal_branches=causal_branches, use_triton=False
    )
    out_tri = fused_branch_prefix_attention(
        *tri_in, causal_branches=causal_branches, use_triton=True
    )

    atol = 1e-4 if dtype == torch.float32 else 2e-2
    rtol = 1e-4 if dtype == torch.float32 else 2e-2
    torch.testing.assert_close(out_tri, out_ref, atol=atol, rtol=rtol)

    (out_ref * grad_w).sum().backward()
    (out_tri * grad_w).sum().backward()
    for r, t in zip(ref_in, tri_in, strict=True):
        assert r.grad is not None and t.grad is not None
        torch.testing.assert_close(t.grad, r.grad, atol=atol, rtol=rtol)

    # Also verify shared_prefix_sdpa end-to-end backend="triton" vs backend="sdpa".
    q_p = torch.randn(B, H, C, head_dim, device=device, dtype=dtype)
    sdpa_p, sdpa_b = shared_prefix_sdpa(
        q_p, k_p, v_p, q_b, k_b, v_b,
        causal_prefix=causal_branches,
        causal_branches=causal_branches,
        backend="sdpa",
    )
    tri_p, tri_b = shared_prefix_sdpa(
        q_p, k_p, v_p, q_b, k_b, v_b,
        causal_prefix=causal_branches,
        causal_branches=causal_branches,
        backend="triton",
    )
    torch.testing.assert_close(tri_p, sdpa_p, atol=atol, rtol=rtol)
    torch.testing.assert_close(tri_b, sdpa_b, atol=atol, rtol=rtol)
