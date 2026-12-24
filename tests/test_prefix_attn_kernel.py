"""Unit and CUDA Triton parity tests for `cleanjepa.systems.prefix_attn_kernel`."""

from __future__ import annotations

import math
import os

import pytest
import torch

from cleanjepa.relations import check_visibility
from cleanjepa.systems import prefix_attn_kernel
from cleanjepa.systems._prefix_sdpa import _branch_prefix_attention_pytorch
from cleanjepa.systems.prefix_attn_kernel import (
    HAS_TRITON,
    HAS_TRITON_BACKWARD,
    fused_branch_prefix_attention,
    supports_branch_prefix_triton,
)

_CUDA_TRITON = pytest.mark.skipif(
    os.environ.get("CLEANJEPA_TEST_CUDA") != "1"
    or not (HAS_TRITON and torch.cuda.is_available()),
    reason="Triton branch-prefix CUDA tests require CLEANJEPA_TEST_CUDA=1, CUDA, and triton",
)


def _make_inputs(
    *,
    batch: int,
    branches: int,
    heads: int,
    prefix_len: int,
    branch_len: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q_b = torch.randn(batch, branches, heads, branch_len, head_dim, generator=gen).to(
        device=device, dtype=dtype
    )
    k_p = torch.randn(batch, heads, prefix_len, head_dim, generator=gen).to(
        device=device, dtype=dtype
    )
    v_p = torch.randn(batch, heads, prefix_len, head_dim, generator=gen).to(
        device=device, dtype=dtype
    )
    k_b = torch.randn(batch, branches, heads, branch_len, head_dim, generator=gen).to(
        device=device, dtype=dtype
    )
    v_b = torch.randn(batch, branches, heads, branch_len, head_dim, generator=gen).to(
        device=device, dtype=dtype
    )
    return q_b, k_p, v_p, k_b, v_b


def _manual_branch_prefix_attention(
    q_b: torch.Tensor,
    k_p: torch.Tensor,
    v_p: torch.Tensor,
    k_b: torch.Tensor,
    v_b: torch.Tensor,
    *,
    causal_branches: bool,
) -> torch.Tensor:
    """Explicit per-branch FP32 softmax reference without SDPA fusion."""
    _, K, _, M, Dh = q_b.shape
    C = k_p.size(2)
    scale = 1.0 / math.sqrt(Dh)
    outs: list[torch.Tensor] = []
    for k in range(K):
        k_cat = torch.cat([k_p, k_b[:, k]], dim=2)  # (B, H, C + M, Dh)
        v_cat = torch.cat([v_p, v_b[:, k]], dim=2)  # (B, H, C + M, Dh)
        scores = torch.matmul(q_b[:, k], k_cat.transpose(-1, -2)) * scale  # (B, H, M, C + M)
        if causal_branches:
            mask = torch.cat(
                [
                    torch.ones((M, C), dtype=torch.bool, device=q_b.device),
                    torch.tril(torch.ones((M, M), dtype=torch.bool, device=q_b.device)),
                ],
                dim=1,
            )
            scores = scores.masked_fill(~mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        outs.append(torch.matmul(probs, v_cat))
    return torch.stack(outs, dim=1)


def _dtype_tol(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return 1e-4, 1e-4
    if dtype == torch.float16:
        return 5e-3, 5e-3
    return 2e-2, 2e-2


def test_prefix_attn_exports_and_support_matrix(monkeypatch: pytest.MonkeyPatch) -> None:
    assert HAS_TRITON_BACKWARD is HAS_TRITON

    monkeypatch.setattr(prefix_attn_kernel, "HAS_TRITON", True)
    assert supports_branch_prefix_triton(64, "cuda", torch.float32, prefix_len=1)
    assert supports_branch_prefix_triton(16, "cuda", torch.float16, prefix_len=7)
    assert supports_branch_prefix_triton(128, "cuda", torch.bfloat16, prefix_len=37)
    assert not supports_branch_prefix_triton(64, "cpu", torch.float32, prefix_len=4)
    assert not supports_branch_prefix_triton(64, "cuda", torch.float32, prefix_len=0)
    assert not supports_branch_prefix_triton(48, "cuda", torch.float32, prefix_len=4)
    assert not supports_branch_prefix_triton(64, "cuda", torch.float64, prefix_len=4)

    monkeypatch.setattr(prefix_attn_kernel, "HAS_TRITON", False)
    assert not supports_branch_prefix_triton(64, "cuda", torch.float32, prefix_len=4)


def test_prefix_attn_validation_boundaries() -> None:
    q_b, k_p, v_p, k_b, v_b = _make_inputs(
        batch=2,
        branches=3,
        heads=2,
        prefix_len=5,
        branch_len=4,
        head_dim=16,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )

    with pytest.raises(ValueError, match="5D"):
        fused_branch_prefix_attention(q_b[0], k_p, v_p, k_b, v_b)
    with pytest.raises(ValueError, match="4D"):
        fused_branch_prefix_attention(q_b, k_p.unsqueeze(1), v_p, k_b, v_b)
    with pytest.raises(ValueError, match="Branch Q/K/V shapes"):
        fused_branch_prefix_attention(q_b, k_p, v_p, k_b[..., :2, :], v_b)
    with pytest.raises(ValueError, match="Prefix K/V shapes"):
        fused_branch_prefix_attention(q_b, k_p, v_p[:, :, :2, :], k_b, v_b)
    with pytest.raises(ValueError, match=r"Prefix \(B, H, Dh\)"):
        fused_branch_prefix_attention(q_b, k_p[:, :1], v_p[:, :1], k_b, v_b)
    with pytest.raises(ValueError, match="one dtype"):
        fused_branch_prefix_attention(q_b, k_p.double(), v_p, k_b, v_b)


@pytest.mark.parametrize("causal_branches", [False, True])
@pytest.mark.parametrize("num_branches", [1, 4])
@pytest.mark.parametrize("prefix_len", [0, 11])
def test_prefix_attn_cpu_fallback_forward_and_backward_parity(
    causal_branches: bool,
    num_branches: int,
    prefix_len: int,
) -> None:
    inputs = _make_inputs(
        batch=2,
        branches=num_branches,
        heads=3,
        prefix_len=prefix_len,
        branch_len=7,
        head_dim=16,
        device=torch.device("cpu"),
        dtype=torch.float32,
        seed=13,
    )
    grad_w = torch.randn_like(inputs[0])

    manual_in = [t.detach().clone().requires_grad_(True) for t in inputs]
    ref_in = [t.detach().clone().requires_grad_(True) for t in inputs]
    auto_in = [t.detach().clone().requires_grad_(True) for t in inputs]

    out_manual = _manual_branch_prefix_attention(*manual_in, causal_branches=causal_branches)
    out_ref = _branch_prefix_attention_pytorch(*ref_in, causal_branches=causal_branches)
    out_auto = fused_branch_prefix_attention(
        *auto_in, causal_branches=causal_branches, use_triton=True
    )

    torch.testing.assert_close(out_auto, out_manual, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_auto, out_ref, atol=1e-6, rtol=1e-6)

    (out_manual * grad_w).sum().backward()
    (out_ref * grad_w).sum().backward()
    (out_auto * grad_w).sum().backward()
    for idx, (m, r, a) in enumerate(zip(manual_in, ref_in, auto_in, strict=True)):
        if prefix_len == 0 and idx in (1, 2):
            assert r.grad is None and a.grad is None
            continue
        assert m.grad is not None and r.grad is not None and a.grad is not None
        torch.testing.assert_close(a.grad, m.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(a.grad, r.grad, atol=1e-6, rtol=1e-6)


def test_prefix_attn_cpu_empty_branch_and_visibility_non_leakage() -> None:
    empty_in = _make_inputs(
        batch=2,
        branches=0,
        heads=2,
        prefix_len=4,
        branch_len=3,
        head_dim=16,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    empty_out = fused_branch_prefix_attention(*empty_in, use_triton=True)
    assert empty_out.shape == empty_in[0].shape

    base = _make_inputs(
        batch=2,
        branches=3,
        heads=2,
        prefix_len=7,
        branch_len=5,
        head_dim=16,
        device=torch.device("cpu"),
        dtype=torch.float32,
        seed=29,
    )
    pert = [t.clone() for t in base]
    pert[0][:, 1] += 5.0
    pert[3][:, 1] -= 3.5
    pert[4][:, 1] += 2.25

    def _branch0(
        q_b: torch.Tensor,
        k_p: torch.Tensor,
        v_p: torch.Tensor,
        k_b: torch.Tensor,
        v_b: torch.Tensor,
    ) -> torch.Tensor:
        return fused_branch_prefix_attention(
            q_b, k_p, v_p, k_b, v_b, causal_branches=True, use_triton=True
        )[:, 0]

    for grad_idx in (0, 1, 3):
        vis = check_visibility(_branch0, base, tuple(pert), grad_input_index=grad_idx)
        assert vis.passed, f"Unexpected branch-1 leakage for grad_input_index={grad_idx}: {vis}"

    def _leaky_branch0(
        q_b: torch.Tensor,
        k_p: torch.Tensor,
        v_p: torch.Tensor,
        k_b: torch.Tensor,
        v_b: torch.Tensor,
    ) -> torch.Tensor:
        out = fused_branch_prefix_attention(
            q_b, k_p, v_p, k_b, v_b, causal_branches=True, use_triton=True
        )
        return 0.5 * (out[:, 0] + out[:, 1])

    leak_ctrl = check_visibility(_leaky_branch0, base, tuple(pert), grad_input_index=0)
    assert not leak_ctrl.passed

    # Causal visibility: perturbing the last token in branch 0 cannot affect earlier tokens.
    pert_future = [t.clone() for t in base]
    pert_future[3][:, 0, :, -1] += 4.0
    pert_future[4][:, 0, :, -1] -= 4.0

    def _causal_prefix_slice(
        q_b: torch.Tensor,
        k_p: torch.Tensor,
        v_p: torch.Tensor,
        k_b: torch.Tensor,
        v_b: torch.Tensor,
    ) -> torch.Tensor:
        return fused_branch_prefix_attention(
            q_b, k_p, v_p, k_b, v_b, causal_branches=True, use_triton=True
        )[:, 0, :, :-1]

    def _noncausal_prefix_slice(
        q_b: torch.Tensor,
        k_p: torch.Tensor,
        v_p: torch.Tensor,
        k_b: torch.Tensor,
        v_b: torch.Tensor,
    ) -> torch.Tensor:
        return fused_branch_prefix_attention(
            q_b, k_p, v_p, k_b, v_b, causal_branches=False, use_triton=True
        )[:, 0, :, :-1]

    assert check_visibility(
        _causal_prefix_slice, base, tuple(pert_future), grad_input_index=0
    ).passed
    assert not check_visibility(
        _noncausal_prefix_slice, base, tuple(pert_future), grad_input_index=0
    ).passed


@_CUDA_TRITON
@pytest.mark.parametrize("causal_branches", [False, True])
@pytest.mark.parametrize("head_dim", [16, 32, 64, 128])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_prefix_attn_triton_cuda_fwd_bwd_parity(
    causal_branches: bool,
    head_dim: int,
    dtype: torch.dtype,
) -> None:
    device = torch.device("cuda")
    inputs = _make_inputs(
        batch=2,
        branches=3,
        heads=4,
        prefix_len=37,
        branch_len=19,
        head_dim=head_dim,
        device=device,
        dtype=dtype,
        seed=42,
    )
    grad_w = torch.randn_like(inputs[0])

    ref_in = [t.detach().clone().requires_grad_(True) for t in inputs]
    tri_in = [t.detach().clone().requires_grad_(True) for t in inputs]

    out_ref = _branch_prefix_attention_pytorch(*ref_in, causal_branches=causal_branches)
    out_tri = fused_branch_prefix_attention(
        *tri_in, causal_branches=causal_branches, use_triton=True
    )

    atol, rtol = _dtype_tol(dtype)
    torch.testing.assert_close(out_tri, out_ref, atol=atol, rtol=rtol)

    (out_ref * grad_w).sum().backward()
    (out_tri * grad_w).sum().backward()
    for name, ref_t, tri_t in zip(("q_b", "k_p", "v_p", "k_b", "v_b"), ref_in, tri_in, strict=True):
        assert ref_t.grad is not None and tri_t.grad is not None, f"Missing grad for {name}"
        torch.testing.assert_close(tri_t.grad, ref_t.grad, atol=atol, rtol=rtol)

    # Inference / no_grad path runs SAVE_LSE=False and skips autograd graph creation.
    with torch.no_grad():
        out_nograd = fused_branch_prefix_attention(
            *inputs, causal_branches=causal_branches, use_triton=True
        )
    assert not out_nograd.requires_grad
    torch.testing.assert_close(out_nograd, out_tri.detach(), atol=atol, rtol=rtol)


@_CUDA_TRITON
@pytest.mark.parametrize("num_branches", [1, 4, 8])
@pytest.mark.parametrize("causal_branches", [False, True])
@pytest.mark.parametrize("prefix_branch_lens", [(37, 19), (1, 1), (65, 33)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_prefix_attn_triton_cuda_branch_counts_and_shapes(
    num_branches: int,
    causal_branches: bool,
    prefix_branch_lens: tuple[int, int],
    dtype: torch.dtype,
) -> None:
    prefix_len, branch_len = prefix_branch_lens
    device = torch.device("cuda")
    inputs = _make_inputs(
        batch=2,
        branches=num_branches,
        heads=4,
        prefix_len=prefix_len,
        branch_len=branch_len,
        head_dim=64,
        device=device,
        dtype=dtype,
        seed=101 + num_branches,
    )
    grad_w = torch.randn_like(inputs[0])

    ref_in = [t.detach().clone().requires_grad_(True) for t in inputs]
    tri_in = [t.detach().clone().requires_grad_(True) for t in inputs]

    out_ref = _branch_prefix_attention_pytorch(*ref_in, causal_branches=causal_branches)
    out_tri = fused_branch_prefix_attention(
        *tri_in, causal_branches=causal_branches, use_triton=True
    )

    atol, rtol = _dtype_tol(dtype)
    torch.testing.assert_close(out_tri, out_ref, atol=atol, rtol=rtol)

    (out_ref * grad_w).sum().backward()
    (out_tri * grad_w).sum().backward()
    for ref_t, tri_t in zip(ref_in, tri_in, strict=True):
        assert ref_t.grad is not None and tri_t.grad is not None
        torch.testing.assert_close(tri_t.grad, ref_t.grad, atol=atol, rtol=rtol)


@_CUDA_TRITON
@pytest.mark.parametrize(
    "grad_mask",
    [
        (True, False, False, False, False),
        (False, True, True, False, False),
        (False, True, False, False, False),
        (False, False, True, False, False),
        (False, False, False, True, True),
        (False, False, False, True, False),
        (True, False, True, True, False),
    ],
)
def test_prefix_attn_triton_cuda_partial_requires_grad(
    grad_mask: tuple[bool, bool, bool, bool, bool],
) -> None:
    device = torch.device("cuda")
    inputs = _make_inputs(
        batch=2,
        branches=4,
        heads=3,
        prefix_len=37,
        branch_len=19,
        head_dim=64,
        device=device,
        dtype=torch.float32,
        seed=73,
    )
    grad_w = torch.randn_like(inputs[0])

    ref_in = [
        t.detach().clone().requires_grad_(need) for t, need in zip(inputs, grad_mask, strict=True)
    ]
    tri_in = [
        t.detach().clone().requires_grad_(need) for t, need in zip(inputs, grad_mask, strict=True)
    ]

    out_ref = _branch_prefix_attention_pytorch(*ref_in, causal_branches=True)
    out_tri = fused_branch_prefix_attention(*tri_in, causal_branches=True, use_triton=True)
    torch.testing.assert_close(out_tri, out_ref, atol=1e-4, rtol=1e-4)

    (out_ref * grad_w).sum().backward()
    (out_tri * grad_w).sum().backward()
    for need, ref_t, tri_t in zip(grad_mask, ref_in, tri_in, strict=True):
        if need:
            assert ref_t.grad is not None and tri_t.grad is not None
            torch.testing.assert_close(tri_t.grad, ref_t.grad, atol=1e-4, rtol=1e-4)
        else:
            assert ref_t.grad is None and tri_t.grad is None


@_CUDA_TRITON
def test_prefix_attn_triton_cuda_noncontiguous_and_retain_graph() -> None:
    device = torch.device("cuda")
    B, K, H, C, M, Dh = 2, 4, 3, 29, 17, 32
    gen = torch.Generator(device="cpu").manual_seed(91)

    # Non-contiguous outer strides with stride(-1) == 1 (typical QKV transpose layout).
    q_base = torch.randn(B, K, M, H, Dh, generator=gen, device="cpu").to(device)
    kp_base = torch.randn(B, C, H, Dh, generator=gen, device="cpu").to(device)
    vp_base = torch.randn(B, C, H, Dh, generator=gen, device="cpu").to(device)
    kb_base = torch.randn(B, K, M, H, Dh, generator=gen, device="cpu").to(device)
    vb_base = torch.randn(B, K, M, H, Dh, generator=gen, device="cpu").to(device)

    base_tensors = (q_base, kp_base, vp_base, kb_base, vb_base)
    ref_leaves = [t.clone().requires_grad_(True) for t in base_tensors]
    tri_leaves = [t.clone().requires_grad_(True) for t in base_tensors]

    def _views(leaves: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        q, kp, vp, kb, vb = leaves
        return (
            q.transpose(2, 3),
            kp.transpose(1, 2),
            vp.transpose(1, 2),
            kb.transpose(2, 3),
            vb.transpose(2, 3),
        )

    out_ref = _branch_prefix_attention_pytorch(*_views(ref_leaves), causal_branches=False)
    out_tri = fused_branch_prefix_attention(
        *_views(tri_leaves), causal_branches=False, use_triton=True
    )
    torch.testing.assert_close(out_tri, out_ref, atol=1e-4, rtol=1e-4)

    grad_w = torch.randn(B, K, M, H, Dh, device=device).transpose(2, 3)
    out_ref.backward(grad_w, retain_graph=True)
    out_tri.backward(grad_w, retain_graph=True)
    for ref_t, tri_t in zip(ref_leaves, tri_leaves, strict=True):
        assert ref_t.grad is not None and tri_t.grad is not None
        torch.testing.assert_close(tri_t.grad, ref_t.grad, atol=1e-4, rtol=1e-4)

    # Second backward with retain_graph=True must accumulate cleanly without mutating saved state.
    out_ref.backward(grad_w)
    out_tri.backward(grad_w)
    for ref_t, tri_t in zip(ref_leaves, tri_leaves, strict=True):
        assert ref_t.grad is not None and tri_t.grad is not None
        torch.testing.assert_close(tri_t.grad, ref_t.grad, atol=2e-4, rtol=2e-4)


@_CUDA_TRITON
@pytest.mark.parametrize("causal_branches", [False, True])
def test_prefix_attn_triton_cuda_visibility_non_leakage(causal_branches: bool) -> None:
    device = torch.device("cuda")
    base = _make_inputs(
        batch=2,
        branches=4,
        heads=3,
        prefix_len=37,
        branch_len=19,
        head_dim=64,
        device=device,
        dtype=torch.float32,
        seed=55,
    )
    pert = [t.clone() for t in base]
    pert[0][:, 1] += 4.5
    pert[3][:, 1] -= 3.25
    pert[4][:, 1] += 2.75

    def _branch0(
        q_b: torch.Tensor,
        k_p: torch.Tensor,
        v_p: torch.Tensor,
        k_b: torch.Tensor,
        v_b: torch.Tensor,
    ) -> torch.Tensor:
        return fused_branch_prefix_attention(
            q_b, k_p, v_p, k_b, v_b, causal_branches=causal_branches, use_triton=True
        )[:, 0]

    # Exercise dq_b (0), dk_p (1), dv_p (2), dk_b (3), and dv_b (4) for branch-0 invariance.
    for grad_idx in (0, 1, 2, 3, 4):
        vis = check_visibility(
            _branch0, base, tuple(pert), grad_input_index=grad_idx, atol=1e-5, rtol=1e-5
        )
        assert vis.passed, f"Branch-1 leaked into branch-0 for grad_input_index={grad_idx}: {vis}"

    def _leaky(
        q_b: torch.Tensor,
        k_p: torch.Tensor,
        v_p: torch.Tensor,
        k_b: torch.Tensor,
        v_b: torch.Tensor,
    ) -> torch.Tensor:
        out = fused_branch_prefix_attention(
            q_b, k_p, v_p, k_b, v_b, causal_branches=causal_branches, use_triton=True
        )
        return 0.5 * (out[:, 0] + out[:, 1])

    assert not check_visibility(_leaky, base, tuple(pert), grad_input_index=0).passed

    if causal_branches:
        pert_future = [t.clone() for t in base]
        pert_future[3][:, 0, :, -1] += 3.0
        pert_future[4][:, 0, :, -1] -= 3.0

        def _earlier_tokens(
            q_b: torch.Tensor,
            k_p: torch.Tensor,
            v_p: torch.Tensor,
            k_b: torch.Tensor,
            v_b: torch.Tensor,
        ) -> torch.Tensor:
            return fused_branch_prefix_attention(
                q_b, k_p, v_p, k_b, v_b, causal_branches=True, use_triton=True
            )[:, 0, :, :-1]

        vis_causal = check_visibility(
            _earlier_tokens, base, tuple(pert_future), grad_input_index=0, atol=1e-5, rtol=1e-5
        )
        assert vis_causal.passed, f"Future token leaked under causal_branches=True: {vis_causal}"
