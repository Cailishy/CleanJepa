"""Optional Triton kernel for branch attention over a shared prefix with pure-PyTorch fallback.

Computes exact multi-branch scaled dot-product attention where each branch `k in [0, K)` queries
the shared prefix `(k_p, v_p)` of shape `(B, H, C, Dh)` concatenated with its own branch keys and
values `(k_b[:, k], v_b[:, k])` of shape `(B, H, M, Dh)`:

    out_b[b, k, h, i] = Attention(q_b[b, k, h, i], [k_p[b, h], k_b[b, k, h]], [v_p[b, h], v_b[b, k, h]])

Complexity is `O(K * (C * M + M^2))` — never forming a `(C + K * M) x (C + K * M)` dense mask or
computing `K * (K - 1) * M^2` cross-branch tiles. On CUDA with Triton installed and
`Dh in (16, 32, 64, 128)`, the forward kernel reads `(k_p, v_p)` directly in SRAM without
materializing a `K`-way expanded copy in HBM, fusing prefix cross-attention and branch
self-attention in a single online-softmax pass. Backward recomputes via exact PyTorch SDPA so
gradients w.r.t. `(q_b, k_p, v_p, k_b, v_b)` (including `K`-way accumulation into `dk_p, dv_p`)
are exact across FP32, FP16, and BF16 without saving expanded prefix activations across layers.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from cleanjepa.systems.sigreg_kernel import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl
else:  # pragma: no cover - CPU / non-Triton environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

_TRITON_HEAD_DIMS: tuple[int, ...] = (16, 32, 64, 128)
_TRITON_DTYPES: tuple[torch.dtype, ...] = (torch.float16, torch.bfloat16, torch.float32)


def _branch_prefix_attention_pytorch(
    q_b: torch.Tensor,
    k_p: torch.Tensor,
    v_p: torch.Tensor,
    k_b: torch.Tensor,
    v_b: torch.Tensor,
    *,
    causal_branches: bool = False,
) -> torch.Tensor:
    """Exact pure-PyTorch branch attention over shared prefix `(k_p, v_p)` + branch `(k_b, v_b)`.

    Expects validated shapes:
        - `q_b, k_b, v_b`: `(B, K, H, M, Dh)`
        - `k_p, v_p`: `(B, H, C, Dh)`
    Returns `(B, K, H, M, Dh)`.
    """
    B, K, H, M, Dh = q_b.shape
    C = k_p.size(2)
    if B == 0 or K == 0 or M == 0:
        return torch.empty_like(q_b)

    q_flat = q_b.reshape(B * K, H, M, Dh)
    if C == 0:
        k_flat = k_b.reshape(B * K, H, M, Dh)
        v_flat = v_b.reshape(B * K, H, M, Dh)
        out = F.scaled_dot_product_attention(q_flat, k_flat, v_flat, is_causal=causal_branches)
        return out.reshape(B, K, H, M, Dh)

    # Expand prefix as a broadcast view until cat; folds B * K with zero cross-branch compute.
    k_p_exp = k_p.unsqueeze(1).expand(B, K, H, C, Dh)
    v_p_exp = v_p.unsqueeze(1).expand(B, K, H, C, Dh)
    k_flat = torch.cat([k_p_exp, k_b], dim=3).reshape(B * K, H, C + M, Dh)
    v_flat = torch.cat([v_p_exp, v_b], dim=3).reshape(B * K, H, C + M, Dh)

    attn_mask: torch.Tensor | None = None
    if causal_branches:
        # Tiny (M, C + M) mask: all C prefix keys visible, branch keys lower-triangular.
        prefix_ok = torch.ones((M, C), dtype=torch.bool, device=q_b.device)
        branch_ok = torch.tril(torch.ones((M, M), dtype=torch.bool, device=q_b.device))
        attn_mask = torch.cat([prefix_ok, branch_ok], dim=1)

    out = F.scaled_dot_product_attention(q_flat, k_flat, v_flat, attn_mask=attn_mask)
    return out.reshape(B, K, H, M, Dh)


if HAS_TRITON:  # pragma: no cover - exercised by CUDA tests

    @triton.jit
    def _branch_prefix_attn_fwd_kernel(
        q_b_ptr,
        k_p_ptr,
        v_p_ptr,
        k_b_ptr,
        v_b_ptr,
        out_ptr,
        sm_scale,
        num_branches,
        num_heads,
        prefix_len,
        branch_len,
        stride_qb,
        stride_qk,
        stride_qh,
        stride_qm,
        stride_kpb,
        stride_kph,
        stride_kpc,
        stride_vpb,
        stride_vph,
        stride_vpc,
        stride_kbb,
        stride_kbk,
        stride_kbh,
        stride_kbm,
        stride_vbb,
        stride_vbk,
        stride_vbh,
        stride_vbm,
        stride_ob,
        stride_ok,
        stride_oh,
        stride_om,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        CAUSAL_BRANCHES: tl.constexpr,
    ) -> None:
        """Fused online-softmax attention streaming shared prefix KV then branch KV."""
        pid_m = tl.program_id(axis=0)
        pid_bkh = tl.program_id(axis=1).to(tl.int64)

        h = pid_bkh % num_heads
        bk = pid_bkh // num_heads
        k = bk % num_branches
        b = bk // num_branches

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m_offs < branch_len
        d_offs = tl.arange(0, HEAD_DIM)

        q_base = b * stride_qb + k * stride_qk + h * stride_qh
        q_ptrs = q_b_ptr + q_base + m_offs.to(tl.int64)[:, None] * stride_qm + d_offs[None, :]
        q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        # Phase 1: shared prefix KV read directly from (B, H, C, Dh) with zero K-way HBM expansion.
        kp_base = b * stride_kpb + h * stride_kph
        vp_base = b * stride_vpb + h * stride_vph
        for start_n in range(0, prefix_len, BLOCK_N):
            n_offs = start_n + tl.arange(0, BLOCK_N)
            n_mask = n_offs < prefix_len
            kp_ptrs = (
                k_p_ptr + kp_base + n_offs.to(tl.int64)[:, None] * stride_kpc + d_offs[None, :]
            )
            vp_ptrs = (
                v_p_ptr + vp_base + n_offs.to(tl.int64)[:, None] * stride_vpc + d_offs[None, :]
            )
            k_tile = tl.load(kp_ptrs, mask=n_mask[:, None], other=0.0)
            v_tile = tl.load(vp_ptrs, mask=n_mask[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k_tile), allow_tf32=False).to(tl.float32) * sm_scale
            qk = tl.where(n_mask[None, :], qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(
                p.to(v_tile.dtype), v_tile, allow_tf32=False
            ).to(tl.float32)
            m_i = m_ij

        # Phase 2: own branch KV in the same SRAM online-softmax pass.
        kb_base = b * stride_kbb + k * stride_kbk + h * stride_kbh
        vb_base = b * stride_vbb + k * stride_vbk + h * stride_vbh
        branch_end = (
            tl.minimum(branch_len, (pid_m + 1) * BLOCK_M) if CAUSAL_BRANCHES else branch_len
        )
        for start_n in range(0, branch_end, BLOCK_N):
            n_offs = start_n + tl.arange(0, BLOCK_N)
            n_mask = n_offs < branch_len
            kb_ptrs = (
                k_b_ptr + kb_base + n_offs.to(tl.int64)[:, None] * stride_kbm + d_offs[None, :]
            )
            vb_ptrs = (
                v_b_ptr + vb_base + n_offs.to(tl.int64)[:, None] * stride_vbm + d_offs[None, :]
            )
            k_tile = tl.load(kb_ptrs, mask=n_mask[:, None], other=0.0)
            v_tile = tl.load(vb_ptrs, mask=n_mask[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k_tile), allow_tf32=False).to(tl.float32) * sm_scale
            if CAUSAL_BRANCHES:
                valid = n_mask[None, :] & (n_offs[None, :] <= m_offs[:, None])
            else:
                valid = n_mask[None, :]
            qk = tl.where(valid, qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(
                p.to(v_tile.dtype), v_tile, allow_tf32=False
            ).to(tl.float32)
            m_i = m_ij

        out = acc / l_i[:, None]
        out_base = b * stride_ob + k * stride_ok + h * stride_oh
        out_ptrs = out_ptr + out_base + m_offs.to(tl.int64)[:, None] * stride_om + d_offs[None, :]
        tl.store(out_ptrs, out.to(out_ptr.dtype.element_ty), mask=m_mask[:, None])

    def _launch_branch_prefix_attn_triton(
        q_b: torch.Tensor,
        k_p: torch.Tensor,
        v_p: torch.Tensor,
        k_b: torch.Tensor,
        v_b: torch.Tensor,
        *,
        causal_branches: bool,
    ) -> torch.Tensor:
        """Launch `_branch_prefix_attn_fwd_kernel` on validated CUDA tensors."""
        if q_b.stride(-1) != 1:
            q_b = q_b.contiguous()
        if k_p.stride(-1) != 1:
            k_p = k_p.contiguous()
        if v_p.stride(-1) != 1:
            v_p = v_p.contiguous()
        if k_b.stride(-1) != 1:
            k_b = k_b.contiguous()
        if v_b.stride(-1) != 1:
            v_b = v_b.contiguous()

        B, K, H, M, Dh = q_b.shape
        C = k_p.size(2)
        out = torch.empty((B, K, H, M, Dh), device=q_b.device, dtype=q_b.dtype)
        sm_scale = 1.0 / math.sqrt(Dh)

        # Conservative tile sizes that fit shared memory across all CUDA GPUs and dtypes.
        if q_b.dtype == torch.float32 and Dh == 128:
            block_m, block_n = 16, 16
        elif Dh == 128:
            block_m, block_n = 32, 32
        else:
            block_m, block_n = 64, 32

        grid = (triton.cdiv(M, block_m), B * K * H)
        with torch.cuda.device(q_b.device):
            _branch_prefix_attn_fwd_kernel[grid](
                q_b,
                k_p,
                v_p,
                k_b,
                v_b,
                out,
                sm_scale,
                K,
                H,
                C,
                M,
                q_b.stride(0),
                q_b.stride(1),
                q_b.stride(2),
                q_b.stride(3),
                k_p.stride(0),
                k_p.stride(1),
                k_p.stride(2),
                v_p.stride(0),
                v_p.stride(1),
                v_p.stride(2),
                k_b.stride(0),
                k_b.stride(1),
                k_b.stride(2),
                k_b.stride(3),
                v_b.stride(0),
                v_b.stride(1),
                v_b.stride(2),
                v_b.stride(3),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                out.stride(3),
                HEAD_DIM=Dh,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                CAUSAL_BRANCHES=causal_branches,
                num_warps=4,
                num_stages=2,
            )
        return out

    class _FusedBranchPrefixAttnFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            q_b: torch.Tensor,
            k_p: torch.Tensor,
            v_p: torch.Tensor,
            k_b: torch.Tensor,
            v_b: torch.Tensor,
            causal_branches: bool,
        ) -> torch.Tensor:
            out = _launch_branch_prefix_attn_triton(
                q_b, k_p, v_p, k_b, v_b, causal_branches=causal_branches
            )
            ctx.save_for_backward(q_b, k_p, v_p, k_b, v_b)
            ctx.causal_branches = causal_branches
            return out

        @staticmethod
        def backward(
            ctx: Any,
            grad_out: torch.Tensor,
        ) -> tuple[torch.Tensor | None, ...]:
            q_b, k_p, v_p, k_b, v_b = ctx.saved_tensors
            inputs = (q_b, k_p, v_p, k_b, v_b)
            needs = ctx.needs_input_grad[:5]
            if not any(needs):
                return (None, None, None, None, None, None)

            detached = tuple(
                t.detach().requires_grad_(need) for t, need in zip(inputs, needs, strict=True)
            )
            active = tuple(t for t, need in zip(detached, needs, strict=True) if need)
            grad_o = grad_out.to(q_b.dtype)
            with torch.enable_grad():
                out = _branch_prefix_attention_pytorch(
                    detached[0],
                    detached[1],
                    detached[2],
                    detached[3],
                    detached[4],
                    causal_branches=ctx.causal_branches,
                )
                active_grads = torch.autograd.grad(out, active, grad_o)

            grad_iter = iter(active_grads)
            grads = tuple(next(grad_iter) if need else None for need in needs)
            return (*grads, None)


def _validate_branch_prefix_inputs(
    q_b: torch.Tensor,
    k_p: torch.Tensor,
    v_p: torch.Tensor,
    k_b: torch.Tensor,
    v_b: torch.Tensor,
) -> None:
    if q_b.ndim != 5 or k_b.ndim != 5 or v_b.ndim != 5:
        raise ValueError(
            f"Expected 5D (B, K, H, M, Dh) branch tensors, got q_b={tuple(q_b.shape)}, "
            f"k_b={tuple(k_b.shape)}, v_b={tuple(v_b.shape)}."
        )
    if k_p.ndim != 4 or v_p.ndim != 4:
        raise ValueError(
            f"Expected 4D (B, H, C, Dh) prefix tensors, got k_p={tuple(k_p.shape)}, "
            f"v_p={tuple(v_p.shape)}."
        )
    if k_b.shape != q_b.shape or v_b.shape != q_b.shape:
        raise ValueError(
            f"Branch Q/K/V shapes must match, got q_b={tuple(q_b.shape)}, "
            f"k_b={tuple(k_b.shape)}, v_b={tuple(v_b.shape)}."
        )
    if k_p.shape != v_p.shape:
        raise ValueError(
            f"Prefix K/V shapes must match, got k_p={tuple(k_p.shape)}, v_p={tuple(v_p.shape)}."
        )
    B, _, H, _, Dh = q_b.shape
    if (k_p.size(0), k_p.size(1), k_p.size(3)) != (B, H, Dh):
        raise ValueError(
            f"Prefix (B, H, Dh)={(k_p.size(0), k_p.size(1), k_p.size(3))} must match "
            f"branch (B, H, Dh)={(B, H, Dh)}."
        )
    tensors = (q_b, k_p, v_p, k_b, v_b)
    if any(t.device != q_b.device for t in tensors[1:]):
        raise ValueError(
            f"All inputs must share one device, got {[str(t.device) for t in tensors]}."
        )
    if any(t.dtype != q_b.dtype for t in tensors[1:]):
        raise ValueError(
            f"All inputs must share one dtype, got {[t.dtype for t in tensors]}."
        )


def supports_branch_prefix_triton(
    head_dim: int,
    device: torch.device | str,
    dtype: torch.dtype,
    prefix_len: int = 1,
) -> bool:
    """Return True if the Triton branch-prefix kernel handles this shape, device, and dtype."""
    dev = device if isinstance(device, torch.device) else torch.device(device)
    return (
        HAS_TRITON
        and dev.type == "cuda"
        and prefix_len > 0
        and head_dim in _TRITON_HEAD_DIMS
        and dtype in _TRITON_DTYPES
    )


def _fused_branch_prefix_attention_unchecked(
    q_b: torch.Tensor,
    k_p: torch.Tensor,
    v_p: torch.Tensor,
    k_b: torch.Tensor,
    v_b: torch.Tensor,
    *,
    causal_branches: bool = False,
    use_triton: bool = True,
) -> torch.Tensor:
    """Internal dispatch for already-validated branch-over-prefix tensors."""
    B, K, _, M, Dh = q_b.shape
    C = k_p.size(2)
    if B == 0 or K == 0 or M == 0:
        return torch.empty_like(q_b)

    if use_triton and supports_branch_prefix_triton(Dh, q_b.device, q_b.dtype, prefix_len=C):
        return _FusedBranchPrefixAttnFn.apply(q_b, k_p, v_p, k_b, v_b, bool(causal_branches))
    return _branch_prefix_attention_pytorch(
        q_b, k_p, v_p, k_b, v_b, causal_branches=causal_branches
    )


def fused_branch_prefix_attention(
    q_b: torch.Tensor,
    k_p: torch.Tensor,
    v_p: torch.Tensor,
    k_b: torch.Tensor,
    v_b: torch.Tensor,
    *,
    causal_branches: bool = False,
    use_triton: bool = True,
) -> torch.Tensor:
    """Compute multi-branch attention over a shared prefix with optional Triton fusion.

    Args:
        q_b: `(B, K, H, M, Dh)` branch queries.
        k_p: `(B, H, C, Dh)` shared prefix keys.
        v_p: `(B, H, C, Dh)` shared prefix values.
        k_b: `(B, K, H, M, Dh)` branch keys.
        v_b: `(B, K, H, M, Dh)` branch values.
        causal_branches: If True, branch token `i` attends to all `C` prefix tokens and own
            branch tokens `j <= i`. If False, branch token `i` attends to all `C` prefix tokens
            and all `M` tokens in its own branch.
        use_triton: Use the zero-expansion Triton CUDA kernel when Triton is installed, inputs
            are on CUDA with dtype in `(float16, bfloat16, float32)`, `C > 0`, `M > 0`, and
            `Dh in (16, 32, 64, 128)`. Falls back automatically to exact pure-PyTorch SDPA.

    Returns:
        `(B, K, H, M, Dh)` branch attention outputs.
    """
    _validate_branch_prefix_inputs(q_b, k_p, v_p, k_b, v_b)
    return _fused_branch_prefix_attention_unchecked(
        q_b, k_p, v_p, k_b, v_b, causal_branches=causal_branches, use_triton=use_triton
    )
