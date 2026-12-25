"""Optional Triton kernels for branch attention over a shared prefix with pure-PyTorch fallback.

Computes exact multi-branch scaled dot-product attention where each branch `k in [0, K)` queries
the shared prefix `(k_p, v_p)` of shape `(B, H, C, Dh)` concatenated with its own branch keys and
values `(k_b[:, k], v_b[:, k])` of shape `(B, H, M, Dh)`:

    out_b[b, k, h, i] = Attention(
        q_b[b, k, h, i], [k_p[b, h], k_b[b, k, h]], [v_p[b, h], v_b[b, k, h]]
    )

Complexity is `O(K * (C * M + M^2))` — never forming a `(C + K * M) x (C + K * M)` dense mask or
computing `K * (K - 1) * M^2` cross-branch tiles. On CUDA with Triton installed and
`Dh in (16, 32, 64, 128)`, both forward and backward execute directly from `(B, H, C, Dh)` prefix
tensors with zero `K`-way HBM expansion and zero atomic adds:
- Forward streams prefix KV then own-branch KV in a single SRAM online-softmax pass, optionally
  storing per-query FP32 base-2 logsumexp `lse` when gradients are enabled.
- Backward computes FP32 `delta` in SRAM and launches up to three race-free kernels (`dq_b`,
  `dk_b/dv_b`, and `dk_p/dv_p`) selected by `needs_input_grad`, accumulating shared prefix
  gradients across all `K` branches in SRAM.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from cleanjepa.cost import TRITON_HEAD_DIMS
from cleanjepa.systems._prefix_sdpa import _branch_prefix_attention_pytorch
from cleanjepa.systems.sigreg_kernel import HAS_TRITON

if HAS_TRITON:
    import triton
    import triton.language as tl
else:  # pragma: no cover - CPU / non-Triton environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

HAS_TRITON_BACKWARD: bool = HAS_TRITON

_TRITON_DTYPES: tuple[torch.dtype, ...] = (torch.float16, torch.bfloat16, torch.float32)
_LOG2E: float = 1.4426950408889634


def _ensure_last_dim_contiguous(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


def _fwd_tile_config(dtype: torch.dtype, head_dim: int, branch_len: int) -> tuple[int, int]:
    """Select forward `(BLOCK_M, BLOCK_N)` for FP32 safety and BF16/FP16 Tensor Cores."""
    if dtype == torch.float32:
        return (16, 16) if head_dim == 128 else (64, 32)
    if head_dim == 128:
        return 64, 32
    return (32, 64) if branch_len <= 32 else (64, 64)


def _bwd_tile_config(dtype: torch.dtype, head_dim: int, branch_len: int) -> tuple[int, int]:
    """Select backward `(BLOCK_M, BLOCK_N)` for FP32 safety and BF16/FP16 Tensor Cores."""
    if dtype == torch.float32:
        return (16, 16) if head_dim == 128 else (32, 32)
    if head_dim == 128:
        return 32, 32
    return (32, 64) if branch_len <= 32 else (64, 64)


if HAS_TRITON:  # pragma: no cover - exercised by CUDA tests

    @triton.jit
    def _branch_prefix_attn_fwd_kernel(
        q_b_ptr, k_p_ptr, v_p_ptr, k_b_ptr, v_b_ptr, out_ptr, lse_ptr,
        qk_scale, num_branches, num_heads, prefix_len, branch_len,
        stride_qb, stride_qk, stride_qh, stride_qm,
        stride_kpb, stride_kph, stride_kpc,
        stride_vpb, stride_vph, stride_vpc,
        stride_kbb, stride_kbk, stride_kbh, stride_kbm,
        stride_vbb, stride_vbk, stride_vbh, stride_vbm,
        stride_ob, stride_ok, stride_oh, stride_om,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        CAUSAL_BRANCHES: tl.constexpr,
        SAVE_LSE: tl.constexpr,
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
        m_i64 = m_offs.to(tl.int64)[:, None]
        d_offs = tl.arange(0, HEAD_DIM)

        q_base = b * stride_qb + k * stride_qk + h * stride_qh
        q_ptrs = q_b_ptr + q_base + m_i64 * stride_qm + d_offs[None, :]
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
            n_i64 = n_offs.to(tl.int64)[:, None]
            kp_ptrs = k_p_ptr + kp_base + n_i64 * stride_kpc + d_offs[None, :]
            vp_ptrs = v_p_ptr + vp_base + n_i64 * stride_vpc + d_offs[None, :]
            k_tile = tl.load(kp_ptrs, mask=n_mask[:, None], other=0.0)
            v_tile = tl.load(vp_ptrs, mask=n_mask[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k_tile), allow_tf32=False).to(tl.float32) * qk_scale
            qk = tl.where(n_mask[None, :], qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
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
            n_i64 = n_offs.to(tl.int64)[:, None]
            kb_ptrs = k_b_ptr + kb_base + n_i64 * stride_kbm + d_offs[None, :]
            vb_ptrs = v_b_ptr + vb_base + n_i64 * stride_vbm + d_offs[None, :]
            k_tile = tl.load(kb_ptrs, mask=n_mask[:, None], other=0.0)
            v_tile = tl.load(vb_ptrs, mask=n_mask[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k_tile), allow_tf32=False).to(tl.float32) * qk_scale
            if CAUSAL_BRANCHES:
                valid = n_mask[None, :] & (n_offs[None, :] <= m_offs[:, None])
            else:
                valid = n_mask[None, :]
            qk = tl.where(valid, qk, float("-inf"))
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(
                p.to(v_tile.dtype), v_tile, allow_tf32=False
            ).to(tl.float32)
            m_i = m_ij

        out = acc / l_i[:, None]
        out_base = b * stride_ob + k * stride_ok + h * stride_oh
        out_ptrs = out_ptr + out_base + m_i64 * stride_om + d_offs[None, :]
        tl.store(out_ptrs, out.to(out_ptr.dtype.element_ty), mask=m_mask[:, None])

        if SAVE_LSE:
            lse = m_i + tl.math.log2(l_i)
            tl.store(lse_ptr + pid_bkh * branch_len + m_offs.to(tl.int64), lse, mask=m_mask)

    @triton.jit
    def _branch_prefix_attn_bwd_delta_kernel(
        out_ptr, do_ptr, delta_ptr,
        num_branches, num_heads, branch_len,
        stride_ob, stride_ok, stride_oh, stride_om,
        stride_dob, stride_dok, stride_doh, stride_dom,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ) -> None:
        """Compute FP32 `delta = sum_d(out * do)` directly in SRAM."""
        pid_m = tl.program_id(axis=0)
        pid_bkh = tl.program_id(axis=1).to(tl.int64)
        h = pid_bkh % num_heads
        bk = pid_bkh // num_heads
        k = bk % num_branches
        b = bk // num_branches

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m_offs < branch_len
        m_i64 = m_offs.to(tl.int64)[:, None]
        d_offs = tl.arange(0, HEAD_DIM)

        o_base = b * stride_ob + k * stride_ok + h * stride_oh
        do_base = b * stride_dob + k * stride_dok + h * stride_doh
        o_ptrs = out_ptr + o_base + m_i64 * stride_om + d_offs[None, :]
        do_ptrs = do_ptr + do_base + m_i64 * stride_dom + d_offs[None, :]
        o = tl.load(o_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
        do = tl.load(do_ptrs, mask=m_mask[:, None], other=0.0).to(tl.float32)
        delta = tl.sum(o * do, axis=1)
        tl.store(delta_ptr + pid_bkh * branch_len + m_offs.to(tl.int64), delta, mask=m_mask)

    @triton.jit
    def _branch_prefix_attn_bwd_dq_kernel(
        q_b_ptr, k_p_ptr, v_p_ptr, k_b_ptr, v_b_ptr, do_b_ptr, lse_ptr, delta_ptr, dq_b_ptr,
        sm_scale, qk_scale, num_branches, num_heads, prefix_len, branch_len,
        stride_qb, stride_qk, stride_qh, stride_qm,
        stride_kpb, stride_kph, stride_kpc,
        stride_vpb, stride_vph, stride_vpc,
        stride_kbb, stride_kbk, stride_kbh, stride_kbm,
        stride_vbb, stride_vbk, stride_vbh, stride_vbm,
        stride_dob, stride_dok, stride_doh, stride_dom,
        stride_dqb, stride_dqk, stride_dqh, stride_dqm,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        CAUSAL_BRANCHES: tl.constexpr,
    ) -> None:
        """Compute `dq_b` per `(m_block, b, k, h)` by streaming shared prefix KV then branch KV."""
        pid_m = tl.program_id(axis=0)
        pid_bkh = tl.program_id(axis=1).to(tl.int64)
        h = pid_bkh % num_heads
        bk = pid_bkh // num_heads
        k = bk % num_branches
        b = bk // num_branches

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m_offs < branch_len
        m_i64 = m_offs.to(tl.int64)[:, None]
        d_offs = tl.arange(0, HEAD_DIM)

        q_base = b * stride_qb + k * stride_qk + h * stride_qh
        do_base = b * stride_dob + k * stride_dok + h * stride_doh
        q_ptrs = q_b_ptr + q_base + m_i64 * stride_qm + d_offs[None, :]
        do_ptrs = do_b_ptr + do_base + m_i64 * stride_dom + d_offs[None, :]
        q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)
        do = tl.load(do_ptrs, mask=m_mask[:, None], other=0.0)

        ld_ptrs = pid_bkh * branch_len + m_offs.to(tl.int64)
        lse = tl.load(lse_ptr + ld_ptrs, mask=m_mask, other=0.0)
        delta = tl.load(delta_ptr + ld_ptrs, mask=m_mask, other=0.0)
        dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        # Phase 1: shared prefix KV contribution.
        kp_base = b * stride_kpb + h * stride_kph
        vp_base = b * stride_vpb + h * stride_vph
        for start_n in range(0, prefix_len, BLOCK_N):
            n_offs = start_n + tl.arange(0, BLOCK_N)
            n_mask = n_offs < prefix_len
            n_i64 = n_offs.to(tl.int64)[:, None]
            kp_ptrs = k_p_ptr + kp_base + n_i64 * stride_kpc + d_offs[None, :]
            vp_ptrs = v_p_ptr + vp_base + n_i64 * stride_vpc + d_offs[None, :]
            k_tile = tl.load(kp_ptrs, mask=n_mask[:, None], other=0.0)
            v_tile = tl.load(vp_ptrs, mask=n_mask[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k_tile), allow_tf32=False).to(tl.float32) * qk_scale
            valid = m_mask[:, None] & n_mask[None, :]
            p = tl.math.exp2(tl.where(valid, qk - lse[:, None], float("-inf")))
            dp = tl.dot(do, tl.trans(v_tile), allow_tf32=False).to(tl.float32)
            ds = p * (dp - delta[:, None])
            dq += tl.dot(ds.to(k_tile.dtype), k_tile, allow_tf32=False).to(tl.float32)

        # Phase 2: own branch KV contribution.
        kb_base = b * stride_kbb + k * stride_kbk + h * stride_kbh
        vb_base = b * stride_vbb + k * stride_vbk + h * stride_vbh
        branch_end = (
            tl.minimum(branch_len, (pid_m + 1) * BLOCK_M) if CAUSAL_BRANCHES else branch_len
        )
        for start_n in range(0, branch_end, BLOCK_N):
            n_offs = start_n + tl.arange(0, BLOCK_N)
            n_mask = n_offs < branch_len
            n_i64 = n_offs.to(tl.int64)[:, None]
            kb_ptrs = k_b_ptr + kb_base + n_i64 * stride_kbm + d_offs[None, :]
            vb_ptrs = v_b_ptr + vb_base + n_i64 * stride_vbm + d_offs[None, :]
            k_tile = tl.load(kb_ptrs, mask=n_mask[:, None], other=0.0)
            v_tile = tl.load(vb_ptrs, mask=n_mask[:, None], other=0.0)

            qk = tl.dot(q, tl.trans(k_tile), allow_tf32=False).to(tl.float32) * qk_scale
            if CAUSAL_BRANCHES:
                valid = m_mask[:, None] & n_mask[None, :] & (n_offs[None, :] <= m_offs[:, None])
            else:
                valid = m_mask[:, None] & n_mask[None, :]
            p = tl.math.exp2(tl.where(valid, qk - lse[:, None], float("-inf")))
            dp = tl.dot(do, tl.trans(v_tile), allow_tf32=False).to(tl.float32)
            ds = p * (dp - delta[:, None])
            dq += tl.dot(ds.to(k_tile.dtype), k_tile, allow_tf32=False).to(tl.float32)

        dq = dq * sm_scale
        dq_base = b * stride_dqb + k * stride_dqk + h * stride_dqh
        dq_ptrs = dq_b_ptr + dq_base + m_i64 * stride_dqm + d_offs[None, :]
        tl.store(dq_ptrs, dq.to(dq_b_ptr.dtype.element_ty), mask=m_mask[:, None])

    @triton.jit
    def _branch_prefix_attn_bwd_dkb_dvb_kernel(
        q_b_ptr, k_b_ptr, v_b_ptr, do_b_ptr, lse_ptr, delta_ptr, dk_b_ptr, dv_b_ptr,
        sm_scale, qk_scale, num_branches, num_heads, branch_len,
        stride_qb, stride_qk, stride_qh, stride_qm,
        stride_kbb, stride_kbk, stride_kbh, stride_kbm,
        stride_vbb, stride_vbk, stride_vbh, stride_vbm,
        stride_dob, stride_dok, stride_doh, stride_dom,
        stride_dkbb, stride_dkbk, stride_dkbh, stride_dkbm,
        stride_dvbb, stride_dvbk, stride_dvbh, stride_dvbm,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        CAUSAL_BRANCHES: tl.constexpr,
    ) -> None:
        """Compute own-branch `(dk_b, dv_b)` per `(n_block, b, k, h)` with zero cross-branch I/O."""
        pid_n = tl.program_id(axis=0)
        pid_bkh = tl.program_id(axis=1).to(tl.int64)
        h = pid_bkh % num_heads
        bk = pid_bkh // num_heads
        k = bk % num_branches
        b = bk // num_branches

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < branch_len
        n_i64 = n_offs.to(tl.int64)[:, None]
        d_offs = tl.arange(0, HEAD_DIM)

        kb_base = b * stride_kbb + k * stride_kbk + h * stride_kbh
        vb_base = b * stride_vbb + k * stride_vbk + h * stride_vbh
        kb_ptrs = k_b_ptr + kb_base + n_i64 * stride_kbm + d_offs[None, :]
        vb_ptrs = v_b_ptr + vb_base + n_i64 * stride_vbm + d_offs[None, :]
        k_tile = tl.load(kb_ptrs, mask=n_mask[:, None], other=0.0)
        v_tile = tl.load(vb_ptrs, mask=n_mask[:, None], other=0.0)

        dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
        dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
        q_base = b * stride_qb + k * stride_qk + h * stride_qh
        do_base = b * stride_dob + k * stride_dok + h * stride_doh
        ld_base = pid_bkh * branch_len

        m_start = pid_n * BLOCK_N if CAUSAL_BRANCHES else 0
        for start_m in range(m_start, branch_len, BLOCK_M):
            m_offs = start_m + tl.arange(0, BLOCK_M)
            m_mask = m_offs < branch_len
            m_i64 = m_offs.to(tl.int64)[:, None]

            q_ptrs = q_b_ptr + q_base + m_i64 * stride_qm + d_offs[None, :]
            do_ptrs = do_b_ptr + do_base + m_i64 * stride_dom + d_offs[None, :]
            q_tile = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)
            do_tile = tl.load(do_ptrs, mask=m_mask[:, None], other=0.0)
            ld_ptrs = ld_base + m_offs.to(tl.int64)
            lse = tl.load(lse_ptr + ld_ptrs, mask=m_mask, other=0.0)
            delta = tl.load(delta_ptr + ld_ptrs, mask=m_mask, other=0.0)

            qk_t = tl.dot(k_tile, tl.trans(q_tile), allow_tf32=False).to(tl.float32) * qk_scale
            if CAUSAL_BRANCHES:
                valid = n_mask[:, None] & m_mask[None, :] & (m_offs[None, :] >= n_offs[:, None])
            else:
                valid = n_mask[:, None] & m_mask[None, :]
            p_t = tl.math.exp2(tl.where(valid, qk_t - lse[None, :], float("-inf")))

            dv += tl.dot(p_t.to(do_tile.dtype), do_tile, allow_tf32=False).to(tl.float32)
            dp_t = tl.dot(v_tile, tl.trans(do_tile), allow_tf32=False).to(tl.float32)
            ds_t = p_t * (dp_t - delta[None, :])
            dk += tl.dot(ds_t.to(q_tile.dtype), q_tile, allow_tf32=False).to(tl.float32)

        dk = dk * sm_scale
        dkb_base = b * stride_dkbb + k * stride_dkbk + h * stride_dkbh
        dvb_base = b * stride_dvbb + k * stride_dvbk + h * stride_dvbh
        dkb_ptrs = dk_b_ptr + dkb_base + n_i64 * stride_dkbm + d_offs[None, :]
        dvb_ptrs = dv_b_ptr + dvb_base + n_i64 * stride_dvbm + d_offs[None, :]
        tl.store(dkb_ptrs, dk.to(dk_b_ptr.dtype.element_ty), mask=n_mask[:, None])
        tl.store(dvb_ptrs, dv.to(dv_b_ptr.dtype.element_ty), mask=n_mask[:, None])

    @triton.jit
    def _branch_prefix_attn_bwd_dkp_dvp_kernel(
        q_b_ptr, k_p_ptr, v_p_ptr, do_b_ptr, lse_ptr, delta_ptr, dk_p_ptr, dv_p_ptr,
        sm_scale, qk_scale, num_branches, num_heads, prefix_len, branch_len,
        stride_qb, stride_qk, stride_qh, stride_qm,
        stride_kpb, stride_kph, stride_kpc,
        stride_vpb, stride_vph, stride_vpc,
        stride_dob, stride_dok, stride_doh, stride_dom,
        stride_dkpb, stride_dkph, stride_dkpc,
        stride_dvpb, stride_dvph, stride_dvpc,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ) -> None:
        """Accumulate shared-prefix `(dk_p, dv_p)` across all `K` branches in SRAM (race-free)."""
        pid_n = tl.program_id(axis=0)
        pid_bh = tl.program_id(axis=1).to(tl.int64)
        h = pid_bh % num_heads
        b = pid_bh // num_heads

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = n_offs < prefix_len
        n_i64 = n_offs.to(tl.int64)[:, None]
        d_offs = tl.arange(0, HEAD_DIM)

        kp_base = b * stride_kpb + h * stride_kph
        vp_base = b * stride_vpb + h * stride_vph
        kp_ptrs = k_p_ptr + kp_base + n_i64 * stride_kpc + d_offs[None, :]
        vp_ptrs = v_p_ptr + vp_base + n_i64 * stride_vpc + d_offs[None, :]
        k_tile = tl.load(kp_ptrs, mask=n_mask[:, None], other=0.0)
        v_tile = tl.load(vp_ptrs, mask=n_mask[:, None], other=0.0)

        dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
        dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

        # All branch queries attend to all prefix keys in both causal and non-causal modes.
        q_base = b * stride_qb + h * stride_qh
        do_base = b * stride_dob + h * stride_doh
        ld_base = (b * num_branches * num_heads + h) * branch_len
        ld_stride_k = num_heads * branch_len

        for _ in range(0, num_branches):
            for start_m in range(0, branch_len, BLOCK_M):
                m_offs = start_m + tl.arange(0, BLOCK_M)
                m_mask = m_offs < branch_len
                m_i64 = m_offs.to(tl.int64)[:, None]

                q_ptrs = q_b_ptr + q_base + m_i64 * stride_qm + d_offs[None, :]
                do_ptrs = do_b_ptr + do_base + m_i64 * stride_dom + d_offs[None, :]
                q_tile = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)
                do_tile = tl.load(do_ptrs, mask=m_mask[:, None], other=0.0)
                ld_ptrs = ld_base + m_offs.to(tl.int64)
                lse = tl.load(lse_ptr + ld_ptrs, mask=m_mask, other=0.0)
                delta = tl.load(delta_ptr + ld_ptrs, mask=m_mask, other=0.0)

                qk_t = tl.dot(k_tile, tl.trans(q_tile), allow_tf32=False).to(tl.float32) * qk_scale
                valid = n_mask[:, None] & m_mask[None, :]
                p_t = tl.math.exp2(tl.where(valid, qk_t - lse[None, :], float("-inf")))

                dv += tl.dot(p_t.to(do_tile.dtype), do_tile, allow_tf32=False).to(tl.float32)
                dp_t = tl.dot(v_tile, tl.trans(do_tile), allow_tf32=False).to(tl.float32)
                ds_t = p_t * (dp_t - delta[None, :])
                dk += tl.dot(ds_t.to(q_tile.dtype), q_tile, allow_tf32=False).to(tl.float32)

            q_base += stride_qk
            do_base += stride_dok
            ld_base += ld_stride_k

        dk = dk * sm_scale
        dkp_base = b * stride_dkpb + h * stride_dkph
        dvp_base = b * stride_dvpb + h * stride_dvph
        dkp_ptrs = dk_p_ptr + dkp_base + n_i64 * stride_dkpc + d_offs[None, :]
        dvp_ptrs = dv_p_ptr + dvp_base + n_i64 * stride_dvpc + d_offs[None, :]
        tl.store(dkp_ptrs, dk.to(dk_p_ptr.dtype.element_ty), mask=n_mask[:, None])
        tl.store(dvp_ptrs, dv.to(dv_p_ptr.dtype.element_ty), mask=n_mask[:, None])

    def _launch_branch_prefix_attn_fwd_triton(
        q_b: torch.Tensor,
        k_p: torch.Tensor,
        v_p: torch.Tensor,
        k_b: torch.Tensor,
        v_b: torch.Tensor,
        *,
        causal_branches: bool,
        save_lse: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Launch `_branch_prefix_attn_fwd_kernel` on validated last-dim-contiguous CUDA tensors."""
        B, K, H, M, Dh = q_b.shape
        C = k_p.size(2)
        out = torch.empty((B, K, H, M, Dh), device=q_b.device, dtype=q_b.dtype)
        lse = (
            torch.empty((B, K, H, M), device=q_b.device, dtype=torch.float32)
            if save_lse
            else None
        )
        lse_arg = (
            lse if lse is not None else torch.empty(0, device=q_b.device, dtype=torch.float32)
        )
        qk_scale = (1.0 / math.sqrt(Dh)) * _LOG2E
        block_m, block_n = _fwd_tile_config(q_b.dtype, Dh, M)

        grid = (triton.cdiv(M, block_m), B * K * H)
        with torch.cuda.device(q_b.device):
            _branch_prefix_attn_fwd_kernel[grid](
                q_b, k_p, v_p, k_b, v_b, out, lse_arg,
                qk_scale, K, H, C, M,
                *q_b.stride()[:4], *k_p.stride()[:3], *v_p.stride()[:3],
                *k_b.stride()[:4], *v_b.stride()[:4], *out.stride()[:4],
                HEAD_DIM=Dh, BLOCK_M=block_m, BLOCK_N=block_n,
                CAUSAL_BRANCHES=causal_branches, SAVE_LSE=save_lse,
                num_warps=4, num_stages=2,
            )
        return out, lse

    def _launch_branch_prefix_attn_bwd_triton(
        q_b: torch.Tensor,
        k_p: torch.Tensor,
        v_p: torch.Tensor,
        k_b: torch.Tensor,
        v_b: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        grad_out: torch.Tensor,
        *,
        causal_branches: bool,
        needs_input_grad: tuple[bool, ...],
    ) -> tuple[torch.Tensor | None, ...]:
        """Launch only the required zero-expansion Triton backward kernels."""
        need_qb, need_kp, need_vp, need_kb, need_vb = needs_input_grad
        grad_o = _ensure_last_dim_contiguous(grad_out.to(q_b.dtype))

        B, K, H, M, Dh = q_b.shape
        C = k_p.size(2)
        sm_scale = 1.0 / math.sqrt(Dh)
        qk_scale = sm_scale * _LOG2E
        block_m, block_n = _bwd_tile_config(q_b.dtype, Dh, M)
        dkb_block_n = min(block_n, 32) if M <= 32 else block_n
        delta_bm = 32 if M <= 32 else 64

        dq_b: torch.Tensor | None = None
        dk_p: torch.Tensor | None = None
        dv_p: torch.Tensor | None = None
        dk_b: torch.Tensor | None = None
        dv_b: torch.Tensor | None = None

        with torch.cuda.device(q_b.device):
            delta = torch.empty((B, K, H, M), device=q_b.device, dtype=torch.float32)
            _branch_prefix_attn_bwd_delta_kernel[(triton.cdiv(M, delta_bm), B * K * H)](
                out, grad_o, delta, K, H, M,
                *out.stride()[:4], *grad_o.stride()[:4],
                HEAD_DIM=Dh, BLOCK_M=delta_bm, num_warps=4,
            )

            if need_qb:
                dq_b = torch.empty((B, K, H, M, Dh), device=q_b.device, dtype=q_b.dtype)
                _branch_prefix_attn_bwd_dq_kernel[(triton.cdiv(M, block_m), B * K * H)](
                    q_b, k_p, v_p, k_b, v_b, grad_o, lse, delta, dq_b,
                    sm_scale, qk_scale, K, H, C, M,
                    *q_b.stride()[:4], *k_p.stride()[:3], *v_p.stride()[:3],
                    *k_b.stride()[:4], *v_b.stride()[:4],
                    *grad_o.stride()[:4], *dq_b.stride()[:4],
                    HEAD_DIM=Dh, BLOCK_M=block_m, BLOCK_N=block_n,
                    CAUSAL_BRANCHES=causal_branches, num_warps=4, num_stages=2,
                )

            if need_kp or need_vp:
                dk_p_buf = torch.empty((B, H, C, Dh), device=q_b.device, dtype=k_p.dtype)
                dv_p_buf = torch.empty((B, H, C, Dh), device=q_b.device, dtype=v_p.dtype)
                _branch_prefix_attn_bwd_dkp_dvp_kernel[(triton.cdiv(C, block_n), B * H)](
                    q_b, k_p, v_p, grad_o, lse, delta, dk_p_buf, dv_p_buf,
                    sm_scale, qk_scale, K, H, C, M,
                    *q_b.stride()[:4], *k_p.stride()[:3], *v_p.stride()[:3],
                    *grad_o.stride()[:4], *dk_p_buf.stride()[:3], *dv_p_buf.stride()[:3],
                    HEAD_DIM=Dh, BLOCK_M=block_m, BLOCK_N=block_n,
                    num_warps=4, num_stages=2,
                )
                dk_p = dk_p_buf if need_kp else None
                dv_p = dv_p_buf if need_vp else None

            if need_kb or need_vb:
                dk_b_buf = torch.empty((B, K, H, M, Dh), device=q_b.device, dtype=k_b.dtype)
                dv_b_buf = torch.empty((B, K, H, M, Dh), device=q_b.device, dtype=v_b.dtype)
                _branch_prefix_attn_bwd_dkb_dvb_kernel[(triton.cdiv(M, dkb_block_n), B * K * H)](
                    q_b, k_b, v_b, grad_o, lse, delta, dk_b_buf, dv_b_buf,
                    sm_scale, qk_scale, K, H, M,
                    *q_b.stride()[:4], *k_b.stride()[:4], *v_b.stride()[:4],
                    *grad_o.stride()[:4], *dk_b_buf.stride()[:4], *dv_b_buf.stride()[:4],
                    HEAD_DIM=Dh, BLOCK_M=block_m, BLOCK_N=dkb_block_n,
                    CAUSAL_BRANCHES=causal_branches, num_warps=4, num_stages=2,
                )
                dk_b = dk_b_buf if need_kb else None
                dv_b = dv_b_buf if need_vb else None

        return (dq_b, dk_p, dv_p, dk_b, dv_b)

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
            q_b = _ensure_last_dim_contiguous(q_b)
            k_p = _ensure_last_dim_contiguous(k_p)
            v_p = _ensure_last_dim_contiguous(v_p)
            k_b = _ensure_last_dim_contiguous(k_b)
            v_b = _ensure_last_dim_contiguous(v_b)

            save_lse = any(ctx.needs_input_grad[:5])
            out, lse = _launch_branch_prefix_attn_fwd_triton(
                q_b, k_p, v_p, k_b, v_b, causal_branches=causal_branches, save_lse=save_lse
            )
            if save_lse:
                assert lse is not None
                ctx.save_for_backward(q_b, k_p, v_p, k_b, v_b, out, lse)
            ctx.causal_branches = causal_branches
            return out

        @staticmethod
        def backward(
            ctx: Any,
            grad_out: torch.Tensor,
        ) -> tuple[torch.Tensor | None, ...]:
            needs = tuple(ctx.needs_input_grad[:5])
            if not any(needs):
                return (None, None, None, None, None, None)

            q_b, k_p, v_p, k_b, v_b, out, lse = ctx.saved_tensors
            grads = _launch_branch_prefix_attn_bwd_triton(
                q_b, k_p, v_p, k_b, v_b, out, lse, grad_out,
                causal_branches=ctx.causal_branches,
                needs_input_grad=needs,
            )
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
        and head_dim in TRITON_HEAD_DIMS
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
        needs_grad = torch.is_grad_enabled() and any(
            t.requires_grad for t in (q_b, k_p, v_p, k_b, v_b)
        )
        if not needs_grad:
            out, _ = _launch_branch_prefix_attn_fwd_triton(
                _ensure_last_dim_contiguous(q_b),
                _ensure_last_dim_contiguous(k_p),
                _ensure_last_dim_contiguous(v_p),
                _ensure_last_dim_contiguous(k_b),
                _ensure_last_dim_contiguous(v_b),
                causal_branches=bool(causal_branches),
                save_lse=False,
            )
            return out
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
        use_triton: Use the zero-expansion Triton CUDA forward/backward kernels when Triton is
            installed, inputs are on CUDA with dtype in `(float16, bfloat16, float32)`, `C > 0`,
            `M > 0`, and `Dh in (16, 32, 64, 128)`. Falls back automatically to exact pure-PyTorch
            SDPA.

    Returns:
        `(B, K, H, M, Dh)` branch attention outputs.
    """
    _validate_branch_prefix_inputs(q_b, k_p, v_p, k_b, v_b)
    return _fused_branch_prefix_attention_unchecked(
        q_b, k_p, v_p, k_b, v_b, causal_branches=causal_branches, use_triton=use_triton
    )
