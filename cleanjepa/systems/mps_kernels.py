"""Optional runtime-compiled Metal (MPS) kernels for regularizers with pure-PyTorch fallback.

Accelerates the three projection-heavy anti-collapse regularizers on Apple Silicon MPS using
`torch.mps.compile_shader` (PyTorch 2.6+, zero build step, zero extra dependencies):

- `mps_sigreg_epps_pulley`: Fused Epps-Pulley statistic and analytic backward for `SIGReg`
  (LeJEPA / LeWM), using Euler phasor recurrence (`e^{i k dt p} = (e^{i dt p})^k`) on uniform
  grids (`2 <= K <= 65`) and a general arbitrary-knot path otherwise, avoiding `(N, M, K)`
  materialization.
- `mps_rdmreg_loss`: Chunked sliced 2-Wasserstein loss and gradient for `RDMReg`
  (Rectified LpJEPA / LpWM), fusing threadgroup bitonic sort, squared quantile error, and
  inverse-permutation gradient scatter in one Metal pass for `B <= 1024`.
- `mps_visreg_shape_loss`: Chunked sliced 2-Wasserstein shape loss and gradient for `VISReg`,
  fusing threadgroup bitonic sort against fixed Gaussian quantiles and gradient scatter for
  `B <= 1024`.

On CPU, CUDA, PyTorch < 2.6, or unsupported batch sizes (`B > 1024` for bitonic sort), every
entry point falls back automatically to exact pure-PyTorch FP32.
"""

from __future__ import annotations

import functools
from typing import Any

import torch

from cleanjepa.accel import disable_autocast
from cleanjepa.systems.rdmreg_kernel import DEFAULT_PROJ_CHUNK_SIZE, fused_rdmreg_loss
from cleanjepa.systems.sigreg_kernel import _sigreg_epps_pulley_pytorch

HAS_MPS_SHADERS: bool = (
    hasattr(torch.backends, "mps")
    and hasattr(torch, "mps")
    and hasattr(torch.mps, "compile_shader")
)

_MAX_PHASOR_KNOTS = 65
_MAX_BITONIC_B = 1024


def supports_mps_sort(device: torch.device, batch_size: int) -> bool:
    """Whether the Metal sorting kernel can process groups of B samples on device."""
    return device.type == "mps" and HAS_MPS_SHADERS and batch_size <= _MAX_BITONIC_B


_MSL_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

kernel void sigreg_phasor_fwd(
    device const float* proj [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device const float* phi [[buffer(2)]],
    device float* diff_cos [[buffer(3)]],
    device float* mean_sin [[buffer(4)]],
    device float* err_w [[buffer(5)]],
    constant float& dt [[buffer(6)]],
    constant uint& n_samples [[buffer(7)]],
    constant uint& n_proj [[buffer(8)]],
    constant uint& n_knots [[buffer(9)]],
    uint m [[thread_position_in_grid]]
) {
    if (m >= n_proj) return;

    float sum_cos[65];
    float sum_sin[65];
    for (uint k = 0; k < n_knots; ++k) {
        sum_cos[k] = 0.0f;
        sum_sin[k] = 0.0f;
    }

    for (uint n = 0; n < n_samples; ++n) {
        float p = proj[n * n_proj + m];
        float angle = p * dt;
        float c1 = cos(angle);
        float s1 = sin(angle);
        sum_cos[0] += 1.0f;
        sum_cos[1] += c1;
        sum_sin[1] += s1;
        float ck = c1;
        float sk = s1;
        for (uint k = 2; k < n_knots; ++k) {
            float ck_next = fma(ck, c1, -sk * s1);
            float sk_next = fma(sk, c1, ck * s1);
            ck = ck_next;
            sk = sk_next;
            sum_cos[k] += ck;
            sum_sin[k] += sk;
        }
    }

    float inv_n = 1.0f / float(n_samples);
    float acc = 0.0f;
    uint row_off = m * n_knots;
    for (uint k = 0; k < n_knots; ++k) {
        float dc = sum_cos[k] * inv_n - phi[k];
        float ms = sum_sin[k] * inv_n;
        diff_cos[row_off + k] = dc;
        mean_sin[row_off + k] = ms;
        acc = fma(weights[k], fma(dc, dc, ms * ms), acc);
    }
    err_w[m] = acc;
}

kernel void sigreg_phasor_bwd(
    device const float* proj [[buffer(0)]],
    device const float* diff_cos [[buffer(1)]],
    device const float* mean_sin [[buffer(2)]],
    device const float* weights [[buffer(3)]],
    device const float* grad_out [[buffer(4)]],
    device float* grad_proj [[buffer(5)]],
    constant float& dt [[buffer(6)]],
    constant uint& n_samples [[buffer(7)]],
    constant uint& n_proj [[buffer(8)]],
    constant uint& n_knots [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint m = gid.x;
    uint n = gid.y;
    if (m >= n_proj || n >= n_samples) return;

    float p = proj[n * n_proj + m];
    float angle = p * dt;
    float c1 = cos(angle);
    float s1 = sin(angle);
    uint row_off = m * n_knots;

    // k = 0 contributes 0 since t_0 = 0.
    float acc = (weights[1] * dt) * fma(mean_sin[row_off + 1], c1, -diff_cos[row_off + 1] * s1);
    float ck = c1;
    float sk = s1;
    for (uint k = 2; k < n_knots; ++k) {
        float ck_next = fma(ck, c1, -sk * s1);
        float sk_next = fma(sk, c1, ck * s1);
        ck = ck_next;
        sk = sk_next;
        float wt = weights[k] * (float(k) * dt);
        acc = fma(wt, fma(mean_sin[row_off + k], ck, -diff_cos[row_off + k] * sk), acc);
    }
    grad_proj[n * n_proj + m] = acc * (grad_out[0] * (2.0f / float(n_proj)));
}

kernel void sigreg_general_fwd(
    device const float* proj [[buffer(0)]],
    device const float* t_buf [[buffer(1)]],
    device const float* weights [[buffer(2)]],
    device const float* phi [[buffer(3)]],
    device float* diff_cos [[buffer(4)]],
    device float* mean_sin [[buffer(5)]],
    device float* err_w [[buffer(6)]],
    constant uint& n_samples [[buffer(7)]],
    constant uint& n_proj [[buffer(8)]],
    constant uint& n_knots [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint m = gid.x;
    uint k = gid.y;
    if (m >= n_proj || k >= n_knots) return;

    float tk = t_buf[k];
    float sum_cos = 0.0f;
    float sum_sin = 0.0f;
    for (uint n = 0; n < n_samples; ++n) {
        float angle = proj[n * n_proj + m] * tk;
        sum_cos += cos(angle);
        sum_sin += sin(angle);
    }
    float inv_n = 1.0f / float(n_samples);
    float dc = sum_cos * inv_n - phi[k];
    float ms = sum_sin * inv_n;
    uint idx = m * n_knots + k;
    diff_cos[idx] = dc;
    mean_sin[idx] = ms;
    err_w[idx] = weights[k] * fma(dc, dc, ms * ms);
}

kernel void sigreg_general_bwd(
    device const float* proj [[buffer(0)]],
    device const float* diff_cos [[buffer(1)]],
    device const float* mean_sin [[buffer(2)]],
    device const float* t_buf [[buffer(3)]],
    device const float* weights [[buffer(4)]],
    device const float* grad_out [[buffer(5)]],
    device float* grad_proj [[buffer(6)]],
    constant uint& n_samples [[buffer(7)]],
    constant uint& n_proj [[buffer(8)]],
    constant uint& n_knots [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint m = gid.x;
    uint n = gid.y;
    if (m >= n_proj || n >= n_samples) return;

    float p = proj[n * n_proj + m];
    uint row_off = m * n_knots;
    float acc = 0.0f;
    for (uint k = 0; k < n_knots; ++k) {
        float tk = t_buf[k];
        float angle = p * tk;
        float wt = weights[k] * tk;
        acc = fma(wt, fma(mean_sin[row_off + k], cos(angle), -diff_cos[row_off + k] * sin(angle)), acc);
    }
    grad_proj[n * n_proj + m] = acc * (grad_out[0] * (2.0f / float(n_proj)));
}

inline bool greater_indexed(float va, ushort ia, float vb, ushort ib, uint B) {
    bool pad_a = (ia >= B);
    bool pad_b = (ib >= B);
    if (pad_a != pad_b) return pad_a;
    if (va != vb) return va > vb;
    return ia > ib;
}

inline bool greater_val(float va, ushort ia, float vb, ushort ib, uint B) {
    bool pad_a = (ia >= B);
    bool pad_b = (ib >= B);
    if (pad_a != pad_b) return pad_a;
    return va > vb;
}

kernel void rdmreg_sort_loss_scatter(
    device const float* z_proj [[buffer(0)]],
    device const float* t_proj [[buffer(1)]],
    device float* grad_p [[buffer(2)]],
    device float* row_sq [[buffer(3)]],
    constant uint& n_rows [[buffer(4)]],
    constant uint& B [[buffer(5)]],
    constant uint& P [[buffer(6)]],
    constant float& scale [[buffer(7)]],
    constant uint& compute_grad [[buffer(8)]],
    uint lid [[thread_position_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= n_rows) return;

    threadgroup float z_val[1024];
    threadgroup ushort z_idx[1024];
    threadgroup float t_val[1024];
    threadgroup ushort t_idx[1024];

    ulong row_off = ulong(row) * ulong(B);
    if (lid < B) {
        z_val[lid] = z_proj[row_off + lid];
        t_val[lid] = t_proj[row_off + lid];
    } else {
        z_val[lid] = 0.0f;
        t_val[lid] = 0.0f;
    }
    z_idx[lid] = ushort(lid);
    t_idx[lid] = ushort(lid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2; k <= P; k <<= 1) {
        bool asc = ((lid & k) == 0);
        for (uint j = k >> 1; j > 0; j >>= 1) {
            uint ixj = lid ^ j;
            if (ixj > lid) {
                float za = z_val[lid];
                ushort zia = z_idx[lid];
                float zb = z_val[ixj];
                ushort zib = z_idx[ixj];
                bool z_gt = greater_indexed(za, zia, zb, zib, B);
                if (asc ? z_gt : !z_gt) {
                    z_val[lid] = zb;
                    z_idx[lid] = zib;
                    z_val[ixj] = za;
                    z_idx[ixj] = zia;
                }

                float ta = t_val[lid];
                ushort tia = t_idx[lid];
                float tb = t_val[ixj];
                ushort tib = t_idx[ixj];
                bool t_gt = greater_val(ta, tia, tb, tib, B);
                if (asc ? t_gt : !t_gt) {
                    t_val[lid] = tb;
                    t_idx[lid] = tib;
                    t_val[ixj] = ta;
                    t_idx[ixj] = tia;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    float sq = 0.0f;
    if (lid < B) {
        float diff = z_val[lid] - t_val[lid];
        sq = diff * diff;
        if (compute_grad != 0) {
            grad_p[row_off + ulong(z_idx[lid])] = scale * diff;
        }
    }
    z_val[lid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = P >> 1; stride > 0; stride >>= 1) {
        if (lid < stride) {
            z_val[lid] += z_val[lid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0) {
        row_sq[row] = z_val[0];
    }
}

kernel void visreg_sort_loss_scatter(
    device const float* z_proj [[buffer(0)]],
    device const float* target_q [[buffer(1)]],
    device float* grad_p [[buffer(2)]],
    device float* row_sq [[buffer(3)]],
    constant uint& n_rows [[buffer(4)]],
    constant uint& B [[buffer(5)]],
    constant uint& P [[buffer(6)]],
    constant float& scale [[buffer(7)]],
    constant uint& compute_grad [[buffer(8)]],
    uint lid [[thread_position_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]]
) {
    if (row >= n_rows) return;

    threadgroup float z_val[1024];
    threadgroup ushort z_idx[1024];

    ulong row_off = ulong(row) * ulong(B);
    z_val[lid] = (lid < B) ? z_proj[row_off + lid] : 0.0f;
    z_idx[lid] = ushort(lid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2; k <= P; k <<= 1) {
        bool asc = ((lid & k) == 0);
        for (uint j = k >> 1; j > 0; j >>= 1) {
            uint ixj = lid ^ j;
            if (ixj > lid) {
                float za = z_val[lid];
                ushort zia = z_idx[lid];
                float zb = z_val[ixj];
                ushort zib = z_idx[ixj];
                bool z_gt = greater_indexed(za, zia, zb, zib, B);
                if (asc ? z_gt : !z_gt) {
                    z_val[lid] = zb;
                    z_idx[lid] = zib;
                    z_val[ixj] = za;
                    z_idx[ixj] = zia;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    float sq = 0.0f;
    if (lid < B) {
        float diff = z_val[lid] - target_q[lid];
        sq = diff * diff;
        if (compute_grad != 0) {
            grad_p[row_off + ulong(z_idx[lid])] = scale * diff;
        }
    }
    z_val[lid] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = P >> 1; stride > 0; stride >>= 1) {
        if (lid < stride) {
            z_val[lid] += z_val[lid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0) {
        row_sq[row] = z_val[0];
    }
}
"""


@functools.lru_cache(maxsize=1)
def _get_mps_library() -> Any:
    return torch.mps.compile_shader(_MSL_SOURCE)


def _next_pow2(n: int) -> int:
    return max(2, 1 << (n - 1).bit_length())


class _MPSSIGRegEppsPulleyFn(torch.autograd.Function):
    """Autograd bridge for Metal-fused Epps-Pulley forward and analytic backward."""

    @staticmethod
    def forward(
        ctx: Any,
        proj: torch.Tensor,
        t: torch.Tensor,
        weights: torch.Tensor,
        phi: torch.Tensor,
        uniform_step: float | None,
    ) -> torch.Tensor:
        proj_f = proj.float().contiguous()
        t_f = t.float().contiguous()
        w_f = weights.float().contiguous()
        phi_f = phi.float().contiguous()
        n_samples, n_proj = proj_f.shape
        n_knots = t_f.numel()

        diff_cos = torch.empty((n_proj, n_knots), device=proj_f.device, dtype=torch.float32)
        mean_sin = torch.empty((n_proj, n_knots), device=proj_f.device, dtype=torch.float32)
        lib = _get_mps_library()

        use_phasor = uniform_step is not None and 2 <= n_knots <= _MAX_PHASOR_KNOTS
        if use_phasor:
            err_w = torch.empty((n_proj,), device=proj_f.device, dtype=torch.float32)
            lib.sigreg_phasor_fwd(
                proj_f,
                w_f,
                phi_f,
                diff_cos,
                mean_sin,
                err_w,
                float(uniform_step),
                n_samples,
                n_proj,
                n_knots,
                threads=n_proj,
                group_size=min(256, n_proj),
            )
        else:
            err_w = torch.empty((n_proj, n_knots), device=proj_f.device, dtype=torch.float32)
            lib.sigreg_general_fwd(
                proj_f,
                t_f,
                w_f,
                phi_f,
                diff_cos,
                mean_sin,
                err_w,
                n_samples,
                n_proj,
                n_knots,
                threads=(n_proj, n_knots),
                group_size=(min(32, n_proj), min(8, n_knots)),
            )

        ctx.save_for_backward(proj_f, diff_cos, mean_sin, t_f, w_f)
        ctx.proj_dtype = proj.dtype
        ctx.uniform_step = float(uniform_step) if use_phasor else None
        return err_w.sum() * (float(n_samples) / float(n_proj))

    @staticmethod
    def backward(
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None, None]:
        proj_f, diff_cos, mean_sin, t_f, w_f = ctx.saved_tensors
        n_samples, n_proj = proj_f.shape
        n_knots = t_f.numel()
        grad_out_f = grad_output.float().reshape(1).contiguous()
        grad_proj = torch.empty_like(proj_f)
        lib = _get_mps_library()

        if ctx.uniform_step is not None:
            lib.sigreg_phasor_bwd(
                proj_f,
                diff_cos,
                mean_sin,
                w_f,
                grad_out_f,
                grad_proj,
                ctx.uniform_step,
                n_samples,
                n_proj,
                n_knots,
                threads=(n_proj, n_samples),
                group_size=(min(32, n_proj), min(8, n_samples)),
            )
        else:
            lib.sigreg_general_bwd(
                proj_f,
                diff_cos,
                mean_sin,
                t_f,
                w_f,
                grad_out_f,
                grad_proj,
                n_samples,
                n_proj,
                n_knots,
                threads=(n_proj, n_samples),
                group_size=(min(32, n_proj), min(8, n_samples)),
            )
        return grad_proj.to(ctx.proj_dtype), None, None, None, None


def mps_sigreg_epps_pulley(
    proj: torch.Tensor,
    t: torch.Tensor,
    weights: torch.Tensor,
    phi: torch.Tensor,
    *,
    use_mps: bool = True,
    uniform_step: float | None = None,
) -> torch.Tensor:
    """Compute the SIGReg Epps-Pulley statistic on 1D projections with Metal fusion on MPS.

    Args:
        proj: Projected embeddings of shape `(N, M)` or `(G, N, M)` (folded to `(N, G * M)`).
        t: Quadrature knots of shape `(K,)`.
        weights: Quadrature weights of shape `(K,)`.
        phi: Target standard-normal characteristic function values of shape `(K,)`.
        use_mps: Dispatch to the Metal shader on MPS when available; False forces pure PyTorch.
        uniform_step: Optional positive spacing `dt` when `t_k = k * dt` (`2 <= K <= 65`).

    Returns:
        Scalar FP32 Epps-Pulley statistic matching `SIGReg._epps_pulley`.
    """
    if proj.ndim == 2:
        proj_2d = proj
    elif proj.ndim == 3:
        G, N, M = proj.shape
        proj_2d = proj.transpose(0, 1).reshape(N, G * M)  # (N, G * M)
    else:
        raise ValueError(
            f"Expected 2D (N, M) or 3D (G, N, M) proj tensor, got shape {tuple(proj.shape)}."
        )

    if proj_2d.size(0) < 1 or proj_2d.size(1) < 1:
        raise ValueError(f"proj dimensions must be non-empty, got shape {tuple(proj.shape)}.")
    if t.ndim != 1 or weights.ndim != 1 or phi.ndim != 1:
        raise ValueError("t, weights, and phi must be 1D tensors of shape (K,).")
    if not (t.numel() == weights.numel() == phi.numel()) or t.numel() < 1:
        raise ValueError(
            f"t, weights, and phi must have the same non-zero length, got "
            f"{t.numel()}, {weights.numel()}, {phi.numel()}."
        )
    if uniform_step is not None and uniform_step <= 0.0:
        raise ValueError(f"uniform_step must be positive, got {uniform_step}.")

    with disable_autocast(proj_2d.device):
        if use_mps and HAS_MPS_SHADERS and proj_2d.device.type == "mps":
            return _MPSSIGRegEppsPulleyFn.apply(proj_2d, t, weights, phi, uniform_step)
        return _sigreg_epps_pulley_pytorch(proj_2d, t, weights, phi)


def _mps_rdmreg_chunked_impl(
    z: torch.Tensor,
    target: torch.Tensor,
    proj_dirs: torch.Tensor,
    *,
    proj_chunk_size: int,
    need_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Chunked Metal bitonic-sort RDMReg on `(G, B, D)` with `B <= 1024`."""
    G, B, D = z.shape
    M = proj_dirs.size(1)
    total_elems = float(G * B * M)
    scale = 2.0 / total_elems
    padded_b = _next_pow2(B)
    lib = _get_mps_library()

    z_dgb = z.float().permute(2, 0, 1).reshape(D, G * B).contiguous()  # (D, G * B)
    t_dgb = target.float().permute(2, 0, 1).reshape(D, G * B).contiguous()  # (D, G * B)
    proj_f = proj_dirs.float().contiguous()  # (D, M)

    grad_z_dgb = torch.zeros_like(z_dgb) if need_grad else None
    loss_acc = torch.zeros((), device=z.device, dtype=torch.float32)

    for c_start in range(0, M, proj_chunk_size):
        c_end = min(c_start + proj_chunk_size, M)
        c_len = c_end - c_start
        n_rows = c_len * G
        u_c = proj_f[:, c_start:c_end]  # (D, c_len)

        z_c = torch.matmul(u_c.T, z_dgb).reshape(n_rows, B).contiguous()
        t_c = torch.matmul(u_c.T, t_dgb).reshape(n_rows, B).contiguous()
        row_sq = torch.empty((n_rows,), device=z.device, dtype=torch.float32)
        grad_p = (
            torch.empty((n_rows, B), device=z.device, dtype=torch.float32)
            if need_grad
            else torch.empty((1,), device=z.device, dtype=torch.float32)
        )

        lib.rdmreg_sort_loss_scatter(
            z_c,
            t_c,
            grad_p,
            row_sq,
            n_rows,
            B,
            padded_b,
            scale,
            1 if need_grad else 0,
            threads=n_rows * padded_b,
            group_size=padded_b,
        )
        loss_acc = loss_acc + row_sq.sum() / total_elems

        if need_grad:
            assert grad_z_dgb is not None
            grad_z_dgb.addmm_(u_c, grad_p.reshape(c_len, G * B))

    if not need_grad:
        return loss_acc, None
    assert grad_z_dgb is not None
    grad_z = grad_z_dgb.reshape(D, G, B).permute(1, 2, 0).contiguous()  # (G, B, D)
    return loss_acc, grad_z


class _MPSRDMRegFn(torch.autograd.Function):
    """Autograd bridge storing only `(G, B, D)` gradient for O(1) backward memory."""

    @staticmethod
    def forward(
        ctx: Any,
        z: torch.Tensor,
        target: torch.Tensor,
        proj_dirs: torch.Tensor,
        proj_chunk_size: int,
    ) -> torch.Tensor:
        loss, grad_z = _mps_rdmreg_chunked_impl(
            z,
            target,
            proj_dirs,
            proj_chunk_size=proj_chunk_size,
            need_grad=True,
        )
        assert grad_z is not None
        ctx.save_for_backward(grad_z)
        ctx.z_dtype = z.dtype
        return loss

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        (grad_z,) = ctx.saved_tensors
        return (grad_z * grad_output.float()).to(ctx.z_dtype), None, None, None


def mps_rdmreg_loss(
    z: torch.Tensor,
    target: torch.Tensor,
    proj_dirs: torch.Tensor,
    *,
    proj_chunk_size: int | None = DEFAULT_PROJ_CHUNK_SIZE,
    use_mps: bool = True,
) -> torch.Tensor:
    """Compute the RDMReg sliced 2-Wasserstein loss with fused Metal bitonic sort on MPS.

    Falls back automatically to `fused_rdmreg_loss(..., use_triton=False)` when not on MPS,
    when `use_mps=False`, when `HAS_MPS_SHADERS` is False, or when `B > 1024`.

    Args:
        z: Embeddings of shape `(B, D)` or `(G, B, D)`.
        target: Target distribution samples with the same shape and device as `z`.
        proj_dirs: Projection directions of shape `(D, M)` on the same device as `z`.
        proj_chunk_size: Projection columns per chunk (default: 512).
        use_mps: Dispatch to the Metal shader on MPS when available; False forces pure PyTorch.

    Returns:
        Scalar FP32 sliced 2-Wasserstein loss matching `RDMReg._match`.
    """
    if z.ndim == 2:
        z_3d = z.unsqueeze(0)
        target_3d = target.unsqueeze(0) if target.ndim == 2 else target
    elif z.ndim == 3:
        z_3d = z
        target_3d = target
    else:
        raise ValueError(
            f"Expected 2D (B, D) or 3D (G, B, D) z tensor, got shape {tuple(z.shape)}."
        )

    if target.shape != z.shape:
        raise ValueError(f"target shape {tuple(target.shape)} must match z shape {tuple(z.shape)}.")
    if proj_dirs.ndim != 2 or proj_dirs.size(0) != z.size(-1):
        raise ValueError(
            f"Expected proj_dirs of shape ({z.size(-1)}, M), got {tuple(proj_dirs.shape)}."
        )
    if z_3d.size(0) < 1 or z_3d.size(1) < 1 or z_3d.size(2) < 1 or proj_dirs.size(1) < 1:
        raise ValueError(
            f"z and proj_dirs dimensions must be non-empty, got z={tuple(z.shape)} "
            f"and proj_dirs={tuple(proj_dirs.shape)}."
        )
    if target.device != z.device or proj_dirs.device != z.device:
        raise ValueError(
            f"z, target, and proj_dirs must be on the same device, got "
            f"{z.device}, {target.device}, {proj_dirs.device}."
        )
    chunk_size = DEFAULT_PROJ_CHUNK_SIZE if proj_chunk_size is None else int(proj_chunk_size)
    if chunk_size < 1:
        raise ValueError(f"proj_chunk_size must be positive, got {chunk_size}.")
    if torch.is_grad_enabled() and (target.requires_grad or proj_dirs.requires_grad):
        raise ValueError(
            "mps_rdmreg_loss only differentiates with respect to z; "
            "target and proj_dirs must not require gradients."
        )

    if not use_mps or not supports_mps_sort(z_3d.device, z_3d.size(1)):
        return fused_rdmreg_loss(z, target, proj_dirs, proj_chunk_size=chunk_size, use_triton=False)

    with disable_autocast(z_3d.device):
        if torch.is_grad_enabled() and z_3d.requires_grad:
            return _MPSRDMRegFn.apply(z_3d, target_3d, proj_dirs, chunk_size)
        loss, _ = _mps_rdmreg_chunked_impl(
            z_3d, target_3d, proj_dirs, proj_chunk_size=chunk_size, need_grad=False
        )
        return loss


def _mps_visreg_chunked_impl(
    normalized: torch.Tensor,
    proj_dirs: torch.Tensor,
    target_quantiles: torch.Tensor,
    *,
    proj_chunk_size: int,
    need_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Chunked Metal bitonic-sort VISReg shape loss on `(G, B, D)` with `B <= 1024`."""
    G, B, D = normalized.shape
    M = proj_dirs.size(1)
    total_elems = float(G * B * M)
    scale = 2.0 / total_elems
    padded_b = _next_pow2(B)
    lib = _get_mps_library()

    z_dgb = normalized.float().permute(2, 0, 1).reshape(D, G * B).contiguous()  # (D, G * B)
    proj_f = proj_dirs.float().contiguous()  # (D, M)
    q_f = target_quantiles.float().contiguous()  # (B,)

    grad_z_dgb = torch.zeros_like(z_dgb) if need_grad else None
    loss_acc = torch.zeros((), device=normalized.device, dtype=torch.float32)

    for c_start in range(0, M, proj_chunk_size):
        c_end = min(c_start + proj_chunk_size, M)
        c_len = c_end - c_start
        n_rows = c_len * G
        u_c = proj_f[:, c_start:c_end]  # (D, c_len)

        z_c = torch.matmul(u_c.T, z_dgb).reshape(n_rows, B).contiguous()
        row_sq = torch.empty((n_rows,), device=normalized.device, dtype=torch.float32)
        grad_p = (
            torch.empty((n_rows, B), device=normalized.device, dtype=torch.float32)
            if need_grad
            else torch.empty((1,), device=normalized.device, dtype=torch.float32)
        )

        lib.visreg_sort_loss_scatter(
            z_c,
            q_f,
            grad_p,
            row_sq,
            n_rows,
            B,
            padded_b,
            scale,
            1 if need_grad else 0,
            threads=n_rows * padded_b,
            group_size=padded_b,
        )
        loss_acc = loss_acc + row_sq.sum() / total_elems

        if need_grad:
            assert grad_z_dgb is not None
            grad_z_dgb.addmm_(u_c, grad_p.reshape(c_len, G * B))

    if not need_grad:
        return loss_acc, None
    assert grad_z_dgb is not None
    grad_z = grad_z_dgb.reshape(D, G, B).permute(1, 2, 0).contiguous()  # (G, B, D)
    return loss_acc, grad_z


class _MPSVISRegShapeFn(torch.autograd.Function):
    """Autograd bridge storing only `(G, B, D)` gradient for VISReg shape loss."""

    @staticmethod
    def forward(
        ctx: Any,
        normalized: torch.Tensor,
        proj_dirs: torch.Tensor,
        target_quantiles: torch.Tensor,
        proj_chunk_size: int,
    ) -> torch.Tensor:
        loss, grad_z = _mps_visreg_chunked_impl(
            normalized,
            proj_dirs,
            target_quantiles,
            proj_chunk_size=proj_chunk_size,
            need_grad=True,
        )
        assert grad_z is not None
        ctx.save_for_backward(grad_z)
        ctx.z_dtype = normalized.dtype
        return loss

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        (grad_z,) = ctx.saved_tensors
        return (grad_z * grad_output.float()).to(ctx.z_dtype), None, None, None


def mps_visreg_shape_loss(
    normalized: torch.Tensor,
    proj_dirs: torch.Tensor,
    target_quantiles: torch.Tensor,
    *,
    proj_chunk_size: int | None = DEFAULT_PROJ_CHUNK_SIZE,
    use_mps: bool = True,
) -> torch.Tensor:
    """Compute the VISReg sliced-Wasserstein shape loss with fused Metal bitonic sort on MPS.

    Falls back automatically to exact pure-PyTorch FP32 when not on MPS, when `use_mps=False`,
    when `HAS_MPS_SHADERS` is False, or when `B > 1024`.

    Args:
        normalized: Standardized embeddings of shape `(G, B, D)`.
        proj_dirs: Unit projection directions of shape `(D, M)` on the same device.
        target_quantiles: Standard Gaussian quantiles of shape `(B,)` on the same device.
        proj_chunk_size: Projection columns per chunk (default: 512).
        use_mps: Dispatch to the Metal shader on MPS when available; False forces pure PyTorch.

    Returns:
        Scalar FP32 shape loss matching `VISReg`.
    """
    if normalized.ndim != 3:
        raise ValueError(
            f"Expected 3D (G, B, D) normalized tensor, got shape {tuple(normalized.shape)}."
        )
    G, B, D = normalized.shape
    if proj_dirs.ndim != 2 or proj_dirs.size(0) != D:
        raise ValueError(f"Expected proj_dirs of shape ({D}, M), got {tuple(proj_dirs.shape)}.")
    if target_quantiles.ndim != 1 or target_quantiles.numel() != B:
        raise ValueError(
            f"Expected 1D target_quantiles of length {B}, got shape {tuple(target_quantiles.shape)}."
        )
    if G < 1 or B < 1 or D < 1 or proj_dirs.size(1) < 1:
        raise ValueError(
            f"normalized and proj_dirs must be non-empty, got {tuple(normalized.shape)} "
            f"and {tuple(proj_dirs.shape)}."
        )
    if proj_dirs.device != normalized.device or target_quantiles.device != normalized.device:
        raise ValueError(
            f"normalized, proj_dirs, and target_quantiles must be on the same device, got "
            f"{normalized.device}, {proj_dirs.device}, {target_quantiles.device}."
        )
    chunk_size = DEFAULT_PROJ_CHUNK_SIZE if proj_chunk_size is None else int(proj_chunk_size)
    if chunk_size < 1:
        raise ValueError(f"proj_chunk_size must be positive, got {chunk_size}.")
    if torch.is_grad_enabled() and (proj_dirs.requires_grad or target_quantiles.requires_grad):
        raise ValueError(
            "mps_visreg_shape_loss only differentiates with respect to normalized; "
            "proj_dirs and target_quantiles must not require gradients."
        )

    with disable_autocast(normalized.device):
        if not use_mps or not supports_mps_sort(normalized.device, B):
            projected = (normalized.float() @ proj_dirs.float()).sort(dim=1).values
            return (projected - target_quantiles.float().view(1, B, 1)).square().mean()
        if torch.is_grad_enabled() and normalized.requires_grad:
            return _MPSVISRegShapeFn.apply(normalized, proj_dirs, target_quantiles, chunk_size)
        loss, _ = _mps_visreg_chunked_impl(
            normalized, proj_dirs, target_quantiles, proj_chunk_size=chunk_size, need_grad=False
        )
        return loss
