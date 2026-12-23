"""Core JEPA execution primitives (CleanJepa 2.0, Layer 2 & Layer 3 dispatch).

Provides composable, pure-PyTorch tensor primitives driven directly by prediction semantics
(`visibility`, `context_reads_target`, `stop_gradient_target`, `stat_axes`, or an `ExecutionPlan`)
without imposing a trainer, custom tensor hierarchy, or architecture-specific branching:

- `shared_prefix_sdpa`: exact shared-prefix attention over one prefix and `K` isolated or causal
  branches, dispatching between single-pass `"packed"` SDPA (zero `K`-way KV expansion for
  moderate `C + KM`), two-phase `O(C^2 + K(CM + M^2))` `"sdpa"`, and the optional zero-expansion
  `"triton"` CUDA kernel in `cleanjepa.systems.prefix_attn_kernel`.
- `execute_branch_transformer`: runs standard Transformer blocks over `(prefix, branches)` using
  shared-prefix execution, folded-batch execution, or joint execution according to visibility and
  `context_reads_target`, skipping dead final-layer prefix computation.
- `gather_tokens`, `resolve_target`, and `encode_once_and_gather`: materialize per-relation token
  views while encoding each shared node once per step and honoring `rel.stop_gradient_target`.
- `reduce_stat_axes`: reshapes an arbitrary `(*leading, D)` tensor to `(M, G, D)` so only the
  declared `stat_axes` share statistics and all remaining non-feature axes stay independent groups.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

import torch
import torch.nn.functional as F
from torch import nn

from cleanjepa.models.vit import TransformerBlock
from cleanjepa.relations import (
    VALID_VISIBILITIES,
    ExecutionPlan,
    PredictionGraph,
    PredictionRelation,
    visibility_attention_mask,
)
from cleanjepa.systems.prefix_attn_kernel import (
    HAS_TRITON,
    _branch_prefix_attention_pytorch,
    _fused_branch_prefix_attention_unchecked,
)

T = TypeVar("T")

VALID_ATTENTION_BACKENDS: tuple[str, ...] = ("auto", "packed", "sdpa", "triton")
# Sequence-length threshold below which a single packed SDPA call (zero K-way prefix KV expansion)
# beats two-phase split attention on GPU before quadratic K(K - 1)M^2 cross-branch tiles dominate.
_PACKED_AUTO_MAX_SEQ_LEN: int = 768


def _resolve_shared_prefix_backend(
    backend: str,
    *,
    prefix_len: int,
    num_branches: int,
    branch_len: int,
    is_cuda: bool,
) -> str:
    """Resolve `"auto"` to a concrete shared-prefix attention backend from shape and autograd state.

    Selection policy for `"auto"`:
    - `"packed"` when `C > 0`, `K > 1`, and `C + K * M <= 768`: single fused `(B, C + KM, D)`
      SDPA pass with `visibility_attention_mask` (zero `K`-way KV expansion).
    - `"triton"` when `C + K * M > 768`, `C > 0`, `K > 1`, `not torch.is_grad_enabled()`, and
      Triton + CUDA are available: zero-copy SRAM streaming forward with no backward recomputation.
    - `"sdpa"` otherwise (including `C == 0`, `K <= 1`, and large `C + K * M > 768` under grad
      where two-phase SDPA avoids quadratic `K(K - 1)M^2` cross-branch tiles).
    """
    if backend != "auto":
        return backend
    if (
        prefix_len > 0
        and num_branches > 1
        and prefix_len + num_branches * branch_len <= _PACKED_AUTO_MAX_SEQ_LEN
    ):
        return "packed"
    if (
        not torch.is_grad_enabled()
        and HAS_TRITON
        and is_cuda
        and prefix_len > 0
        and num_branches > 1
    ):
        return "triton"
    return "sdpa"


def _packed_prefix_branch_mask(
    prefix_len: int,
    num_branches: int,
    branch_len: int,
    *,
    causal_prefix: bool,
    causal_branches: bool,
    device: torch.device,
) -> torch.Tensor:
    """Build `(C + KM, C + KM)` boolean attention mask via `visibility_attention_mask`."""
    if causal_prefix == causal_branches:
        vis = "causal" if causal_prefix else "isolated"
        return visibility_attention_mask(
            prefix_len, [branch_len] * num_branches, visibility=vis, device=device
        )
    mask = visibility_attention_mask(
        prefix_len, [branch_len] * num_branches, visibility="isolated", device=device
    )
    if causal_prefix and prefix_len > 0:
        mask[:prefix_len, :prefix_len].tril_()
    if causal_branches and branch_len > 0:
        tri = torch.tril(torch.ones((branch_len, branch_len), dtype=torch.bool, device=device))
        for k in range(num_branches):
            start = prefix_len + k * branch_len
            mask[start : start + branch_len, start : start + branch_len] = tri
    return mask


def _dispatch_branch_prefix_attention(
    q_b: torch.Tensor,
    k_p: torch.Tensor,
    v_p: torch.Tensor,
    k_b: torch.Tensor,
    v_b: torch.Tensor,
    *,
    causal_branches: bool,
    backend: str,
) -> torch.Tensor:
    """Dispatch validated branch-over-prefix attention to `"packed"`, `"sdpa"`, or `"triton"`."""
    B, K, H, M, Dh = q_b.shape
    C = k_p.size(2)
    if B == 0 or K == 0 or M == 0:
        return torch.empty_like(q_b)

    resolved = _resolve_shared_prefix_backend(
        backend, prefix_len=C, num_branches=K, branch_len=M, is_cuda=q_b.is_cuda
    )
    if resolved == "packed" and C > 0:
        KM = K * M
        q_flat = q_b.transpose(1, 2).reshape(B, H, KM, Dh)
        k_all = torch.cat([k_p, k_b.transpose(1, 2).reshape(B, H, KM, Dh)], dim=2)
        v_all = torch.cat([v_p, v_b.transpose(1, 2).reshape(B, H, KM, Dh)], dim=2)
        mask = _packed_prefix_branch_mask(
            C, K, M, causal_prefix=False, causal_branches=causal_branches, device=q_b.device
        )[C:]
        out = F.scaled_dot_product_attention(q_flat, k_all, v_all, attn_mask=mask)
        return out.reshape(B, H, K, M, Dh).transpose(1, 2)
    if resolved == "triton":
        return _fused_branch_prefix_attention_unchecked(
            q_b, k_p, v_p, k_b, v_b, causal_branches=causal_branches, use_triton=True
        )
    return _branch_prefix_attention_pytorch(
        q_b, k_p, v_p, k_b, v_b, causal_branches=causal_branches
    )


def _shared_prefix_sdpa_unchecked(
    q_prefix: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    q_branches: torch.Tensor,
    k_branches: torch.Tensor,
    v_branches: torch.Tensor,
    *,
    causal_prefix: bool,
    causal_branches: bool,
    backend: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Internal dispatch for validated `(prefix, branches)` shared-prefix attention."""
    B, H, C, Dh = q_prefix.shape
    K, M = q_branches.size(1), q_branches.size(3)
    resolved = _resolve_shared_prefix_backend(
        backend, prefix_len=C, num_branches=K, branch_len=M, is_cuda=q_prefix.is_cuda
    )
    if resolved == "packed" and B > 0 and C > 0 and K > 0 and M > 0:
        KM = K * M
        q_all = torch.cat([q_prefix, q_branches.transpose(1, 2).reshape(B, H, KM, Dh)], dim=2)
        k_all = torch.cat([k_prefix, k_branches.transpose(1, 2).reshape(B, H, KM, Dh)], dim=2)
        v_all = torch.cat([v_prefix, v_branches.transpose(1, 2).reshape(B, H, KM, Dh)], dim=2)
        mask = _packed_prefix_branch_mask(
            C,
            K,
            M,
            causal_prefix=causal_prefix,
            causal_branches=causal_branches,
            device=q_prefix.device,
        )
        out_all = F.scaled_dot_product_attention(q_all, k_all, v_all, attn_mask=mask)
        out_prefix = out_all[:, :, :C]
        out_branches = out_all[:, :, C:].reshape(B, H, K, M, Dh).transpose(1, 2)
        return out_prefix, out_branches

    if B == 0 or C == 0:
        out_prefix = torch.empty_like(q_prefix)
    else:
        out_prefix = F.scaled_dot_product_attention(
            q_prefix, k_prefix, v_prefix, is_causal=causal_prefix
        )

    out_branches = _dispatch_branch_prefix_attention(
        q_branches,
        k_prefix,
        v_prefix,
        k_branches,
        v_branches,
        causal_branches=causal_branches,
        backend=resolved,
    )
    return out_prefix, out_branches


def shared_prefix_sdpa(
    q_prefix: torch.Tensor,
    k_prefix: torch.Tensor,
    v_prefix: torch.Tensor,
    q_branches: torch.Tensor,
    k_branches: torch.Tensor,
    v_branches: torch.Tensor,
    *,
    causal_prefix: bool = False,
    causal_branches: bool = False,
    backend: str = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact shared-prefix attention for one prefix and `K` independent branches.

    Supports three concrete backends (selected automatically when `backend="auto"`):
    - `"packed"`: single fused SDPA over `[prefix, branch_0, ..., branch_{K-1}]` with
      `visibility_attention_mask` (zero `K`-way KV expansion; fastest for `C + KM <= 768`).
    - `"sdpa"`: two-phase `O(C^2 + K(CM + M^2))` pure-PyTorch SDPA avoiding `K(K - 1)M^2`
      cross-branch tiles when `C + KM` is large.
    - `"triton"`: two-phase attention using the optional zero-expansion Triton CUDA kernel
      (falls back to `"sdpa"` when Triton/CUDA is unavailable or `Dh` is outside `(16, 32, 64, 128)`).

    Args:
        q_prefix: `(B, H, C, Dh)` shared prefix queries.
        k_prefix: `(B, H, C, Dh)` shared prefix keys.
        v_prefix: `(B, H, C, Dh)` shared prefix values.
        q_branches: `(B, K, H, M, Dh)` branch queries.
        k_branches: `(B, K, H, M, Dh)` branch keys.
        v_branches: `(B, K, H, M, Dh)` branch values.
        causal_prefix: Apply causal masking within prefix self-attention.
        causal_branches: Apply causal masking within each branch (prefix remains fully visible).
        backend: `"auto"`, `"packed"`, `"sdpa"`, or `"triton"`.

    Returns:
        Tuple `(out_prefix, out_branches)` with shapes `(B, H, C, Dh)` and `(B, K, H, M, Dh)`.
    """
    if backend not in VALID_ATTENTION_BACKENDS:
        raise ValueError(
            f"Unknown backend={backend!r}; expected one of {VALID_ATTENTION_BACKENDS}."
        )
    if q_prefix.ndim != 4 or k_prefix.ndim != 4 or v_prefix.ndim != 4:
        raise ValueError(
            f"Expected 4D (B, H, C, Dh) prefix Q/K/V, got q={tuple(q_prefix.shape)}, "
            f"k={tuple(k_prefix.shape)}, v={tuple(v_prefix.shape)}."
        )
    if q_prefix.shape != k_prefix.shape or q_prefix.shape != v_prefix.shape:
        raise ValueError(
            f"Prefix Q/K/V shapes must match, got q={tuple(q_prefix.shape)}, "
            f"k={tuple(k_prefix.shape)}, v={tuple(v_prefix.shape)}."
        )
    if q_branches.ndim != 5 or k_branches.ndim != 5 or v_branches.ndim != 5:
        raise ValueError(
            f"Expected 5D (B, K, H, M, Dh) branch Q/K/V, got q={tuple(q_branches.shape)}, "
            f"k={tuple(k_branches.shape)}, v={tuple(v_branches.shape)}."
        )
    if q_branches.shape != k_branches.shape or q_branches.shape != v_branches.shape:
        raise ValueError(
            f"Branch Q/K/V shapes must match, got q={tuple(q_branches.shape)}, "
            f"k={tuple(k_branches.shape)}, v={tuple(v_branches.shape)}."
        )
    B, H, _, Dh = q_prefix.shape
    if (q_branches.size(0), q_branches.size(2), q_branches.size(4)) != (B, H, Dh):
        raise ValueError(
            f"Prefix (B, H, Dh)={(B, H, Dh)} must match branch "
            f"(B, H, Dh)={(q_branches.size(0), q_branches.size(2), q_branches.size(4))}."
        )
    all_tensors = (q_prefix, k_prefix, v_prefix, q_branches, k_branches, v_branches)
    if any(t.device != q_prefix.device for t in all_tensors[1:]):
        raise ValueError(
            f"All Q/K/V tensors must share one device, got {[str(t.device) for t in all_tensors]}."
        )
    if any(t.dtype != q_prefix.dtype for t in all_tensors[1:]):
        raise ValueError(
            f"All Q/K/V tensors must share one dtype, got {[t.dtype for t in all_tensors]}."
        )

    return _shared_prefix_sdpa_unchecked(
        q_prefix,
        k_prefix,
        v_prefix,
        q_branches,
        k_branches,
        v_branches,
        causal_prefix=causal_prefix,
        causal_branches=causal_branches,
        backend=backend,
    )


def _extract_block_parts(
    block: nn.Module,
) -> tuple[nn.Module, nn.Module, nn.Module, int, nn.Module, nn.Module, float] | None:
    """Return `(norm1, qkv, proj, heads, norm2, mlp, drop)` for a standard pre-norm block."""
    if isinstance(block, TransformerBlock):
        return (
            block.norm1,
            block.qkv,
            block.proj,
            block.heads,
            block.norm2,
            block.mlp,
            float(block.drop),
        )

    norm1 = getattr(block, "norm1", None)
    norm2 = getattr(block, "norm2", None)
    mlp = getattr(block, "mlp", None)
    if norm1 is None or norm2 is None or mlp is None:
        return None

    qkv = getattr(block, "qkv", None)
    proj = getattr(block, "proj", None)
    heads = getattr(block, "heads", None)
    drop = getattr(block, "drop", 0.0)
    if qkv is None or proj is None or heads is None:
        attn = getattr(block, "attn", None)
        if attn is None:
            return None
        qkv = getattr(attn, "qkv", None)
        proj = getattr(attn, "proj", None)
        heads = getattr(attn, "heads", getattr(attn, "num_heads", None))
        drop = getattr(attn, "drop", getattr(attn, "attn_drop_p", 0.0))
    if qkv is None or proj is None or heads is None:
        return None
    return norm1, qkv, proj, int(heads), norm2, mlp, float(drop)


def _run_final_block_suffix(block: nn.Module, x: torch.Tensor, prefix_len: int) -> torch.Tensor:
    """Run the final Transformer block on `(B_eff, C + S, D)` and return only the `(B_eff, S, D)` suffix.

    Skips dead prefix queries, `proj`, `norm2`, and `mlp` when `block` exposes standard pre-norm
    submodules and attention dropout is inactive.
    """
    parts = _extract_block_parts(block)
    if parts is not None:
        norm1, qkv, proj, heads, norm2, mlp, drop = parts
        if not (block.training and drop > 0.0):
            B_eff, seq_len, D = x.shape
            if D % heads != 0:
                raise ValueError(f"Embedding dim {D} must be divisible by heads {heads}.")
            dh = D // heads
            h = norm1(x)
            qkv_all = qkv(h).reshape(B_eff, seq_len, 3, heads, dh).permute(2, 0, 3, 1, 4)
            q, k, v = qkv_all.unbind(0)
            attn_suffix = F.scaled_dot_product_attention(q[:, :, prefix_len:], k, v)
            suffix_len = seq_len - prefix_len
            out = x[:, prefix_len:] + proj(
                attn_suffix.transpose(1, 2).reshape(B_eff, suffix_len, D)
            )
            return out + mlp(norm2(out))
    if isinstance(block, TransformerBlock):
        return block(x, output_start=prefix_len)
    return block(x)[:, prefix_len:]


def execute_branch_transformer(
    blocks: Sequence[nn.Module],
    prefix: torch.Tensor,
    branches: torch.Tensor,
    *,
    visibility: str = "isolated",
    context_reads_target: bool | None = None,
    skip_final_prefix_mlp: bool = True,
    backend: str = "auto",
    plan: ExecutionPlan | None = None,
    norm: nn.Module | None = None,
    out_proj: nn.Module | None = None,
) -> torch.Tensor:
    """Run Transformer `blocks` over a shared `prefix` `(B, C, D)` and `K` `branches` `(B, K, M, D)`.

    Execution strategy is derived solely from task semantics (`visibility`, `context_reads_target`,
    or an `ExecutionPlan`):
    - `not context_reads_target` and `visibility in ("isolated", "causal")`: **shared-prefix**
      execution computes prefix QKV, self-attention, projection, and MLP once per layer using
      `"packed"` (single fused `(B, C + KM, D)` SDPA with `visibility_attention_mask` and zero
      `K`-way KV expansion), `"sdpa"` (two-phase `O(C^2 + K(CM + M^2))` SDPA), or `"triton"`
      (zero-copy SRAM streaming forward). `backend="auto"` selects `"packed"` when `C > 0`,
      `K > 1`, and `C + K * M <= 768`, `"triton"` under `no_grad` on CUDA with Triton when
      `C + K * M > 768`, and `"sdpa"` otherwise. On the final layer, skips dead prefix queries,
      `proj`, and `norm2`/`mlp` when `skip_final_prefix_mlp=True`.
    - `context_reads_target` and `visibility == "isolated"`: **folded-batch** execution folds `K`
      into `(B * K, C + M, D)` using a broadcast view before `cat`, skipping the `K * C` dead
      prefix tokens on the final block when `skip_final_prefix_mlp=True`.
    - `visibility == "full"`: **joint** execution packs `[prefix, branches.flatten(1, 2)]` to
      `(B, C + K * M, D)` and slices branch outputs `(B, K, M, D)`.

    Args:
        blocks: Sequence of Transformer blocks (`TransformerBlock` or duck-typed pre-norm blocks
            exposing `norm1, qkv, proj, heads, norm2, mlp` directly or via `attn`).
        prefix: `(B, C, D)` shared context / prefix tokens.
        branches: `(B, K, M, D)` target / branch tokens.
        visibility: `"isolated"`, `"causal"`, or `"full"` (ignored when `plan` is provided).
        context_reads_target: Whether prefix tokens attend to target tokens. Defaults to
            `visibility == "full"` when `None` (ignored when `plan` is provided).
        skip_final_prefix_mlp: Skip dead final-layer prefix work since only branch outputs are
            returned (ignored when `plan` is provided).
        backend: Attention backend for shared-prefix path: `"auto"`, `"packed"`, `"sdpa"`, or
            `"triton"`.
        plan: Optional `ExecutionPlan` whose fields (`visibility`, `context_reads_target`,
            `can_skip_final_prefix_mlp`, `causal_prefix`, `causal_branches`) drive execution.
        norm: Optional output normalization applied to `(B, K, M, D)` branch outputs.
        out_proj: Optional output projection applied after `norm`.

    Returns:
        `(B, K, M, D_out)` branch representations.
    """
    if backend not in VALID_ATTENTION_BACKENDS:
        raise ValueError(
            f"Unknown backend={backend!r}; expected one of {VALID_ATTENTION_BACKENDS}."
        )
    if prefix.ndim != 3:
        raise ValueError(f"prefix must be 3D (B, C, D), got shape {tuple(prefix.shape)}.")
    if branches.ndim != 4:
        raise ValueError(f"branches must be 4D (B, K, M, D), got shape {tuple(branches.shape)}.")
    B, C, D = prefix.shape
    B_b, K, M, D_b = branches.shape
    if B != B_b or D != D_b:
        raise ValueError(
            f"prefix shape {tuple(prefix.shape)} and branches shape {tuple(branches.shape)} "
            "must agree on batch size B and feature dim D."
        )
    if prefix.device != branches.device or prefix.dtype != branches.dtype:
        raise ValueError(
            f"prefix ({prefix.device}, {prefix.dtype}) and branches "
            f"({branches.device}, {branches.dtype}) must share device and dtype."
        )

    if plan is not None:
        vis = plan.visibility
        ctx_reads_tgt = bool(plan.context_reads_target)
        skip_final = bool(plan.can_skip_final_prefix_mlp)
        causal_prefix = bool(plan.causal_prefix)
        causal_branches = bool(plan.causal_branches)
    else:
        vis = visibility
        if vis not in VALID_VISIBILITIES:
            raise ValueError(f"Unknown visibility={vis!r}; expected one of {VALID_VISIBILITIES}.")
        ctx_reads_tgt = (vis == "full") if context_reads_target is None else bool(context_reads_target)
        if vis == "full" and not ctx_reads_tgt:
            raise ValueError("visibility='full' requires context_reads_target=True.")
        if vis == "causal" and ctx_reads_tgt:
            raise ValueError("visibility='causal' is incompatible with context_reads_target=True.")
        skip_final = bool(skip_final_prefix_mlp)
        causal_prefix = vis == "causal"
        causal_branches = vis == "causal"

    num_blocks = len(blocks)
    if num_blocks == 0 or B == 0 or K == 0 or M == 0:
        out = branches
    elif not ctx_reads_tgt and vis in ("isolated", "causal"):
        KM = K * M
        L = C + KM
        resolved_backend = _resolve_shared_prefix_backend(
            backend, prefix_len=C, num_branches=K, branch_len=M, is_cuda=prefix.is_cuda
        )
        packed_mask = (
            _packed_prefix_branch_mask(
                C,
                K,
                M,
                causal_prefix=causal_prefix,
                causal_branches=causal_branches,
                device=prefix.device,
            )
            if resolved_backend == "packed"
            else None
        )
        x = (
            torch.cat([prefix, branches.reshape(B, KM, D)], dim=1)
            if C > 0
            else branches.reshape(B, KM, D)
        )
        for layer_idx, block in enumerate(blocks):
            parts = _extract_block_parts(block)
            if parts is None:
                raise TypeError(
                    f"Shared-prefix execution requires pre-norm blocks exposing "
                    f"(norm1, qkv, proj, heads, norm2, mlp), got {type(block).__name__}."
                )
            norm1, qkv, proj, heads, norm2, mlp, drop = parts
            if block.training and drop > 0.0:
                raise ValueError(
                    "Shared-prefix execution does not support non-zero attention dropout in "
                    f"training mode (block {layer_idx} has drop={drop})."
                )
            if D % heads != 0:
                raise ValueError(f"Embedding dim {D} must be divisible by heads {heads}.")
            dh = D // heads
            is_last = layer_idx == num_blocks - 1
            skip_prefix_tail = is_last and skip_final

            # Fused single norm1 + qkv GEMM over (B, C + K*M, D) keeps full GEMM utilization.
            qkv_all = qkv(norm1(x)).reshape(B, L, 3, heads, dh).permute(2, 0, 3, 1, 4)
            q_all, k_all, v_all = qkv_all.unbind(0)  # each (B, H, C + KM, Dh)

            if packed_mask is not None:
                if skip_prefix_tail and C > 0:
                    attn_b = F.scaled_dot_product_attention(
                        q_all[:, :, C:], k_all, v_all, attn_mask=packed_mask[C:]
                    )
                    x_b = x[:, C:] + proj(attn_b.transpose(1, 2).reshape(B, KM, D))
                    x = x_b + mlp(norm2(x_b))
                else:
                    attn_all = F.scaled_dot_product_attention(
                        q_all, k_all, v_all, attn_mask=packed_mask
                    )
                    x = x + proj(attn_all.transpose(1, 2).reshape(B, L, D))
                    x = x + mlp(norm2(x))
                continue

            q_p, k_p, v_p = q_all[:, :, :C], k_all[:, :, :C], v_all[:, :, :C]  # (B, H, C, Dh)
            q_b = q_all[:, :, C:].reshape(B, heads, K, M, dh).transpose(1, 2)  # (B, K, H, M, Dh)
            k_b = k_all[:, :, C:].reshape(B, heads, K, M, dh).transpose(1, 2)
            v_b = v_all[:, :, C:].reshape(B, heads, K, M, dh).transpose(1, 2)

            if skip_prefix_tail:
                attn_b = _dispatch_branch_prefix_attention(
                    q_b,
                    k_p,
                    v_p,
                    k_b,
                    v_b,
                    causal_branches=causal_branches,
                    backend=resolved_backend,
                )
                x_b = x[:, C:] + proj(attn_b.transpose(2, 3).reshape(B, KM, D))
                x = x_b + mlp(norm2(x_b))
            else:
                attn_p, attn_b = _shared_prefix_sdpa_unchecked(
                    q_p,
                    k_p,
                    v_p,
                    q_b,
                    k_b,
                    v_b,
                    causal_prefix=causal_prefix,
                    causal_branches=causal_branches,
                    backend=resolved_backend,
                )
                attn_b_flat = attn_b.transpose(2, 3).reshape(B, KM, D)
                if C > 0:
                    attn_all = torch.cat(
                        [attn_p.transpose(1, 2).reshape(B, C, D), attn_b_flat], dim=1
                    )
                else:
                    attn_all = attn_b_flat
                x = x + proj(attn_all)
                x = x + mlp(norm2(x))
        out = (x if (skip_final and C > 0) else x[:, C:]).reshape(B, K, M, D)
    else:
        if ctx_reads_tgt and vis == "isolated":
            # Folded-batch: (B * K, C + M, D) using a broadcast view before cat.
            if C > 0:
                p_rep = prefix.unsqueeze(1).expand(-1, K, -1, -1)  # (B, K, C, D)
                x = torch.cat([p_rep, branches], dim=2).reshape(B * K, C + M, D)
            else:
                x = branches.reshape(B * K, M, D)
        else:
            # Joint (`vis == "full"`): (B, C + K * M, D).
            flat_b = branches.reshape(B, K * M, D)
            x = torch.cat([prefix, flat_b], dim=1) if C > 0 else flat_b

        sliced = False
        for layer_idx, block in enumerate(blocks):
            if skip_final and C > 0 and layer_idx == num_blocks - 1:
                x = _run_final_block_suffix(block, x, C)
                sliced = True
            else:
                x = block(x)
        if not sliced and C > 0:
            x = x[:, C:]
        out = x.reshape(B, K, M, D)

    if norm is not None:
        out = norm(out)
    if out_proj is not None:
        out = out_proj(out)
    return out


def gather_tokens(tokens: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather token slices from `(B, N, D)` using integer `indices` of shape `(B, *S)`.

    Args:
        tokens: `(B, N, D)` sequence tensor.
        indices: Integer index tensor of shape `(B, M)` or `(B, K, M)` (any `ndim >= 2`).

    Returns:
        Gathered tokens of shape `(B, *S, D)`.
    """
    if tokens.ndim != 3:
        raise ValueError(f"tokens must be 3D (B, N, D), got shape {tuple(tokens.shape)}.")
    if indices.ndim < 2:
        raise ValueError(f"indices must have at least 2 dims (B, ...), got shape {tuple(indices.shape)}.")
    if indices.is_floating_point() or indices.is_complex() or indices.dtype == torch.bool:
        raise TypeError(f"indices must be an integer tensor, got dtype={indices.dtype}.")
    B, _, D = tokens.shape
    if indices.size(0) != B:
        raise ValueError(
            f"indices batch size ({indices.size(0)}) must match tokens batch size ({B})."
        )
    flat_idx = indices.reshape(B, -1).unsqueeze(-1).expand(-1, -1, D)
    gathered = torch.gather(tokens, dim=1, index=flat_idx)
    return gathered.reshape(B, *indices.shape[1:], D)


def resolve_target(target: torch.Tensor, *, stop_gradient: bool) -> torch.Tensor:
    """Apply a relation's `stop_gradient_target` rule at the point of loss construction."""
    return target.detach() if stop_gradient else target


def encode_once_and_gather(
    node_encoders: Mapping[str, Callable[[Any], torch.Tensor]],
    node_inputs: Mapping[str, Any],
    relations: PredictionGraph | Sequence[PredictionRelation],
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Encode each referenced node once and materialize `(source, target)` tensors per relation.

    Nodes that appear exclusively as stop-gradient targets are encoded under `torch.no_grad()`.
    Nodes referenced as a source (or as a differentiable target) are encoded once with autograd
    enabled, and per-relation `stop_gradient_target` is applied via `resolve_target`.

    Args:
        node_encoders: Mapping from node name to callable encoding `node_inputs[node]`.
        node_inputs: Mapping from node name to raw node input passed to `node_encoders[node]`.
        relations: `PredictionGraph` or non-empty sequence of `PredictionRelation`s.

    Returns:
        Ordered dict mapping `rel.name -> (source_tensor, target_tensor)`.
    """
    rel_list = relations.relations if isinstance(relations, PredictionGraph) else tuple(relations)
    if not rel_list:
        raise ValueError("encode_once_and_gather requires at least one PredictionRelation.")

    needs_grad_nodes: set[str] = set()
    ordered_nodes: dict[str, None] = {}
    for rel in rel_list:
        ordered_nodes.setdefault(rel.source, None)
        ordered_nodes.setdefault(rel.target, None)
        needs_grad_nodes.add(rel.source)
        if not rel.stop_gradient_target:
            needs_grad_nodes.add(rel.target)

    encoded: dict[str, torch.Tensor] = {}
    for node in ordered_nodes:
        if node not in node_encoders:
            raise KeyError(f"Missing encoder for node {node!r}; available: {sorted(node_encoders)}.")
        if node not in node_inputs:
            raise KeyError(f"Missing input for node {node!r}; available: {sorted(node_inputs)}.")
        if node in needs_grad_nodes:
            encoded[node] = node_encoders[node](node_inputs[node])
        else:
            with torch.no_grad():
                encoded[node] = node_encoders[node](node_inputs[node])

    outputs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for rel in rel_list:
        if rel.name in outputs:
            raise ValueError(f"Duplicate relation name {rel.name!r} in encode_once_and_gather.")
        src = encoded[rel.source]
        if rel.source_indices is not None:
            src = gather_tokens(src, rel.source_indices)
        tgt = encoded[rel.target]
        if rel.target_indices is not None:
            tgt = gather_tokens(tgt, rel.target_indices)
        tgt = resolve_target(tgt, stop_gradient=rel.stop_gradient_target)
        outputs[rel.name] = (src, tgt)
    return outputs


def reduce_stat_axes(
    x: torch.Tensor,
    stat_axes: Sequence[int],
    fn: Callable[[torch.Tensor], T],
) -> T:
    """Group non-statistical axes independently and apply `fn` on `(M, G, D)`.

    Permutes and reshapes `x` of shape `(*leading, D)` so axes in `stat_axes` form the sample axis
    `M` (dim 0) and all remaining non-feature axes form independent groups `G` (dim 1), keeping
    the feature dimension `D` last (dim 2). This matches the 3D `(M, G, D)` input convention of
    CleanJepa regularizers (`SIGReg`, `RDMReg`, `VICReg`, `VISReg`, `SVReg`), preventing forbidden
    axes (such as views, spatial positions, or future timesteps) from leaking into batch statistics.

    Args:
        x: Tensor of shape `(*leading, D)` with `ndim >= 2`.
        stat_axes: Non-empty sequence of unique non-feature axis indices that share statistics.
        fn: Callable receiving the reshaped `(M, G, D)` tensor.

    Returns:
        Result of `fn(grouped)`.
    """
    if x.ndim < 2:
        raise ValueError(f"x must have at least 2 dims (..., D), got shape {tuple(x.shape)}.")
    if not stat_axes:
        raise ValueError("stat_axes must be a non-empty sequence of axis indices.")

    feature_axis = x.ndim - 1
    normalized: list[int] = []
    seen: set[int] = set()
    for raw_axis in stat_axes:
        if isinstance(raw_axis, bool) or not isinstance(raw_axis, int):
            raise TypeError(f"stat_axes entries must be ints, got {type(raw_axis).__name__}.")
        axis = raw_axis + x.ndim if raw_axis < 0 else raw_axis
        if not 0 <= axis < feature_axis:
            raise ValueError(
                f"stat_axes entry {raw_axis} resolves to {axis}, outside valid non-feature range "
                f"[0, {feature_axis}) for shape {tuple(x.shape)}."
            )
        if axis in seen:
            raise ValueError(f"Duplicate axis {axis} in stat_axes={tuple(stat_axes)}.")
        seen.add(axis)
        normalized.append(axis)

    group_axes = [ax for ax in range(feature_axis) if ax not in seen]
    perm = (*normalized, *group_axes, feature_axis)
    sample_size = math.prod(x.shape[ax] for ax in normalized)
    group_size = math.prod(x.shape[ax] for ax in group_axes)
    feat_dim = x.shape[feature_axis]

    grouped = x.permute(perm).reshape(sample_size, group_size, feat_dim)  # (M, G, D)
    return fn(grouped)
