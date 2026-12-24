"""Core JEPA execution primitives (CleanJepa 2.0, Layer 2 & Layer 3 dispatch).

Provides composable, pure-PyTorch tensor primitives driven directly by prediction semantics
(`visibility`, `context_reads_target`, `stop_gradient_target`, `stat_axes`, or an `ExecutionPlan`)
without imposing a trainer, custom tensor hierarchy, or architecture-specific branching:

- `shared_prefix_sdpa`: exact shared-prefix attention over one prefix and `K` isolated or causal
  branches, dispatching between single-pass `"packed"` SDPA (zero `K`-way KV expansion for
  moderate `C + KM`), two-phase `O(C^2 + K(CM + M^2))` `"sdpa"`, and the optional zero-expansion
  `"triton"` CUDA kernel in `cleanjepa.systems.prefix_attn_kernel`.
- `execute_branch_transformer` and `execute_ragged_branch_transformer`: run standard Transformer
  blocks over `(prefix, branches)` (equal-length or variable-length without padding) using
  shared-prefix execution, length-bucketed folded-batch execution, or joint execution according to
  visibility and `context_reads_target`, skipping dead final-layer prefix computation.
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

from cleanjepa.cost import select_shared_prefix_backend
from cleanjepa.models.vit import TransformerBlock
from cleanjepa.relations import (
    VALID_VISIBILITIES,
    ExecutionPlan,
    PredictionGraph,
    PredictionRelation,
    _plan_branch_shape,
    analyze_reuse,
    visibility_attention_mask,
)
from cleanjepa.systems._prefix_sdpa import _branch_prefix_attention_pytorch
from cleanjepa.systems.scaling import _is_checkpointed_class_forward

T = TypeVar("T")

VALID_ATTENTION_BACKENDS: tuple[str, ...] = ("auto", "packed", "sdpa", "triton")


def _resolve_shared_prefix_backend(
    backend: str,
    *,
    batch_size: int,
    prefix_len: int,
    num_branches: int,
    branch_len: int,
    dim: int,
    num_heads: int,
    is_cuda: bool,
    causal: bool = False,
    bytes_per_elem: int = 2,
) -> str:
    """Resolve `"auto"` via `select_shared_prefix_backend` from shape, device, and autograd state."""
    if backend != "auto":
        return backend
    has_triton = False
    has_triton_backward = False
    if is_cuda and prefix_len > 0 and num_branches > 1:
        from cleanjepa.systems.prefix_attn_kernel import HAS_TRITON, HAS_TRITON_BACKWARD

        has_triton = HAS_TRITON
        has_triton_backward = HAS_TRITON_BACKWARD
    return select_shared_prefix_backend(
        batch_size=batch_size,
        prefix_len=prefix_len,
        branch_len=branch_len,
        num_branches=num_branches,
        dim=dim,
        num_heads=num_heads,
        is_cuda=is_cuda,
        has_triton=has_triton,
        grad_enabled=torch.is_grad_enabled(),
        causal=causal,
        bytes_per_elem=bytes_per_elem,
        has_triton_backward=has_triton_backward,
    ).backend


def _packed_prefix_branch_mask(
    prefix_len: int, num_branches: int, branch_len: int, *,
    causal_prefix: bool, causal_branches: bool, device: torch.device,
) -> torch.Tensor:
    """Build `(C + KM, C + KM)` boolean attention mask via `visibility_attention_mask`."""
    mask = visibility_attention_mask(
        prefix_len, [branch_len] * num_branches,
        visibility="causal" if causal_branches else "isolated", device=device,
    )
    if causal_prefix != causal_branches and prefix_len > 0:
        if causal_prefix:
            mask[:prefix_len, :prefix_len].tril_()
        else:
            mask[:prefix_len, :prefix_len] = True
    return mask


def _dispatch_branch_prefix_attention(
    q_b: torch.Tensor, k_p: torch.Tensor, v_p: torch.Tensor,
    k_b: torch.Tensor, v_b: torch.Tensor, *, causal_branches: bool, backend: str,
) -> torch.Tensor:
    """Dispatch validated branch-over-prefix attention to `"packed"`, `"sdpa"`, or `"triton"`."""
    B, K, H, M, Dh = q_b.shape
    C = k_p.size(2)
    if B == 0 or K == 0 or M == 0:
        return torch.empty_like(q_b)

    resolved = _resolve_shared_prefix_backend(
        backend,
        batch_size=B,
        prefix_len=C,
        num_branches=K,
        branch_len=M,
        dim=H * Dh,
        num_heads=H,
        is_cuda=q_b.is_cuda,
        causal=causal_branches,
        bytes_per_elem=q_b.element_size(),
    )
    if resolved == "packed" and C > 0:
        KM = K * M
        q_flat = q_b.transpose(1, 2).reshape(B, H, KM, Dh)
        k_all = torch.cat([k_p, k_b.transpose(1, 2).reshape(B, H, KM, Dh)], dim=2)
        v_all = torch.cat([v_p, v_b.transpose(1, 2).reshape(B, H, KM, Dh)], dim=2)
        mask = _packed_prefix_branch_mask(
            C, K, M, causal_prefix=causal_branches,
            causal_branches=causal_branches, device=q_b.device,
        )[C:]
        out = F.scaled_dot_product_attention(q_flat, k_all, v_all, attn_mask=mask)
        return out.reshape(B, H, K, M, Dh).transpose(1, 2)
    if resolved == "triton" and q_b.is_cuda and C > 0:
        from cleanjepa.systems.prefix_attn_kernel import _fused_branch_prefix_attention_unchecked

        return _fused_branch_prefix_attention_unchecked(
            q_b, k_p, v_p, k_b, v_b, causal_branches=causal_branches, use_triton=True
        )
    return _branch_prefix_attention_pytorch(
        q_b, k_p, v_p, k_b, v_b, causal_branches=causal_branches
    )


def _shared_prefix_sdpa_unchecked(
    q_prefix: torch.Tensor, k_prefix: torch.Tensor, v_prefix: torch.Tensor,
    q_branches: torch.Tensor, k_branches: torch.Tensor, v_branches: torch.Tensor,
    *, causal_prefix: bool, causal_branches: bool, backend: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Internal dispatch for validated `(prefix, branches)` shared-prefix attention."""
    B, H, C, Dh = q_prefix.shape
    K, M = q_branches.size(1), q_branches.size(3)
    resolved = _resolve_shared_prefix_backend(
        backend,
        batch_size=B,
        prefix_len=C,
        num_branches=K,
        branch_len=M,
        dim=H * Dh,
        num_heads=H,
        is_cuda=q_prefix.is_cuda,
        causal=causal_branches,
        bytes_per_elem=q_prefix.element_size(),
    )
    if resolved == "packed" and B > 0 and C > 0 and K > 0 and M > 0:
        KM = K * M
        q_all = torch.cat([q_prefix, q_branches.transpose(1, 2).reshape(B, H, KM, Dh)], dim=2)
        k_all = torch.cat([k_prefix, k_branches.transpose(1, 2).reshape(B, H, KM, Dh)], dim=2)
        v_all = torch.cat([v_prefix, v_branches.transpose(1, 2).reshape(B, H, KM, Dh)], dim=2)
        mask = _packed_prefix_branch_mask(
            C, K, M, causal_prefix=causal_prefix,
            causal_branches=causal_branches, device=q_prefix.device,
        )
        out_all = F.scaled_dot_product_attention(q_all, k_all, v_all, attn_mask=mask)
        return out_all[:, :, :C], out_all[:, :, C:].reshape(B, H, K, M, Dh).transpose(1, 2)

    out_prefix = (
        torch.empty_like(q_prefix)
        if (B == 0 or C == 0)
        else F.scaled_dot_product_attention(q_prefix, k_prefix, v_prefix, is_causal=causal_prefix)
    )
    out_branches = _dispatch_branch_prefix_attention(
        q_branches, k_prefix, v_prefix, k_branches, v_branches,
        causal_branches=causal_branches, backend=resolved,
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
    _validate_backend(backend)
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
        q_prefix, k_prefix, v_prefix, q_branches, k_branches, v_branches,
        causal_prefix=causal_prefix, causal_branches=causal_branches, backend=backend,
    )


def _validate_backend(backend: str) -> None:
    if backend not in VALID_ATTENTION_BACKENDS:
        raise ValueError(
            f"Unknown backend={backend!r}; expected one of {VALID_ATTENTION_BACKENDS}."
        )


def _is_native_block(
    block: nn.Module, expected_type: type[nn.Module], *, allow_checkpointed: bool = False
) -> bool:
    """Allow native checkpoint wrappers only on paths that still invoke the whole block."""
    return (
        type(block) is expected_type
        and (
            "forward" not in block.__dict__
            or (allow_checkpointed and _is_checkpointed_class_forward(block))
        )
        and not (block._forward_hooks or block._forward_pre_hooks)
        and not (block._backward_hooks or block._backward_pre_hooks)
    )


def _can_use_native_blocks(blocks: Sequence[nn.Module], *, allow_checkpointed: bool) -> bool:
    return all(
        _is_native_block(b, TransformerBlock, allow_checkpointed=allow_checkpointed)
        and not (b.training and b.drop)
        for b in blocks
    )


def _resolve_visibility_flags(
    visibility: str, context_reads_target: bool | None
) -> tuple[str, bool]:
    if visibility not in VALID_VISIBILITIES:
        raise ValueError(
            f"Unknown visibility={visibility!r}; expected one of {VALID_VISIBILITIES}."
        )
    ctx_reads_tgt = (
        (visibility == "full") if context_reads_target is None else bool(context_reads_target)
    )
    if visibility == "full" and not ctx_reads_tgt:
        raise ValueError("visibility='full' requires context_reads_target=True.")
    if visibility == "causal" and ctx_reads_tgt:
        raise ValueError("visibility='causal' is incompatible with context_reads_target=True.")
    return visibility, ctx_reads_tgt


def _apply_output_head(
    x: torch.Tensor, norm: nn.Module | None, out_proj: nn.Module | None
) -> torch.Tensor:
    if norm is not None:
        x = norm(x)
    if out_proj is not None:
        x = out_proj(x)
    return x


def _run_blocks_tail(
    blocks: Sequence[nn.Module], x: torch.Tensor, prefix_len: int, *, use_output_start: bool
) -> torch.Tensor:
    last = len(blocks) - 1
    for idx, block in enumerate(blocks):
        x = block(x, output_start=prefix_len) if (use_output_start and idx == last) else block(x)
    return x if use_output_start else x[:, prefix_len:]


def _run_eager_branches(
    blocks: Sequence[nn.Module],
    prefix: torch.Tensor,
    branch_list: Sequence[torch.Tensor],
    *,
    ctx_reads_tgt: bool,
    causal_prefix: bool,
    causal_branches: bool,
) -> list[torch.Tensor]:
    C = prefix.size(1)
    outs: list[torch.Tensor] = []
    for b in branch_list:
        m_k = b.size(1)
        if m_k == 0:
            outs.append(b)
            continue
        mask = (
            None
            if ctx_reads_tgt
            else _packed_prefix_branch_mask(
                C, 1, m_k, causal_prefix=causal_prefix,
                causal_branches=causal_branches, device=prefix.device,
            )
        )
        x = torch.cat([prefix, b], dim=1) if C > 0 else b
        for block in blocks:
            x = block(x) if mask is None else block(x, attn_mask=mask)
        outs.append(x[:, C:])
    return outs


def _run_packed_native_blocks(
    blocks: Sequence[nn.Module],
    x: torch.Tensor,
    prefix_len: int,
    mask: torch.Tensor,
    *,
    skip_final_prefix_mlp: bool,
) -> torch.Tensor:
    """Run native `TransformerBlock`s on packed `(B, C + M_tot, D)`, returning `(B, M_tot, D)`."""
    B, L, D = x.shape
    M_tot = L - prefix_len
    last = len(blocks) - 1
    for layer_idx, block in enumerate(blocks):
        heads = block.heads
        if D % heads != 0:
            raise ValueError(f"Embedding dim {D} must be divisible by heads {heads}.")
        dh = D // heads
        # Fused single norm1 + qkv GEMM over (B, C + M_tot, D) keeps full GEMM utilization.
        q_all, k_all, v_all = (
            block.qkv(block.norm1(x)).reshape(B, L, 3, heads, dh).permute(2, 0, 3, 1, 4).unbind(0)
        )
        if layer_idx == last and skip_final_prefix_mlp and prefix_len > 0:
            attn_b = F.scaled_dot_product_attention(
                q_all[:, :, prefix_len:], k_all, v_all, attn_mask=mask[prefix_len:]
            )
            x_b = x[:, prefix_len:] + block.proj(attn_b.transpose(1, 2).reshape(B, M_tot, D))
            x = x_b + block.mlp(block.norm2(x_b))
        else:
            attn_all = F.scaled_dot_product_attention(q_all, k_all, v_all, attn_mask=mask)
            x = x + block.proj(attn_all.transpose(1, 2).reshape(B, L, D))
            x = x + block.mlp(block.norm2(x))
    return x if (skip_final_prefix_mlp and prefix_len > 0) else x[:, prefix_len:]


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

    Dispatches purely from task semantics (`visibility`, `context_reads_target`, or `plan`):
    - `not context_reads_target` and `visibility in ("isolated", "causal")`: shared-prefix
      (`"packed"`, `"sdpa"`, or `"triton"`; `"auto"` picks `"packed"` when `C > 0, K > 1, C+KM<=768`,
      `"triton"` under `no_grad` on CUDA when larger, else `"sdpa"`). Skips dead final prefix work.
    - `context_reads_target` and `visibility == "isolated"`: folded-batch `(B * K, C + M, D)`.
    - `visibility == "full"`: joint `(B, C + K * M, D)` sliced back to `(B, K, M, D)`.

    Args:
        blocks: Transformer blocks (native `TransformerBlock` without hooks/active dropout uses
            optimized paths; checkpointing supports folded and joint paths).
        prefix: `(B, C, D)` shared context / prefix tokens.
        branches: `(B, K, M, D)` target / branch tokens.
        visibility: `"isolated"`, `"causal"`, or `"full"` (ignored when `plan` is provided).
        context_reads_target: Whether prefix attends to targets (ignored when `plan` is provided).
        skip_final_prefix_mlp: Skip dead final-layer prefix work (ignored when `plan` is provided).
        backend: Attention backend: `"auto"`, `"packed"`, `"sdpa"`, or `"triton"`.
        plan: Optional `ExecutionPlan` with one shared source and `source_indices` matching shapes.
        norm: Optional output normalization applied to `(B, K, M, D)`.
        out_proj: Optional output projection applied after `norm`.

    Returns:
        `(B, K, M, D_out)` branch representations.
    """
    _validate_backend(backend)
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
        num_seqs, branch_count = _plan_branch_shape(plan, B, C, M)
        if num_seqs != 1:
            raise ValueError(
                "execute_branch_transformer requires one shared source/source_indices per call; "
                "call it separately for each distinct source or 3D relation."
            )
        if branch_count != K:
            raise ValueError(
                f"branches K={K} does not match ExecutionPlan branch count {branch_count}."
            )
        vis, ctx_reads_tgt = plan.visibility, bool(plan.context_reads_target)
        skip_final = bool(plan.can_skip_final_prefix_mlp)
        causal_prefix, causal_branches = bool(plan.causal_prefix), bool(plan.causal_branches)
    else:
        vis, ctx_reads_tgt = _resolve_visibility_flags(visibility, context_reads_target)
        skip_final = bool(skip_final_prefix_mlp)
        causal_prefix = causal_branches = vis == "causal"

    num_blocks = len(blocks)
    if num_blocks == 0 or B == 0 or K == 0 or M == 0:
        out = branches
    elif not _can_use_native_blocks(blocks, allow_checkpointed=ctx_reads_tgt):
        if vis == "full":
            flat_b = branches.reshape(B, K * M, D)
            x = torch.cat([prefix, flat_b], dim=1) if C > 0 else flat_b
            out = _run_blocks_tail(blocks, x, C, use_output_start=False).reshape(B, K, M, -1)
        else:
            outs = _run_eager_branches(
                blocks, prefix, [branches[:, k] for k in range(K)],
                ctx_reads_tgt=ctx_reads_tgt, causal_prefix=causal_prefix,
                causal_branches=causal_branches,
            )
            out = torch.stack(outs, dim=1)
    elif not ctx_reads_tgt and vis in ("isolated", "causal"):
        KM = K * M
        L = C + KM
        first_heads = blocks[0].heads
        if D % first_heads != 0:
            raise ValueError(f"Embedding dim {D} must be divisible by heads {first_heads}.")
        resolved_backend = _resolve_shared_prefix_backend(
            backend,
            batch_size=B,
            prefix_len=C,
            num_branches=K,
            branch_len=M,
            dim=D,
            num_heads=first_heads,
            is_cuda=prefix.is_cuda,
            causal=causal_branches,
            bytes_per_elem=prefix.element_size(),
        )
        flat_b = branches.reshape(B, KM, D)
        x = torch.cat([prefix, flat_b], dim=1) if C > 0 else flat_b
        if resolved_backend == "packed":
            packed_mask = _packed_prefix_branch_mask(
                C, K, M, causal_prefix=causal_prefix,
                causal_branches=causal_branches, device=prefix.device,
            )
            out = _run_packed_native_blocks(
                blocks, x, C, packed_mask, skip_final_prefix_mlp=skip_final
            ).reshape(B, K, M, D)
        else:
            for layer_idx, block in enumerate(blocks):
                heads = block.heads
                if D % heads != 0:
                    raise ValueError(f"Embedding dim {D} must be divisible by heads {heads}.")
                dh = D // heads
                q_all, k_all, v_all = (
                    block.qkv(block.norm1(x))
                    .reshape(B, L, 3, heads, dh).permute(2, 0, 3, 1, 4).unbind(0)
                )
                q_p, k_p, v_p = q_all[:, :, :C], k_all[:, :, :C], v_all[:, :, :C]
                q_b = q_all[:, :, C:].reshape(B, heads, K, M, dh).transpose(1, 2)
                k_b = k_all[:, :, C:].reshape(B, heads, K, M, dh).transpose(1, 2)
                v_b = v_all[:, :, C:].reshape(B, heads, K, M, dh).transpose(1, 2)
                if layer_idx == num_blocks - 1 and skip_final:
                    attn_b = _dispatch_branch_prefix_attention(
                        q_b, k_p, v_p, k_b, v_b,
                        causal_branches=causal_branches, backend=resolved_backend,
                    )
                    x_b = x[:, C:] + block.proj(attn_b.transpose(2, 3).reshape(B, KM, D))
                    x = x_b + block.mlp(block.norm2(x_b))
                else:
                    attn_p, attn_b = _shared_prefix_sdpa_unchecked(
                        q_p, k_p, v_p, q_b, k_b, v_b, causal_prefix=causal_prefix,
                        causal_branches=causal_branches, backend=resolved_backend,
                    )
                    attn_b_flat = attn_b.transpose(2, 3).reshape(B, KM, D)
                    attn_all = (
                        torch.cat([attn_p.transpose(1, 2).reshape(B, C, D), attn_b_flat], dim=1)
                        if C > 0 else attn_b_flat
                    )
                    x = x + block.proj(attn_all)
                    x = x + block.mlp(block.norm2(x))
            out = (x if (skip_final and C > 0) else x[:, C:]).reshape(B, K, M, D)
    else:
        if ctx_reads_tgt and vis == "isolated":
            if C > 0:
                p_rep = prefix.unsqueeze(1).expand(-1, K, -1, -1)  # (B, K, C, D)
                x = torch.cat([p_rep, branches], dim=2).reshape(B * K, C + M, D)
            else:
                x = branches.reshape(B * K, M, D)
        else:
            flat_b = branches.reshape(B, K * M, D)
            x = torch.cat([prefix, flat_b], dim=1) if C > 0 else flat_b
        out = _run_blocks_tail(
            blocks, x, C, use_output_start=skip_final and C > 0
        ).reshape(B, K, M, D)

    return _apply_output_head(out, norm, out_proj)


def execute_ragged_branch_transformer(
    blocks: Sequence[nn.Module],
    prefix: torch.Tensor,
    branches: Sequence[torch.Tensor],
    *,
    visibility: str = "isolated",
    context_reads_target: bool | None = None,
    skip_final_prefix_mlp: bool = True,
    backend: str = "auto",
    norm: nn.Module | None = None,
    out_proj: nn.Module | None = None,
) -> list[torch.Tensor]:
    """Run Transformer `blocks` over `prefix` `(B, C, D)` and variable-length `branches` without padding.

    - Equal lengths: delegates directly to `execute_branch_transformer` and unbinds.
    - `visibility == "full"`: packs `[prefix, *branches]` into `(B, C + sum(M_k), D)` and splits.
    - `not context_reads_target` and `visibility in ("isolated", "causal")`: zero-padding packed
      single-pass execution with `visibility_attention_mask(C, lengths, visibility=vis)` on native
      `TransformerBlock`s (skipping final prefix queries/proj/MLP), with eager per-branch fallback.
    - `context_reads_target` and `visibility == "isolated"`: length-bucketed folded execution via
      `execute_branch_transformer`, restoring original order (eager fallback for non-native/dropout).

    Args:
        blocks: Sequence of Transformer blocks.
        prefix: `(B, C, D)` shared context / prefix tokens.
        branches: Non-empty sequence of `K` 3D tensors `(B, M_k, D)` sharing `(B, D, device, dtype)`.
        visibility: `"isolated"`, `"causal"`, or `"full"`.
        context_reads_target: Whether prefix attends to targets (defaults to `visibility == "full"`).
        skip_final_prefix_mlp: Skip dead final-layer prefix work since only branch outputs return.
        backend: Attention backend forwarded to `execute_branch_transformer`.
        norm: Optional output normalization applied to branch outputs.
        out_proj: Optional output projection applied after `norm`.

    Returns:
        List of `K` tensors with shapes `(B, M_k, D_out)`.
    """
    _validate_backend(backend)
    if prefix.ndim != 3:
        raise ValueError(f"prefix must be 3D (B, C, D), got shape {tuple(prefix.shape)}.")
    branch_list = list(branches)
    if not branch_list:
        raise ValueError("branches must be a non-empty sequence of 3D (B, M_k, D) tensors.")
    B, C, D = prefix.shape
    for idx, b in enumerate(branch_list):
        if not isinstance(b, torch.Tensor) or b.ndim != 3:
            got = tuple(b.shape) if isinstance(b, torch.Tensor) else type(b).__name__
            raise ValueError(f"branches[{idx}] must be a 3D (B, M_k, D) tensor, got {got}.")
        if b.size(0) != B or b.size(2) != D:
            raise ValueError(
                f"branches[{idx}] shape {tuple(b.shape)} must match prefix (B={B}, D={D})."
            )
        if b.device != prefix.device or b.dtype != prefix.dtype:
            raise ValueError(
                f"branches[{idx}] ({b.device}, {b.dtype}) must match prefix "
                f"({prefix.device}, {prefix.dtype})."
            )

    vis, ctx_reads_tgt = _resolve_visibility_flags(visibility, context_reads_target)
    lengths = [b.size(1) for b in branch_list]
    if len(set(lengths)) == 1:
        out = execute_branch_transformer(
            blocks, prefix, torch.stack(branch_list, dim=1), visibility=vis,
            context_reads_target=ctx_reads_tgt, skip_final_prefix_mlp=skip_final_prefix_mlp,
            backend=backend, norm=norm, out_proj=out_proj,
        )
        return list(out.unbind(dim=1))

    if len(blocks) == 0 or B == 0 or sum(lengths) == 0:
        return [_apply_output_head(b, norm, out_proj) for b in branch_list]

    if vis == "full":
        packed_b = torch.cat(branch_list, dim=1)  # (B, sum(M_k), D)
        x = torch.cat([prefix, packed_b], dim=1) if C > 0 else packed_b
        use_os = (
            skip_final_prefix_mlp and C > 0 and _can_use_native_blocks(blocks, allow_checkpointed=True)
        )
        out_flat = _run_blocks_tail(blocks, x, C, use_output_start=use_os)
        return list(_apply_output_head(out_flat, norm, out_proj).split(lengths, dim=1))

    if not ctx_reads_tgt and vis in ("isolated", "causal"):
        if _can_use_native_blocks(blocks, allow_checkpointed=False):
            packed_b = torch.cat(branch_list, dim=1)  # (B, sum(M_k), D)
            x = torch.cat([prefix, packed_b], dim=1) if C > 0 else packed_b
            mask = visibility_attention_mask(C, lengths, visibility=vis, device=prefix.device)
            out_flat = _run_packed_native_blocks(
                blocks, x, C, mask, skip_final_prefix_mlp=skip_final_prefix_mlp
            )
            return list(_apply_output_head(out_flat, norm, out_proj).split(lengths, dim=1))
        outs = _run_eager_branches(
            blocks, prefix, branch_list, ctx_reads_tgt=False,
            causal_prefix=vis == "causal", causal_branches=vis == "causal",
        )
        return [_apply_output_head(o, norm, out_proj) for o in outs]

    # ctx_reads_tgt and vis == "isolated": length-bucketed folded execution on native blocks.
    if not _can_use_native_blocks(blocks, allow_checkpointed=True):
        outs = _run_eager_branches(
            blocks, prefix, branch_list, ctx_reads_tgt=True,
            causal_prefix=False, causal_branches=False,
        )
        return [_apply_output_head(o, norm, out_proj) for o in outs]

    buckets: dict[int, list[int]] = {}
    for idx, m_k in enumerate(lengths):
        buckets.setdefault(m_k, []).append(idx)
    restored: list[torch.Tensor | None] = [None] * len(branch_list)
    for indices in buckets.values():
        stacked = torch.stack([branch_list[i] for i in indices], dim=1)
        bucket_out = execute_branch_transformer(
            blocks, prefix, stacked, visibility="isolated", context_reads_target=True,
            skip_final_prefix_mlp=skip_final_prefix_mlp, backend=backend,
            norm=norm, out_proj=out_proj,
        )
        for pos_idx, orig_idx in enumerate(indices):
            restored[orig_idx] = bucket_out[:, pos_idx]
    return [out for out in restored if out is not None]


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
    graph = (
        relations
        if isinstance(relations, PredictionGraph)
        else PredictionGraph(tuple(relations))
    )
    reuse = analyze_reuse(graph)

    encoded: dict[str, torch.Tensor] = {}
    for node in reuse.encode_order:
        if node not in node_encoders:
            raise KeyError(f"Missing encoder for node {node!r}; available: {sorted(node_encoders)}.")
        if node not in node_inputs:
            raise KeyError(f"Missing input for node {node!r}; available: {sorted(node_inputs)}.")
        if node in reuse.grad_nodes:
            encoded[node] = node_encoders[node](node_inputs[node])
        else:
            with torch.no_grad():
                encoded[node] = node_encoders[node](node_inputs[node])

    outputs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for rel in graph.relations:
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
