"""Training step stage tracing and analytical Transformer cost modeling (CleanJepa 2.0).

Helps answer "What limits throughput or batch size?" without hidden hooks or training wrappers:
- `StepProfiler`: lightweight context manager measuring per-stage wall/CUDA time and peak CUDA
  memory across explicit stages (`data`, `encode`, `predict`, `loss`, `backward`, `step`).
- `estimate_transformer_cost`: closed-form FLOPs and activation memory model for Transformer
  encoders and predictors as a function of batch size, sequence length, width, depth, and group
  count `K`.
- `estimate_branch_attention_cost` & `estimate_plan_cost`: relation-aware FLOPs and activation
  memory comparison across `"loop"`, `"folded_batch"`, `"packed_masked"`, and `"shared_prefix"`
  branch execution strategies.
- `BackendSelection` & `select_shared_prefix_backend`: analytical attention-pair and prefix KV
  expansion cost selector choosing between `"packed"`, `"sdpa"`, and `"triton"` backends.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from cleanjepa.accel import synchronize
from cleanjepa.relations import ExecutionPlan, _plan_branch_shape

VALID_COST_STRATEGIES: tuple[str, ...] = (
    "loop",
    "folded_batch",
    "packed_masked",
    "shared_prefix",
)

_PACKED_MAX_SEQ_LEN: int = 2592
_PACKED_MAX_OVERHEAD_RATIO: float = 4.0
_SDPA_MAX_KV_EXPANSION_BYTES: int = 512 * 1024 * 1024
TRITON_HEAD_DIMS: tuple[int, ...] = (16, 32, 64, 128)


def _shared_prefix_attn_pairs(
    prefix_len: float,
    branch_len: float,
    num_branches: float,
    *,
    causal: bool,
) -> float:
    """Compute exact two-phase shared-prefix attention query-key pairs."""
    if causal:
        return 0.5 * prefix_len * prefix_len + num_branches * (
            prefix_len * branch_len + 0.5 * branch_len * branch_len
        )
    return prefix_len * prefix_len + num_branches * (
        prefix_len * branch_len + branch_len * branch_len
    )


@dataclass(frozen=True)
class StageSummary:
    """Aggregated timing and memory statistics for one profiled training stage."""

    name: str
    calls: int
    total_ms: float
    mean_ms: float
    peak_mib: float | None
    samples_ms: tuple[float, ...]


class StepProfiler:
    """Explicit stage-level profiler for user PyTorch training loops.

    Uses CUDA events (`torch.cuda.Event`) when `device.type == "cuda"` and `time.perf_counter()`
    otherwise. Each `with profiler.stage(name):` call records one stage execution.
    """

    def __init__(self, device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)
        self._times_ms: dict[str, list[float]] = {}
        self._peaks_mib: dict[str, float] = {}

    def reset(self) -> None:
        """Clear all recorded stage measurements."""
        self._times_ms.clear()
        self._peaks_mib.clear()

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Measure elapsed time (and peak CUDA allocation when on CUDA) for `name`."""
        if not name:
            raise ValueError("stage name must be non-empty.")
        if self.device.type == "cuda":
            stream = torch.cuda.current_stream(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record(stream)
            try:
                yield
            finally:
                stop.record(stream)
                stop.synchronize()
                elapsed = float(start.elapsed_time(stop))
                peak = float(torch.cuda.max_memory_allocated(self.device)) / float(2**20)
                self._times_ms.setdefault(name, []).append(elapsed)
                self._peaks_mib[name] = max(self._peaks_mib.get(name, 0.0), peak)
        else:
            synchronize(self.device)
            t0 = time.perf_counter()
            try:
                yield
            finally:
                synchronize(self.device)
                elapsed = (time.perf_counter() - t0) * 1000.0
                self._times_ms.setdefault(name, []).append(elapsed)

    def summary(self) -> dict[str, StageSummary]:
        """Return per-stage aggregated timing and peak memory summaries in insertion order."""
        out: dict[str, StageSummary] = {}
        for name, values in self._times_ms.items():
            total = float(sum(values))
            out[name] = StageSummary(
                name=name,
                calls=len(values),
                total_ms=total,
                mean_ms=total / len(values),
                peak_mib=self._peaks_mib.get(name),
                samples_ms=tuple(values),
            )
        return out

    def limiting_stage(self) -> str:
        """Return the stage with the largest total elapsed time."""
        if not self._times_ms:
            raise ValueError("No stages have been recorded.")
        return max(self._times_ms, key=lambda k: sum(self._times_ms[k]))


@dataclass(frozen=True)
class TransformerCost:
    """Analytical forward (and forward+backward) FLOPs and activation footprint estimate."""

    forward_flops: float
    train_step_flops: float
    attn_flops_share: float
    activation_bytes: int


def estimate_transformer_cost(
    batch_size: int,
    seq_len: int,
    dim: int,
    depth: int,
    *,
    mlp_ratio: float = 4.0,
    num_groups: int = 1,
    bytes_per_elem: int = 2,
) -> TransformerCost:
    """Estimate Transformer FLOPs and activation memory for a given shape.

    Uses standard multiply-add counts (`2 * M * N * K` FLOPs per GEMM):
    - Attention projections (Q, K, V, Out): `8 * B_eff * L * D^2` FLOPs/layer.
    - Scaled dot-product attention (`Q K^T` + `P V`): `4 * B_eff * L^2 * D` FLOPs/layer.
    - Two-layer MLP (`D -> mlp_ratio * D -> D`): `4 * mlp_ratio * B_eff * L * D^2` FLOPs/layer.
    Backward pass is approximated as `2x` forward (`3x` total for forward + backward).

    Activation memory estimates saved tensors per layer for fused SDPA (no materialized `L x L`
    attention matrix): pre-norm inputs, QKV, attention output, and MLP hidden activations.

    Args:
        batch_size: Batch size `B >= 1`.
        seq_len: Token sequence length `L >= 1` per group.
        dim: Hidden dimension `D >= 1`.
        depth: Number of Transformer blocks `>= 1`.
        mlp_ratio: MLP expansion factor (default `4.0`).
        num_groups: Number of independent groups `K >= 1` folded into batch or looped (`B_eff = B * K`).
        bytes_per_elem: Bytes per activation element (`2` for BF16/FP16, `4` for FP32).

    Returns:
        `TransformerCost(forward_flops, train_step_flops, attn_flops_share, activation_bytes)`.
    """
    if min(batch_size, seq_len, dim, depth, num_groups, bytes_per_elem) < 1:
        raise ValueError("batch_size, seq_len, dim, depth, num_groups, and bytes_per_elem must be >= 1.")
    if mlp_ratio <= 0:
        raise ValueError(f"mlp_ratio must be > 0, got {mlp_ratio}.")

    b_eff = float(batch_size * num_groups)
    L = float(seq_len)
    D = float(dim)

    proj_flops = 8.0 * b_eff * L * D * D
    attn_flops = 4.0 * b_eff * L * L * D
    mlp_flops = 4.0 * float(mlp_ratio) * b_eff * L * D * D
    layer_flops = proj_flops + attn_flops + mlp_flops
    fwd = layer_flops * float(depth)

    # Saved activations per layer under fused SDPA: x, norm1, qkv (3D), attn_out, norm2, mlp_hidden.
    elems_per_token_per_layer = int(round((7.0 + float(mlp_ratio)) * dim))
    act_bytes = int(batch_size * num_groups * seq_len * depth * elems_per_token_per_layer * bytes_per_elem)
    return TransformerCost(
        forward_flops=fwd,
        train_step_flops=3.0 * fwd,
        attn_flops_share=attn_flops / layer_flops,
        activation_bytes=act_bytes,
    )


def estimate_branch_attention_cost(
    batch_size: int,
    prefix_len: int,
    branch_len: int,
    num_branches: int,
    dim: int,
    depth: int,
    *,
    strategy: str,
    causal: bool = False,
    skip_final_prefix_mlp: bool = False,
    mlp_ratio: float = 4.0,
    bytes_per_elem: int = 2,
) -> TransformerCost:
    """Estimate Transformer FLOPs and activation memory for multi-branch prediction strategies.

    Compares four execution strategies for a shared prefix of length `C = prefix_len` and
    `K = num_branches` branches of length `M = branch_len`:
    - `"loop"` / `"folded_batch"`: `K * (C + M)` tokens/layer, `K * (C + M)^2` attention pairs
      (halved to `0.5 * K * (C + M)^2` when `causal=True`). When `skip_final_prefix_mlp=True`,
      subtracts `K * C` final-layer prefix MLP tokens.
    - `"packed_masked"`: dense single-sequence SDPA on `C + K * M` tokens with a custom boolean
      mask, paying `(C + K * M)^2` attention pairs (explicitly including wasted `K(K-1)M^2`
      cross-branch tiles and `K * C * M` upper-right tiles).
    - `"shared_prefix"`: two-phase split attention on `C + K * M` projection/MLP tokens with
      `C^2 + K * (C * M + M^2)` attention pairs (`0.5 * C^2 + K * (C * M + 0.5 * M^2)` when
      `causal=True`, halving only the triangular self-attention blocks).

    When `skip_final_prefix_mlp=True`, subtracts `K * C` (`"loop"`/`"folded_batch"`) or `C`
    (`"packed_masked"`/`"shared_prefix"`) final-layer prefix MLP FLOPs and saved MLP activations.

    Args:
        batch_size: Batch size `B >= 1`.
        prefix_len: Prefix token length `C >= 0`.
        branch_len: Target/branch token length `M >= 1` per branch.
        num_branches: Number of branches `K >= 1`.
        dim: Hidden dimension `D >= 1`.
        depth: Number of Transformer blocks `>= 1`.
        strategy: One of `"loop"`, `"folded_batch"`, `"packed_masked"`, `"shared_prefix"`.
        causal: Whether prefix and branch self-attention are causal triangles (default `False`).
        skip_final_prefix_mlp: Whether the final layer skips dead prefix MLP tokens.
        mlp_ratio: MLP expansion factor (default `4.0`).
        bytes_per_elem: Bytes per activation element (`2` for BF16/FP16, `4` for FP32).

    Returns:
        `TransformerCost(forward_flops, train_step_flops, attn_flops_share, activation_bytes)`.
    """
    if strategy not in VALID_COST_STRATEGIES:
        raise ValueError(
            f"Unknown strategy={strategy!r}; expected one of {VALID_COST_STRATEGIES}."
        )
    if prefix_len < 0:
        raise ValueError(f"prefix_len must be >= 0, got {prefix_len}.")
    if min(batch_size, branch_len, num_branches, dim, depth, bytes_per_elem) < 1:
        raise ValueError(
            "batch_size, branch_len, num_branches, dim, depth, and bytes_per_elem must be >= 1."
        )
    if mlp_ratio <= 0:
        raise ValueError(f"mlp_ratio must be > 0, got {mlp_ratio}.")

    B = float(batch_size)
    C = float(prefix_len)
    M = float(branch_len)
    K = float(num_branches)
    D = float(dim)
    layers = float(depth)
    ratio = float(mlp_ratio)

    if strategy in ("loop", "folded_batch"):
        tokens_per_layer_int = num_branches * (prefix_len + branch_len)
        prefix_copies = num_branches
        attn_pairs = K * (C + M) * (C + M)
        if causal:
            attn_pairs *= 0.5
    elif strategy == "packed_masked":
        tokens_per_layer_int = prefix_len + num_branches * branch_len
        prefix_copies = 1
        attn_pairs = (C + K * M) * (C + K * M)
    else:
        tokens_per_layer_int = prefix_len + num_branches * branch_len
        prefix_copies = 1
        attn_pairs = _shared_prefix_attn_pairs(C, M, K, causal=causal)

    tokens_per_layer = float(tokens_per_layer_int)
    proj_flops = 8.0 * B * tokens_per_layer * D * D * layers
    attn_flops = 4.0 * B * attn_pairs * D * layers
    skipped_prefix_tokens = float(prefix_copies * prefix_len) if skip_final_prefix_mlp else 0.0
    mlp_tokens_total = tokens_per_layer * layers - skipped_prefix_tokens
    mlp_flops = 4.0 * ratio * B * mlp_tokens_total * D * D
    fwd = proj_flops + attn_flops + mlp_flops

    elems_per_token_per_layer = int(round((7.0 + ratio) * dim))
    mlp_elems_per_token = int(round((1.0 + ratio) * dim))
    act_elems = batch_size * tokens_per_layer_int * depth * elems_per_token_per_layer
    if skip_final_prefix_mlp:
        act_elems -= batch_size * prefix_copies * prefix_len * mlp_elems_per_token
    act_bytes = int(act_elems * bytes_per_elem)

    return TransformerCost(
        forward_flops=fwd,
        train_step_flops=3.0 * fwd,
        attn_flops_share=attn_flops / fwd,
        activation_bytes=act_bytes,
    )


def estimate_plan_cost(
    plan: ExecutionPlan,
    *,
    batch_size: int,
    prefix_len: int,
    branch_len: int,
    dim: int,
    depth: int,
    mlp_ratio: float = 4.0,
    bytes_per_elem: int = 2,
) -> TransformerCost:
    """Estimate ideal Transformer cost directly from an `ExecutionPlan` without restating flags.

    Maps visibility, `context_reads_target`, source sharing, 2D/3D target layout, `causal_prefix`,
    and `can_skip_final_prefix_mlp` to ideal analytical (not physical kernel) costs.
    """
    num_seqs, num_branches = _plan_branch_shape(plan, batch_size, prefix_len, branch_len)
    if plan.visibility == "full":
        cost_strategy = "packed_masked"
    else:
        cost_strategy = "folded_batch" if plan.context_reads_target else "shared_prefix"
    return estimate_branch_attention_cost(
        batch_size=batch_size * num_seqs,
        prefix_len=prefix_len,
        branch_len=branch_len,
        num_branches=num_branches,
        dim=dim,
        depth=depth,
        strategy=cost_strategy,
        causal=plan.causal_prefix,
        skip_final_prefix_mlp=plan.can_skip_final_prefix_mlp,
        mlp_ratio=mlp_ratio,
        bytes_per_elem=bytes_per_elem,
    )


@dataclass(frozen=True)
class BackendSelection:
    """Cost-driven shared-prefix attention backend selection and analytical trade-off metrics."""

    backend: str
    packed_attn_pairs: float
    split_attn_pairs: float
    packed_overhead_ratio: float
    kv_expansion_bytes: int
    reason: str


def select_shared_prefix_backend(
    batch_size: int,
    prefix_len: int,
    branch_len: int,
    num_branches: int,
    dim: int,
    num_heads: int,
    *,
    is_cuda: bool = False,
    has_triton: bool = False,
    grad_enabled: bool = True,
    causal: bool = False,
    bytes_per_elem: int = 2,
    memory_budget_bytes: int | None = None,
    has_triton_backward: bool = False,
) -> BackendSelection:
    """Select `"packed"`, `"sdpa"`, or `"triton"` for shared-prefix attention from shape and cost.

    Compares dense packed attention pairs `(C + K * M)^2` against split shared-prefix attention
    pairs (`C^2 + K * (C * M + M^2)`, or `0.5 * C^2 + K * (C * M + 0.5 * M^2)` when `causal=True`)
    and estimates the `K`-way expanded prefix KV allocation `2 * B * K * C * D * bytes_per_elem`
    required by `"sdpa"`.

    Args:
        batch_size: Batch size `B >= 0`.
        prefix_len: Shared prefix token length `C >= 0`.
        branch_len: Per-branch token length `M >= 0`.
        num_branches: Number of branches `K >= 0`.
        dim: Embedding dimension `D >= 1`, divisible by `num_heads`.
        num_heads: Number of attention heads `H >= 1`.
        is_cuda: Whether execution targets a CUDA device.
        has_triton: Whether the Triton shared-prefix kernel is available.
        grad_enabled: Whether autograd is active for the call.
        causal: Whether prefix and branch self-attention are causal triangles.
        bytes_per_elem: Bytes per KV tensor element (`2` for BF16/FP16, `4` for FP32; Triton
            eligibility requires `2` or `4`).
        memory_budget_bytes: Optional upper bound (> 0) on `"sdpa"` prefix KV expansion bytes.
        has_triton_backward: Whether the Triton backend supports backward pass under autograd.

    Returns:
        `BackendSelection` with the selected backend, analytical pair counts, overhead ratio,
        estimated KV expansion bytes, and selection reason tag.
    """
    if batch_size < 0:
        raise ValueError(f"batch_size must be >= 0, got {batch_size}.")
    if prefix_len < 0:
        raise ValueError(f"prefix_len must be >= 0, got {prefix_len}.")
    if branch_len < 0:
        raise ValueError(f"branch_len must be >= 0, got {branch_len}.")
    if num_branches < 0:
        raise ValueError(f"num_branches must be >= 0, got {num_branches}.")
    if dim < 1:
        raise ValueError(f"dim must be >= 1, got {dim}.")
    if num_heads < 1:
        raise ValueError(f"num_heads must be >= 1, got {num_heads}.")
    if dim % num_heads != 0:
        raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads}).")
    if bytes_per_elem < 1:
        raise ValueError(f"bytes_per_elem must be >= 1, got {bytes_per_elem}.")
    if memory_budget_bytes is not None and memory_budget_bytes <= 0:
        raise ValueError(f"memory_budget_bytes must be > 0, got {memory_budget_bytes}.")

    C = float(prefix_len)
    M = float(branch_len)
    K = float(num_branches)
    packed_pairs = (C + K * M) * (C + K * M)
    split_pairs = _shared_prefix_attn_pairs(C, M, K, causal=causal)
    packed_overhead_ratio = packed_pairs / max(split_pairs, 1.0)
    kv_expansion_bytes = 2 * batch_size * num_branches * prefix_len * dim * bytes_per_elem

    head_dim = dim // num_heads
    triton_eligible = (
        is_cuda
        and has_triton
        and prefix_len > 0
        and num_branches > 1
        and head_dim in TRITON_HEAD_DIMS
        and bytes_per_elem in (2, 4)
        and (not grad_enabled or has_triton_backward)
    )

    if prefix_len == 0 or num_branches <= 1 or batch_size == 0 or branch_len == 0:
        backend, reason = "sdpa", "degenerate_shape"
    elif memory_budget_bytes is not None and kv_expansion_bytes > memory_budget_bytes:
        if triton_eligible:
            backend, reason = "triton", "memory_budget_triton"
        else:
            backend, reason = "packed", "memory_budget_packed"
    elif (
        prefix_len + num_branches * branch_len <= _PACKED_MAX_SEQ_LEN
        and packed_overhead_ratio <= _PACKED_MAX_OVERHEAD_RATIO
    ):
        backend, reason = "packed", "small_packed_zero_expansion"
    elif triton_eligible and (
        not grad_enabled or kv_expansion_bytes >= _SDPA_MAX_KV_EXPANSION_BYTES
    ):
        backend, reason = "triton", "large_seq_triton_zero_expansion"
    else:
        backend, reason = "sdpa", "large_seq_split_sdpa"

    return BackendSelection(
        backend=backend,
        packed_attn_pairs=packed_pairs,
        split_attn_pairs=split_pairs,
        packed_overhead_ratio=packed_overhead_ratio,
        kv_expansion_bytes=kv_expansion_bytes,
        reason=reason,
    )
