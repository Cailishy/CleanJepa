"""Training step stage tracing and analytical Transformer cost modeling (CleanJepa 2.0).

Helps answer "What limits throughput or batch size?" without hidden hooks or training wrappers:
- `StepProfiler`: lightweight context manager measuring per-stage wall/CUDA time and peak CUDA
  memory across explicit stages (`data`, `encode`, `predict`, `loss`, `backward`, `step`).
- `estimate_transformer_cost`: closed-form FLOPs and activation memory model for Transformer
  encoders and predictors as a function of batch size, sequence length, width, depth, and group
  count `K`.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from cleanjepa.accel import synchronize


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
