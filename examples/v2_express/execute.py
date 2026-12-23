"""CleanJepa 2.0 Milestone 3 ("Execute"): shared-prefix execution across two workloads.

Applies one PyTorch-native optimization—evaluating a shared prefix once via
`visibility_attention_mask` instead of `K` times—to two distinct JEPA workloads:
1. **Masked prediction** (`visibility="isolated"`): `K` isolated target blocks sharing `Mc` context
   tokens (`Mc + K * Mb` tokens instead of `K * (Mc + Mb)`).
2. **Action-conditioned branching futures** (`visibility="causal"`): `K` action branches of horizon
   `H` sharing `T_hist` history tokens (`T_hist + K * H` tokens instead of `K * (T_hist + H)`).

Checks numerical equivalence (outputs, loss, and parameter gradients) against the explicit
`K`-pass reference loop, verifies branch/target isolation, and sweeps shapes to expose where
shared-prefix execution beats folded-batch/loop execution and where the reference remains preferable.

Run on CPU or CUDA:
    python examples/v2_express/execute.py --device cpu
    python examples/v2_express/execute.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from statistics import median

import torch
import torch.nn.functional as F
from torch import nn

from cleanjepa import (
    check_step_equivalence,
    check_visibility,
    estimate_transformer_cost,
    pick_device,
    visibility_attention_mask,
)


class SharedPrefixTransformer(nn.Module):
    """Minimal multi-layer Transformer supporting both per-branch loops and shared-prefix packed runs."""

    def __init__(self, dim: int = 64, heads: int = 4, depth: int = 3) -> None:
        super().__init__()
        self.heads = heads
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm1": nn.LayerNorm(dim),
                        "qkv": nn.Linear(dim, 3 * dim),
                        "proj": nn.Linear(dim, dim),
                        "norm2": nn.LayerNorm(dim),
                        "mlp": nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)),
                    }
                )
                for _ in range(depth)
            ]
        )
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        """(B, L, D) + (L, L) bool mask -> (B, L, D)."""
        B, L, D = x.shape
        hd = D // self.heads
        for layer in self.layers:
            h = layer["norm1"](x)
            qkv = layer["qkv"](h).reshape(B, L, 3, self.heads, hd).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            x = x + layer["proj"](attn.transpose(1, 2).reshape(B, L, D))
            x = x + layer["mlp"](layer["norm2"](x))
        return self.out_norm(x)


def _time_alternating(
    device: torch.device,
    ref_fn: Callable[[], None],
    opt_fn: Callable[[], None],
    *,
    warmup: int = 3,
    repeats: int = 15,
) -> dict[str, float]:
    for fn in (ref_fn, opt_fn):
        for _ in range(warmup):
            fn()
    ref_ms: list[float] = []
    opt_ms: list[float] = []
    ref_peak = 0.0
    opt_peak = 0.0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        for i in range(repeats):
            order = (("ref", ref_fn), ("opt", opt_fn)) if i % 2 == 0 else (("opt", opt_fn), ("ref", ref_fn))
            for name, fn in order:
                torch.cuda.reset_peak_memory_stats(device)
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record()
                fn()
                e.record()
                e.synchronize()
                dt = float(s.elapsed_time(e))
                peak = float(torch.cuda.max_memory_allocated(device)) / float(2**20)
                if name == "ref":
                    ref_ms.append(dt)
                    ref_peak = max(ref_peak, peak)
                else:
                    opt_ms.append(dt)
                    opt_peak = max(opt_peak, peak)
    else:
        for i in range(repeats):
            order = (("ref", ref_fn), ("opt", opt_fn)) if i % 2 == 0 else (("opt", opt_fn), ("ref", ref_fn))
            for name, fn in order:
                t0 = time.perf_counter()
                fn()
                dt = (time.perf_counter() - t0) * 1000.0
                (ref_ms if name == "ref" else opt_ms).append(dt)

    r_med, o_med = median(ref_ms), median(opt_ms)
    out = {
        "ref_ms": round(r_med, 4),
        "shared_prefix_ms": round(o_med, 4),
        "speedup": round(r_med / max(o_med, 1e-9), 4),
    }
    if device.type == "cuda":
        out["ref_peak_mib"] = round(ref_peak, 2)
        out["shared_prefix_peak_mib"] = round(opt_peak, 2)
    return out


def verify_and_benchmark_workload(
    device: torch.device,
    *,
    visibility: str,
    batch_size: int,
    prefix_len: int,
    num_branches: int,
    branch_len: int,
    dim: int = 64,
    depth: int = 3,
    repeats: int = 10,
) -> dict[str, object]:
    """Check equivalence, isolation, analytical FLOPs ratio, and timing for one shape."""
    torch.manual_seed(0)
    model = SharedPrefixTransformer(dim=dim, heads=4, depth=depth).to(device)
    prefix = torch.randn(batch_size, prefix_len, dim, device=device)
    branches = torch.randn(batch_size, num_branches, branch_len, dim, device=device)
    targets = torch.randn(batch_size, num_branches, branch_len, dim, device=device)

    single_mask = visibility_attention_mask(prefix_len, branch_len, visibility=visibility, device=device)
    packed_mask = visibility_attention_mask(
        prefix_len, [branch_len] * num_branches, visibility=visibility, device=device
    )

    def _ref_forward(p: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        outs = [
            model(torch.cat([p, b[:, k]], dim=1), single_mask)[:, prefix_len:]
            for k in range(num_branches)
        ]
        return torch.stack(outs, dim=1)  # (B, K, H, D)

    def _packed_forward(p: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        x = torch.cat([p, b.reshape(batch_size, num_branches * branch_len, dim)], dim=1)
        out = model(x, packed_mask)[:, prefix_len:]
        return out.reshape(batch_size, num_branches, branch_len, dim)

    eq = check_step_equivalence(
        lambda: (out := _ref_forward(prefix, branches), F.mse_loss(out, targets)),
        lambda: (out := _packed_forward(prefix, branches), F.mse_loss(out, targets)),
        list(model.parameters()),
    )
    assert eq.passed, f"Shared-prefix path diverged for {visibility}: {eq}"

    # Verify sibling branch isolation when K >= 2.
    isolation_passed = True
    if num_branches >= 2:
        perturbed = branches.clone()
        perturbed[:, 1] = torch.randn_like(branches[:, 1])
        vis = check_visibility(
            lambda p, b: _packed_forward(p, b)[:, 0],
            (prefix, branches),
            (prefix, perturbed),
            grad_input_index=0,
        )
        isolation_passed = vis.passed

    def _ref_step() -> None:
        model.zero_grad(set_to_none=True)
        F.mse_loss(_ref_forward(prefix, branches), targets).backward()

    def _packed_step() -> None:
        model.zero_grad(set_to_none=True)
        F.mse_loss(_packed_forward(prefix, branches), targets).backward()

    timing = _time_alternating(device, _ref_step, _packed_step, repeats=repeats)
    ref_cost = estimate_transformer_cost(
        batch_size, prefix_len + branch_len, dim, depth=depth, num_groups=num_branches, bytes_per_elem=4
    )
    packed_cost = estimate_transformer_cost(
        batch_size, prefix_len + num_branches * branch_len, dim, depth=depth, num_groups=1, bytes_per_elem=4
    )
    return {
        "visibility": visibility,
        "shape": {"B": batch_size, "prefix": prefix_len, "K": num_branches, "branch": branch_len, "D": dim},
        "equiv_passed": eq.passed,
        "max_grad_delta": eq.max_grad_delta,
        "isolation_passed": isolation_passed,
        "analytical_flops_ratio": round(ref_cost.forward_flops / packed_cost.forward_flops, 3),
        **timing,
    }


def main(argv: list[str] | None = None) -> dict[str, object]:
    p = argparse.ArgumentParser(description="Run CleanJepa 2.0 Milestone 3 shared-prefix sweep.")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--repeats", type=int, default=10)
    args = p.parse_args(argv)
    device = pick_device() if args.device == "auto" else torch.device(args.device)

    # Include both high prefix-sharing regime (prefix >> branch, shared-prefix wins) and
    # K=1 / short-prefix regimes (where reference has zero packing overhead).
    cases = [
        ("isolated", 8, 48, 4, 8),   # Masked prediction: heavy shared context -> strong win
        ("isolated", 8, 8, 4, 32),   # Masked prediction: short context, long targets -> attention overhead
        ("isolated", 8, 32, 1, 16),  # Masked prediction: K=1 reference baseline
        ("causal", 8, 32, 4, 8),     # Action-conditioned branching: shared history -> strong win
        ("causal", 8, 8, 4, 24),     # Action-conditioned branching: short history, long branches
    ]
    rows = [
        verify_and_benchmark_workload(
            device,
            visibility=vis,
            batch_size=B,
            prefix_len=pref,
            num_branches=K,
            branch_len=br,
            repeats=args.repeats,
        )
        for vis, B, pref, K, br in cases
    ]
    out = {"device": str(device), "results": rows}
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
