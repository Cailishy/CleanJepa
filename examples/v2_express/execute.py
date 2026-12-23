"""CleanJepa 2.0 Milestone 3 ("Execute"): loop, folded-batch, and shared-prefix execution.

Compares three forward+backward execution paths on ordinary PyTorch modules:
- `loop`: explicit `K`-pass reference over `[prefix, branch_k]`.
- `folded`: folded batch `(B * K, L, D)` with independent examples and no batch statistics.
- `shared_prefix`: packed `[prefix, branch_0, ..., branch_{K-1}]` via `visibility_attention_mask`,
  eligible only when all branches share one prefix-independent visibility policy (`"isolated"` or
  `"causal"`). Bidirectional per-block I-JEPA (`"full"`) lets context tokens attend to their own
  targets, so blocking that attention changes the task and is kept ineligible and separate.

Run on CPU, CUDA, or MPS:
    python examples/v2_express/execute.py --device cpu
    python examples/v2_express/execute.py --device cuda
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from cleanjepa import (
    StepProfiler,
    check_step_equivalence,
    check_visibility,
    estimate_transformer_cost,
    pick_device,
    visibility_attention_mask,
)
from cleanjepa.models.vit import TransformerBlock


class SharedPrefixTransformer(nn.Module):
    """Minimal multi-layer Transformer supporting both per-branch loops and shared-prefix packed runs."""

    def __init__(self, dim: int = 64, heads: int = 4, depth: int = 3) -> None:
        super().__init__()
        self.layers = nn.ModuleList(TransformerBlock(dim, heads) for _ in range(depth))
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        """(B, L, D) + (L, L) bool mask -> (B, L, D)."""
        for layer in self.layers:
            x = layer(x, attn_mask=attn_mask)
        return self.out_norm(x)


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
    """Check equivalence vs K-loop, branch isolation, analytical FLOPs, and rotating timings."""
    if repeats < 1:
        raise ValueError(f"repeats must be positive, got {repeats}.")
    torch.manual_seed(0)
    model = SharedPrefixTransformer(dim=dim, heads=4, depth=depth).to(device)
    # Include the gradients that would flow back to the modules producing both inputs.
    prefix = torch.randn(batch_size, prefix_len, dim, device=device, requires_grad=True)
    branches = torch.randn(
        batch_size, num_branches, branch_len, dim, device=device, requires_grad=True
    )
    targets = torch.randn(batch_size, num_branches, branch_len, dim, device=device)
    tracked = [*model.parameters(), prefix, branches]
    single_mask = visibility_attention_mask(
        prefix_len, branch_len, visibility=visibility, device=device
    )

    def _loop_forward(p: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        outs = [
            model(torch.cat([p, b[:, k]], dim=1), single_mask)[:, prefix_len:]
            for k in range(num_branches)
        ]
        return torch.stack(outs, dim=1)  # (B, K, H, D)

    def _folded_forward(p: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        repeated = p[:, None].expand(-1, num_branches, -1, -1)
        x = torch.cat([repeated, b], dim=2).flatten(0, 1)  # (B * K, prefix + H, D)
        return model(x, single_mask)[:, prefix_len:].reshape_as(b)

    alternatives = {"folded": _folded_forward}
    flops_ratio = None
    if visibility in ("isolated", "causal"):
        packed_mask = visibility_attention_mask(
            prefix_len, [branch_len] * num_branches, visibility=visibility, device=device
        )

        def _packed_forward(p: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            x = torch.cat([p, b.flatten(1, 2)], dim=1)
            return model(x, packed_mask)[:, prefix_len:].reshape_as(b)

        alternatives["shared_prefix"] = _packed_forward
        folded_cost = estimate_transformer_cost(
            batch_size, prefix_len + branch_len, dim, depth=depth, num_groups=num_branches
        )
        packed_cost = estimate_transformer_cost(
            batch_size, prefix_len + num_branches * branch_len, dim, depth=depth
        )
        flops_ratio = round(folded_cost.forward_flops / packed_cost.forward_flops, 3)

    def evaluate(
        forward: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = forward(prefix, branches)
        return out, F.mse_loss(out, targets)

    equivalence = {}
    for name, forward in alternatives.items():
        eq = check_step_equivalence(
            lambda: evaluate(_loop_forward), lambda f=forward: evaluate(f), tracked
        )
        assert eq.passed, f"{name} diverged for {visibility}: {eq}"
        equivalence[name] = {"passed": eq.passed, "max_grad_delta": eq.max_grad_delta}

    isolation_passed = True
    if num_branches > 1:
        perturbed = branches.clone()
        perturbed[:, 1] = torch.randn_like(branches[:, 1])
        isolation_passed = all(
            check_visibility(
                lambda p, b, f=forward: f(p, b)[:, 0],
                (prefix, branches), (prefix, perturbed), grad_input_index=0,
            ).passed
            for forward in alternatives.values()
        )

    profiler = StepProfiler(device)
    paths = {"loop": _loop_forward, **alternatives}
    order = list(paths)
    for i in range(-3, repeats):
        if i == 0:
            profiler.reset()  # Exclude warmup.
        for name in order:
            with profiler.stage(name):
                model.zero_grad(set_to_none=True)
                prefix.grad = branches.grad = None
                _, loss = evaluate(paths[name])
                loss.backward()
        order = order[1:] + order[:1]

    timings = {}
    for name, stats in profiler.summary().items():
        p10, median, p90 = np.percentile(stats.samples_ms, [10, 50, 90]).tolist()
        timings[name] = {"median_ms": median, "p10_ms": p10, "p90_ms": p90}
        if stats.peak_mib is not None:
            timings[name]["peak_mib"] = stats.peak_mib
    return {
        "visibility": visibility,
        "shape": {
            "B": batch_size, "prefix": prefix_len, "K": num_branches,
            "branch": branch_len, "D": dim,
        },
        "equivalence": equivalence,
        "isolation_passed": isolation_passed,
        "analytical_flops_ratio": flops_ratio,
        "timings": timings,
        "speedup_vs_folded": {
            name: timings["folded"]["median_ms"] / stats["median_ms"]
            for name, stats in timings.items() if name != "folded"
        },
    }


def main(argv: list[str] | None = None) -> dict[str, object]:
    p = argparse.ArgumentParser(description="Run CleanJepa 2.0 execution comparison sweep.")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--repeats", type=int, default=10)
    args = p.parse_args(argv)
    device = pick_device(args.device)

    cases = [
        ("isolated", 8, 48, 4, 8),
        ("isolated", 8, 8, 4, 32),
        ("isolated", 8, 32, 1, 16),
        ("causal", 8, 32, 4, 8),
        ("causal", 8, 8, 4, 24),
        ("full", 8, 48, 4, 8),
    ]
    rows = [
        verify_and_benchmark_workload(
            device, visibility=vis, batch_size=B, prefix_len=pref, num_branches=K,
            branch_len=br, repeats=args.repeats,
        )
        for vis, B, pref, K, br in cases
    ]
    out = {"device": str(device), "results": rows}
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
