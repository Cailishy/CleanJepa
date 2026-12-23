"""CleanJepa 2.0 Milestone 3 ("Execute"): loop, folded, packed-masked, and shared-prefix execution.

Compares four forward+backward execution paths driven by `plan_execution` and Layer 2 primitives:
- `loop`: explicit `K`-pass reference over `[prefix, branch_k]`.
- `folded`: folded batch `(B * K, C + M, D)` (`K * (C + M)^2` attention).
- `packed_masked`: dense single-sequence `(B, C + K * M, D)` with a `(C + KM) x (C + KM)` boolean
  mask (`(C + K * M)^2` attention, exposing the quadratic `K(K - 1)M^2` cross-branch waste).
- `shared_prefix`: exact `O(C^2 + K(CM + M^2))` two-phase execution via
  `execute_branch_transformer` / `shared_prefix_sdpa`, eligible only when `plan_execution`
  verifies `can_share_prefix=True` (`"isolated"` or `"causal"` with `context_reads_target=False`).
  Bidirectional per-block I-JEPA (`visibility="full"` here, i.e. `context_reads_target=True`) lets
  context tokens attend to their own targets, so `plan_execution` keeps it on `folded_batch`.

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
    PredictionGraph,
    PredictionRelation,
    StepProfiler,
    check_step_equivalence,
    check_visibility,
    estimate_branch_attention_cost,
    estimate_plan_cost,
    execute_branch_transformer,
    pick_device,
    plan_execution,
    visibility_attention_mask,
)
from cleanjepa.models.vit import TransformerBlock


class SharedPrefixTransformer(nn.Module):
    """Minimal multi-layer Transformer supporting masked reference passes and `execute_branch_transformer`."""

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
    prefix = torch.randn(batch_size, prefix_len, dim, device=device, requires_grad=True)
    branches = torch.randn(
        batch_size, num_branches, branch_len, dim, device=device, requires_grad=True
    )
    targets = torch.randn(batch_size, num_branches, branch_len, dim, device=device)
    tracked = [*model.parameters(), prefix, branches]

    # Derive execution eligibility purely from PredictionGraph semantics.
    # Here `visibility="full"` denotes bidirectional per-block I-JEPA (isolated targets where
    # context reads its own target), so `context_reads_target=True` makes shared-prefix ineligible.
    rel_vis = "isolated" if visibility == "full" else visibility
    ctx_reads_tgt = visibility == "full"
    src_idx = torch.arange(prefix_len, device=device).unsqueeze(0).expand(batch_size, -1)
    graph = PredictionGraph(
        tuple(
            PredictionRelation(
                name=f"branch_{k}",
                source="prefix",
                target="targets",
                source_indices=src_idx,
                target_indices=torch.arange(branch_len, device=device)
                .unsqueeze(0)
                .expand(batch_size, -1),
                group="branches",
                visibility=rel_vis,
                context_reads_target=ctx_reads_tgt,
            )
            for k in range(num_branches)
        )
    )
    (plan,) = plan_execution(graph)
    single_mask = visibility_attention_mask(
        prefix_len, branch_len, visibility=visibility, device=device
    )

    def _loop_forward(p: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        outs = [
            model(torch.cat([p, b[:, k]], dim=1), single_mask)[:, prefix_len:]
            for k in range(num_branches)
        ]
        return torch.stack(outs, dim=1)  # (B, K, M, D)

    if ctx_reads_tgt:

        def _folded_forward(p: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return execute_branch_transformer(
                model.layers, p, b, plan=plan, norm=model.out_norm
            )
    else:

        def _folded_forward(p: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            repeated = p[:, None].expand(-1, num_branches, -1, -1)
            x = torch.cat([repeated, b], dim=2).flatten(0, 1)  # (B * K, C + M, D)
            return model(x, single_mask)[:, prefix_len:].reshape_as(b)

    alternatives: dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
        "folded": _folded_forward
    }
    is_causal = plan.causal_prefix
    folded_cost = estimate_branch_attention_cost(
        batch_size,
        prefix_len,
        branch_len,
        num_branches,
        dim,
        depth,
        strategy="folded_batch",
        causal=is_causal,
        skip_final_prefix_mlp=ctx_reads_tgt,
    )
    plan_cost = estimate_plan_cost(
        plan,
        batch_size=batch_size,
        prefix_len=prefix_len,
        branch_len=branch_len,
        dim=dim,
        depth=depth,
    )
    analytical_mflops: dict[str, float] = {
        "folded": round(folded_cost.forward_flops / 1e6, 4),
        "plan": round(plan_cost.forward_flops / 1e6, 4),
    }
    flops_ratio: float | None = None

    if not ctx_reads_tgt:
        packed_mask = visibility_attention_mask(
            prefix_len, [branch_len] * num_branches, visibility=visibility, device=device
        )

        def _packed_masked_forward(p: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            x = torch.cat([p, b.flatten(1, 2)], dim=1)  # (B, C + K * M, D)
            return model(x, packed_mask)[:, prefix_len:].reshape_as(b)

        def _shared_prefix_forward(p: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            return execute_branch_transformer(
                model.layers, p, b, plan=plan, norm=model.out_norm
            )

        alternatives["packed_masked"] = _packed_masked_forward
        alternatives["shared_prefix"] = _shared_prefix_forward

        packed_cost = estimate_branch_attention_cost(
            batch_size,
            prefix_len,
            branch_len,
            num_branches,
            dim,
            depth,
            strategy="packed_masked",
            causal=is_causal,
            skip_final_prefix_mlp=False,
        )
        shared_cost = estimate_branch_attention_cost(
            batch_size,
            prefix_len,
            branch_len,
            num_branches,
            dim,
            depth,
            strategy="shared_prefix",
            causal=is_causal,
            skip_final_prefix_mlp=plan.can_skip_final_prefix_mlp,
        )
        analytical_mflops["packed_masked"] = round(packed_cost.forward_flops / 1e6, 4)
        analytical_mflops["shared_prefix"] = round(shared_cost.forward_flops / 1e6, 4)
        flops_ratio = round(folded_cost.forward_flops / shared_cost.forward_flops, 3)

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
                (prefix, branches),
                (prefix, perturbed),
                grad_input_index=0,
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
        "plan_strategy": plan.strategy,
        "shape": {
            "B": batch_size,
            "prefix": prefix_len,
            "K": num_branches,
            "branch": branch_len,
            "D": dim,
        },
        "equivalence": equivalence,
        "isolation_passed": isolation_passed,
        "analytical_mflops": analytical_mflops,
        "analytical_flops_ratio": flops_ratio,
        "timings": timings,
        "speedup_vs_folded": {
            name: timings["folded"]["median_ms"] / stats["median_ms"]
            for name, stats in timings.items()
            if name != "folded"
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
