"""CleanJepa 2.0 Milestone 2 ("Understand"): controlled collapse diagnosis and cost sweep.

Demonstrates Directions 3 & 4 of `ROADMAP.md` on ordinary PyTorch training loops:
1. **Collapse diagnosis**: compares an unregularized run with a SIGReg control. Read raw MSE
   alongside target variance, normalized error, effective rank, and gradient norms.
2. **Cost & bottleneck sweep**: profiles explicit training stages (`encode`, `predict`, `loss`,
   `backward`, `step`) across target block counts `K in (1, 2, 4, 8)`, identifies the limiting
   stage, and compares measured scaling against `estimate_plan_cost` and
   `estimate_branch_attention_cost`.

Run on CPU or CUDA:
    python examples/v2_express/understand.py --device cpu
    python examples/v2_express/understand.py --device cuda
"""

from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F
from torch import nn

from cleanjepa import (
    MaskedPredictor,
    PredictionGraph,
    PredictionRelation,
    SIGReg,
    StepProfiler,
    ViTEncoder,
    estimate_branch_attention_cost,
    estimate_plan_cost,
    gradient_norms,
    latent_diagnostics,
    pick_device,
    plan_execution,
    prediction_residuals,
)


def diagnose_collapse_vs_healthy(device: torch.device, *, steps: int = 25) -> dict[str, dict[str, float]]:
    """Compare latent prediction with and without SIGReg on the same synthetic sequence."""
    torch.manual_seed(0)
    B, T, in_dim, D = 32, 4, 16, 16
    # A noisy rotation preserves a predictable component across steps.
    q, _ = torch.linalg.qr(torch.randn(in_dim, in_dim))
    q = q.to(device)
    x = torch.zeros(B, T, in_dim, device=device)
    x[:, 0] = torch.randn(B, in_dim, device=device)
    for t in range(T - 1):
        x[:, t + 1] = 0.85 * (x[:, t] @ q) + 0.1 * torch.randn(B, in_dim, device=device)

    results: dict[str, dict[str, float]] = {}
    sigreg = SIGReg(num_proj=64).to(device)
    for mode, reg_weight in (("collapsed", 0.0), ("healthy", 0.2)):
        torch.manual_seed(42)
        encoder = nn.Sequential(nn.Linear(in_dim, D), nn.GELU(), nn.Linear(D, D)).to(device)
        predictor = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, D)).to(device)
        opt = torch.optim.AdamW([*encoder.parameters(), *predictor.parameters()], lr=3e-2)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            z = encoder(x)  # (B, T, D)
            loss = F.mse_loss(predictor(z[:, :-1]), z[:, 1:])
            if reg_weight > 0:
                loss = loss + reg_weight * sigreg(z)
            loss.backward()
            opt.step()

        last_grads = gradient_norms({"encoder": encoder, "predictor": predictor})

        with torch.no_grad():
            z = encoder(x)
            res = prediction_residuals(predictor(z[:, :-1]), z[:, 1:], group_dim=1)
            diag = latent_diagnostics(z)
        results[mode] = {
            "raw_mse": float(res["mse_mean"].item()),
            "target_var": float(res["target_var_mean"].item()),
            "nmse": float(res["nmse_mean"].item()),
            "r2": float(res["r2_mean"].item()),
            "emb_std": float(diag["emb_std"].item()),
            "eff_rank": float(diag["eff_rank"].item()),
            "enc_grad_norm": float(last_grads["encoder"]),
            "pred_grad_norm": float(last_grads["predictor"]),
        }
    return results


def sweep_target_blocks_cost(
    device: torch.device,
    *,
    blocks: tuple[int, ...] = (1, 2, 4, 8),
    repeats: int = 5,
) -> dict[str, object]:
    """Profile explicit I-JEPA stages across `K` target blocks and compare with analytical FLOPs."""
    torch.manual_seed(0)
    B, Mc, Mb, D, pred_dim = 8, 16, 6, 64, 64
    encoder = ViTEncoder(img_size=32, patch_size=4, embed_dim=D, depth=2, heads=4, use_cls_token=False).to(device)
    predictor = MaskedPredictor(64, enc_dim=D, pred_dim=pred_dim, depth=3, heads=4, pos_embed_type="sincos").to(device)
    opt = torch.optim.AdamW([*encoder.parameters(), *predictor.parameters()], lr=1e-3)
    images = torch.randn(B, 3, 32, 32, device=device)
    order = torch.stack([torch.randperm(64, device=device) for _ in range(B)])
    ctx_idx = order[:, :Mc]

    rows: list[dict[str, object]] = []
    for k in blocks:
        tgt_ids = order[:, Mc : Mc + k * Mb].reshape(B, k, Mb)
        targets = torch.randn(B, k, Mb, D, device=device)
        profiler = StepProfiler(device)
        for step_i in range(repeats + 1):
            if step_i == 1:
                profiler.reset()  # exclude warmup step 0
            opt.zero_grad(set_to_none=True)
            with profiler.stage("encode"):
                src = encoder(images, mask_indices=ctx_idx, return_tokens="patches")
            with profiler.stage("predict"):
                out = predictor(src, ctx_idx, tgt_ids, independent_targets=True)
            with profiler.stage("loss"):
                loss = F.smooth_l1_loss(out, targets)
            with profiler.stage("backward"):
                loss.backward()
            with profiler.stage("step"):
                opt.step()

        summary = profiler.summary()
        graph = PredictionGraph(
            tuple(
                PredictionRelation(
                    name=f"block_{idx}",
                    source="context",
                    target="teacher",
                    source_indices=ctx_idx,
                    target_indices=tgt_ids[:, idx],
                    group="targets",
                    visibility="isolated",
                    context_reads_target=predictor.context_reads_target,
                )
                for idx in range(k)
            )
        )
        (plan,) = plan_execution(graph)
        pred_cost = estimate_plan_cost(
            plan,
            batch_size=B,
            prefix_len=Mc,
            branch_len=Mb,
            dim=pred_dim,
            depth=3,
            mlp_ratio=4.0,
            bytes_per_elem=4,
        )
        shared_cost = estimate_branch_attention_cost(
            B,
            Mc,
            Mb,
            k,
            pred_dim,
            depth=3,
            strategy="shared_prefix",
            skip_final_prefix_mlp=True,
            mlp_ratio=4.0,
            bytes_per_elem=4,
        )
        rows.append(
            {
                "K": k,
                "plan_strategy": plan.strategy,
                "limiting_stage": profiler.limiting_stage(),
                "predict_ms": round(summary["predict"].mean_ms, 4),
                "total_ms": round(sum(s.mean_ms for s in summary.values()), 4),
                "pred_forward_mflops": round(pred_cost.forward_flops / 1e6, 3),
                "shared_prefix_mflops": round(shared_cost.forward_flops / 1e6, 3),
                "pred_act_mib": round(pred_cost.activation_bytes / float(2**20), 3),
            }
        )
    return {"device": str(device), "sweep": rows}


def main(argv: list[str] | None = None) -> dict[str, object]:
    p = argparse.ArgumentParser(description="Run CleanJepa 2.0 Milestone 2 diagnostics and cost sweep.")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = p.parse_args(argv)
    device = pick_device(args.device)
    out = {
        "collapse_diagnosis": diagnose_collapse_vs_healthy(device),
        "cost_sweep": sweep_target_blocks_cost(device),
    }
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
