"""CleanJepa 2.0 Milestone 2 ("Understand"): controlled collapse diagnosis and cost sweep.

Demonstrates Directions 3 & 4 of `ROADMAP.md` on ordinary PyTorch training loops:
1. **Collapse diagnosis**: compares an unregularized representation collapse run against a
   SIGReg-regularized healthy control. Both reach low raw prediction MSE, while `prediction_residuals`
   (`nmse`, `r2`) + `latent_diagnostics` (`emb_std`, `eff_rank`) + `gradient_norms` cleanly separate them.
2. **Cost & bottleneck sweep**: profiles explicit training stages (`encode`, `predict`, `loss`,
   `backward`, `step`) across target block counts `K in (1, 2, 4, 8)`, identifies the limiting
   stage, and compares measured scaling against `estimate_transformer_cost`.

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
    SIGReg,
    StepProfiler,
    ViTEncoder,
    estimate_transformer_cost,
    gradient_norms,
    latent_diagnostics,
    pick_device,
    prediction_residuals,
)


def diagnose_collapse_vs_healthy(device: torch.device, *, steps: int = 25) -> dict[str, dict[str, float]]:
    """Train a constant-collapse failure and a healthy SIGReg control with matching low raw MSE."""
    torch.manual_seed(0)
    B, T, in_dim, D = 32, 4, 16, 16
    # Structured latent dynamics: x_{t+1} = 0.8 * x_t @ Q + noise (predictable when encoder stays non-degenerate).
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
        last_grads: dict[str, float] = {}
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            z = encoder(x)  # (B, T, D)
            pred = predictor(z[:, :-1])  # (B, T - 1, D)
            target = z[:, 1:]
            loss = F.mse_loss(pred, target)
            if reg_weight > 0:
                loss = loss + reg_weight * sigreg(z)
            loss.backward()
            last_grads = gradient_norms({"encoder": encoder, "predictor": predictor})
            opt.step()

        with torch.no_grad():
            z = encoder(x)
            pred = predictor(z[:, :-1])
            target = z[:, 1:]
            res = prediction_residuals(pred, target, group_dim=1)
            diag = latent_diagnostics(z)
        results[mode] = {
            "raw_mse": float(res["mse_mean"].item()),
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
    bytes_elem = 4  # FP32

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
        pred_cost = estimate_transformer_cost(
            B, Mc + Mb, pred_dim, depth=3, mlp_ratio=4.0, num_groups=k, bytes_per_elem=bytes_elem
        )
        rows.append(
            {
                "K": k,
                "limiting_stage": profiler.limiting_stage(),
                "predict_ms": round(summary["predict"].mean_ms, 4),
                "total_ms": round(sum(s.mean_ms for s in summary.values()), 4),
                "pred_forward_mflops": round(pred_cost.forward_flops / 1e6, 3),
                "pred_act_mib": round(pred_cost.activation_bytes / float(2**20), 3),
            }
        )
    return {"device": str(device), "sweep": rows}


def main(argv: list[str] | None = None) -> dict[str, object]:
    p = argparse.ArgumentParser(description="Run CleanJepa 2.0 Milestone 2 diagnostics and cost sweep.")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = p.parse_args(argv)
    device = pick_device() if args.device == "auto" else torch.device(args.device)
    out = {
        "collapse_diagnosis": diagnose_collapse_vs_healthy(device),
        "cost_sweep": sweep_target_blocks_cost(device),
    }
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
