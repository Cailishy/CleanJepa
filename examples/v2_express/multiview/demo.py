"""Multi-view representation learning with user-authored PyTorch modules (CleanJepa 2.0).

LeJEPA-style loop with global + local views, a shared per-view `ViewEncoder`, a differentiable
global-view mean (`stop_gradient_target=False`), and independent per-view `SIGReg` statistics
(`stat_axes=(0,)`). Dependencies: core CleanJepa (`torch`) only.

Run: python examples/v2_express/multiview/demo.py --device cpu --steps 2
"""

from __future__ import annotations

import argparse
import json

import torch
from torch import nn

import cleanjepa as cj


class ViewEncoder(nn.Module):
    """User-authored shared view encoder: `(B, V, in_dim) -> (B, V, D)`."""

    def __init__(self, in_dim: int = 16, embed_dim: int = 24) -> None:
        super().__init__()
        # LayerNorm normalizes per view independently; pooling BatchNorm across views leaks.
        self.net = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, views: torch.Tensor) -> torch.Tensor:
        """Encode each view independently: `(B, V, in_dim) -> (B, V, D)`."""
        return self.net(views)


def build_multiview_relation(
    batch_size: int, num_views: int, num_global: int, device: torch.device
) -> cj.PredictionRelation:
    """Declare global-anchor prediction with live target gradients and per-view stat axes."""
    all_idx = torch.arange(num_views, device=device).unsqueeze(0).expand(batch_size, -1)
    global_idx = torch.arange(num_global, device=device).unsqueeze(0).expand(batch_size, -1)
    return cj.PredictionRelation(
        name="multiview_anchor",
        source="views",
        target="views",
        source_indices=all_idx,
        target_indices=global_idx,
        visibility="isolated",
        stop_gradient_target=False,
        stat_axes=(0,),
    )


def run_multiview(device: torch.device, *, steps: int = 2) -> dict[str, object]:
    """Train global + local multi-view alignment driven by one `PredictionRelation`."""
    if steps < 1:
        raise ValueError(f"steps must be positive, got {steps}.")
    torch.manual_seed(1)
    B, num_global, num_local, in_dim, D = 8, 2, 2, 16, 24
    V = num_global + num_local
    base = torch.randn(B, 1, in_dim, device=device)
    views = base + 0.25 * torch.randn(B, V, in_dim, device=device)  # (B, V, in_dim)
    rel = build_multiview_relation(B, V, num_global, device)
    assert rel.stat_axes is not None

    encoder = ViewEncoder(in_dim=in_dim, embed_dim=D).to(device)
    sigreg = cj.SIGReg(num_proj=64).to(device)
    opt = torch.optim.AdamW(encoder.parameters(), lr=1e-3)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        mat = cj.encode_once_and_gather({"views": encoder}, {"views": views}, [rel])
        z_all, z_global = mat[rel.name]  # (B, V, D), (B, Vg, D)
        anchor = z_global.mean(dim=1, keepdim=True)  # (B, 1, D), differentiable mean
        pred_loss = (z_all - anchor).square().mean()
        reg_loss = cj.reduce_stat_axes(z_all, rel.stat_axes, sigreg)
        loss = pred_loss + 0.05 * reg_loss
        loss.backward()
        opt.step()

    diag = cj.latent_diagnostics(z_all[:, 0])
    return {
        "device": str(device),
        "num_views": V,
        "num_global": num_global,
        "stat_axes": list(rel.stat_axes),
        "emb_std": float(diag["emb_std"].item()),
        "eff_rank": float(diag["eff_rank"].item()),
        "final_loss": float(loss.item()),
    }


def main(argv: list[str] | None = None) -> dict[str, object]:
    """CLI entry point for the multi-view learning showcase."""
    p = argparse.ArgumentParser(description="CleanJepa 2.0 multi-view learning showcase.")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--steps", type=int, default=2)
    args = p.parse_args(argv)
    if args.steps < 1:
        p.error("--steps must be positive")
    out = run_multiview(cj.pick_device(args.device), steps=args.steps)
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
