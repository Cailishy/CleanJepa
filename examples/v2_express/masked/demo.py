"""Masked image prediction with user modules (CleanJepa 2.0).

Spatially independent `PatchEncoder`, re-encoded `EMAEncoder` teacher, and user `PreNormBlock`s
via `execute_branch_transformer`. Dependencies: core CleanJepa (`torch`) only.
Run: python examples/v2_express/masked/demo.py --device cpu --steps 2
"""

from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F
from torch import nn

import cleanjepa as cj


class PatchEncoder(nn.Module):
    """Spatially independent patch encoder (non-overlapping Conv2d + per-token MLP)."""

    def __init__(self, img_size: int = 16, patch_size: int = 4, dim: int = 32) -> None:
        super().__init__()
        self.patch = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim))
        self.num_patches = (img_size // patch_size) ** 2

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.patch(images).flatten(2).transpose(1, 2))  # (B, N, D)


class PreNormBlock(nn.Module):
    """User-authored pre-norm Transformer block: `(B, L, D) -> (B, L, D)`."""

    def __init__(self, dim: int, heads: int = 4, mlp_ratio: int = 2) -> None:
        super().__init__()
        self.heads, h = heads, mlp_ratio * dim
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, h), nn.GELU(), nn.Linear(h, dim))

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(B, L, 3, self.heads, D // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # each (B, H, L, Dh)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.proj(attn.transpose(1, 2).reshape(B, L, D))
        return x + self.mlp(self.norm2(x))


class BlockPredictor(nn.Module):
    """User masked predictor executing `PreNormBlock`s via `execute_branch_transformer`."""

    def __init__(self, num_patches: int, dim: int = 32, heads: int = 4, depth: int = 2) -> None:
        super().__init__()
        self.pos = nn.Parameter(torch.randn(1, num_patches, dim) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.blocks = nn.ModuleList(PreNormBlock(dim, heads=heads) for _ in range(depth))
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, ctx: torch.Tensor, src_idx: torch.Tensor, tgt_blocks: torch.Tensor,
            *, plan: cj.ExecutionPlan | None = None, visibility: str = "isolated") -> torch.Tensor:
        pos = self.pos.expand(ctx.size(0), -1, -1)  # (B, N, D)
        return cj.execute_branch_transformer(
            self.blocks, ctx + cj.gather_tokens(pos, src_idx),
            self.mask_token + cj.gather_tokens(pos, tgt_blocks),
            visibility=visibility, plan=plan, norm=self.out_norm)


def build_masked_graph(ctx_idx: torch.Tensor, tgt_blocks: torch.Tensor) -> cj.PredictionGraph:
    """Declare isolated target-block relations with stop-gradient teacher and per-batch stats."""
    return cj.PredictionGraph(tuple(cj.PredictionRelation(
        f"block_{k}", "context", "teacher", ctx_idx, tgt_blocks[:, k], group="targets",
        visibility="isolated", context_reads_target=False, stop_gradient_target=True,
        stat_axes=(0,)) for k in range(tgt_blocks.size(1))))


def run_masked(device: torch.device, *, steps: int = 2) -> dict[str, object]:
    """Train masked prediction from one `PredictionGraph` and report residual diagnostics."""
    if steps < 1:
        raise ValueError(f"steps must be positive, got {steps}.")
    torch.manual_seed(0)
    B, Mc, K, Mb, D = 4, 6, 3, 3, 32
    enc, sigreg = PatchEncoder(dim=D).to(device), cj.SIGReg(num_proj=64).to(device)
    teacher, predictor = cj.EMAEncoder(enc), BlockPredictor(enc.num_patches, dim=D).to(device)
    opt = torch.optim.AdamW([*enc.parameters(), *predictor.parameters()], lr=1e-3)
    images = torch.randn(B, 3, 16, 16, device=device)
    perm = torch.stack([torch.randperm(enc.num_patches, device=device) for _ in range(B)])
    graph = build_masked_graph(perm[:, :Mc], perm[:, Mc : Mc + K * Mb].reshape(B, K, Mb))
    (plan,) = cj.plan_execution(graph)
    rel0 = plan.relations[0]
    blocks_idx = torch.stack([r.target_indices for r in plan.relations], dim=1)
    nodes, inputs = {"context": enc, "teacher": teacher}, {"context": images, "teacher": images}
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        mat = cj.encode_once_and_gather(nodes, inputs, graph)
        ctx, tgt = mat[rel0.name][0], torch.stack([mat[r.name][1] for r in plan.relations], dim=1)
        pred = predictor(ctx, rel0.source_indices, blocks_idx, plan=plan)  # (B, K, Mb, D)
        loss = F.smooth_l1_loss(pred, tgt) + 0.05 * cj.reduce_stat_axes(ctx, plan.stat_axes, sigreg)
        loss.backward()
        opt.step()
        teacher.update(enc, momentum=0.99)
    res = cj.prediction_residuals(pred, tgt, group_dim=1)
    return {"device": str(device), "plan_strategy": plan.strategy, "final_loss": float(loss.item()),
            "nmse": float(res["nmse_mean"].item()), "r2": float(res["r2_mean"].item()),
            "target_var": float(res["target_var_mean"].item())}


def main(argv: list[str] | None = None) -> dict[str, object]:
    """CLI entry point for the masked prediction showcase."""
    p = argparse.ArgumentParser(description="CleanJepa 2.0 masked prediction showcase.")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--steps", type=int, default=2)
    args = p.parse_args(argv)
    if args.steps < 1:
        p.error("--steps must be positive")
    out = run_masked(cj.pick_device(args.device), steps=args.steps)
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
