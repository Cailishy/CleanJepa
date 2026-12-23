"""CleanJepa 2.0 Milestone 1 ("Express"): minimal reference loops for three JEPA workloads.

Demonstrates how `PredictionRelation`, `PredictionGraph`, `visibility_attention_mask`,
`check_visibility`, and `check_step_equivalence` work with ordinary PyTorch tensors and
user-supplied encoders/predictors without changing library code:

1. **Masked prediction**: shared image context predicting `K` isolated target blocks; checks
   explicit-loop vs batched equivalence and catches cross-target attention leakage in a control.
2. **Multi-view learning**: shared encoder with explicit per-view statistical axes (`SIGReg`);
   verifies view isolation and detects cross-view BatchNorm leakage in a control.
3. **Action-conditioned prediction**: causal temporal prediction and branching futures sharing a
   latent history prefix; checks future-perturbation invariance and detects bidirectional leakage.

Dependencies: core CleanJepa (`torch`) only. Run directly on CPU or CUDA:
    python examples/v2_express/workloads.py --device cpu
    python examples/v2_express/workloads.py --device cuda
"""

from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F
from torch import nn

from cleanjepa import (
    EMAEncoder,
    PredictionGraph,
    PredictionRelation,
    SIGReg,
    check_step_equivalence,
    check_visibility,
    pick_device,
    visibility_attention_mask,
)
from cleanjepa.models.vit import TransformerBlock


def _gather(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather `(B, M, D)` tokens from `(B, N, D)` using `(B, M)` integer `indices`."""
    return x.gather(1, indices.unsqueeze(-1).expand(-1, -1, x.size(-1)))


class CustomPatchEncoder(nn.Module):
    """Minimal user-supplied patch encoder (plain Conv2d + LayerNorm, zero library changes)."""

    def __init__(self, img_size: int = 16, patch_size: int = 4, embed_dim: int = 32) -> None:
        super().__init__()
        self.patch = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)
        self.num_patches = (img_size // patch_size) ** 2

    def forward(self, images: torch.Tensor, indices: torch.Tensor | None = None) -> torch.Tensor:
        """(B, 3, H, W) -> (B, N, D) or gathered (B, M, D) when `indices` is provided."""
        tokens = self.patch(images).flatten(2).transpose(1, 2)  # (B, N, D)
        if indices is not None:
            tokens = _gather(tokens, indices)
        return self.norm(tokens)


class CustomRelationPredictor(nn.Module):
    """Minimal user-supplied Transformer predictor driven by `visibility_attention_mask`."""

    def __init__(self, num_tokens: int, dim: int = 32, heads: int = 4, depth: int = 2) -> None:
        super().__init__()
        self.pos = nn.Parameter(torch.randn(1, num_tokens, dim) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.layers = nn.ModuleList(
            TransformerBlock(dim, heads, mlp_ratio=2) for _ in range(depth)
        )
        self.out_norm = nn.LayerNorm(dim)

    def forward(
        self, ctx: torch.Tensor, ctx_idx: torch.Tensor, tgt_blocks: torch.Tensor, *, visibility: str
    ) -> torch.Tensor:
        """Predict `(B, K, Mb)` packed target blocks under the declared `visibility` mask."""
        B, Mc, D = ctx.shape
        _, K, Mb = tgt_blocks.shape
        pos = self.pos.expand(B, -1, -1)
        c = ctx + _gather(pos, ctx_idx)
        t = self.mask_token + _gather(pos, tgt_blocks.reshape(B, K * Mb))
        mask = visibility_attention_mask(Mc, [Mb] * K, visibility=visibility, device=ctx.device)
        x = torch.cat([c, t], dim=1)
        for layer in self.layers:
            x = layer(x, attn_mask=mask)
        return self.out_norm(x[:, Mc:]).reshape(B, K, Mb, D)


class CustomCausalDynamics(nn.Module):
    """Minimal user-supplied causal action-conditioned predictor with optional leak control."""

    def __init__(self, obs_dim: int = 16, act_dim: int = 4, latent_dim: int = 24, heads: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.obs_enc = nn.Sequential(nn.Linear(obs_dim, latent_dim), nn.LayerNorm(latent_dim), nn.GELU())
        self.act_enc = nn.Linear(act_dim, latent_dim)
        self.qkv = nn.Linear(latent_dim, 3 * latent_dim)
        self.proj = nn.Linear(latent_dim, latent_dim)
        self.norm = nn.LayerNorm(latent_dim)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """(B, T, obs_dim) -> (B, T, D), strictly independent per timestep."""
        return self.obs_enc(obs)

    def predict(
        self, z_hist: torch.Tensor, actions: torch.Tensor, *, visibility: str
    ) -> torch.Tensor:
        """Predict next latent at each step from `(B, T, D)` history and `(B, T, A)` actions."""
        B, T, D = z_hist.shape
        x = z_hist + self.act_enc(actions)
        qkv = self.qkv(x).reshape(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        mask = visibility_attention_mask(0, T, visibility=visibility, device=x.device)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.norm(x + self.proj(attn.transpose(1, 2).reshape(B, T, D)))


def run_masked_workload(device: torch.device, *, steps: int = 2) -> dict[str, object]:
    """Workload 1: Masked prediction with custom encoder/predictor, visibility & batch equivalence."""
    torch.manual_seed(0)
    B, Mc, K, Mb, D = 4, 6, 3, 3, 32
    encoder = CustomPatchEncoder(img_size=16, patch_size=4, embed_dim=D).to(device)
    teacher = EMAEncoder(encoder)
    predictor = CustomRelationPredictor(encoder.num_patches, dim=D, heads=4, depth=2).to(device)
    params = [*encoder.parameters(), *predictor.parameters()]
    opt = torch.optim.AdamW(params, lr=1e-3)

    images = torch.randn(B, 3, 16, 16, device=device)
    perm = torch.stack([torch.randperm(encoder.num_patches, device=device) for _ in range(B)])
    ctx_idx = perm[:, :Mc]
    tgt_blocks = perm[:, Mc : Mc + K * Mb].reshape(B, K, Mb)

    graph = PredictionGraph(
        tuple(
            PredictionRelation(
                name=f"block_{k}",
                source="context",
                target="teacher",
                source_indices=ctx_idx,
                target_indices=tgt_blocks[:, k],
                group="targets",
                visibility="isolated",
            )
            for k in range(K)
        )
    )
    # Every relation uses the same context indices, and no prefix token can read a target.
    (group,) = graph.batch_groups()
    rel = group[0]
    blocks = torch.stack([r.target_indices for r in group], dim=1)

    def targets() -> torch.Tensor:
        # EMAEncoder freezes the target and reads the current teacher weights.
        return teacher(images, blocks.flatten(1)).reshape(B, K, Mb, D)

    def loop_step() -> tuple[torch.Tensor, torch.Tensor]:
        src = encoder(images, rel.source_indices)
        outputs = [
            predictor(src, r.source_indices, r.target_indices[:, None], visibility=r.visibility)
            for r in group
        ]
        pred = torch.cat(outputs, dim=1)
        return pred, F.smooth_l1_loss(pred, targets())

    def packed_step() -> tuple[torch.Tensor, torch.Tensor]:
        src = encoder(images, rel.source_indices)
        pred = predictor(src, rel.source_indices, blocks, visibility=rel.visibility)
        return pred, F.smooth_l1_loss(pred, targets())

    eq = check_step_equivalence(loop_step, packed_step, params)
    src = encoder(images, rel.source_indices).detach()
    perturbed = blocks.clone()
    perturbed[:, 1] = blocks[:, 2].flip(1)

    def isolated(visibility: str) -> bool:
        return check_visibility(
            lambda s, b: predictor(s, rel.source_indices, b, visibility=visibility)[:, 0],
            (src, blocks), (src, perturbed), grad_input_index=0,
        ).passed

    clean = isolated(rel.visibility)
    leaked = not isolated("full")
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        _, loss = packed_step()
        loss.backward()
        opt.step()
        teacher.update(encoder, momentum=0.99)

    return {
        "loop_vs_packed_equiv": eq.passed,
        "isolated_visibility_passed": clean,
        "joint_leak_detected": leaked,
        "final_loss": loss.item(),
    }


def run_multiview_workload(device: torch.device, *, steps: int = 2) -> dict[str, object]:
    """Workload 2: Multi-view learning with shared encoder, per-view SIGReg, and leak control."""
    torch.manual_seed(1)
    B, V, in_dim, D = 8, 3, 16, 24
    views = torch.randn(B, V, in_dim, device=device)
    shared_enc = nn.Sequential(
        nn.Linear(in_dim, D), nn.LayerNorm(D), nn.GELU(), nn.Linear(D, D)
    ).to(device)
    leaking_bn_enc = nn.Sequential(
        nn.Linear(in_dim, D), nn.BatchNorm1d(D), nn.GELU(), nn.Linear(D, D)
    ).to(device)
    sigreg = SIGReg(num_proj=64).to(device)
    opt = torch.optim.AdamW(shared_enc.parameters(), lr=1e-3)

    perturbed_views = views.clone()
    perturbed_views[:, 1] = torch.randn_like(views[:, 1])

    # Pooled BatchNorm mixes the views through its batch statistics.
    vis_clean = check_visibility(
        lambda x: shared_enc(x)[:, 0],
        (views,),
        (perturbed_views,),
        grad_input_index=0,
    )
    vis_bn_control = check_visibility(
        lambda x: leaking_bn_enc(x.reshape(B * V, in_dim)).reshape(B, V, D)[:, 0],
        (views,),
        (perturbed_views,),
        grad_input_index=0,
    )

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        z = shared_enc(views)  # (B, V, D)
        z_mean = z.mean(dim=1, keepdim=True)
        pred_loss = (z - z_mean).square().mean()
        reg_loss = sigreg(z)  # computes statistics along B independently per view v in V
        loss = pred_loss + 0.05 * reg_loss
        loss.backward()
        opt.step()

    return {
        "view_isolation_passed": vis_clean.passed,
        "pooled_bn_leak_detected": not vis_bn_control.passed,
        "final_loss": loss.item(),
    }


def run_action_workload(device: torch.device, *, steps: int = 2) -> dict[str, object]:
    """Workload 3: Action-conditioned causal prediction and branching futures sharing history."""
    torch.manual_seed(2)
    B, T, obs_dim, act_dim, D = 4, 5, 16, 4, 24
    obs = torch.randn(B, T, obs_dim, device=device)
    actions_a = torch.randn(B, T - 1, act_dim, device=device)
    actions_b = actions_a.clone()
    actions_b[:, 2:] = torch.randn_like(actions_b[:, 2:])
    rel = PredictionRelation(
        name="next_state", source="history", target="future",
        condition=actions_a, visibility="causal",
    )
    model = CustomCausalDynamics(obs_dim=obs_dim, act_dim=act_dim, latent_dim=D).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # Perturbing future obs[:, 2:] and actions[:, 2:] must leave predictions at steps 0..1 unchanged.
    obs_future_pert = obs.clone()
    obs_future_pert[:, 2:] = torch.randn_like(obs[:, 2:])

    def causal(visibility: str) -> bool:
        return check_visibility(
            lambda o, a: model.predict(model.encode(o[:, :-1]), a, visibility=visibility)[:, :2],
            (obs, rel.condition), (obs_future_pert, actions_b), grad_input_index=0,
        ).passed

    clean = causal(rel.visibility)
    leaked = not causal("full")
    with torch.no_grad():
        history = model.encode(obs[:, :-1])
        pred_a = model.predict(history, rel.condition, visibility=rel.visibility)
        pred_b = model.predict(history, actions_b, visibility=rel.visibility)
        branch_prefix_match = bool(
            torch.allclose(pred_a[:, :2], pred_b[:, :2], atol=1e-6, rtol=1e-5)
        )
        branch_future_diverged = not bool(
            torch.allclose(pred_a[:, 2:], pred_b[:, 2:], atol=1e-4, rtol=1e-4)
        )

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        z = model.encode(obs)
        pred = model.predict(z[:, :-1], rel.condition, visibility=rel.visibility)
        target = z[:, 1:]
        loss = F.mse_loss(pred, target.detach() if rel.stop_gradient_target else target)
        loss.backward()
        opt.step()

    return {
        "causal_visibility_passed": clean,
        "bidirectional_leak_detected": leaked,
        "branch_prefix_match": branch_prefix_match,
        "branch_future_diverged": branch_future_diverged,
        "final_loss": loss.item(),
    }


def main(argv: list[str] | None = None) -> dict[str, object]:
    p = argparse.ArgumentParser(description="Run CleanJepa 2.0 Milestone 1 reference workloads.")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--steps", type=int, default=2)
    args = p.parse_args(argv)
    if args.steps < 1:
        p.error("--steps must be positive")
    device = pick_device(args.device)

    summary: dict[str, object] = {
        "device": str(device),
        "masked": run_masked_workload(device, steps=args.steps),
        "multiview": run_multiview_workload(device, steps=args.steps),
        "action": run_action_workload(device, steps=args.steps),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
