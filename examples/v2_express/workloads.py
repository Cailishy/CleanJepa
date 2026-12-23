"""CleanJepa 2.0 Milestone 1 ("Express"): minimal reference loops for three JEPA workloads
plus a zero-library-edit custom JEPA litmus test.

Demonstrates how Layer 1–2 primitives (`PredictionRelation`, `PredictionGraph`, `plan_execution`,
`execute_branch_transformer`, `shared_prefix_sdpa`, `encode_once_and_gather`, `gather_tokens`,
`reduce_stat_axes`, `estimate_plan_cost`, `check_visibility`, `check_step_equivalence`, and
`prediction_residuals`) work with ordinary PyTorch tensors and user-supplied modules:

1. **Masked prediction**: shared image context predicting `K` isolated target blocks via
   `plan_execution`, `encode_once_and_gather`, and `execute_branch_transformer`; checks loop vs
   shared-prefix equivalence and catches cross-target leakage in a control.
2. **Multi-view learning**: shared encoder with explicit `stat_axes=(0,)` enforced through
   `reduce_stat_axes`; verifies view isolation and detects cross-view BatchNorm leakage.
3. **Action-conditioned prediction**: causal temporal prediction and branching futures sharing a
   latent history prefix via `shared_prefix_sdpa`; checks future-perturbation invariance, detects
   bidirectional leakage, and verifies loop vs shared-prefix equivalence.
4. **Custom unknown JEPA litmus test** (`run_custom_unknown_jepa`): a brand-new user encoder,
   custom pre-norm Transformer block, custom loss, and explicit training loop using every Layer 1–2
   primitive with zero library edits.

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
    ExecutionPlan,
    PredictionGraph,
    PredictionRelation,
    SIGReg,
    check_step_equivalence,
    check_visibility,
    encode_once_and_gather,
    estimate_plan_cost,
    execute_branch_transformer,
    gather_tokens,
    pick_device,
    plan_execution,
    prediction_residuals,
    reduce_stat_axes,
    shared_prefix_sdpa,
    visibility_attention_mask,
)
from cleanjepa.models.vit import TransformerBlock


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
            tokens = gather_tokens(tokens, indices)
        return self.norm(tokens)


class CustomRelationPredictor(nn.Module):
    """Minimal user-supplied Transformer predictor delegating execution to `execute_branch_transformer`."""

    def __init__(self, num_tokens: int, dim: int = 32, heads: int = 4, depth: int = 2) -> None:
        super().__init__()
        self.pos = nn.Parameter(torch.randn(1, num_tokens, dim) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.layers = nn.ModuleList(
            TransformerBlock(dim, heads, mlp_ratio=2) for _ in range(depth)
        )
        self.out_norm = nn.LayerNorm(dim)

    def forward(
        self,
        ctx: torch.Tensor,
        ctx_idx: torch.Tensor,
        tgt_blocks: torch.Tensor,
        *,
        visibility: str = "isolated",
        plan: ExecutionPlan | None = None,
    ) -> torch.Tensor:
        """Predict `(B, K, Mb)` target blocks via `execute_branch_transformer`."""
        B = ctx.size(0)
        pos = self.pos.expand(B, -1, -1)
        c = ctx + gather_tokens(pos, ctx_idx)  # (B, Mc, D)
        t = self.mask_token + gather_tokens(pos, tgt_blocks)  # (B, K, Mb, D)
        return execute_branch_transformer(
            self.layers,
            c,
            t,
            visibility=visibility,
            plan=plan,
            norm=self.out_norm,
        )


class CustomCausalDynamics(nn.Module):
    """Minimal user-supplied causal action-conditioned predictor with `shared_prefix_sdpa` branching."""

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

    def predict_branches(
        self,
        z_prefix: torch.Tensor,
        act_prefix: torch.Tensor,
        z_branches: torch.Tensor,
        act_branches: torch.Tensor,
    ) -> torch.Tensor:
        """Predict `K` causal future branches `(B, K, T_b, D)` sharing prefix `(B, T_p, D)`."""
        B, T_p, D = z_prefix.shape
        _, K, T_b, _ = z_branches.shape
        dh = D // self.heads
        xp = z_prefix + self.act_enc(act_prefix)
        xb = z_branches + self.act_enc(act_branches)
        q_p, k_p, v_p = self.qkv(xp).reshape(B, T_p, 3, self.heads, dh).permute(2, 0, 3, 1, 4).unbind(0)
        q_b, k_b, v_b = (
            self.qkv(xb).reshape(B, K, T_b, 3, self.heads, dh).permute(3, 0, 1, 4, 2, 5).unbind(0)
        )
        _, attn_b = shared_prefix_sdpa(
            q_p, k_p, v_p, q_b, k_b, v_b, causal_prefix=True, causal_branches=True
        )
        return self.norm(xb + self.proj(attn_b.transpose(2, 3).reshape(B, K, T_b, D)))


def run_masked_workload(device: torch.device, *, steps: int = 2) -> dict[str, object]:
    """Workload 1: Masked prediction via `plan_execution`, `encode_once_and_gather`, and shared prefix."""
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
                context_reads_target=False,
                stop_gradient_target=True,
            )
            for k in range(K)
        )
    )
    (plan,) = plan_execution(graph)
    rel = plan.relations[0]
    blocks = torch.stack([r.target_indices for r in plan.relations], dim=1)

    def encode_step() -> tuple[torch.Tensor, torch.Tensor]:
        materialized = encode_once_and_gather(
            {"context": encoder, "teacher": teacher},
            {"context": images, "teacher": images},
            graph,
        )
        src = materialized[rel.name][0]
        tgts = torch.stack([materialized[r.name][1] for r in plan.relations], dim=1)
        return src, tgts

    def loop_step() -> tuple[torch.Tensor, torch.Tensor]:
        src, tgts = encode_step()
        outputs = [
            predictor(src, r.source_indices, r.target_indices[:, None], visibility=r.visibility)
            for r in plan.relations
        ]
        pred = torch.cat(outputs, dim=1)
        return pred, F.smooth_l1_loss(pred, tgts)

    def shared_prefix_step() -> tuple[torch.Tensor, torch.Tensor]:
        src, tgts = encode_step()
        pred = predictor(src, rel.source_indices, blocks, plan=plan)
        return pred, F.smooth_l1_loss(pred, tgts)

    eq = check_step_equivalence(loop_step, shared_prefix_step, params)
    src = encoder(images, rel.source_indices).detach()
    perturbed = blocks.clone()
    perturbed[:, 1] = blocks[:, 2].flip(1)

    def isolated(visibility: str) -> bool:
        return check_visibility(
            lambda s, b: predictor(s, rel.source_indices, b, visibility=visibility)[:, 0],
            (src, blocks),
            (src, perturbed),
            grad_input_index=0,
        ).passed

    clean = isolated(plan.visibility)
    leaked = not isolated("full")
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        _, loss = shared_prefix_step()
        loss.backward()
        opt.step()
        teacher.update(encoder, momentum=0.99)

    return {
        "plan_strategy": plan.strategy,
        "loop_vs_packed_equiv": eq.passed,
        "isolated_visibility_passed": clean,
        "joint_leak_detected": leaked,
        "final_loss": loss.item(),
    }


def run_multiview_workload(device: torch.device, *, steps: int = 2) -> dict[str, object]:
    """Workload 2: Multi-view learning with `reduce_stat_axes` from `PredictionRelation.stat_axes`."""
    torch.manual_seed(1)
    B, V, in_dim, D = 8, 3, 16, 24
    views = torch.randn(B, V, in_dim, device=device)
    rel = PredictionRelation(
        name="multiview_anchor",
        source="views",
        target="views",
        visibility="isolated",
        stop_gradient_target=False,
        stat_axes=(0,),
    )
    assert rel.stat_axes is not None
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
        # Statistics are computed strictly along rel.stat_axes=(0,), keeping views independent.
        reg_loss = reduce_stat_axes(z, rel.stat_axes, sigreg)
        loss = pred_loss + 0.05 * reg_loss
        loss.backward()
        opt.step()

    return {
        "view_isolation_passed": vis_clean.passed,
        "pooled_bn_leak_detected": not vis_bn_control.passed,
        "final_loss": loss.item(),
    }


def run_action_workload(device: torch.device, *, steps: int = 2) -> dict[str, object]:
    """Workload 3: Action-conditioned causal prediction and `shared_prefix_sdpa` branching futures."""
    torch.manual_seed(2)
    B, T, obs_dim, act_dim, D = 4, 5, 16, 4, 24
    obs = torch.randn(B, T, obs_dim, device=device)
    actions_a = torch.randn(B, T - 1, act_dim, device=device)
    actions_b = actions_a.clone()
    actions_b[:, 2:] = torch.randn_like(actions_b[:, 2:])
    rel = PredictionRelation(
        name="next_state",
        source="history",
        target="future",
        condition=actions_a,
        visibility="causal",
    )
    model = CustomCausalDynamics(obs_dim=obs_dim, act_dim=act_dim, latent_dim=D).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # Perturbing future obs[:, 2:] and actions[:, 2:] must leave predictions at steps 0..1 unchanged.
    obs_future_pert = obs.clone()
    obs_future_pert[:, 2:] = torch.randn_like(obs[:, 2:])

    def causal(visibility: str) -> bool:
        return check_visibility(
            lambda o, a: model.predict(model.encode(o[:, :-1]), a, visibility=visibility)[:, :2],
            (obs, rel.condition),
            (obs_future_pert, actions_b),
            grad_input_index=0,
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

    # Verify shared-prefix branching equivalence vs K separate full causal passes.
    branch_acts = torch.stack([actions_a[:, 2:], actions_b[:, 2:]], dim=1)  # (B, K=2, 2, A)
    branch_targets = torch.randn(B, 2, 2, D, device=device)

    def branch_loop() -> tuple[torch.Tensor, torch.Tensor]:
        z_hist = model.encode(obs[:, :-1])
        outs = [
            model.predict(z_hist, torch.cat([actions_a[:, :2], branch_acts[:, k]], dim=1), visibility="causal")[:, 2:]
            for k in range(2)
        ]
        pred = torch.stack(outs, dim=1)
        return pred, F.mse_loss(pred, branch_targets)

    def branch_shared() -> tuple[torch.Tensor, torch.Tensor]:
        z_hist = model.encode(obs[:, :-1])
        z_branches = z_hist[:, 2:].unsqueeze(1).expand(-1, 2, -1, -1)
        pred = model.predict_branches(z_hist[:, :2], actions_a[:, :2], z_branches, branch_acts)
        return pred, F.mse_loss(pred, branch_targets)

    branch_eq = check_step_equivalence(branch_loop, branch_shared, list(model.parameters()))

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
        "shared_prefix_branch_equiv": branch_eq.passed,
        "final_loss": loss.item(),
    }


class _UserPreNormBlock(nn.Module):
    """Plain user-authored pre-norm Transformer block (does NOT inherit from CleanJepa)."""

    def __init__(self, dim: int, heads: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .reshape(B, L, 3, self.heads, D // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.proj(attn.transpose(1, 2).reshape(B, L, D))
        return x + self.mlp(self.norm2(x))


def run_custom_unknown_jepa(device: torch.device, *, steps: int = 2) -> dict[str, object]:
    """Section 6 Litmus Test: a brand-new user JEPA gets all Layer 1-2 capabilities with zero edits.

    Brings a user-written token encoder, a user-written pre-norm Transformer block, a custom
    Huber + SIGReg loss, and an explicit training loop, then declares a `PredictionGraph` to get
    `plan_execution`, `encode_once_and_gather`, `execute_branch_transformer`, `reduce_stat_axes`,
    `estimate_plan_cost`, `check_visibility`, `check_step_equivalence`, and `prediction_residuals`.
    """
    torch.manual_seed(7)
    B, N, Mc, K, Mb, in_dim, D = 6, 20, 8, 3, 4, 12, 32

    # User-supplied encoder (arbitrary token modality, e.g. sensor/graph tokens).
    user_encoder = nn.Sequential(
        nn.Linear(in_dim, D), nn.LayerNorm(D), nn.GELU(), nn.Linear(D, D)
    ).to(device)
    teacher = EMAEncoder(user_encoder)
    user_blocks = nn.ModuleList(_UserPreNormBlock(D, heads=4) for _ in range(2)).to(device)
    pos_embed = nn.Parameter(torch.randn(1, N, D, device=device) * 0.02)
    query_token = nn.Parameter(torch.randn(1, 1, D, device=device) * 0.02)
    out_norm = nn.LayerNorm(D).to(device)
    reg = SIGReg(num_proj=64).to(device)

    params = [*user_encoder.parameters(), *user_blocks.parameters(), *out_norm.parameters(), pos_embed, query_token]
    opt = torch.optim.AdamW(params, lr=2e-3)

    tokens = torch.randn(B, N, in_dim, device=device)
    perm = torch.stack([torch.randperm(N, device=device) for _ in range(B)])
    ctx_idx = perm[:, :Mc]
    tgt_blocks = perm[:, Mc : Mc + K * Mb].reshape(B, K, Mb)

    graph = PredictionGraph(
        tuple(
            PredictionRelation(
                name=f"region_{k}",
                source="sensor",
                target="teacher",
                source_indices=ctx_idx,
                target_indices=tgt_blocks[:, k],
                group="regions",
                visibility="isolated",
                context_reads_target=False,
                stop_gradient_target=True,
                stat_axes=(0,),
            )
            for k in range(K)
        )
    )
    (plan,) = plan_execution(graph)
    assert plan.stat_axes is not None
    plan_cost = estimate_plan_cost(
        plan, batch_size=B, prefix_len=Mc, branch_len=Mb, dim=D, depth=len(user_blocks), mlp_ratio=2.0
    )

    def _predict_with(
        ctx_tok: torch.Tensor, blocks_idx: torch.Tensor, *, visibility: str | None = None
    ) -> torch.Tensor:
        pos = pos_embed.expand(B, -1, -1)
        prefix = ctx_tok + gather_tokens(pos, ctx_idx)
        queries = query_token + gather_tokens(pos, blocks_idx)
        if visibility is None:
            return execute_branch_transformer(user_blocks, prefix, queries, plan=plan, norm=out_norm)
        return execute_branch_transformer(
            user_blocks, prefix, queries, visibility=visibility, norm=out_norm
        )

    def _ref_loop_step() -> tuple[torch.Tensor, torch.Tensor]:
        data = encode_once_and_gather(
            {"sensor": user_encoder, "teacher": teacher},
            {"sensor": tokens, "teacher": tokens},
            graph,
        )
        ctx_tok = data[plan.relations[0].name][0]
        pos = pos_embed.expand(B, -1, -1)
        prefix = ctx_tok + gather_tokens(pos, ctx_idx)
        mask = visibility_attention_mask(Mc, Mb, visibility=plan.visibility, device=device)
        preds = []
        tgts = []
        for rel in plan.relations:
            assert rel.target_indices is not None
            q_k = query_token + gather_tokens(pos, rel.target_indices)
            x = torch.cat([prefix, q_k], dim=1)
            for blk in user_blocks:
                x = blk(x, attn_mask=mask)
            preds.append(out_norm(x[:, Mc:]))
            tgts.append(data[rel.name][1])
        pred = torch.stack(preds, dim=1)
        tgt = torch.stack(tgts, dim=1)
        return pred, F.huber_loss(pred, tgt)

    def _planned_step() -> tuple[torch.Tensor, torch.Tensor]:
        data = encode_once_and_gather(
            {"sensor": user_encoder, "teacher": teacher},
            {"sensor": tokens, "teacher": tokens},
            graph,
        )
        ctx_tok = data[plan.relations[0].name][0]
        pred = _predict_with(ctx_tok, tgt_blocks)
        tgt = torch.stack([data[r.name][1] for r in plan.relations], dim=1)
        return pred, F.huber_loss(pred, tgt)

    eq = check_step_equivalence(_ref_loop_step, _planned_step, params)
    ctx_probe = user_encoder(tokens)
    ctx_probe = gather_tokens(ctx_probe, ctx_idx).detach()
    perturbed = tgt_blocks.clone()
    perturbed[:, 1] = tgt_blocks[:, 2].flip(1)

    vis_clean = check_visibility(
        lambda c, b: _predict_with(c, b)[:, 0],
        (ctx_probe, tgt_blocks),
        (ctx_probe, perturbed),
        grad_input_index=0,
    )
    vis_leak = check_visibility(
        lambda c, b: _predict_with(c, b, visibility="full")[:, 0],
        (ctx_probe, tgt_blocks),
        (ctx_probe, perturbed),
        grad_input_index=0,
    )

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        data = encode_once_and_gather(
            {"sensor": user_encoder, "teacher": teacher},
            {"sensor": tokens, "teacher": tokens},
            graph,
        )
        ctx_tok = data[plan.relations[0].name][0]
        pred = _predict_with(ctx_tok, tgt_blocks)
        tgt = torch.stack([data[r.name][1] for r in plan.relations], dim=1)
        pred_loss = F.huber_loss(pred, tgt)
        reg_loss = reduce_stat_axes(ctx_tok, plan.stat_axes, reg)
        loss = pred_loss + 0.05 * reg_loss
        loss.backward()
        opt.step()
        teacher.update(user_encoder, momentum=0.99)

    with torch.no_grad():
        res = prediction_residuals(pred, tgt, group_dim=1)

    return {
        "plan_strategy": plan.strategy,
        "can_share_prefix": plan.can_share_prefix,
        "loop_vs_planned_equiv": eq.passed,
        "isolated_visibility_passed": vis_clean.passed,
        "joint_leak_detected": not vis_leak.passed,
        "plan_forward_mflops": round(plan_cost.forward_flops / 1e6, 4),
        "nmse": float(res["nmse_mean"].item()),
        "r2": float(res["r2_mean"].item()),
        "target_var": float(res["target_var_mean"].item()),
        "final_loss": float(loss.item()),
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
        "custom_unknown_jepa": run_custom_unknown_jepa(device, steps=args.steps),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
