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
    python examples/v2_express/workloads.py --device cuda --benchmark
"""

from __future__ import annotations

import argparse
import json
from statistics import median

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
            tokens = tokens.gather(1, indices.unsqueeze(-1).expand(-1, -1, tokens.size(-1)))
        return self.norm(tokens)


class CustomRelationPredictor(nn.Module):
    """Minimal user-supplied Transformer predictor driven by `visibility_attention_mask`."""

    def __init__(self, num_tokens: int, dim: int = 32, heads: int = 4, depth: int = 2) -> None:
        super().__init__()
        self.heads = heads
        self.pos = nn.Parameter(torch.randn(1, num_tokens, dim) * 0.02)
        self.mask_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "norm1": nn.LayerNorm(dim),
                        "qkv": nn.Linear(dim, 3 * dim),
                        "proj": nn.Linear(dim, dim),
                        "norm2": nn.LayerNorm(dim),
                        "mlp": nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim)),
                    }
                )
                for _ in range(depth)
            ]
        )
        self.out_norm = nn.LayerNorm(dim)

    def _run_blocks(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L, D = x.shape
        head_dim = D // self.heads
        for layer in self.layers:
            h = layer["norm1"](x)
            qkv = layer["qkv"](h).reshape(B, L, 3, self.heads, head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)  # each (B, H, L, Dh)
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            x = x + layer["proj"](attn.transpose(1, 2).reshape(B, L, D))
            x = x + layer["mlp"](layer["norm2"](x))
        return self.out_norm(x)

    def forward_single(
        self, ctx: torch.Tensor, ctx_idx: torch.Tensor, tgt_idx: torch.Tensor
    ) -> torch.Tensor:
        """Predict one `(B, Mt)` target block from `(B, Mc, D)` context -> `(B, Mt, D)`."""
        B, Mc, D = ctx.shape
        pos = self.pos.expand(B, -1, -1)
        c = ctx + pos.gather(1, ctx_idx.unsqueeze(-1).expand(-1, -1, D))
        t = self.mask_token + pos.gather(1, tgt_idx.unsqueeze(-1).expand(-1, -1, D))
        mask = visibility_attention_mask(Mc, tgt_idx.size(1), visibility="isolated", device=ctx.device)
        return self._run_blocks(torch.cat([c, t], dim=1), attn_mask=mask)[:, Mc:]

    def forward_packed(
        self, ctx: torch.Tensor, ctx_idx: torch.Tensor, tgt_blocks: torch.Tensor, *, visibility: str
    ) -> torch.Tensor:
        """Predict `(B, K, Mb)` packed target blocks with `"isolated"` or `"full"` visibility."""
        B, Mc, D = ctx.shape
        _, K, Mb = tgt_blocks.shape
        pos = self.pos.expand(B, -1, -1)
        c = ctx + pos.gather(1, ctx_idx.unsqueeze(-1).expand(-1, -1, D))
        flat_idx = tgt_blocks.reshape(B, K * Mb)
        t = self.mask_token + pos.gather(1, flat_idx.unsqueeze(-1).expand(-1, -1, D))
        mask = visibility_attention_mask(Mc, [Mb] * K, visibility=visibility, device=ctx.device)
        out = self._run_blocks(torch.cat([c, t], dim=1), attn_mask=mask)[:, Mc:]
        return out.reshape(B, K, Mb, D)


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

    def predict(self, z_hist: torch.Tensor, actions: torch.Tensor, *, causal: bool = True) -> torch.Tensor:
        """Predict next latent at each step from `(B, T, D)` history and `(B, T, A)` actions."""
        B, T, D = z_hist.shape
        x = z_hist + self.act_enc(actions)
        qkv = self.qkv(x).reshape(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        mask = visibility_attention_mask(0, T, visibility="causal" if causal else "full", device=x.device)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.norm(x + self.proj(attn.transpose(1, 2).reshape(B, T, D)))


def run_masked_workload(device: torch.device, *, steps: int = 2) -> dict[str, object]:
    """Workload 1: Masked prediction with custom encoder/predictor, visibility & batch equivalence."""
    torch.manual_seed(0)
    B, Mc, K, Mb, D = 4, 6, 3, 3, 32
    encoder = CustomPatchEncoder(img_size=16, patch_size=4, embed_dim=D).to(device)
    teacher = EMAEncoder(encoder)
    predictor = CustomRelationPredictor(encoder.num_patches, dim=D, heads=4, depth=2).to(device)
    opt = torch.optim.AdamW([*encoder.parameters(), *predictor.parameters()], lr=1e-3)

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
                stop_gradient_target=True,
            )
            for k in range(K)
        )
    )
    groups = graph.batch_groups()
    assert len(groups) == 1 and len(groups[0]) == K

    with torch.no_grad():
        teacher_tokens = teacher(images)
        targets = torch.stack(
            [
                teacher_tokens.gather(1, rel.target_indices.unsqueeze(-1).expand(-1, -1, D))
                for rel in groups[0]
            ],
            dim=1,
        )  # (B, K, Mb, D)

    # Check loop vs packed-isolated equivalence on output, loss, and parameter gradients.
    def _loop_step() -> tuple[torch.Tensor, torch.Tensor]:
        src = encoder(images, indices=ctx_idx)
        preds = torch.stack(
            [predictor.forward_single(src, rel.source_indices, rel.target_indices) for rel in groups[0]],
            dim=1,
        )
        return preds, F.smooth_l1_loss(preds, targets)

    def _packed_step() -> tuple[torch.Tensor, torch.Tensor]:
        src = encoder(images, indices=ctx_idx)
        preds = predictor.forward_packed(src, ctx_idx, tgt_blocks, visibility="isolated")
        return preds, F.smooth_l1_loss(preds, targets)

    eq = check_step_equivalence(_loop_step, _packed_step, [*encoder.parameters(), *predictor.parameters()])

    # Visibility check: perturbing block 1 must not change block 0 output or gradient w.r.t. src.
    src_detached = encoder(images, indices=ctx_idx).detach()
    perturbed_blocks = tgt_blocks.clone()
    perturbed_blocks[:, 1] = perm[:, Mc + K * Mb - Mb : Mc + K * Mb].flip(1)
    vis_isolated = check_visibility(
        lambda s, blks: predictor.forward_packed(s, ctx_idx, blks, visibility="isolated")[:, 0],
        (src_detached, tgt_blocks),
        (src_detached, perturbed_blocks),
        grad_input_index=0,
    )
    vis_joint_control = check_visibility(
        lambda s, blks: predictor.forward_packed(s, ctx_idx, blks, visibility="full")[:, 0],
        (src_detached, tgt_blocks),
        (src_detached, perturbed_blocks),
        grad_input_index=0,
    )

    # Run explicit training steps with EMA update.
    losses: list[float] = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        _, loss = _packed_step()
        loss.backward()
        opt.step()
        teacher.update(encoder, momentum=0.99)
        losses.append(float(loss.item()))

    return {
        "batch_group_sizes": [len(g) for g in groups],
        "loop_vs_packed_equiv": eq.passed,
        "isolated_visibility_passed": vis_isolated.passed,
        "joint_leak_detected": not vis_joint_control.passed,
        "final_loss": losses[-1],
    }


def run_multiview_workload(device: torch.device, *, steps: int = 2) -> dict[str, object]:
    """Workload 2: Multi-view learning with shared encoder, per-view SIGReg, and leak control."""
    torch.manual_seed(1)
    B, V, in_dim, D = 8, 3, 16, 24
    views = torch.randn(B, V, in_dim, device=device)

    graph = PredictionGraph(
        tuple(
            PredictionRelation(
                name=f"view_{v}_to_mean",
                source=f"view_{v}",
                target="view_mean",
                group="views",
                visibility="isolated",
                stop_gradient_target=False,
            )
            for v in range(V)
        )
    )
    shared_enc = nn.Sequential(nn.Linear(in_dim, D), nn.LayerNorm(D), nn.GELU(), nn.Linear(D, D)).to(device)
    leaking_bn_enc = nn.Sequential(nn.Linear(in_dim, D), nn.BatchNorm1d(D), nn.GELU(), nn.Linear(D, D)).to(device)
    sigreg = SIGReg(num_proj=64).to(device)
    opt = torch.optim.AdamW(shared_enc.parameters(), lr=1e-3)

    perturbed_views = views.clone()
    perturbed_views[:, 1] = torch.randn_like(views[:, 1])

    # LayerNorm encoder keeps each view strictly isolated; pooled BatchNorm across (B*V) leaks across views.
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

    losses: list[float] = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        z = shared_enc(views)  # (B, V, D)
        z_mean = z.mean(dim=1, keepdim=True)
        pred_loss = (z - z_mean).square().mean()
        reg_loss = sigreg(z)  # computes statistics along B independently per view v in V
        loss = pred_loss + 0.05 * reg_loss
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    return {
        "num_relations": len(graph.relations),
        "view_isolation_passed": vis_clean.passed,
        "pooled_bn_leak_detected": not vis_bn_control.passed,
        "final_loss": losses[-1],
    }


def run_action_workload(device: torch.device, *, steps: int = 2) -> dict[str, object]:
    """Workload 3: Action-conditioned causal prediction and branching futures sharing history."""
    torch.manual_seed(2)
    B, T, obs_dim, act_dim, D = 4, 5, 16, 4, 24
    obs = torch.randn(B, T, obs_dim, device=device)
    actions_a = torch.randn(B, T - 1, act_dim, device=device)
    actions_b = actions_a.clone()
    actions_b[:, 2:] = torch.randn_like(actions_b[:, 2:])

    graph = PredictionGraph(
        (
            PredictionRelation(
                name="branch_a",
                source="obs_history",
                target="future_a",
                condition=actions_a,
                group="rollout",
                visibility="causal",
                stop_gradient_target=True,
            ),
            PredictionRelation(
                name="branch_b",
                source="obs_history",
                target="future_b",
                condition=actions_b,
                group="rollout",
                visibility="causal",
                stop_gradient_target=True,
            ),
        )
    )
    model = CustomCausalDynamics(obs_dim=obs_dim, act_dim=act_dim, latent_dim=D).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # Perturbing future obs[:, 2:] and actions[:, 2:] must leave predictions at steps 0..1 unchanged.
    obs_future_pert = obs.clone()
    obs_future_pert[:, 2:] = torch.randn_like(obs[:, 2:])
    vis_causal = check_visibility(
        lambda o, a: model.predict(model.encode(o[:, :-1]), a, causal=True)[:, :2],
        (obs, actions_a),
        (obs_future_pert, actions_b),
        grad_input_index=0,
    )
    vis_bidir_control = check_visibility(
        lambda o, a: model.predict(model.encode(o[:, :-1]), a, causal=False)[:, :2],
        (obs, actions_a),
        (obs_future_pert, actions_b),
        grad_input_index=0,
    )

    # Branching futures share the encoded history and agree exactly before the action divergence.
    with torch.no_grad():
        z_hist = model.encode(obs[:, :-1])
        pred_a = model.predict(z_hist, graph.by_name("branch_a").condition, causal=True)
        pred_b = model.predict(z_hist, graph.by_name("branch_b").condition, causal=True)
        branch_prefix_match = bool(torch.allclose(pred_a[:, :2], pred_b[:, :2], atol=1e-6, rtol=1e-5))
        branch_future_diverged = not bool(torch.allclose(pred_a[:, 2:], pred_b[:, 2:], atol=1e-4, rtol=1e-4))

    losses: list[float] = []
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        z = model.encode(obs)
        pred = model.predict(z[:, :-1], actions_a, causal=True)
        loss = F.mse_loss(pred, z[:, 1:].detach())
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    return {
        "batch_group_sizes": [len(g) for g in graph.batch_groups()],
        "causal_visibility_passed": vis_causal.passed,
        "bidirectional_leak_detected": not vis_bidir_control.passed,
        "branch_prefix_match": branch_prefix_match,
        "branch_future_diverged": branch_future_diverged,
        "final_loss": losses[-1],
    }


def benchmark_masked_execution(device: torch.device, *, repeats: int = 20) -> dict[str, float]:
    """Compare explicit loop vs packed-isolated execution time on `device` at matched output."""
    torch.manual_seed(0)
    B, Mc, K, Mb, D = 16, 16, 4, 8, 64
    encoder = CustomPatchEncoder(img_size=32, patch_size=4, embed_dim=D).to(device)
    predictor = CustomRelationPredictor(encoder.num_patches, dim=D, heads=4, depth=3).to(device)
    images = torch.randn(B, 3, 32, 32, device=device)
    perm = torch.stack([torch.randperm(encoder.num_patches, device=device) for _ in range(B)])
    ctx_idx = perm[:, :Mc]
    tgt_blocks = perm[:, Mc : Mc + K * Mb].reshape(B, K, Mb)
    targets = torch.randn(B, K, Mb, D, device=device)

    def _run_mode(mode: str) -> None:
        encoder.zero_grad(set_to_none=True)
        predictor.zero_grad(set_to_none=True)
        src = encoder(images, indices=ctx_idx)
        if mode == "loop":
            preds = torch.stack([predictor.forward_single(src, ctx_idx, tgt_blocks[:, k]) for k in range(K)], dim=1)
        else:
            preds = predictor.forward_packed(src, ctx_idx, tgt_blocks, visibility="isolated")
        F.smooth_l1_loss(preds, targets).backward()

    # Verify equivalence before timing.
    eq = check_step_equivalence(
        lambda: (
            out := torch.stack(
                [predictor.forward_single(encoder(images, indices=ctx_idx), ctx_idx, tgt_blocks[:, k]) for k in range(K)],
                dim=1,
            ),
            F.smooth_l1_loss(out, targets),
        ),
        lambda: (
            out := predictor.forward_packed(encoder(images, indices=ctx_idx), ctx_idx, tgt_blocks, visibility="isolated"),
            F.smooth_l1_loss(out, targets),
        ),
        [*encoder.parameters(), *predictor.parameters()],
    )
    assert eq.passed, f"Execution paths diverged: {eq}"

    timings: dict[str, list[float]] = {"loop": [], "packed": []}
    for mode in ("loop", "packed"):
        for _ in range(3):
            _run_mode(mode)
    if device.type == "cuda":
        torch.cuda.synchronize()
        for i in range(repeats):
            order = ("loop", "packed") if i % 2 == 0 else ("packed", "loop")
            for mode in order:
                start = torch.cuda.Event(enable_timing=True)
                stop = torch.cuda.Event(enable_timing=True)
                start.record()
                _run_mode(mode)
                stop.record()
                stop.synchronize()
                timings[mode].append(start.elapsed_time(stop))
    else:
        import time

        for i in range(repeats):
            order = ("loop", "packed") if i % 2 == 0 else ("packed", "loop")
            for mode in order:
                t0 = time.perf_counter()
                _run_mode(mode)
                timings[mode].append((time.perf_counter() - t0) * 1000.0)

    loop_ms = median(timings["loop"])
    packed_ms = median(timings["packed"])
    return {
        "loop_ms": round(loop_ms, 4),
        "packed_ms": round(packed_ms, 4),
        "speedup": round(loop_ms / max(packed_ms, 1e-9), 4),
        "max_grad_delta": eq.max_grad_delta,
    }


def main(argv: list[str] | None = None) -> dict[str, object]:
    p = argparse.ArgumentParser(description="Run CleanJepa 2.0 Milestone 1 reference workloads.")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--benchmark", action="store_true")
    args = p.parse_args(argv)
    device = pick_device() if args.device == "auto" else torch.device(args.device)

    summary: dict[str, object] = {
        "device": str(device),
        "masked": run_masked_workload(device, steps=args.steps),
        "multiview": run_multiview_workload(device, steps=args.steps),
        "action": run_action_workload(device, steps=args.steps),
    }
    if args.benchmark:
        summary["benchmark_masked"] = benchmark_masked_execution(device)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
