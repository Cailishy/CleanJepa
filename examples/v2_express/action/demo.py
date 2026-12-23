"""Action-conditioned causal prediction and branching futures with user modules (CleanJepa 2.0).

Custom `ActionDynamics` wrapping native `TransformerBlock`s with `execute_branch_transformer`
for shared-prefix causal rollouts from one `PredictionGraph`.
Dependencies: core CleanJepa (`torch`) only.
Run: python examples/v2_express/action/demo.py --device cpu --steps 2
"""

from __future__ import annotations

import argparse
import json

import torch
import torch.nn.functional as F
from torch import nn

import cleanjepa as cj
from cleanjepa.models.vit import TransformerBlock


class ActionDynamics(nn.Module):
    """User action-conditioned causal dynamics model using native `TransformerBlock`s."""

    def __init__(
        self, obs_dim: int = 16, act_dim: int = 4, dim: int = 24,
        max_steps: int = 4, heads: int = 4, depth: int = 2,
    ) -> None:
        super().__init__()
        self.obs_enc = nn.Sequential(nn.Linear(obs_dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.act_enc = nn.Linear(act_dim, dim)
        self.pos = nn.Parameter(torch.randn(1, max_steps, dim) * 0.02)
        self.blocks = nn.ModuleList(TransformerBlock(dim, heads, 2.0) for _ in range(depth))
        self.out_norm = nn.LayerNorm(dim)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode observations independently per timestep: `(B, T, obs_dim) -> (B, T, D)`."""
        return self.obs_enc(obs)

    def predict(self, z: torch.Tensor, act: torch.Tensor, *, visibility: str) -> torch.Tensor:
        """Predict next latents `(B, T, D)` from history `(B, T, D)` and actions `(B, T, A)`."""
        T = z.size(1)
        x = z + self.act_enc(act) + self.pos[:, :T]  # (B, T, D)
        mask = cj.visibility_attention_mask(0, T, visibility=visibility, device=x.device)
        for blk in self.blocks:
            x = blk(x, attn_mask=mask)
        return self.out_norm(x)

    def predict_branches(
        self, z_prefix: torch.Tensor, act_prefix: torch.Tensor,
        z_branches: torch.Tensor, act_branches: torch.Tensor, *, plan: cj.ExecutionPlan,
    ) -> torch.Tensor:
        """Predict `K` future branches `(B, K, T_b, D)` sharing prefix `(B, T_p, D)`."""
        T_p, T_b = z_prefix.size(1), z_branches.size(2)
        xp = z_prefix + self.act_enc(act_prefix) + self.pos[:, :T_p]  # (B, T_p, D)
        xb = z_branches + self.act_enc(act_branches) + self.pos[:, None, T_p : T_p + T_b]
        return cj.execute_branch_transformer(self.blocks, xp, xb, plan=plan, norm=self.out_norm)


def build_action_graph(actions_a: torch.Tensor, actions_b: torch.Tensor) -> cj.PredictionGraph:
    """Declare two causal rollout branches sharing an observation history prefix."""
    pairs = (("branch_a", actions_a), ("branch_b", actions_b))
    return cj.PredictionGraph(tuple(cj.PredictionRelation(
        name, "history", "future", condition=act, group="rollouts",
        visibility="causal", stop_gradient_target=True) for name, act in pairs))


def run_action(device: torch.device, *, steps: int = 2) -> dict[str, object]:
    """Train causal dynamics from one `PredictionGraph` and evaluate branching futures."""
    if steps < 1:
        raise ValueError(f"steps must be positive, got {steps}.")
    torch.manual_seed(2)
    B, T, prefix_len, obs_dim, act_dim, D = 4, 5, 2, 16, 4, 24
    obs = torch.randn(B, T, obs_dim, device=device)  # (B, T, obs_dim)
    actions_a = torch.randn(B, T - 1, act_dim, device=device)  # (B, T - 1, A)
    actions_b = actions_a.clone()
    actions_b[:, prefix_len:] = torch.randn_like(actions_b[:, prefix_len:])
    (plan,) = cj.plan_execution(build_action_graph(actions_a, actions_b))
    branch_conds = [r.condition for r in plan.relations if r.condition is not None]
    step_cond = branch_conds[0]  # (B, T - 1, A)

    model = ActionDynamics(obs_dim, act_dim, D, max_steps=T - 1, depth=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        z = model.encode(obs)  # (B, T, D)
        pred = model.predict(z[:, :-1], step_cond, visibility=plan.visibility)  # (B, T - 1, D)
        target = cj.resolve_target(z[:, 1:], stop_gradient=plan.stop_gradient_target)
        loss = F.mse_loss(pred, target)
        loss.backward()
        opt.step()

    with torch.no_grad():
        z_hist = model.encode(obs[:, :-1])  # (B, T - 1, D)
        prefix_acts = step_cond[:, :prefix_len]  # (B, T_p, A)
        br_acts = torch.stack([c[:, prefix_len:] for c in branch_conds], dim=1)  # (B, K, T_b, A)
        z_br = z_hist[:, prefix_len:].unsqueeze(1).expand(-1, len(branch_conds), -1, -1)
        br_pred = model.predict_branches(
            z_hist[:, :prefix_len], prefix_acts, z_br, br_acts, plan=plan
        )
        branch_diff = float((br_pred[:, 0] - br_pred[:, 1]).abs().max().item())
    return {
        "device": str(device), "plan_strategy": plan.strategy,
        "branch_max_diff": round(branch_diff, 6), "final_loss": float(loss.item()),
    }


def main(argv: list[str] | None = None) -> dict[str, object]:
    """CLI entry point for the action-conditioned prediction showcase."""
    p = argparse.ArgumentParser(description="CleanJepa 2.0 action-conditioned showcase.")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--steps", type=int, default=2)
    args = p.parse_args(argv)
    if args.steps < 1:
        p.error("--steps must be positive")
    out = run_action(cj.pick_device(args.device), steps=args.steps)
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()
