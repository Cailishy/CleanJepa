"""LeWAM's goal-reaching planner: policy proposals refined by gradient descent through the dynamics.

From LeWAM (Fu et al. 2026, "LeWAM: End-to-End World and Action Modeling with JEPAs"), the official
`plan_mode=grad` with `grad_all_k=true`, its default evaluation planner. Each replan:

1. Sample `num_proposals` plans from LeWAM's own goal-conditioned policy, imagining each one
   autoregressively: at every model step the policy proposes an action chunk on the imagined
   history, the dynamics predict the next latent from its first `frameskip` actions, and that latent
   slides into the history.
2. Score each plan by the mean squared distance of the imagined latent at the goal step to the goal
   latent.
3. Refine every proposal with `grad_steps` Adam steps on the actions through the differentiable
   dynamics rollout (flow noise fixed), with an optional trust region to the proposal, gradient-norm
   clipping, and action clipping, and return the cheapest plan seen.

With `grad_steps=0` this is best-of-K policy sampling; with `num_proposals=1` as well, the reactive
policy. The goal step is `steps_to_goal` (known goal horizon, decreasing as actions are executed),
clamped to the planning horizon; without it the last imagined step is scored.
"""

from __future__ import annotations

import torch

from cleanjepa.models.lewam import LeWAM
from cleanjepa.utils import eval_mode


class LeWAMPlanner:
    """Policy-proposal gradient planner for a trained `LeWAM` with dynamics (`num_states_pred > 0`).

    Args:
        model: Trained LeWAM; `goal_type` "none" or "sampled" (a "terminal" policy cannot be conditioned
            on intermediate goal horizons).
        horizon: Model steps imagined per plan (the official `rollout_steps`).
        num_proposals: Policy samples per replan.
        grad_steps: Adam steps on the plans (0: best of the policy samples).
        lr: Adam learning rate.
        grad_clip: Gradient-norm clip of the plans (0: off).
        trust_region: Weight of `||plan - proposal||^2` in the refinement loss (0: off).
        action_clip: Bound on the normalized actions during refinement (0: off).
        h_max: Goal-horizon normalizer the policy was trained with (the recipe's `--h-max`).
        generator: RNG for every flow-noise draw; it carries over between replans (None: global RNG).
    """

    def __init__(
        self,
        model: LeWAM,
        horizon: int = 5,
        num_proposals: int = 32,
        grad_steps: int = 5,
        lr: float = 0.05,
        grad_clip: float = 10.0,
        trust_region: float = 0.0,
        action_clip: float = 3.0,
        h_max: int = 10,
        generator: torch.Generator | None = None,
    ):
        if model.num_states_pred < 1:
            raise ValueError("Planning needs a LeWAM with dynamics (num_states_pred >= 1).")
        if model.goal_type == "terminal":
            raise ValueError('goal_type="terminal" checkpoints are goal-conditioned behavior cloning, not planned.')
        self.model, self.horizon, self.num_proposals = model, horizon, num_proposals
        self.grad_steps, self.lr, self.grad_clip = grad_steps, lr, grad_clip
        self.trust_region, self.action_clip, self.h_max = trust_region, action_clip, h_max
        self.generator = generator

    def plan(
        self,
        init_pixels: torch.Tensor,
        goal_pixels: torch.Tensor,
        action_dim: int | None = None,
        past_actions: torch.Tensor | None = None,
        history_pad: torch.Tensor | None = None,
        steps_to_goal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Plan from a frame history to a goal frame.

        Args:
            init_pixels: (B, H, C, H_img, W_img) normalized history frames, oldest first.
            goal_pixels: (B, 1, C, H_img, W_img) normalized goal frame.
            action_dim: Unused (the model fixes it); kept for the shared `plan` signature.
            past_actions: Unused (LeWAM's history carries no actions).
            history_pad: (B, H) bool, True for history frames that precede the episode (None: none).
            steps_to_goal: (B,) model steps left to the goal (None: score the last imagined step).

        Returns:
            (B, T, frameskip * A) normalized actions, one row per model step, T <= horizon.
        """
        with torch.inference_mode(False), eval_mode(self.model):
            with torch.no_grad():
                B = init_pixels.shape[0]
                history = self.model.encode_pixels(init_pixels)  # (B, H, z)
                z_goal = self.model.encode_pixels(goal_pixels)[:, -1]  # (B, z)
                if history_pad is None:
                    history_pad = torch.zeros(B, history.shape[1], dtype=torch.bool, device=history.device)
                else:
                    history_pad = history_pad.to(history.device)
                model_hist = getattr(self.model, "history_len", history.shape[1])
                if history.shape[1] > model_hist:
                    raise ValueError(
                        f"init_pixels has {history.shape[1]} frames, exceeding history_len={model_hist}"
                    )
                if history.shape[1] < model_hist:
                    pad_n = model_hist - history.shape[1]
                    history = torch.cat([history[:, :1].expand(B, pad_n, -1), history], dim=1)
                    history_pad = torch.cat(
                        [torch.ones(B, pad_n, dtype=torch.bool, device=history.device), history_pad], dim=1
                    )
            plan = self._gradient_plan(history, history_pad, z_goal,
                                       None if steps_to_goal is None else steps_to_goal.to(history.device).float())  # fmt: skip
        return plan.reshape(B, plan.shape[1], -1)

    # -- Imagination --
    def _goal_step_idx(self, steps_to_goal: torch.Tensor | None) -> torch.Tensor | None:
        """(rows,) index of the imagined step scored against the goal, or None for the last step."""
        if steps_to_goal is None:
            return None
        return steps_to_goal.round().clamp(min=1.0, max=float(self.horizon)).long() - 1

    def _n_steps(self, steps_to_goal: torch.Tensor | None) -> int:
        """Model steps to imagine: up to the furthest goal step (at least the one executed step)."""
        if steps_to_goal is None:
            return self.horizon
        return int(self._goal_step_idx(steps_to_goal).max().item()) + 1

    def _goal_inputs(self, z_goal: torch.Tensor, steps_to_goal: torch.Tensor | None, step: int) -> dict:
        """The policy's goal and remaining horizon `step` model steps into an imagined rollout."""
        if not self.model.goal_cond:
            return {}
        if steps_to_goal is None:
            h_norm = torch.zeros(z_goal.shape[0], device=z_goal.device)
        else:
            h_norm = (steps_to_goal - step).clamp(min=1.0, max=float(self.h_max)) / float(self.h_max)
        return {"z_goal": z_goal, "h_norm": h_norm}

    @staticmethod
    def _slide(history: torch.Tensor, pad: torch.Tensor, latent: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Drop the oldest of (rows, H, z) latents and append (rows, 1, z); the new frame is never padding."""
        return torch.cat([history[:, 1:], latent], dim=1), torch.cat([pad[:, 1:], torch.zeros_like(pad[:, :1])], dim=1)

    def _cost(self, latents: torch.Tensor, z_goal: torch.Tensor, steps_to_goal: torch.Tensor | None) -> torch.Tensor:
        """(rows, T, z) imagined latents -> (rows,) mean squared distance at each row's goal step."""
        idx = self._goal_step_idx(steps_to_goal)
        at_goal = latents[:, -1] if idx is None else latents[torch.arange(latents.shape[0], device=latents.device), idx]
        return (at_goal - z_goal).pow(2).mean(-1)

    @torch.no_grad()
    def _policy_rollouts(
        self, history: torch.Tensor, pad: torch.Tensor, z_goal: torch.Tensor, steps_to_goal: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor | None]]:
        """Imagine one policy plan per row: (rows, T, frameskip, A) actions, (rows, T, z) latents, and state noise."""
        model, fs, rows = self.model, self.model.frameskip, history.shape[0]
        # Noise for every step of a full-horizon plan is drawn up front, so the generator advances the
        # same however many steps are imagined.
        noise = []
        for _ in range(self.horizon):
            action_noise = model.sample_action_noise(rows, history.device, self.generator)
            state_noise = model.sample_state_noise(rows, history.device, self.generator) if model.state_head == "flow" else None
            noise.append((action_noise, state_noise))
        actions, latents = [], []
        for step in range(self._n_steps(steps_to_goal)):
            action_noise, state_noise = noise[step]
            chunk = model.predict_actions(history, pad, action_noise=action_noise,
                                          **self._goal_inputs(z_goal, steps_to_goal, step))[:, :fs]  # fmt: skip
            latent = model.predict_states(history, pad, chunk, state_noise=state_noise)[:, :1]
            actions.append(chunk)
            latents.append(latent[:, 0])
            history, pad = self._slide(history, pad, latent)
        return torch.stack(actions, 1), torch.stack(latents, 1), [s for _, s in noise]

    def _dynamics_cost(
        self, history: torch.Tensor, pad: torch.Tensor, z_goal: torch.Tensor, steps_to_goal: torch.Tensor | None,
        plan: torch.Tensor, state_noise: list[torch.Tensor | None],
    ) -> torch.Tensor:
        """(rows,) goal cost of (rows, T, frameskip, A) plans, differentiable in the plans."""
        latents = []
        for step in range(plan.shape[1]):
            latent = self.model.predict_states(history, pad, plan[:, step], state_noise=state_noise[step])[:, :1]
            latents.append(latent[:, 0])
            history, pad = self._slide(history, pad, latent)
        return self._cost(torch.stack(latents, 1), z_goal, steps_to_goal)

    def _gradient_plan(
        self, history: torch.Tensor, pad: torch.Tensor, z_goal: torch.Tensor, steps_to_goal: torch.Tensor | None
    ) -> torch.Tensor:
        """(B, ...) inputs -> (B, T, frameskip, A) cheapest plan seen."""
        B, K = history.shape[0], self.num_proposals
        rows = torch.arange(B, device=history.device)
        def rep(x: torch.Tensor | None) -> torch.Tensor | None:
            """Row b * K + k is proposal k of batch item b."""
            return None if x is None else x.repeat_interleave(K, 0)

        history_k, pad_k, goal_k, steps_k = rep(history), rep(pad), rep(z_goal), rep(steps_to_goal)
        with torch.no_grad():
            proposals, latents, state_noise = self._policy_rollouts(history_k, pad_k, goal_k, steps_k)
            cost = self._cost(latents, goal_k, steps_k)  # (B * K,)
        if self.grad_steps <= 0:
            cheapest = cost.view(B, K).argmin(1)
            return proposals.view(B, K, *proposals.shape[1:])[rows, cheapest]

        init_plan = proposals.clamp(-self.action_clip, self.action_clip) if self.action_clip > 0 else proposals
        best_plan = init_plan.clone()
        best_cost = torch.full_like(cost, float("inf"))
        plan = init_plan.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([plan], lr=self.lr)
        with torch.enable_grad():
            for iteration in range(self.grad_steps + 1):
                cost = self._dynamics_cost(history_k, pad_k, goal_k, steps_k, plan, state_noise)
                with torch.no_grad():
                    better = cost < best_cost
                    best_cost = torch.where(better, cost, best_cost)
                    best_plan[better] = plan[better]
                if iteration == self.grad_steps:
                    break
                loss = cost.sum()
                if self.trust_region > 0:
                    loss = loss + self.trust_region * (plan - proposals).pow(2).sum()
                # Gradients only for the plan: the model's parameters keep no .grad.
                (plan.grad,) = torch.autograd.grad(loss, [plan])
                if self.grad_clip > 0:
                    # Clip each proposal independently so batch size and K never rescale step sizes.
                    norm = plan.grad.flatten(1).norm(dim=1).clamp_min(1e-6)
                    scale = (self.grad_clip / norm).clamp_max(1.0)
                    plan.grad.mul_(scale.view(-1, *([1] * (plan.grad.ndim - 1))))
                optimizer.step()
                if self.action_clip > 0:
                    with torch.no_grad():
                        plan.clamp_(-self.action_clip, self.action_clip)
        cheapest = best_cost.view(B, K).argmin(1)
        return best_plan.view(B, K, *best_plan.shape[1:])[rows, cheapest].detach()
