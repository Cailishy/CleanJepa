"""Batched Model Predictive Path Integral (MPPI) planner for latent JEPA world models."""

from __future__ import annotations

import torch

from cleanjepa.models.jepa import JEPAWorldModel
from cleanjepa.planners._common import (
    check_amp,
    check_shared_history,
    compile_rollout_fn,
    prepare_context,
    rollout_costs,
)
from cleanjepa.utils import eval_mode


class MPPISolver:
    """Zero-shot latent-space MPC planner using MPPI (importance-weighted softmax over costs).

    Args:
        model: Trained JEPAWorldModel.
        horizon: Number of future action steps to optimize.
        num_samples: Candidate trajectories sampled per iteration.
        n_steps: Number of MPPI refinement iterations.
        temperature: Softmax temperature lambda (smaller -> greedier toward lowest cost).
        noise_std: Sampling standard deviation for action perturbations.
        action_clip: Optional symmetric bound [-action_clip, action_clip] on sampled actions.
        control_cost: Weight gamma of the information-theoretic MPPI control term
            gamma * sum_t mean_t . noise_t / noise_std^2 (Williams et al., 2017). 0 disables it.
        max_batch: Candidate rollouts evaluated at once (None: all B * S); bounds memory, same result.
        amp: Run encoder and rollout under bf16 autocast (`none` or `bf16`); costs and the softmax
            weights stay FP32.
        compile_rollout: Compile the batched rollout with `torch.compile(mode="reduce-overhead")`
            on CUDA, which captures CUDA graphs for fixed shapes. CPU and unsupported devices stay
            eager.
        shared_history: Reuse shared history via `JEPAWorldModel.predict_branches` (eval CLS only).
    """

    def __init__(
        self,
        model: JEPAWorldModel,
        horizon: int = 5,
        num_samples: int = 300,
        n_steps: int = 20,
        temperature: float = 0.5,
        noise_std: float = 1.0,
        action_clip: float | None = None,
        control_cost: float = 0.0,
        max_batch: int | None = None,
        amp: str = "none",
        compile_rollout: bool = False,
        shared_history: bool = False,
    ):
        self.model = model
        self.horizon = horizon
        self.num_samples = num_samples
        self.n_steps = n_steps
        self.temperature = temperature
        self.noise_std = noise_std
        self.action_clip = action_clip
        self.max_batch = max_batch
        self.control_cost = control_cost
        self.amp = check_amp(amp)
        self.compile_rollout = bool(compile_rollout)
        self.shared_history = check_shared_history(shared_history, model, self.compile_rollout)
        self._compiled_rollout = None

    @torch.no_grad()
    def plan(
        self,
        init_pixels: torch.Tensor,
        goal_pixels: torch.Tensor,
        action_dim: int,
        past_actions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Optimize an action sequence of shape (B, horizon, action_dim) to reach goal_pixels."""
        with eval_mode(self.model):
            B = init_pixels.size(0)
            S = self.num_samples
            device = init_pixels.device

            # One copy of the history per batch item; rollout_costs gathers it per chunk of candidates.
            init_emb, past, goal_emb = prepare_context(
                self.model, init_pixels, goal_pixels, action_dim, past_actions, 1, amp=self.amp
            )

            mean = torch.zeros(B, self.horizon, action_dim, device=device)

            for _ in range(self.n_steps):
                noise = torch.randn(B, S, self.horizon, action_dim, device=device) * self.noise_std
                candidates = mean.unsqueeze(1) + noise
                if self.action_clip is not None:
                    candidates = candidates.clamp(-self.action_clip, self.action_clip)

                costs = rollout_costs(
                    self.model, init_emb, past, candidates, goal_emb, self.max_batch, amp=self.amp,
                    rollout_fn=None if self.shared_history else self._rollout_for(device),
                    shared_history=self.shared_history,
                )  # (B, S)
                if self.control_cost:
                    # Penalizes samples whose noise pushes along the current mean, as in IT-MPPI.
                    control = (mean.unsqueeze(1) * noise).sum(dim=(2, 3)) / self.noise_std**2
                    costs = costs + self.control_cost * control

                # Shift costs by min for numerical stability
                shifted = costs - costs.min(dim=1, keepdim=True).values
                weights = torch.softmax(-shifted / max(self.temperature, 1e-6), dim=1)  # (B, S)
                mean = torch.einsum("bs,bsha->bha", weights, candidates)

            return mean

    def _rollout_for(self, device: torch.device):
        """The eager or compiled rollout callable for `device`."""
        if not self.compile_rollout or device.type != "cuda":
            return self.model.rollout
        if self._compiled_rollout is None:
            self._compiled_rollout = compile_rollout_fn(self.model.rollout)
        return self._compiled_rollout
