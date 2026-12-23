"""Top-down hierarchical gradient planner for H-JEPA world models (Zhang et al., arXiv:2610.06805).

Matches the hierarchical planning algorithm of official H-JEPA (`HierarchicalSolver`,
`LevelCostModel`, and `GradientSolver` in https://github.com/kevinghst/H-JEPA):

  1. Encode current observation and goal frames through every hierarchy level (`1 .. N`).
  2. Plan top-down (`level = N, N - 1, ..., 1`):
     - The highest active level optimizes a macro-action sequence toward the true goal in its
       latent space via multi-restart AdamW backpropagation through differentiable rollouts.
     - Each lower level takes the first `num_subgoals` predicted states from the level above as
       subgoal targets (with **goal anchoring**: when the slice reaches the upper plan's final
       predicted step and the chain above is anchored, the final subgoal is replaced by the true
       upper-level goal embedding to prevent drift propagation).
     - Lower-level candidate rollouts are projected into the upper level's latent space via
       `HJEPAWorldModel.project_states_up` (and optionally candidate actions via
       `project_actions_up` when `action_cost_weight > 0`) before computing MSE against subgoals.
  3. Upper-level candidates initialize from the empirical `(mean, std)` of `latent_action_queue`
     and are clamped to its 2%–98% per-dimension quantiles (or `mean ± sigma * std`) so
     macro-actions stay in-distribution during gradient descent.
  4. When `eval_budget` is supplied, per-level horizons follow H-JEPA's recursive decreasing
     horizon schedule, skipping upper levels once their horizon drops to 1 and passing through
     the true goal (either at the lower level or projected up to the skipped upper level).
  5. Setting `cost_level >= 2` runs Level-1 planning with dense (stride-1) state projection into
     `cost_level`'s latent space, matching the paper's cost-ladder evaluation (Tables 1 and 9).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch
from torch import nn

from cleanjepa.accel import disable_autocast
from cleanjepa.models.hjepa import HJEPAWorldModel
from cleanjepa.planners._common import _autocast, check_amp, compile_rollout_fn
from cleanjepa.utils import eval_mode


def decreasing_horizon_schedule(num_calls: int, configured_horizon: int) -> list[int]:
    """Monotone decreasing per-call horizon schedule (matching H-JEPA / stable-worldmodel).

    When `num_calls >= configured_horizon`, each horizon in `configured_horizon .. 2` receives
    `num_calls // configured_horizon` calls and the trailing horizons receive any remainder.
    When `num_calls < configured_horizon`, call `0` uses `configured_horizon` and the final call
    uses `1`.
    """
    calls = int(num_calls)
    h = int(configured_horizon)
    if calls <= 0:
        raise ValueError(f"num_calls must be positive, got {calls}")
    if h <= 0:
        raise ValueError(f"configured_horizon must be positive, got {h}")
    if h == 1:
        return [1] * calls
    if calls == 1:
        return [h]
    if calls < h:
        span = h - 1
        denom = calls - 1
        return [max(1, math.ceil(1 + span * (calls - 1 - idx) / denom)) for idx in range(calls)]

    values = list(range(h, 0, -1))
    per = calls // len(values)
    extra = calls % len(values)
    counts = [per] * len(values)
    for idx in range(len(values) - extra, len(values)):
        counts[idx] += 1
    schedule: list[int] = []
    for val, count in zip(values, counts, strict=True):
        schedule.extend([val] * count)
    return schedule


def hierarchical_horizon_schedules(
    eval_budget: int,
    replanning_interval: int,
    level_horizons: Sequence[int],
    pre_decay_horizons: Sequence[int | None] | None = None,
) -> dict[int, list[int]]:
    """Build recursive per-level horizon schedules for one episode (H-JEPA `HierarchicalSolver`).

    The highest level decays monotonically from its configured horizon to `1`. Each lower level
    holds at `pre_decay_horizons[level - 1]` (defaulting to its configured horizon) until the
    level immediately above reaches `1`, then decays over the remaining suffix.

    Args:
        eval_budget: Episode step budget.
        replanning_interval: Environment steps between consecutive planner calls.
        level_horizons: Configured horizons `[h_1, h_2, ..., h_N]` (1-based level order).
        pre_decay_horizons: Optional `[p_1, ..., p_{N-1}]` horizons held before decay starts.

    Returns:
        `{level: [h_call_0, h_call_1, ...]}` for `level = 1 .. N`.
    """
    if eval_budget <= 0 or replanning_interval <= 0:
        raise ValueError("eval_budget and replanning_interval must be positive")
    calls = math.ceil(int(eval_budget) / int(replanning_interval))
    n_levels = len(level_horizons)
    schedules: dict[int, list[int]] = {}
    for level in range(n_levels, 0, -1):
        h = int(level_horizons[level - 1])
        if level == n_levels:
            schedules[level] = decreasing_horizon_schedule(calls, h)
            continue
        upper_sched = schedules[level + 1]
        pre = (
            h
            if pre_decay_horizons is None or level - 1 >= len(pre_decay_horizons) or pre_decay_horizons[level - 1] is None
            else int(pre_decay_horizons[level - 1])
        )
        if pre <= 0:
            raise ValueError(f"pre_decay_horizon must be positive for level {level}, got {pre}")
        try:
            tail_start = upper_sched.index(1)
        except ValueError:
            schedules[level] = [pre] * calls
            continue
        tail = decreasing_horizon_schedule(calls - tail_start, h)
        schedules[level] = [pre] * tail_start + tail
    return schedules


def _rollout_with_context(
    level_mod: nn.Module,
    init_emb: torch.Tensor,
    action_seq: torch.Tensor,
    context_window: int,
) -> torch.Tensor:
    """Differentiable autoregressive rollout keeping the newest `context_window` latents per step.

    Args:
        level_mod: Level module exposing `encode_actions(actions)` and `predict(emb, act_emb)`.
        init_emb: `(B, H, D)` initial encoded state(s).
        action_seq: `(B, H - 1 + K, A)` actions.
        context_window: Maximum latents fed to `predict` at each step (`1 <= w <= history_size`).

    Returns:
        `(B, H + K, D)` rollout embeddings.
    """
    H = init_emb.size(1)
    total_steps = action_seq.size(1)
    w = max(1, min(int(context_window), int(level_mod.history_size)))
    emb = init_emb
    act_emb = level_mod.encode_actions(action_seq)
    for step in range(H, total_steps + 1):
        ctx_emb = emb[:, -w:]
        ctx_act = act_emb[:, max(0, step - w) : step]
        next_emb = level_mod.predict(ctx_emb, ctx_act)[:, -1:]
        emb = torch.cat([emb, next_emb], dim=1)
    return emb


def _resolve_per_level(value: int | float | Sequence[int | float], n_levels: int, name: str) -> list:
    if isinstance(value, (int, float)):
        return [value] * n_levels
    seq = list(value)
    if len(seq) != n_levels:
        raise ValueError(f"{name} length ({len(seq)}) must match model.num_levels ({n_levels})")
    return seq


class HierarchicalPlanner:
    """Top-down multi-level gradient planner for `HJEPAWorldModel` (arXiv:2610.06805).

    Exposes the same `plan(init_pixels, goal_pixels, action_dim, past_actions=None)` contract as
    `CEMSolver`, `MPPISolver`, and `GradientPlanner`, so `MPCPolicy` and `recipes/eval_plan.py`
    drive it directly.

    Args:
        model: Trained `HJEPAWorldModel`.
        horizon: Level-1 planning horizon (used when `horizons` is None).
        upper_horizon: Horizon for upper levels `2 .. N` when `horizons` is None (default: `horizon`).
        horizons: Optional explicit per-level horizons `[h_1, ..., h_N]`.
        pre_decay_horizons: Optional `[p_1, ..., p_{N-1}]` horizons held before decay starts when
            `eval_budget` is used (defaults to each upper level's `temporal_stride`).
        num_samples: Number of parallel candidate action sequences per level (int or per-level list).
        n_steps: AdamW optimization iterations per level (int or per-level list).
        lr: Level-1 AdamW learning rate (or per-level list).
        upper_lr: Upper-level AdamW learning rate when `lr` is a scalar (default: `lr`).
        var_scale: Initial sampling standard-deviation multiplier.
        action_noise: Gaussian exploration noise added after each GD step (scalar or per-level).
        num_subgoals: Number of predicted subgoals passed from each upper level to the level below.
        cost_last_n: Number of trailing predicted states scored per level (scalar or per-level).
        intermediate_cost_weight: Weight on scored states before the final scored state.
        action_cost_weight: Weight on cross-level macro-action matching MSE (default 0.0).
        predictor_context: `"train"` (each level's `history_size`) or positive integer `<= history_size`
            (H-JEPA default: `1`; Push-T uses `"train"`).
        horizon_one_goal_cost_space: `"upper"` (default, project lower predictions up to skipped
            upper level) or `"lower"` (score directly in lower level's space).
        cost_level: Optional `int` in `[2, N]` for flat Level-1 cost-ladder evaluation (skips
            upper planning and scores Level-1 rollouts densely projected up to `cost_level`).
        action_clip: Optional symmetric bound `[-action_clip, action_clip]` on Level-1 actions.
        action_clip_sigma: Optional `mean ± sigma * std` clipping on upper macro-actions; None
            uses 2%–98% quantiles of `latent_action_queue` (matching official H-JEPA).
        receding_horizon: Model steps executed per replan (for decreasing horizon schedules).
        action_block: Environment steps per Level-1 model step (for decreasing horizon schedules).
        max_batch: Maximum candidate rollouts evaluated at once (`None`: all `B * S`); bounds peak
            memory during differentiable rollouts and final scoring without changing the plan.
        amp: `"none"` or `"bf16"` autocast for differentiable rollouts (costs stay FP32).
        compile_rollout: Compile each level's batched rollout with
            `torch.compile(mode="reduce-overhead")` on CUDA. CPU and unsupported devices stay eager.
        seed: Optional RNG seed for deterministic candidate initialization.
    """

    def __init__(
        self,
        model: HJEPAWorldModel,
        horizon: int = 4,
        upper_horizon: int | None = None,
        horizons: Sequence[int] | None = None,
        pre_decay_horizons: Sequence[int | None] | None = None,
        num_samples: int | Sequence[int] = 16,
        n_steps: int | Sequence[int] = 40,
        lr: float | Sequence[float] = 0.1,
        upper_lr: float | None = None,
        var_scale: float = 1.0,
        action_noise: float | Sequence[float] = 0.0,
        num_subgoals: int = 1,
        cost_last_n: int | Sequence[int] = 1,
        intermediate_cost_weight: float = 1.0,
        action_cost_weight: float = 0.0,
        predictor_context: int | str = 1,
        horizon_one_goal_cost_space: str = "upper",
        cost_level: int | None = None,
        action_clip: float | None = None,
        action_clip_sigma: float | None = None,
        receding_horizon: int = 1,
        action_block: int = 1,
        max_batch: int | None = None,
        amp: str = "none",
        compile_rollout: bool = False,
        seed: int | None = None,
    ):
        if not isinstance(model, HJEPAWorldModel):
            raise TypeError(f"HierarchicalPlanner requires an HJEPAWorldModel, got {type(model).__name__}")
        n_levels = model.num_levels
        if horizon_one_goal_cost_space not in ("upper", "lower"):
            raise ValueError(f"horizon_one_goal_cost_space must be 'upper' or 'lower', got {horizon_one_goal_cost_space!r}")
        if cost_level is not None and not (2 <= int(cost_level) <= n_levels):
            raise ValueError(f"cost_level must be in [2, {n_levels}], got {cost_level}")
        if num_subgoals < 1:
            raise ValueError(f"num_subgoals must be >= 1, got {num_subgoals}")
        if max_batch is not None and max_batch < 1:
            raise ValueError(f"max_batch must be positive when set, got {max_batch}")

        self.model = model
        self.num_levels = n_levels
        if horizons is not None:
            self.horizons = [int(h) for h in _resolve_per_level(horizons, n_levels, "horizons")]
        else:
            uh = int(horizon if upper_horizon is None else upper_horizon)
            self.horizons = [int(horizon)] + [uh] * (n_levels - 1)
        self.horizon = self.horizons[0]
        if pre_decay_horizons is None:
            self.pre_decay_horizons: list[int | None] = [
                model.upper_levels[idx].temporal_stride for idx in range(n_levels - 1)
            ]
        else:
            self.pre_decay_horizons = list(pre_decay_horizons)

        self.num_samples = [int(x) for x in _resolve_per_level(num_samples, n_levels, "num_samples")]
        self.n_steps = [int(x) for x in _resolve_per_level(n_steps, n_levels, "n_steps")]
        if isinstance(lr, (int, float)):
            u_lr = float(lr if upper_lr is None else upper_lr)
            self.lrs = [float(lr)] + [u_lr] * (n_levels - 1)
        else:
            self.lrs = [float(x) for x in _resolve_per_level(lr, n_levels, "lr")]
        self.var_scale = float(var_scale)
        self.action_noises = [float(x) for x in _resolve_per_level(action_noise, n_levels, "action_noise")]
        self.num_subgoals = int(num_subgoals)
        self.cost_last_n = [max(1, int(x)) for x in _resolve_per_level(cost_last_n, n_levels, "cost_last_n")]
        self.intermediate_cost_weight = float(intermediate_cost_weight)
        self.action_cost_weight = float(action_cost_weight)
        self.predictor_context = predictor_context
        self.horizon_one_goal_cost_space = horizon_one_goal_cost_space
        self.cost_level = None if cost_level is None else int(cost_level)
        self.action_clip = action_clip
        self.action_clip_sigma = action_clip_sigma
        self.receding_horizon = int(receding_horizon)
        self.action_block = int(action_block)
        self.max_batch = None if max_batch is None else int(max_batch)
        self.amp = check_amp(amp)
        self.compile_rollout = bool(compile_rollout)
        self._compiled_rollouts: dict[tuple[int, int], Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {}
        self.seed = seed
        self._gen: torch.Generator | None = None

    def _generator(self, device: torch.device) -> torch.Generator | None:
        if self.seed is None:
            return None
        if self._gen is None or self._gen.device != device:
            self._gen = torch.Generator(device=device).manual_seed(self.seed)
        return self._gen

    def _context_window(self, level: int) -> int:
        max_h = self.model.get_level(level).history_size
        if self.predictor_context == "train":
            return max_h
        return max(1, min(int(self.predictor_context), max_h))

    def _rollout_for(
        self,
        level: int,
        ctx_window: int,
        device: torch.device,
    ) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        """Return the eager or compiled rollout callable for `(level, ctx_window)` on `device`."""
        level_mod = self.model.get_level(level)

        def eager_rollout(init_emb: torch.Tensor, action_seq: torch.Tensor) -> torch.Tensor:
            return _rollout_with_context(level_mod, init_emb, action_seq, ctx_window)

        if not self.compile_rollout or device.type != "cuda":
            return eager_rollout
        key = (level, ctx_window)
        compiled = self._compiled_rollouts.get(key)
        if compiled is None:
            compiled = self._compiled_rollouts[key] = compile_rollout_fn(eager_rollout)
        return compiled

    def _action_prior_and_bounds(
        self,
        level: int,
        action_dim: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Prior `(mean, std)` and optional `(low, high)` clip bounds for candidate actions at `level`."""
        if level == 1:
            mean = torch.zeros(action_dim, device=device)
            std = torch.ones(action_dim, device=device) * self.var_scale
            bounds = None
            if self.action_clip is not None:
                c = float(self.action_clip)
                bounds = (torch.full((action_dim,), -c, device=device), torch.full((action_dim,), c, device=device))
            return mean, std, bounds

        upper = self.model.upper_levels[level - 2]
        queue = upper.get_latent_action_queue()
        if queue is None:
            mean = torch.zeros(action_dim, device=device)
            std = torch.ones(action_dim, device=device)
            bounds = None
            if self.action_clip_sigma is not None:
                s = float(self.action_clip_sigma)
                bounds = (mean - s * std, mean + s * std)
            return mean, std * self.var_scale, bounds

        q = queue.detach().float().to(device)
        mean = q.mean(dim=0)
        std = q.std(dim=0, unbiased=False).clamp_min(1e-4)
        if self.action_clip_sigma is not None:
            s = float(self.action_clip_sigma)
            bounds = (mean - s * std, mean + s * std)
        else:
            bounds = (torch.quantile(q, 0.02, dim=0), torch.quantile(q, 0.98, dim=0))
        return mean, std * self.var_scale, bounds

    def _score_states(
        self,
        pred_states: torch.Tensor,
        goal_target: torch.Tensor,
        *,
        cost_last_n: int,
    ) -> torch.Tensor:
        """Compute `(B, S)` MSE between the last `cost_last_n` predicted states and `goal_target`.

        Args:
            pred_states: `(B, S, T_pred, D)` predicted states (initial context frame already dropped).
            goal_target: `(B, 1, T_g, D)` target embedding(s).
        """
        window = min(max(1, int(cost_last_n)), pred_states.size(2))
        if goal_target.size(2) > 1:  # A multi-step target is scored step by step over its own length at most.
            window = min(window, goal_target.size(2))
        pred_tail = pred_states[:, :, -window:, :]
        goal_tail = goal_target[:, :, -window:, :]
        cost = (pred_tail - goal_tail.expand_as(pred_tail)).square()
        if self.intermediate_cost_weight != 1.0 and window > 1:
            weights = cost.new_ones(window)
            weights[:-1] = self.intermediate_cost_weight
            cost = cost * weights.reshape(1, 1, window, 1)
        return cost.sum(dim=(-2, -1))  # Summed over steps and channels, as H-JEPA's `JEPA.criterion` does.

    def _solve_level(
        self,
        level: int,
        obs_emb: torch.Tensor,
        goal_target: torch.Tensor,
        *,
        planning_horizon: int,
        action_dim: int,
        goal_level: int,
        dense_projection: bool,
        goal_action: torch.Tensor | None = None,
        past_actions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Optimize actions at one hierarchy level and return `(best_actions, best_rollout)`.

        Args:
            obs_emb: `(B, H_init, D_level)` encoded initial state(s) at `level`.
            goal_target: `(B, 1, T_g, D_goal)` target embedding(s) at `goal_level`.

        Returns:
            `best_actions`: `(B, planning_horizon, action_dim)`.
            `best_rollout`: `(B, H_init + planning_horizon, D_level)`.
        """
        B, H_init = obs_emb.shape[:2]
        S = self.num_samples[level - 1]
        n_steps = self.n_steps[level - 1]
        lr = self.lrs[level - 1]
        noise_std = self.action_noises[level - 1]
        cost_last_n = self.cost_last_n[level - 1]
        device = obs_emb.device
        level_mod = self.model.get_level(level)
        ctx_window = self._context_window(level)
        gen = self._generator(device)
        rollout_fn = self._rollout_for(level, ctx_window, device)
        expected_past = (B, H_init - 1, action_dim)
        if past_actions is None:
            past_dev = torch.zeros(expected_past, device=device) if H_init > 1 else None
        else:
            if tuple(past_actions.shape) != expected_past:
                raise ValueError(
                    f"past_actions must have shape (B, H - 1, A) = {expected_past}, got {tuple(past_actions.shape)}"
                )
            past_dev = past_actions.to(device) if H_init > 1 else None
        total = B * S
        step = total if self.max_batch is None else self.max_batch

        mean, std, bounds = self._action_prior_and_bounds(level, action_dim, device)
        actions = mean.reshape(1, 1, 1, action_dim).expand(B, S, planning_horizon, action_dim).clone()
        if S > 1:
            noise = torch.randn(
                (B, S - 1, planning_horizon, action_dim),
                generator=gen,
                device=device,
                dtype=actions.dtype,
            )
            actions[:, 1:] = actions[:, 1:] + noise * std.reshape(1, 1, 1, action_dim)
        if bounds is not None:
            actions.clamp_(min=bounds[0].reshape(1, 1, 1, -1), max=bounds[1].reshape(1, 1, 1, -1))
        actions.requires_grad_(True)
        opt = torch.optim.AdamW([actions], lr=lr)

        def eval_chunk_costs(c0: int, c1: int, chunk_actions: torch.Tensor) -> torch.Tensor:
            rows = c1 - c0
            item = torch.arange(c0, c1, device=device) // S
            init_chunk = obs_emb[item]  # (rows, H_init, D_level)
            if past_dev is not None:
                past_chunk = past_dev[item]  # (rows, H_init - 1, action_dim)
            else:
                past_chunk = torch.empty(rows, 0, action_dim, device=device)
            act_seq = torch.cat([past_chunk, chunk_actions], dim=1)  # (rows, H_init - 1 + K, A)
            with _autocast(self.amp, device):
                rollout = rollout_fn(init_chunk, act_seq)  # (rows, H_init + K, D_level)
                if self.compile_rollout and device.type == "cuda":
                    # CUDA-graph outputs are reused buffers across calls; keep this chunk alive.
                    rollout = rollout.clone()
                rollout_bs = rollout.unsqueeze(1)  # (rows, 1, H_init + K, D_level)
                if goal_level > level:
                    # Keep the newest real context frame + predicted future frames for upper projection.
                    stream = rollout_bs[:, :, H_init - 1 :, :]
                    projected = self.model.project_states_up(
                        stream, from_level=level, to_level=goal_level, dense=dense_projection
                    )
                    pred_for_cost = projected[:, :, 1:, :]
                    if pred_for_cost.size(2) == 0:
                        stride = self.model.upper_levels[level - 1].temporal_stride
                        raise ValueError(
                            f"Level {level} planning_horizon={planning_horizon} is too short for "
                            f"level {level + 1} temporal_stride={stride}."
                        )
                else:
                    pred_for_cost = rollout_bs[:, :, H_init:, :]
                pred_act_up = None
                if (
                    goal_action is not None
                    and self.action_cost_weight > 0.0
                    and goal_level == level + 1
                ):
                    pred_act_up = self.model.project_actions_up(
                        chunk_actions.unsqueeze(1),
                        from_level=level,
                        num_states=1 + planning_horizon,
                        dense=dense_projection,
                    )
            with disable_autocast(device):
                goal_chunk = goal_target[item]  # (rows, 1, T_g, D_goal)
                pred_states = pred_for_cost.float()
                target_states = goal_chunk.float()
                if goal_level > level and not dense_projection:
                    # Upper-level targets are a prefix of predicted subgoals (stride * 1, stride * 2, ...);
                    # align both sequences from the front before tail scoring.
                    n_align = min(pred_states.size(2), target_states.size(2))
                    pred_states = pred_states[:, :, :n_align, :]
                    target_states = target_states[:, :, :n_align, :]
                cost = self._score_states(pred_states, target_states, cost_last_n=cost_last_n)
                if pred_act_up is not None and goal_action is not None and pred_act_up.size(2) > 0:
                    goal_act_chunk = goal_action[item]  # (rows, 1, T_ga, A_up)
                    n_act = min(pred_act_up.size(2), goal_act_chunk.size(2))
                    pred_act = pred_act_up[:, :, :n_act].float()
                    goal_act = goal_act_chunk[:, :, :n_act].float()
                    w_act = min(cost_last_n, n_act)
                    pred_act_tail = pred_act[:, :, -w_act:]
                    goal_act_tail = goal_act[:, :, -w_act:].expand_as(pred_act_tail)
                    act_err = (pred_act_tail - goal_act_tail).square()
                    cost = cost + self.action_cost_weight * act_err.sum(dim=(-2, -1))  # As H-JEPA's `_action_cost`.
                return cost.squeeze(1)  # (rows,)

        for _ in range(n_steps):
            opt.zero_grad(set_to_none=True)
            # Candidates are independent, so backpropagating one chunk at a time frees activations
            # immediately while accumulating exact per-candidate gradients into `actions.grad`.
            for c0 in range(0, total, step):
                c1 = min(total, c0 + step)
                chunk_actions = actions.reshape(total, planning_horizon, action_dim)[c0:c1]
                eval_chunk_costs(c0, c1, chunk_actions).sum().backward()
            opt.step()
            with torch.no_grad():
                if noise_std > 0.0:
                    actions.add_(
                        torch.randn(actions.shape, generator=gen, device=device, dtype=actions.dtype) * noise_std
                    )
                if bounds is not None:
                    actions.clamp_(min=bounds[0].reshape(1, 1, 1, -1), max=bounds[1].reshape(1, 1, 1, -1))

        with torch.no_grad():
            flat_actions = actions.reshape(total, planning_horizon, action_dim)
            cost_chunks = [
                eval_chunk_costs(c0, min(total, c0 + step), flat_actions[c0 : min(total, c0 + step)])
                for c0 in range(0, total, step)
            ]
            final_costs = torch.cat(cost_chunks, dim=0).reshape(B, S)
            best_idx = final_costs.argmin(dim=1)
            best_actions = actions[torch.arange(B, device=device), best_idx].detach()  # (B, K, A)
            best_past = (
                past_dev
                if past_dev is not None
                else torch.empty(B, 0, action_dim, device=device)
            )
            best_seq = torch.cat([best_past, best_actions], dim=1)
            best_step = B if self.max_batch is None else self.max_batch
            best_chunks = []
            with _autocast(self.amp, device):
                for b0 in range(0, B, best_step):
                    b1 = min(B, b0 + best_step)
                    best_chunks.append(
                        _rollout_with_context(level_mod, obs_emb[b0:b1], best_seq[b0:b1], ctx_window).float()
                    )
            best_rollout = torch.cat(best_chunks, dim=0)
        return best_actions, best_rollout

    def plan(
        self,
        init_pixels: torch.Tensor,
        goal_pixels: torch.Tensor,
        action_dim: int,
        past_actions: torch.Tensor | None = None,
        *,
        steps_taken: int | None = None,
        eval_budget: int | None = None,
    ) -> torch.Tensor:
        """Plan Level-1 action sequence `(B, horizon_1, action_dim)` top-down across all levels."""
        with torch.inference_mode(False), torch.enable_grad(), eval_mode(self.model):
            return self._plan(
                init_pixels,
                goal_pixels,
                action_dim,
                past_actions,
                steps_taken=steps_taken,
                eval_budget=eval_budget,
            )

    def _plan(
        self,
        init_pixels: torch.Tensor,
        goal_pixels: torch.Tensor,
        action_dim: int,
        past_actions: torch.Tensor | None,
        *,
        steps_taken: int | None,
        eval_budget: int | None,
    ) -> torch.Tensor:
        prev_flags = [p.requires_grad for p in self.model.parameters()]
        for p in self.model.parameters():
            p.requires_grad_(False)

        try:
            obs_embs = self.model.encode_all_levels(init_pixels)  # {level: (B, 1, D_k)}
            goal_embs = self.model.encode_all_levels(goal_pixels)  # {level: (B, 1, D_k)}
            # Keep full Level-1 observation history when H > 1 is passed by MPCPolicy.
            if init_pixels.size(1) > 1:
                with torch.no_grad():
                    obs_embs[1] = self.model.level1.encode_pixels(init_pixels).detach()

            # Flat Level-1 cost-ladder mode: score Level-1 rollout densely projected to `cost_level`.
            if self.cost_level is not None:
                best_actions, _ = self._solve_level(
                    level=1,
                    obs_emb=obs_embs[1],
                    goal_target=goal_embs[self.cost_level].unsqueeze(1),
                    planning_horizon=self.horizons[0],
                    action_dim=action_dim,
                    goal_level=self.cost_level,
                    dense_projection=True,
                    past_actions=past_actions,
                )
                return best_actions

            # Resolve per-level horizons (decreasing schedule if eval_budget is provided).
            if eval_budget is not None and eval_budget > 0:
                replan_interval = max(1, self.receding_horizon * self.action_block)
                schedules = hierarchical_horizon_schedules(
                    eval_budget=eval_budget,
                    replanning_interval=replan_interval,
                    level_horizons=self.horizons,
                    pre_decay_horizons=self.pre_decay_horizons,
                )
                call_idx = min(0 if steps_taken is None else int(steps_taken) // replan_interval, len(schedules[1]) - 1)
                resolved_horizons = {lvl: schedules[lvl][call_idx] for lvl in range(1, self.num_levels + 1)}
            else:
                resolved_horizons = {lvl: self.horizons[lvl - 1] for lvl in range(1, self.num_levels + 1)}

            subgoal_latents: torch.Tensor | None = None
            subgoal_actions: torch.Tensor | None = None
            skipped_goal_level: int | None = None
            upper_anchored = True
            best_actions = None

            for level in range(self.num_levels, 0, -1):
                h_lvl = resolved_horizons[level]
                if level > 1 and h_lvl == 1:
                    skipped_goal_level = (
                        (skipped_goal_level or level) if self.horizon_one_goal_cost_space == "upper" else None
                    )
                    subgoal_latents = None
                    subgoal_actions = None
                    continue

                if subgoal_latents is None:
                    goal_level = skipped_goal_level or level
                    goal_target = goal_embs[goal_level].unsqueeze(1)  # (B, 1, 1, D)
                    goal_action = None
                    dense_proj = goal_level > level
                    this_anchored = True
                else:
                    first_pred = 1 if subgoal_latents.size(1) > 1 else 0
                    first_act = max(0, first_pred - 1)
                    includes_last = first_pred + self.num_subgoals >= subgoal_latents.size(1)
                    next_goal = subgoal_latents[:, first_pred : first_pred + self.num_subgoals].clone()
                    this_anchored = False
                    if includes_last and upper_anchored:
                        # Goal anchoring: replace final subgoal with the true upper-level goal.
                        next_goal[:, -1] = goal_embs[level + 1].squeeze(1)
                        this_anchored = True
                    goal_level = level + 1
                    goal_target = next_goal.unsqueeze(1)  # (B, 1, num_subgoals, D_{level+1})
                    goal_action = (
                        None
                        if subgoal_actions is None
                        else subgoal_actions[:, first_act : first_act + self.num_subgoals].unsqueeze(1).clone()
                    )
                    dense_proj = False

                lvl_action_dim = action_dim if level == 1 else self.model.upper_levels[level - 2].action_dim
                best_actions, best_rollout = self._solve_level(
                    level=level,
                    obs_emb=obs_embs[level],
                    goal_target=goal_target,
                    planning_horizon=h_lvl,
                    action_dim=lvl_action_dim,
                    goal_level=goal_level,
                    dense_projection=dense_proj,
                    goal_action=goal_action,
                    past_actions=past_actions if level == 1 else None,
                )
                upper_anchored = this_anchored
                skipped_goal_level = None
                subgoal_latents = best_rollout
                subgoal_actions = best_actions

            assert best_actions is not None
            return best_actions
        finally:
            for p, flag in zip(self.model.parameters(), prev_flags, strict=True):
                p.requires_grad_(flag)
