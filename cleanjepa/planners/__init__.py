from __future__ import annotations

from cleanjepa.models.hjepa import HJEPAWorldModel
from cleanjepa.models.jepa import JEPAWorldModel
from cleanjepa.planners.cem import CEMSolver
from cleanjepa.planners.direct import DirectPlanner
from cleanjepa.planners.grad import GradientPlanner
from cleanjepa.planners.hjepa import (
    HierarchicalPlanner,
    decreasing_horizon_schedule,
    hierarchical_horizon_schedules,
)
from cleanjepa.planners.lewam import LeWAMPlanner
from cleanjepa.planners.mpc import MPCPolicy
from cleanjepa.planners.mppi import MPPISolver
from cleanjepa.planners.playwm import PlayWMPlanner

__all__ = [
    "CEMSolver",
    "DirectPlanner",
    "GradientPlanner",
    "HierarchicalPlanner",
    "LeWAMPlanner",
    "MPCPolicy",
    "MPPISolver",
    "PlayWMPlanner",
    "build_planner",
    "decreasing_horizon_schedule",
    "hierarchical_horizon_schedules",
]


def build_planner(
    name: str,
    model: JEPAWorldModel | HJEPAWorldModel,
    horizon: int,
    num_samples: int,
    n_steps: int,
    max_batch: int | None = None,
    intent_mode: str = "goal_displacement",
    noise_std: float = 1.0,
    amp: str = "none",
    compile_rollout: bool = False,
    playwm_sigma: float = 0.5,
    playwm_hold: int = 1,
    playwm_score: str = "final",
    seed: int = 0,
    upper_horizon: int | None = None,
    cost_level: int | None = None,
    action_cost_weight: float = 0.0,
    shared_history: bool = False,
) -> CEMSolver | MPPISolver | GradientPlanner | DirectPlanner | PlayWMPlanner | HierarchicalPlanner:
    """Build a planner by name (`cem` | `mppi` | `grad` | `direct` | `playwm` | `hjepa`) with the evaluation recipes' settings.

    Args:
        name: Planner name.
        model: Trained world model.
        horizon: Planned action steps.
        num_samples: Candidate plans per iteration (CEM keeps the best tenth; unused by `grad`).
        n_steps: Optimization iterations.
        max_batch: Candidate rollouts evaluated at once by CEM, MPPI, PlayWM, and H-JEPA
            (None: all at once).
        intent_mode: `direct` only: the INTACT goal intent mode the actor was trained with.
        noise_std: `mppi` only: fixed sampling standard deviation for the action perturbations.
        amp: `cem`, `mppi`, `grad`, `playwm`, and `hjepa` only: `none` (default) or `bf16` autocast
            for the model forward, with costs and planner updates in FP32.
        compile_rollout: `cem`, `mppi`, `playwm`, and `hjepa` only: compile the batched rollout on
            CUDA. Eager on CPU and unsupported devices.
        playwm_sigma: `playwm` only: noise scale on proposer actions.
        playwm_hold: `playwm` only: steps each noise draw is held.
        playwm_score: `playwm` only: `"final"` or `"min"` critic scoring over the imagined horizon.
        seed: `playwm` and `hjepa`: RNG seed for candidate initialization/noise.
        upper_horizon: `hjepa` only: planning horizon for levels 2..N (default: `horizon`).
        cost_level: `hjepa` only: Level-1 cost-ladder projection target level.
        action_cost_weight: `hjepa` only: cross-level macro-action MSE weight.
        shared_history: `cem` and `mppi` only: share history via `JEPAWorldModel.predict_branches`.
    """
    if compile_rollout and name not in ("cem", "mppi", "playwm", "hjepa"):
        raise ValueError("compile_rollout applies to the cem, mppi, playwm, and hjepa planners only")
    if shared_history and name not in ("cem", "mppi"):
        raise ValueError("shared_history applies to the cem and mppi planners only")
    if name == "cem":
        return CEMSolver(model, horizon=horizon, num_samples=num_samples, topk=max(1, num_samples // 10), n_steps=n_steps,
                         max_batch=max_batch, amp=amp, compile_rollout=compile_rollout, shared_history=shared_history)  # fmt: skip
    if name == "mppi":
        return MPPISolver(model, horizon=horizon, num_samples=num_samples, n_steps=n_steps, max_batch=max_batch,
                          noise_std=noise_std, amp=amp, compile_rollout=compile_rollout, shared_history=shared_history)  # fmt: skip
    if name == "grad":
        return GradientPlanner(model, horizon=horizon, n_steps=n_steps, amp=amp)
    if name == "direct":
        if amp != "none":
            raise ValueError("amp does not apply to the direct planner, which does not roll out candidates")
        return DirectPlanner(model, horizon=horizon, intent_mode=intent_mode)
    if name == "playwm":
        return PlayWMPlanner(
            model, horizon=horizon, num_samples=num_samples, sigma=playwm_sigma, hold=playwm_hold,
            score=playwm_score, max_batch=max_batch, amp=amp, compile_rollout=compile_rollout, seed=seed,
        )  # fmt: skip
    if name == "hjepa":
        return HierarchicalPlanner(
            model, horizon=horizon, upper_horizon=upper_horizon, num_samples=num_samples, n_steps=n_steps,
            cost_level=cost_level, action_cost_weight=action_cost_weight, max_batch=max_batch, amp=amp,
            compile_rollout=compile_rollout, seed=seed,
        )  # fmt: skip
    raise ValueError(f"Unknown planner={name!r}")
