"""Helpers shared by the CEM, MPPI, and gradient planners."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any

import torch

from cleanjepa.accel import disable_autocast
from cleanjepa.models.jepa import JEPAWorldModel
from cleanjepa.models.predictor import ARPredictor

AMP_DTYPES = {"bf16": torch.bfloat16}


def check_amp(amp: str) -> str:
    """Validate a planner autocast setting (`none` or `bf16`)."""
    if amp not in ("none", *AMP_DTYPES):
        raise ValueError(f"amp must be 'none' or one of {tuple(AMP_DTYPES)}, got {amp!r}")
    return amp


def check_shared_history(
    enabled: bool, model: Any, custom_rollout: bool = False, *, require_eval: bool = False
) -> bool:
    """Validate and return `shared_history` for a planner or `rollout_costs`."""
    if not enabled:
        return False
    if custom_rollout:
        raise ValueError("shared_history=True conflicts with compile_rollout or rollout_fn")
    if (type(model) is not JEPAWorldModel or model.representation != "cls"
            or type(model.predictor) is not ARPredictor
            or "rollout" in model.__dict__ or "predict" in model.__dict__):
        raise ValueError("shared_history=True needs a standard representation='cls' JEPAWorldModel")
    if require_eval and any(m.training for m in model.modules()):
        raise ValueError("shared_history=True requires model in eval mode")
    return True


def _autocast(amp: str, device: torch.device) -> AbstractContextManager:
    """Autocast the world-model forward pass only; callers run cost math outside it."""
    if amp == "none":
        # Explicitly disable an ambient autocast so the default path stays FP32.
        return disable_autocast(device)
    if amp not in AMP_DTYPES:
        raise ValueError(f"amp must be 'none' or one of {tuple(AMP_DTYPES)}, got {amp!r}")
    if device.type not in ("cpu", "cuda"):
        raise RuntimeError(f"amp={amp} needs a CPU or CUDA device, got {device.type}")
    return torch.autocast(device_type=device.type, dtype=AMP_DTYPES[amp])


def compile_rollout_fn(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Compile a rollout callable with CUDA graphs, or return `fn` itself where compiling fails.

    A plain function wraps `fn`, so a bound method compiles like any other callable. Outputs of the
    compiled callable are buffers reused across calls: clone what must outlive the next call.
    """

    def rollout(*args: Any) -> Any:
        return fn(*args)

    try:
        return torch.compile(rollout, mode="reduce-overhead")
    except Exception:  # pragma: no cover - unsupported compiler/backend
        return fn


@torch.no_grad()
def prepare_context(
    model: JEPAWorldModel,
    init_pixels: torch.Tensor,
    goal_pixels: torch.Tensor,
    action_dim: int,
    past_actions: torch.Tensor | None,
    num_candidates: int,
    amp: str = "none",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode the history and goal, and repeat the history for S candidate plans.

    Args:
        model: World model in eval mode.
        init_pixels: (B, H, C, H_img, W_img) history frames.
        goal_pixels: (B, 1, C, H_img, W_img) goal frame.
        action_dim: Action dimension A.
        past_actions: Optional (B, H - 1, A) actions between history frames (zeros if omitted).
        num_candidates: Number of candidate plans S per batch item.
        amp: Autocast dtype for the encoder (`none` or `bf16`). The returned latents are FP32.

    Returns:
        Initial latents (B * S, H, ...), past actions (B * S, H - 1, A), and goal latents (B, 1, ...).
    """
    B, H = init_pixels.shape[:2]
    S = num_candidates
    # H history frames have H - 1 transitions between them; action[H - 1] is the first planned action.
    # Any other length would silently shift every planned action in time.
    expected = (B, H - 1, action_dim)
    if past_actions is None:
        past_actions = torch.zeros(expected, device=init_pixels.device)
    elif tuple(past_actions.shape) != expected:
        raise ValueError(f"past_actions must have shape (B, H - 1, A) = {expected}, got {tuple(past_actions.shape)}")

    with _autocast(amp, init_pixels.device):
        init_emb = model.encode_pixels(init_pixels)  # (B, H, ...)
        goal_emb = model.encode_pixels(goal_pixels)[:, -1:]  # (B, 1, ...)
    # Autocast may return bf16 latents; the planner and goal cost always work in FP32.
    return (
        init_emb.float().repeat_interleave(S, dim=0),
        past_actions.repeat_interleave(S, dim=0),
        goal_emb.float(),
    )


@torch.no_grad()
def rollout_costs(
    model: JEPAWorldModel,
    init_emb: torch.Tensor,
    past_actions: torch.Tensor,
    candidates: torch.Tensor,
    goal_emb: torch.Tensor,
    max_batch: int | None = None,
    amp: str = "none",
    rollout_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    shared_history: bool = False,
) -> torch.Tensor:
    """Roll out every candidate plan and score it against the goal.

    Candidates are independent in eval mode, so rolling them out `max_batch` rows at a time gives
    the same costs while bounding peak memory. Score each chunk before the next rollout so only
    scalar costs, rather than all B * S final patch embeddings, accumulate across chunks.

    Args:
        model: World model in eval mode.
        init_emb: (B, H, ...) encoded history.
        past_actions: (B, H - 1, A) actions between history frames.
        candidates: (B, S, K, A) candidate action plans.
        goal_emb: (B, 1, ...) goal latents.
        max_batch: Candidate rollouts per chunk (None: all B * S at once).
        amp: Autocast dtype for the rollout (`none` or `bf16`). Costs stay FP32.
        rollout_fn: Optional callable replacing `model.rollout`, for compiled or captured rollouts.
        shared_history: Reuse shared history via `JEPAWorldModel.predict_branches` (eval CLS only).

    Returns:
        (B, S) goal costs.
    """
    B, S, K, A = candidates.shape
    if check_shared_history(shared_history, model, rollout_fn is not None, require_eval=True):
        s_step = S if max_batch is None else max(1, max_batch) // B
        if s_step >= 1:
            chunks = []
            for s0 in range(0, S, s_step):
                with _autocast(amp, candidates.device):
                    final = model.predict_branches(
                        init_emb, candidates[:, s0 : s0 + s_step], past_actions=past_actions
                    )[:, :, -1:]
                with disable_autocast(candidates.device):
                    chunks.append(model.goal_cost(final.float(), goal_emb))
                del final
            return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=1)
    flat = candidates.reshape(B * S, K, A)
    step = B * S if max_batch is None else max(1, max_batch)
    costs = []
    rollout = model.rollout if rollout_fn is None else rollout_fn
    for i in range(0, B * S, step):
        item = torch.arange(i, min(i + step, B * S), device=candidates.device) // S  # batch item of each row
        act_seq = torch.cat([past_actions[item], flat[i : i + step]], dim=1)  # (rows, H - 1 + K, A)
        with _autocast(amp, candidates.device):
            final = rollout(init_emb[item], act_seq)[:, -1:]
        with disable_autocast(candidates.device):
            if step >= B * S:
                # Broadcast each goal over its S candidates without materializing S copies.
                return model.goal_cost(final.float().reshape(B, S, *final.shape[1:]), goal_emb)
            # A chunk may straddle tasks. Treat each row as one candidate for its own goal.
            costs.append(model.goal_cost(final.float().unsqueeze(1), goal_emb[item]))
        del final  # Release the trajectory view before the next (possibly captured) rollout.
    return torch.cat(costs).reshape(B, S)
