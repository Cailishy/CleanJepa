"""Evaluation tools for JEPA world models: collapse diagnostics and rollout error.

- `latent_diagnostics` / `effective_rank`: representation health during training. Low std or low
  effective rank signals collapse; a vanishing temporal delta signals slow-feature collapse.
- `diagnose_training_step` / `RepresentationReport`: side-effect-free training-step snapshot
  combining representation geometry, prediction residuals, gradient norms, and stage timing.
- `rollout_mse`: open-loop autoregressive latent rollout error per step.

Planning success, in the runtime environments of `cleanjepa.worlds`, is measured by the `eval_*`
recipes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from cleanjepa.cost import StepProfiler
from cleanjepa.models.jepa import JEPAWorldModel
from cleanjepa.utils import eval_mode


def _flatten_samples(emb: torch.Tensor) -> torch.Tensor:
    """Convert (B, D), (B, T, D), or (B, T, N, D) -> (M, D) in FP32 without pooling spatial N."""
    x = emb.detach().float()
    if x.ndim == 4:
        # Pool spatial tokens per frame first so static spatial textures cannot inflate rank/std.
        x = x.mean(dim=2)
    if x.ndim == 3:
        x = x.reshape(-1, x.size(-1))
    elif x.ndim != 2:
        raise ValueError(f"Expected 2D, 3D, or 4D tensor, got shape {tuple(emb.shape)}")
    return x


def _spectral_energy(flat: torch.Tensor) -> torch.Tensor:
    centered = flat - flat.mean(dim=0, keepdim=True)
    # PyTorch 2.2 has no MPS SVD. Keep the rest of the diagnostics on the input device.
    if flat.device.type == "mps":
        centered = centered.cpu()
    return torch.linalg.svdvals(centered).square().to(flat.device)


@torch.no_grad()
def effective_rank(emb: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Compute Roy & Vetterli spectral effective rank of centered embeddings in [1, min(M, D)].

    This is scale-invariant, so it cannot detect collapse on its own: embeddings that have shrunk
    to near-zero noise can still score high. Always check it together with `emb_std`.

    Args:
        emb: Latent embeddings of shape (B, D), (B, T, D), or (B, T, N, D).
        eps: Numerical floor for eigenvalues and logarithm.

    Returns:
        Scalar FP32 tensor representing effective dimensionality (1.0 = complete rank collapse).
    """
    eigs = _spectral_energy(_flatten_samples(emb))
    total = eigs.sum()
    if total <= eps:
        return eigs.new_tensor(1.0)
    p = (eigs / total).clamp_min(eps)
    entropy = -(p * p.log()).sum()
    return entropy.exp()


def _embedding_std(emb: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return (_flatten_samples(emb).var(dim=0, unbiased=False) + eps).sqrt()


@torch.no_grad()
def latent_diagnostics(emb: torch.Tensor, eps: float = 1e-6) -> dict[str, torch.Tensor]:
    """Compute representation collapse and temporal dynamics diagnostics in FP32.

    Args:
        emb: Latent embeddings of shape (B, D), (B, T, D), or (B, T, N, D).
        eps: Numerical floor for variance square root.

    Returns:
        Dictionary of detached scalar tensors:
            - `emb_std`: Mean per-dimension standard deviation across samples.
            - `emb_min_std`: Minimum per-dimension std (catches dead dimensions).
            - `eff_rank`: Spectral effective rank in [1, min(M, D)].
            - `delta_norm`: Mean L2 norm of single-step temporal changes (only when T >= 2).
    """
    std = _embedding_std(emb, eps)
    stats: dict[str, torch.Tensor] = {
        "emb_std": std.mean(),
        "emb_min_std": std.min(),
        "eff_rank": effective_rank(emb),
    }

    if emb.ndim >= 3 and emb.size(1) >= 2:
        x = emb.detach().float()
        delta = x[:, 1:] - x[:, :-1]
        stats["delta_norm"] = delta.norm(p=2, dim=-1).mean()

    return stats


def training_log_metrics(emb: torch.Tensor, profiler: StepProfiler | None) -> dict[str, object]:
    """Log a (B, D) batch, preserving the original std floor and computing the spectrum once."""
    if profiler is None:
        return {key: value.item() for key, value in latent_diagnostics(emb).items()}

    report = diagnose_training_step(emb, profiler=profiler)
    # Collapse warnings use unsmoothed variance, unlike the existing training log fields.
    std = _embedding_std(emb)
    return {
        "eff_rank": report.effective_rank,
        "emb_std": std.mean().item(),
        "emb_min_std": std.min().item(),
        "diagnostics": {
            "isotropy": report.isotropy,
            "top1_energy": report.top1_energy,
            "top10_energy": report.top10_energy,
            "warnings": list(report.warnings),
            "stage_ms": report.stage_ms,
            "peak_mib": report.peak_mib,
            "limiting_stage": report.limiting_stage,
        },
    }


@torch.no_grad()
def latent_geometry(emb: torch.Tensor, eps: float = 1e-12) -> dict[str, torch.Tensor]:
    """Summarize the geometry of a frozen representation.

    Args:
        emb: Latent embeddings of shape (B, D), (B, T, D), or (B, T, N, D).
        eps: Numerical floor for the total spectral energy.

    Returns:
        Detached scalar tensors:
            - `effective_rank`: spectral effective rank, as in `effective_rank`.
            - `emb_std` / `emb_min_std`: mean and minimum per-dimension standard deviation.
            - `top1_energy` / `top10_energy`: share of centered squared singular-value energy in
              the largest one or ten directions.
            - `isotropy`: smallest covariance eigenvalue divided by the largest (1 is isotropic,
              0 collapsed or rank-deficient). Per-dimension std alone cannot detect a rank-1
              representation whose columns all have equal variance.
    """
    flat = _flatten_samples(emb)
    energy = _spectral_energy(flat)
    total = energy.sum()
    if total <= eps:
        eff_rank = energy.new_tensor(1.0)
        top1 = top10 = torch.zeros((), device=flat.device, dtype=torch.float32)
        isotropy = torch.zeros((), device=flat.device, dtype=torch.float32)
    else:
        share = energy / total
        p = share.clamp_min(eps)
        eff_rank = (-(p * p.log()).sum()).exp()
        top1 = share[0]
        top10 = share[:10].sum()
        spectrum = energy / max(flat.size(0) - 1, 1)
        isotropy = spectrum.min() / spectrum.max().clamp_min(eps)
    std = flat.var(dim=0, unbiased=False).clamp_min(0.0).sqrt()
    return {
        "effective_rank": eff_rank,
        "emb_std": std.mean(),
        "emb_min_std": std.min(),
        "top1_energy": top1,
        "top10_energy": top10,
        "isotropy": isotropy,
    }


@torch.no_grad()
def noise_invariance(clean_emb: torch.Tensor, noisy_emb: torch.Tensor) -> dict[str, torch.Tensor]:
    """Compare clean and perturbed embeddings after flattening to samples.

    Args:
        clean_emb: Clean embeddings of shape (B, D), (B, T, D), or (B, T, N, D).
        noisy_emb: Perturbed embeddings with the same shape.

    Returns:
        `cosine` (mean cosine similarity) and `mse` (mean squared feature difference).
    """
    clean, noisy = _flatten_samples(clean_emb), _flatten_samples(noisy_emb)
    if clean.shape != noisy.shape:
        raise ValueError(f"clean and noisy embeddings differ in shape: {tuple(clean.shape)} vs {tuple(noisy.shape)}")
    return {
        "cosine": F.cosine_similarity(clean, noisy, dim=-1).mean(),
        "mse": (clean - noisy).square().mean(),
    }


@torch.no_grad()
def rollout_drift(
    pred_emb: torch.Tensor, gt_emb: torch.Tensor, init_steps: int
) -> dict[str, torch.Tensor]:
    """Per-step open-loop rollout error next to a copy-last-state (`identity`) baseline.

    Args:
        pred_emb: Predicted trajectory (B, T, ...) from `model.rollout`, including the first
            `init_steps` ground-truth states.
        gt_emb: Ground-truth trajectory (B, T, ...), same shape as `pred_emb`.
        init_steps: Number of initial ground-truth states; errors are reported for steps after them.

    Returns:
        Per-step `mse_step_k` / `cosine_step_k` and `identity_mse_step_k` /
        `identity_cosine_step_k`, plus `mse_mean` and `identity_mse_mean`.
    """
    if pred_emb.shape != gt_emb.shape:
        raise ValueError(f"pred and gt trajectories differ in shape: {tuple(pred_emb.shape)} vs {tuple(gt_emb.shape)}")
    T = gt_emb.size(1)
    if init_steps < 1 or init_steps >= T:
        raise ValueError(f"init_steps={init_steps} must be in [1, T - 1] for T={T}")
    pred, gt = pred_emb[:, init_steps:].float(), gt_emb[:, init_steps:].float()
    p, g = pred.flatten(2), gt.flatten(2)
    identity = gt_emb[:, init_steps - 1 : init_steps].expand_as(gt_emb[:, init_steps:]).float()
    i = identity.flatten(2)

    mse = (p - g).square().mean(dim=(0, 2))
    cosine = F.cosine_similarity(p, g, dim=-1).mean(dim=0)
    identity_mse = (i - g).square().mean(dim=(0, 2))
    identity_cosine = F.cosine_similarity(i, g, dim=-1).mean(dim=0)
    out: dict[str, torch.Tensor] = {}
    for k in range(mse.size(0)):
        out[f"mse_step_{k + 1}"] = mse[k]
        out[f"cosine_step_{k + 1}"] = cosine[k]
        out[f"identity_mse_step_{k + 1}"] = identity_mse[k]
        out[f"identity_cosine_step_{k + 1}"] = identity_cosine[k]
    out["mse_mean"] = mse.mean()
    out["identity_mse_mean"] = identity_mse.mean()
    return out


@torch.no_grad()
def rollout_mse(
    model: JEPAWorldModel,
    pixels: torch.Tensor,
    actions: torch.Tensor,
    init_steps: int = 1,
) -> dict[str, torch.Tensor]:
    """Measure open-loop autoregressive latent rollout MSE over a trajectory batch.

    Args:
        model: JEPAWorldModel instance.
        pixels: (B, T, C, H, W) trajectory frames with T > init_steps.
        actions: (B, T, A) aligned action sequence.
        init_steps: Number of initial ground-truth frames provided as context (default 1).

    Returns:
        Dictionary with `rollout_mse_1` .. `rollout_mse_{T-init_steps}` and `rollout_mse_mean`.
    """
    T = pixels.size(1)
    if init_steps < 1 or init_steps >= T:
        raise ValueError(f"init_steps={init_steps} must be in [1, T - 1] for T={T}")

    with eval_mode(model):
        gt_emb = model.encode_pixels(pixels)
        pred_emb = model.rollout(gt_emb[:, :init_steps], actions[:, : T - 1])

    err = (pred_emb[:, init_steps:].float() - gt_emb[:, init_steps:].float()).square()
    reduce_dims = (0,) + tuple(range(2, err.ndim))
    per_step = err.mean(dim=reduce_dims)  # (T - init_steps,)

    out: dict[str, torch.Tensor] = {
        f"rollout_mse_{k + 1}": per_step[k] for k in range(per_step.size(0))
    }
    out["rollout_mse_mean"] = per_step.mean()
    return out


@torch.no_grad()
def prediction_residuals(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    group_dim: int = 1,
    eps: float = 1e-8,
) -> dict[str, torch.Tensor]:
    """Per-group raw and variance-normalized prediction residuals in FP32.

    Constant targets can have zero MSE without any predictive signal. Normalize by the
    cross-batch variance of each group. A group with variance at or below `eps` makes
    the unweighted mean NMSE and R² undefined, even if other groups vary.

    Args:
        pred: Predicted representations, at least 3D `(B, G, ..., D)` where `group_dim` indexes
            target blocks `K`, views `V`, or rollout horizon steps `T`.
        target: Target representations with the same shape as `pred`.
        group_dim: Axis indexing target groups or horizon steps (default `1`, must not be `0`).
        eps: Minimum cross-batch target variance for defined `nmse` / `r2` (default `1e-8`).

    Returns:
        Detached FP32 tensors:
            - `mse_by_group`: `(G,)` raw MSE per group.
            - `target_var_by_group`: `(G,)` mean per-feature cross-batch target variance per group.
            - `nmse_by_group`: `(G,)` `mse / target_var`, or `NaN` where `target_var <= eps`.
            - `mse_mean`: scalar mean raw MSE across groups.
            - `target_var_mean`: scalar mean target variance across groups.
            - `nmse_mean`: scalar mean of `nmse_by_group` (`NaN` if any group is degenerate).
            - `r2_mean`: scalar `1 - nmse_mean` (`NaN` if any group is degenerate).
    """
    if pred.shape != target.shape:
        raise ValueError(f"pred and target shapes differ: {tuple(pred.shape)} vs {tuple(target.shape)}.")
    if pred.ndim < 3:
        raise ValueError(f"Expected at least 3D tensors (B, G, ..., D), got shape {tuple(pred.shape)}.")
    dim = group_dim if group_dim >= 0 else pred.ndim + group_dim
    if dim <= 0 or dim >= pred.ndim - 1:
        raise ValueError(f"group_dim={group_dim} must select a group axis in [1, {pred.ndim - 2}].")
    if eps < 0:
        raise ValueError(f"eps must be >= 0, got {eps}.")

    p = pred.detach().float().movedim(dim, 1)  # (B, G, ..., D)
    t = target.detach().float().movedim(dim, 1)  # (B, G, ..., D)
    reduce_dims = (0,) + tuple(range(2, p.ndim))
    mse_by_group = (p - t).square().mean(dim=reduce_dims)  # (G,)

    # Measure cross-batch variance per (group, ..., feature), then average over non-group axes.
    t_centered = t - t.mean(dim=0, keepdim=True)
    target_var_by_group = t_centered.square().mean(dim=reduce_dims)  # (G,)
    variance = target_var_by_group.masked_fill(target_var_by_group <= eps, float("nan"))
    nmse_by_group = mse_by_group / variance
    nmse_mean = nmse_by_group.mean()
    return {
        "mse_by_group": mse_by_group,
        "target_var_by_group": target_var_by_group,
        "nmse_by_group": nmse_by_group,
        "mse_mean": mse_by_group.mean(),
        "target_var_mean": target_var_by_group.mean(),
        "nmse_mean": nmse_mean,
        "r2_mean": 1.0 - nmse_mean,
    }


@torch.no_grad()
def gradient_norms(modules: Mapping[str, nn.Module]) -> dict[str, float]:
    """Compute exact FP32 L2 gradient norms per named module and across all unique parameters.

    Args:
        modules: Mapping from component name (e.g. `"encoder"`, `"predictor"`) to `nn.Module`.

    Returns:
        Dictionary with one float L2 norm per module plus `"total"` (deduplicated across shared
        parameters). Modules with no gradients report `0.0`.
    """
    all_seen: dict[int, torch.Tensor] = {}
    per_module: list[tuple[str, list[torch.Tensor]]] = []
    for name, module in modules.items():
        mod_norms: list[torch.Tensor] = []
        seen: set[int] = set()
        for param in module.parameters():
            pid = id(param)
            if pid in seen or param.grad is None:
                continue
            seen.add(pid)
            sq_norm = all_seen.get(pid)
            if sq_norm is None:
                g = param.grad
                grad_tensor = g.full_tensor() if hasattr(g, "full_tensor") else g
                sq_norm = grad_tensor.detach().float().square().sum()
                all_seen[pid] = sq_norm
            mod_norms.append(sq_norm)
        per_module.append((name, mod_norms))

    if not all_seen:
        out = {name: 0.0 for name, _ in per_module}
        out["total"] = 0.0
        return out

    ref_device = next(iter(all_seen.values())).device
    zero = torch.zeros((), device=ref_device, dtype=torch.float32)

    def _sum_scalars(tensors: list[torch.Tensor]) -> torch.Tensor:
        if not tensors:
            return zero
        items = [t if t.device == ref_device else t.to(ref_device) for t in tensors]
        return items[0] if len(items) == 1 else torch.stack(items).sum()

    totals = [_sum_scalars(mod_norms) for _, mod_norms in per_module]
    totals.append(_sum_scalars(list(all_seen.values())))
    sq_values = torch.stack(totals).tolist()

    out = {
        name: math.sqrt(sq_val)
        for (name, _), sq_val in zip(per_module, sq_values[:-1], strict=True)
    }
    out["total"] = math.sqrt(sq_values[-1])
    return out


@dataclass(frozen=True)
class RepresentationReport:
    """Side-effect-free training-step snapshot of representation health, residuals, and cost."""

    effective_rank: float
    emb_std: float
    emb_min_std: float
    top1_energy: float
    top10_energy: float
    isotropy: float
    pred_mse: float | None = None
    target_var: float | None = None
    nmse: float | None = None
    r2: float | None = None
    grad_norms: dict[str, float] | None = None
    stage_ms: dict[str, float] | None = None
    peak_mib: dict[str, float | None] | None = None
    limiting_stage: str | None = None
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable dictionary summary of the report."""
        return {
            "effective_rank": self.effective_rank,
            "emb_std": self.emb_std,
            "emb_min_std": self.emb_min_std,
            "top1_energy": self.top1_energy,
            "top10_energy": self.top10_energy,
            "isotropy": self.isotropy,
            "pred_mse": self.pred_mse,
            "target_var": self.target_var,
            "nmse": self.nmse,
            "r2": self.r2,
            "grad_norms": dict(self.grad_norms) if self.grad_norms is not None else None,
            "stage_ms": dict(self.stage_ms) if self.stage_ms is not None else None,
            "peak_mib": dict(self.peak_mib) if self.peak_mib is not None else None,
            "limiting_stage": self.limiting_stage,
            "warnings": list(self.warnings),
        }


@torch.no_grad()
def diagnose_training_step(
    embeddings: torch.Tensor,
    *,
    pred: torch.Tensor | None = None,
    target: torch.Tensor | None = None,
    group_dim: int = 1,
    modules: Mapping[str, nn.Module] | None = None,
    profiler: Any | None = None,
    rank_collapse_threshold: float = 2.0,
    var_collapse_threshold: float = 1e-4,
    grad_vanish_threshold: float = 1e-7,
) -> RepresentationReport:
    """Diagnose representation geometry, prediction residuals, gradients, and stage timings.

    Runs strictly under `torch.no_grad()` without touching RNG state or mutating module
    parameters, buffers, gradients, or training mode.

    Args:
        embeddings: Latent embeddings of shape `(B, D)`, `(B, T, D)`, or `(B, T, N, D)`.
        pred: Optional predicted representations `(B, G, ..., D)`. Must be paired with `target`.
        target: Optional target representations matching `pred`. Must be paired with `pred`.
        group_dim: Axis indexing target groups for `prediction_residuals` (default `1`).
        modules: Optional mapping of component names to `nn.Module` for `gradient_norms`.
        profiler: Optional `StepProfiler`-compatible object exposing `summary()` and
            `limiting_stage()`.
        rank_collapse_threshold: Emit `"low_rank"` when `effective_rank` falls below this value.
        var_collapse_threshold: Emit `"low_variance"` when `emb_std` falls below this value, and
            `"constant_target"` when `target_var` is at or below `var_collapse_threshold ** 2`.
        grad_vanish_threshold: Emit `"vanishing_grad"` when total gradient norm falls below this.

    Returns:
        `RepresentationReport` populated with scalar metrics, optional residual/gradient/profiler
        summaries, and explicit diagnostic warning tags.
    """
    if (pred is None) != (target is None):
        raise ValueError("pred and target must both be provided or both be None.")
    if rank_collapse_threshold < 0:
        raise ValueError(f"rank_collapse_threshold must be >= 0, got {rank_collapse_threshold}.")
    if var_collapse_threshold < 0:
        raise ValueError(f"var_collapse_threshold must be >= 0, got {var_collapse_threshold}.")
    if grad_vanish_threshold < 0:
        raise ValueError(f"grad_vanish_threshold must be >= 0, got {grad_vanish_threshold}.")

    geom = latent_geometry(embeddings)
    eff_rank = float(geom["effective_rank"].item())
    emb_std = float(geom["emb_std"].item())
    emb_min_std = float(geom["emb_min_std"].item())
    top1_energy = float(geom["top1_energy"].item())
    top10_energy = float(geom["top10_energy"].item())
    isotropy = float(geom["isotropy"].item())

    pred_mse: float | None = None
    target_var: float | None = None
    nmse: float | None = None
    r2: float | None = None
    if pred is not None and target is not None:
        res = prediction_residuals(pred, target, group_dim=group_dim)
        pred_mse = float(res["mse_mean"].item())
        target_var = float(res["target_var_mean"].item())
        nmse = float(res["nmse_mean"].item())
        r2 = float(res["r2_mean"].item())

    grads = gradient_norms(modules) if modules is not None else None

    stage_ms: dict[str, float] | None = None
    peak_mib: dict[str, float | None] | None = None
    limiting_stage: str | None = None
    if profiler is not None:
        prof_summary = profiler.summary()
        if prof_summary:
            stage_ms = {name: float(stat.total_ms) for name, stat in prof_summary.items()}
            peak_mib = {
                name: None if stat.peak_mib is None else float(stat.peak_mib)
                for name, stat in prof_summary.items()
            }
            limiting_stage = str(profiler.limiting_stage())

    warnings: list[str] = []
    if eff_rank < rank_collapse_threshold:
        warnings.append("low_rank")
    if emb_std < var_collapse_threshold:
        warnings.append("low_variance")
    if target_var is not None and (
        target_var <= var_collapse_threshold**2 or (nmse is not None and math.isnan(nmse))
    ):
        warnings.append("constant_target")
    if grads is not None and grads.get("total", 0.0) < grad_vanish_threshold:
        warnings.append("vanishing_grad")
    if nmse is not None and not math.isnan(nmse) and nmse >= 1.0:
        warnings.append("high_nmse")

    return RepresentationReport(
        effective_rank=eff_rank,
        emb_std=emb_std,
        emb_min_std=emb_min_std,
        top1_energy=top1_energy,
        top10_energy=top10_energy,
        isotropy=isotropy,
        pred_mse=pred_mse,
        target_var=target_var,
        nmse=nmse,
        r2=r2,
        grad_norms=grads,
        stage_ms=stage_ms,
        peak_mib=peak_mib,
        limiting_stage=limiting_stage,
        warnings=tuple(warnings),
    )
