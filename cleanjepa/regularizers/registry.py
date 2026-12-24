"""Objective / regularizer registry: build anti-collapse objectives from config mappings or `ObjectiveConfig`.

Built-in objectives:
  - `sigreg`: `SIGReg` (LeJEPA / LeWM Epps-Pulley isotropic Gaussian regularizer)
  - `rdmreg`: `RDMReg` (Rectified LpJEPA / LpWM generalized Gaussian regularizer)
  - `vicreg`: `VICReg` (variance + covariance regularizer)
  - `visreg`: `VISReg` (scale + sliced-Wasserstein shape + center regularizer toward N(0, I))
  - `svreg`: `SVReg` (squared hinge floor on the std along random directions)
  - `dsreg`: `DSReg` (orthogonal rotation head for disentangled coordinates)
  - `sadl`: `SADL` (encoder-to-latent information bridge wrapping an output regularizer)
  - `ema`: `EMAEncoder` (exponential moving average target encoder; requires `online_encoder`)
  - `dino`: `DINOLoss` (DINO multi-view self-distillation with teacher centering & sharpening)
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any

from torch import nn

from cleanjepa.configs.schema import ObjectiveConfig
from cleanjepa.regularizers.dino import DINOLoss
from cleanjepa.regularizers.dsreg import DSReg
from cleanjepa.regularizers.ema import EMAEncoder
from cleanjepa.regularizers.rdmreg import RDMReg
from cleanjepa.regularizers.sadl import SADL
from cleanjepa.regularizers.sigreg import SIGReg
from cleanjepa.regularizers.svreg import SVReg
from cleanjepa.regularizers.vicreg import VICReg
from cleanjepa.regularizers.visreg import VISReg

ObjectiveBuilder = Callable[[Mapping[str, object]], nn.Module]

OBJECTIVES: dict[str, ObjectiveBuilder] = {}


def _as_objective_mapping(
    cfg: Mapping[str, object] | ObjectiveConfig, online_encoder: nn.Module | None = None
) -> dict[str, Any]:
    if isinstance(cfg, Mapping):
        mapped: dict[str, Any] = dict(cfg)
    elif dataclasses.is_dataclass(cfg) and not isinstance(cfg, type):
        raw: dict[str, Any] = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)}
        extra = raw.pop("extra", {}) or {}
        mapped = {**extra, **raw}
        mapped["objective"] = mapped.get("name", "ema")
    else:
        raise TypeError(f"Expected Mapping or ObjectiveConfig, got {type(cfg).__name__}")
    if online_encoder is not None:
        mapped["online_encoder"] = online_encoder
    return mapped


def register_objective(name: str, builder: ObjectiveBuilder) -> None:
    """Register an objective / regularizer builder under `name`.

    Re-registering a name raises `ValueError` so a typo cannot silently overwrite a built-in.
    """
    if not name:
        raise ValueError("objective name must not be empty")
    if name in OBJECTIVES:
        raise ValueError(f"objective {name!r} is already registered")
    OBJECTIVES[name] = builder


def list_objectives() -> list[str]:
    """Return the sorted names of all registered objectives."""
    return sorted(OBJECTIVES)


def build_objective(
    cfg: Mapping[str, object] | ObjectiveConfig,
    *,
    online_encoder: nn.Module | None = None,
) -> nn.Module:
    """Build the objective named by `cfg["objective"]` / `ObjectiveConfig.name`.

    Args:
        cfg: Resolved objective config mapping or `ObjectiveConfig`.
        online_encoder: Required when building `"ema"` (`EMAEncoder`).
    """
    mapping = _as_objective_mapping(cfg, online_encoder=online_encoder)
    name = str(mapping.get("objective", mapping.get("name", "sigreg")))
    builder = OBJECTIVES.get(name)
    if builder is None:
        raise ValueError(f"Unknown objective {name!r}; registered objectives are {sorted(OBJECTIVES)}.")
    try:
        return builder(mapping)
    except KeyError as error:
        raise ValueError(f"objective {name!r} needs config key {error.args[0]!r}") from error


def _build_sigreg(cfg: Mapping[str, object]) -> nn.Module:
    knots = cfg.get("knots")
    return SIGReg(
        knots=None if knots is None else int(knots),
        num_proj=int(cfg.get("num_proj", 1024)),
        token_mode=str(cfg.get("token_mode", "framemean")),
        quadrature=str(cfg.get("quadrature", "trapezoid")),
        use_triton=bool(cfg.get("use_triton", False)),
    )


def _build_rdmreg(cfg: Mapping[str, object]) -> nn.Module:
    sigma = cfg.get("sigma")
    proj_chunk_size = cfg.get("proj_chunk_size")
    return RDMReg(
        p=float(cfg.get("p", 1.0)),
        mu=float(cfg.get("mu", 0.0)),
        sigma=None if sigma is None else float(sigma),
        num_proj=int(cfg.get("num_proj", 8192)),
        proj_chunk_size=None if proj_chunk_size is None else int(proj_chunk_size),
        use_triton=bool(cfg.get("use_triton", False)),
    )


def _build_vicreg(cfg: Mapping[str, object]) -> nn.Module:
    return VICReg(
        std_weight=float(cfg.get("std_weight", 25.0)),
        cov_weight=float(cfg.get("cov_weight", 1.0)),
        target_std=float(cfg.get("target_std", 1.0)),
        eps=float(cfg.get("eps", 1e-4)),
        std_correction=int(cfg.get("std_correction", 1)),
    )


def _build_visreg(cfg: Mapping[str, object]) -> nn.Module:
    return VISReg(
        num_proj=int(cfg.get("num_proj", 2048)),
        scale_weight=float(cfg.get("scale_weight", 1.0)),
        shape_weight=float(cfg.get("shape_weight", 1.0)),
        center_weight=float(cfg.get("center_weight", 1.0)),
        eps=float(cfg.get("eps", 1e-6)),
    )


def _build_svreg(cfg: Mapping[str, object]) -> nn.Module:
    return SVReg(
        num_proj=int(cfg.get("num_proj", 1024)),
        target_std=float(cfg.get("target_std", 1.0)),
        eps=float(cfg.get("eps", 1e-4)),
        correction=int(cfg.get("correction", 1)),
        pool_time=bool(cfg.get("pool_time", False)),
    )


def _build_dsreg(cfg: Mapping[str, object]) -> nn.Module:
    return DSReg(
        dim=int(cfg["dim"]),
        k=int(cfg.get("k", 32)),
        ridge=float(cfg.get("ridge", 1e-3)),
        anchors=int(cfg.get("anchors", 256)),
        momentum=float(cfg.get("momentum", 0.99)),
        eps=float(cfg.get("eps", 1e-6)),
    )


def _build_sadl(cfg: Mapping[str, object]) -> nn.Module:
    inner = cfg.get("output_regularizer")
    if inner is None:
        inner_mod: nn.Module = _build_sigreg(cfg)
    elif isinstance(inner, nn.Module):
        inner_mod = inner
    elif isinstance(inner, (Mapping, ObjectiveConfig)):
        inner_mod = build_objective(inner)
    else:
        raise ValueError(f"Unsupported output_regularizer={inner!r} for SADL")
    return SADL(
        output_regularizer=inner_mod,
        ridge=float(cfg.get("ridge", 1e-3)),
        snr=float(cfg.get("snr", 9.0)),
        demand_alpha=float(cfg.get("demand_alpha", 0.5)),
        eps=float(cfg.get("eps", 1e-6)),
    )


def _build_ema(cfg: Mapping[str, object]) -> nn.Module:
    online = cfg.get("online_encoder")
    if not isinstance(online, nn.Module):
        raise ValueError("objective 'ema' requires online_encoder=<nn.Module>")
    return EMAEncoder(online)


def _build_dino(cfg: Mapping[str, object]) -> nn.Module:
    raw_dim = cfg.get("out_dim", cfg.get("proj_dim"))
    if raw_dim is None:
        raise KeyError("out_dim")
    return DINOLoss(
        out_dim=int(raw_dim),
        teacher_temp=float(cfg.get("teacher_temp", 0.04)),
        student_temp=float(cfg.get("student_temp", 0.1)),
        center_momentum=float(cfg.get("center_momentum", 0.9)),
    )


register_objective("sigreg", _build_sigreg)
register_objective("rdmreg", _build_rdmreg)
register_objective("vicreg", _build_vicreg)
register_objective("visreg", _build_visreg)
register_objective("svreg", _build_svreg)
register_objective("dsreg", _build_dsreg)
register_objective("sadl", _build_sadl)
register_objective("ema", _build_ema)
register_objective("dino", _build_dino)
