"""Typed dataclass configuration schemas for CleanJepa recipes.

Configs are flat, explicit dataclasses (no multi-level inheritance) that round-trip cleanly
through YAML/JSON presets, CLI overrides, and training checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class EncoderConfig:
    """Configuration for a modality encoder registered in `cleanjepa.models.ENCODERS`."""

    name: str = "vit"
    img_size: int = 224
    patch_size: int = 16
    embed_dim: int = 192
    depth: int = 12
    heads: int = 3
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    in_chans: int = 3
    num_frames: int = 16
    tubelet_size: int = 2
    dinov2_model: str = "dinov2_vits14"
    modules: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class PredictorConfig:
    """Configuration for a latent predictor registered in `cleanjepa.models.PREDICTORS`."""

    name: str = "masked"
    embed_dim: int = 192
    pred_dim: int = 192
    depth: int = 4
    heads: int = 3
    num_tokens: int = 196
    num_mask_tokens: int = 1
    zero_init_mask_tokens: bool = False
    history_size: int = 3
    action_dim: int = 0
    state_dim: int = 0
    grid_size: int = 14
    factorized: bool = False
    mlp_dim: int = 2048
    dim_head: int = 64
    dropout: float = 0.1
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class MaskingConfig:
    """Configuration for masking or multi-view generation in representation JEPA."""

    name: str = "multiblock_2d"
    num_targets: int = 4
    target_scale: tuple[float, float] = (0.15, 0.2)
    context_scale: tuple[float, float] = (0.85, 1.0)
    aspect_ratio: tuple[float, float] = (0.75, 1.5)
    min_keep: int = 10
    num_global_views: int = 2
    num_local_views: int = 6
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ObjectiveConfig:
    """Configuration for a target or anti-collapse objective in `cleanjepa.regularizers.OBJECTIVES`."""

    name: str = "ema"
    weight: float = 1.0
    ema_start: float = 0.996
    ema_end: float = 1.0
    num_proj: int = 1024
    knots: int | None = None
    token_mode: str = "framemean"
    quadrature: str = "trapezoid"
    p: float = 1.0
    mu: float = 0.0
    sigma: float | None = None
    std_weight: float = 25.0
    cov_weight: float = 1.0
    target_std: float = 1.0
    dim: int = 192
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class OptimConfig:
    """Optimizer and learning-rate / weight-decay schedule configuration."""

    optimizer: str = "adamw"
    lr: float = 1e-3
    min_lr: float = 1e-6
    weight_decay: float = 0.04
    weight_decay_end: float = 0.4
    warmup_epochs: int = 10
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    schedule: str = "cosine"


@dataclass
class DataConfig:
    """Dataset source and loader configuration."""

    source: str = "hdf5"
    path: str = ""
    batch_size: int = 64
    num_workers: int = 4
    frameskip: int = 1
    split: str = "train"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class SystemConfig:
    """Hardware, precision, compilation, and seeding configuration."""

    amp: str = "none"
    fp8_recipe: str = "tensorwise"
    compile: bool = False
    seed: int = 0
    device: str = "auto"


@dataclass
class TrainConfig:
    """Top-level configuration composing orthogonal JEPA training components."""

    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    predictor: PredictorConfig = field(default_factory=PredictorConfig)
    masking: MaskingConfig = field(default_factory=MaskingConfig)
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    data: DataConfig = field(default_factory=DataConfig)
    system: SystemConfig = field(default_factory=SystemConfig)
    epochs: int = 100
    save_dir: str = "runs/default"
    resume: str | None = None
    log_every: int = 50
    eval_every: int = 1
    keep_last: int = 0
    log_diagnostics: bool = False  # Profile logged image/video steps on the main rank.


@dataclass
class WMEncoderConfig:
    """Encoder choices of a world-model run (`recipes/train_wm.py`)."""

    name: str = "vit"
    img_size: int = 224
    patch_size: int = 14
    embed_dim: int = 192
    depth: int = 12
    heads: int = 3
    dinov2_model: str = "dinov2_vits14"
    modules: list[str] = field(default_factory=list)


@dataclass
class WMPredictorConfig:
    """Action-conditioned predictor choices of a world-model run."""

    depth: int = 6
    heads: int = 16
    factorized: bool = False


@dataclass
class WMModelConfig:
    """Representation, pooling, and prediction-head choices of a world-model run."""

    rep: str = "cls"
    state_dim: int | None = None  # Compact state width; None = encoder embed_dim.
    pool: int = 2
    head: str = "direct"
    projector_act: str = "gelu"
    no_projector: bool = False
    frozen_eyes: bool = False
    frozen_readout: str = "grid"
    frozen_grid: int = 2
    frozen_adapter: str = "mlp"
    frozen_adapter_hidden: int = 2048
    frozen_cache_dir: str = ""
    predictor_head: str = "mlp"
    rollout_steps: int = 0
    rollout_weight: float = 1.0


@dataclass
class WMObjectiveConfig:
    """Anti-collapse regularizer of a world-model run and its per-regularizer settings."""

    name: str = "sigreg"
    weight: float | None = None
    sigreg_token_mode: str = "framemean"
    sigreg_quadrature: str = "trapezoid"
    rdm_p: float = 1.0
    rdm_mu: float = 0.0
    vicreg_std_correction: int = 1


@dataclass
class WMOptimConfig:
    """Optimizer settings of a world-model run (`warmup_cosine` is computed from the step count)."""

    lr: float = 5e-5
    weight_decay: float = 1e-3
    grad_clip: float = 1.0


@dataclass
class WMDataConfig:
    """HDF5 trajectory source and window/validation settings of a world-model run."""

    path: str = ""
    batch_size: int = 128
    num_workers: int = 4
    frameskip: int = 5
    history_size: int = 3
    val_fraction: float = 0.1
    val_split_seed: int = 0
    val_group_key: str = ""
    val_batches: int = 20


@dataclass
class WMSystemConfig:
    """Precision, compilation, seeding, and determinism of a world-model run."""

    amp: str = "none"
    compile: str = "none"
    seed: int = 3072
    deterministic: bool = False


@dataclass
class IntactConfig:
    """INTACT intent-to-action actor trained next to the world model."""

    enabled: bool = False
    local_weight: float = 0.1
    goal_weight: float = 0.05
    mode: str = "goal_displacement"
    hidden: int = 1024
    depth: int = 3


@dataclass
class DSRegConfig:
    """DSReg rotation head trained on detached embeddings, plus its final post-hoc refit."""

    enabled: bool = False
    lr: float = 1e-2
    k: int = 32
    ridge: float = 1e-3
    anchors: int = 256
    obs_size: int = 16
    momentum: float = 0.99
    refit: int = 512
    refit_steps: int = 1000
    refit_restarts: int = 4


@dataclass
class SplitJEPAConfig:
    """SplitJEPA invariant/variant heads and the stored label that mines matched pairs."""

    enabled: bool = False
    invariant: int | None = None  # None = half of the embedding dimension.
    inv_weight: float = 1.0
    pair_key: str = "pos"
    pair_axis: int = 0
    pair_bins: int = 0


@dataclass
class PlayWMConfig:
    """PlayWM steps-to-goal critic (GCIVL) and action proposer (AWR) on detached latents."""

    enabled: bool = False
    gamma: float = 0.99
    tau: float = 0.5
    ema: float = 0.005
    beta: float = 10.0
    hidden: int = 512
    depth: int = 3
    lr: float = 3e-4


@dataclass
class WorldModelConfig:
    """Top-level configuration of `recipes/train_wm.py`.

    Separate from `TrainConfig`: a world model is action-conditioned and has no masking or EMA
    target sections. The flat legacy flag dict (the `cleanjepa.wm/v1` checkpoint `args`) is derived
    from these sections by the recipe, so a YAML config and the equivalent flags train the same
    model.
    """

    encoder: WMEncoderConfig = field(default_factory=WMEncoderConfig)
    predictor: WMPredictorConfig = field(default_factory=WMPredictorConfig)
    model: WMModelConfig = field(default_factory=WMModelConfig)
    objective: WMObjectiveConfig = field(default_factory=WMObjectiveConfig)
    optim: WMOptimConfig = field(default_factory=WMOptimConfig)
    data: WMDataConfig = field(default_factory=WMDataConfig)
    system: WMSystemConfig = field(default_factory=WMSystemConfig)
    intact: IntactConfig = field(default_factory=IntactConfig)
    dsreg: DSRegConfig = field(default_factory=DSRegConfig)
    splitjepa: SplitJEPAConfig = field(default_factory=SplitJEPAConfig)
    playwm: PlayWMConfig = field(default_factory=PlayWMConfig)
    sadl_weight: float = 0.0
    epochs: int = 10
    save_dir: str | None = None
    resume: str | None = None
    log_every: int = 50
    keep_last: int = 0
    wandb: bool = False
    wandb_project: str = "cleanjepa"
    run_name: str | None = None
