"""CleanJepa: minimal, composable PyTorch implementations of JEPA and latent world models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

# Acceleration
from cleanjepa.accel import (
    enable_determinism,
    enable_fast_math,
    gpu_normalize_pixels,
    make_adamw,
    maybe_compile,
    pick_device,
    synchronize,
)

# Checkpoints
from cleanjepa.checkpoint import (
    CHECKPOINT_FORMAT,
    build_world_model,
    export_world_model,
    export_world_model_safetensors,
    load_world_model,
    save_world_model,
)

# Configs
from cleanjepa.configs import (
    DataConfig,
    EncoderConfig,
    MaskingConfig,
    ObjectiveConfig,
    OptimConfig,
    PredictorConfig,
    SystemConfig,
    TrainConfig,
    WorldModelConfig,
    apply_overrides,
    config_mismatches,
    from_dict,
    load_config,
    parse_config_cli,
    save_config,
    to_dict,
)

# Cost analysis (CleanJepa 2.0)
from cleanjepa.cost import (
    VALID_COST_STRATEGIES,
    BackendSelection,
    StageSummary,
    StepProfiler,
    TransformerCost,
    estimate_branch_attention_cost,
    estimate_plan_cost,
    estimate_transformer_cost,
    select_shared_prefix_backend,
)

# Data
from cleanjepa.data import (
    FrozenFeatureDataset,
    HDF5TrajectoryDataset,
    HDF5VideoClipDataset,
    HFImageDataset,
    ImageFolderDataset,
    SyntheticImageDataset,
    SyntheticVideoDataset,
    VideoClipDataset,
    build_frozen_feature_cache,
    build_image_dataset,
    build_video_dataset,
    episode_groups,
    frozen_cache_key,
    gpu_video_random_resized_crop,
    load_clip_file,
    resolve_data,
    split_episodes,
)
from cleanjepa.data.multimodal import (
    HFMultimodalDataset,
    HFTokenizerAdapter,
    MultimodalPairDataset,
    SimpleHashTokenizer,
    SyntheticMultimodalDataset,
    SyntheticVideoTextDataset,
    VideoTextDataset,
    build_multimodal_dataset,
)

# Disentanglement
from cleanjepa.disentangle import (
    block_recovery,
    fit_block_rotation,
    fit_rotation,
    l1_criterion,
    latent_mcc,
    linear_r2,
    local_jacobians,
    whiten,
)

# Distributed training
from cleanjepa.distributed import all_gather_with_grad, cleanup_distributed, init_distributed

# Evaluation
from cleanjepa.evaluation import (
    RepresentationReport,
    diagnose_training_step,
    effective_rank,
    gradient_norms,
    latent_diagnostics,
    latent_geometry,
    noise_invariance,
    prediction_residuals,
    rollout_drift,
    rollout_mse,
)

# Hub & pretrained weights
from cleanjepa.hub import (
    HUB_FORMAT,
    PRETRAINED_MODELS,
    convert_official_ijepa_state_dict,
    convert_official_vjepa2_ac_state_dict,
    convert_official_vjepa_state_dict,
    from_pretrained,
    list_pretrained_models,
    load_official_ijepa_encoder,
    load_official_vjepa2_ac_predictor,
    load_official_vjepa_encoder,
    load_world_model_for_eval,
    push_to_hub,
    save_pretrained,
)

# Masking
from cleanjepa.masking import (
    MultiBlock2DMasker,
    MultiBlock3DMasker,
    MultiViewGenerator,
    build_masker,
    list_maskers,
    register_masker,
)

# Models
from cleanjepa.models import (
    ACPredictor,
    ActionEmbedder,
    ActionProposer,
    ARPredictor,
    FrozenDINOv2Encoder,
    FrozenEyesAdapter,
    GoalValueCritic,
    HierarchicalLevel,
    HJEPAWorldModel,
    IntentActionActor,
    JEPAWorldModel,
    LatentMLPEncoder,
    LeWAM,
    MaskedPredictor,
    MLPProjector,
    SequenceActionEncoder,
    SplitProjector,
    TokenPredictor,
    VideoViTEncoder,
    ViTEncoder,
    VJEPA2ACWorldModel,
    build_encoder,
    build_predictor,
    hjepa_level_losses,
    import_encoder_modules,
    list_encoders,
    list_predictors,
    register_encoder,
    register_predictor,
)
from cleanjepa.models.multimodal import (
    CrossModalPredictor,
    MultimodalJEPA,
    TextTransformerEncoder,
)

# Optimizers & schedules
from cleanjepa.optim import (
    LARS,
    Muon,
    apply_lr_wd,
    build_lr_schedule,
    build_optimizer,
    constant_lr,
    cosine_lr,
    cosine_weight_decay,
    linear_ema_momentum,
    linear_warmup_weight,
    wsd_lr,
)

# Planners
from cleanjepa.planners import (
    CEMSolver,
    DirectPlanner,
    GradientPlanner,
    HierarchicalPlanner,
    LeWAMPlanner,
    MPCPolicy,
    MPPISolver,
    PlayWMPlanner,
    build_planner,
    decreasing_horizon_schedule,
    hierarchical_horizon_schedules,
)

# Execution primitives (CleanJepa 2.0)
from cleanjepa.primitives import (
    VALID_ATTENTION_BACKENDS,
    encode_once_and_gather,
    execute_branch_transformer,
    execute_ragged_branch_transformer,
    gather_tokens,
    reduce_stat_axes,
    resolve_target,
    shared_prefix_sdpa,
)

# Probes
from cleanjepa.probes import (
    AttentiveProbe,
    DenseLinearProbe,
    attentive_probe_evaluate,
    eval_dense_probe,
    extract_features,
    extract_patch_grids,
    extract_token_features,
    knn_evaluate,
    linear_probe_evaluate,
    load_encoder_checkpoint,
    train_dense_probe,
)

# Provenance
from cleanjepa.provenance import file_fingerprint, run_metadata

# Regularizers
from cleanjepa.regularizers import (
    SADL,
    DINOLoss,
    DSReg,
    EMAEncoder,
    RDMReg,
    SIGReg,
    SVReg,
    VICReg,
    VISReg,
    build_objective,
    list_objectives,
    register_objective,
)

# Prediction relations (CleanJepa 2.0)
from cleanjepa.relations import (
    VALID_EXECUTION_STRATEGIES,
    VALID_VISIBILITIES,
    EquivalenceCheck,
    ExecutionPlan,
    PredictionGraph,
    PredictionRelation,
    ReusePlan,
    VisibilityCheck,
    analyze_reuse,
    check_step_equivalence,
    check_visibility,
    plan_execution,
    visibility_attention_mask,
)

# Result files
from cleanjepa.results import load_results, make_result, paired_p, summarize, wilson, write_result

# Retrieval & zero-shot evaluation
from cleanjepa.retrieval import (
    extract_multimodal_features,
    retrieval_evaluate,
    zeroshot_evaluate,
)

# Systems scaling & kernels (optional CUDA/Triton exports resolved lazily via PEP 562)
from cleanjepa.systems import (
    FP8_RECIPES,
    apply_activation_checkpointing,
    apply_fp8,
    apply_fsdp2,
    default_fp8_module_filter,
    strip_fp8_tensor,
)

# Utilities
from cleanjepa.utils import eval_mode

# Worlds
from cleanjepa.worlds import Grid9World

if TYPE_CHECKING:
    from cleanjepa.systems import (
        HAS_TRITON,
        HAS_TRITON_BACKWARD,
        fused_apply_rope,
        fused_apply_rope_qk,
        fused_branch_prefix_attention,
        fused_rdmreg_loss,
        fused_sigreg_epps_pulley,
    )

__version__ = "1.1.0"

__all__ = [
    # Acceleration
    "enable_determinism",
    "enable_fast_math",
    "gpu_normalize_pixels",
    "make_adamw",
    "maybe_compile",
    "pick_device",
    "synchronize",
    # Checkpoints
    "CHECKPOINT_FORMAT",
    "build_world_model",
    "export_world_model",
    "export_world_model_safetensors",
    "load_world_model",
    "save_world_model",
    # Configs
    "DataConfig",
    "EncoderConfig",
    "MaskingConfig",
    "ObjectiveConfig",
    "OptimConfig",
    "PredictorConfig",
    "SystemConfig",
    "TrainConfig",
    "WorldModelConfig",
    "apply_overrides",
    "config_mismatches",
    "from_dict",
    "load_config",
    "parse_config_cli",
    "save_config",
    "to_dict",
    # Cost analysis (CleanJepa 2.0)
    "VALID_COST_STRATEGIES",
    "BackendSelection",
    "StageSummary",
    "StepProfiler",
    "TransformerCost",
    "estimate_branch_attention_cost",
    "estimate_plan_cost",
    "estimate_transformer_cost",
    "select_shared_prefix_backend",
    # Data
    "FrozenFeatureDataset",
    "HDF5TrajectoryDataset",
    "HDF5VideoClipDataset",
    "HFImageDataset",
    "HFMultimodalDataset",
    "HFTokenizerAdapter",
    "ImageFolderDataset",
    "MultimodalPairDataset",
    "SimpleHashTokenizer",
    "SyntheticImageDataset",
    "SyntheticMultimodalDataset",
    "SyntheticVideoDataset",
    "SyntheticVideoTextDataset",
    "VideoClipDataset",
    "VideoTextDataset",
    "build_frozen_feature_cache",
    "build_image_dataset",
    "build_multimodal_dataset",
    "build_video_dataset",
    "episode_groups",
    "frozen_cache_key",
    "gpu_video_random_resized_crop",
    "load_clip_file",
    "resolve_data",
    "split_episodes",
    # Disentanglement
    "block_recovery",
    "fit_block_rotation",
    "fit_rotation",
    "l1_criterion",
    "latent_mcc",
    "linear_r2",
    "local_jacobians",
    "whiten",
    # Distributed training
    "all_gather_with_grad",
    "cleanup_distributed",
    "init_distributed",
    # Evaluation
    "RepresentationReport",
    "diagnose_training_step",
    "effective_rank",
    "gradient_norms",
    "latent_diagnostics",
    "latent_geometry",
    "noise_invariance",
    "prediction_residuals",
    "rollout_drift",
    "rollout_mse",
    # Hub & pretrained weights
    "HUB_FORMAT",
    "PRETRAINED_MODELS",
    "convert_official_ijepa_state_dict",
    "convert_official_vjepa2_ac_state_dict",
    "convert_official_vjepa_state_dict",
    "from_pretrained",
    "list_pretrained_models",
    "load_official_ijepa_encoder",
    "load_official_vjepa2_ac_predictor",
    "load_official_vjepa_encoder",
    "load_world_model_for_eval",
    "push_to_hub",
    "save_pretrained",
    # Masking
    "MultiBlock2DMasker",
    "MultiBlock3DMasker",
    "MultiViewGenerator",
    "build_masker",
    "list_maskers",
    "register_masker",
    # Models
    "ACPredictor",
    "ActionEmbedder",
    "ActionProposer",
    "ARPredictor",
    "CrossModalPredictor",
    "FrozenDINOv2Encoder",
    "FrozenEyesAdapter",
    "GoalValueCritic",
    "HierarchicalLevel",
    "HJEPAWorldModel",
    "IntentActionActor",
    "JEPAWorldModel",
    "LatentMLPEncoder",
    "LeWAM",
    "MaskedPredictor",
    "MLPProjector",
    "MultimodalJEPA",
    "SequenceActionEncoder",
    "SplitProjector",
    "TextTransformerEncoder",
    "TokenPredictor",
    "VideoViTEncoder",
    "ViTEncoder",
    "VJEPA2ACWorldModel",
    "build_encoder",
    "build_predictor",
    "hjepa_level_losses",
    "import_encoder_modules",
    "list_encoders",
    "list_predictors",
    "register_encoder",
    "register_predictor",
    # Optimizers & schedules
    "LARS",
    "Muon",
    "apply_lr_wd",
    "build_lr_schedule",
    "build_optimizer",
    "constant_lr",
    "cosine_lr",
    "cosine_weight_decay",
    "linear_ema_momentum",
    "linear_warmup_weight",
    "wsd_lr",
    # Planners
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
    # Execution primitives (CleanJepa 2.0)
    "VALID_ATTENTION_BACKENDS",
    "encode_once_and_gather",
    "execute_branch_transformer",
    "execute_ragged_branch_transformer",
    "gather_tokens",
    "reduce_stat_axes",
    "resolve_target",
    "shared_prefix_sdpa",
    # Probes
    "AttentiveProbe",
    "DenseLinearProbe",
    "attentive_probe_evaluate",
    "eval_dense_probe",
    "extract_features",
    "extract_patch_grids",
    "extract_token_features",
    "knn_evaluate",
    "linear_probe_evaluate",
    "load_encoder_checkpoint",
    "train_dense_probe",
    # Provenance
    "file_fingerprint",
    "run_metadata",
    # Prediction relations (CleanJepa 2.0)
    "VALID_EXECUTION_STRATEGIES",
    "VALID_VISIBILITIES",
    "EquivalenceCheck",
    "ExecutionPlan",
    "PredictionGraph",
    "PredictionRelation",
    "ReusePlan",
    "VisibilityCheck",
    "analyze_reuse",
    "check_step_equivalence",
    "check_visibility",
    "plan_execution",
    "visibility_attention_mask",
    # Regularizers
    "DINOLoss",
    "DSReg",
    "EMAEncoder",
    "RDMReg",
    "SADL",
    "SIGReg",
    "SVReg",
    "VICReg",
    "VISReg",
    "build_objective",
    "list_objectives",
    "register_objective",
    # Result files
    "load_results",
    "make_result",
    "paired_p",
    "summarize",
    "wilson",
    "write_result",
    # Retrieval & zero-shot evaluation
    "extract_multimodal_features",
    "retrieval_evaluate",
    "zeroshot_evaluate",
    # Systems scaling & kernels
    "FP8_RECIPES",
    "HAS_TRITON",
    "HAS_TRITON_BACKWARD",
    "apply_activation_checkpointing",
    "apply_fp8",
    "apply_fsdp2",
    "default_fp8_module_filter",
    "fused_apply_rope",
    "fused_apply_rope_qk",
    "fused_branch_prefix_attention",
    "fused_rdmreg_loss",
    "fused_sigreg_epps_pulley",
    "strip_fp8_tensor",
    # Utilities
    "eval_mode",
    # Worlds
    "Grid9World",
]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from cleanjepa import systems

    value = getattr(systems, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
