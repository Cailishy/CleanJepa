"""Systems scaling helpers (activation checkpointing, FSDP2) and optional Triton kernels."""

from __future__ import annotations

from cleanjepa.systems.kernels import (
    HAS_TRITON,
    fused_apply_rope,
    fused_apply_rope_qk,
    fused_sigreg_epps_pulley,
)
from cleanjepa.systems.mps_kernels import (
    HAS_MPS_SHADERS,
    mps_rdmreg_loss,
    mps_sigreg_epps_pulley,
    mps_visreg_shape_loss,
)
from cleanjepa.systems.prefix_attn_kernel import fused_branch_prefix_attention
from cleanjepa.systems.rdmreg_kernel import fused_rdmreg_loss
from cleanjepa.systems.scaling import (
    FP8_RECIPES,
    apply_activation_checkpointing,
    apply_fp8,
    apply_fsdp2,
    count_checkpointed_blocks,
    default_fp8_module_filter,
    remove_activation_checkpointing,
    strip_fp8_tensor,
)

__all__ = [
    "FP8_RECIPES",
    "HAS_MPS_SHADERS",
    "HAS_TRITON",
    "apply_activation_checkpointing",
    "apply_fp8",
    "apply_fsdp2",
    "count_checkpointed_blocks",
    "default_fp8_module_filter",
    "fused_apply_rope",
    "fused_apply_rope_qk",
    "fused_branch_prefix_attention",
    "fused_rdmreg_loss",
    "fused_sigreg_epps_pulley",
    "mps_rdmreg_loss",
    "mps_sigreg_epps_pulley",
    "mps_visreg_shape_loss",
    "remove_activation_checkpointing",
    "strip_fp8_tensor",
]
