"""Systems scaling helpers (activation checkpointing, FSDP2) and optional Triton kernels."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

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

if TYPE_CHECKING:
    from cleanjepa.systems.mps_kernels import (
        HAS_MPS_SHADERS,
        mps_rdmreg_loss,
        mps_sigreg_epps_pulley,
        mps_visreg_shape_loss,
    )
    from cleanjepa.systems.prefix_attn_kernel import (
        HAS_TRITON_BACKWARD,
        fused_branch_prefix_attention,
    )
    from cleanjepa.systems.rdmreg_kernel import fused_rdmreg_loss
    from cleanjepa.systems.rope_kernel import fused_apply_rope, fused_apply_rope_qk
    from cleanjepa.systems.sigreg_kernel import HAS_TRITON, fused_sigreg_epps_pulley

_KERNEL_MODULES = {
    "HAS_TRITON": "sigreg_kernel",
    "HAS_TRITON_BACKWARD": "prefix_attn_kernel",
    "fused_apply_rope": "rope_kernel",
    "fused_apply_rope_qk": "rope_kernel",
    "fused_branch_prefix_attention": "prefix_attn_kernel",
    "fused_rdmreg_loss": "rdmreg_kernel",
    "fused_sigreg_epps_pulley": "sigreg_kernel",
    "HAS_MPS_SHADERS": "mps_kernels",
    "mps_rdmreg_loss": "mps_kernels",
    "mps_sigreg_epps_pulley": "mps_kernels",
    "mps_visreg_shape_loss": "mps_kernels",
}


def __getattr__(name: str) -> Any:
    if name not in _KERNEL_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{_KERNEL_MODULES[name]}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "FP8_RECIPES",
    "HAS_MPS_SHADERS",
    "HAS_TRITON",
    "HAS_TRITON_BACKWARD",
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
