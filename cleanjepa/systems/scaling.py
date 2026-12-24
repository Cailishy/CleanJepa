"""PyTorch-native systems scaling helpers: activation checkpointing, FSDP2, and optional FP8.

All helpers operate cleanly on CleanJepa's flat Transformer encoders, predictors, and composite
models (`ViTEncoder`, `VideoViTEncoder`, `MaskedPredictor`, `ARPredictor`, `TokenPredictor`,
`ACPredictor`, `JEPAWorldModel`, `MultimodalJEPA`) without altering parameter or `state_dict` keys.
"""

from __future__ import annotations

import types
from collections.abc import Callable, Iterator
from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

_BLOCK_LIST_ATTRS = ("blocks", "layers")
_ORIG_FWD_ATTR = "_cleanjepa_ckpt_orig_forward"
_CKPT_FLAG_ATTR = "_cleanjepa_checkpointed"
_CKPT_REENTRANT_ATTR = "_cleanjepa_ckpt_use_reentrant"


def _iter_transformer_block_lists(module: nn.Module) -> Iterator[nn.ModuleList]:
    """Yield every unique non-empty `.blocks` or `.layers` `nn.ModuleList` in `module`."""
    seen: set[int] = set()
    for sub in module.modules():
        for attr in _BLOCK_LIST_ATTRS:
            candidate = getattr(sub, attr, None)
            if isinstance(candidate, nn.ModuleList) and len(candidate) > 0:
                ident = id(candidate)
                if ident not in seen:
                    seen.add(ident)
                    yield candidate


def _resolve_orig_forward(block: nn.Module) -> Callable[..., Any]:
    """Return `block`'s unwrapped forward callable bound to `block`."""
    orig = getattr(block, _ORIG_FWD_ATTR, None)
    if orig is not None:
        return orig
    cls_forward = type(block).forward
    get = getattr(cls_forward, "__get__", None)
    return get(block, type(block)) if callable(get) else cls_forward


def _checkpointed_forward(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
    """Bound-method forward wrapper that stays bound to `self` across `copy.deepcopy`."""
    orig_forward = _resolve_orig_forward(self)
    # Skip checkpoint overhead during eval or no_grad inference (probing, rollouts, planning).
    if not self.training or not torch.is_grad_enabled():
        return orig_forward(*args, **kwargs)
    use_reentrant = bool(getattr(self, _CKPT_REENTRANT_ATTR, False))
    # Reentrant checkpointing needs a differentiable input to compute parameter gradients.
    if not use_reentrant or not any(
        isinstance(arg, torch.Tensor) and arg.requires_grad for arg in (*args, *kwargs.values())
    ):
        return checkpoint(orig_forward, *args, use_reentrant=False, **kwargs)
    if kwargs or not all(isinstance(arg, torch.Tensor) for arg in args):
        pos_tensor_indices = [i for i, arg in enumerate(args) if isinstance(arg, torch.Tensor)]
        kw_tensor_keys = [k for k, val in kwargs.items() if isinstance(val, torch.Tensor)]
        tensor_args = (
            *(args[i] for i in pos_tensor_indices),
            *(kwargs[k] for k in kw_tensor_keys),
        )
        n_pos = len(pos_tensor_indices)

        def _reentrant_call(*t_args: torch.Tensor) -> Any:
            rebuilt_args = list(args)
            for idx, val in zip(pos_tensor_indices, t_args[:n_pos], strict=True):
                rebuilt_args[idx] = val
            rebuilt_kwargs = dict(kwargs)
            for key, val in zip(kw_tensor_keys, t_args[n_pos:], strict=True):
                rebuilt_kwargs[key] = val
            return orig_forward(*rebuilt_args, **rebuilt_kwargs)

        return checkpoint(_reentrant_call, *tensor_args, use_reentrant=True)
    return checkpoint(orig_forward, *args, use_reentrant=True)


def _unwrap_block(block: nn.Module) -> None:
    """Restore a checkpoint-wrapped block's original `forward` method if wrapped."""
    if getattr(block, _CKPT_FLAG_ATTR, False):
        orig = getattr(block, _ORIG_FWD_ATTR, None)
        if orig is not None:
            block.forward = orig  # type: ignore[method-assign]
        else:
            block.__dict__.pop("forward", None)
    for attr in (_ORIG_FWD_ATTR, _CKPT_FLAG_ATTR, _CKPT_REENTRANT_ATTR):
        if attr in block.__dict__:
            delattr(block, attr)


def _wrap_block(block: nn.Module, *, use_reentrant: bool) -> None:
    """Wrap `block.forward` with `checkpoint` while preserving `state_dict` keys."""
    if not getattr(block, _CKPT_FLAG_ATTR, False):
        # Preserve any pre-existing instance-level `forward` override; for standard class methods
        # store None so `_resolve_orig_forward` binds `type(self).forward` dynamically.
        setattr(block, _ORIG_FWD_ATTR, block.__dict__.get("forward"))
    setattr(block, _CKPT_REENTRANT_ATTR, bool(use_reentrant))
    # Bind a module-level function via MethodType (not a closure) so `copy.deepcopy` (e.g.
    # `EMAEncoder(enc)`) rebinds `self` to the cloned block instead of executing the original.
    block.forward = types.MethodType(_checkpointed_forward, block)  # type: ignore[method-assign]
    setattr(block, _CKPT_FLAG_ATTR, True)


def _is_checkpointed_class_forward(block: nn.Module) -> bool:
    """True iff `block.forward` is our checkpoint wrapper around `type(block).forward`."""
    forward = block.__dict__.get("forward")
    return (
        isinstance(forward, types.MethodType)
        and forward.__func__ is _checkpointed_forward
        and forward.__self__ is block
        and block.__dict__[_ORIG_FWD_ATTR] is None
    )


def apply_activation_checkpointing(
    module: nn.Module,
    *,
    every_n: int = 1,
    use_reentrant: bool = False,
) -> nn.Module:
    """Apply selective activation checkpointing to Transformer blocks in `module`.

    Recursively finds `.blocks` and `.layers` `nn.ModuleList` containers across `ViTEncoder`,
    `VideoViTEncoder`, `MaskedPredictor`, `ARPredictor`, `TokenPredictor`, `ACPredictor`, and
    composite models (`JEPAWorldModel`, `MultimodalJEPA`). Wraps each block with index
    `i % every_n == 0` in-place so `state_dict()` keys remain completely unchanged.

    Calling this function repeatedly on the same module is idempotent and cleanly updates which
    blocks are checkpointed.

    Args:
        module: Root `nn.Module` (encoder, predictor, or composite model).
        every_n: Checkpoint every `every_n`-th block (`1` checkpoints all blocks, `2` checkpoints
            even-indexed blocks `0, 2, 4, ...`). Must be `>= 1`.
        use_reentrant: Request reentrant checkpointing (default `False`). Blocks with no tensor
            input requiring gradients use non-reentrant checkpointing to preserve parameter gradients.

    Returns:
        `module` (mutated in-place) for convenient chaining.

    Raises:
        ValueError: `every_n < 1`.
    """
    if every_n < 1:
        raise ValueError(f"every_n must be >= 1, got {every_n}.")
    for block_list in _iter_transformer_block_lists(module):
        for idx, block in enumerate(block_list):
            if idx % every_n == 0:
                _wrap_block(block, use_reentrant=use_reentrant)
            else:
                _unwrap_block(block)
    return module


def remove_activation_checkpointing(module: nn.Module) -> nn.Module:
    """Remove activation checkpointing wrappers previously applied to `module`."""
    for block_list in _iter_transformer_block_lists(module):
        for block in block_list:
            _unwrap_block(block)
    return module


def count_checkpointed_blocks(module: nn.Module) -> int:
    """Return the number of unique Transformer blocks currently wrapped for checkpointing."""
    seen: set[int] = set()
    for block_list in _iter_transformer_block_lists(module):
        for block in block_list:
            if getattr(block, _CKPT_FLAG_ATTR, False):
                seen.add(id(block))
    return len(seen)


def _resolve_fsdp2_apis() -> tuple[Any, Any]:
    """Lazily import PyTorch FSDP2 APIs (`fully_shard`, `MixedPrecisionPolicy`)."""
    try:
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    except ImportError as exc:
        raise RuntimeError(
            "apply_fsdp2 requires PyTorch >= 2.4 with torch.distributed.fsdp.fully_shard "
            f"(detected torch=={torch.__version__})."
        ) from exc
    return fully_shard, MixedPrecisionPolicy


def apply_fsdp2(
    module: nn.Module,
    *,
    mp_dtype: torch.dtype | None = None,
    reshard_after_forward: bool = True,
    mesh: Any | None = None,
) -> nn.Module:
    """Apply PyTorch FSDP2 (`fully_shard`) bottom-up to Transformer blocks and the root `module`.

    Shards every discovered Transformer block inside `.blocks` / `.layers` `nn.ModuleList`s first,
    then shards `module` itself. When `mp_dtype` is specified (e.g. `torch.bfloat16`), creates a
    `MixedPrecisionPolicy(param_dtype=mp_dtype, reduce_dtype=torch.float32)` to keep gradient
    reductions in FP32.

    Args:
        module: Root `nn.Module` to shard.
        mp_dtype: Optional parameter dtype for mixed-precision FSDP2 (e.g. `torch.bfloat16`).
            Gradient reductions always stay in FP32.
        reshard_after_forward: Whether to reshard parameters after forward (ZeRO-3 vs ZeRO-2).
        mesh: Optional `torch.distributed.device_mesh.DeviceMesh` forwarded to `fully_shard`.

    Returns:
        `module` after in-place FSDP2 sharding.

    Raises:
        TypeError: `mp_dtype` is neither `None` nor a `torch.dtype`.
        RuntimeError: PyTorch < 2.4 without `torch.distributed.fsdp.fully_shard`.
    """
    if mp_dtype is not None and not isinstance(mp_dtype, torch.dtype):
        raise TypeError(f"mp_dtype must be a torch.dtype or None, got {type(mp_dtype).__name__}.")

    fully_shard, mixed_precision_policy_cls = _resolve_fsdp2_apis()
    fsdp_kwargs: dict[str, Any] = {"reshard_after_forward": bool(reshard_after_forward)}
    if mp_dtype is not None:
        fsdp_kwargs["mp_policy"] = mixed_precision_policy_cls(
            param_dtype=mp_dtype,
            reduce_dtype=torch.float32,
        )
    if mesh is not None:
        fsdp_kwargs["mesh"] = mesh

    sharded: set[int] = set()
    for block_list in _iter_transformer_block_lists(module):
        for block in block_list:
            ident = id(block)
            if ident not in sharded:
                sharded.add(ident)
                fully_shard(block, **fsdp_kwargs)
    fully_shard(module, **fsdp_kwargs)
    return module


FP8_RECIPES: tuple[str, ...] = ("tensorwise", "rowwise", "rowwise_with_gw_hp")
_FP8_EXCLUDED_LEAF_NAMES = frozenset(
    {
        "head",
        "lm_head",
        "patch_embed",
        "tubelet_embed",
        "token_embed",
        "action_encoder",
        "pred_head",
    }
)


def default_fp8_module_filter(module: nn.Module, fqn: str, *, min_dim: int = 16) -> bool:
    """Default `module_filter_fn` for `apply_fp8`: keep FP8-aligned Transformer `nn.Linear`s.

    Excludes non-`nn.Linear` modules, layers whose `in_features` or `out_features` are not
    divisible by `min_dim` (FP8 tensor cores require multiples of 16), and boundary embedding/head
    projections that are numerically sensitive or too small to benefit from FP8.
    """
    if not isinstance(module, nn.Linear):
        return False
    if module.in_features % min_dim != 0 or module.out_features % min_dim != 0:
        return False
    leaf = fqn.rsplit(".", 1)[-1]
    return leaf not in _FP8_EXCLUDED_LEAF_NAMES


def _resolve_torchao_fp8() -> tuple[Any, Any]:
    """Lazily import `torchao.float8` APIs with an actionable install message."""
    try:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training
    except ImportError as exc:
        raise ImportError(
            "apply_fp8 requires optional dependency 'torchao'. "
            "Install it with `pip install torchao` (or `pip install cleanjepa[fp8]`)."
        ) from exc
    return Float8LinearConfig, convert_to_float8_training


def apply_fp8(
    module: nn.Module,
    *,
    recipe: str = "tensorwise",
    module_filter_fn: Callable[[nn.Module, str], bool] | None = None,
) -> nn.Module:
    """Convert eligible `nn.Linear` layers in `module` to FP8 training via optional `torchao`.

    Follows PyTorch/torchao's standard ordering: load any resume checkpoint first, call
    `apply_fp8`, then apply `apply_fsdp2` / `DistributedDataParallel` / `torch.compile`.
    Loss and regularizer statistics (`SIGReg`, `RDMReg`, `VICReg`) remain in FP32 via
    `disable_autocast`, and `full_state_dict` / `save_pretrained` strip FP8 tensor subclasses so
    exported checkpoints load in plain PyTorch without `torchao`.

    Args:
        module: Root `nn.Module` to convert in-place.
        recipe: `torchao.float8` scaling recipe (`"tensorwise"`, `"rowwise"`, or
            `"rowwise_with_gw_hp"`).
        module_filter_fn: Optional `(mod, fqn) -> bool` selecting `nn.Linear` layers to convert.
            Defaults to `default_fp8_module_filter`.

    Returns:
        `module` after in-place FP8 conversion.

    Raises:
        ValueError: Unknown `recipe`.
        ImportError: `torchao` is not installed.
    """
    if recipe not in FP8_RECIPES:
        raise ValueError(f"Unsupported FP8 recipe {recipe!r}; expected one of {FP8_RECIPES}.")
    cfg_cls, convert_fn = _resolve_torchao_fp8()
    if hasattr(cfg_cls, "from_recipe_name"):
        fp8_cfg = cfg_cls.from_recipe_name(recipe)
    elif recipe == "tensorwise":
        fp8_cfg = cfg_cls()
    else:
        raise RuntimeError(
            f"Installed torchao Float8LinearConfig does not support recipe={recipe!r}; "
            "upgrade torchao or use recipe='tensorwise'."
        )
    filt = default_fp8_module_filter if module_filter_fn is None else module_filter_fn
    convert_fn(module, config=fp8_cfg, module_filter_fn=filt)
    return module


def strip_fp8_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Materialize an optional `torchao` FP8 tensor subclass into a plain `torch.Tensor`.

    Standard `torch.Tensor` inputs are returned untouched; subclasses (e.g. `Float8Tensor`) are
    dequantized or copied into a plain dense tensor so checkpoints and safetensors bundles never
    require `torchao` at load time.
    """
    if type(tensor) is torch.Tensor:
        return tensor
    if hasattr(tensor, "dequantize") and callable(tensor.dequantize):
        tensor = tensor.dequantize()
    if type(tensor) is not torch.Tensor:
        tensor = tensor.to(dtype=torch.float32)
        if type(tensor) is not torch.Tensor:
            tensor = torch.tensor(tensor.detach().cpu().tolist(), dtype=torch.float32)
    return tensor
