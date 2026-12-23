"""Masking and multi-view generation primitives and registry in pure PyTorch.

Built-in maskers:
  - `multiblock_2d`: `MultiBlock2DMasker` (I-JEPA 2D multi-block context & target masks)
  - `multiblock_3d`: `MultiBlock3DMasker` (V-JEPA 3D tubelet multi-block masks)
  - `multiview`: `MultiViewGenerator` (LeJEPA global + local views via batched `F.grid_sample`)
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from typing import Any

from cleanjepa.configs.schema import MaskingConfig
from cleanjepa.masking.multiblock import MultiBlock2DMasker, MultiBlock3DMasker
from cleanjepa.masking.multiview import MultiViewGenerator

MaskerBuilder = Callable[[Mapping[str, object]], Any]

MASKERS: dict[str, MaskerBuilder] = {}


def _as_pair(val: object, default: tuple[float, float]) -> tuple[float, float]:
    if val is None:
        return default
    if isinstance(val, (tuple, list)) and len(val) == 2:
        return (float(val[0]), float(val[1]))
    raise ValueError(f"Expected 2-element sequence, got {val!r}.")


def _as_masker_mapping(
    cfg: Mapping[str, object] | MaskingConfig,
    overrides: Mapping[str, object],
) -> dict[str, Any]:
    if isinstance(cfg, Mapping):
        mapped: dict[str, Any] = dict(cfg)
    elif dataclasses.is_dataclass(cfg) and not isinstance(cfg, type):
        raw: dict[str, Any] = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)}
        extra = raw.pop("extra", {}) or {}
        mapped = {**extra, **raw}
        mapped["masking"] = mapped.get("name", "multiblock_2d")
    else:
        raise TypeError(f"Expected Mapping or MaskingConfig, got {type(cfg).__name__}")
    mapped.update(overrides)
    return mapped


def register_masker(name: str, builder: MaskerBuilder) -> None:
    """Register a masker or view-generator builder under `name`.

    Re-registering an existing name raises `ValueError` so a typo cannot silently overwrite a
    built-in masker.

    Args:
        name: Value stored in `MaskingConfig.name` / `cfg["masking"]`.
        builder: Callable mapping the resolved config mapping to a masker instance.
    """
    if not name:
        raise ValueError("masker name must not be empty")
    if name in MASKERS:
        raise ValueError(f"masker {name!r} is already registered")
    MASKERS[name] = builder


def list_maskers() -> list[str]:
    """Return the sorted names of all registered maskers."""
    return sorted(MASKERS)


def build_masker(
    cfg: Mapping[str, object] | MaskingConfig,
    **overrides: object,
) -> Any:
    """Build the masker named by `cfg["masking"]` / `MaskingConfig.name`.

    Args:
        cfg: Resolved masking config mapping or `MaskingConfig`.
        **overrides: Runtime overrides merged on top of `cfg` (e.g. `grid_size=encoder.grid_size`
            or `global_size=cfg.encoder.img_size`).

    Returns:
        The constructed masker or multi-view generator instance.

    Raises:
        ValueError: Unknown masker name or missing required config key.
    """
    mapping = _as_masker_mapping(cfg, overrides)
    name = str(mapping.get("masking", mapping.get("name", "multiblock_2d")))
    builder = MASKERS.get(name)
    if builder is None:
        raise ValueError(f"Unknown masker {name!r}; registered maskers are {sorted(MASKERS)}.")
    try:
        return builder(mapping)
    except KeyError as error:
        raise ValueError(f"masker {name!r} needs config key {error.args[0]!r}") from error


def _build_multiblock_2d(cfg: Mapping[str, object]) -> MultiBlock2DMasker:
    grid = cfg.get("grid_size")
    grid_size: int | tuple[int, int] | None
    if grid is None:
        grid_size = None
    elif isinstance(grid, (tuple, list)):
        grid_size = (int(grid[0]), int(grid[1]))
    else:
        grid_size = int(grid)

    fixed_ctx = cfg.get("fixed_context_len")
    fixed_tgt = cfg.get("fixed_target_len")
    return MultiBlock2DMasker(
        grid_size=grid_size,
        num_targets=int(cfg.get("num_targets", 4)),
        target_scale=_as_pair(cfg.get("target_scale"), (0.15, 0.2)),
        context_scale=_as_pair(cfg.get("context_scale"), (0.85, 1.0)),
        aspect_ratio=_as_pair(cfg.get("aspect_ratio"), (0.75, 1.5)),
        context_aspect_ratio=_as_pair(cfg.get("context_aspect_ratio"), (1.0, 1.0)),
        min_keep=int(cfg.get("min_keep", 10)),
        fixed_context_len=None if fixed_ctx is None else int(fixed_ctx),
        fixed_target_len=None if fixed_tgt is None else int(fixed_tgt),
    )


def _build_multiblock_3d(cfg: Mapping[str, object]) -> MultiBlock3DMasker:
    grid = cfg.get("grid_size")
    grid_size: tuple[int, int, int] | None = None
    if grid is not None:
        if not isinstance(grid, (tuple, list)) or len(grid) != 3:
            raise ValueError(f"multiblock_3d expects 3-tuple grid_size=(T, H, W), got {grid!r}.")
        grid_size = (int(grid[0]), int(grid[1]), int(grid[2]))

    fixed_ctx = cfg.get("fixed_context_len")
    fixed_tgt = cfg.get("fixed_target_len")
    groups = cfg.get("groups")
    if groups is not None:
        if not isinstance(groups, (list, tuple)):
            raise TypeError(f"multiblock_3d groups must be a list of mappings, got {groups!r}.")
        return MultiBlock3DMasker(
            grid_size=grid_size,
            fixed_context_len=None if fixed_ctx is None else int(fixed_ctx),
            fixed_target_len=None if fixed_tgt is None else int(fixed_tgt),
            groups=groups,
        )

    return MultiBlock3DMasker(
        grid_size=grid_size,
        num_targets=int(cfg.get("num_targets", 8)),
        target_scale=_as_pair(cfg.get("target_scale"), (0.15, 0.2)),
        temporal_scale=_as_pair(cfg.get("temporal_scale"), (1.0, 1.0)),
        aspect_ratio=_as_pair(cfg.get("aspect_ratio"), (0.75, 1.5)),
        min_keep=int(cfg.get("min_keep", 10)),
        fixed_context_len=None if fixed_ctx is None else int(fixed_ctx),
        fixed_target_len=None if fixed_tgt is None else int(fixed_tgt),
    )


def _build_multiview(cfg: Mapping[str, object]) -> MultiViewGenerator:
    raw_global = cfg.get("global_size", cfg.get("img_size"))
    raw_local = cfg.get("local_size")

    def _opt_size(val: object) -> int | tuple[int, int] | None:
        if val is None:
            return None
        if isinstance(val, (tuple, list)):
            return (int(val[0]), int(val[1]))
        return int(val)

    return MultiViewGenerator(
        num_global_views=int(cfg.get("num_global_views", 2)),
        num_local_views=int(cfg.get("num_local_views", 6)),
        global_size=_opt_size(raw_global),
        local_size=_opt_size(raw_local),
        global_scale=_as_pair(cfg.get("global_scale"), (0.4, 1.0)),
        local_scale=_as_pair(cfg.get("local_scale"), (0.05, 0.4)),
        aspect_ratio=_as_pair(cfg.get("aspect_ratio"), (0.75, 4.0 / 3.0)),
        hflip_prob=float(cfg.get("hflip_prob", 0.5)),
        color_jitter=float(cfg.get("color_jitter", 0.0)),
    )


register_masker("multiblock_2d", _build_multiblock_2d)
register_masker("multiblock_3d", _build_multiblock_3d)
register_masker("multiview", _build_multiview)

__all__ = [
    "MASKERS",
    "MaskerBuilder",
    "MultiBlock2DMasker",
    "MultiBlock3DMasker",
    "MultiViewGenerator",
    "build_masker",
    "list_maskers",
    "register_masker",
]
