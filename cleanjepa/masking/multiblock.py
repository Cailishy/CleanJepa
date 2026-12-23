"""Multi-block 2D (I-JEPA) and 3D tubelet (V-JEPA) masking modules in pure PyTorch.

Papers:
  - "Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture"
    (I-JEPA, Assran et al., 2023)
  - "Revisiting Feature Prediction for Learning Visual Representations from Video"
    (V-JEPA, Bardes et al., 2024)

Both maskers are fully vectorized over the batch dimension and return dense, rectangular,
batch-aligned int64 index tensors `(B, Mc)` and `(B, Mt)` so downstream encoders and predictors
avoid ragged tensors and dynamic-shape `torch.compile` graph breaks. Context and target index sets
are strictly disjoint for every sample in the batch.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch


def _parse_grid_2d(grid_size: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(grid_size, int):
        h, w = grid_size, grid_size
    elif isinstance(grid_size, (tuple, list)) and len(grid_size) == 2:
        h, w = int(grid_size[0]), int(grid_size[1])
    else:
        raise ValueError(f"Expected int or 2-tuple for 2D grid_size, got {grid_size!r}.")
    if h < 1 or w < 1 or h * w < 2:
        raise ValueError(f"2D grid_size must have at least 2 patches, got ({h}, {w}).")
    return h, w


def _parse_grid_3d(grid_size: tuple[int, int, int]) -> tuple[int, int, int]:
    if not isinstance(grid_size, (tuple, list)) or len(grid_size) != 3:
        raise ValueError(f"Expected 3-tuple (T, H, W) for 3D grid_size, got {grid_size!r}.")
    t, h, w = int(grid_size[0]), int(grid_size[1]), int(grid_size[2])
    if t < 1 or h < 1 or w < 1 or t * h * w < 2:
        raise ValueError(f"3D grid_size must have at least 2 tubelets, got ({t}, {h}, {w}).")
    return t, h, w


def _validate_range(
    name: str, bounds: object, *, upper: float | None = None
) -> tuple[float, float]:
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        raise ValueError(f"{name} must be a 2-tuple (min, max), got {bounds!r}.")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in bounds):
        raise ValueError(f"Invalid {name}={bounds!r}.")
    lo, hi = float(bounds[0]), float(bounds[1])
    if (
        not (math.isfinite(lo) and math.isfinite(hi))
        or lo <= 0.0
        or lo > hi
        or (upper is not None and hi > upper)
    ):
        raise ValueError(f"Invalid {name}={bounds!r}.")
    return lo, hi


def _parse_positive_int(name: str, val: object) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 1:
        raise ValueError(f"{name} must be an int >= 1, got {val!r}.")
    return int(val)


def _rand_scalar(gen: torch.Generator | None) -> float:
    dev = gen.device if gen is not None else torch.device("cpu")
    return float(torch.rand(1, generator=gen, device=dev).item())


def _randint_cpu(
    low: int, high: int, shape: tuple[int, ...], gen: torch.Generator | None
) -> torch.Tensor:
    if high <= low + 1:
        return torch.full(shape, low, dtype=torch.long)
    dev = gen.device if gen is not None else torch.device("cpu")
    out = torch.randint(low, high, shape, generator=gen, device=dev, dtype=torch.long)
    return out.cpu() if out.device.type != "cpu" else out


def _rand_cpu(shape: tuple[int, ...], gen: torch.Generator | None) -> torch.Tensor:
    dev = gen.device if gen is not None else torch.device("cpu")
    out = torch.rand(shape, generator=gen, device=dev, dtype=torch.float32)
    return out.cpu() if out.device.type != "cpu" else out


def _select_masked_indices(
    mask: torch.Tensor, keep: int, gen: torch.Generator | None
) -> torch.Tensor:
    """Vectorized uniform random subset of `keep` True positions per row of `mask` (B, N).

    Every True position receives an i.i.d. score in [0, 1) while False positions receive -1.0.
    Since each row has >= `keep` True entries, `topk(keep)` selects a strictly valid uniform random
    subset without replacement in a single batched op, returned sorted ascending as (B, keep).
    """
    scores = _rand_cpu(tuple(mask.shape), gen)
    scores = scores.masked_fill(~mask, -1.0)
    return scores.topk(keep, dim=1, largest=True, sorted=False).indices.sort(dim=1).values


def _sample_block_size_2d(
    h_grid: int,
    w_grid: int,
    scale: tuple[float, float],
    aspect_ratio: tuple[float, float],
    gen: torch.Generator | None,
    *,
    strict_subgrid: bool,
) -> tuple[int, int]:
    """Sample a (height, width) block size on an (h_grid, w_grid) patch grid."""
    r = _rand_scalar(gen)
    keep = int(h_grid * w_grid * (scale[0] + r * (scale[1] - scale[0])))
    ratio = aspect_ratio[0] + r * (aspect_ratio[1] - aspect_ratio[0])
    max_h = max(1, h_grid - 1) if (strict_subgrid and h_grid > 1) else h_grid
    max_w = max(1, w_grid - 1) if (strict_subgrid and w_grid > 1) else w_grid
    bh = min(max_h, max(1, round(math.sqrt(keep * ratio))))
    bw = min(max_w, max(1, round(math.sqrt(keep / ratio))))
    if strict_subgrid and bh * bw >= h_grid * w_grid:
        if bh >= bw and bh > 1:
            bh -= 1
        elif bw > 1:
            bw -= 1
    return bh, bw


def _sample_fixed_target_block_2d(
    h_grid: int,
    w_grid: int,
    fixed_target_len: int,
    aspect_ratio: tuple[float, float],
    gen: torch.Generator | None,
) -> tuple[int, int]:
    """Choose a 2D block `(bh, bw)` fitting inside `(h_grid, w_grid)` for `fixed_target_len`.

    Prefers exact factor pairs `bh * bw == fixed_target_len` closest to the sampled aspect ratio so
    blocks stay exact 2D rectangles with varying aspect ratios across steps. When no exact factor
    pair fits (e.g. prime `fixed_target_len`), picks the smallest bounding rectangle with
    `bh * bw >= fixed_target_len` so slicing to `fixed_target_len` yields exact constant length.
    """
    r = _rand_scalar(gen)
    ratio = aspect_ratio[0] + r * (aspect_ratio[1] - aspect_ratio[0])
    num_patches = h_grid * w_grid

    factors: list[tuple[int, int]] = []
    for bh in range(1, min(h_grid, fixed_target_len) + 1):
        if fixed_target_len % bh == 0:
            bw = fixed_target_len // bh
            if 1 <= bw <= w_grid and bh * bw < num_patches:
                factors.append((bh, bw))

    if factors:
        return min(factors, key=lambda hw: abs(math.log((hw[0] / hw[1]) / ratio)))

    bh = min(h_grid, max(1, round(math.sqrt(fixed_target_len * ratio))))
    bw = min(w_grid, max(1, math.ceil(fixed_target_len / bh)))
    if bh * bw < fixed_target_len:
        bh = min(h_grid, math.ceil(fixed_target_len / bw))
    return bh, bw


def _place_blocks_2d_batch(
    batch_size: int,
    num_blocks: int,
    h_grid: int,
    w_grid: int,
    bh: int,
    bw: int,
    gen: torch.Generator | None,
    *,
    trim_len: int | None = None,
) -> torch.Tensor:
    """Sample `(batch_size, num_blocks, M)` flat 2D block patch indices in one batched op."""
    tops = _randint_cpu(0, h_grid - bh + 1, (batch_size, num_blocks), gen)
    lefts = _randint_cpu(0, w_grid - bw + 1, (batch_size, num_blocks), gen)
    dr = torch.arange(bh, dtype=torch.long).view(1, 1, bh, 1)
    dc = torch.arange(bw, dtype=torch.long).view(1, 1, 1, bw)
    rows = tops.view(batch_size, num_blocks, 1, 1) + dr
    cols = lefts.view(batch_size, num_blocks, 1, 1) + dc
    flat = (rows * w_grid + cols).reshape(batch_size, num_blocks, bh * bw)
    if trim_len is not None and flat.size(2) > trim_len:
        flat = flat[:, :, :trim_len]
    return flat


class MultiBlock2DMasker:
    """I-JEPA 2D multi-block context and target mask sampler.

    Samples `num_targets` target blocks of shared `(bh, bw)` shape across the batch and one context
    block per sample with all target patches excluded. Fully vectorized across the batch dimension
    and returns dense rectangular tensors `(B, Mc)` and `(B, K * Mt_block)` (or `K` tensors of
    shape `(B, Mt_block)` when `return_blocks=True`).

    Setting both `fixed_context_len` and `fixed_target_len` guarantees constant shapes across steps
    so `torch.compile` runs with zero shape-induced recompilations.

    Args:
        grid_size: Default patch grid size `H` (for square `H x H`) or `(H, W)`. Optional if passed
            at call time.
        num_targets: Number of target blocks per image (`K`, default 4).
        target_scale: `(min, max)` area fraction of each target block (used when
            `fixed_target_len` is None).
        context_scale: `(min, max)` area fraction of the context block before target removal.
        aspect_ratio: `(min, max)` aspect ratio for target blocks.
        context_aspect_ratio: `(min, max)` aspect ratio for the context block.
        min_keep: Minimum desired context patches kept per sample after excluding target blocks.
        fixed_context_len: Optional constant context length `Mc` across batches.
        fixed_target_len: Optional constant per-block target length `Mt_block` across batches.
    """

    def __init__(
        self,
        grid_size: int | tuple[int, int] | None = None,
        num_targets: int = 4,
        target_scale: tuple[float, float] = (0.15, 0.2),
        context_scale: tuple[float, float] = (0.85, 1.0),
        aspect_ratio: tuple[float, float] = (0.75, 1.5),
        context_aspect_ratio: tuple[float, float] = (1.0, 1.0),
        min_keep: int = 10,
        fixed_context_len: int | None = None,
        fixed_target_len: int | None = None,
    ) -> None:
        if num_targets < 1:
            raise ValueError(f"num_targets must be >= 1, got {num_targets}.")
        if min_keep < 1:
            raise ValueError(f"min_keep must be >= 1, got {min_keep}.")
        if fixed_context_len is not None and fixed_context_len < 1:
            raise ValueError(f"fixed_context_len must be >= 1, got {fixed_context_len}.")
        if fixed_target_len is not None and fixed_target_len < 1:
            raise ValueError(f"fixed_target_len must be >= 1, got {fixed_target_len}.")

        self.grid_size = _parse_grid_2d(grid_size) if grid_size is not None else None
        self.num_targets = int(num_targets)
        self.target_scale = _validate_range("target_scale", target_scale, upper=1.0)
        self.context_scale = _validate_range("context_scale", context_scale, upper=1.0)
        self.aspect_ratio = _validate_range("aspect_ratio", aspect_ratio)
        self.context_aspect_ratio = _validate_range("context_aspect_ratio", context_aspect_ratio)
        self.min_keep = int(min_keep)
        self.fixed_context_len = None if fixed_context_len is None else int(fixed_context_len)
        self.fixed_target_len = None if fixed_target_len is None else int(fixed_target_len)

    def __call__(
        self,
        batch_size: int,
        *,
        grid_size: int | tuple[int, int] | None = None,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
        return_blocks: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, list[torch.Tensor]]:
        """Sample batch-aligned context and target patch indices.

        Args:
            batch_size: Number of images in the batch, `B`.
            grid_size: Override default 2D patch grid `H` or `(H, W)`.
            generator: Optional `torch.Generator` for exact reproducibility.
            device: Optional target device for returned index tensors.
            return_blocks: If True, return `(ctx_idx, tgt_blocks)` where `tgt_blocks` is a list of
                `num_targets` tensors of shape `(B, Mt_block)`. If False (default), return
                `(ctx_idx, tgt_idx)` where `tgt_idx` concatenates all target blocks to shape
                `(B, num_targets * Mt_block)`.

        Returns:
            If `return_blocks` is False: `(ctx_idx, tgt_idx)` with shapes `(B, Mc)` and
            `(B, K * Mt_block)`, dtype `torch.long`.
            If `return_blocks` is True: `(ctx_idx, tgt_blocks)` with `ctx_idx` of shape `(B, Mc)`
            and `tgt_blocks` a list of `K` tensors each of shape `(B, Mt_block)`, dtype `torch.long`.
        """
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        resolved = _parse_grid_2d(grid_size) if grid_size is not None else self.grid_size
        if resolved is None:
            raise ValueError("grid_size must be provided at init or call time.")
        h_grid, w_grid = resolved
        num_patches = h_grid * w_grid

        if self.fixed_context_len is not None and self.fixed_context_len >= num_patches:
            raise ValueError(
                f"fixed_context_len={self.fixed_context_len} must be < num_patches={num_patches}."
            )
        if self.fixed_target_len is not None and self.fixed_target_len >= num_patches:
            raise ValueError(
                f"fixed_target_len={self.fixed_target_len} must be < num_patches={num_patches}."
            )

        if self.fixed_target_len is not None:
            th, tw = _sample_fixed_target_block_2d(
                h_grid, w_grid, self.fixed_target_len, self.aspect_ratio, generator
            )
        else:
            th, tw = _sample_block_size_2d(
                h_grid, w_grid, self.target_scale, self.aspect_ratio, generator, strict_subgrid=True
            )
        ch, cw = _sample_block_size_2d(
            h_grid,
            w_grid,
            self.context_scale,
            self.context_aspect_ratio,
            generator,
            strict_subgrid=False,
        )

        required_keep = self.min_keep
        if self.fixed_context_len is not None:
            required_keep = max(required_keep, self.fixed_context_len)

        # Sample all B x K target blocks in one batched tensor op.
        best_tgt = _place_blocks_2d_batch(
            batch_size,
            self.num_targets,
            h_grid,
            w_grid,
            th,
            tw,
            generator,
            trim_len=self.fixed_target_len,
        )  # (B, K, Mt_block)
        best_union = torch.zeros((batch_size, num_patches), dtype=torch.bool)
        best_union.scatter_(1, best_tgt.reshape(batch_size, -1), True)
        best_avail = (~best_union).sum(dim=1)  # (B,)

        # Vectorized retry ONLY for rows whose targets leave fewer than required_keep patches.
        for attempt in range(25):
            threshold = required_keep if attempt < 15 else 1
            bad = (best_avail < threshold).nonzero(as_tuple=False).squeeze(1)
            if bad.numel() == 0:
                break
            cand_tgt = _place_blocks_2d_batch(
                int(bad.numel()),
                self.num_targets,
                h_grid,
                w_grid,
                th,
                tw,
                generator,
                trim_len=self.fixed_target_len,
            )
            cand_union = torch.zeros((int(bad.numel()), num_patches), dtype=torch.bool)
            cand_union.scatter_(1, cand_tgt.reshape(int(bad.numel()), -1), True)
            cand_avail = (~cand_union).sum(dim=1)
            improved = cand_avail > best_avail[bad]
            if improved.any():
                upd = bad[improved]
                best_tgt[upd] = cand_tgt[improved]
                best_union[upd] = cand_union[improved]
                best_avail[upd] = cand_avail[improved]

        if (best_avail < 1).any():
            raise ValueError(
                f"{self.num_targets} target blocks of size ({th}, {tw}) covered the entire "
                f"({h_grid}, {w_grid}) grid."
            )

        target_keep = best_avail.clamp(max=required_keep)  # (B,)

        # Sample context block for all B images in one batched op, excluding all target patches.
        ctx_raw = _place_blocks_2d_batch(batch_size, 1, h_grid, w_grid, ch, cw, generator).squeeze(
            1
        )
        best_ctx_mask = torch.zeros((batch_size, num_patches), dtype=torch.bool)
        best_ctx_mask.scatter_(1, ctx_raw, True)
        best_ctx_mask &= ~best_union
        best_ctx_counts = best_ctx_mask.sum(dim=1)

        for _ in range(5):
            short = (best_ctx_counts < target_keep).nonzero(as_tuple=False).squeeze(1)
            if short.numel() == 0:
                break
            cand_raw = _place_blocks_2d_batch(
                int(short.numel()), 1, h_grid, w_grid, ch, cw, generator
            ).squeeze(1)
            cand_mask = torch.zeros((int(short.numel()), num_patches), dtype=torch.bool)
            cand_mask.scatter_(1, cand_raw, True)
            cand_mask &= ~best_union[short]
            cand_counts = cand_mask.sum(dim=1)
            improved = cand_counts > best_ctx_counts[short]
            if improved.any():
                upd = short[improved]
                best_ctx_mask[upd] = cand_mask[improved]
                best_ctx_counts[upd] = cand_counts[improved]

        # Strict fallback: any row still below target_keep keeps all non-target patches (100% disjoint).
        still_short = best_ctx_counts < target_keep
        if still_short.any():
            best_ctx_mask[still_short] = ~best_union[still_short]
            best_ctx_counts[still_short] = best_avail[still_short]

        keep = int(best_ctx_counts.min().item())
        if self.fixed_context_len is not None:
            keep = min(keep, self.fixed_context_len)

        ctx_idx = _select_masked_indices(best_ctx_mask, keep, generator)  # (B, Mc)
        tgt_blocks = [best_tgt[:, k, :] for k in range(self.num_targets)]  # K x (B, Mt_block)

        if device is not None:
            target_dev = torch.device(device)
            ctx_idx = ctx_idx.to(device=target_dev)
            tgt_blocks = [blk.to(device=target_dev) for blk in tgt_blocks]

        if return_blocks:
            return ctx_idx, tgt_blocks
        return ctx_idx, torch.cat(tgt_blocks, dim=1)  # (B, Mc), (B, K * Mt_block)


def _place_blocks_3d_union_batch(
    batch_size: int,
    num_blocks: int,
    t_grid: int,
    h_grid: int,
    w_grid: int,
    bt: int,
    bh: int,
    bw: int,
    gen: torch.Generator | None,
) -> torch.Tensor:
    """Sample union mask `(batch_size, T * H * W)` of `num_blocks` 3D blocks in one batched op."""
    t0 = _randint_cpu(0, t_grid - bt + 1, (batch_size, num_blocks), gen)
    h0 = _randint_cpu(0, h_grid - bh + 1, (batch_size, num_blocks), gen)
    w0 = _randint_cpu(0, w_grid - bw + 1, (batch_size, num_blocks), gen)

    dt = torch.arange(bt, dtype=torch.long).view(1, 1, bt, 1, 1)
    dh = torch.arange(bh, dtype=torch.long).view(1, 1, 1, bh, 1)
    dw = torch.arange(bw, dtype=torch.long).view(1, 1, 1, 1, bw)

    tt = t0.view(batch_size, num_blocks, 1, 1, 1) + dt
    hh = h0.view(batch_size, num_blocks, 1, 1, 1) + dh
    ww = w0.view(batch_size, num_blocks, 1, 1, 1) + dw
    flat = (tt * (h_grid * w_grid) + hh * w_grid + ww).reshape(batch_size, -1)

    mask = torch.zeros((batch_size, t_grid * h_grid * w_grid), dtype=torch.bool)
    mask.scatter_(1, flat, True)
    return mask


_MAX_GROUP_RETRIES = 64


class _MaskGroup3D:
    __slots__ = ("num_blocks", "spatial_scale", "temporal_scale", "aspect_ratio")

    def __init__(
        self,
        *,
        num_blocks: object,
        spatial_scale: object,
        temporal_scale: object = (1.0, 1.0),
        aspect_ratio: object = (0.75, 1.5),
    ) -> None:
        self.num_blocks = _parse_positive_int("num_blocks", num_blocks)
        self.spatial_scale = _validate_range("spatial_scale", spatial_scale, upper=1.0)
        self.temporal_scale = _validate_range("temporal_scale", temporal_scale, upper=1.0)
        self.aspect_ratio = _validate_range("aspect_ratio", aspect_ratio)


def _truncate_mask_indices(mask: torch.Tensor, keep: int) -> torch.Tensor:
    """Return the first `keep` True positions per row of `mask` `(B, N)` in ascending order."""
    keep_mask = mask & (mask.cumsum(dim=1) <= keep)
    return keep_mask.nonzero(as_tuple=False)[:, 1].reshape(mask.size(0), keep)


def _sample_group_3d(
    batch_size: int,
    group: _MaskGroup3D,
    grid: tuple[int, int, int],
    gen: torch.Generator | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample one batch-aligned `(ctx_idx, tgt_idx)` pair on CPU for a 3D mask group."""
    t_grid, h_grid, w_grid = grid
    num_tokens = t_grid * h_grid * w_grid

    rt, rs, ra = _rand_scalar(gen), _rand_scalar(gen), _rand_scalar(gen)
    t_lo, t_hi = group.temporal_scale
    s_lo, s_hi = group.spatial_scale
    a_lo, a_hi = group.aspect_ratio
    bt = min(t_grid, max(1, int(t_grid * (t_lo + rt * (t_hi - t_lo)))))
    area = int(h_grid * w_grid * (s_lo + rs * (s_hi - s_lo)))
    ratio = a_lo + ra * (a_hi - a_lo)
    bh = min(h_grid, max(1, round(math.sqrt(area * ratio))))
    bw = min(w_grid, max(1, round(math.sqrt(area / ratio))))
    if bt == t_grid and bh == h_grid and bw == w_grid:
        raise ValueError(f"Sampled 3D block ({bt}, {bh}, {bw}) covers the entire {grid} grid.")

    masked = _place_blocks_3d_union_batch(
        batch_size, group.num_blocks, t_grid, h_grid, w_grid, bt, bh, bw, gen
    )
    ctx_counts = (~masked).sum(dim=1)
    for _ in range(_MAX_GROUP_RETRIES):
        empty = (ctx_counts == 0).nonzero(as_tuple=False).squeeze(1)
        if empty.numel() == 0:
            break
        cand = _place_blocks_3d_union_batch(
            int(empty.numel()), group.num_blocks, t_grid, h_grid, w_grid, bt, bh, bw, gen
        )
        masked[empty] = cand
        ctx_counts[empty] = (~cand).sum(dim=1)

    if (ctx_counts < 1).any():
        raise ValueError(
            f"{group.num_blocks} blocks of size ({bt}, {bh}, {bw}) covered all context tokens "
            f"on {grid} grid."
        )

    min_ctx = int(ctx_counts.min().item())
    min_tgt = int((num_tokens - ctx_counts).min().item())
    return _truncate_mask_indices(~masked, min_ctx), _truncate_mask_indices(masked, min_tgt)


class MultiBlock3DMasker:
    """V-JEPA 3D tubelet multi-block mask sampler.

    Supports single-group mode (`groups=None`, returning `(ctx_idx, tgt_idx)`) and multi-group
    mode (`groups=[...]`, returning a list of `(ctx_idx, tgt_idx)` pairs) on a `(T, H, W)`
    tubelet grid (`t * (H * W) + h * W + w`), keeping context and target indices strictly disjoint.

    Args:
        grid_size: Default 3D tubelet grid `(T_grid, H_grid, W_grid)`. Optional if passed at call.
        num_targets: Single-group mode: number of 3D masked blocks per clip (default 8).
        target_scale: Single-group mode: `(min, max)` spatial area fraction per block.
        temporal_scale: Single-group mode: `(min, max)` temporal span fraction per block.
        aspect_ratio: Single-group mode: `(min, max)` spatial aspect ratio per block.
        min_keep: Single-group mode: minimum desired visible context tokens per clip.
        fixed_context_len: Single-group mode: optional cap/target for `Mc` across batches.
        fixed_target_len: Single-group mode: optional cap/target for `Mt` across batches.
        groups: Optional non-empty sequence of mappings with keys `num_blocks`, `spatial_scale`,
            and optional `temporal_scale` (`(1.0, 1.0)`) and `aspect_ratio` (`(0.75, 1.5)`).
    """

    def __init__(
        self,
        grid_size: tuple[int, int, int] | None = None,
        num_targets: int = 8,
        target_scale: tuple[float, float] = (0.15, 0.2),
        temporal_scale: tuple[float, float] = (1.0, 1.0),
        aspect_ratio: tuple[float, float] = (0.75, 1.5),
        min_keep: int = 10,
        fixed_context_len: int | None = None,
        fixed_target_len: int | None = None,
        *,
        groups: Sequence[Mapping[str, object]] | None = None,
    ) -> None:
        self.grid_size = _parse_grid_3d(grid_size) if grid_size is not None else None
        self.groups: tuple[_MaskGroup3D, ...] | None = None
        if groups is not None:
            if fixed_context_len is not None or fixed_target_len is not None:
                raise ValueError(
                    "fixed_context_len and fixed_target_len are not supported with groups."
                )
            if isinstance(groups, (str, bytes, Mapping)) or not isinstance(groups, Sequence):
                raise TypeError(
                    f"groups must be a sequence of mappings, got {type(groups).__name__}."
                )
            if not groups:
                raise ValueError("groups must contain at least one mask group.")
            self.groups = tuple(_MaskGroup3D(**g) for g in groups)

        if num_targets < 1:
            raise ValueError(f"num_targets must be >= 1, got {num_targets}.")
        if min_keep < 1:
            raise ValueError(f"min_keep must be >= 1, got {min_keep}.")
        if fixed_context_len is not None and fixed_context_len < 1:
            raise ValueError(f"fixed_context_len must be >= 1, got {fixed_context_len}.")
        if fixed_target_len is not None and fixed_target_len < 1:
            raise ValueError(f"fixed_target_len must be >= 1, got {fixed_target_len}.")

        self.num_targets = int(num_targets)
        self.target_scale = _validate_range("target_scale", target_scale, upper=1.0)
        self.temporal_scale = _validate_range("temporal_scale", temporal_scale, upper=1.0)
        self.aspect_ratio = _validate_range("aspect_ratio", aspect_ratio)
        self.min_keep = int(min_keep)
        self.fixed_context_len = None if fixed_context_len is None else int(fixed_context_len)
        self.fixed_target_len = None if fixed_target_len is None else int(fixed_target_len)

    def __call__(
        self,
        batch_size: int,
        *,
        grid_size: tuple[int, int, int] | None = None,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]]:
        """Sample batch-aligned 3D tubelet context and target indices.

        Args:
            batch_size: Number of video clips in the batch, `B`.
            grid_size: Override default 3D grid `(T_grid, H_grid, W_grid)`.
            generator: Optional `torch.Generator` for exact reproducibility.
            device: Optional target device for returned index tensors.

        Returns:
            In single-group mode (`groups is None`): `(ctx_idx, tgt_idx)` of shapes `(B, Mc)` and
            `(B, Mt)`, dtype `torch.long`, strictly disjoint per clip with indices in
            `[0, T_grid * H_grid * W_grid)`.
            In groups mode (`groups is not None`): list of `len(groups)` pairs
            `[(ctx_idx, tgt_idx), ...]`, each pair shaped `(B, Mc_g)` and `(B, Mt_g)`,
            dtype `torch.long`.
        """
        batch_size = _parse_positive_int("batch_size", batch_size)
        resolved = _parse_grid_3d(grid_size) if grid_size is not None else self.grid_size
        if resolved is None:
            raise ValueError("grid_size=(T, H, W) must be provided at init or call time.")
        t_grid, h_grid, w_grid = resolved

        if self.groups is not None:
            pairs = [_sample_group_3d(batch_size, g, resolved, generator) for g in self.groups]
            if device is not None:
                dev = torch.device(device)
                pairs = [(c.to(device=dev), t.to(device=dev)) for c, t in pairs]
            return pairs

        num_tokens = t_grid * h_grid * w_grid

        if self.fixed_context_len is not None and self.fixed_context_len >= num_tokens:
            raise ValueError(
                f"fixed_context_len={self.fixed_context_len} must be < num_tokens={num_tokens}."
            )
        if self.fixed_target_len is not None and self.fixed_target_len >= num_tokens:
            raise ValueError(
                f"fixed_target_len={self.fixed_target_len} must be < num_tokens={num_tokens}."
            )

        rt = _rand_scalar(generator)
        t_frac = self.temporal_scale[0] + rt * (self.temporal_scale[1] - self.temporal_scale[0])
        bt = min(t_grid, max(1, round(t_grid * t_frac)))

        rs = _rand_scalar(generator)
        ra = _rand_scalar(generator)
        s_frac = self.target_scale[0] + rs * (self.target_scale[1] - self.target_scale[0])
        ratio = self.aspect_ratio[0] + ra * (self.aspect_ratio[1] - self.aspect_ratio[0])
        keep_spatial = int(h_grid * w_grid * s_frac)
        bh = min(h_grid, max(1, round(math.sqrt(keep_spatial * ratio))))
        bw = min(w_grid, max(1, round(math.sqrt(keep_spatial / ratio))))
        if bt * bh * bw >= num_tokens:
            if bh >= bw and bh > 1:
                bh -= 1
            elif bw > 1:
                bw -= 1
            elif bt > 1:
                bt -= 1

        required_ctx = self.min_keep
        if self.fixed_context_len is not None:
            required_ctx = max(required_ctx, self.fixed_context_len)
        required_tgt = self.fixed_target_len if self.fixed_target_len is not None else 1

        def _score_mask(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            tgt_c = mask.sum(dim=1)
            ctx_c = num_tokens - tgt_c
            valid = (ctx_c >= 1) & (tgt_c >= 1)
            score = torch.where(
                valid,
                ctx_c.clamp(max=required_ctx) + tgt_c.clamp(max=required_tgt),
                torch.full_like(tgt_c, -1),
            )
            return ctx_c, tgt_c, score

        best_mask = _place_blocks_3d_union_batch(
            batch_size, self.num_targets, t_grid, h_grid, w_grid, bt, bh, bw, generator
        )
        best_ctx_c, best_tgt_c, best_score = _score_mask(best_mask)

        for attempt in range(25):
            if attempt < 15:
                bad = (
                    ((best_ctx_c < required_ctx) | (best_tgt_c < required_tgt))
                    .nonzero(as_tuple=False)
                    .squeeze(1)
                )
            else:
                bad = ((best_ctx_c < 1) | (best_tgt_c < 1)).nonzero(as_tuple=False).squeeze(1)
            if bad.numel() == 0:
                break
            cand_mask = _place_blocks_3d_union_batch(
                int(bad.numel()), self.num_targets, t_grid, h_grid, w_grid, bt, bh, bw, generator
            )
            cand_ctx_c, cand_tgt_c, cand_score = _score_mask(cand_mask)
            improved = cand_score > best_score[bad]
            if improved.any():
                upd = bad[improved]
                best_mask[upd] = cand_mask[improved]
                best_ctx_c[upd] = cand_ctx_c[improved]
                best_tgt_c[upd] = cand_tgt_c[improved]
                best_score[upd] = cand_score[improved]

        if (best_ctx_c < 1).any() or (best_tgt_c < 1).any():
            raise ValueError(
                f"{self.num_targets} blocks of size ({bt}, {bh}, {bw}) keep covering the "
                f"({t_grid}, {h_grid}, {w_grid}) tubelet grid."
            )

        mc = int(best_ctx_c.min().item())
        mt = int(best_tgt_c.min().item())
        if self.fixed_context_len is not None:
            mc = min(mc, self.fixed_context_len)
        if self.fixed_target_len is not None:
            mt = min(mt, self.fixed_target_len)

        ctx_idx = _select_masked_indices(~best_mask, mc, generator)  # (B, Mc)
        tgt_idx = _select_masked_indices(best_mask, mt, generator)  # (B, Mt)

        if device is not None:
            target_dev = torch.device(device)
            ctx_idx = ctx_idx.to(device=target_dev)
            tgt_idx = tgt_idx.to(device=target_dev)

        return ctx_idx, tgt_idx
