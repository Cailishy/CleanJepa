"""Multi-view global and local crop generator in pure PyTorch (LeJEPA style).

Paper: "LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics"
(Balestriero & LeCun, 2025).

Generates global and local random resized crops using batched `F.grid_sample` tensor ops. All views
sharing the same output spatial resolution are sampled in a single `F.grid_sample` kernel by
stacking their coordinate grids along the height axis (zero input-tensor duplication), keeping GPU
preprocessing fast, deterministic under a `torch.Generator`, and free of `torch.compile` breaks.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _parse_size(size: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(size, int):
        h, w = size, size
    elif isinstance(size, (tuple, list)) and len(size) == 2:
        h, w = int(size[0]), int(size[1])
    else:
        raise ValueError(f"Expected int or (H, W) tuple for size, got {size!r}.")
    if h < 1 or w < 1:
        raise ValueError(f"Output size must be positive, got ({h}, {w}).")
    return h, w


def _validate_bounds(
    name: str, bounds: tuple[float, float], *, upper: float | None = None
) -> tuple[float, float]:
    if len(bounds) != 2:
        raise ValueError(f"{name} must be a 2-tuple (min, max), got {bounds!r}.")
    lo, hi = float(bounds[0]), float(bounds[1])
    if lo <= 0.0 or lo > hi or (upper is not None and hi > upper):
        raise ValueError(f"Invalid {name}={bounds!r}.")
    return lo, hi


def _rand_tensor(
    shape: tuple[int, ...],
    *,
    device: torch.device,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Sample a float32 Uniform[0, 1) tensor of `shape` on `device` respecting `generator.device`."""
    gen_dev = generator.device if generator is not None else device
    u = torch.rand(shape, dtype=torch.float32, device=gen_dev, generator=generator)
    return u.to(device=device) if u.device != device else u


def _prepare_float_images(images: torch.Tensor) -> tuple[torch.Tensor, torch.dtype]:
    """Convert uint8/integer image batches once to float32 while preserving floating dtypes."""
    if images.dtype == torch.uint8:
        return images.to(dtype=torch.float32).mul_(1.0 / 255.0), torch.float32
    if images.is_floating_point():
        return images, images.dtype
    return images.to(dtype=torch.float32), torch.float32


def _batched_axis_aligned_crops(
    x: torch.Tensor,
    out_dtype: torch.dtype,
    out_size: tuple[int, int],
    scales: list[tuple[float, float]],
    *,
    ratio: tuple[float, float],
    hflip_prob: float,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Sample `V = len(scales)` views of `(B, C, H, W)` in a single `F.grid_sample` kernel.

    Stacking the `V` sampling grids along the height axis `(B, V * out_h, out_w, 2)` lets one
    `F.grid_sample` call read `x` directly without duplicating `x` across views.

    Returns:
        Contiguous tensor of shape `(V, B, C, out_h, out_w)` with dtype `out_dtype`.
    """
    B, C, H, W = x.shape
    V = len(scales)
    out_h, out_w = out_size
    device = x.device
    r_lo, r_hi = ratio

    u = _rand_tensor((5, B, V), device=device, generator=generator)
    u_scale, u_ratio, u_x, u_y, u_flip = u.unbind(0)

    s_lo = torch.tensor([s[0] for s in scales], dtype=torch.float32, device=device).view(1, V)
    s_hi = torch.tensor([s[1] for s in scales], dtype=torch.float32, device=device).view(1, V)

    area = (s_lo + u_scale * (s_hi - s_lo)) * float(H * W)
    log_r_lo, log_r_hi = math.log(r_lo), math.log(r_hi)
    aspect = torch.exp(log_r_lo + u_ratio * (log_r_hi - log_r_lo))

    cw = torch.sqrt(area * aspect).clamp(min=1.0, max=float(W))
    ch = torch.sqrt(area / aspect).clamp(min=1.0, max=float(H))

    sx = cw / float(W)
    sy = ch / float(H)
    x0_frac = u_x * (1.0 - sx)
    y0_frac = u_y * (1.0 - sy)

    # Under align_corners=False, normalized [-1, 1] maps linearly to pixel edges [0, W] / [0, H].
    tx = 2.0 * x0_frac + sx - 1.0
    ty = 2.0 * y0_frac + sy - 1.0
    sx_signed = torch.where(u_flip < hflip_prob, -sx, sx)

    base_x = torch.linspace(
        -1.0 + 1.0 / out_w, 1.0 - 1.0 / out_w, out_w, device=device, dtype=torch.float32
    )
    base_y = torch.linspace(
        -1.0 + 1.0 / out_h, 1.0 - 1.0 / out_h, out_h, device=device, dtype=torch.float32
    )

    gx = sx_signed.view(B, V, 1, 1) * base_x.view(1, 1, 1, out_w) + tx.view(B, V, 1, 1)
    gy = sy.view(B, V, 1, 1) * base_y.view(1, 1, out_h, 1) + ty.view(B, V, 1, 1)
    grid = torch.stack(
        (gx.expand(B, V, out_h, out_w), gy.expand(B, V, out_h, out_w)), dim=-1
    ).reshape(B, V * out_h, out_w, 2)

    # CPU grid_sample on PyTorch 2.1+ only supports fp32/fp64; always build grids in fp32.
    needs_fp32_sample = x.dtype not in (torch.float32, torch.float64) and device.type == "cpu"
    x_sample = x.to(dtype=torch.float32) if needs_fp32_sample else x
    if grid.dtype != x_sample.dtype:
        grid = grid.to(dtype=x_sample.dtype)

    sampled = F.grid_sample(
        x_sample, grid, mode="bilinear", padding_mode="border", align_corners=False
    )  # (B, C, V * out_h, out_w)
    views = sampled.reshape(B, C, V, out_h, out_w).permute(2, 0, 1, 3, 4).contiguous()
    return views.to(dtype=out_dtype) if views.dtype != out_dtype else views


def random_resized_crop_batch(
    images: torch.Tensor,
    size: int | tuple[int, int],
    *,
    scale: tuple[float, float] = (0.08, 1.0),
    ratio: tuple[float, float] = (0.75, 4.0 / 3.0),
    hflip_prob: float = 0.5,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply vectorized per-image random resized crop + optional horizontal flip to a batch.

    Uses a single batched `F.grid_sample` call so cropping runs directly on GPU without per-image
    Python loops.

    Args:
        images: Image batch of shape `(B, C, H, W)`. Floating-point tensors keep their scale and
            dtype; `uint8` tensors are scaled to `float32` in `[0, 1]`.
        size: Output spatial size `S` (square `S x S`) or `(H_out, W_out)`.
        scale: `(min, max)` fraction of original area to crop.
        ratio: `(min, max)` aspect ratio (width / height), sampled log-uniformly.
        hflip_prob: Probability in `[0, 1]` of horizontally flipping each cropped image.
        generator: Optional `torch.Generator` for deterministic crops and flips.

    Returns:
        Cropped and resized batch of shape `(B, C, H_out, W_out)`.
    """
    if images.ndim != 4:
        raise ValueError(f"Expected 4D image batch (B, C, H, W), got shape {tuple(images.shape)}.")
    if not 0.0 <= hflip_prob <= 1.0:
        raise ValueError(f"hflip_prob must be in [0, 1], got {hflip_prob}.")

    out_size = _parse_size(size)
    scale_bounds = _validate_bounds("scale", scale, upper=1.0)
    ratio_bounds = _validate_bounds("ratio", ratio)

    x, out_dtype = _prepare_float_images(images)
    views = _batched_axis_aligned_crops(
        x,
        out_dtype,
        out_size,
        [scale_bounds],
        ratio=ratio_bounds,
        hflip_prob=hflip_prob,
        generator=generator,
    )
    return views[0]


def color_jitter_batch(
    images: torch.Tensor,
    *,
    brightness: float = 0.4,
    contrast: float = 0.4,
    saturation: float = 0.2,
    prob: float = 0.8,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply vectorized per-image brightness, contrast, and saturation jitter in pure PyTorch.

    Args:
        images: Floating-point batch of shape `(B, C, H, W)`.
        brightness: Maximum relative brightness offset (`1 +/- brightness`).
        contrast: Maximum relative contrast factor (`1 +/- contrast`).
        saturation: Maximum relative saturation factor (`1 +/- saturation`, applied when `C == 3`).
        prob: Probability of applying jitter to each image in the batch.
        generator: Optional `torch.Generator` for reproducibility.

    Returns:
        Jittered tensor with the same shape, device, and dtype as `images`.
    """
    if images.ndim != 4:
        raise ValueError(f"Expected 4D image batch (B, C, H, W), got shape {tuple(images.shape)}.")
    if prob <= 0.0 or (brightness <= 0.0 and contrast <= 0.0 and saturation <= 0.0):
        return images

    B, C, _, _ = images.shape
    device = images.device
    orig_dtype = images.dtype
    x = images.to(dtype=torch.float32)

    u = _rand_tensor((4, B), device=device, generator=generator)
    apply_mask = (u[0] < prob).view(B, 1, 1, 1)
    y = x

    if brightness > 0.0:
        b_factor = 1.0 + (2.0 * u[1] - 1.0) * brightness
        y = y * b_factor.view(B, 1, 1, 1)

    if contrast > 0.0:
        c_factor = 1.0 + (2.0 * u[2] - 1.0) * contrast
        mean = y.mean(dim=(-2, -1), keepdim=True)
        y = (y - mean) * c_factor.view(B, 1, 1, 1) + mean

    if saturation > 0.0 and C == 3:
        s_factor = 1.0 + (2.0 * u[3] - 1.0) * saturation
        luma = torch.tensor((0.2989, 0.5870, 0.1140), device=device, dtype=torch.float32).view(
            1, 3, 1, 1
        )
        gray = (y * luma).sum(dim=1, keepdim=True)
        y = (y - gray) * s_factor.view(B, 1, 1, 1) + gray

    out = torch.where(apply_mask, y, x)
    if orig_dtype == torch.uint8:
        return out.round().clamp_(0.0, 255.0).to(dtype=orig_dtype)
    return out.to(dtype=orig_dtype) if out.dtype != orig_dtype else out


class MultiViewGenerator:
    """LeJEPA-style global + local multi-view crop generator in pure PyTorch.

    Produces `num_global_views` wide-scale crops and `num_local_views` tight-scale crops for a
    batch of images `(B, C, H, W)`. Views sharing the same output spatial resolution are sampled in
    a single batched `F.grid_sample` kernel (zero input duplication) and jittered together. By
    default `local_size` matches `global_size` (which defaults to input `(H, W)`), so every view
    can be passed directly into a fixed-`pos_embed` `ViTEncoder`.

    Args:
        num_global_views: Number of global views per image (`>= 1`, default 2).
        num_local_views: Number of local views per image (`>= 0`, default 6).
        global_size: Spatial size `S` or `(H, W)` for global views; `None` preserves input size.
        local_size: Spatial size `S` or `(H, W)` for local views; `None` matches `global_size`.
        global_scale: `(min, max)` crop area fraction for global views.
        local_scale: `(min, max)` crop area fraction for local views.
        aspect_ratio: `(min, max)` crop aspect ratio.
        hflip_prob: Probability of horizontal flip per view.
        color_jitter: Relative strength of optional color jitter (`0.0` disables color jitter).
    """

    def __init__(
        self,
        num_global_views: int = 2,
        num_local_views: int = 6,
        global_size: int | tuple[int, int] | None = None,
        local_size: int | tuple[int, int] | None = None,
        global_scale: tuple[float, float] = (0.4, 1.0),
        local_scale: tuple[float, float] = (0.05, 0.4),
        aspect_ratio: tuple[float, float] = (0.75, 4.0 / 3.0),
        hflip_prob: float = 0.5,
        color_jitter: float = 0.0,
    ) -> None:
        if num_global_views < 1:
            raise ValueError(f"num_global_views must be >= 1, got {num_global_views}.")
        if num_local_views < 0:
            raise ValueError(f"num_local_views must be >= 0, got {num_local_views}.")
        if not 0.0 <= hflip_prob <= 1.0:
            raise ValueError(f"hflip_prob must be in [0, 1], got {hflip_prob}.")
        if color_jitter < 0.0:
            raise ValueError(f"color_jitter must be >= 0, got {color_jitter}.")

        self.num_global_views = int(num_global_views)
        self.num_local_views = int(num_local_views)
        self.global_size = _parse_size(global_size) if global_size is not None else None
        self.local_size = _parse_size(local_size) if local_size is not None else None
        self.global_scale = _validate_bounds("global_scale", global_scale, upper=1.0)
        self.local_scale = _validate_bounds("local_scale", local_scale, upper=1.0)
        self.aspect_ratio = _validate_bounds("aspect_ratio", aspect_ratio)
        self.hflip_prob = float(hflip_prob)
        self.color_jitter = float(color_jitter)

    def _sample_view_group(
        self,
        x: torch.Tensor,
        out_dtype: torch.dtype,
        size: tuple[int, int],
        scales: list[tuple[float, float]],
        generator: torch.Generator | None,
    ) -> list[torch.Tensor]:
        views = _batched_axis_aligned_crops(
            x,
            out_dtype,
            size,
            scales,
            ratio=self.aspect_ratio,
            hflip_prob=self.hflip_prob,
            generator=generator,
        )  # (V, B, C, H_out, W_out)
        if self.color_jitter > 0.0:
            V, B, C, oh, ow = views.shape
            views = color_jitter_batch(
                views.reshape(V * B, C, oh, ow),
                brightness=self.color_jitter,
                contrast=self.color_jitter,
                saturation=0.5 * self.color_jitter,
                prob=0.8,
                generator=generator,
            ).reshape(V, B, C, oh, ow)
        return list(views.unbind(0))

    def __call__(
        self,
        images: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Generate `(global_views, local_views)` from an image batch `(B, C, H, W)`.

        Args:
            images: `(B, C, H, W)` float tensor (or `uint8`, auto-scaled to float32 `[0, 1]`).
            generator: Optional `torch.Generator` for deterministic view sampling.

        Returns:
            Tuple `(global_views, local_views)`:
              - `global_views`: list of `num_global_views` tensors of shape `(B, C, Hg, Wg)`.
              - `local_views`: list of `num_local_views` tensors of shape `(B, C, Hl, Wl)`.
        """
        if images.ndim != 4:
            raise ValueError(
                f"Expected 4D image batch (B, C, H, W), got shape {tuple(images.shape)}."
            )
        _, _, H, W = images.shape
        g_size = self.global_size if self.global_size is not None else (H, W)
        l_size = self.local_size if self.local_size is not None else g_size

        x, out_dtype = _prepare_float_images(images)

        g_scales = [self.global_scale] * self.num_global_views
        l_scales = [self.local_scale] * self.num_local_views

        if self.num_local_views == 0:
            return self._sample_view_group(x, out_dtype, g_size, g_scales, generator), []

        # When global and local views share resolution (default), fuse all views into 1 kernel.
        if g_size == l_size:
            all_views = self._sample_view_group(
                x, out_dtype, g_size, g_scales + l_scales, generator
            )
            return all_views[: self.num_global_views], all_views[self.num_global_views :]

        global_views = self._sample_view_group(x, out_dtype, g_size, g_scales, generator)
        local_views = self._sample_view_group(x, out_dtype, l_size, l_scales, generator)
        return global_views, local_views
