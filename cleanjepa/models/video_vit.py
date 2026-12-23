"""Minimal 3D tubelet Vision Transformer encoder for Video-JEPA (V-JEPA / V-JEPA 2).

Papers:
- "Revisiting Feature Prediction for Learning Visual Representations from Video"
  (V-JEPA, Bardes et al., 2024).
- "V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning"
  (V-JEPA 2, Assran et al., 2025).
- "Vision Transformers Need Registers" (register tokens, Darcet et al., 2023).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn

from cleanjepa.models.vit import TransformerBlock, _encode_last_blocks, sincos_pos_embed_1d


def sincos_pos_embed_3d(
    embed_dim: int,
    grid_size: tuple[int, int, int],
    *,
    cls_token: bool = False,
    uniform_power: bool = False,
) -> torch.Tensor:
    """Compute fixed 3D sinusoidal position embeddings matching official V-JEPA.

    Tokens follow `Conv3d(...).flatten(2)` order `(t, h, w)` (`t * H * W + h * W + w`), and the
    channels are concatenated as `[emb_t, emb_h, emb_w]` matching `facebookresearch/jepa`'s
    `get_3d_sincos_pos_embed`.

    Args:
        embed_dim: Output embedding dimension `D`. Must be divisible by 8 when `uniform_power` is
            False (`D // 2` for time, `D // 4` for height, `D // 4` for width), or divisible by 2
            when `uniform_power` is True (`ceil(D / 6) * 2` per axis, sliced to `D`).
        grid_size: `(T, H, W)` tubelet grid dimensions.
        cls_token: If True, prepend a zero vector for a CLS token position.
        uniform_power: Split dimensions equally across `(T, H, W)` instead of `(1/2, 1/4, 1/4)`.

    Returns:
        `(num_prefix + T * H * W, D)` float32 tensor (`num_prefix = 1` if `cls_token` else `0`).
    """
    if len(grid_size) != 3:
        raise ValueError(f"3D grid_size must be a (T, H, W) triple, got {grid_size!r}")
    t_grid, h_grid, w_grid = (int(grid_size[0]), int(grid_size[1]), int(grid_size[2]))
    if t_grid <= 0 or h_grid <= 0 or w_grid <= 0:
        raise ValueError(f"grid_size entries must be positive, got {(t_grid, h_grid, w_grid)}")

    if not uniform_power:
        if embed_dim <= 0 or embed_dim % 8 != 0:
            raise ValueError(
                "3D sin-cos embed_dim must be positive and divisible by 8 when "
                f"uniform_power=False, got {embed_dim}"
            )
        t_dim = embed_dim // 2
        h_dim = embed_dim // 4
        w_dim = embed_dim // 4
    else:
        if embed_dim <= 0 or embed_dim % 2 != 0:
            raise ValueError(
                f"3D sin-cos embed_dim must be a positive even integer, got {embed_dim}"
            )
        part = math.ceil(embed_dim / 6) * 2
        t_dim = h_dim = w_dim = part

    grid_t = torch.arange(t_grid, dtype=torch.float64)
    grid_h = torch.arange(h_grid, dtype=torch.float64)
    grid_w = torch.arange(w_grid, dtype=torch.float64)
    tt, hh, ww = torch.meshgrid(grid_t, grid_h, grid_w, indexing="ij")  # (T, H, W) each
    emb_t = sincos_pos_embed_1d(t_dim, tt)  # (T * H * W, t_dim)
    emb_h = sincos_pos_embed_1d(h_dim, hh)  # (T * H * W, h_dim)
    emb_w = sincos_pos_embed_1d(w_dim, ww)  # (T * H * W, w_dim)
    emb = torch.cat([emb_t, emb_h, emb_w], dim=1)[:, :embed_dim]  # (T * H * W, D)
    if cls_token:
        cls_pos = torch.zeros(1, embed_dim, dtype=torch.float32)
        emb = torch.cat([cls_pos, emb], dim=0)  # (1 + T * H * W, D)
    return emb


def rope_cos_sin_3d(
    head_dim: int,
    grid_size: tuple[int, int, int],
    *,
    device: torch.device | None = None,
    mask_indices: torch.Tensor | None = None,
    theta: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 3D RoPE `(cos, sin)` tables matching official Meta `facebookresearch/vjepa2`.

    Splits `head_dim` into three equal even-width slices `(d_t, d_h, d_w)` of width
    `2 * ((head_dim // 3) // 2)` along `(time, height, width)` in `(t, h, w)` token order
    (`id = t * H * W + h * W + w`), leaving any remaining `head_dim - 3 * axis_dim` channels
    unrotated. Angles are computed in FP32 and tiled per axis with `repeat(..., 2)` to match
    released V-JEPA 2 weights.

    Args:
        head_dim: Attention head dimension `D // heads` (must be `>= 6`).
        grid_size: `(T_p, H_p, W_p)` tubelet grid dimensions.
        device: Target device for the tables (defaults to `mask_indices.device` when given).
        mask_indices: Optional `(B, M)` flat token indices for visible tubelets.
        theta: RoPE frequency base (default `10000.0`).

    Returns:
        `(cos, sin)` float32 tensors of shape `(1, 1, T_p * H_p * W_p, 3 * axis_dim)` when
        `mask_indices is None`, or `(B, 1, M, 3 * axis_dim)` when `mask_indices` is provided.
    """
    if len(grid_size) != 3:
        raise ValueError(f"3D grid_size must be a (T, H, W) triple, got {grid_size!r}")
    t_grid, h_grid, w_grid = (int(grid_size[0]), int(grid_size[1]), int(grid_size[2]))
    if t_grid <= 0 or h_grid <= 0 or w_grid <= 0:
        raise ValueError(f"grid_size entries must be positive, got {(t_grid, h_grid, w_grid)}")
    if theta <= 0.0:
        raise ValueError(f"rope_theta must be positive, got {theta}")
    axis_dim = 2 * ((head_dim // 3) // 2)
    if axis_dim == 0:
        raise ValueError(f"head_dim {head_dim} is too small for 3D RoPE (need at least 6)")

    resolved_device = (
        device
        if device is not None
        else (mask_indices.device if mask_indices is not None else None)
    )
    hw = h_grid * w_grid
    if mask_indices is None:
        ids = torch.arange(t_grid * hw, device=resolved_device, dtype=torch.long)  # (N,)
        pos_t = (ids // hw).unsqueeze(0).unsqueeze(0)  # (1, 1, N)
        pos_h = ((ids % hw) // w_grid).unsqueeze(0).unsqueeze(0)
        pos_w = (ids % w_grid).unsqueeze(0).unsqueeze(0)
    else:
        if mask_indices.ndim != 2:
            raise ValueError(
                f"mask_indices must be 2D (B, M), got shape {tuple(mask_indices.shape)}"
            )
        ids = mask_indices.to(device=resolved_device, dtype=torch.long)  # (B, M)
        pos_t = (ids // hw).unsqueeze(1)  # (B, 1, M)
        pos_h = ((ids % hw) // w_grid).unsqueeze(1)
        pos_w = (ids % w_grid).unsqueeze(1)

    half = axis_dim // 2
    omega = 1.0 / (
        theta ** (torch.arange(half, device=resolved_device, dtype=torch.float32) / float(half))
    )
    angles = [pos.to(torch.float32).unsqueeze(-1) * omega for pos in (pos_t, pos_h, pos_w)]
    # Official V-JEPA 2 tiles frequencies with repeat(..., 2) rather than repeat_interleave(2);
    # keeping this tiling is required for exact compatibility with released Meta checkpoints.
    cos = torch.cat(
        [a.cos().repeat(1, 1, 1, 2) for a in angles], dim=-1
    )  # (1|B, 1, L, 3 * axis_dim)
    sin = torch.cat(
        [a.sin().repeat(1, 1, 1, 2) for a in angles], dim=-1
    )
    return cos, sin


class VideoViTEncoder(nn.Module):
    """Spatiotemporal ViT encoder using 3D tubelet patchification (V-JEPA / V-JEPA 2 style).

    Args:
        num_frames: Nominal input video clip length T (must be divisible by tubelet_size). When
            `pos_embed_type="rope"`, `forward` accepts arbitrary `(T, H, W)` inputs dynamically.
        img_size: Nominal spatial height/width (square, divisible by patch_size).
        patch_size: Spatial patch size.
        tubelet_size: Temporal patch (tubelet) size.
        in_chans: Input channels (default 3).
        embed_dim: Token embedding dimension.
        depth: Number of Transformer blocks.
        heads: Number of attention heads.
        mlp_ratio: FFN expansion ratio.
        dropout: Attention & MLP dropout.
        pos_embed_type: `"learned"` (trainable parameter, default), `"sincos"` (fixed 3D
            sinusoidal non-trainable buffer matching official V-JEPA 1), or `"rope"` (3D rotary
            position embeddings matching official V-JEPA 2 with `pos_embed=None`).
        norm_eps: Epsilon for all LayerNorm layers (`1e-5` default; `1e-6` in official V-JEPA).
        uniform_power: Passed to `sincos_pos_embed_3d` when `pos_embed_type="sincos"`.
        rope_theta: RoPE frequency base when `pos_embed_type="rope"` (default `10000.0`).
        num_register_tokens: Number `R` of learned register tokens (Darcet et al., 2023)
            prepended to the tubelet tokens, without position embeddings or RoPE and never masked.
            They only take part in attention and are dropped from the output. `0` (default) adds
            no parameters or computation.
        use_triton_rope: When True and `pos_embed_type="rope"`, fuse Q/K 3D RoPE via
            `cleanjepa.systems.kernels.fused_apply_rope_qk` on CUDA (automatic pure-PyTorch
            fallback on CPU or when Triton is unavailable).
    """

    def __init__(
        self,
        num_frames: int = 8,
        img_size: int = 56,
        patch_size: int = 7,
        tubelet_size: int = 2,
        in_chans: int = 3,
        embed_dim: int = 192,
        depth: int = 6,
        heads: int = 3,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        pos_embed_type: str = "learned",
        norm_eps: float = 1e-5,
        uniform_power: bool = False,
        rope_theta: float = 10000.0,
        num_register_tokens: int = 0,
        use_triton_rope: bool = False,
    ):
        super().__init__()
        if num_register_tokens < 0:
            raise ValueError(f"num_register_tokens must be >= 0, got {num_register_tokens}")
        if num_frames % tubelet_size != 0:
            raise ValueError(
                f"num_frames {num_frames} must be divisible by tubelet_size {tubelet_size}"
            )
        if img_size % patch_size != 0:
            raise ValueError(f"img_size {img_size} must be divisible by patch_size {patch_size}")
        if pos_embed_type not in ("learned", "sincos", "rope"):
            raise ValueError(
                f"Unknown pos_embed_type={pos_embed_type!r}; expected 'learned', 'sincos', or 'rope'"
            )
        if embed_dim % heads != 0:
            raise ValueError(f"embed_dim {embed_dim} must be divisible by heads {heads}")
        if pos_embed_type == "rope":
            head_dim = embed_dim // heads
            if 2 * ((head_dim // 3) // 2) == 0:
                raise ValueError(
                    f"head_dim {head_dim} is too small for 3D RoPE (need at least 6)"
                )
            if rope_theta <= 0.0:
                raise ValueError(f"rope_theta must be positive, got {rope_theta}")

        self.t_grid = num_frames // tubelet_size
        self.h_grid = img_size // patch_size
        self.w_grid = img_size // patch_size
        self.num_tokens = self.t_grid * self.h_grid * self.w_grid
        self.embed_dim = embed_dim
        self.heads = heads
        self.patch_size = patch_size
        self.tubelet_size = tubelet_size
        self.pos_embed_type = pos_embed_type
        self.norm_eps = norm_eps
        self.uniform_power = uniform_power
        self.rope_theta = float(rope_theta)
        self.num_register_tokens = num_register_tokens
        self.use_triton_rope = bool(use_triton_rope)

        self.tubelet_embed = nn.Conv3d(
            in_chans,
            embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size),
        )
        if pos_embed_type == "learned":
            self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens, embed_dim))
        elif pos_embed_type == "sincos":
            pos = sincos_pos_embed_3d(
                embed_dim,
                (self.t_grid, self.h_grid, self.w_grid),
                uniform_power=uniform_power,
            ).unsqueeze(0)  # (1, T * H * W, D)
            self.register_buffer("pos_embed", pos)
        else:
            self.pos_embed = None
        self.register_tokens = (
            nn.Parameter(torch.zeros(1, num_register_tokens, embed_dim))
            if num_register_tokens > 0
            else None
        )

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embed_dim,
                    heads,
                    mlp_ratio,
                    dropout,
                    norm_eps=norm_eps,
                    use_triton_rope=self.use_triton_rope,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=norm_eps)
        # Keep RNG init order identical to v0.4: learned pos_embed after blocks/norm.
        if pos_embed_type == "learned":
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        # Registers draw from the RNG last, so `num_register_tokens=0` keeps the init above
        # unchanged; std 1e-6 matches DINOv2 with registers.
        if self.register_tokens is not None:
            nn.init.normal_(self.register_tokens, std=1e-6)

    def forward(
        self,
        video: torch.Tensor,
        mask_indices: torch.Tensor | Sequence[torch.Tensor] | None = None,
        n_last_blocks: int = 1,
    ) -> torch.Tensor | list[torch.Tensor]:
        """Encode video clips of shape (B, C, T, H, W) -> (B, M, D) or list[(B, M_g, D)].

        Args:
            video: (B, C, T, H, W) tensor.
            mask_indices: Optional (B, M) visible 3D tubelet indices, or a non-empty sequence of
                (B, M_g) masks sharing one tubelet/position embedding with independent attention.
            n_last_blocks: Concatenate the last k normalized blocks, widening D to k * D.

        Returns:
            (B, M, D) tokens (`M = N` without `mask_indices`), or a list of (B, M_g, D) tensors
            for a mask sequence; register tokens are never returned.
        """
        mask_list: list[torch.Tensor] | None = None
        if mask_indices is not None and not isinstance(mask_indices, torch.Tensor):
            if not isinstance(mask_indices, (list, tuple)) and (
                isinstance(mask_indices, (str, bytes)) or not isinstance(mask_indices, Sequence)
            ):
                raise TypeError(
                    f"Expected Tensor or mask sequence, got {type(mask_indices).__name__}"
                )
            mask_list = list(mask_indices)
            if not mask_list:
                raise ValueError("mask_indices sequence must be non-empty")
            for i, m in enumerate(mask_list):
                if not isinstance(m, torch.Tensor) or m.ndim != 2 or m.size(0) != video.size(0):
                    raise ValueError(
                        f"mask_indices[{i}] must be a 2D tensor with batch size {video.size(0)}"
                    )

        tokens = self.tubelet_embed(video)  # (B, D, T_p, H_p, W_p)
        grid_size = (tokens.size(2), tokens.size(3), tokens.size(4))
        x = tokens.flatten(2).transpose(1, 2)  # (B, N, D)
        if self.pos_embed is not None:
            x = x + self.pos_embed

        if mask_list is not None:
            return [self._encode_visible(x, grid_size, m, n_last_blocks) for m in mask_list]
        return self._encode_visible(x, grid_size, mask_indices, n_last_blocks)

    def _encode_visible(
        self, x: torch.Tensor, grid_size: tuple[int, int, int],
        mask_indices: torch.Tensor | None, n_last_blocks: int,
    ) -> torch.Tensor:
        if mask_indices is not None:
            idx = mask_indices.unsqueeze(-1).expand(-1, -1, self.embed_dim)
            x = torch.gather(x, dim=1, index=idx)

        rope = None
        if self.pos_embed_type == "rope":
            rope = rope_cos_sin_3d(
                self.embed_dim // self.heads,
                grid_size,
                device=x.device,
                mask_indices=mask_indices,
                theta=self.rope_theta,
            )

        R = self.num_register_tokens
        if self.register_tokens is not None:
            regs = self.register_tokens.expand(x.size(0), -1, -1)  # (B, R, D)
            x = torch.cat([regs, x], dim=1)  # (B, R + M, D)
            if rope is not None:
                # cos = 1, sin = 0 is the identity rotation, so registers get no position.
                cos, sin = rope  # (1|B, 1, M, rot_dim)
                pad = (*cos.shape[:2], R, cos.size(-1))
                rope = (
                    torch.cat([cos.new_ones(pad), cos], dim=2),
                    torch.cat([sin.new_zeros(pad), sin], dim=2),
                )

        return _encode_last_blocks(x, self.blocks, self.norm, n_last_blocks, rope)[:, R:]
