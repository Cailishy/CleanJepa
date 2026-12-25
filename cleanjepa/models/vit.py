"""Minimal pure-PyTorch Vision Transformer encoder for JEPA models.

Papers: "An Image is Worth 16x16 Words" (ViT, Dosovitskiy et al., 2021),
"Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture"
(I-JEPA, Assran et al., 2023), and "Vision Transformers Need Registers" (register tokens,
Darcet et al., 2023).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def sincos_pos_embed_1d(embed_dim: int, pos: torch.Tensor) -> torch.Tensor:
    """Compute fixed 1D sinusoidal position embeddings in FP64, returned as FP32.

    Matches the MAE / I-JEPA / V-JEPA formulation: frequencies
    ``omega_i = 1 / 10000**(2 * i / embed_dim)`` for ``i in [0, embed_dim // 2)``,
    concatenated as ``[sin(pos * omega), cos(pos * omega)]``.

    Args:
        embed_dim: Output embedding dimension `D` (positive and divisible by 2).
        pos: Position coordinates of arbitrary shape; flattened to `(M,)`.

    Returns:
        `(M, D)` float32 tensor of sinusoidal position embeddings.
    """
    if embed_dim <= 0 or embed_dim % 2 != 0:
        raise ValueError(f"embed_dim must be a positive even integer, got {embed_dim}")
    half = embed_dim // 2
    omega = torch.arange(half, dtype=torch.float64) / float(half)
    omega = 1.0 / (10000.0**omega)  # (D / 2,)
    angles = pos.reshape(-1).to(torch.float64).unsqueeze(1) * omega.unsqueeze(0)  # (M, D / 2)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1).to(torch.float32)  # (M, D)


def sincos_pos_embed_2d(
    embed_dim: int,
    grid_size: int | tuple[int, int],
    *,
    cls_token: bool = False,
) -> torch.Tensor:
    """Compute fixed 2D sinusoidal position embeddings matching official MAE / I-JEPA.

    For token `(r, c)` in row-major order (`r * W + c`), the first `D // 2` channels encode the
    column coordinate `c` (`x`) and the second `D // 2` channels encode the row coordinate `r`
    (`y`), matching `np.meshgrid(grid_w, grid_h)` (`indexing="xy"`) in `facebookresearch/ijepa`.

    Args:
        embed_dim: Output embedding dimension `D` (positive and divisible by 4).
        grid_size: Spatial patch grid size as an int `G` (for `G x G`) or `(H, W)` tuple.
        cls_token: If True, prepend a zero vector for the CLS token position.

    Returns:
        `(num_prefix + H * W, D)` float32 tensor (`num_prefix = 1` if `cls_token` else `0`).
    """
    if embed_dim <= 0 or embed_dim % 4 != 0:
        raise ValueError(
            f"2D sin-cos embed_dim must be positive and divisible by 4, got {embed_dim}"
        )
    if isinstance(grid_size, int):
        h_grid = w_grid = grid_size
    else:
        if len(grid_size) != 2:
            raise ValueError(f"2D grid_size must be an int or (H, W) pair, got {grid_size!r}")
        h_grid, w_grid = int(grid_size[0]), int(grid_size[1])
    if h_grid <= 0 or w_grid <= 0:
        raise ValueError(f"grid_size entries must be positive, got {(h_grid, w_grid)}")

    grid_h = torch.arange(h_grid, dtype=torch.float64)
    grid_w = torch.arange(w_grid, dtype=torch.float64)
    # Row-major grid: yy[r, c] = r, xx[r, c] = c; official I-JEPA encodes xx first, then yy.
    yy, xx = torch.meshgrid(grid_h, grid_w, indexing="ij")
    emb_x = sincos_pos_embed_1d(embed_dim // 2, xx)  # (H * W, D / 2)
    emb_y = sincos_pos_embed_1d(embed_dim // 2, yy)  # (H * W, D / 2)
    emb = torch.cat([emb_x, emb_y], dim=1)  # (H * W, D)
    if cls_token:
        cls_pos = torch.zeros(1, embed_dim, dtype=torch.float32)
        emb = torch.cat([cls_pos, emb], dim=0)  # (1 + H * W, D)
    return emb


def pool_patch_tokens(tokens: torch.Tensor, pool: int) -> torch.Tensor:
    """Average-pool a square grid of patch tokens: (B, N, D) -> (B, N / pool^2, D)."""
    if pool == 1:
        return tokens
    B, N, D = tokens.shape
    g = math.isqrt(N)
    # avg_pool2d would silently drop the rows and columns that do not fit.
    if pool < 1 or g * g != N or g % pool != 0:
        raise ValueError(
            f"Cannot pool {N} tokens by {pool}: need a full square grid with a side "
            "divisible by pool"
        )
    grid = tokens.transpose(1, 2).reshape(B, D, g, g)
    return F.avg_pool2d(grid, kernel_size=pool, stride=pool).flatten(2).transpose(1, 2)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply precomputed rotary `(cos, sin)` tables to the leading channels of `x`.

    Rotates adjacent pairs `(2i, 2i + 1)` across `x[..., :rot_dim]` via
    `(x_2i, x_{2i+1}) -> (x_2i * cos_2i - x_{2i+1} * sin_2i, x_{2i+1} * cos_{2i+1} + x_2i * sin_{2i+1})`,
    leaving any trailing unrotated channels `x[..., rot_dim:]` unchanged.

    Args:
        x: `(B, heads, L, head_dim)` queries or keys.
        cos: `(..., L, rot_dim)` cosine table (`rot_dim` even, `rot_dim <= head_dim`).
        sin: `(..., L, rot_dim)` sine table, same shape as `cos`.

    Returns:
        `(B, heads, L, head_dim)` tensor with the same dtype as `x`.
    """
    rot_dim = cos.size(-1)
    cos_t = cos.to(dtype=x.dtype)
    sin_t = sin.to(dtype=x.dtype)
    x_rot = x[..., :rot_dim]
    x1, x2 = x_rot.unflatten(-1, (-1, 2)).unbind(-1)
    y = torch.stack((-x2, x1), dim=-1).flatten(-2)
    out = x_rot * cos_t + y * sin_t
    if rot_dim < x.size(-1):
        return torch.cat([out, x[..., rot_dim:]], dim=-1)
    return out


class TransformerBlock(nn.Module):
    """Pre-norm Transformer encoder block with multi-head self-attention and GELU MLP.

    Args:
        dim: Token embedding dimension `D`.
        heads: Number of attention heads (must divide `dim`).
        mlp_ratio: FFN hidden dimension ratio relative to `dim`.
        dropout: Attention and MLP dropout probability.
        norm_eps: Epsilon for both LayerNorm layers (`1e-5` default; `1e-6` in official
            I-JEPA/V-JEPA).
        use_triton_rope: Fuse Q/K RoPE via `cleanjepa.systems.kernels.fused_apply_rope_qk` on CUDA
            (pure-PyTorch fallback on CPU or when Triton is unavailable).
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        norm_eps: float = 1e-5,
        use_triton_rope: bool = False,
    ):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"embed_dim {dim} must be divisible by heads {heads}")
        self.heads = heads
        self.dim_head = dim // heads
        self.use_triton_rope = bool(use_triton_rope)
        self._fused_rope_qk = None
        if self.use_triton_rope:
            from cleanjepa.systems.kernels import fused_apply_rope_qk

            self._fused_rope_qk = fused_apply_rope_qk
        self.norm1 = nn.LayerNorm(dim, eps=norm_eps)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.drop = dropout

        hidden = int(dim * mlp_ratio)
        self.norm2 = nn.LayerNorm(dim, eps=norm_eps)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        output_start: int = 0,
    ) -> torch.Tensor:
        """Attend over all tokens and return the suffix (B, N - output_start, D)."""
        B, N, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(B, N, 3, self.heads, self.dim_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if rope is not None:
            cos, sin = rope
            if self._fused_rope_qk is not None:
                q, k = self._fused_rope_qk(q, k, cos, sin, use_triton=True)
            else:
                q = apply_rope(q, cos, sin)
                k = apply_rope(k, cos, sin)
        drop = self.drop if self.training else 0.0
        if output_start and attn_mask is None and not drop:
            # Keep every key and value, but compute only the queries whose outputs survive.
            q = q[:, :, output_start:]
            x = x[:, output_start:]
            output_start = 0
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop)
        x = x + self.proj(attn.transpose(1, 2).reshape(B, x.size(1), D))
        if output_start:
            x = x[:, output_start:]
        x = x + self.mlp(self.norm2(x))
        return x


def _encode_last_blocks(
    x: torch.Tensor,
    blocks: nn.ModuleList,
    norm: nn.LayerNorm,
    n_last_blocks: int,
    rope: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Normalize each selected block independently, then concatenate in depth order."""
    if not 1 <= n_last_blocks <= len(blocks):
        raise ValueError(f"n_last_blocks must be between 1 and {len(blocks)}, got {n_last_blocks}")
    first = len(blocks) - n_last_blocks
    outputs = []
    for i, block in enumerate(blocks):
        x = block(x) if rope is None else block(x, rope=rope)
        if i >= first:
            outputs.append(norm(x))
    return outputs[0] if n_last_blocks == 1 else torch.cat(outputs, dim=-1)


class ViTEncoder(nn.Module):
    """Standard ViT encoder supporting CLS or spatial patch token outputs.

    Args:
        img_size: Reference input image height/width (square). Other patch-divisible `(H, W)`
            resolutions bicubic-interpolate the 2D patch position embeddings at runtime.
        patch_size: Patch size (must divide img_size).
        in_chans: Number of input channels (default 3).
        embed_dim: Token embedding dimension (192 for ViT-Tiny, 384 for ViT-Small).
        depth: Number of Transformer blocks (12 for ViT-Tiny/Small).
        heads: Number of attention heads (3 for ViT-Tiny, 6 for ViT-Small).
        mlp_ratio: FFN expansion ratio.
        dropout: Attention & MLP dropout.
        use_cls_token: Prepend a learned CLS token. I-JEPA's encoder has none, so its recipe sets
            False; then only "patches" and "all" outputs are available.
        pos_embed_type: `"learned"` (trainable parameter, default) or `"sincos"` (fixed 2D
            sinusoidal non-trainable buffer matching official I-JEPA).
        norm_eps: Epsilon for all LayerNorm layers (`1e-5` default; `1e-6` in official I-JEPA).
        num_register_tokens: Number `R` of learned register tokens (Darcet et al., 2023) inserted
            after the CLS token and before the patches, without position embeddings and never
            masked. They only take part in attention and are dropped from every output, so output
            shapes do not depend on `R`. `0` (default) adds no parameters or computation.
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 14,
        in_chans: int = 3,
        embed_dim: int = 192,
        depth: int = 12,
        heads: int = 3,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        use_cls_token: bool = True,
        pos_embed_type: str = "learned",
        norm_eps: float = 1e-5,
        num_register_tokens: int = 0,
    ):
        super().__init__()
        if num_register_tokens < 0:
            raise ValueError(f"num_register_tokens must be >= 0, got {num_register_tokens}")
        if img_size % patch_size != 0:
            raise ValueError(f"img_size {img_size} must be divisible by patch_size {patch_size}")
        if pos_embed_type not in ("learned", "sincos"):
            raise ValueError(
                f"Unknown pos_embed_type={pos_embed_type!r}; expected 'learned' or 'sincos'"
            )
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.embed_dim = embed_dim
        self.use_cls_token = use_cls_token
        self.num_prefix = 1 if use_cls_token else 0
        self.pos_embed_type = pos_embed_type
        self.norm_eps = norm_eps
        self.num_register_tokens = num_register_tokens

        self.patch_embed = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if use_cls_token else None
        self.register_tokens = (
            nn.Parameter(torch.zeros(1, num_register_tokens, embed_dim))
            if num_register_tokens > 0
            else None
        )
        if pos_embed_type == "learned":
            self.pos_embed = nn.Parameter(
                torch.zeros(1, self.num_prefix + self.num_patches, embed_dim)
            )
        else:
            pos = sincos_pos_embed_2d(
                embed_dim, self.grid_size, cls_token=use_cls_token
            ).unsqueeze(0)  # (1, num_prefix + N, D)
            self.register_buffer("pos_embed", pos)

        self.blocks = nn.ModuleList(
            [
                TransformerBlock(embed_dim, heads, mlp_ratio, dropout, norm_eps=norm_eps)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=norm_eps)

        # Keep RNG init order identical to v0.4: cls_token then learned pos_embed after blocks/norm.
        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        if pos_embed_type == "learned":
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        # Registers draw from the RNG last, so `num_register_tokens=0` keeps the init above
        # unchanged; std 1e-6 matches DINOv2 with registers.
        if self.register_tokens is not None:
            nn.init.normal_(self.register_tokens, std=1e-6)

    def _interpolate_pos_embed(self, h_grid: int, w_grid: int) -> torch.Tensor:
        """Return patch position embeddings for a `(h_grid, w_grid)` spatial patch grid."""
        patch_pos = self.pos_embed[:, self.num_prefix :]  # (1, G * G, D)
        if h_grid == self.grid_size and w_grid == self.grid_size:
            return patch_pos
        g = self.grid_size
        pos_2d = (
            patch_pos.reshape(1, g, g, self.embed_dim).permute(0, 3, 1, 2).float()
        )  # (1, D, G, G)
        interp = F.interpolate(
            pos_2d, size=(h_grid, w_grid), mode="bicubic", align_corners=False
        )  # (1, D, h_grid, w_grid)
        return (
            interp.permute(0, 2, 3, 1)
            .reshape(1, h_grid * w_grid, self.embed_dim)
            .to(dtype=patch_pos.dtype)
        )

    def forward(
        self,
        pixels: torch.Tensor,
        mask_indices: torch.Tensor | None = None,
        return_tokens: str = "cls",
        pool: int = 1,
        n_last_blocks: int = 1,
    ) -> torch.Tensor:
        """Encode images of shape (B, C, H, W).

        Args:
            pixels: (B, C, H, W) tensor with positive `H` and `W` divisible by `patch_size`.
            mask_indices: Optional (B, M) indices of patch tokens to keep (for I-JEPA context).
            return_tokens: "cls" -> (B, D), "patches" -> (B, N, D), "all" -> (B, num_prefix + N, D).
                Register tokens are never returned; with `mask_indices`, `N` is `M`.
            pool: Spatial avg-pooling factor applied to patches when return_tokens == "patches".
            n_last_blocks: Concatenate the last k normalized blocks, widening D to k * D.
        """
        H, W = pixels.shape[-2:]
        if H <= 0 or W <= 0 or H % self.patch_size != 0 or W % self.patch_size != 0:
            raise ValueError(
                f"Input spatial size {(H, W)} must be positive and divisible by "
                f"patch_size {self.patch_size}"
            )
        B = pixels.size(0)
        patches = self.patch_embed(pixels).flatten(2).transpose(1, 2)  # (B, N, D)
        patch_pos = self._interpolate_pos_embed(H // self.patch_size, W // self.patch_size)
        patches = patches + patch_pos
        if return_tokens == "cls" and not self.use_cls_token:
            raise ValueError('return_tokens="cls" needs use_cls_token=True')

        if mask_indices is not None:
            idx = mask_indices.unsqueeze(-1).expand(-1, -1, self.embed_dim)
            patches = torch.gather(patches, dim=1, index=idx)

        x = patches
        if self.cls_token is not None:
            cls = (self.cls_token + self.pos_embed[:, :1]).expand(B, -1, -1)
            x = torch.cat([cls, patches], dim=1)
        if self.register_tokens is not None:
            regs = self.register_tokens.expand(B, -1, -1)  # (B, R, D)
            x = torch.cat([x[:, : self.num_prefix], regs, x[:, self.num_prefix :]], dim=1)
        x = _encode_last_blocks(x, self.blocks, self.norm, n_last_blocks)
        if self.register_tokens is not None:
            # Drop registers so every output keeps its register-free layout.
            r_end = self.num_prefix + self.num_register_tokens
            x = torch.cat([x[:, : self.num_prefix], x[:, r_end:]], dim=1)  # (B, num_prefix + N, D)

        if return_tokens == "cls":
            return x[:, 0]
        if return_tokens == "all":
            return x
        if return_tokens == "patches":
            return pool_patch_tokens(x[:, self.num_prefix :], pool)
        raise ValueError(f"Unknown return_tokens={return_tokens!r}")
