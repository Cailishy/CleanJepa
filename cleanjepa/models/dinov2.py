"""Frozen DINOv2 encoder wrapper for DINO-WM style world models.

Matches the `ViTEncoder` interface (`embed_dim`, `grid_size`, `forward(pixels, return_tokens, pool)`)
so it plugs directly into `JEPAWorldModel` with zero architecture changes.
"""

from __future__ import annotations

import torch
from torch import nn

from cleanjepa.models.vit import pool_patch_tokens

# The facebookresearch/dinov2 commit whose hub code builds the model. Pinning it keeps the
# architecture fixed; the weights still come from the URLs that this code names.
DINOV2_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"

DINOV2_DIMS = {
    "dinov2_vits14": 384,
    "dinov2_vitb14": 768,
    "dinov2_vitl14": 1024,
    "dinov2_vitg14": 1536,
}


class FrozenDINOv2Encoder(nn.Module):
    """Frozen DINOv2 visual backbone exposing CLS or spatial patch tokens.

    Args:
        model_name: TorchHub model name in `facebookresearch/dinov2`
            ("dinov2_vits14", "dinov2_vitb14", "dinov2_vitl14", "dinov2_vitg14").
        img_size: Input image size (must be divisible by 14).
        backbone: Optional pre-loaded backbone module (useful for offline loading or testing).
        embed_dim: Optional explicit embedding dim when passing a custom `backbone`.
    """

    def __init__(
        self,
        model_name: str = "dinov2_vits14",
        img_size: int = 224,
        backbone: nn.Module | None = None,
        embed_dim: int | None = None,
    ):
        super().__init__()
        if img_size % 14 != 0:
            raise ValueError(f"img_size {img_size} must be divisible by DINOv2 patch size 14")

        self.model_name = model_name
        self.img_size = img_size
        self.patch_size = 14
        self.grid_size = img_size // 14
        self.use_cls_token = True

        if backbone is not None:
            self.backbone = backbone
            self.embed_dim = embed_dim or getattr(backbone, "embed_dim", DINOV2_DIMS.get(model_name, 384))
        else:
            if model_name not in DINOV2_DIMS:
                raise ValueError(f"Unknown DINOv2 model_name={model_name!r}; expected one of {tuple(DINOV2_DIMS)}")
            self.backbone = torch.hub.load(f"facebookresearch/dinov2:{DINOV2_REVISION}", model_name)
            self.embed_dim = DINOV2_DIMS[model_name]

        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True) -> FrozenDINOv2Encoder:
        # Always keep the frozen backbone in eval mode (no dropout / BN drift).
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def forward(
        self,
        pixels: torch.Tensor,
        return_tokens: str = "patches",
        pool: int = 1,
    ) -> torch.Tensor:
        """Encode images (B, C, H, W) -> (B, D) for cls, (B, N, D) for patches, or (B, 1+N, D) for all."""
        if hasattr(self.backbone, "forward_features"):
            feats = self.backbone.forward_features(pixels)
            if return_tokens == "cls":
                return feats["x_norm_clstoken"]
            if return_tokens == "all":
                cls_tok = feats["x_norm_clstoken"].unsqueeze(1)
                return torch.cat([cls_tok, pool_patch_tokens(feats["x_norm_patchtokens"], pool)], dim=1)
            tok = feats["x_norm_patchtokens"]
        else:
            # Generic fallback for custom ViT backbones
            out = self.backbone(pixels, return_tokens=return_tokens, pool=1)
            if return_tokens == "cls":
                return out
            if return_tokens == "all":
                return torch.cat([out[:, :1], pool_patch_tokens(out[:, 1:], pool)], dim=1)
            tok = out

        if return_tokens != "patches":
            raise ValueError(f"Unsupported return_tokens={return_tokens!r} for FrozenDINOv2Encoder")

        return pool_patch_tokens(tok, pool)
