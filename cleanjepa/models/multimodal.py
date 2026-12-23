"""Pure-PyTorch multimodal (Image/Video-Text) JEPA models (VL-JEPA style).

Paper: "VL-JEPA: Joint Embedding Predictive Architecture for Vision-Language" (Chen et al., 2025).
Provides a pure-PyTorch Transformer text encoder with strict padding-mask isolation, a narrow
cross-modal latent predictor (`CrossModalPredictor`, registered as `"cross_modal"` in
`cleanjepa.models.predictors.PREDICTORS`), and the composable `MultimodalJEPA` module supporting
both 4D image (`ViTEncoder`) and 5D video (`VideoViTEncoder`) backbones.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from cleanjepa.models.predictor import MLPProjector
from cleanjepa.models.predictors import PREDICTORS, register_predictor
from cleanjepa.models.video_vit import VideoViTEncoder
from cleanjepa.models.vit import TransformerBlock, ViTEncoder


def _build_pad_safe_attn_mask(valid: torch.Tensor) -> torch.Tensor:
    """Build a `(B, 1, L, L)` boolean SDPA mask with strict padding isolation and zero NaNs.

    Valid queries (`valid[b, i] == True`) attend exclusively to valid keys (`valid[b, j] == True`),
    guaranteeing exact zero influence from padded tokens. Padded queries attend only to themselves
    (`j == i`) so softmax never encounters an all-masked row in forward or backward passes.

    Args:
        valid: `(B, L)` boolean tensor where True marks valid tokens and False marks padding.

    Returns:
        `(B, 1, L, L)` boolean mask suitable for `F.scaled_dot_product_attention`.
    """
    B, L = valid.shape
    eye = torch.eye(L, dtype=torch.bool, device=valid.device).unsqueeze(0)  # (1, L, L)
    valid_q = valid.unsqueeze(2)  # (B, L, 1)
    valid_k = valid.unsqueeze(1)  # (B, 1, L)
    # Valid queries see all valid keys; padded queries see only themselves.
    mask = torch.where(valid_q, valid_k, eye.expand(B, -1, -1))  # (B, L, L)
    return mask.unsqueeze(1)  # (B, 1, L, L)


def _normalize_valid_mask(
    mask: torch.Tensor | None,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Convert an optional `(B, L)` bool/0-1 mask to boolean, defaulting to all-valid."""
    if mask is None:
        return torch.ones(batch_size, seq_len, dtype=torch.bool, device=device)
    if mask.ndim != 2 or mask.shape != (batch_size, seq_len):
        raise ValueError(
            f"Expected mask of shape ({batch_size}, {seq_len}), got {tuple(mask.shape)}"
        )
    return mask.to(device=device, dtype=torch.bool)


class TextTransformerEncoder(nn.Module):
    """Pure-PyTorch Transformer text encoder with strict padding-mask isolation.

    Args:
        vocab_size: Vocabulary size.
        max_seq_len: Maximum supported sequence length.
        embed_dim: Token embedding dimension `D`.
        depth: Number of Transformer blocks.
        heads: Number of attention heads (must divide `embed_dim`).
        mlp_ratio: FFN expansion ratio.
        dropout: Attention and MLP dropout probability.
        norm_eps: LayerNorm epsilon (default `1e-6`).
        pad_token_id: Token ID treated as padding when `attention_mask` is omitted.
    """

    def __init__(
        self,
        vocab_size: int = 32000,
        max_seq_len: int = 77,
        embed_dim: int = 256,
        depth: int = 4,
        heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        norm_eps: float = 1e-6,
        pad_token_id: int = 0,
    ):
        super().__init__()
        if vocab_size < 1:
            raise ValueError(f"vocab_size must be >= 1, got {vocab_size}")
        if max_seq_len < 1:
            raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}")
        if not 0 <= pad_token_id < vocab_size:
            raise ValueError(f"pad_token_id must be in [0, {vocab_size}), got {pad_token_id}")

        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.embed_dim = embed_dim
        self.pad_token_id = pad_token_id
        self.norm_eps = norm_eps

        self.token_embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_token_id)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_seq_len, embed_dim))
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(embed_dim, heads, mlp_ratio, dropout, norm_eps=norm_eps)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim, eps=norm_eps)

        nn.init.normal_(self.token_embed.weight, std=0.02)
        with torch.no_grad():
            self.token_embed.weight[pad_token_id].zero_()
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        return_tokens: str = "pool",
    ) -> torch.Tensor:
        """Encode token sequences of shape `(B, L)`.

        Args:
            input_ids: `(B, L)` integer token IDs (`1 <= L <= max_seq_len`).
            attention_mask: Optional `(B, L)` boolean or 0/1 mask (`1`/`True` = valid token,
                `0`/`False` = padding). When omitted, inferred as `input_ids != pad_token_id`.
            return_tokens: `"pool"` returns masked-mean pooled `(B, D)`; `"tokens"` returns
                per-token `(B, L, D)` embeddings with padded positions zeroed out.

        Returns:
            `(B, D)` if `return_tokens == "pool"`, or `(B, L, D)` if `return_tokens == "tokens"`.
        """
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D (B, L), got {input_ids.ndim}D")
        B, L = input_ids.shape
        if L < 1 or L > self.max_seq_len:
            raise ValueError(f"Sequence length {L} must be in [1, {self.max_seq_len}]")
        if return_tokens not in ("pool", "tokens"):
            raise ValueError(
                f"Unknown return_tokens={return_tokens!r}; expected 'pool' or 'tokens'"
            )

        valid = (
            (input_ids != self.pad_token_id)
            if attention_mask is None
            else _normalize_valid_mask(attention_mask, B, L, input_ids.device)
        )
        # Zero padded token IDs before embedding lookup so padded IDs cannot affect gradients.
        safe_ids = torch.where(valid, input_ids, torch.full_like(input_ids, self.pad_token_id))
        x = self.token_embed(safe_ids) + self.pos_embed[:, :L]  # (B, L, D)
        attn_mask = _build_pad_safe_attn_mask(valid)  # (B, 1, L, L)
        for blk in self.blocks:
            x = blk(x, attn_mask=attn_mask)
        x = self.norm(x)

        valid_f = valid.unsqueeze(-1).to(dtype=x.dtype)  # (B, L, 1)
        x = x * valid_f  # Zero padded outputs strictly.
        if return_tokens == "tokens":
            return x
        denom = valid_f.sum(dim=1).clamp_min(1.0)  # (B, 1)
        return x.sum(dim=1) / denom  # (B, D)


class CrossModalPredictor(nn.Module):
    """Narrow Transformer predictor mapping context-modality tokens to target-modality latents.

    Concatenates projected context tokens `(B, Nc, D_p)` with `num_query_tokens` learned query
    tokens `(B, Q, D_p)`, runs `depth` Transformer blocks with strict `context_mask` isolation,
    and projects the query outputs to `target_dim`.

    Args:
        context_dim: Input context token width `Dc`.
        target_dim: Predicted target latent width `Dt`.
        pred_dim: Internal predictor width `D_p`.
        depth: Number of Transformer blocks.
        heads: Number of attention heads (must divide `pred_dim`).
        num_query_tokens: Number of learned query/prompt tokens `Q` (default 1).
        mlp_ratio: FFN expansion ratio.
        dropout: Attention and MLP dropout probability.
        norm_eps: LayerNorm epsilon (default `1e-6`).
    """

    def __init__(
        self,
        context_dim: int,
        target_dim: int,
        pred_dim: int = 256,
        depth: int = 4,
        heads: int = 4,
        num_query_tokens: int = 1,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        norm_eps: float = 1e-6,
    ):
        super().__init__()
        if num_query_tokens < 1:
            raise ValueError(f"num_query_tokens must be >= 1, got {num_query_tokens}")
        self.context_dim = context_dim
        self.target_dim = target_dim
        self.pred_dim = pred_dim
        self.num_query_tokens = num_query_tokens
        self.norm_eps = norm_eps

        self.in_proj = nn.Linear(context_dim, pred_dim)
        self.query_tokens = nn.Parameter(torch.zeros(1, num_query_tokens, pred_dim))
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(pred_dim, heads, mlp_ratio, dropout, norm_eps=norm_eps)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(pred_dim, eps=norm_eps)
        self.out_proj = nn.Linear(pred_dim, target_dim)

        nn.init.trunc_normal_(self.query_tokens, std=0.02)

    def forward(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor | None = None,
        *,
        return_queries: bool = False,
    ) -> torch.Tensor:
        """Predict target-modality latent embedding(s) from context-modality tokens.

        Args:
            context: `(B, Nc, Dc)` context token sequence, or `(B, Dc)` single context vector.
            context_mask: Optional `(B, Nc)` boolean or 0/1 mask (`1`/`True` = valid token,
                `0`/`False` = padding).
            return_queries: If True, always return `(B, Q, Dt)` even when `Q == 1`.

        Returns:
            `(B, Dt)` when `num_query_tokens == 1` and `not return_queries`, else `(B, Q, Dt)`.
        """
        if context.ndim == 2:
            context = context.unsqueeze(1)  # (B, 1, Dc)
        elif context.ndim != 3:
            raise ValueError(
                f"context must be 2D (B, Dc) or 3D (B, Nc, Dc), got {context.ndim}D"
            )

        B, N_ctx, _ = context.shape
        Q = self.num_query_tokens

        attn_mask: torch.Tensor | None = None
        if context_mask is not None:
            ctx_valid = _normalize_valid_mask(context_mask, B, N_ctx, context.device)
            # Zero masked context entries before in_proj so pad values cannot leak via weights.
            context = context * ctx_valid.unsqueeze(-1).to(dtype=context.dtype)
            q_valid = torch.ones(B, Q, dtype=torch.bool, device=context.device)
            attn_mask = _build_pad_safe_attn_mask(torch.cat([ctx_valid, q_valid], dim=1))

        ctx_emb = self.in_proj(context)  # (B, Nc, D_p)
        queries = self.query_tokens.expand(B, -1, -1)  # (B, Q, D_p)
        x = torch.cat([ctx_emb, queries], dim=1)  # (B, Nc + Q, D_p)
        for blk in self.blocks:
            x = blk(x, attn_mask=attn_mask)
        out = self.out_proj(self.norm(x[:, N_ctx:]))  # (B, Q, Dt)
        if Q == 1 and not return_queries:
            return out.squeeze(1)  # (B, Dt)
        return out


class MultimodalJEPA(nn.Module):
    """Composable Image/Video-Text JEPA model with bidirectional cross-modal latent predictors.

    Wraps any CleanJepa vision encoder (`ViTEncoder` for 4D images or `VideoViTEncoder` for 5D
    video clips) and a text encoder (`TextTransformerEncoder`), projecting both into a shared
    `latent_dim` embedding space and providing `vision_to_text` and `text_to_vision` cross-modal
    predictors (`CrossModalPredictor`).

    Args:
        vision_encoder: Image (`ViTEncoder`) or video (`VideoViTEncoder`) encoder exposing
            `.embed_dim`.
        text_encoder: Text encoder (e.g. `TextTransformerEncoder`) exposing `.embed_dim`.
        latent_dim: Shared projected latent embedding dimension `D`.
        pred_dim: Width of both cross-modal predictors.
        pred_depth: Transformer depth of both cross-modal predictors.
        pred_heads: Attention heads of both cross-modal predictors.
        projector_hidden: Hidden width of `vision_projector` and `text_projector`.
        relu_out: If True, apply `rep_relu` on projector outputs (for `RDMReg`).
        norm_eps: LayerNorm epsilon for both cross-modal predictors.
    """

    def __init__(
        self,
        vision_encoder: nn.Module,
        text_encoder: nn.Module,
        latent_dim: int = 256,
        pred_dim: int = 256,
        pred_depth: int = 4,
        pred_heads: int = 4,
        projector_hidden: int = 1024,
        relu_out: bool = False,
        norm_eps: float = 1e-6,
    ):
        super().__init__()
        vision_dim = int(vision_encoder.embed_dim)  # type: ignore[arg-type]
        text_dim = int(text_encoder.embed_dim)  # type: ignore[arg-type]
        self.vision_encoder = vision_encoder
        self.text_encoder = text_encoder
        self.vision_dim = vision_dim
        self.text_dim = text_dim
        self.latent_dim = latent_dim

        self.vision_projector = MLPProjector(
            vision_dim, latent_dim, hidden_dim=projector_hidden, relu_out=relu_out
        )
        self.text_projector = MLPProjector(
            text_dim, latent_dim, hidden_dim=projector_hidden, relu_out=relu_out
        )
        self.vision_to_text = CrossModalPredictor(
            vision_dim,
            latent_dim,
            pred_dim=pred_dim,
            depth=pred_depth,
            heads=pred_heads,
            norm_eps=norm_eps,
        )
        self.text_to_vision = CrossModalPredictor(
            text_dim,
            latent_dim,
            pred_dim=pred_dim,
            depth=pred_depth,
            heads=pred_heads,
            norm_eps=norm_eps,
        )

    def encode_vision_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Encode 4D images `(B, C, H, W)` or 5D videos `(B, C, T, H, W)`/`(B, T, C, H, W)`.

        Returns:
            `(B, Nv, Dv)` spatial or spatiotemporal token embeddings.
        """
        if isinstance(self.vision_encoder, VideoViTEncoder):
            if x.ndim != 5:
                raise ValueError(
                    f"VideoViTEncoder expects 5D video input, got {x.ndim}D {tuple(x.shape)}"
                )
            # Accept either (B, C, T, H, W) or DataLoader (B, T, C, H, W).
            in_chans = self.vision_encoder.tubelet_embed.in_channels
            if x.size(1) != in_chans and x.size(2) == in_chans:
                x = x.permute(0, 2, 1, 3, 4).contiguous()
            tokens = self.vision_encoder(x)  # (B, Nv, Dv)
        elif isinstance(self.vision_encoder, ViTEncoder):
            if x.ndim != 4:
                raise ValueError(
                    f"ViTEncoder expects 4D image input (B, C, H, W), got {x.ndim}D"
                )
            tokens = self.vision_encoder(x, return_tokens="patches")  # (B, Nv, Dv)
        else:
            tokens = self.vision_encoder(x)
            if tokens.ndim == 2:
                tokens = tokens.unsqueeze(1)
        return tokens  # (B, Nv, Dv)

    def encode_vision(
        self,
        x: torch.Tensor,
        *,
        return_tokens: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Encode images or videos into shared latent embeddings `(B, latent_dim)`.

        Args:
            x: 4D image tensor `(B, C, H, W)` or 5D video `(B, C, T, H, W)` / `(B, T, C, H, W)`.
            return_tokens: If True, return `(z_vis, vis_tokens)` to reuse tokens in
                `predict_text_from_vision` without re-running the vision encoder.

        Returns:
            `z_vis` of shape `(B, D)`, or `(z_vis, vis_tokens)` when `return_tokens=True`.
        """
        vis_tokens = self.encode_vision_tokens(x)  # (B, Nv, Dv)
        z_vis = self.vision_projector(vis_tokens.mean(dim=1))  # (B, D)
        if return_tokens:
            return z_vis, vis_tokens
        return z_vis

    def encode_text(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        return_tokens: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Encode token IDs into shared latent embeddings `(B, latent_dim)`.

        Args:
            input_ids: `(B, L)` int64 token IDs.
            attention_mask: Optional `(B, L)` bool/0-1 mask (`1`/`True` = valid, `0`/`False` = pad).
            return_tokens: If True, return `(z_txt, txt_tokens)` to reuse tokens in
                `predict_vision_from_text` without re-running the text encoder.

        Returns:
            `z_txt` of shape `(B, D)`, or `(z_txt, txt_tokens)` when `return_tokens=True`.
        """
        if isinstance(self.text_encoder, TextTransformerEncoder):
            txt_tokens = self.text_encoder(
                input_ids, attention_mask=attention_mask, return_tokens="tokens"
            )  # (B, L, Dt)
            valid = (
                (input_ids != self.text_encoder.pad_token_id)
                if attention_mask is None
                else _normalize_valid_mask(
                    attention_mask, input_ids.size(0), input_ids.size(1), input_ids.device
                )
            )
            valid_f = valid.unsqueeze(-1).to(dtype=txt_tokens.dtype)
            pooled = txt_tokens.sum(dim=1) / valid_f.sum(dim=1).clamp_min(1.0)  # (B, Dt)
        else:
            out = self.text_encoder(input_ids, attention_mask=attention_mask)
            if out.ndim == 3:
                txt_tokens = out
                if attention_mask is not None and attention_mask.shape[:2] == out.shape[:2]:
                    valid = _normalize_valid_mask(
                        attention_mask, out.size(0), out.size(1), out.device
                    )
                    valid_f = valid.unsqueeze(-1).to(dtype=out.dtype)
                    pooled = (out * valid_f).sum(dim=1) / valid_f.sum(dim=1).clamp_min(1.0)
                else:
                    pooled = out.mean(dim=1)
            else:
                pooled = out
                txt_tokens = out.unsqueeze(1)

        z_txt = self.text_projector(pooled)  # (B, D)
        if return_tokens:
            return z_txt, txt_tokens
        return z_txt

    def predict_text_from_vision(self, vis_tokens: torch.Tensor) -> torch.Tensor:
        """Predict target text latent `(B, latent_dim)` from vision tokens `(B, Nv, Dv)`."""
        return self.vision_to_text(vis_tokens)

    def predict_vision_from_text(
        self,
        txt_tokens: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict target vision latent `(B, latent_dim)` from text tokens `(B, L, Dt)`."""
        return self.text_to_vision(txt_tokens, context_mask=attention_mask)

    def forward(
        self,
        vision: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Single-pass multimodal forward returning encoded and cross-predicted latents.

        Returns:
            Dict with `"z_vis"`, `"z_txt"`, `"pred_txt"`, `"pred_vis"`, each of shape
            `(B, latent_dim)`.
        """
        z_vis, vis_tokens = self.encode_vision(vision, return_tokens=True)
        z_txt, txt_tokens = self.encode_text(
            input_ids, attention_mask=attention_mask, return_tokens=True
        )
        eff_mask = (
            (input_ids != self.text_encoder.pad_token_id)
            if attention_mask is None and isinstance(self.text_encoder, TextTransformerEncoder)
            else attention_mask
        )
        if eff_mask is not None and eff_mask.shape[1] != txt_tokens.size(1):
            # External pooled (2D) encoders collapse tokens to Nc=1; drop the token-length mask.
            eff_mask = None
        pred_txt = self.predict_text_from_vision(vis_tokens)
        pred_vis = self.predict_vision_from_text(txt_tokens, attention_mask=eff_mask)
        return {
            "z_vis": z_vis,
            "z_txt": z_txt,
            "pred_txt": pred_txt,
            "pred_vis": pred_vis,
        }


def _build_cross_modal(cfg: Mapping[str, object]) -> nn.Module:
    raw_ctx = cfg.get("context_dim")
    if raw_ctx is None:
        raw_ctx = cfg.get("enc_dim")
    if raw_ctx is None:
        raw_ctx = cfg["embed_dim"]
    context_dim = int(raw_ctx)
    target_dim = int(cfg.get("target_dim", cfg.get("latent_dim", context_dim)))
    return CrossModalPredictor(
        context_dim=context_dim,
        target_dim=target_dim,
        pred_dim=int(cfg.get("pred_dim", 256)),
        depth=int(cfg.get("depth", 4)),
        heads=int(cfg.get("heads", 4)),
        num_query_tokens=int(cfg.get("num_query_tokens", 1)),
        mlp_ratio=float(cfg.get("mlp_ratio", 4.0)),
        dropout=float(cfg.get("dropout", 0.0)),
        norm_eps=float(cfg.get("norm_eps", 1e-6)),
    )


if "cross_modal" not in PREDICTORS:
    register_predictor("cross_modal", _build_cross_modal)
