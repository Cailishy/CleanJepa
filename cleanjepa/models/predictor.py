"""Autoregressive latent predictors (CLS & patch-token) with AdaLN-zero action conditioning."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from cleanjepa.primitives import (
    VALID_ATTENTION_BACKENDS,
    _dispatch_branch_prefix_attention,
    _is_native_block,
    _resolve_shared_prefix_backend,
    _shared_prefix_sdpa_unchecked,
)


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


def rep_relu(x: torch.Tensor) -> torch.Tensor:
    """RepReLU (LpWM): ReLU in the forward pass, GELU gradient in the backward pass."""
    surrogate = F.gelu(x)
    # `surrogate - surrogate.detach()` is exactly 0, so inactive units stay exactly 0.
    return F.relu(x).detach() + (surrogate - surrogate.detach())


class MLPProjector(nn.Module):
    """Two-layer MLP projector with optional BatchNorm1d and cosine-normalized prototype output.

    Args:
        input_dim: Input feature dimension.
        output_dim: Output projection dimension.
        hidden_dim: Hidden layer width.
        relu_out: Apply `rep_relu` to projector outputs (Rectified LpJEPA / RDMReg).
        act: Hidden activation, `"gelu"` (as in LeWM) or `"silu"` (CleanJepa default before v0.2).
        use_bn: Include `BatchNorm1d` between the first linear layer and activation (default True;
            set False for BN-free ViT DINO heads as in Caron et al., 2021).
        cosine_out: L2-normalize hidden features and final linear weight rows with `bias=False` so
            prototype logits lie in `[-1, 1]` (Caron et al., 2021).
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dim: int = 2048,
        relu_out: bool = False,
        act: str = "gelu",
        use_bn: bool = True,
        cosine_out: bool = False,
    ):
        super().__init__()
        if act not in ("gelu", "silu"):
            raise ValueError(f"Unsupported act={act!r}")
        layers: list[nn.Module] = [nn.Linear(input_dim, hidden_dim)]
        if use_bn:
            layers.append(nn.BatchNorm1d(hidden_dim))
        layers.append(nn.GELU() if act == "gelu" else nn.SiLU())
        layers.append(nn.Linear(hidden_dim, output_dim, bias=not cosine_out))
        self.net = nn.Sequential(*layers)
        self.relu_out = relu_out
        self.use_bn = use_bn
        self.cosine_out = cosine_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape[:-1]
        h = x.reshape(-1, x.size(-1))
        if self.cosine_out:
            layers = tuple(self.net)
            for layer in layers[:-1]:
                h = layer(h)
            last = layers[-1]
            assert isinstance(last, nn.Linear)
            y = F.linear(F.normalize(h, dim=-1), F.normalize(last.weight, dim=-1))
        else:
            y = self.net(h)
        y = y.reshape(*orig_shape, -1)
        return rep_relu(y) if self.relu_out else y


class SplitProjector(nn.Module):
    """SplitJEPA's two projection heads on shared encoder features (arXiv:2610.12349).

    An invariant head and a variant head, each an `MLPProjector`, map the same features to the
    invariant block `z_H` and the variant block `z_L`; the output is their concatenation
    `[z_H, z_L]`, so the predictor and planners see one embedding. Each head is an `MLPProjector`
    (Linear, BatchNorm, activation, Linear); the official heads are Linear-ReLU-Linear MLPs of width
    512 without normalization.

    Args:
        input_dim: Encoder feature width.
        invariant_dim: d_H, width of the invariant block (the first d_H output dimensions).
        variant_dim: d_L, width of the variant block.
        hidden_dim, act: As in `MLPProjector`, for each head.
    """

    def __init__(self, input_dim: int, invariant_dim: int, variant_dim: int, hidden_dim: int = 2048, act: str = "gelu"):
        super().__init__()
        if invariant_dim < 1 or variant_dim < 1:
            raise ValueError(f"Both blocks need at least one dimension, got {invariant_dim} and {variant_dim}")
        self.invariant_dim = invariant_dim
        self.invariant_head = MLPProjector(input_dim, invariant_dim, hidden_dim, act=act)
        self.variant_head = MLPProjector(input_dim, variant_dim, hidden_dim, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(..., input_dim) -> (..., d_H + d_L) = [z_H, z_L]."""
        return torch.cat([self.invariant_head(x), self.variant_head(x)], dim=-1)


class ActionEmbedder(nn.Module):
    """Maps continuous action vectors to predictor conditioning embeddings."""

    def __init__(self, action_dim: int, embed_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(action_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, action: torch.Tensor) -> torch.Tensor:
        return self.net(action)


class AdaLNBlock(nn.Module):
    """Transformer block with AdaLN-zero conditioning and optional custom attention mask."""

    def __init__(self, dim: int, heads: int = 8, dim_head: int = 64, mlp_dim: int = 2048, dropout: float = 0.1):
        super().__init__()
        inner = heads * dim_head
        self.heads = heads
        self.dim_head = dim_head
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn_norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout))

        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout),
        )

        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))
        nn.init.zeros_(self.ada[-1].weight)
        nn.init.zeros_(self.ada[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        is_causal: bool = False,
        tokens_per_frame: int = 1,
    ) -> torch.Tensor:
        """x: (B, L, D) with L = T * tokens_per_frame, frame-major; cond: (B, T, D) -> (B, L, D)."""
        B, L, D = x.shape
        # AdaLN modulation is computed once per frame, six (B, T, 1, D) tensors, and broadcast over
        # the tokens of each frame. Repeating it N times instead would cost N-fold linear projections
        # or, with repeat_interleave, N-fold copies of (B, T, 6D) per block, some kept for backward.
        sm, cm, gm, sf, cf, gf = self.ada(cond).unsqueeze(2).chunk(6, dim=-1)

        def per_frame(t: torch.Tensor) -> torch.Tensor:
            return t.reshape(B, -1, tokens_per_frame, D)  # (B, L, D) -> (B, T, N, D), a view

        h = self.attn_norm(_modulate(per_frame(self.norm1(x)), sm, cm).reshape(B, L, D))
        q, k, v = self.to_qkv(h).chunk(3, dim=-1)
        q = q.reshape(B, L, self.heads, self.dim_head).transpose(1, 2)
        k = k.reshape(B, L, self.heads, self.dim_head).transpose(1, 2)
        v = v.reshape(B, L, self.heads, self.dim_head).transpose(1, 2)
        drop = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=drop, is_causal=is_causal)
        x = x + (gm * per_frame(self.to_out(out.transpose(1, 2).reshape(B, L, -1)))).reshape(B, L, D)

        h = _modulate(per_frame(self.norm2(x)), sf, cf).reshape(B, L, D)
        return x + (gf * per_frame(self.mlp(h))).reshape(B, L, D)


class ARPredictor(nn.Module):
    """Causal autoregressive predictor for CLS embeddings: (B, T, D), (B, T, D) -> (B, T, D)."""

    def __init__(
        self,
        num_frames: int = 3,
        embed_dim: int = 192,
        depth: int = 6,
        heads: int = 16,
        dim_head: int = 64,
        mlp_dim: int = 2048,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.frame_pos = nn.Parameter(torch.randn(1, num_frames, embed_dim) * 0.02)
        self.layers = nn.ModuleList(
            [AdaLNBlock(embed_dim, heads, dim_head, mlp_dim, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        h = x + self.frame_pos[:, :T]
        for blk in self.layers:
            h = blk(h, cond, is_causal=True)
        return self.norm(h)

    def predict_branches(
        self,
        prefix: torch.Tensor,
        branches: torch.Tensor,
        prefix_cond: torch.Tensor,
        branch_cond: torch.Tensor,
        *,
        backend: str = "auto",
    ) -> torch.Tensor:
        """Predict `K` causal future branches sharing one history prefix via `shared_prefix_sdpa`.

        Computes AdaLN modulation, QKV projections, causal self-attention, output projection, and
        MLP for `prefix` ONCE per layer (skipping dead final-layer prefix self-attention, `to_out`,
        and `mlp`), matching `K` independent passes of
        `forward(cat([prefix, branches[:, k]], dim=1), cat([prefix_cond, branch_cond[:, k]], dim=1))[:, T_p:]`.
        When any layer is non-native, overridden, hooked, or has active training dropout and
        `K > 0`, falls back to `K` independent `forward` calls for exact parity under matched RNG.

        Args:
            prefix: `(B, T_p, D)` shared history embeddings (`T_p >= 0`).
            branches: `(B, K, T_b, D)` candidate future branch embeddings (`T_b >= 1`).
            prefix_cond: `(B, T_p, D)` action conditioning for `prefix`.
            branch_cond: `(B, K, T_b, D)` action conditioning for `branches`.
            backend: Attention backend (`"auto"`, `"packed"`, `"sdpa"`, or `"triton"`), used only
                on the optimized deterministic path (no active training dropout).

        Returns:
            `(B, K, T_b, D)` predicted branch representations.
        """
        if backend not in VALID_ATTENTION_BACKENDS:
            raise ValueError(
                f"Unknown backend={backend!r}; expected one of {VALID_ATTENTION_BACKENDS}."
            )
        if prefix.ndim != 3:
            raise ValueError(f"prefix must be 3D (B, T_p, D), got shape {tuple(prefix.shape)}.")
        if branches.ndim != 4:
            raise ValueError(
                f"branches must be 4D (B, K, T_b, D), got shape {tuple(branches.shape)}."
            )
        if prefix_cond.shape != prefix.shape:
            raise ValueError(
                f"prefix_cond shape {tuple(prefix_cond.shape)} must match prefix shape "
                f"{tuple(prefix.shape)}."
            )
        if branch_cond.shape != branches.shape:
            raise ValueError(
                f"branch_cond shape {tuple(branch_cond.shape)} must match branches shape "
                f"{tuple(branches.shape)}."
            )
        B, T_p, D = prefix.shape
        B_b, K, T_b, D_b = branches.shape
        if B != B_b or D != D_b:
            raise ValueError(
                f"prefix shape {tuple(prefix.shape)} and branches shape {tuple(branches.shape)} "
                "must agree on batch size B and embed_dim D."
            )
        if T_p + T_b > self.frame_pos.size(1):
            raise ValueError(
                f"T_p + T_b ({T_p + T_b}) exceeds ARPredictor num_frames ({self.frame_pos.size(1)})."
            )

        if K > 0 and not all(
            _is_native_block(blk, AdaLNBlock) and not (blk.training and blk.dropout > 0)
            for blk in self.layers
        ):
            outs = [
                self(
                    torch.cat([prefix, branches[:, k]], dim=1),
                    torch.cat([prefix_cond, branch_cond[:, k]], dim=1),
                )[:, T_p:]
                for k in range(K)
            ]
            return torch.stack(outs, dim=1)

        h_p = prefix + self.frame_pos[:, :T_p]  # (B, T_p, D)
        h_b = branches + self.frame_pos[:, T_p : T_p + T_b].unsqueeze(1)  # (B, K, T_b, D)
        num_layers = len(self.layers)
        resolved = (
            _resolve_shared_prefix_backend(
                backend,
                batch_size=B,
                prefix_len=T_p,
                num_branches=K,
                branch_len=T_b,
                dim=self.layers[0].heads * self.layers[0].dim_head,
                num_heads=self.layers[0].heads,
                is_cuda=prefix.is_cuda,
                causal=True,
                bytes_per_elem=prefix.element_size(),
            )
            if num_layers > 0
            else backend
        )

        for layer_idx, blk in enumerate(self.layers):
            is_last = layer_idx == num_layers - 1

            if T_p > 0:
                sm_p, cm_p, gm_p, sf_p, cf_p, gf_p = blk.ada(prefix_cond).chunk(6, dim=-1)
                hp_in = blk.attn_norm(_modulate(blk.norm1(h_p), sm_p, cm_p))  # (B, T_p, D)
                q_p_raw, k_p_raw, v_p_raw = blk.to_qkv(hp_in).chunk(3, dim=-1)
                k_p = k_p_raw.reshape(B, T_p, blk.heads, blk.dim_head).transpose(1, 2)
                v_p = v_p_raw.reshape(B, T_p, blk.heads, blk.dim_head).transpose(1, 2)
                if not is_last:
                    q_p = q_p_raw.reshape(B, T_p, blk.heads, blk.dim_head).transpose(1, 2)
            else:
                empty_p = h_p.new_empty((B, blk.heads, 0, blk.dim_head))
                q_p = k_p = v_p = empty_p

            sm_b, cm_b, gm_b, sf_b, cf_b, gf_b = blk.ada(branch_cond).chunk(6, dim=-1)
            hb_in = blk.attn_norm(_modulate(blk.norm1(h_b), sm_b, cm_b))  # (B, K, T_b, D)
            q_b_raw, k_b_raw, v_b_raw = blk.to_qkv(hb_in).chunk(3, dim=-1)
            q_b = q_b_raw.reshape(B, K, T_b, blk.heads, blk.dim_head).transpose(2, 3)
            k_b = k_b_raw.reshape(B, K, T_b, blk.heads, blk.dim_head).transpose(2, 3)
            v_b = v_b_raw.reshape(B, K, T_b, blk.heads, blk.dim_head).transpose(2, 3)

            if is_last:
                attn_b = _dispatch_branch_prefix_attention(
                    q_b, k_p, v_p, k_b, v_b, causal_branches=True, backend=resolved
                )
            else:
                attn_p, attn_b = _shared_prefix_sdpa_unchecked(
                    q_p,
                    k_p,
                    v_p,
                    q_b,
                    k_b,
                    v_b,
                    causal_prefix=True,
                    causal_branches=True,
                    backend=resolved,
                )
                if T_p > 0:
                    h_p = h_p + gm_p * blk.to_out(attn_p.transpose(1, 2).reshape(B, T_p, -1))
                    h_p = h_p + gf_p * blk.mlp(_modulate(blk.norm2(h_p), sf_p, cf_p))

            h_b = h_b + gm_b * blk.to_out(attn_b.transpose(2, 3).reshape(B, K, T_b, -1))
            h_b = h_b + gf_b * blk.mlp(_modulate(blk.norm2(h_b), sf_b, cf_b))

        return self.norm(h_b)


class TokenPredictor(nn.Module):
    """Autoregressive predictor for patch tokens: (B, T, N, D), (B, T, D) -> (B, T, N, D).

    Supports two attention topologies:
      - `factorized=False` (default): joint block-causal spatiotemporal attention O(T^2 N^2).
      - `factorized=True`: alternating within-frame spatial attention O(T N^2) and per-slot
        causal temporal attention O(N T^2), reducing attention FLOPs for large N and T.
    """

    def __init__(
        self,
        num_frames: int = 3,
        num_tokens: int = 64,
        embed_dim: int = 192,
        depth: int = 6,
        heads: int = 16,
        dim_head: int = 64,
        mlp_dim: int = 2048,
        dropout: float = 0.1,
        factorized: bool = False,
    ):
        super().__init__()
        self.factorized = factorized
        self.frame_pos = nn.Parameter(torch.randn(1, num_frames, 1, embed_dim) * 0.02)
        self.token_pos = nn.Parameter(torch.randn(1, 1, num_tokens, embed_dim) * 0.02)
        self.layers = nn.ModuleList(
            [AdaLNBlock(embed_dim, heads, dim_head, mlp_dim, dropout) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        B, T, N, D = x.shape
        h = x + self.frame_pos[:, :T] + self.token_pos

        if not self.factorized:
            h_flat = h.reshape(B, T * N, D)
            frame_ids = torch.arange(T, device=x.device).repeat_interleave(N)
            mask = frame_ids[:, None] >= frame_ids[None, :]
            for blk in self.layers:
                h_flat = blk(h_flat, cond, attn_mask=mask, is_causal=False, tokens_per_frame=N)
            return self.norm(h_flat).reshape(B, T, N, D)

        # Factorized space-time: even layers attend spatially per frame; odd layers attend causally over time.
        cond_spatial = cond.reshape(B * T, 1, D)
        cond_temporal = cond.unsqueeze(1).expand(B, N, T, D).reshape(B * N, T, D)
        for idx, blk in enumerate(self.layers):
            if idx % 2 == 0:
                h = blk(h.reshape(B * T, N, D), cond_spatial, is_causal=False, tokens_per_frame=N).reshape(B, T, N, D)
            else:
                h_t = h.transpose(1, 2).reshape(B * N, T, D)
                h = blk(h_t, cond_temporal, is_causal=True).reshape(B, N, T, D).transpose(1, 2)
        return self.norm(h)
