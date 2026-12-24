"""Masked-token ViT predictor for I-JEPA and V-JEPA.

Papers: "Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture"
(I-JEPA, Assran et al., 2023) and "Revisiting Feature Prediction for Learning Visual
Representations from Video" (V-JEPA, Bardes et al., 2024). Both use the same narrow ViT predictor:
the visible context tokens plus one learned mask token per target position go through a
Transformer, and the outputs at the target positions are projected back to the encoder width.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn

from cleanjepa.models.video_vit import sincos_pos_embed_3d
from cleanjepa.models.vit import TransformerBlock, sincos_pos_embed_2d
from cleanjepa.primitives import (
    execute_branch_transformer,
    execute_ragged_branch_transformer,
    gather_tokens,
)
from cleanjepa.relations import ExecutionPlan, PredictionGraph, PredictionRelation, plan_execution


def _build_predictor_sincos_pos_embed(
    num_tokens: int,
    pred_dim: int,
    grid_size: int | Sequence[int] | None,
    uniform_power: bool,
) -> torch.Tensor:
    """Build `(1, num_tokens, pred_dim)` 2D or 3D sin-cos embeddings for `MaskedPredictor`."""
    if grid_size is None:
        side = math.isqrt(num_tokens)
        if side * side != num_tokens:
            raise ValueError(
                f"grid_size is required for pos_embed_type='sincos' when num_tokens ({num_tokens}) "
                "is not a perfect square"
            )
        return sincos_pos_embed_2d(pred_dim, side).unsqueeze(0)

    if isinstance(grid_size, int):
        if grid_size * grid_size != num_tokens:
            raise ValueError(
                f"grid_size={grid_size} yields {grid_size * grid_size} tokens, "
                f"expected {num_tokens}"
            )
        return sincos_pos_embed_2d(pred_dim, grid_size).unsqueeze(0)

    dims = tuple(int(d) for d in grid_size)
    if len(dims) == 2:
        if dims[0] * dims[1] != num_tokens:
            raise ValueError(
                f"grid_size={dims} yields {dims[0] * dims[1]} tokens, expected {num_tokens}"
            )
        return sincos_pos_embed_2d(pred_dim, dims).unsqueeze(0)
    if len(dims) == 3:
        if dims[0] * dims[1] * dims[2] != num_tokens:
            raise ValueError(
                f"grid_size={dims} yields {dims[0] * dims[1] * dims[2]} tokens, "
                f"expected {num_tokens}"
            )
        return sincos_pos_embed_3d(pred_dim, dims, uniform_power=uniform_power).unsqueeze(0)
    raise ValueError(f"grid_size must be an int, (H, W), or (T, H, W), got {grid_size!r}")


class MaskedPredictor(nn.Module):
    """Predict encoder embeddings at masked token positions from the visible context tokens.

    The token layout is flat (`num_tokens` positions), so the same module serves image patches
    (I-JEPA) and video tubelets (V-JEPA); the masking strategy stays in the recipe.

    Args:
        num_tokens: Number of token positions in the full (unmasked) input, `N`.
        enc_dim: Encoder embedding width, `D`.
        pred_dim: Predictor width.
        depth: Number of Transformer blocks.
        heads: Attention heads; must divide `pred_dim`.
        num_mask_tokens: Number of mask tokens, one per mask group, `G`.
        zero_init_mask_tokens: Keep the mask tokens at zero instead of truncated-normal
            initialization, as the official V-JEPA predictor does.
        pos_embed_type: `"learned"` (trainable parameter, default) or `"sincos"` (fixed 2D or 3D
            sinusoidal non-trainable buffer matching official I-JEPA / V-JEPA).
        grid_size: Spatial `(H, W)` / `G` or spatiotemporal `(T, H, W)` grid shape used when
            `pos_embed_type="sincos"`. When omitted, a square 2D grid is inferred if `num_tokens`
            is a perfect square.
        norm_eps: Epsilon for all LayerNorm layers (`1e-5` default; `1e-6` in official
            I-JEPA/V-JEPA).
        uniform_power: Passed to `sincos_pos_embed_3d` for 3D sin-cos embeddings.
        independent_targets: If True, default to per-block target prediction where each target
            block attends only to the context and its own mask tokens (official I-JEPA behavior).
        context_reads_target: Whether context tokens may attend to target tokens (default True
            matches official I-JEPA/V-JEPA weights). Set False to isolate context from targets and
            enable `O(C^2 + K(CM + M^2))` shared-prefix execution across independent target blocks.
    """

    def __init__(
        self,
        num_tokens: int,
        enc_dim: int,
        pred_dim: int = 192,
        depth: int = 4,
        heads: int = 3,
        num_mask_tokens: int = 1,
        zero_init_mask_tokens: bool = False,
        pos_embed_type: str = "learned",
        grid_size: int | tuple[int, int] | tuple[int, int, int] | None = None,
        norm_eps: float = 1e-5,
        uniform_power: bool = False,
        independent_targets: bool = False,
        context_reads_target: bool = True,
    ):
        super().__init__()
        if num_mask_tokens < 1:
            raise ValueError(f"num_mask_tokens must be at least 1, got {num_mask_tokens}.")
        if pos_embed_type not in ("learned", "sincos"):
            raise ValueError(
                f"Unknown pos_embed_type={pos_embed_type!r}; expected 'learned' or 'sincos'"
            )
        self.num_tokens = num_tokens
        self.enc_dim = enc_dim
        self.pred_dim = pred_dim
        self.pos_embed_type = pos_embed_type
        self.grid_size = grid_size
        self.norm_eps = norm_eps
        self.uniform_power = uniform_power
        self.independent_targets = independent_targets
        self.context_reads_target = bool(context_reads_target)

        # Parameter names match the recipe classes this replaces, so their checkpoints still load.
        self.in_proj = nn.Linear(enc_dim, pred_dim)
        self.mask_token = nn.Parameter(torch.zeros(num_mask_tokens, 1, pred_dim))
        if pos_embed_type == "learned":
            self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, pred_dim))
        else:
            pos = _build_predictor_sincos_pos_embed(
                num_tokens, pred_dim, grid_size, uniform_power
            )  # (1, N, D_p)
            self.register_buffer("pos_embed", pos)
        self.blocks = nn.ModuleList(
            [TransformerBlock(pred_dim, heads, norm_eps=norm_eps) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(pred_dim, eps=norm_eps)
        self.out_proj = nn.Linear(pred_dim, enc_dim)
        # Keep RNG init order identical to v0.4: mask_token then pos_embed after blocks/norm.
        if not zero_init_mask_tokens:
            nn.init.trunc_normal_(self.mask_token, std=0.02)
        if pos_embed_type == "learned":
            nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        key = f"{prefix}mask_token"
        token = state_dict.get(key)
        if token is not None and token.shape[0] == 1 and token.shape != self.mask_token.shape:
            # Checkpoints before per-group tokens hold one shared token; copy it to every group.
            state_dict[key] = token.repeat(self.mask_token.size(0), 1, 1)
        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def _predict_single(
        self,
        ctx_emb: torch.Tensor,
        pos: torch.Tensor,
        tgt_idx: torch.Tensor,
        mask_token: torch.Tensor,
        *,
        context_reads_target: bool = True,
        backend: str = "auto",
    ) -> torch.Tensor:
        """Predict one `(B, Mt)` block with `ctx_emb` `(B, Mc, D_p)` -> `(B, Mt, D)`."""
        if not context_reads_target:
            return self._predict_blocks_batched(
                ctx_emb,
                pos,
                tgt_idx.unsqueeze(1),
                mask_token,
                context_reads_target=False,
                backend=backend,
            ).squeeze(1)
        tgt_emb = mask_token + gather_tokens(pos, tgt_idx)  # (B, Mt, D_p)
        x = torch.cat([ctx_emb, tgt_emb], dim=1)  # (B, Mc + Mt, D_p)
        for blk in self.blocks:
            x = blk(x)
        return self.out_proj(self.norm(x[:, ctx_emb.size(1) :]))  # (B, Mt, D)

    def _predict_blocks_batched(
        self,
        ctx_emb: torch.Tensor,
        pos: torch.Tensor,
        tgt_blocks: torch.Tensor,
        mask_token: torch.Tensor,
        *,
        context_reads_target: bool = True,
        backend: str = "auto",
    ) -> torch.Tensor:
        """Predict `K` equal-length target blocks `(B, K, Mb)` independently -> `(B, K, Mb, D)`.

        Dispatches both `context_reads_target=False` (shared-prefix `O(C^2 + K(CM + M^2))`) and
        `context_reads_target=True` (folded-batch, or eager fallback for custom/dropout blocks)
        through `execute_branch_transformer`.
        """
        tgt_emb = mask_token + gather_tokens(pos, tgt_blocks)  # (B, K, Mb, D_p)
        return execute_branch_transformer(
            self.blocks,
            ctx_emb,
            tgt_emb,
            visibility="isolated",
            context_reads_target=context_reads_target,
            # Keep single-block GEMM shapes unchanged when K == 1 and context_reads_target=True.
            skip_final_prefix_mlp=tgt_blocks.size(1) > 1 or not context_reads_target,
            backend=backend,
            norm=self.norm,
            out_proj=self.out_proj,
        )

    def forward_relations(
        self,
        ctx_tokens: torch.Tensor,
        relations: PredictionGraph | Sequence[PredictionRelation],
        *,
        mask_group: int = 0,
        backend: str = "auto",
    ) -> dict[str, torch.Tensor]:
        """Execute a `PredictionGraph` or sequence of relations from one source of truth.

        All relations must share one `source` name and one `source_indices` tensor object matching
        `ctx_tokens`, with `condition=None`. Plans via `plan_execution` (grouped compatible `"full"`
        2D relations attend jointly; `"isolated"` and `"causal"` relations stay independent; 3D
        targets run as `K` branches; compatible 2D relations with unequal target lengths execute
        without padding via `execute_ragged_branch_transformer`).

        Args:
            ctx_tokens: `(B, Mc, D)` encoder outputs at the visible context positions.
            relations: `PredictionGraph` or non-empty sequence of `PredictionRelation`s with shared
                `source` and 2D `(B, Mc)` `source_indices`, `condition=None`, and 2D `(B, Mb)` or
                3D `(B, K, Mb)` `target_indices`.
            mask_group: Index in `[0, G)` of the mask token used at target positions.
            backend: Attention backend passed to `execute_branch_transformer`.

        Returns:
            Ordered dict mapping each `rel.name` (input order) to `(B, Mb, D)` or `(B, K, Mb, D)`.
        """
        if not 0 <= mask_group < self.mask_token.size(0):
            raise ValueError(
                f"mask_group must be in [0, {self.mask_token.size(0)}), got {mask_group}."
            )
        graph = (
            relations
            if isinstance(relations, PredictionGraph)
            else PredictionGraph(tuple(relations))
        )
        rel_list = graph.relations
        B, M_ctx, _ = ctx_tokens.shape
        first = rel_list[0]
        src_idx = first.source_indices
        if src_idx is None or src_idx.shape != (B, M_ctx):
            got = None if src_idx is None else tuple(src_idx.shape)
            raise ValueError(
                f"Relation {first.name!r} source_indices must have shape ({B}, {M_ctx}), got {got}."
            )
        for rel in rel_list:
            if rel.source != first.source:
                raise ValueError(
                    f"forward_relations requires one source; got {first.source!r} and "
                    f"{rel.source!r} ({rel.name!r})."
                )
            if rel.source_indices is not src_idx:
                raise ValueError(
                    f"Relation {rel.name!r} uses a distinct source_indices tensor; share one "
                    "source_indices object or call forward_relations separately."
                )
            if rel.condition is not None:
                raise ValueError(
                    f"Relation {rel.name!r} sets condition, which MaskedPredictor cannot consume."
                )
            tgt = rel.target_indices
            if tgt is None or tgt.ndim not in (2, 3) or tgt.size(0) != B:
                got = None if tgt is None else tuple(tgt.shape)
                raise ValueError(
                    f"Relation {rel.name!r} target_indices must be 2D ({B}, Mb) or 3D "
                    f"({B}, K, Mb), got {got}."
                )

        pos = self.pos_embed.expand(B, -1, -1)  # (B, N, D_p)
        ctx_emb = self.in_proj(ctx_tokens) + gather_tokens(pos, src_idx)  # (B, Mc, D_p)
        mask_token = self.mask_token[mask_group]  # (1, D_p)
        plans_3d: list[ExecutionPlan] = []
        groups_2d: dict[tuple[object, ...], list[PredictionRelation]] = {}
        for plan in plan_execution(graph):
            first_tgt = plan.relations[0].target_indices
            assert first_tgt is not None
            if first_tgt.ndim == 3:
                plans_3d.append(plan)
            else:
                first_rel = plan.relations[0]
                if plan.visibility == "full":
                    key: tuple[object, ...] = (
                        plan.visibility,
                        plan.context_reads_target,
                        first_rel.group,
                        first_rel.target,
                        first_rel.stop_gradient_target,
                        first_rel.stat_axes,
                    )
                else:
                    key = (plan.visibility, plan.context_reads_target, first_rel.group)
                groups_2d.setdefault(key, []).extend(plan.relations)

        outputs: dict[str, torch.Tensor] = {}
        for plan in plans_3d:
            rel = plan.relations[0]
            assert rel.target_indices is not None
            outputs[rel.name] = execute_branch_transformer(
                self.blocks,
                ctx_emb,
                mask_token + gather_tokens(pos, rel.target_indices),
                plan=plan,
                backend=backend,
                norm=self.norm,
                out_proj=self.out_proj,
            )  # (B, K, Mb, D)

        for rels in groups_2d.values():
            first_rel = rels[0]
            vis = first_rel.visibility
            ctx_reads = bool(first_rel.context_reads_target)
            lengths = [r.target_indices.size(1) for r in rels]  # type: ignore[union-attr]
            if len(set(lengths)) == 1:
                tgt_idx = torch.stack([r.target_indices for r in rels], dim=1)  # type: ignore[misc]
                out = execute_branch_transformer(
                    self.blocks,
                    ctx_emb,
                    mask_token + gather_tokens(pos, tgt_idx),
                    visibility=vis,
                    context_reads_target=ctx_reads,
                    backend=backend,
                    norm=self.norm,
                    out_proj=self.out_proj,
                )  # (B, K, Mb, D)
                for idx, rel in enumerate(rels):
                    outputs[rel.name] = out[:, idx]
            else:
                branch_embs = [
                    mask_token + gather_tokens(pos, r.target_indices)  # type: ignore[arg-type]
                    for r in rels
                ]
                outs = execute_ragged_branch_transformer(
                    self.blocks,
                    ctx_emb,
                    branch_embs,
                    visibility=vis,
                    context_reads_target=ctx_reads,
                    backend=backend,
                    norm=self.norm,
                    out_proj=self.out_proj,
                )
                for rel, out_k in zip(rels, outs, strict=True):
                    outputs[rel.name] = out_k
        return {rel.name: outputs[rel.name] for rel in rel_list}

    def forward(
        self,
        ctx_tokens: torch.Tensor,
        ctx_idx: torch.Tensor,
        tgt_idx: torch.Tensor | Sequence[torch.Tensor],
        mask_group: int = 0,
        *,
        independent_targets: bool | None = None,
        num_target_blocks: int | None = None,
        context_reads_target: bool | None = None,
        backend: str = "auto",
    ) -> torch.Tensor | list[torch.Tensor]:
        """Predict the target-position embeddings.

        Args:
            ctx_tokens: `(B, Mc, D)` encoder outputs at the context positions.
            ctx_idx: `(B, Mc)` int64 token indices in `[0, N)` of the context tokens.
            tgt_idx: Target token indices in `[0, N)`, in one of three forms:
                - 2D tensor `(B, Mt)`: returns `(B, Mt, D)`. Joint attention by default; if
                  `num_target_blocks=K` is provided, splits into `K` equal blocks and predicts each
                  independently (unless `independent_targets=False`).
                - 3D tensor `(B, K, Mb)`: returns `(B, K, Mb, D)`. Predicts each of the `K` blocks
                  independently by default (pass `independent_targets=False` for joint attention).
                - Sequence of `K` tensors, each `(B, Mk)`: returns `list[Tensor]` of `K` tensors
                  with shapes `(B, Mk, D)`. Predicts each block independently by default (pass
                  `independent_targets=False` for joint attention).
            mask_group: Index in `[0, G)` of the mask token used at every target position.
            independent_targets: Per-call override for whether target blocks are predicted
                independently. Defaults to `self.independent_targets` for 2D `tgt_idx` without
                `num_target_blocks`, and to `True` for structured multi-block inputs (3D tensor,
                sequence of tensors, or `num_target_blocks`).
            num_target_blocks: When `tgt_idx` is a flat 2D `(B, K * Mb)` tensor, the number of
                equal-length target blocks `K` packed along dim 1.
            context_reads_target: Per-call override for `self.context_reads_target`. When `False`,
                dispatches to shared-prefix `execute_branch_transformer`.
            backend: Attention backend when `context_reads_target=False`
                (`"auto"`, `"packed"`, `"sdpa"`, or `"triton"`).

        Returns:
            Predicted embeddings matching `tgt_idx`: `(B, Mt, D)`, `(B, K, Mb, D)`, or a list of
            `K` tensors `(B, Mk, D)`.
        """
        if not 0 <= mask_group < self.mask_token.size(0):
            raise ValueError(
                f"mask_group must be in [0, {self.mask_token.size(0)}), got {mask_group}."
            )
        ctx_reads_tgt = (
            self.context_reads_target if context_reads_target is None else bool(context_reads_target)
        )
        B, _, _ = ctx_tokens.shape
        pos = self.pos_embed.expand(B, -1, -1)  # (B, N, D_p)
        ctx_emb = self.in_proj(ctx_tokens) + gather_tokens(pos, ctx_idx)  # (B, Mc, D_p)
        mask_token = self.mask_token[mask_group]  # (1, D_p)

        if isinstance(tgt_idx, torch.Tensor):
            if tgt_idx.ndim == 2:
                if num_target_blocks is not None:
                    if num_target_blocks < 1 or tgt_idx.size(1) % num_target_blocks != 0:
                        raise ValueError(
                            f"num_target_blocks ({num_target_blocks}) must be >= 1 and divide "
                            f"tgt_idx.size(1) ({tgt_idx.size(1)})"
                        )
                    isolate = True if independent_targets is None else independent_targets
                    if isolate:
                        blk_len = tgt_idx.size(1) // num_target_blocks
                        blocks = tgt_idx.reshape(B, num_target_blocks, blk_len)  # (B, K, Mb)
                        out = self._predict_blocks_batched(
                            ctx_emb,
                            pos,
                            blocks,
                            mask_token,
                            context_reads_target=ctx_reads_tgt,
                            backend=backend,
                        )
                        return out.reshape(B, tgt_idx.size(1), -1)  # (B, Mt, D)
                    return self._predict_single(
                        ctx_emb,
                        pos,
                        tgt_idx,
                        mask_token,
                        context_reads_target=ctx_reads_tgt,
                        backend=backend,
                    )

                isolate = (
                    self.independent_targets
                    if independent_targets is None
                    else independent_targets
                )
                if isolate:
                    raise ValueError(
                        "independent_targets=True with a 2D tgt_idx requires num_target_blocks, "
                        "a 3D (B, K, Mb) tgt_idx, or a sequence of (B, Mk) target block tensors."
                    )
                return self._predict_single(
                    ctx_emb,
                    pos,
                    tgt_idx,
                    mask_token,
                    context_reads_target=ctx_reads_tgt,
                    backend=backend,
                )

            if tgt_idx.ndim == 3:
                if num_target_blocks is not None:
                    raise ValueError("num_target_blocks is only valid for 2D tgt_idx tensors.")
                if tgt_idx.size(0) != B or tgt_idx.size(1) < 1:
                    raise ValueError(
                        f"3D tgt_idx must have shape ({B}, K>=1, Mb), got {tuple(tgt_idx.shape)}"
                    )
                isolate = True if independent_targets is None else independent_targets
                if isolate:
                    return self._predict_blocks_batched(
                        ctx_emb,
                        pos,
                        tgt_idx,
                        mask_token,
                        context_reads_target=ctx_reads_tgt,
                        backend=backend,
                    )
                K, M_blk = tgt_idx.size(1), tgt_idx.size(2)
                out = self._predict_single(
                    ctx_emb,
                    pos,
                    tgt_idx.reshape(B, K * M_blk),
                    mask_token,
                    context_reads_target=ctx_reads_tgt,
                    backend=backend,
                )
                return out.reshape(B, K, M_blk, -1)

            raise ValueError(
                f"tgt_idx tensor must be 2D (B, Mt) or 3D (B, K, Mb), got {tgt_idx.ndim}D"
            )

        # Sequence of K target block tensors [(B, M_0), ..., (B, M_{K-1})]
        if num_target_blocks is not None:
            raise ValueError("num_target_blocks is only valid for 2D tgt_idx tensors.")
        block_list = list(tgt_idx)
        if not block_list:
            raise ValueError("tgt_idx sequence must contain at least one target block.")
        for i, blk in enumerate(block_list):
            if not isinstance(blk, torch.Tensor) or blk.ndim != 2 or blk.size(0) != B:
                shape_info = tuple(blk.shape) if isinstance(blk, torch.Tensor) else ""
                raise ValueError(
                    f"tgt_idx[{i}] must be a 2D tensor with batch size {B}, "
                    f"got {type(blk).__name__} {shape_info}"
                )

        isolate = True if independent_targets is None else independent_targets
        if not isolate:
            lengths = [blk.size(1) for blk in block_list]
            joined = torch.cat(block_list, dim=1)  # (B, sum(Mk))
            out = self._predict_single(
                ctx_emb,
                pos,
                joined,
                mask_token,
                context_reads_target=ctx_reads_tgt,
                backend=backend,
            )  # (B, sum(Mk), D)
            return list(out.split(lengths, dim=1))

        # Batched fast path when all target blocks have equal length (standard I-JEPA).
        first_len = block_list[0].size(1)
        if all(blk.size(1) == first_len for blk in block_list):
            stacked = torch.stack(block_list, dim=1)  # (B, K, Mb)
            out = self._predict_blocks_batched(
                ctx_emb,
                pos,
                stacked,
                mask_token,
                context_reads_target=ctx_reads_tgt,
                backend=backend,
            )  # (B, K, Mb, D)
            return list(out.unbind(dim=1))

        branch_embs = [mask_token + gather_tokens(pos, blk) for blk in block_list]
        return execute_ragged_branch_transformer(
            self.blocks,
            ctx_emb,
            branch_embs,
            visibility="isolated",
            context_reads_target=ctx_reads_tgt,
            backend=backend,
            norm=self.norm,
            out_proj=self.out_proj,
        )
