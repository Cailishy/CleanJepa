"""Composable JEPA World Model supporting CLS/patch tokens and direct/residual prediction heads."""

from __future__ import annotations

import torch
from torch import nn

from cleanjepa.models.frozen_eyes import FrozenEyesAdapter
from cleanjepa.models.predictor import (
    ActionEmbedder,
    ARPredictor,
    MLPProjector,
    SplitProjector,
    TokenPredictor,
)
from cleanjepa.models.vit import ViTEncoder


class JEPAWorldModel(nn.Module):
    """Unified JEPA World Model with clean encode / predict / rollout / cost API.

    Args:
        encoder: ViTEncoder (or any image encoder accepting pixels, return_tokens, pool).
        action_dim: Raw action dimensionality (e.g. frameskip * env_action_dim).
        embed_dim: Latent embedding dimension.
        history_size: Number of context frames for autoregressive prediction.
        representation: "cls" (1 vector/frame, LeWM) or "patches" (N spatial tokens/frame).
        pool: Spatial pooling factor when representation == "patches".
        head_mode: "direct" (s_hat = pred_proj(h)) or "residual" (s_hat = s_t + head_d(h)).
        relu_out: Apply RepReLU to the projector output and to the MLP prediction head (non-negative
            LpWM / RDMReg); a linear prediction head stays unconstrained.
            Requires head_mode == "direct", since a residual update could make latents negative.
        predictor_depth: Number of AdaLN Transformer blocks in predictor.
        predictor_heads: Number of attention heads in predictor.
        predictor_dim_head: Per-head dimension in predictor.
        predictor_mlp_dim: FFN width in predictor.
        projector_hidden_dim: Hidden dimension of projector MLPs.
        dropout: Predictor dropout.
        factorized_predictor: Use factorized space-time attention (patches only).
        use_projector: Project encoder features before prediction. Set to False to predict raw
            encoder features (DINO-WM): with a frozen encoder the targets are then fixed and cannot
            collapse, whereas a trainable projector still can. Requires embed_dim == encoder.embed_dim.
        projector_act: Hidden activation of the projector and direct head MLPs ("gelu" as in LeWM).
        intent_actor: Optional INTACT actor (`IntentActionActor`) trained with the world model; it
            maps a latent state and a latent intent to an action, and `DirectPlanner` uses it.
        split_invariant: d_H > 0 replaces the projector by SplitJEPA's two heads (`SplitProjector`):
            the first d_H embedding dimensions are the invariant block, the rest the variant block.
            Needs use_projector=True and relu_out=False.
        dsreg_head: Optional DSReg rotation head (`cleanjepa.DSReg`) trained alongside the world
            model on detached embeddings. It is stored with the model but never used by encode,
            predict, or the planners.
        goal_critic: Optional PlayWM steps-to-goal critic (`GoalValueCritic`) trained on detached
            embeddings; `PlayWMPlanner` scores imagined rollouts with it.
        action_proposer: Optional PlayWM goal-conditioned action proposer (`ActionProposer`)
            trained on detached embeddings; `PlayWMPlanner` guides candidates with it.
        frozen_eyes: Replace the projector with Frozen Eyes' compact frozen-feature adapter
            (arXiv:2612.06637). Requires `representation="cls"` and a frozen encoder; the adapter
            maps the selected readout to one state per frame, and the predictor gains a linear
            input projection.
        frozen_readout: `"cls"`, `"mean"`, or `"grid"` readout of the frozen encoder.
        frozen_grid: `g` for the `"grid"` readout (default 2).
        frozen_adapter: `"linear"` or `"mlp"` (affine plus residual MLP) adapter.
        frozen_adapter_hidden: Width of the residual MLP hidden layers.
        predictor_head: `"mlp"` (the existing BatchNorm head) or `"linear"` (Frozen Eyes uses
            linear input/output projections).
    """

    def __init__(
        self,
        encoder: ViTEncoder,
        action_dim: int,
        embed_dim: int = 192,
        history_size: int = 3,
        representation: str = "cls",
        pool: int = 2,
        head_mode: str = "direct",
        relu_out: bool = False,
        predictor_depth: int = 6,
        predictor_heads: int = 16,
        predictor_dim_head: int = 64,
        predictor_mlp_dim: int = 2048,
        projector_hidden_dim: int = 2048,
        dropout: float = 0.1,
        factorized_predictor: bool = False,
        use_projector: bool = True,
        projector_act: str = "gelu",
        intent_actor: nn.Module | None = None,
        dsreg_head: nn.Module | None = None,
        goal_critic: nn.Module | None = None,
        action_proposer: nn.Module | None = None,
        split_invariant: int = 0,
        frozen_eyes: bool = False,
        frozen_readout: str = "grid",
        frozen_grid: int = 2,
        frozen_adapter: str = "mlp",
        frozen_adapter_hidden: int = 2048,
        predictor_head: str = "mlp",
    ):
        super().__init__()
        if representation not in ("cls", "patches"):
            raise ValueError(f"Unsupported representation={representation!r}")
        if head_mode not in ("direct", "residual"):
            raise ValueError(f"Unsupported head_mode={head_mode!r}")
        if predictor_head not in ("mlp", "linear"):
            raise ValueError(f"Unsupported predictor_head={predictor_head!r}")
        if frozen_eyes:
            if representation != "cls":
                raise ValueError("frozen_eyes=True needs representation='cls'")
            if not use_projector:
                raise ValueError("frozen_eyes=True needs use_projector=True (the adapter is the projector)")
            if relu_out:
                raise ValueError("frozen_eyes=True is incompatible with relu_out")
            if split_invariant:
                raise ValueError("frozen_eyes=True is incompatible with split_invariant")
        self.frozen_eyes = bool(frozen_eyes)
        self.frozen_readout = frozen_readout
        if representation == "patches" and (pool < 1 or encoder.grid_size % pool != 0):
            raise ValueError(f"pool={pool} must divide the encoder grid size {encoder.grid_size}")
        if not use_projector and embed_dim != encoder.embed_dim:
            raise ValueError(
                f"use_projector=False needs embed_dim == encoder.embed_dim, got {embed_dim} != {encoder.embed_dim}"
            )
        if not use_projector and relu_out:
            raise ValueError("relu_out=True needs use_projector=True to make the targets non-negative")
        if split_invariant and not (use_projector and not relu_out and 0 < split_invariant < embed_dim):
            raise ValueError(f"split_invariant={split_invariant} needs a projector, relu_out=False, and 0 < d_H < embed_dim")
        if relu_out and head_mode == "residual":
            raise ValueError('relu_out=True needs head_mode="direct": residual updates can make latents negative')

        self.encoder = encoder
        self.representation = representation
        self.pool = pool
        self.head_mode = head_mode
        self.history_size = history_size
        self.embed_dim = embed_dim
        self.action_dim = int(action_dim)
        if self.frozen_eyes:
            for parameter in self.encoder.parameters():
                parameter.requires_grad_(False)
            self.encoder.eval()
        # Frozen Eyes uses a linear predictor input projection; the default predictor consumes the
        # state directly (LeWM).
        self.pred_input: nn.Module | None = nn.Linear(embed_dim, embed_dim) if self.frozen_eyes else None

        self.split_invariant = split_invariant
        if frozen_eyes:
            self.projector: nn.Module = FrozenEyesAdapter(
                encoder.embed_dim,
                embed_dim,
                readout=frozen_readout,
                grid=frozen_grid,
                mode=frozen_adapter,
                hidden=frozen_adapter_hidden,
                input_grid=getattr(encoder, "grid_size", None),
            )
        elif split_invariant:
            self.projector = SplitProjector(
                encoder.embed_dim, split_invariant, embed_dim - split_invariant, projector_hidden_dim, act=projector_act
            )
        elif use_projector:
            self.projector = MLPProjector(encoder.embed_dim, embed_dim, projector_hidden_dim, relu_out=relu_out, act=projector_act)
        else:
            self.projector = nn.Identity()
        self.action_encoder = ActionEmbedder(action_dim, embed_dim)
        self.intent_actor = intent_actor
        self.dsreg_head = dsreg_head
        self.goal_critic = goal_critic
        self.action_proposer = action_proposer

        if representation == "cls":
            self.predictor: nn.Module = ARPredictor(
                num_frames=history_size,
                embed_dim=embed_dim,
                depth=predictor_depth,
                heads=predictor_heads,
                dim_head=predictor_dim_head,
                mlp_dim=predictor_mlp_dim,
                dropout=dropout,
            )
        else:
            num_tokens = (encoder.grid_size // pool) ** 2
            self.predictor = TokenPredictor(
                num_frames=history_size,
                num_tokens=num_tokens,
                embed_dim=embed_dim,
                depth=predictor_depth,
                heads=predictor_heads,
                dim_head=predictor_dim_head,
                mlp_dim=predictor_mlp_dim,
                dropout=dropout,
                factorized=factorized_predictor,
            )

        if head_mode == "direct":
            if predictor_head == "mlp":
                self.pred_head: nn.Module = MLPProjector(
                    embed_dim, embed_dim, projector_hidden_dim, relu_out=relu_out, act=projector_act
                )
            else:
                self.pred_head = nn.Linear(embed_dim, embed_dim)
        else:
            head = nn.Linear(embed_dim, embed_dim)
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            self.pred_head = head

    def train(self, mode: bool = True) -> JEPAWorldModel:
        """Keep a Frozen Eyes encoder frozen in eval mode while the adapter/predictor train."""
        super().train(mode)
        if self.frozen_eyes:
            self.encoder.eval()
        return self

    def encode_pixels(self, pixels: torch.Tensor) -> torch.Tensor:
        """pixels: (B, T, C, H, W) -> (B, T, D) for cls or (B, T, N, D) for patches."""
        return self.encode_features(pixels)[1]

    def _frozen_flat_features(self, flat: torch.Tensor) -> torch.Tensor:
        """(B * T, C, H, W) -> the fixed Frozen Eyes encoder readout's input features."""
        tokens = "cls" if self.frozen_readout == "cls" else "patches"
        with torch.no_grad():
            return self.encoder(flat, return_tokens=tokens, pool=1)

    @torch.no_grad()
    def frozen_encoder_readout(self, pixels: torch.Tensor) -> torch.Tensor:
        """Frozen Eyes cache input: `(B, T, C, H, W)` -> fixed readout `(B, T, m)`."""
        if not self.frozen_eyes:
            raise ValueError("frozen_encoder_readout needs frozen_eyes=True.")
        B, T = pixels.shape[:2]
        flat = pixels.reshape(B * T, *pixels.shape[2:])
        return self.projector.read(self._frozen_flat_features(flat)).reshape(B, T, -1)

    def encode_cached_features(self, features: torch.Tensor) -> torch.Tensor:
        """A cached `(B, T, m)` Frozen Eyes readout -> compact states `(B, T, D)`."""
        if not self.frozen_eyes:
            raise ValueError("encode_cached_features needs frozen_eyes=True.")
        return self.projector.forward_readout(features)

    def encode_features(self, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encoder features before the projector and the projected embeddings.

        Args:
            pixels: (B, T, C, H, W).

        Returns:
            feat: (B, T, De) for cls or (B, T, N, De) for patches, where De is the encoder width.
                With Frozen Eyes, `feat` keeps the readout's encoder shape (CLS or patch tokens)
                while `emb` is always the compact (B, T, D) state.
            emb: (B, T, D) for cls or (B, T, N, D) for patches.
        """
        B, T = pixels.shape[:2]
        flat = pixels.reshape(B * T, *pixels.shape[2:])
        if self.frozen_eyes:
            feat = self._frozen_flat_features(flat)
            emb = self.projector(feat)
            feat = feat.reshape(B, T, *feat.shape[1:]) if feat.ndim > 1 else feat.reshape(B, T, feat.size(-1))
            return feat, emb.reshape(B, T, self.embed_dim)
        feat = self.encoder(flat, return_tokens=self.representation, pool=self.pool)
        emb = self.projector(feat)
        if self.representation == "cls":
            return feat.reshape(B, T, feat.size(-1)), emb.reshape(B, T, self.embed_dim)
        return feat.reshape(B, T, *feat.shape[1:]), emb.reshape(B, T, feat.size(1), self.embed_dim)

    def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """actions: (..., action_dim) -> (..., embed_dim)."""
        return self.action_encoder(torch.nan_to_num(actions, nan=0.0))

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        """Predict next latent state(s) given context emb and action embeddings."""
        h = self.predictor(self.pred_input(emb) if self.pred_input is not None else emb, act_emb)
        if self.head_mode == "direct":
            return self.pred_head(h)
        return emb + self.pred_head(h)

    def predict_branches(
        self,
        history_emb: torch.Tensor,
        branch_actions: torch.Tensor,
        *,
        past_actions: torch.Tensor | None = None,
        branch_emb: torch.Tensor | None = None,
        backend: str = "auto",
    ) -> torch.Tensor:
        """Predict `K` candidate action futures sharing one encoded history prefix.

        Supports `representation="cls"` (backed by `ARPredictor.predict_branches`) in two modes:
        - **Autoregressive branching** (`branch_emb=None`):
          - `branch_actions` of shape `(B, K, A)` predicts one next state per branch -> `(B, K, D)`.
          - `branch_actions` of shape `(B, K, T_b, A)` rolls out `T_b` steps per branch ->
            `(B, K, T_b, D)`, sharing the prefix frames in `history_emb` via `shared_prefix_sdpa`.
          - `past_actions`, when provided, has shape `(B, H - 1, A)` for `H = history_emb.size(1)`
            (defaults to zeros when omitted).
        - **Teacher-forced multi-branch** (`branch_emb` of shape `(B, K, T_b, D)`):
          - `branch_actions` has shape `(B, K, T_b, A)` and `past_actions` (if provided) has shape
            `(B, T_p, A)` matching `history_emb` `(B, T_p, D)` -> returns `(B, K, T_b, D)`.

        Args:
            history_emb: `(B, H, D)` shared encoded history embeddings.
            branch_actions: `(B, K, A)` or `(B, K, T_b, A)` raw action vectors per branch.
            past_actions: Optional raw actions aligned with the shared history prefix.
            branch_emb: Optional `(B, K, T_b, D)` branch state embeddings for teacher-forced
                multi-branch prediction.
            backend: Attention backend (`"auto"`, `"packed"`, `"sdpa"`, or `"triton"`).

        Returns:
            Predicted latent states of shape `(B, K, D)` (for 3D `branch_actions`) or
            `(B, K, T_b, D)` (for 4D `branch_actions`).
        """
        if not isinstance(self.predictor, ARPredictor):
            raise ValueError(
                "JEPAWorldModel.predict_branches requires representation='cls' (ARPredictor), "
                f"got representation={self.representation!r}."
            )
        if history_emb.ndim != 3:
            raise ValueError(
                f"history_emb must be 3D (B, H, D), got shape {tuple(history_emb.shape)}."
            )
        B, H, D = history_emb.shape
        if D != self.embed_dim:
            raise ValueError(
                f"history_emb dim ({D}) must match model embed_dim ({self.embed_dim})."
            )

        def _apply_head(h_b: torch.Tensor, base_b: torch.Tensor) -> torch.Tensor:
            if self.head_mode == "direct":
                return self.pred_head(h_b)
            return base_b + self.pred_head(h_b)

        if branch_emb is not None:
            if branch_emb.ndim != 4 or branch_actions.ndim != 4:
                raise ValueError(
                    "Teacher-forced predict_branches expects 4D branch_emb (B, K, T_b, D) and "
                    f"4D branch_actions (B, K, T_b, A), got {tuple(branch_emb.shape)} and "
                    f"{tuple(branch_actions.shape)}."
                )
            if branch_emb.shape[:3] != branch_actions.shape[:3] or branch_emb.size(0) != B:
                raise ValueError(
                    f"branch_emb {tuple(branch_emb.shape)} and branch_actions "
                    f"{tuple(branch_actions.shape)} must match on (B={B}, K, T_b)."
                )
            if past_actions is None:
                past_act = history_emb.new_zeros((B, H, self.action_dim))
            else:
                if past_actions.shape != (B, H, self.action_dim):
                    raise ValueError(
                        f"past_actions must have shape ({B}, {H}, {self.action_dim}), "
                        f"got {tuple(past_actions.shape)}."
                    )
                past_act = past_actions
            prefix_in = self.pred_input(history_emb) if self.pred_input is not None else history_emb
            branch_in = self.pred_input(branch_emb) if self.pred_input is not None else branch_emb
            h_b = self.predictor.predict_branches(
                prefix_in,
                branch_in,
                self.encode_actions(past_act),
                self.encode_actions(branch_actions),
                backend=backend,
            )
            return _apply_head(h_b, branch_emb)

        if H < 1:
            raise ValueError("history_emb must contain at least 1 state (H >= 1).")
        squeeze_time = branch_actions.ndim == 3
        if squeeze_time:
            b_actions = branch_actions.unsqueeze(2)  # (B, K, 1, A)
        elif branch_actions.ndim == 4:
            b_actions = branch_actions
        else:
            raise ValueError(
                "branch_actions must be 3D (B, K, A) or 4D (B, K, T_b, A), "
                f"got shape {tuple(branch_actions.shape)}."
            )
        if b_actions.size(0) != B or b_actions.size(-1) != self.action_dim:
            raise ValueError(
                f"branch_actions must have batch {B} and action_dim {self.action_dim}, "
                f"got shape {tuple(branch_actions.shape)}."
            )
        K, T_b = b_actions.size(1), b_actions.size(2)
        if T_b < 1:
            raise ValueError(f"branch_actions horizon T_b must be >= 1, got {T_b}.")

        expected_past = H - 1
        if past_actions is None:
            past_act = history_emb.new_zeros((B, expected_past, self.action_dim))
        else:
            if past_actions.shape != (B, expected_past, self.action_dim):
                raise ValueError(
                    f"past_actions must have shape ({B}, {expected_past}, {self.action_dim}), "
                    f"got {tuple(past_actions.shape)}."
                )
            past_act = past_actions

        past_act_emb = self.encode_actions(past_act)  # (B, H - 1, D)
        branch_act_emb = self.encode_actions(b_actions)  # (B, K, T_b, D)
        window = self.history_size
        rolled: list[torch.Tensor] = []

        for step_idx in range(T_b):
            total_states = H + step_idx
            start = max(0, total_states - window)
            prefix_end = max(start, H - 1)
            prefix_states = history_emb[:, start:prefix_end]  # (B, T_p, D)
            prefix_cond = past_act_emb[:, start:prefix_end]  # (B, T_p, D)

            branch_parts: list[torch.Tensor] = []
            if start < H:
                hist_tail = history_emb[:, max(start, H - 1) : H]  # (B, 1, D)
                branch_parts.append(hist_tail.unsqueeze(1).expand(B, K, -1, D))
            if rolled:
                rolled_start = max(0, start - H)
                branch_parts.extend(rolled[rolled_start:])
            branch_states = (
                branch_parts[0] if len(branch_parts) == 1 else torch.cat(branch_parts, dim=2)
            )
            act_start = max(0, start - (H - 1))
            branch_cond = branch_act_emb[:, :, act_start : step_idx + 1]

            prefix_in = (
                self.pred_input(prefix_states) if self.pred_input is not None else prefix_states
            )
            branch_in = (
                self.pred_input(branch_states) if self.pred_input is not None else branch_states
            )
            h_b = self.predictor.predict_branches(
                prefix_in,
                branch_in,
                prefix_cond,
                branch_cond,
                backend=backend,
            )
            next_state = _apply_head(h_b[:, :, -1:], branch_states[:, :, -1:])  # (B, K, 1, D)
            rolled.append(next_state)

        preds = torch.cat(rolled, dim=2)  # (B, K, T_b, D)
        return preds.squeeze(2) if squeeze_time else preds

    @torch.no_grad()
    def rollout(self, init_emb: torch.Tensor, action_seq: torch.Tensor) -> torch.Tensor:
        """Autoregressively roll out latent states without gradients (see `autoregressive_rollout`).

        Args:
            init_emb: (B, H, D) or (B, H, N, D) initial encoded history [s_0, ..., s_{H-1}].
            action_seq: (B, H - 1 + K, action_dim) actions [a_0, ..., a_{H-2}, a_{H-1}, ..., a_{H+K-2}]
                where a_t transitions s_t -> s_{t+1} (H - 1 past transitions + K future actions).

        Returns:
            Full trajectory embeddings of shape (B, H + K, ...).
        """
        return autoregressive_rollout(self, init_emb, action_seq)

    def goal_cost(self, pred_emb: torch.Tensor, goal_emb: torch.Tensor) -> torch.Tensor:
        """Final-step squared L2 distance to goal. pred_emb: (B, S, T, ...), goal_emb: (B, 1, ...)."""
        diff = pred_emb[:, :, -1] - goal_emb
        reduce_dims = tuple(range(2, diff.ndim))
        return diff.pow(2).sum(dim=reduce_dims)


def autoregressive_rollout(model: nn.Module, init_emb: torch.Tensor, action_seq: torch.Tensor) -> torch.Tensor:
    """Autoregressively roll out latent states, keeping autograd.

    The gradient planner backpropagates through this; `JEPAWorldModel.rollout` is the no-grad
    version. Works with any model that has `history_size`, `encode_actions(actions)`, and
    `predict(emb, act_emb)` returning one prediction per context frame.

    Args:
        model: World model, e.g. a JEPAWorldModel.
        init_emb: (B, H, D) or (B, H, N, D) initial encoded history [s_0, ..., s_{H-1}].
        action_seq: (B, H - 1 + K, action_dim) actions, where a_t transitions s_t -> s_{t+1}.

    Returns:
        (B, H + K, ...) embeddings: the H given states followed by K predicted ones.
    """
    H, total_steps, window = init_emb.size(1), action_seq.size(1), model.history_size
    emb = init_emb
    act_emb = model.encode_actions(action_seq)
    for step in range(H, total_steps + 1):
        # emb holds `step` states here; predict s_step from the last `window` states and their actions.
        ctx_emb = emb[:, -window:]
        ctx_act = act_emb[:, max(0, step - window) : step]
        next_emb = model.predict(ctx_emb, ctx_act)[:, -1:]
        emb = torch.cat([emb, next_emb], dim=1)
    return emb
