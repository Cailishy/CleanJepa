"""H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning.

Implements the hierarchical world model from Zhang, Terver, Rabbat, LeCun, and Balestriero,
"H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning"
(arXiv:2610.06805; official code: https://github.com/kevinghst/H-JEPA).

An `HJEPAWorldModel` stacks a CleanJepa Level-1 `JEPAWorldModel` on raw pixels with one or more
coarser `HierarchicalLevel` modules (levels 2 .. N). Each upper level k operates at a coarser
timescale defined by `(temporal_stride, temporal_window_size)`:

  - State encoding: chunks level-(k-1) embeddings with stride `s_k` and window `w_k`, then maps
    each chunk to level-k latent space via `LatentMLPEncoder` (H-JEPA default when w_k == 1),
    `SequenceActionEncoder` (when w_k > 1), or `nn.Identity` (the HWM ablation baseline).
  - Macro-action encoding: chunks level-(k-1) action embeddings starting at the last state of each
    state chunk (`start + w_k - 1`) with chunk length `s_k` (zero-padded past sequence end), and
    compresses each chunk into a compact macro-action via `SequenceActionEncoder`. Recent
    macro-actions are cached in a persistent `latent_action_queue` buffer used by
    `HierarchicalPlanner` to initialize and clip upper-level plans.
  - Autoregressive prediction: reuses CleanJepa's `ARPredictor` + `MLPProjector` + `ActionEmbedder`
    so every level exposes the same `(encode_actions, predict, rollout, goal_cost)` contract.

Differences from the official code:
  - Uses CleanJepa's `ViTEncoder` / `JEPAWorldModel` (CLS token) for Level 1 and CleanJepa's
    `ActionEmbedder` (`Linear -> SiLU -> Linear` of width `embed_dim` instead of `4 * embed_dim`
    with optional Conv1d).
  - Single visual observation stream (no proprioception fusion encoder or DROID IDM loss).
  - Reuses CleanJepa's pure-PyTorch `SIGReg` / `RDMReg` / `VICReg` regularizers without `einops`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import nn

from cleanjepa.accel import disable_autocast
from cleanjepa.models.jepa import JEPAWorldModel, autoregressive_rollout
from cleanjepa.models.predictor import ActionEmbedder, ARPredictor, MLPProjector


class LatentMLPEncoder(nn.Module):
    """Pointwise upper-level latent encoder matching H-JEPA's `ResidualLatentMLP`.

    Maps `(..., input_dim) -> (..., output_dim)` via
    `LayerNorm -> Linear -> GELU -> Linear -> optional LayerNorm`.

    Args:
        input_dim: Lower-level embedding width.
        hidden_dim: Hidden layer width (paper default: 384).
        output_dim: Upper-level embedding width (defaults to `input_dim`).
        final_ln: Whether to apply a trailing `LayerNorm` (paper default: False).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 384,
        output_dim: int | None = None,
        final_ln: bool = False,
    ):
        super().__init__()
        out_dim = input_dim if output_dim is None else int(output_dim)
        self.input_dim = int(input_dim)
        self.output_dim = out_dim
        self.embed_dim = out_dim  # matches JEPAWorldModel's encoder contract
        self.input_norm = nn.LayerNorm(self.input_dim)
        self.fc1 = nn.Linear(self.input_dim, int(hidden_dim))
        self.act = nn.GELU()
        self.fc2 = nn.Linear(int(hidden_dim), out_dim)
        self.final_norm: nn.Module = nn.LayerNorm(out_dim) if final_ln else nn.Identity()

    def forward(
        self, x: torch.Tensor, return_tokens: str = "cls", pool: int = 1
    ) -> torch.Tensor:
        """(..., input_dim) -> (..., output_dim).

        Accepts `return_tokens="cls"` and `pool` so `LatentMLPEncoder` plugs directly into
        `JEPAWorldModel(..., representation="cls")` for proprioceptive or vector-state models.
        """
        if return_tokens != "cls":
            raise ValueError(
                f"LatentMLPEncoder produces one vector per sample and only supports return_tokens='cls', got {return_tokens!r}"
            )
        h = self.act(self.fc1(self.input_norm(x)))
        return self.final_norm(self.fc2(h))


class SequenceActionEncoder(nn.Module):
    """CLS-pooled Transformer sequence encoder for variable-length temporal chunks (H-JEPA).

    Compresses a chunk of lower-level action (or state) embeddings into one compact vector:
    `(B, T, L, input_dim)` with optional bool `padding_mask: (B, T, L)` (`True` = padded)
    -> `(B, T, output_dim)`.

    Args:
        input_dim: Per-step input embedding width.
        output_dim: Output macro-action (or abstract state) width (paper default: 4 for actions).
        d_model: Internal Transformer width (paper default: 64).
        nhead: Number of self-attention heads (paper default: 2).
        num_layers: Number of Transformer encoder layers (paper default: 1).
        ff_mult: Feedforward expansion factor (paper default: 2).
        dropout: Transformer dropout rate (paper default: 0.1).
        max_chunk: Maximum supported chunk length `L` (paper default: 15).
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 4,
        d_model: int = 64,
        nhead: int = 2,
        num_layers: int = 1,
        ff_mult: int = 2,
        dropout: float = 0.1,
        max_chunk: int = 15,
    ):
        super().__init__()
        if max_chunk < 1:
            raise ValueError(f"max_chunk must be >= 1, got {max_chunk}")
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.max_chunk = int(max_chunk)

        self.step_proj = nn.Linear(self.input_dim, int(d_model))
        self.pos = nn.Parameter(torch.zeros(self.max_chunk + 1, int(d_model)))
        nn.init.trunc_normal_(self.pos, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=int(d_model),
            nhead=int(nhead),
            dim_feedforward=int(ff_mult) * int(d_model),
            dropout=float(dropout),
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer, num_layers=int(num_layers), enable_nested_tensor=False
        )
        self.head = nn.Sequential(
            nn.Linear(int(d_model), int(d_model)),
            nn.GELU(),
            nn.LayerNorm(int(d_model)),
            nn.Linear(int(d_model), self.output_dim),
        )
        self.final_ln = nn.LayerNorm(self.output_dim, elementwise_affine=True, eps=1e-6)

    def forward(
        self,
        inputs: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """(B, T, L, input_dim) -> (B, T, output_dim)."""
        if inputs.ndim != 4:
            raise ValueError(f"Expected (B, T, L, D) inputs, got {tuple(inputs.shape)}")
        B, T, L, C = inputs.shape
        if C != self.input_dim:
            raise ValueError(f"Last dim must be {self.input_dim}, got {C}")
        if L > self.max_chunk:
            raise ValueError(f"Chunk length L={L} exceeds max_chunk={self.max_chunk}")

        x = self.step_proj(inputs.reshape(B * T, L, C))  # (B*T, L, d_model)
        x = x + self.pos[1 : L + 1].unsqueeze(0)
        cls_tok = self.pos[0].reshape(1, 1, -1).expand(B * T, 1, -1)
        x = torch.cat([cls_tok, x], dim=1)  # (B*T, L + 1, d_model)

        if padding_mask is None:
            src_key_padding_mask = None
        else:
            pad_cls = torch.zeros(B * T, 1, dtype=torch.bool, device=x.device)
            src_key_padding_mask = torch.cat([pad_cls, padding_mask.reshape(B * T, L)], dim=1)

        # PyTorch 2.1 builds a float key-padding mask in nn.MultiheadAttention and rejects a BF16
        # query under autocast. This small encoder runs in FP32 to keep the mask and query aligned.
        with disable_autocast(x.device):
            y = self.encoder(x.float(), src_key_padding_mask=src_key_padding_mask)
            out = self.final_ln(self.head(y[:, 0]))
        return out.reshape(B, T, self.output_dim).to(dtype=inputs.dtype)


class HierarchicalLevel(nn.Module):
    """Upper world-model level (level >= 2) in an `HJEPAWorldModel`.

    Chunks lower-level state and action streams at `(temporal_stride, temporal_window_size)`,
    encodes abstract states and macro-actions, and runs a causal `ARPredictor` at the coarser
    timescale.

    Args:
        input_dim: Lower-level latent width `D_{k-1}` (also lower-level `act_emb` width).
        embed_dim: This level's latent width `D_k`.
        action_dim: Compact macro-action width `A_k` (paper default: 4).
        temporal_stride: Lower-level steps per step at this level (paper default: 2).
        temporal_window_size: Lower-level states pooled per state at this level (paper default: 1).
        history_size: Autoregressive context length `H_k` (paper default: 3).
        encoder_type: `"latent_mlp"` (H-JEPA default) or `"identity"` (HWM baseline; requires
            `input_dim == embed_dim` and `temporal_window_size == 1`).
        encoder_hidden_dim: Hidden width for `LatentMLPEncoder`.
        encoder_final_ln: Trailing `LayerNorm` on `LatentMLPEncoder` (paper default: False).
        predictor_depth: Number of AdaLN Transformer blocks in `ARPredictor`.
        predictor_heads: Attention heads in `ARPredictor`.
        predictor_dim_head: Per-head dimension in `ARPredictor`.
        predictor_mlp_dim: MLP hidden width in `ARPredictor`.
        projector_hidden_dim: Hidden width in `MLPProjector` prediction head.
        projector_act: Activation in `MLPProjector` (`"gelu"` or `"silu"`).
        head_mode: `"direct"` (`MLPProjector`) or `"residual"` (zero-initialized linear delta).
        dropout: Dropout rate for predictor and sequence encoders.
        action_encoder_dim: Internal Transformer width of `SequenceActionEncoder` (paper default: 64).
        action_encoder_heads: Attention heads of `SequenceActionEncoder` (paper default: 2).
        action_encoder_layers: Layers of `SequenceActionEncoder` (paper default: 1).
        action_queue_size: Ring-buffer capacity for recent training macro-actions (paper default: 4000).
    """

    def __init__(
        self,
        input_dim: int,
        embed_dim: int,
        action_dim: int = 4,
        temporal_stride: int = 2,
        temporal_window_size: int = 1,
        history_size: int = 3,
        encoder_type: str = "latent_mlp",
        encoder_hidden_dim: int = 384,
        encoder_final_ln: bool = False,
        predictor_depth: int = 6,
        predictor_heads: int = 16,
        predictor_dim_head: int = 64,
        predictor_mlp_dim: int = 2048,
        projector_hidden_dim: int = 2048,
        projector_act: str = "gelu",
        head_mode: str = "direct",
        dropout: float = 0.1,
        action_encoder_dim: int = 64,
        action_encoder_heads: int = 2,
        action_encoder_layers: int = 1,
        action_queue_size: int = 4000,
    ):
        super().__init__()
        if temporal_stride < 1:
            raise ValueError(f"temporal_stride must be >= 1, got {temporal_stride}")
        if temporal_window_size < 1:
            raise ValueError(f"temporal_window_size must be >= 1, got {temporal_window_size}")
        if history_size < 1:
            raise ValueError(f"history_size must be >= 1, got {history_size}")
        if encoder_type not in ("latent_mlp", "identity"):
            raise ValueError(f"Unsupported encoder_type={encoder_type!r}; use 'latent_mlp' or 'identity'")
        if head_mode not in ("direct", "residual"):
            raise ValueError(f"Unsupported head_mode={head_mode!r}")

        self.input_dim = int(input_dim)
        self.embed_dim = int(embed_dim)
        self.action_dim = int(action_dim)
        self.temporal_stride = int(temporal_stride)
        self.temporal_window_size = int(temporal_window_size)
        self.history_size = int(history_size)
        self.encoder_type = encoder_type
        self.head_mode = head_mode
        self.action_queue_size = max(0, int(action_queue_size))

        if encoder_type == "identity":
            if self.input_dim != self.embed_dim or self.temporal_window_size != 1:
                raise ValueError(
                    "encoder_type='identity' requires input_dim == embed_dim and temporal_window_size == 1, "
                    f"got input_dim={input_dim}, embed_dim={embed_dim}, window={temporal_window_size}."
                )
            self.encoder: nn.Module = nn.Identity()
        elif self.temporal_window_size == 1:
            self.encoder = LatentMLPEncoder(
                self.input_dim,
                hidden_dim=encoder_hidden_dim,
                output_dim=self.embed_dim,
                final_ln=encoder_final_ln,
            )
        else:
            self.encoder = SequenceActionEncoder(
                input_dim=self.input_dim,
                output_dim=self.embed_dim,
                d_model=max(action_encoder_dim, min(self.embed_dim, 128)),
                nhead=action_encoder_heads,
                num_layers=action_encoder_layers,
                dropout=dropout,
                max_chunk=max(self.temporal_window_size + 1, 15),
            )

        self.action_encoder = SequenceActionEncoder(
            input_dim=self.input_dim,
            output_dim=self.action_dim,
            d_model=action_encoder_dim,
            nhead=action_encoder_heads,
            num_layers=action_encoder_layers,
            dropout=dropout,
            max_chunk=max(self.temporal_stride + 1, 15),
        )
        self.action_embed = ActionEmbedder(self.action_dim, self.embed_dim)
        self.predictor = ARPredictor(
            num_frames=self.history_size,
            embed_dim=self.embed_dim,
            depth=predictor_depth,
            heads=predictor_heads,
            dim_head=predictor_dim_head,
            mlp_dim=predictor_mlp_dim,
            dropout=dropout,
        )
        if head_mode == "direct":
            self.pred_head: nn.Module = MLPProjector(
                self.embed_dim, self.embed_dim, projector_hidden_dim, act=projector_act
            )
        else:
            head = nn.Linear(self.embed_dim, self.embed_dim)
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            self.pred_head = head

        # Ring buffer of training macro-actions; resized dynamically on load_state_dict.
        self.register_buffer("latent_action_queue", torch.zeros(0, self.action_dim), persistent=True)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # The queue grows from 0 rows up to `action_queue_size` during training, so a fresh model's
        # empty (0, A) buffer must be resized before strict loading copies the saved queue.
        key = prefix + "latent_action_queue"
        if key in state_dict and "latent_action_queue" in self._buffers:
            saved = state_dict[key]
            cur = self._buffers["latent_action_queue"]
            target_device = cur.device if cur is not None else saved.device
            target_dtype = cur.dtype if cur is not None else saved.dtype
            self._buffers["latent_action_queue"] = torch.empty(
                saved.shape, device=target_device, dtype=target_dtype
            )
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def _update_action_queue(self, latent_actions: torch.Tensor) -> None:
        """Append first-step macro-actions `(B, A_k)` to the ring buffer during training."""
        if not self.training or self.action_queue_size <= 0:
            return
        samples = latent_actions[:, 0].detach().float()
        queue = self.latent_action_queue
        if queue.numel() == 0:
            updated = samples
        else:
            updated = torch.cat([queue.to(device=samples.device, dtype=samples.dtype), samples], dim=0)
        self._buffers["latent_action_queue"] = updated[-self.action_queue_size :]

    def get_latent_action_queue(self) -> torch.Tensor | None:
        """Return `(M, A_k)` cached training macro-actions, or None if disabled/empty."""
        queue = self.latent_action_queue
        if queue is None or queue.numel() == 0:
            return None
        return queue

    def chunk_states(self, states: torch.Tensor, stride: int | None = None) -> torch.Tensor:
        """Chunk lower-level states `(B, T, D)` into full windows at `stride`.

        Returns:
            `(B, T_out, D)` when `temporal_window_size == 1`, or `(B, T_out, W, D)` otherwise,
            where `T_out = (T - W) // stride + 1`.
        """
        s = self.temporal_stride if stride is None else int(stride)
        w = self.temporal_window_size
        seq_len = states.size(1)
        if seq_len < w:
            raise ValueError(f"Sequence length {seq_len} is shorter than temporal_window_size={w}")
        starts = torch.arange(0, seq_len - w + 1, s, device=states.device)
        if w == 1:
            return states.index_select(1, starts)
        offsets = torch.arange(w, device=states.device)
        idx = (starts[:, None] + offsets[None, :]).reshape(-1)
        return states.index_select(1, idx).reshape(states.size(0), starts.numel(), w, *states.shape[2:])

    def chunk_actions(
        self,
        actions: torch.Tensor,
        num_chunks: int,
        stride: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Chunk lower-level action embeddings `(B, T, D)` aligned to state windows, with zero-padding.

        Action chunk `t` starts at the last state of state chunk `t` (`t * stride + W - 1`) and
        spans `stride` lower-level actions (matching H-JEPA `_action_windows`). Positions past
        `T - 1` are zeroed and marked `True` in `padding_mask`.

        Returns:
            `(chunks, padding_mask)` of shapes `(B, num_chunks, stride, D)` and
            `(B, num_chunks, stride)` bool.
        """
        s = self.temporal_stride if stride is None else int(stride)
        w = self.temporal_window_size
        seq_len = actions.size(1)
        starts = torch.arange(num_chunks, device=actions.device) * s
        action_starts = starts + w - 1
        offsets = torch.arange(s, device=actions.device)
        indices = action_starts[:, None] + offsets[None, :]  # (num_chunks, s)
        valid = indices < seq_len
        padding_mask = ~valid
        clamped = indices.clamp(max=seq_len - 1).reshape(-1)
        chunks = actions.index_select(1, clamped).reshape(actions.size(0), num_chunks, s, *actions.shape[2:])
        valid_mask = valid.unsqueeze(0)
        while valid_mask.ndim < chunks.ndim:
            valid_mask = valid_mask.unsqueeze(-1)
        mask = padding_mask.unsqueeze(0).expand(actions.size(0), -1, -1)
        return chunks * valid_mask.to(dtype=chunks.dtype), mask

    def encode_states(self, lower_emb: torch.Tensor, *, stride: int | None = None) -> torch.Tensor:
        """Chunk lower-level embeddings `(B, T_in, D_{k-1})` and encode into `(B, T_out, D_k)`."""
        chunked = self.chunk_states(lower_emb, stride=stride)
        return self.encoder(chunked)

    def encode_macro_actions(
        self,
        lower_act_emb: torch.Tensor,
        num_chunks: int,
        *,
        stride: int | None = None,
        update_queue: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compress lower-level action embeddings into `(latent_actions, act_emb)`.

        Args:
            lower_act_emb: `(B, T_in, D_{k-1})` lower-level action embeddings.
            num_chunks: Number of upper-level time steps `T_out`.
            stride: Optional override for chunk stride (defaults to `temporal_stride`).
            update_queue: Whether to record `latent_actions[:, 0]` in `latent_action_queue`.

        Returns:
            `latent_actions`: `(B, T_out, A_k)` compact macro-actions.
            `act_emb`: `(B, T_out, D_k)` conditioning embeddings for `predict`.
        """
        chunks, mask = self.chunk_actions(lower_act_emb, num_chunks=num_chunks, stride=stride)
        latent_actions = self.action_encoder(chunks, padding_mask=mask)
        if update_queue:
            self._update_action_queue(latent_actions)
        return latent_actions, self.action_embed(latent_actions)

    def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """(..., A_k) macro-actions -> (..., D_k) predictor conditioning embeddings."""
        return self.action_embed(torch.nan_to_num(actions, nan=0.0))

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        """Predict next level-k latent states: `(B, T, D_k), (B, T, D_k) -> (B, T, D_k)`."""
        h = self.predictor(emb, act_emb)
        if self.head_mode == "direct":
            return self.pred_head(h)
        return emb + self.pred_head(h)

    @torch.no_grad()
    def rollout(self, init_emb: torch.Tensor, action_seq: torch.Tensor) -> torch.Tensor:
        """Autoregressively roll out level-k states without gradients."""
        return autoregressive_rollout(self, init_emb, action_seq)

    def goal_cost(
        self,
        pred_emb: torch.Tensor,
        goal_emb: torch.Tensor,
        *,
        cost_last_n: int = 1,
        intermediate_weight: float = 1.0,
    ) -> torch.Tensor:
        """Planning cost matching H-JEPA `JEPA.criterion`.

        Args:
            pred_emb: `(B, S, T_pred, D_k)` predicted states (excluding the initial context frame,
                or full rollout `(B, S, H + K, D_k)` if called with `cost_last_n == 1`).
            goal_emb: `(B, 1, T_g, D_k)` or `(B, 1, D_k)` target embedding(s).
            cost_last_n: Number of trailing predicted steps scored.
            intermediate_weight: Weight applied to steps before the final scored step.

        Returns:
            `(B, S)` per-candidate costs.
        """
        if goal_emb.ndim == 3:
            goal_emb = goal_emb.unsqueeze(2)  # (B, 1, 1, D)
        window = min(max(1, int(cost_last_n)), pred_emb.size(2))
        pred_tail = pred_emb[:, :, -window:, :]  # (B, S, W, D)
        cost = (pred_tail - goal_emb.expand_as(pred_tail)).square()
        if intermediate_weight != 1.0 and window > 1:
            weights = cost.new_ones(window)
            weights[:-1] = float(intermediate_weight)
            cost = cost * weights.reshape(1, 1, window, 1)
        return cost.sum(dim=(-2, -1))  # Summed over steps and channels, as `JEPA.criterion` does.


class HJEPAWorldModel(nn.Module):
    """Multi-level hierarchical JEPA world model (Zhang et al., arXiv:2610.06805).

    Composes a Level-1 `JEPAWorldModel` on raw pixels with `N - 1` coarser `HierarchicalLevel`
    modules trained end-to-end. Also delegates Level-1 methods (`encode_pixels`, `encode_actions`,
    `predict`, `rollout`, `goal_cost`) to `level1`, so flat Level-1 planners and latent-health
    diagnostics work directly on an `HJEPAWorldModel`.

    Args:
        level1: Base `JEPAWorldModel` operating on raw pixels (`representation="cls"`).
        upper_levels: Ordered sequence of `HierarchicalLevel` modules for levels `2 .. N`.
    """

    def __init__(self, level1: JEPAWorldModel, upper_levels: Sequence[HierarchicalLevel]):
        super().__init__()
        if level1.representation != "cls":
            raise ValueError("HJEPAWorldModel requires level1.representation == 'cls'")
        if len(upper_levels) == 0:
            raise ValueError("HJEPAWorldModel requires at least one upper level (num_levels >= 2)")
        prev_dim = level1.embed_dim
        for idx, upper in enumerate(upper_levels, start=2):
            if upper.input_dim != prev_dim:
                raise ValueError(
                    f"Level {idx} expects input_dim={upper.input_dim}, but level {idx - 1} has embed_dim={prev_dim}"
                )
            prev_dim = upper.embed_dim
        self.level1 = level1
        self.upper_levels = nn.ModuleList(upper_levels)

    @property
    def num_levels(self) -> int:
        """Total number of levels in the hierarchy (1 + len(upper_levels))."""
        return 1 + len(self.upper_levels)

    @property
    def encoder(self) -> nn.Module:
        """Expose Level-1 visual encoder (so `save_world_model` records `img_size`/`patch_size`)."""
        return self.level1.encoder

    @property
    def history_size(self) -> int:
        return self.level1.history_size

    @property
    def embed_dim(self) -> int:
        return self.level1.embed_dim

    @property
    def action_dim(self) -> int:
        return self.level1.action_dim

    def get_level(self, level: int) -> JEPAWorldModel | HierarchicalLevel:
        """Return 1-based level module (`1` -> `level1`, `k >= 2` -> `upper_levels[k - 2]`)."""
        if level < 1 or level > self.num_levels:
            raise IndexError(f"level must be in [1, {self.num_levels}], got {level}")
        return self.level1 if level == 1 else self.upper_levels[level - 2]

    def required_level1_steps(self, rollout_steps: int = 1) -> int:
        """Minimum Level-1 sequence length `T_1` needed to form full windows at every level."""
        r = max(1, int(rollout_steps))
        length = self.get_level(self.num_levels).history_size + r
        for level in range(self.num_levels, 1, -1):
            upper = self.upper_levels[level - 2]
            length = (length - 1) * upper.temporal_stride + upper.temporal_window_size
            target_below = self.get_level(level - 1).history_size + r
            length = max(length, target_below)
        return int(length)

    def _draw_crops_and_level1_frames(
        self,
        seq_len: int,
        rollout_steps: int,
        device: torch.device,
        crop_starts: Mapping[int, int] | None = None,
    ) -> tuple[dict[int, int | None], list[int]]:
        """Draw per-level crop offsets up front and return the sorted Level-1 frames needed."""
        lengths: dict[int, int] = {1: int(seq_len)}
        for level in range(2, self.num_levels + 1):
            upper = self.upper_levels[level - 2]
            lengths[level] = (lengths[level - 1] - upper.temporal_window_size) // upper.temporal_stride + 1

        resolved_starts: dict[int, int | None] = {}
        kept: dict[int, set[int]] = {}
        for level in range(1, self.num_levels + 1):
            target_len = self.get_level(level).history_size + rollout_steps
            if lengths[level] <= target_len:
                resolved_starts[level] = None
                kept[level] = set(range(lengths[level]))
            else:
                if crop_starts is not None and level in crop_starts:
                    start = int(crop_starts[level])
                else:
                    start = int(torch.randint(0, lengths[level] - target_len + 1, (), device=device).item())
                resolved_starts[level] = start
                kept[level] = set(range(start, start + target_len))

        needed = set(kept[self.num_levels])
        for level in range(self.num_levels, 1, -1):
            upper = self.upper_levels[level - 2]
            s, w = upper.temporal_stride, upper.temporal_window_size
            needed = kept[level - 1] | {t * s + k for t in needed for k in range(w)}
        return resolved_starts, sorted(needed)

    def encode_hierarchical(
        self,
        pixels: torch.Tensor,
        actions: torch.Tensor,
        *,
        rollout_steps: int = 1,
        sparse_level1_encode: bool = True,
        crop_starts: Mapping[int, int] | None = None,
    ) -> dict[int, dict[str, torch.Tensor]]:
        """Encode a Level-1 clip through all levels and crop each level to `history_size + rollout_steps`.

        When `sparse_level1_encode=True`, only the Level-1 frames actually read by at least one
        kept crop at any level are passed through the Level-1 visual encoder, scattering results
        into a zero-filled full-length tensor before upper-level chunking. In eval mode the cropped
        outputs equal dense encoding; in train mode a BatchNorm projector takes its batch statistics
        from the kept frames only.

        Args:
            pixels: `(B, T_1, C, H, W)` normalized RGB frames (`T_1 >= required_level1_steps`).
            actions: `(B, T_1, A_1)` normalized Level-1 action blocks.
            rollout_steps: Number of target steps past `history_size` at each level (default 1).
            sparse_level1_encode: Skip Level-1 frames discarded by all crops (default True).
            crop_starts: Optional `{level: start}` dict for deterministic cropping in tests/eval.

        Returns:
            Mapping `{level: {"emb": (B, L_k, D_k), "act_emb": (B, L_k, D_k)}}` for `level = 1..N`.
        """
        B, T1 = pixels.shape[:2]
        r = max(1, int(rollout_steps))
        min_len = self.required_level1_steps(r)
        if T1 < min_len:
            raise ValueError(f"pixels has T={T1} frames, but hierarchy needs at least {min_len} for rollout_steps={r}")

        if sparse_level1_encode:
            starts, frame_indices = self._draw_crops_and_level1_frames(T1, r, pixels.device, crop_starts)
            idx = torch.as_tensor(frame_indices, device=pixels.device, dtype=torch.long)
            sparse_emb = self.level1.encode_pixels(pixels.index_select(1, idx))
            emb_1 = sparse_emb.new_zeros(B, T1, sparse_emb.size(-1))
            emb_1[:, idx] = sparse_emb
        else:
            starts, _ = self._draw_crops_and_level1_frames(T1, r, pixels.device, crop_starts)
            emb_1 = self.level1.encode_pixels(pixels)

        act_1 = self.level1.encode_actions(actions)  # (B, T1, D1)
        embeds: dict[int, torch.Tensor] = {1: emb_1}
        act_embs: dict[int, torch.Tensor] = {1: act_1}

        for level in range(2, self.num_levels + 1):
            upper = self.upper_levels[level - 2]
            emb_k = upper.encode_states(embeds[level - 1])
            _, act_k = upper.encode_macro_actions(act_embs[level - 1], num_chunks=emb_k.size(1), update_queue=True)
            embeds[level] = emb_k
            act_embs[level] = act_k

        out: dict[int, dict[str, torch.Tensor]] = {}
        for level in range(1, self.num_levels + 1):
            target_len = self.get_level(level).history_size + r
            start = starts.get(level)
            emb_k, act_k = embeds[level], act_embs[level]
            if start is not None:
                emb_k = emb_k[:, start : start + target_len]
                act_k = act_k[:, start : start + target_len]
            out[level] = {"emb": emb_k, "act_emb": act_k}
        return out

    @torch.no_grad()
    def encode_all_levels(self, pixels: torch.Tensor) -> dict[int, torch.Tensor]:
        """Encode `(B, T, C, H, W)` observation or goal frames into `{level: (B, 1, D_k)}`.

        For upper levels with `temporal_window_size > 1`, prefix-repeats the earliest available
        embedding when `T < W` and keeps the latest window so the returned state aligns with the
        newest frame (matching H-JEPA `HierarchicalSolver._encode_all_levels`).
        """
        cur = self.level1.encode_pixels(pixels)  # (B, T, D1)
        outputs: dict[int, torch.Tensor] = {1: cur[:, -1:].detach()}
        for level in range(2, self.num_levels + 1):
            upper = self.upper_levels[level - 2]
            w = upper.temporal_window_size
            if cur.size(1) >= w:
                window = cur[:, -w:]
            else:
                prefix = cur[:, :1].expand(-1, w - cur.size(1), -1)
                window = torch.cat([prefix, cur], dim=1)
            cur = upper.encode_states(window)  # (B, 1, D_k)
            outputs[level] = cur[:, -1:].detach()
        return outputs

    def project_states_up(
        self,
        lower_emb: torch.Tensor,
        from_level: int,
        to_level: int,
        *,
        dense: bool = False,
    ) -> torch.Tensor:
        """Encode predicted states `(B, S, T, D)` from `from_level` up to `to_level`.

        Matches H-JEPA `LevelCostModel._project_to_goal_space`: front-pads with `W - 1` copies of
        the initial state for strided projection (or `max(0, W - T)` for dense stride-1
        projection) so every upper window is full.
        """
        if to_level <= from_level:
            return lower_emb
        B, S = lower_emb.shape[:2]
        first_upper = self.upper_levels[from_level - 1]
        w = first_upper.temporal_window_size
        pad = max(0, w - lower_emb.size(2)) if dense else w - 1
        if pad > 0:
            prefix = lower_emb[:, :, :1, :].expand(B, S, pad, lower_emb.size(-1))
            states = torch.cat([prefix, lower_emb], dim=2)
        else:
            states = lower_emb

        cur = states.reshape(B * S, states.size(2), states.size(3))
        stride_override = 1 if dense else None
        for upper_level in range(from_level + 1, to_level + 1):
            upper = self.upper_levels[upper_level - 2]
            cur = upper.encode_states(cur, stride=stride_override)
        return cur.reshape(B, S, cur.size(1), cur.size(2))

    def project_actions_up(
        self,
        lower_actions: torch.Tensor,
        from_level: int,
        *,
        num_states: int,
        dense: bool = False,
    ) -> torch.Tensor:
        """Pool candidate actions `(B, S, T_act, A)` at `from_level` into level `from_level + 1` macro-actions.

        Matches H-JEPA `LevelCostModel._encode_actions_up`: embeds actions with `from_level`'s
        action embedder, front-pads with zeros to match the state prefix pad, suffix-pads to the
        padded state length, chunks with the upper level's stride/window, encodes via the upper
        `action_encoder`, and drops the trailing macro-action pointing past the final state.
        """
        B, S = lower_actions.shape[:2]
        lower_mod = self.get_level(from_level)
        upper_mod = self.upper_levels[from_level - 1]
        w = upper_mod.temporal_window_size
        pad = max(0, w - num_states) if dense else w - 1
        padded_state_len = num_states + pad

        act_emb = lower_mod.encode_actions(lower_actions)  # (B, S, T_act, D_lower)
        if pad > 0:
            act_emb = torch.cat([act_emb.new_zeros(B, S, pad, act_emb.size(-1)), act_emb], dim=2)
        if act_emb.size(2) < padded_state_len:
            suffix = act_emb.new_zeros(B, S, padded_state_len - act_emb.size(2), act_emb.size(-1))
            act_emb = torch.cat([act_emb, suffix], dim=2)

        stride = 1 if dense else upper_mod.temporal_stride
        num_chunks = (padded_state_len - w) // stride + 1
        flat_act = act_emb.reshape(B * S, act_emb.size(2), act_emb.size(3))
        pooled, _ = upper_mod.encode_macro_actions(flat_act, num_chunks=num_chunks, stride=stride, update_queue=False)
        return pooled.reshape(B, S, num_chunks, upper_mod.action_dim)[:, :, :-1, :]

    # Level-1 forwarding so flat planners (CEM/MPPI/Grad) and rollout_mse work out of the box.
    def encode_pixels(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.level1.encode_pixels(pixels)

    def encode_actions(self, actions: torch.Tensor) -> torch.Tensor:
        return self.level1.encode_actions(actions)

    def predict(self, emb: torch.Tensor, act_emb: torch.Tensor) -> torch.Tensor:
        return self.level1.predict(emb, act_emb)

    @torch.no_grad()
    def rollout(self, init_emb: torch.Tensor, action_seq: torch.Tensor) -> torch.Tensor:
        return self.level1.rollout(init_emb, action_seq)

    def goal_cost(self, pred_emb: torch.Tensor, goal_emb: torch.Tensor) -> torch.Tensor:
        return self.level1.goal_cost(pred_emb, goal_emb)


def hjepa_level_losses(
    model: HJEPAWorldModel,
    encoded: Mapping[int, Mapping[str, torch.Tensor]],
    *,
    rollout_steps: int = 1,
    rollout_weight: float = 1.0,
    reg_fns: Mapping[int, nn.Module | None] | None = None,
    reg_weights: Mapping[int, float] | None = None,
    gather_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute end-to-end H-JEPA prediction and anti-collapse losses across all levels in FP32.

    Matches H-JEPA `hjepa_forward`:
      - `rollout_steps == 1`: teacher-forced one-step MSE on `emb[:, :H]` -> `emb[:, 1 : H + 1]`.
      - `rollout_steps > 1`: full-history autoregressive rollout for `rollout_steps` steps; adds
        the teacher-forced anchor when `H > 1` (`tf + rollout_weight * rollout`), or uses only
        `rollout_weight * rollout` when `H == 1` (since step 1 would duplicate teacher forcing).
      - Optional per-level anti-collapse regularizer (e.g., `SIGReg`) weighted by `reg_weights[k]`.

    Args:
        model: `HJEPAWorldModel` instance.
        encoded: Output of `model.encode_hierarchical(...)`.
        rollout_steps: Future steps predicted per level (`>= 1`).
        rollout_weight: Weight on the multi-step autoregressive rollout MSE when `rollout_steps > 1`.
        reg_fns: Optional `{level: regularizer_module}` mapping.
        reg_weights: Optional `{level: weight}` mapping (default 0.0 when omitted).
        gather_fn: Optional differentiable all-gather applied before regularizers under DDP.

    Returns:
        `(total_loss, stats)` where `total_loss` is an FP32 scalar and `stats` holds detached
        per-level scalars (`pred_loss_l1`, `reg_loss_l1`, `loss_l1`, ...).
    """
    r = max(1, int(rollout_steps))
    total_loss: torch.Tensor | None = None
    stats: dict[str, torch.Tensor] = {}

    for level in range(1, model.num_levels + 1):
        mod = model.get_level(level)
        H = mod.history_size
        emb = encoded[level]["emb"]  # (B, H + r, D_k)
        act_emb = encoded[level]["act_emb"]  # (B, H + r, D_k)

        teacher_pred = mod.predict(emb[:, :H], act_emb[:, :H])
        rollout_pred: torch.Tensor | None = None
        if r > 1:
            buf = emb[:, :H]
            for step in range(r):
                next_pred = mod.predict(buf[:, -H:], act_emb[:, step : step + H])[:, -1:]
                buf = torch.cat([buf, next_pred], dim=1)
            rollout_pred = buf[:, H:]

        with disable_autocast(emb.device):
            tf_loss = F.mse_loss(teacher_pred.float(), emb[:, 1 : H + 1].float())
            if r == 1:
                pred_loss = tf_loss
            else:
                assert rollout_pred is not None
                roll_loss = F.mse_loss(rollout_pred.float(), emb[:, H : H + r].float())
                stats[f"rollout_loss_l{level}"] = roll_loss.detach()
                pred_loss = (tf_loss + rollout_weight * roll_loss) if H > 1 else (rollout_weight * roll_loss)

            level_loss = pred_loss
            stats[f"pred_loss_l{level}"] = pred_loss.detach()

            reg_fn = None if reg_fns is None else reg_fns.get(level)
            reg_w = 0.0 if reg_weights is None else float(reg_weights.get(level, 0.0))
            if reg_fn is not None and reg_w > 0.0:
                emb_reg = gather_fn(emb) if gather_fn is not None else emb
                reg_out = reg_fn(emb_reg)
                if isinstance(reg_out, tuple):
                    reg_loss, reg_stats = reg_out
                    for key, value in reg_stats.items():
                        stats[f"{key}_l{level}"] = value.detach()
                else:
                    reg_loss = reg_out
                level_loss = level_loss + reg_w * reg_loss.float()
                stats[f"reg_loss_l{level}"] = reg_loss.detach()

            stats[f"loss_l{level}"] = level_loss.detach()
            total_loss = level_loss if total_loss is None else total_loss + level_loss

    assert total_loss is not None
    return total_loss, stats
