"""LeWAM: a JEPA that learns the world model and the policy together (LeWAM, Fu et al. 2026).

Paper: "LeWAM: End-to-End World and Action Modeling with JEPAs" (arXiv:2610.12818); official code:
https://github.com/MinghaoFu/lewam. Not the concurrent "LeWAM: A JEPA World Action Model with
Diffusion-Steering-Based MPC" (arXiv:2610.12407).

An image encoder (here a ViT CLS token and a BatchNorm projector, as in LeWM) maps frames to latents
z. One Mixture-of-Transformers (MoT) runs over a single token sequence

    [history (H) | state slots (Q) | goal (0 or 1) | clean actions (Q * frameskip) | action slots (K)]

where the state tokens (history, state slots, goal) and the action tokens use separate weights in
every block (QKV, output, MLP) but attend jointly under a fixed mask:

- history attends to history;
- state slot q attends to history, state slots <= q, and the clean actions of the first q + 1 chunks
  (the dynamics, s_{t + (q + 1) frameskip} from s_<=t and actions);
- goal attends to history and goal;
- clean action i attends to history and clean actions <= i;
- action slot i attends to history, goal, and action slots <= i (the goal-conditioned policy).

So the dynamics never see the goal or the policy's slots, and the policy never sees the dynamics'
slots: one network holds both, and the two heads are read out with separate passes. Each head is a
flow-matching velocity (AdaLN-zero on the slots conditioned on the flow time tau) or a direct MSE
regression from learned query tokens; for sampled goals the action slots are also conditioned on the
normalized goal horizon. Training adds SIGReg (LeJEPA / LeWM) on the encoder latents in the recipe.

Tensor axes: B batch, H history frames, Q predicted states, K predicted actions, A raw action dim,
D the MoT width, z_dim the latent width.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from cleanjepa.models.predictor import MLPProjector

GOAL_TYPES = ("none", "terminal", "sampled")
HEADS = ("flow", "mse")


def sinusoid(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of scalars: (B,) -> (B, dim), `[sin(x f), cos(x f)]` with f = 10000^(-i / (dim / 2))."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=x.device) / half)
    angles = x[:, None].float() * freqs[None]
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


class MoTBlock(nn.Module):
    """Pre-norm Transformer block with separate state and action weights (Mixture of Transformers).

    Tokens before `layout[0]` use the state weights, the rest the action weights; attention is joint.
    The slot tokens get AdaLN-zero modulation from their head's conditioning vector; every other
    token is left unmodulated (shift 0, scale 0, gate 1).

    Args:
        dim: Token width D.
        n_heads: Attention heads.
        cond_state: Modulate the state slots (a flow state head).
        cond_action: Modulate the action slots (a flow action head or a goal horizon).
        mlp_ratio: MLP hidden width over D.
        dropout: Attention and MLP dropout.
    """

    def __init__(
        self, dim: int, n_heads: int, cond_state: bool, cond_action: bool, mlp_ratio: int = 4, dropout: float = 0.0
    ):
        super().__init__()
        self.dim, self.n_heads, self.attn_dropout = dim, n_heads, dropout
        self.norm_attn = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm_mlp = nn.LayerNorm(dim, elementwise_affine=False)
        self.qkv_state, self.qkv_action = nn.Linear(dim, 3 * dim), nn.Linear(dim, 3 * dim)
        self.out_state, self.out_action = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.mlp_state, self.mlp_action = self._mlp(dim, mlp_ratio, dropout), self._mlp(dim, mlp_ratio, dropout)
        self.ada_state = self._adaln_zero(dim) if cond_state else None
        self.ada_action = self._adaln_zero(dim) if cond_action else None

    @staticmethod
    def _mlp(dim: int, mlp_ratio: int, dropout: float) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(mlp_ratio * dim, dim)
        )

    @staticmethod
    def _adaln_zero(dim: int) -> nn.Sequential:
        ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(ada[-1].weight)
        nn.init.zeros_(ada[-1].bias)
        return ada

    def _modulation(
        self, x: torch.Tensor, layout: tuple[int, slice, slice], cond_state: torch.Tensor | None,
        cond_action: torch.Tensor | None,
    ) -> tuple[torch.Tensor, ...]:
        """Per-token (shift, scale, gate) for attention and MLP, each (B, N, D)."""
        _, state_slots, action_slots = layout
        zeros, ones = torch.zeros_like(x), torch.ones_like(x)
        mods = (zeros, zeros.clone(), ones, zeros.clone(), zeros.clone(), ones.clone())
        for cond, ada, slots in ((cond_state, self.ada_state, state_slots), (cond_action, self.ada_action, action_slots)):
            if cond is None:
                continue
            for full, values in zip(mods, ada(cond)[:, None].chunk(6, dim=-1), strict=True):  # values: (B, 1, D)
                full[:, slots] = values
        return mods

    @staticmethod
    def _per_stream(x: torch.Tensor, n_state: int, f_state: nn.Module, f_action: nn.Module) -> torch.Tensor:
        return torch.cat([f_state(x[:, :n_state]), f_action(x[:, n_state:])], dim=1)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor, layout: tuple[int, slice, slice],
        cond_state: torch.Tensor | None, cond_action: torch.Tensor | None,
    ) -> torch.Tensor:
        """Update the tokens.

        Args:
            x: (B, N, D) tokens.
            mask: (B, 1, N, N) boolean attention mask, True where a query row may attend a key column.
            layout: (index of the first action token, slice of the state slots, slice of the action slots).
            cond_state: (B, D) state slot conditioning, or None.
            cond_action: (B, D) action slot conditioning, or None.

        Returns:
            (B, N, D) tokens.
        """
        B, N, D = x.shape
        n_state = layout[0]
        shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = self._modulation(
            x, layout, cond_state, cond_action
        )
        h = self.norm_attn(x) * (1 + scale_attn) + shift_attn
        qkv = self._per_stream(h, n_state, self.qkv_state, self.qkv_action)
        q, k, v = qkv.reshape(B, N, 3, self.n_heads, D // self.n_heads).permute(2, 0, 3, 1, 4)  # 3 x (B, heads, N, d)
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.attn_dropout if self.training else 0.0)
        att = att.transpose(1, 2).reshape(B, N, D)
        x = x + gate_attn * self._per_stream(att, n_state, self.out_state, self.out_action)
        h = self.norm_mlp(x) * (1 + scale_mlp) + shift_mlp
        return x + gate_mlp * self._per_stream(h, n_state, self.mlp_state, self.mlp_action)


class LeWAM(nn.Module):
    """LeWAM world-action model on one camera view.

    Parameter names of everything after the encoder match the official `LeWAM` module, so its weights
    load into this one (and back) with only the encoder keys renamed.

    Args:
        encoder: Image encoder `(N, C, H, W) -> (N, encoder.embed_dim)`, e.g. a `ViTEncoder` (CLS token).
        action_dim: Raw action dimension A of one environment step.
        frameskip: Environment steps per model step; one dynamics step consumes `frameskip` actions.
        z_dim: Latent width (projector output).
        proj_hidden: Projector hidden width.
        d_model: MoT width D.
        n_heads: MoT attention heads.
        depth: MoT blocks.
        dropout: MoT dropout.
        n_flow_steps: Euler steps of the flow-matching sampler.
        num_actions_pred: Actions K in the policy's chunk.
        num_states_pred: Future latents Q predicted by the dynamics, one every `frameskip` steps (0: no dynamics).
        history_len: History frames H.
        goal_type: "none" (goal-blind policy), "terminal" (goal token), or "sampled" (goal token and horizon).
        action_head: "flow" (flow matching) or "mse" (regression) for the actions.
        state_head: "flow" or "mse" for the future latents.
        flow_alpha_act: Action flow time tau ~ Beta(alpha, 1) (1: uniform).
        flow_alpha_state: State flow time parameter (None: `flow_alpha_act`).
    """

    def __init__(
        self,
        encoder: nn.Module,
        action_dim: int,
        frameskip: int = 5,
        z_dim: int = 192,
        proj_hidden: int = 384,
        d_model: int = 192,
        n_heads: int = 4,
        depth: int = 4,
        dropout: float = 0.1,
        n_flow_steps: int = 8,
        num_actions_pred: int = 10,
        num_states_pred: int = 1,
        history_len: int = 2,
        goal_type: str = "sampled",
        action_head: str = "flow",
        state_head: str = "mse",
        flow_alpha_act: float = 1.0,
        flow_alpha_state: float | None = None,
    ):
        super().__init__()
        if goal_type not in GOAL_TYPES:
            raise ValueError(f"goal_type={goal_type!r} must be one of {GOAL_TYPES}")
        if action_head not in HEADS or state_head not in HEADS:
            raise ValueError(f"action_head={action_head!r} and state_head={state_head!r} must be in {HEADS}")
        if num_actions_pred < num_states_pred * frameskip:
            raise ValueError("num_actions_pred must cover the actions of every predicted state (num_states_pred * frameskip)")
        if d_model % n_heads:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")

        self.frameskip, self.action_raw_dim = frameskip, action_dim
        self.z_dim, self.d_model = z_dim, d_model
        self.num_actions_pred, self.num_states_pred = num_actions_pred, num_states_pred
        self.n_clean_actions = num_states_pred * frameskip
        self.history_len = history_len
        self.goal_type = goal_type
        self.goal_cond, self.use_horizon = goal_type != "none", goal_type == "sampled"
        self.action_head, self.state_head = action_head, state_head
        self.flow_alpha_act = float(flow_alpha_act)
        self.flow_alpha_state = float(flow_alpha_act if flow_alpha_state is None else flow_alpha_state)
        self.n_flow_steps = n_flow_steps

        self.encoder = encoder
        # BatchNorm, not LayerNorm, before the latent: a final LayerNorm keeps SIGReg from shaping it (LeWM).
        self.projector = MLPProjector(encoder.embed_dim, z_dim, proj_hidden, act="gelu")

        d = d_model
        self.hist_proj = nn.Linear(z_dim, d)
        self.hist_pos_embed = nn.Parameter(torch.zeros(1, history_len, d))
        self.next_state_proj = nn.Linear(z_dim, d)
        self.next_state_pos = nn.Parameter(torch.zeros(1, num_states_pred, d))
        if state_head == "mse":
            self.next_state_query = nn.Parameter(torch.randn(1, num_states_pred, d) * 0.02)
        if self.goal_cond:
            self.goal_proj = nn.Linear(z_dim, d)
        self.state_type = nn.Embedding(3, d)  # 0 history, 1 state slot, 2 goal
        self.action_proj = nn.Linear(action_dim, d)
        self.action_pos_embed = nn.Parameter(torch.zeros(1, num_actions_pred, d))
        if action_head == "mse":
            self.action_query = nn.Parameter(torch.randn(1, num_actions_pred, d) * 0.02)
        self.action_type = nn.Embedding(2, d)  # 0 clean action, 1 action slot
        self.tau_proj = nn.Linear(d, d)
        if self.use_horizon:
            self.h_proj = nn.Linear(d, d)
        self.blocks = nn.ModuleList(
            MoTBlock(d, n_heads, cond_state=state_head == "flow", cond_action=action_head == "flow" or self.use_horizon,
                     dropout=dropout)
            for _ in range(depth)
        )  # fmt: skip
        self.action_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, action_dim))
        self.state_out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, z_dim))

        # Token layout: [history | state slots | goal | clean actions | action slots], all contiguous.
        sizes = (history_len, num_states_pred, int(self.goal_cond), self.n_clean_actions, num_actions_pred)
        bounds = [0]
        for size in sizes:
            bounds.append(bounds[-1] + size)
        self.hist, self.state_slots, self.goal, self.clean_actions, self.action_slots = (
            slice(bounds[i], bounds[i + 1]) for i in range(5)
        )
        self.n_tokens = bounds[-1]
        self.layout = (self.clean_actions.start, self.state_slots, self.action_slots)
        self.register_buffer("attends", self._attention_map(), persistent=False)

    def _attention_map(self) -> torch.Tensor:
        """(N, N) bool, True where row (query) attends column (key); see the module docstring."""
        attends = torch.zeros(self.n_tokens, self.n_tokens, dtype=torch.bool)
        hist, goal, fs = self.hist, self.goal, self.frameskip
        attends[hist, hist] = True
        for q in range(self.num_states_pred):
            row = self.state_slots.start + q
            attends[row, hist] = True
            attends[row, self.state_slots.start : row + 1] = True
            attends[row, self.clean_actions.start : self.clean_actions.start + (q + 1) * fs] = True
        attends[goal, hist] = True
        attends[goal, goal] = True
        for i in range(self.n_clean_actions):
            row = self.clean_actions.start + i
            attends[row, hist] = True
            attends[row, self.clean_actions.start : row + 1] = True
        for i in range(self.num_actions_pred):
            row = self.action_slots.start + i
            attends[row, hist] = True
            attends[row, goal] = True
            attends[row, self.action_slots.start : row + 1] = True
        return attends

    @property
    def history_size(self) -> int:
        """History frames H (the planners' name for it)."""
        return self.history_len

    @property
    def embed_dim(self) -> int:
        """Latent width z_dim (matches the world-model contract)."""
        return self.z_dim

    @property
    def action_dim(self) -> int:
        """Action width of one model step: frameskip * action_raw_dim."""
        return self.frameskip * self.action_raw_dim

    # -- Encoding --
    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """(N, C, H, W) normalized images -> (N, z_dim) latents."""
        return self.projector(self.encoder(pixels))

    def encode_pixels(self, pixels: torch.Tensor) -> torch.Tensor:
        """(B, T, C, H, W) -> (B, T, z_dim)."""
        B, T = pixels.shape[:2]
        return self.encode(pixels.reshape(B * T, *pixels.shape[2:])).reshape(B, T, self.z_dim)

    # -- MoT --
    def _attn_mask(self, history_pad: torch.Tensor, goal_keep: torch.Tensor | None) -> torch.Tensor:
        """(B, 1, N, N) bool mask: the fixed map with padded history frames and dropped goals removed as keys."""
        B = history_pad.shape[0]
        key_drop = torch.zeros(B, self.n_tokens, dtype=torch.bool, device=history_pad.device)
        key_drop[:, self.hist] = history_pad
        if goal_keep is not None:
            key_drop[:, self.goal] = ~goal_keep[:, None]
        return (self.attends[None] & ~key_drop[:, None, :])[:, None]

    def _slot_conditioning(
        self, tau_a: torch.Tensor | None, tau_s: torch.Tensor | None, h_norm: torch.Tensor | None,
        goal_keep: torch.Tensor, batch_size: int, device: torch.device,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """(B, D) AdaLN conditioning of the state and action slots (None where unmodulated)."""
        if h_norm is not None and not self.use_horizon:
            raise ValueError(f"goal_type={self.goal_type!r} takes no goal horizon")
        cond_state = self.tau_proj(sinusoid(tau_s, self.d_model)) if self.state_head == "flow" else None
        cond_action = self.tau_proj(sinusoid(tau_a, self.d_model)) if self.action_head == "flow" else None
        if self.use_horizon:
            if h_norm is None:
                h = torch.zeros(batch_size, self.d_model, device=device)
            else:
                h = self.h_proj(sinusoid(h_norm, self.d_model)) * goal_keep[:, None]  # a dropped goal has no horizon
            cond_action = h if cond_action is None else cond_action + h
        return cond_state, cond_action

    def forward_mot(
        self,
        z_history: torch.Tensor,
        history_pad: torch.Tensor,
        clean_actions: torch.Tensor,
        noisy_actions: torch.Tensor | None,
        noisy_state: torch.Tensor | None,
        tau_a: torch.Tensor | None,
        tau_s: torch.Tensor | None,
        z_goal: torch.Tensor | None = None,
        h_norm: torch.Tensor | None = None,
        goal_keep: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One MoT pass over the full token sequence.

        Args:
            z_history: (B, H, z_dim) history latents, oldest first.
            history_pad: (B, H) bool, True where a history frame is padding before the episode start.
            clean_actions: (B, Q * frameskip, A) normalized actions the dynamics condition on.
            noisy_actions: (B, K, A) action slot inputs of a flow head (ignored by an MSE head).
            noisy_state: (B, Q, z_dim) state slot inputs of a flow head (ignored by an MSE head).
            tau_a: (B,) action flow time (flow head).
            tau_s: (B,) state flow time (flow head).
            z_goal: (B, z_dim) goal latents; None masks the goal out.
            h_norm: (B,) goal horizon over h_max (goal_type "sampled").
            goal_keep: (B,) bool, False masks that sample's goal and horizon out (goal dropout).

        Returns:
            Action slot outputs (B, K, A) and state slot outputs (B, Q, z_dim): velocities for flow heads,
            predictions for MSE heads.
        """
        B, d, device = z_history.shape[0], self.d_model, z_history.device
        if z_history.shape[1] != self.history_len:
            raise ValueError(
                f"z_history has {z_history.shape[1]} frame(s), expected history_len={self.history_len}"
            )
        if history_pad.shape != (B, self.history_len):
            raise ValueError(
                f"history_pad must have shape {(B, self.history_len)}, got {tuple(history_pad.shape)}"
            )
        state_type, action_type = self.state_type.weight, self.action_type.weight
        hist = self.hist_proj(z_history) + self.hist_pos_embed + state_type[0]
        if self.state_head == "mse":
            slots = self.next_state_query.expand(B, -1, -1) + self.next_state_pos + state_type[1]
        else:
            slots = self.next_state_proj(noisy_state) + self.next_state_pos + state_type[1]
        if goal_keep is None:
            goal_keep = torch.full((B,), z_goal is not None, dtype=torch.bool, device=device)
        parts = [hist, slots]
        if self.goal_cond:
            # A missing goal leaves a zero token that the mask hides.
            goal = self.goal_proj(z_goal)[:, None] + state_type[2] if z_goal is not None else hist.new_zeros(B, 1, d)
            parts.append(goal)
        parts.append(self.action_proj(clean_actions) + self.action_pos_embed[:, : self.n_clean_actions] + action_type[0])
        if self.action_head == "mse":
            parts.append(self.action_query.expand(B, -1, -1) + self.action_pos_embed + action_type[1])
        else:
            parts.append(self.action_proj(noisy_actions) + self.action_pos_embed + action_type[1])
        tokens = torch.cat(parts, dim=1)  # (B, N, D)

        cond_state, cond_action = self._slot_conditioning(tau_a, tau_s, h_norm, goal_keep, B, device)
        mask = self._attn_mask(history_pad, goal_keep if self.goal_cond else None)
        for block in self.blocks:
            tokens = block(tokens, mask, self.layout, cond_state, cond_action)
        return self.action_out(tokens[:, self.action_slots]), self.state_out(tokens[:, self.state_slots])

    # -- Training --
    @staticmethod
    def _masked_mse(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Mean over samples of the mean squared error over each sample's valid tokens (FP32 under AMP)."""
        per_token = ((pred.float() - target.float()) ** 2).mean(-1) * valid
        return (per_token.sum(-1) / valid.sum(-1).clamp(min=1)).mean()

    @staticmethod
    def _sample_flow_time(batch_size: int, alpha: float, device: torch.device) -> torch.Tensor:
        """tau ~ Beta(alpha, 1) by inverse CDF, (B,)."""
        return torch.rand(batch_size, device=device) ** (1.0 / alpha)

    def loss(
        self,
        z_history: torch.Tensor,
        history_pad: torch.Tensor,
        action_target: torch.Tensor,
        action_valid: torch.Tensor,
        state_target: torch.Tensor,
        state_valid: torch.Tensor,
        z_goal: torch.Tensor | None = None,
        h_norm: torch.Tensor | None = None,
        goal_keep: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Policy and dynamics losses of one batch (gradients reach the encoder through every latent).

        A flow head regresses the velocity `target - noise` at `x_tau = (1 - tau) noise + tau target`;
        an MSE head regresses the target. The clean actions of the dynamics are the first
        Q * frameskip actions of `action_target`. Random draws: tau_a, action noise, tau_s, state noise,
        in that order (as in the official code), each only for a flow head.

        Args:
            z_history: (B, H, z_dim) history latents.
            history_pad: (B, H) bool padding mask.
            action_target: (B, K, A) normalized action chunk.
            action_valid: (B, K) 1 for actions inside the episode.
            state_target: (B, Q, z_dim) target latents.
            state_valid: (B, Q) 1 for states inside the episode.
            z_goal: (B, z_dim) goal latents (goal-conditioned models).
            h_norm: (B,) goal horizon over h_max (goal_type "sampled").
            goal_keep: (B,) bool goal dropout mask.

        Returns:
            Scalar action loss and scalar state loss (0 without dynamics).
        """
        B, device = z_history.shape[0], z_history.device
        tau_a = action_noise = noisy_actions = tau_s = state_noise = noisy_state = None
        if self.action_head == "flow":
            tau_a = self._sample_flow_time(B, self.flow_alpha_act, device)
            action_noise = torch.randn_like(action_target)
            noisy_actions = torch.lerp(action_noise, action_target, tau_a[:, None, None].to(action_target.dtype))
        if self.state_head == "flow":
            tau_s = self._sample_flow_time(B, self.flow_alpha_state, device)
            state_noise = torch.randn_like(state_target)
            noisy_state = torch.lerp(state_noise, state_target, tau_s[:, None, None].to(state_target.dtype))

        clean_actions = action_target[:, : self.n_clean_actions]
        action_pred, state_pred = self.forward_mot(
            z_history, history_pad, clean_actions, noisy_actions, noisy_state, tau_a, tau_s, z_goal, h_norm, goal_keep
        )
        action_goal = action_target if self.action_head == "mse" else action_target - action_noise
        loss_action = self._masked_mse(action_pred, action_goal, action_valid)
        if self.num_states_pred == 0:
            return loss_action, loss_action.new_zeros(())
        state_goal = state_target if self.state_head == "mse" else state_target - state_noise
        return loss_action, self._masked_mse(state_pred, state_goal, state_valid)

    # -- Inference --
    def sample_action_noise(
        self, batch_size: int, device: torch.device, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Initial action-flow noise, (B, K, A)."""
        return torch.randn(batch_size, self.num_actions_pred, self.action_raw_dim, device=device, generator=generator)

    def sample_state_noise(
        self, batch_size: int, device: torch.device, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Initial state-flow noise, (B, Q, z_dim)."""
        return torch.randn(batch_size, self.num_states_pred, self.z_dim, device=device, generator=generator)

    def predict_actions(
        self,
        z_history: torch.Tensor,
        history_pad: torch.Tensor,
        z_goal: torch.Tensor | None = None,
        h_norm: torch.Tensor | None = None,
        action_noise: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample the policy's next action chunk (Euler integration of the flow, or the MSE prediction).

        Args:
            z_history: (B, H, z_dim) history latents.
            history_pad: (B, H) bool padding mask.
            z_goal: (B, z_dim) goal latents.
            h_norm: (B,) goal horizon over h_max.
            action_noise: (B, K, A) initial flow noise (drawn from `generator` if None).
            generator: RNG for drawn noise.

        Returns:
            (B, K, A) normalized actions.
        """
        B, device = z_history.shape[0], z_history.device
        # The dynamics tokens are zeros here: the action slots never attend to them.
        clean = torch.zeros(B, self.n_clean_actions, self.action_raw_dim, device=device, dtype=z_history.dtype)
        state_slots = torch.zeros(B, self.num_states_pred, self.z_dim, device=device, dtype=z_history.dtype)
        one = torch.ones(B, device=device)
        if self.action_head == "mse":
            return self.forward_mot(z_history, history_pad, clean, None, state_slots, None, one, z_goal, h_norm)[0]
        actions = action_noise if action_noise is not None else self.sample_action_noise(B, device, generator)
        for i in range(self.n_flow_steps):
            tau = torch.full((B,), i / self.n_flow_steps, device=device)
            velocity, _ = self.forward_mot(z_history, history_pad, clean, actions, state_slots, tau, one, z_goal, h_norm)
            actions = actions + velocity / self.n_flow_steps
        return actions

    def predict_states(
        self,
        z_history: torch.Tensor,
        history_pad: torch.Tensor,
        actions: torch.Tensor,
        state_noise: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Predict the next Q latents with the dynamics.

        Args:
            z_history: (B, H, z_dim) history latents.
            history_pad: (B, H) bool padding mask.
            actions: (B, T, A) normalized actions; the first Q * frameskip are used, zero-padded if T is shorter.
            state_noise: (B, Q, z_dim) initial flow noise (drawn from `generator` if None).
            generator: RNG for drawn noise.

        Returns:
            (B, Q, z_dim) latents, one every `frameskip` steps.
        """
        B, device = z_history.shape[0], z_history.device
        clean = actions[:, : self.n_clean_actions]
        if clean.shape[1] < self.n_clean_actions:
            clean = torch.cat([clean, clean.new_zeros(B, self.n_clean_actions - clean.shape[1], clean.shape[2])], dim=1)
        # The policy tokens are zeros here: the state slots never attend to them.
        action_slots = torch.zeros(B, self.num_actions_pred, self.action_raw_dim, device=device, dtype=clean.dtype)
        one = torch.ones(B, device=device)
        if self.state_head == "mse":
            return self.forward_mot(z_history, history_pad, clean, action_slots, None, one, None)[1]
        states = state_noise if state_noise is not None else self.sample_state_noise(B, device, generator)
        for i in range(self.n_flow_steps):
            tau = torch.full((B,), i / self.n_flow_steps, device=device)
            _, velocity = self.forward_mot(z_history, history_pad, clean, action_slots, states, one, tau)
            states = states + velocity / self.n_flow_steps
        return states

    # -- World-model interface of the CEM and MPPI planners --
    @torch.no_grad()
    def rollout(self, init_emb: torch.Tensor, action_seq: torch.Tensor) -> torch.Tensor:
        """Roll the dynamics forward from a history, one model step (`frameskip` actions) at a time.

        The history carries no actions in LeWAM, so the first H - 1 rows of `action_seq` (the past
        transitions of `JEPAWorldModel.rollout`) are ignored; every frame of `init_emb` counts as observed.

        Args:
            init_emb: (B, H, z_dim) history latents.
            action_seq: (B, H - 1 + K, frameskip * A) actions; row H - 1 + k is model step k.

        Returns:
            (B, H + K, z_dim): the history followed by K predicted latents.
        """
        B, H = init_emb.shape[:2]
        if H > self.history_len:
            raise ValueError(f"init_emb has {H} frames, exceeding history_len={self.history_len}")
        pad_n = self.history_len - H
        if pad_n > 0:
            history = torch.cat([init_emb[:, :1].expand(B, pad_n, -1), init_emb], dim=1)
            pad = torch.cat(
                [
                    torch.ones(B, pad_n, dtype=torch.bool, device=init_emb.device),
                    torch.zeros(B, H, dtype=torch.bool, device=init_emb.device),
                ],
                dim=1,
            )
        else:
            history, pad = init_emb, torch.zeros(B, H, dtype=torch.bool, device=init_emb.device)
        out = [init_emb]
        for k in range(action_seq.shape[1] - (H - 1)):
            step_actions = action_seq[:, H - 1 + k].reshape(B, self.frameskip, self.action_raw_dim)
            next_latent = self.predict_states(history, pad, step_actions)[:, :1]  # (B, 1, z_dim)
            out.append(next_latent)
            history = torch.cat([history[:, 1:], next_latent], dim=1)
            pad = torch.cat([pad[:, 1:], torch.zeros(B, 1, dtype=torch.bool, device=init_emb.device)], dim=1)
        return torch.cat(out, dim=1)

    def goal_cost(self, pred_emb: torch.Tensor, goal_emb: torch.Tensor) -> torch.Tensor:
        """Mean squared latent distance of the last step to the goal: (B, S, T, z_dim), (B, 1, z_dim) -> (B, S)."""
        return (pred_emb[:, :, -1] - goal_emb).pow(2).mean(dim=-1)
