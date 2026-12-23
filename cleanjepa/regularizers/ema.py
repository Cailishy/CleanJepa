"""Exponential Moving Average (EMA) target encoder for I-JEPA / V-JEPA.

Momentum schedules: linear from `base` to `final`, as in the official I-JEPA and V-JEPA code, and
cosine, as in BYOL (Grill et al., 2020) and DINO (Caron et al., 2021).
"""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
from torch import nn


class EMAEncoder(nn.Module):
    """Frozen momentum copy of an online encoder, updated by EMA.

    The target always stays in eval mode, so dropout never adds noise to the prediction targets.
    """

    def __init__(self, online_encoder: nn.Module):
        super().__init__()
        self.target = copy.deepcopy(online_encoder)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.target.eval()

    def train(self, mode: bool = True) -> EMAEncoder:
        """Set the wrapper's mode but keep the target in eval mode."""
        super().train(mode)
        self.target.eval()
        return self

    @torch.no_grad()
    def update(self, online_encoder: nn.Module, momentum: float) -> None:
        pairs = list(zip(self.target.parameters(), online_encoder.parameters(), strict=True))
        if pairs:
            # Batch the two original operations separately to preserve their rounding order.
            target, online = zip(*pairs, strict=True)
            torch._foreach_mul_(target, momentum)
            torch._foreach_add_(target, online, alpha=1.0 - momentum)
        # Buffers (e.g. BatchNorm statistics) are already running values, so copy them directly.
        for b_t, b_o in zip(self.target.buffers(), online_encoder.buffers(), strict=True):
            b_t.copy_(b_o)

    @staticmethod
    def linear_momentum(step: int, total_steps: float, base: float = 0.996, final: float = 1.0) -> float:
        """Linear schedule used by the official I-JEPA (base 0.996) and V-JEPA (base 0.998) code."""
        progress = min(max(step / max(total_steps, 1), 0.0), 1.0)
        return base + (final - base) * progress

    @staticmethod
    def cosine_momentum(step: int, total_steps: float, base: float = 0.996, final: float = 1.0) -> float:
        """Cosine schedule from `base` to `final`, as in BYOL and DINO (I-JEPA / V-JEPA use linear)."""
        progress = min(max(step / max(total_steps, 1), 0.0), 1.0)
        return final - 0.5 * (final - base) * (1.0 + math.cos(math.pi * progress))

    @staticmethod
    def momentum_schedule(kind: str, step: int, total_steps: float, base: float = 0.996, final: float = 1.0) -> float:
        """Momentum for `step` under the named schedule: "constant", "linear", or "cosine"."""
        if kind == "constant":
            return base
        if kind == "linear":
            return EMAEncoder.linear_momentum(step, total_steps, base, final)
        if kind == "cosine":
            return EMAEncoder.cosine_momentum(step, total_steps, base, final)
        raise ValueError(f"Unsupported momentum schedule {kind!r}; expected 'constant', 'linear', or 'cosine'.")

    @torch.no_grad()
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """Run the frozen EMA target encoder with gradients disabled."""
        return self.target(*args, **kwargs)
