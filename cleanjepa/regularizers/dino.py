"""DINO multi-view self-distillation loss with teacher centering and sharpening.

Reference:
    Caron et al., 2021, "Emerging Properties in Self-Supervised Vision Transformers" (ICCV 2021).

Computes cross-view cross-entropy from a centered, low-temperature EMA teacher distribution over
global views to a higher-temperature student distribution over all views (global + local),
excluding same-view pairs (`g == s`). All softmax, cross-entropy, and center EMA statistics run in
FP32 with autocast disabled to keep sharpening numerically stable under mixed precision.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from cleanjepa.accel import disable_autocast


class DINOLoss(nn.Module):
    """Cross-view self-distillation loss with EMA teacher centering (Caron et al., 2021).

    Args:
        out_dim: Projection output dimension `D >= 1`.
        teacher_temp: Teacher softmax temperature `tau_t > 0` (sharper than `student_temp`).
        student_temp: Student softmax temperature `tau_s > 0`.
        center_momentum: Exponential moving average momentum in `[0, 1)` for the teacher center.
    """

    center: torch.Tensor

    def __init__(
        self,
        out_dim: int,
        *,
        teacher_temp: float = 0.04,
        student_temp: float = 0.1,
        center_momentum: float = 0.9,
    ) -> None:
        super().__init__()
        if out_dim < 1:
            raise ValueError(f"out_dim must be >= 1, got {out_dim}")
        if teacher_temp <= 0.0:
            raise ValueError(f"teacher_temp must be > 0, got {teacher_temp}")
        if student_temp <= 0.0:
            raise ValueError(f"student_temp must be > 0, got {student_temp}")
        if not 0.0 <= center_momentum < 1.0:
            raise ValueError(f"center_momentum must be in [0, 1), got {center_momentum}")

        self.out_dim = int(out_dim)
        self.teacher_temp = float(teacher_temp)
        self.student_temp = float(student_temp)
        self.center_momentum = float(center_momentum)
        self.register_buffer("center", torch.zeros(1, self.out_dim, dtype=torch.float32))

    def forward(
        self,
        student_out: torch.Tensor,
        teacher_out: torch.Tensor,
        *,
        update_center: bool = True,
        stat_axes: tuple[int, ...] = (0, 1),
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute cross-view DINO loss in FP32 and optionally update the teacher center.

        Args:
            student_out: Student view logits of shape `(B, V_s, D)`, where the first `V_g` views
                correspond to the global views and the remaining `V_s - V_g` are local views.
            teacher_out: Teacher global-view logits of shape `(B, V_g, D)` with `1 <= V_g <= V_s`
                and `V_s >= 2`. Always detached internally (stop-gradient target).
            update_center: Update the running FP32 `center` buffer when `self.training` is True.
            stat_axes: Tensor axes of `teacher_out` pooled when updating the teacher center
                (default `(0, 1)`, pooling across batch and global views).

        Returns:
            `(loss, stats)` where `loss` is an FP32 scalar averaged over batch `B` and the
            `V_g * (V_s - 1)` off-diagonal cross-view pairs (`g != s`), and `stats` contains
            detached 0-D FP32 scalar tensors `{"teacher_entropy": Tensor, "center_norm": Tensor}`.
        """
        if student_out.ndim != 3:
            raise ValueError(
                f"student_out must be 3D (B, V_s, D), got shape {tuple(student_out.shape)}"
            )
        if teacher_out.ndim != 3:
            raise ValueError(
                f"teacher_out must be 3D (B, V_g, D), got shape {tuple(teacher_out.shape)}"
            )
        B_s, V_s, D_s = student_out.shape
        B_t, V_g, D_t = teacher_out.shape
        if B_s != B_t or B_s < 1:
            raise ValueError(
                f"student_out batch ({B_s}) and teacher_out batch ({B_t}) must match and be >= 1"
            )
        if D_s != self.out_dim or D_t != self.out_dim:
            raise ValueError(
                f"Expected feature dim D={self.out_dim}, got student D={D_s} and teacher D={D_t}"
            )
        if V_g < 1 or V_s < 2 or V_g > V_s:
            raise ValueError(
                f"Expected 1 <= V_g <= V_s and V_s >= 2, got V_g={V_g}, V_s={V_s}"
            )
        if (
            not isinstance(stat_axes, tuple)
            or len(stat_axes) != 2
            or any(
                not isinstance(ax, int) or isinstance(ax, bool) or not -3 <= ax < 3
                for ax in stat_axes
            )
            or {ax % 3 for ax in stat_axes} != {0, 1}
        ):
            raise ValueError(
                "stat_axes must cover batch and view axes (0, 1) for 3D teacher_out, "
                f"got {stat_axes!r}"
            )

        with disable_autocast(student_out.device):
            teacher_fp32 = teacher_out.detach().float()  # (B, V_g, D)
            teacher_probs = F.softmax(
                (teacher_fp32 - self.center.float()) / self.teacher_temp, dim=-1
            )  # (B, V_g, D)
            student_log_probs = F.log_softmax(
                student_out.float() / self.student_temp, dim=-1
            )  # (B, V_s, D)

            ce_matrix = -torch.einsum("bgd,bsd->bgs", teacher_probs, student_log_probs)
            off_diag = (
                torch.arange(V_g, device=ce_matrix.device).unsqueeze(1)
                != torch.arange(V_s, device=ce_matrix.device).unsqueeze(0)
            )  # (V_g, V_s) with V_g * (V_s - 1) True entries
            loss = ce_matrix[:, off_diag].mean()

            if self.training and update_center:
                with torch.no_grad():
                    batch_center = teacher_fp32.mean(dim=stat_axes, keepdim=False).unsqueeze(0)
                    if dist.is_available() and dist.is_initialized():
                        dist.all_reduce(batch_center, op=dist.ReduceOp.SUM)
                        batch_center.div_(dist.get_world_size())
                    self.center.mul_(self.center_momentum).add_(
                        batch_center.to(dtype=self.center.dtype),
                        alpha=1.0 - self.center_momentum,
                    )

            with torch.no_grad():
                teacher_entropy = -(
                    teacher_probs * teacher_probs.clamp_min(1e-12).log()
                ).sum(dim=-1).mean()
                center_norm = self.center.float().norm()

        return loss, {
            "teacher_entropy": teacher_entropy.detach(),
            "center_norm": center_norm.detach(),
        }
