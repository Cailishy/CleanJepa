"""Sketched Isotropic Gaussian Regularization (SIGReg) from LeJEPA / LeWM.

Projects embeddings onto random unit directions and tests each 1D marginal against N(0, 1)
using the Epps-Pulley characteristic-function statistic:

    EP = integral |phi_hat(t) - exp(-t^2 / 2)|^2 * exp(-t^2 / 2) dt

The default is the LeWM reference rule: a 17-point trapezoid on [0, 3]. The optional 7-node
Gauss-Hermite rule needs fewer trig evaluations and is accurate near N(0, 1), but its nodes are too
sparse for spread-out data. For N(0, s^2) its error is about -15% at s = 2 and +36% at s = 5, and it
can miss some strongly non-Gaussian mixtures entirely.

For patch-token embeddings (B, T, N, D), SIGReg MUST measure spread across images (B),
never pooled across (B * N): pooling across spatial positions lets static background textures
satisfy the Gaussian test while collapsing across images.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from cleanjepa.accel import disable_autocast


def _gauss_hermite_positive_nodes(num_pos_knots: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute positive nodes & weights for integral_{-inf}^{inf} f(t) exp(-t^2 / 2) dt via Golub-Welsch.

    Uses only pure PyTorch (symmetric tridiagonal eigendecomposition of the physicist's Hermite
    Jacobi matrix), scaled by sqrt(2) so the weight is exp(-t^2 / 2).
    """
    n = 2 * num_pos_knots
    idx = torch.arange(1, n, dtype=torch.float64)
    off_diag = torch.sqrt(idx / 2.0)
    jacobi = torch.diag(off_diag, 1) + torch.diag(off_diag, -1)
    eigvals, eigvecs = torch.linalg.eigh(jacobi)
    # Physicist's Hermite: integral g(u) exp(-u^2) du; substitute u = t / sqrt(2) -> t = sqrt(2) u, dt = sqrt(2) du
    nodes = eigvals * math.sqrt(2.0)
    weights = (eigvecs[0].square() * math.sqrt(math.pi)) * math.sqrt(2.0)
    # By even symmetry of the Epps-Pulley integrand, keep only positive nodes and double their weights
    pos = nodes > 0
    return nodes[pos].float(), (2.0 * weights[pos]).float()


class SIGReg(nn.Module):
    """Single-GPU Sketched Isotropic Gaussian Regularizer.

    Args:
        knots: Number of quadrature points (default: 17 for trapezoid, 7 positive nodes for hermite).
        num_proj: Number of random 1D unit projections per forward pass.
        token_mode: How to handle 4D token tensors (B, T, N, D):
            - "framemean": average over N tokens first -> (B, T, D), matching CLS SIGReg strength
              while allowing static background tokens to stay still.
            - "per_position": apply SIGReg independently per spatial position -> (B, T * N, D).
        quadrature: "trapezoid" (uniform grid on [0, 3], the LeWM reference) or "hermite" (cheaper,
            but inaccurate far from N(0, 1); see the module docstring).
        use_triton: When True, delegate the Epps-Pulley statistic to
            `cleanjepa.systems.kernels.fused_sigreg_epps_pulley` (uses the fused Triton kernel on
            CUDA when Triton is installed and falls back automatically to FP32 pure PyTorch).
    """

    def __init__(
        self,
        knots: int | None = None,
        num_proj: int = 1024,
        token_mode: str = "framemean",
        quadrature: str = "trapezoid",
        use_triton: bool = False,
    ):
        super().__init__()
        if token_mode not in ("framemean", "per_position"):
            raise ValueError(f"Unsupported token_mode={token_mode!r}")
        if quadrature not in ("hermite", "trapezoid"):
            raise ValueError(f"Unsupported quadrature={quadrature!r}")
        if knots is None:
            knots = 17 if quadrature == "trapezoid" else 7
        self.num_proj = num_proj
        self.token_mode = token_mode
        self.quadrature = quadrature
        self.use_triton = bool(use_triton)
        if self.use_triton:
            from cleanjepa.systems.kernels import fused_sigreg_epps_pulley

            self._fused_epps_pulley = fused_sigreg_epps_pulley
        else:
            self._fused_epps_pulley = None

        if quadrature == "hermite":
            t, weights = _gauss_hermite_positive_nodes(knots)
            phi = torch.exp(-t.square() / 2.0)
            self._uniform_step: float | None = None
        else:
            t = torch.linspace(0.0, 3.0, knots, dtype=torch.float32)
            dt = 3.0 / max(knots - 1, 1)
            w = torch.full((knots,), 2.0 * dt, dtype=torch.float32)
            w[[0, -1]] = dt
            phi = torch.exp(-t.square() / 2.0)
            weights = w * phi
            self._uniform_step = dt if knots >= 2 else None

        self.register_buffer("t", t)
        self.register_buffer("phi", phi)
        self.register_buffer("weights", weights)

    def _epps_pulley(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, G, D) where B is the sample (batch) axis."""
        x = x.float()
        proj_dirs = torch.randn(x.size(-1), self.num_proj, device=x.device, dtype=x.dtype)
        proj_dirs = proj_dirs / proj_dirs.norm(p=2, dim=0, keepdim=True).clamp_min(1e-12)

        # Project in batch-major (B, G, D) so backward yields contiguous batch-major gradients;
        # fused/MPS kernels take (G, B, P) and fold transpose(0, 1) back to (B, G * P) zero-copy.
        proj = x @ proj_dirs  # (B, G, num_proj)
        if proj.device.type == "mps":
            from cleanjepa.systems.mps_kernels import HAS_MPS_SHADERS, mps_sigreg_epps_pulley

            if HAS_MPS_SHADERS:
                return mps_sigreg_epps_pulley(
                    proj.transpose(0, 1),
                    self.t,
                    self.weights,
                    self.phi,
                    uniform_step=self._uniform_step,
                )
        if self._fused_epps_pulley is not None:
            return self._fused_epps_pulley(
                proj.transpose(0, 1),
                self.t,
                self.weights,
                self.phi,
                use_triton=True,
                uniform_step=self._uniform_step,
            )

        # (B, G, num_proj, knots)
        x_t = proj.unsqueeze(-1) * self.t
        err = (x_t.cos().mean(dim=0) - self.phi).square() + x_t.sin().mean(dim=0).square()
        statistic = (err @ self.weights) * x.size(0)
        return statistic.mean()

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        """Accepts (B, D), (B, T, D), or (B, T, N, D). Always computed in FP32, even under AMP."""
        with disable_autocast(emb.device):
            return self._forward_fp32(emb.float())

    def _forward_fp32(self, emb: torch.Tensor) -> torch.Tensor:
        """emb: FP32 (B, D), (B, T, D), or (B, T, N, D) -> scalar loss."""
        if emb.ndim == 2:
            return self._epps_pulley(emb.unsqueeze(1))
        if emb.ndim == 3:
            return self._epps_pulley(emb)
        if emb.ndim == 4:
            B, T, N, D = emb.shape
            if self.token_mode == "framemean":
                return self._epps_pulley(emb.mean(dim=2))
            return self._epps_pulley(emb.reshape(B, T * N, D))
        raise ValueError(f"Expected 2D, 3D, or 4D tensor, got shape {tuple(emb.shape)}")
