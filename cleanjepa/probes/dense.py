"""DINOv2-style dense linear probing (`1x1 Conv2d` + bilinear upsampling) on frozen patch grids."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from cleanjepa.accel import disable_autocast
from cleanjepa.utils import eval_mode

_VALID_DENSE_TASKS = ("classification", "regression")
_VALID_DENSE_NORMS = ("batchnorm", "layernorm")


class DenseLinearProbe(nn.Module):
    """Per-patch linear head on frozen patch grids, upsampled bilinearly to the target size."""

    def __init__(self, embed_dim: int, num_outputs: int, norm: str = "batchnorm") -> None:
        super().__init__()
        if embed_dim < 1:
            raise ValueError(f"embed_dim must be >= 1, got {embed_dim}")
        if num_outputs < 1:
            raise ValueError(f"num_outputs must be >= 1, got {num_outputs}")
        if norm not in _VALID_DENSE_NORMS:
            raise ValueError(f"Unknown norm={norm!r}; expected one of {_VALID_DENSE_NORMS}")
        self.embed_dim = embed_dim
        self.num_outputs = num_outputs
        self.norm_type = norm
        if norm == "batchnorm":
            self.norm: nn.Module = nn.BatchNorm2d(embed_dim, affine=False)
        else:
            self.norm = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.head = nn.Conv2d(embed_dim, num_outputs, kernel_size=1)

    def forward(self, grid: torch.Tensor, out_size: tuple[int, int] | None = None) -> torch.Tensor:
        """Map patch grids `(B, H_p, W_p, D)` to dense outputs `(B, num_outputs, H, W)`."""
        if grid.ndim != 4 or grid.size(-1) != self.embed_dim:
            raise ValueError(
                f"Expected grid of shape (B, H_p, W_p, {self.embed_dim}), got {tuple(grid.shape)}"
            )
        if self.norm_type == "layernorm":
            x = self.norm(grid).permute(0, 3, 1, 2)  # (B, D, H_p, W_p)
        else:
            x = self.norm(grid.permute(0, 3, 1, 2))  # (B, D, H_p, W_p)
        out = self.head(x)  # (B, num_outputs, H_p, W_p)
        if out_size is not None and tuple(out.shape[-2:]) != tuple(out_size):
            out = F.interpolate(out, size=tuple(out_size), mode="bilinear", align_corners=False)
        return out


def _check_dense_inputs(
    grids: torch.Tensor, targets: torch.Tensor, task: str, name: str
) -> torch.Tensor:
    """Validate `(N, H_p, W_p, D)` grids against dense targets; return targets in loss layout."""
    if task not in _VALID_DENSE_TASKS:
        raise ValueError(f"Unknown task={task!r}; expected one of {_VALID_DENSE_TASKS}")
    if grids.ndim != 4:
        raise ValueError(f"{name} grids must be 4D (N, H_p, W_p, D), got {tuple(grids.shape)}")
    if grids.size(0) == 0:
        raise ValueError(f"{name} grids must be non-empty")
    if targets.size(0) != grids.size(0):
        raise ValueError(f"{name} targets have {targets.size(0)} samples, grids {grids.size(0)}")
    if task == "classification":
        if targets.ndim != 3:
            raise ValueError(
                f"{name} classification targets must be (N, H, W), got {tuple(targets.shape)}"
            )
        return targets.long()
    if targets.ndim == 3:
        targets = targets.unsqueeze(1)  # (N, 1, H, W)
    if targets.ndim != 4:
        raise ValueError(
            f"{name} regression targets must be (N, H, W) or (N, C, H, W), "
            f"got {tuple(targets.shape)}"
        )
    return targets.float()


def train_dense_probe(
    train_grids: torch.Tensor,
    train_targets: torch.Tensor,
    num_outputs: int,
    task: str = "classification",
    norm: str = "batchnorm",
    epochs: int = 20,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 32,
    ignore_index: int = 255,
    seed: int = 0,
    device: torch.device | str | None = None,
) -> DenseLinearProbe:
    """Train a `DenseLinearProbe` on frozen patch grids with an explicit AdamW + cosine loop."""
    targets = _check_dense_inputs(train_grids, train_targets, task, "train")
    if task == "classification" and num_outputs < 2:
        raise ValueError(f"num_outputs must be >= 2 for classification, got {num_outputs}")
    if task == "regression" and targets.size(1) != num_outputs:
        raise ValueError(
            f"Regression targets have {targets.size(1)} channels, num_outputs={num_outputs}"
        )
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    dev = torch.device(device) if device is not None else train_grids.device
    n_train = train_grids.size(0)
    eff_batch = min(batch_size, n_train)
    out_size = (int(targets.size(-2)), int(targets.size(-1)))

    train_x = train_grids.detach().to(device=dev, dtype=torch.float32)
    train_y = targets.detach().to(dev)

    fork_devices = [dev] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(seed)
        probe = DenseLinearProbe(train_x.size(-1), num_outputs, norm=norm).to(dev)

    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    perm_gen = torch.Generator().manual_seed(seed)

    with disable_autocast(dev):
        probe.train()
        for _ in range(epochs):
            stepped = False
            perm = torch.randperm(n_train, generator=perm_gen)
            if dev.type != "cpu":
                perm = perm.to(dev)
            for start in range(0, n_train, eff_batch):
                idx = perm[start : start + eff_batch]
                outputs = probe(train_x[idx], out_size=out_size)  # (b, C, H, W)
                if task == "classification":
                    if not bool((train_y[idx] != ignore_index).any().item()):
                        continue
                    loss = F.cross_entropy(outputs, train_y[idx], ignore_index=ignore_index)
                else:
                    loss = F.mse_loss(outputs, train_y[idx])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                stepped = True
            if stepped:
                scheduler.step()
    probe.eval()
    return probe


@torch.no_grad()
def eval_dense_probe(
    probe: DenseLinearProbe,
    val_grids: torch.Tensor,
    val_targets: torch.Tensor,
    task: str = "classification",
    ignore_index: int = 255,
    batch_size: int = 64,
    device: torch.device | str | None = None,
) -> dict[str, float]:
    """Evaluate a `DenseLinearProbe` with standard dense metrics accumulated over all pixels."""
    targets = _check_dense_inputs(val_grids, val_targets, task, "val")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    orig_dev = next(probe.parameters()).device
    dev = torch.device(device) if device is not None else orig_dev
    n_val = val_grids.size(0)
    out_size = (int(targets.size(-2)), int(targets.size(-1)))
    c = probe.num_outputs

    moved = orig_dev != dev
    if moved:
        probe.to(dev)
    try:
        with eval_mode(probe), disable_autocast(dev):
            if task == "classification":
                # Accumulate on CPU in FP64 so MPS (which lacks float64) is supported cleanly.
                confusion = torch.zeros(c * c, dtype=torch.float64)
                loss_sum, n_valid = 0.0, 0
                for start in range(0, n_val, batch_size):
                    x = val_grids[start : start + batch_size].to(device=dev, dtype=torch.float32)
                    y = targets[start : start + batch_size].to(dev)
                    logits = probe(x, out_size=out_size)  # (b, C, H, W)
                    valid = y != ignore_index
                    true = y[valid]
                    if true.numel() == 0:
                        continue
                    if int(true.min().item()) < 0 or int(true.max().item()) >= c:
                        raise ValueError(f"Mask values must lie in [0, {c}) or equal ignore_index")
                    loss_sum += float(
                        F.cross_entropy(logits, y, ignore_index=ignore_index, reduction="sum").item()
                    )
                    n_valid += true.numel()
                    pred = logits.argmax(dim=1)[valid]
                    bins = (true * c + pred).to(device="cpu", dtype=torch.long)
                    confusion += torch.bincount(bins, minlength=c * c).to(torch.float64)
                if n_valid == 0:
                    raise ValueError("val_targets contain no pixels other than ignore_index")
                conf = confusion.reshape(c, c)  # rows: target class, columns: predicted class
                tp = conf.diagonal()
                union = conf.sum(dim=0) + conf.sum(dim=1) - tp
                present = union > 0
                return {
                    "pixel_acc": 100.0 * float(tp.sum().item()) / n_valid,
                    "miou": 100.0 * float((tp[present] / union[present]).mean().item()),
                    "val_loss": loss_sum / n_valid,
                }

            # Regression: per-channel float64 sums on CPU (exact and MPS-safe).
            sq_err = torch.zeros(c, dtype=torch.float64)
            y_sum = torch.zeros(c, dtype=torch.float64)
            y_sq_sum = torch.zeros(c, dtype=torch.float64)
            n_pix = 0
            for start in range(0, n_val, batch_size):
                x = val_grids[start : start + batch_size].to(device=dev, dtype=torch.float32)
                y = targets[start : start + batch_size].cpu().to(torch.float64)
                if y.size(1) != c:
                    raise ValueError(
                        f"Regression targets have {y.size(1)} channels, probe outputs {c}"
                    )
                pred = probe(x, out_size=out_size).cpu().to(torch.float64)  # (b, C, H, W)
                sq_err += (pred - y).pow(2).sum(dim=(0, 2, 3))
                y_sum += y.sum(dim=(0, 2, 3))
                y_sq_sum += y.pow(2).sum(dim=(0, 2, 3))
                n_pix += y.size(0) * y.size(2) * y.size(3)
            sst = (y_sq_sum - y_sum.pow(2) / n_pix).clamp_min(1e-12)
            mse = float(sq_err.sum().item()) / (n_pix * c)
            return {
                "r2": float((1.0 - sq_err / sst).mean().item()),
                "rmse": mse**0.5,
                "val_loss": mse,
            }
    finally:
        if moved:
            probe.to(orig_dev)
