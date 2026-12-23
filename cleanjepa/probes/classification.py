"""Classification probes on frozen representations: kNN, linear, and V-JEPA attentive probes."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from cleanjepa.accel import disable_autocast
from cleanjepa.utils import eval_mode


@torch.no_grad()
def knn_evaluate(
    train_feats: torch.Tensor,
    train_labels: torch.Tensor,
    val_feats: torch.Tensor,
    val_labels: torch.Tensor,
    k: int = 20,
    temperature: float = 0.07,
    chunk_size: int = 1024,
    device: torch.device | str | None = None,
) -> dict[str, float]:
    """Evaluate frozen features with cosine-similarity temperature-weighted kNN in FP32."""
    if train_feats.ndim != 2 or val_feats.ndim != 2:
        raise ValueError(
            f"Expected 2D (N, D) feature tensors, got train={tuple(train_feats.shape)} "
            f"and val={tuple(val_feats.shape)}"
        )
    if train_feats.size(1) != val_feats.size(1):
        raise ValueError(
            f"Feature dimension mismatch: train has D={train_feats.size(1)}, "
            f"val has D={val_feats.size(1)}"
        )
    if train_feats.size(0) == 0 or val_feats.size(0) == 0:
        raise ValueError("train_feats and val_feats must both be non-empty")
    if train_labels.ndim != 1 or train_labels.size(0) != train_feats.size(0):
        raise ValueError(
            f"train_labels must have shape ({train_feats.size(0)},), "
            f"got {tuple(train_labels.shape)}"
        )
    if val_labels.ndim != 1 or val_labels.size(0) != val_feats.size(0):
        raise ValueError(
            f"val_labels must have shape ({val_feats.size(0)},), got {tuple(val_labels.shape)}"
        )
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    dev = torch.device(device) if device is not None else train_feats.device
    with torch.no_grad(), disable_autocast(dev):
        train_x = F.normalize(train_feats.to(device=dev, dtype=torch.float32), dim=-1, eps=1e-12)
        train_y = train_labels.to(device=dev, dtype=torch.long)
        val_y_all = val_labels.to(device=dev, dtype=torch.long)

        if int(train_y.min().item()) < 0 or int(val_y_all.min().item()) < 0:
            raise ValueError("Labels must be non-negative integers")

        classes, train_y_idx = torch.unique(train_y, return_inverse=True)
        num_classes = int(classes.numel())
        k_eff = min(k, train_x.size(0))
        top5_k = min(5, num_classes)
        n_val = val_feats.size(0)

        top1_correct = 0
        top5_correct = 0

        for start in range(0, n_val, chunk_size):
            end = min(start + chunk_size, n_val)
            val_chunk = F.normalize(
                val_feats[start:end].to(device=dev, dtype=torch.float32), dim=-1, eps=1e-12
            )
            sim = val_chunk @ train_x.T  # (C, N_train)
            top_sim, top_idx = sim.topk(k_eff, dim=-1, largest=True, sorted=True)  # (C, k_eff)
            top_labels = train_y_idx[top_idx]  # (C, k_eff)

            # Subtracting the row max scales all class votes by a positive constant per query,
            # preserving exact class rankings while preventing exp() overflow at small temperatures.
            weights = ((top_sim - top_sim[:, :1]) / temperature).exp()
            votes = torch.zeros(val_chunk.size(0), num_classes, device=dev, dtype=torch.float32)
            votes.scatter_add_(1, top_labels, weights)

            chunk_y = val_y_all[start:end]
            top1_correct += int((classes[votes.argmax(dim=-1)] == chunk_y).sum().item())
            top5_vals, top5_idx = votes.topk(top5_k, dim=-1, largest=True, sorted=True)
            # Trailing zero-vote ties must not credit classes that received no neighbor votes.
            top5_hits = (classes[top5_idx] == chunk_y.unsqueeze(-1)) & (top5_vals > 0.0)
            top5_correct += int(top5_hits.any(dim=-1).sum().item())

    return {
        "top1": 100.0 * top1_correct / n_val,
        "top5": 100.0 * top5_correct / n_val,
    }


def linear_probe_evaluate(
    train_feats: torch.Tensor,
    train_labels: torch.Tensor,
    val_feats: torch.Tensor,
    val_labels: torch.Tensor,
    num_classes: int,
    epochs: int = 50,
    lr: float = 0.1,
    weight_decay: float = 0.0,
    batch_size: int = 256,
    seed: int = 0,
    device: torch.device | str | None = None,
) -> dict[str, float]:
    """Train and evaluate a standardized frozen linear probe (`BatchNorm1d(affine=False) + Linear`)."""
    if train_feats.ndim != 2 or val_feats.ndim != 2:
        raise ValueError(
            f"Expected 2D (N, D) feature tensors, got train={tuple(train_feats.shape)} "
            f"and val={tuple(val_feats.shape)}"
        )
    if train_feats.size(1) != val_feats.size(1):
        raise ValueError(
            f"Feature dimension mismatch: train has D={train_feats.size(1)}, "
            f"val has D={val_feats.size(1)}"
        )
    if train_feats.size(0) < 2:
        raise ValueError(
            "linear_probe_evaluate requires at least 2 training samples, "
            f"got {train_feats.size(0)}"
        )
    if val_feats.size(0) == 0:
        raise ValueError("val_feats must be non-empty")
    if train_labels.ndim != 1 or train_labels.size(0) != train_feats.size(0):
        raise ValueError(
            f"train_labels must have shape ({train_feats.size(0)},), "
            f"got {tuple(train_labels.shape)}"
        )
    if val_labels.ndim != 1 or val_labels.size(0) != val_feats.size(0):
        raise ValueError(
            f"val_labels must have shape ({val_feats.size(0)},), got {tuple(val_labels.shape)}"
        )
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if batch_size < 2:
        raise ValueError(f"batch_size must be >= 2 for BatchNorm1d, got {batch_size}")

    dev = torch.device(device) if device is not None else train_feats.device
    dim = train_feats.size(1)
    n_train = train_feats.size(0)
    n_val = val_feats.size(0)
    eff_batch = min(batch_size, n_train)

    train_x = train_feats.detach().to(device=dev, dtype=torch.float32)
    train_y = train_labels.detach().to(device=dev, dtype=torch.long)
    val_x = val_feats.detach().to(device=dev, dtype=torch.float32)
    val_y = val_labels.detach().to(device=dev, dtype=torch.long)

    fork_devices = [dev] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(seed)
        head = nn.Sequential(
            nn.BatchNorm1d(dim, affine=False),
            nn.Linear(dim, num_classes),
        ).to(dev)

    optimizer = torch.optim.SGD(head.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    perm_gen = torch.Generator().manual_seed(seed)

    with disable_autocast(dev):
        head.train()
        for _ in range(epochs):
            perm = torch.randperm(n_train, generator=perm_gen)
            if dev.type != "cpu":
                perm = perm.to(dev)
            for start in range(0, n_train, eff_batch):
                end = min(start + eff_batch, n_train)
                # BatchNorm1d in train mode requires >= 2 samples per step.
                if end - start < 2:
                    continue
                idx = perm[start:end]
                logits = head(train_x[idx])
                loss = F.cross_entropy(logits, train_y[idx])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            scheduler.step()

        top5_k = min(5, num_classes)
        top1_correct = 0
        top5_correct = 0
        val_loss_sum = 0.0
        eval_chunk = max(batch_size, 1024)

        with eval_mode(head), torch.no_grad():
            for start in range(0, n_val, eval_chunk):
                end = min(start + eval_chunk, n_val)
                logits = head(val_x[start:end])
                chunk_y = val_y[start:end]
                val_loss_sum += float(F.cross_entropy(logits, chunk_y, reduction="sum").item())
                top1_correct += int((logits.argmax(dim=-1) == chunk_y).sum().item())
                top5_preds = logits.topk(top5_k, dim=-1, largest=True, sorted=True).indices
                top5_correct += int((top5_preds == chunk_y.unsqueeze(-1)).any(dim=-1).sum().item())

    return {
        "top1": 100.0 * top1_correct / n_val,
        "top5": 100.0 * top5_correct / n_val,
        "val_loss": val_loss_sum / n_val,
    }


class _CrossAttentionBlock(nn.Module):
    """Pre-norm cross-attention block where a learned query attends over frozen tokens."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )
        self.num_heads = num_heads
        self.dim_head = embed_dim // num_heads
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.kv_proj = nn.Linear(embed_dim, embed_dim * 2)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.drop = dropout

        hidden = int(embed_dim * mlp_ratio)
        self.norm_mlp = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, query: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Cross-attend `query` `(B, Q, D)` over `tokens` `(B, N, D)` -> `(B, Q, D)`."""
        B, Q, D = query.shape
        N = tokens.size(1)
        q = (
            self.q_proj(self.norm_q(query))
            .reshape(B, Q, self.num_heads, self.dim_head)
            .transpose(1, 2)
        )  # (B, H, Q, Dh)
        kv = (
            self.kv_proj(self.norm_kv(tokens))
            .reshape(B, N, 2, self.num_heads, self.dim_head)
            .permute(2, 0, 3, 1, 4)
        )  # (2, B, H, N, Dh)
        k, v = kv.unbind(0)
        drop = self.drop if self.training else 0.0
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=drop)  # (B, H, Q, Dh)
        attn = attn.transpose(1, 2).reshape(B, Q, D)
        query = query + self.proj(attn)
        query = query + self.mlp(self.norm_mlp(query))
        return query


class AttentiveProbe(nn.Module):
    """V-JEPA cross-attention readout probe over frozen patch/tubelet token sequences."""

    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        num_heads: int = 6,
        depth: int = 1,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if embed_dim < 1:
            raise ValueError(f"embed_dim must be >= 1, got {embed_dim}")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")
        if num_heads < 1 or embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
            )
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")

        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.num_heads = num_heads
        self.depth = depth

        self.query_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.blocks = nn.ModuleList(
            [
                _CrossAttentionBlock(embed_dim, num_heads, mlp_ratio=mlp_ratio, dropout=dropout)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        nn.init.trunc_normal_(self.query_token, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Read out class logits from frozen token sequences `(B, N, D)` -> `(B, num_classes)`."""
        if tokens.ndim != 3 or tokens.size(-1) != self.embed_dim:
            raise ValueError(
                f"Expected tokens of shape (B, N, {self.embed_dim}), got {tuple(tokens.shape)}"
            )
        query = self.query_token.expand(tokens.size(0), -1, -1)  # (B, 1, D)
        for blk in self.blocks:
            query = blk(query, tokens)
        pooled = self.norm(query).squeeze(1)  # (B, D)
        return self.head(pooled)


def attentive_probe_evaluate(
    train_tokens: torch.Tensor,
    train_labels: torch.Tensor,
    val_tokens: torch.Tensor,
    val_labels: torch.Tensor,
    num_classes: int,
    num_heads: int = 6,
    depth: int = 1,
    mlp_ratio: float = 4.0,
    dropout: float = 0.0,
    epochs: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    batch_size: int = 128,
    seed: int = 0,
    device: torch.device | str | None = None,
) -> dict[str, float]:
    """Train and evaluate a V-JEPA `AttentiveProbe` on frozen token sequences `(N, M, D)`."""
    if train_tokens.ndim != 3 or val_tokens.ndim != 3:
        raise ValueError(
            f"Expected 3D (N, M, D) token tensors, got train={tuple(train_tokens.shape)} "
            f"and val={tuple(val_tokens.shape)}"
        )
    if train_tokens.size(2) != val_tokens.size(2):
        raise ValueError(
            f"Token embedding dimension mismatch: train has D={train_tokens.size(2)}, "
            f"val has D={val_tokens.size(2)}"
        )
    if train_tokens.size(0) == 0 or val_tokens.size(0) == 0:
        raise ValueError("train_tokens and val_tokens must both be non-empty")
    if train_tokens.size(1) == 0 or val_tokens.size(1) == 0:
        raise ValueError("Token sequence length M must be >= 1")
    if train_labels.ndim != 1 or train_labels.size(0) != train_tokens.size(0):
        raise ValueError(
            f"train_labels must have shape ({train_tokens.size(0)},), "
            f"got {tuple(train_labels.shape)}"
        )
    if val_labels.ndim != 1 or val_labels.size(0) != val_tokens.size(0):
        raise ValueError(
            f"val_labels must have shape ({val_tokens.size(0)},), got {tuple(val_labels.shape)}"
        )
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    dev = torch.device(device) if device is not None else train_tokens.device
    dim = train_tokens.size(2)
    n_train = train_tokens.size(0)
    n_val = val_tokens.size(0)
    eff_batch = min(batch_size, n_train)

    train_x = train_tokens.detach().to(device=dev, dtype=torch.float32)
    train_y = train_labels.detach().to(device=dev, dtype=torch.long)
    val_x = val_tokens.detach().to(device=dev, dtype=torch.float32)
    val_y = val_labels.detach().to(device=dev, dtype=torch.long)

    fork_devices = [dev] if dev.type == "cuda" else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(seed)
        probe = AttentiveProbe(
            embed_dim=dim,
            num_classes=num_classes,
            num_heads=num_heads,
            depth=depth,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        ).to(dev)

    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    perm_gen = torch.Generator().manual_seed(seed)

    with disable_autocast(dev):
        probe.train()
        for _ in range(epochs):
            perm = torch.randperm(n_train, generator=perm_gen)
            if dev.type != "cpu":
                perm = perm.to(dev)
            for start in range(0, n_train, eff_batch):
                end = min(start + eff_batch, n_train)
                idx = perm[start:end]
                logits = probe(train_x[idx])
                loss = F.cross_entropy(logits, train_y[idx])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            scheduler.step()

        top5_k = min(5, num_classes)
        top1_correct = 0
        top5_correct = 0
        val_loss_sum = 0.0
        eval_chunk = max(batch_size, 256)

        with eval_mode(probe), torch.no_grad():
            for start in range(0, n_val, eval_chunk):
                end = min(start + eval_chunk, n_val)
                logits = probe(val_x[start:end])
                chunk_y = val_y[start:end]
                val_loss_sum += float(F.cross_entropy(logits, chunk_y, reduction="sum").item())
                top1_correct += int((logits.argmax(dim=-1) == chunk_y).sum().item())
                top5_preds = logits.topk(top5_k, dim=-1, largest=True, sorted=True).indices
                top5_correct += int((top5_preds == chunk_y.unsqueeze(-1)).any(dim=-1).sum().item())

    return {
        "top1": 100.0 * top1_correct / n_val,
        "top5": 100.0 * top5_correct / n_val,
        "val_loss": val_loss_sum / n_val,
    }
