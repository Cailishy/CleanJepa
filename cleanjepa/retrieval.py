"""Multimodal retrieval and zero-shot classification evaluation in pure PyTorch (`torch` only).

Implements standard vision-language latent evaluation metrics for `MultimodalJEPA` / VL-JEPA:
  - `extract_multimodal_features`: extracts frozen FP32 vision embeddings (optionally mapped through
    the cross-modal predictor into the shared text-latent space), text embeddings, and labels under
    `eval_mode` + `torch.no_grad()`.
  - `retrieval_evaluate`: bidirectional cosine-similarity retrieval (`i2t_r{k}`, `t2i_r{k}`,
    `i2t_medr`, `t2i_medr`) in FP32 with chunked similarity computation and exact tie-safe ranking.
  - `zeroshot_evaluate`: zero-shot top-1 / top-5 classification accuracy against class text
    prototype embeddings in FP32 with tie-safe ranking.
"""

from __future__ import annotations

import inspect
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from cleanjepa.accel import disable_autocast, gpu_normalize_pixels
from cleanjepa.training import autocast_context
from cleanjepa.utils import eval_mode

_VISION_KEYS = ("pixels", "image", "images", "pixel_values", "video", "videos", "clip", "clips")
_TEXT_KEYS = ("input_ids", "text_ids", "tokens")
_MASK_KEYS = ("attention_mask", "text_mask", "mask")
_LABEL_KEYS = ("label", "labels", "target", "targets")


def _unpack_multimodal_batch(
    batch: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Extract `(vision, input_ids, attention_mask, labels)` from a tuple/list or mapping batch."""
    if isinstance(batch, Mapping):
        vision = next((batch[k] for k in _VISION_KEYS if k in batch), None)
        input_ids = next((batch[k] for k in _TEXT_KEYS if k in batch), None)
        attention_mask = next((batch[k] for k in _MASK_KEYS if k in batch), None)
        labels = next((batch[k] for k in _LABEL_KEYS if k in batch), None)
        if vision is None or input_ids is None:
            raise KeyError(
                f"Mapping batch must contain a vision key in {_VISION_KEYS} and text key in "
                f"{_TEXT_KEYS}; got keys {sorted(batch)}"
            )
    elif isinstance(batch, (tuple, list)) and len(batch) >= 3:
        vision, input_ids, attention_mask = batch[0], batch[1], batch[2]
        labels = batch[3] if len(batch) >= 4 else None
    elif isinstance(batch, (tuple, list)) and len(batch) == 2:
        vision, input_ids = batch[0], batch[1]
        attention_mask = None
        labels = None
    else:
        raise TypeError(
            "Expected multimodal batch to be a (image, input_ids, attention_mask[, label]) "
            f"tuple/list or mapping, got {type(batch).__name__}"
        )

    if not isinstance(vision, torch.Tensor):
        vision = torch.as_tensor(vision)
    if not isinstance(input_ids, torch.Tensor):
        input_ids = torch.as_tensor(input_ids, dtype=torch.long)
    if attention_mask is not None and not isinstance(attention_mask, torch.Tensor):
        attention_mask = torch.as_tensor(attention_mask, dtype=torch.long)
    if labels is None:
        labels = torch.full((vision.size(0),), -1, dtype=torch.long)
    elif not isinstance(labels, torch.Tensor):
        labels = torch.as_tensor(labels, dtype=torch.long)
    return vision, input_ids, attention_mask, labels


def _vision_img_size(model: nn.Module) -> int | None:
    """Infer spatial input size `img_size` from `model.vision_encoder` or `model`."""
    vis_enc = getattr(model, "vision_encoder", model)
    img_size = getattr(vis_enc, "img_size", None)
    if isinstance(img_size, int):
        return img_size
    h_grid = getattr(vis_enc, "h_grid", None)
    tubelet = getattr(vis_enc, "tubelet_embed", None)
    if isinstance(h_grid, int) and isinstance(tubelet, nn.Conv3d):
        return h_grid * int(tubelet.stride[1])
    return None


def _prepare_vision_inputs(
    inputs: torch.Tensor,
    model: nn.Module,
    device: torch.device,
    img_size: int | None,
) -> torch.Tensor:
    """Move 4D image or 5D video batches to `device`, normalizing uint8 and adapting layout."""
    vis_enc = getattr(model, "vision_encoder", model)
    is_video_encoder = isinstance(getattr(vis_enc, "tubelet_embed", None), nn.Conv3d)

    if inputs.ndim == 4 and inputs.dtype == torch.uint8:
        if inputs.shape[-1] in (1, 3) and inputs.shape[1] not in (1, 3):
            inputs = inputs.permute(0, 3, 1, 2)
        return gpu_normalize_pixels(inputs.to(device), img_size=img_size)

    if inputs.ndim == 5:
        if inputs.dtype == torch.uint8:
            if inputs.shape[-1] in (1, 3) and inputs.shape[2] not in (1, 3):
                inputs = inputs.permute(0, 1, 4, 2, 3)
            x = gpu_normalize_pixels(inputs.to(device), img_size=img_size)  # (B, T, C, H, W)
            if is_video_encoder:
                x = x.permute(0, 2, 1, 3, 4)  # (B, C, T, H, W)
            return x
        x = inputs.to(device)
        if is_video_encoder:
            in_chans = int(vis_enc.tubelet_embed.in_channels)
            if x.shape[1] != in_chans and x.shape[2] == in_chans:
                x = x.permute(0, 2, 1, 3, 4)
        return x

    return inputs.to(device)


def _pool_sequence(
    tensor: torch.Tensor, attention_mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Pool `(B, L, D)` -> `(B, D)` with optional boolean/binary mask, or pass `(B, D)` through."""
    if tensor.ndim == 2:
        return tensor
    if tensor.ndim != 3:
        raise ValueError(f"Expected 2D (B, D) or 3D (B, N, D) features, got {tuple(tensor.shape)}")
    if attention_mask is None:
        return tensor.mean(dim=1)
    weights = attention_mask.to(device=tensor.device, dtype=tensor.dtype).unsqueeze(-1)  # (B, L, 1)
    denom = weights.sum(dim=1).clamp_min(1.0)
    return (tensor * weights).sum(dim=1) / denom


def _encode_vision_latent(
    model: nn.Module, vision: torch.Tensor, use_predictor: bool
) -> torch.Tensor:
    """Compute `(B, D)` shared-space vision embedding from `model`."""
    if use_predictor and hasattr(model, "predict_text_from_vision"):
        if hasattr(model, "encode_vision_tokens"):
            vis_tokens = model.encode_vision_tokens(vision)
        else:
            vis_tokens = model.encode_vision(vision)
        vis_out = model.predict_text_from_vision(vis_tokens)
    else:
        vis_out = model.encode_vision(vision) if hasattr(model, "encode_vision") else model(vision)
    return _pool_sequence(vis_out)


def _encode_text_latent(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Compute `(B, D)` shared-space text embedding from `model`."""
    fn = model.encode_text if hasattr(model, "encode_text") else model
    params = inspect.signature(fn).parameters
    if "attention_mask" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    ):
        txt_out = fn(input_ids, attention_mask=attention_mask)
    elif len(params) >= 2 and attention_mask is not None:
        txt_out = fn(input_ids, attention_mask)
    else:
        txt_out = fn(input_ids)
    return _pool_sequence(txt_out, attention_mask if txt_out.ndim == 3 else None)


@torch.no_grad()
def encode_text_features(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    device: torch.device | str = "cpu",
    amp: str = "none",
) -> torch.Tensor:
    """Encode tokenized text `(B, L)` into frozen FP32 features `(B, D)` on CPU.

    Useful for encoding zero-shot class prompt prototypes in the same space as
    `extract_multimodal_features`.

    Args:
        model: Multimodal model exposing `encode_text` (or callable text encoder).
        input_ids: `(B, L)` integer token IDs.
        attention_mask: Optional `(B, L)` binary/boolean mask (`1`/`True` = valid token).
        device: Target compute device for the forward pass.
        amp: Autocast precision: `"none"`, `"bf16"`, or `"fp16"`.

    Returns:
        `(B, D)` float32 tensor on CPU.
    """
    dev = torch.device(device)
    autocast_context(dev, amp)
    ids_in = input_ids.to(device=dev, dtype=torch.long)
    mask_in = attention_mask.to(device=dev) if attention_mask is not None else None
    with eval_mode(model), torch.no_grad(), autocast_context(dev, amp):
        feats = _encode_text_latent(model, ids_in, mask_in)
    return feats.detach().float().cpu()


@torch.no_grad()
def extract_multimodal_features(
    model: nn.Module,
    dataloader: Iterable[Any],
    device: torch.device | str = "cpu",
    amp: str = "none",
    use_predictor: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract frozen FP32 `(vis_feats, txt_feats, labels)` from a multimodal dataloader.

    Runs `model` under `eval_mode` and `torch.no_grad()`. When `use_predictor=True` and `model`
    exposes `predict_text_from_vision`, vision token features are projected through the cross-modal
    predictor into the shared text-latent space so cosine retrieval matches VL-JEPA / MultimodalJEPA
    training. Raw `uint8` 4D image or 5D video inputs are ImageNet-normalized automatically.

    Args:
        model: Multimodal JEPA model exposing `encode_vision` and `encode_text` (and optionally
            `predict_text_from_vision`).
        dataloader: Iterable yielding `(vision, input_ids, attention_mask[, label])` tuples or
            mappings.
        device: Target compute device for forward passes.
        amp: Autocast precision: `"none"`, `"bf16"`, or `"fp16"`.
        use_predictor: If True and `model.predict_text_from_vision` exists, map encoded vision
            tokens through it into the shared retrieval space.

    Returns:
        Tuple `(vis_feats, txt_feats, labels)` on CPU:
            - `vis_feats`: `(N, D)` float32 tensor.
            - `txt_feats`: `(N, D)` float32 tensor.
            - `labels`: `(N,)` int64 tensor (`-1` when the dataloader omits labels).
    """
    dev = torch.device(device)
    autocast_context(dev, amp)
    img_size = _vision_img_size(model)
    vis_chunks: list[torch.Tensor] = []
    txt_chunks: list[torch.Tensor] = []
    label_chunks: list[torch.Tensor] = []

    with eval_mode(model), torch.no_grad():
        for batch in dataloader:
            vision, input_ids, attention_mask, labels = _unpack_multimodal_batch(batch)
            vis_in = _prepare_vision_inputs(vision, model, dev, img_size)
            ids_in = input_ids.to(device=dev, dtype=torch.long)
            mask_in = attention_mask.to(device=dev) if attention_mask is not None else None

            with autocast_context(dev, amp):
                v_feat = _encode_vision_latent(model, vis_in, use_predictor=use_predictor)
                t_feat = _encode_text_latent(model, ids_in, mask_in)

            vis_chunks.append(v_feat.detach().float().cpu())
            txt_chunks.append(t_feat.detach().float().cpu())
            label_chunks.append(labels.detach().long().reshape(-1).cpu())

    if not vis_chunks:
        raise ValueError("dataloader yielded no batches")

    return (
        torch.cat(vis_chunks, dim=0),
        torch.cat(txt_chunks, dim=0),
        torch.cat(label_chunks, dim=0),
    )


def _normalize_features(features: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Normalize a feature matrix for cosine ranking in FP32."""
    features = features.to(device=device, dtype=torch.float32)
    # A NaN target makes every comparison false, giving rank zero and a false top-k hit.
    if not torch.isfinite(features).all():
        raise ValueError("Retrieval features must be finite")
    return F.normalize(features, dim=-1, eps=1e-12)


def _compute_paired_ranks(
    queries: torch.Tensor,
    gallery: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """Return exact 1-based tie-safe ranks `(N,)` for paired `(queries[i], gallery[i])`.

    Uses pessimistic tie-breaking: `rank[i] = count_j(sim[i, j] >= sim[i, i])`, so exact ties
    (e.g. collapsed constant embeddings) never falsely count as top-k hits and rankings are
    invariant to sample ordering.
    """
    n = queries.size(0)
    dev = queries.device
    ranks = torch.empty(n, device=dev, dtype=torch.long)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sim = queries[start:end] @ gallery.T  # (C, N)
        rows = torch.arange(end - start, device=dev)
        cols = torch.arange(start, end, device=dev)
        pos = sim[rows, cols].unsqueeze(1)  # (C, 1) exact diagonal entry from GEMM
        ranks[start:end] = (sim >= pos).sum(dim=-1)
    return ranks


@torch.no_grad()
def retrieval_evaluate(
    vis_feats: torch.Tensor,
    txt_feats: torch.Tensor,
    ks: Sequence[int] = (1, 5, 10),
    chunk_size: int = 1024,
    device: torch.device | str | None = None,
) -> dict[str, float]:
    """Compute bidirectional image-to-text and text-to-image cosine retrieval metrics in FP32.

    Assumes `vis_feats[i]` and `txt_feats[i]` form the `i`-th ground-truth matched pair. All
    cosine similarities and tie-safe 1-based rankings run in FP32 with autocast disabled.

    Args:
        vis_feats: `(N, D)` visual embeddings.
        txt_feats: `(N, D)` paired text embeddings.
        ks: Recall cutoffs `k` to report (default `(1, 5, 10)`).
        chunk_size: Query chunk size for bounded memory on large retrieval sets.
        device: Optional device for similarity matmuls (defaults to `vis_feats.device`).

    Returns:
        Dictionary with `i2t_r{k}`, `t2i_r{k}` (in percent `[0.0, 100.0]`), and 1-based median
        ranks `i2t_medr` and `t2i_medr` in `[1.0, N]`.
    """
    if vis_feats.ndim != 2 or txt_feats.ndim != 2:
        raise ValueError(
            f"Expected 2D (N, D) feature tensors, got vis={tuple(vis_feats.shape)} "
            f"and txt={tuple(txt_feats.shape)}"
        )
    if vis_feats.shape != txt_feats.shape:
        raise ValueError(
            f"vis_feats and txt_feats must have identical shape, got {tuple(vis_feats.shape)} "
            f"and {tuple(txt_feats.shape)}"
        )
    if vis_feats.size(0) == 0:
        raise ValueError("vis_feats and txt_feats must be non-empty")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    ks_list = [int(k) for k in ks]
    if not ks_list or any(k < 1 for k in ks_list):
        raise ValueError(f"ks must contain positive integers, got {ks}")

    dev = torch.device(device) if device is not None else vis_feats.device
    with torch.no_grad(), disable_autocast(dev):
        v = _normalize_features(vis_feats, dev)
        t = _normalize_features(txt_feats, dev)

        ranks_i2t = _compute_paired_ranks(v, t, chunk_size)
        ranks_t2i = _compute_paired_ranks(t, v, chunk_size)

        metrics: dict[str, float] = {}
        for k in ks_list:
            metrics[f"i2t_r{k}"] = float(100.0 * (ranks_i2t <= k).float().mean().item())
            metrics[f"t2i_r{k}"] = float(100.0 * (ranks_t2i <= k).float().mean().item())
        metrics["i2t_medr"] = float(ranks_i2t.float().quantile(0.5).item())
        metrics["t2i_medr"] = float(ranks_t2i.float().quantile(0.5).item())
    return metrics


@torch.no_grad()
def zeroshot_evaluate(
    vis_feats: torch.Tensor,
    labels: torch.Tensor,
    class_text_feats: torch.Tensor,
    chunk_size: int = 1024,
    device: torch.device | str | None = None,
) -> dict[str, float]:
    """Compute zero-shot top-1 and top-5 accuracy against class text prototypes in FP32.

    Scores each visual embedding by cosine similarity to the `C` class text prototype embeddings
    using exact tie-safe 1-based ranking (`rank = count_c(sim[i, c] >= sim[i, y_i])`).

    Args:
        vis_feats: `(N, D)` visual embeddings.
        labels: `(N,)` integer class labels in `[0, C)`.
        class_text_feats: `(C, D)` text prototype embeddings (one row per class).
        chunk_size: Query chunk size for similarity matmuls.
        device: Optional compute device (defaults to `vis_feats.device`).

    Returns:
        Dictionary with `"zeroshot_top1"` and `"zeroshot_top5"` accuracy (`[0.0, 100.0]`).
    """
    if vis_feats.ndim != 2 or class_text_feats.ndim != 2:
        raise ValueError(
            f"Expected 2D tensors, got vis_feats={tuple(vis_feats.shape)} "
            f"and class_text_feats={tuple(class_text_feats.shape)}"
        )
    if vis_feats.size(1) != class_text_feats.size(1):
        raise ValueError(
            f"Feature dimension mismatch: vis_feats has D={vis_feats.size(1)}, "
            f"class_text_feats has D={class_text_feats.size(1)}"
        )
    if vis_feats.size(0) == 0 or class_text_feats.size(0) == 0:
        raise ValueError("vis_feats and class_text_feats must both be non-empty")
    if labels.ndim != 1 or labels.size(0) != vis_feats.size(0):
        raise ValueError(
            f"labels must have shape ({vis_feats.size(0)},), got {tuple(labels.shape)}"
        )
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    dev = torch.device(device) if device is not None else vis_feats.device
    num_classes = class_text_feats.size(0)
    top5_k = min(5, num_classes)
    n_samples = vis_feats.size(0)

    with torch.no_grad(), disable_autocast(dev):
        y = labels.to(device=dev, dtype=torch.long)
        if int(y.min().item()) < 0 or int(y.max().item()) >= num_classes:
            raise ValueError(
                f"labels must lie in [0, {num_classes - 1}], got range "
                f"[{int(y.min().item())}, {int(y.max().item())}]"
            )
        protos = _normalize_features(class_text_feats, dev)

        top1_correct = 0
        top5_correct = 0
        for start in range(0, n_samples, chunk_size):
            end = min(start + chunk_size, n_samples)
            v_chunk = _normalize_features(vis_feats[start:end], dev)
            sim = v_chunk @ protos.T  # (chunk, C)
            chunk_y = y[start:end]
            pos = sim.gather(1, chunk_y.unsqueeze(1))  # (chunk, 1)
            ranks = (sim >= pos).sum(dim=-1)  # (chunk,) exact tie-safe 1-based rank
            top1_correct += int((ranks == 1).sum().item())
            top5_correct += int((ranks <= top5_k).sum().item())

    return {
        "zeroshot_top1": 100.0 * top1_correct / n_samples,
        "zeroshot_top5": 100.0 * top5_correct / n_samples,
    }
