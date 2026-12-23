"""Official Meta JEPA checkpoint registry, key converters, and loaders.

Implements 1-to-1 key conversion from:
- ``facebookresearch/ijepa`` into CleanJepa's `ViTEncoder` (`use_cls_token=False`).
- ``facebookresearch/jepa`` (V-JEPA) and ``facebookresearch/vjepa2`` (V-JEPA 2) into
  `VideoViTEncoder` (3D tubelets) or `ViTEncoder` (2D patches).
- ``facebookresearch/vjepa2`` action-conditioned predictor (`VisionTransformerPredictorAC`,
  V-JEPA 2-AC) into `ACPredictor` with `rope_layout="block"`.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import torch
from torch import nn

from cleanjepa.models import ACPredictor, VideoViTEncoder, ViTEncoder

# Canonical head counts for official Meta I-JEPA / V-JEPA ViT architectures (ViT-Tiny .. ViT-g).
_STANDARD_VIT_HEADS: dict[int, int] = {
    192: 3,
    384: 6,
    768: 12,
    1024: 16,
    1280: 16,
    1408: 16,
    1664: 16,
}

# Verified official Meta pretrained checkpoints loadable via `from_pretrained(alias)`.
PRETRAINED_MODELS: dict[str, dict[str, Any]] = {
    # Official Meta I-JEPA (facebookresearch/ijepa)
    "ijepa-vith14-in1k": {
        "loader": "ijepa",
        "url": "https://dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.14-300e.pth.tar",
        "heads": 16,
        "img_size": 224,
        "norm_eps": 1e-6,
        "pos_embed_type": "sincos",
    },
    "ijepa-vith16-448-in1k": {
        "loader": "ijepa",
        "url": "https://dl.fbaipublicfiles.com/ijepa/IN1K-vit.h.16-448px-300e.pth.tar",
        "heads": 16,
        "img_size": 448,
        "norm_eps": 1e-6,
        "pos_embed_type": "sincos",
    },
    "ijepa-vith14-in22k": {
        "loader": "ijepa",
        "url": "https://dl.fbaipublicfiles.com/ijepa/IN22K-vit.h.14-900e.pth.tar",
        "heads": 16,
        "img_size": 224,
        "norm_eps": 1e-6,
        "pos_embed_type": "sincos",
    },
    "ijepa-vitg16-in22k": {
        "loader": "ijepa",
        "url": "https://dl.fbaipublicfiles.com/ijepa/IN22K-vit.g.16-600e.pth.tar",
        "heads": 16,
        "img_size": 224,
        "norm_eps": 1e-6,
        "pos_embed_type": "sincos",
    },
    # Official Meta V-JEPA 1 (facebookresearch/jepa)
    "vjepa-vitl16": {
        "loader": "vjepa",
        "url": "https://dl.fbaipublicfiles.com/jepa/vitl16/vitl16.pth.tar",
        "heads": 16,
        "num_frames": 16,
        "img_size": 224,
        "norm_eps": 1e-6,
        "pos_embed_type": "sincos",
        "uniform_power": True,
    },
    "vjepa-vith16": {
        "loader": "vjepa",
        "url": "https://dl.fbaipublicfiles.com/jepa/vith16/vith16.pth.tar",
        "heads": 16,
        "num_frames": 16,
        "img_size": 224,
        "norm_eps": 1e-6,
        "pos_embed_type": "sincos",
        "uniform_power": True,
    },
    "vjepa-vith16-384": {
        "loader": "vjepa",
        "url": "https://dl.fbaipublicfiles.com/jepa/vith16-384/vith16-384.pth.tar",
        "heads": 16,
        "num_frames": 16,
        "img_size": 384,
        "norm_eps": 1e-6,
        "pos_embed_type": "sincos",
        "uniform_power": True,
    },
    # Official Meta V-JEPA 2 (facebookresearch/vjepa2)
    "vjepa2-vitl16": {
        "loader": "vjepa",
        "url": "https://dl.fbaipublicfiles.com/vjepa2/vitl.pt",
        "heads": 16,
        "num_frames": 64,
        "img_size": 256,
        "norm_eps": 1e-6,
        "pos_embed_type": "rope",
    },
    "vjepa2-vith16": {
        "loader": "vjepa",
        "url": "https://dl.fbaipublicfiles.com/vjepa2/vith.pt",
        "heads": 16,
        "num_frames": 64,
        "img_size": 256,
        "norm_eps": 1e-6,
        "pos_embed_type": "rope",
    },
    "vjepa2-vitg16": {
        "loader": "vjepa",
        "url": "https://dl.fbaipublicfiles.com/vjepa2/vitg.pt",
        "heads": 22,
        "num_frames": 64,
        "img_size": 256,
        "norm_eps": 1e-6,
        "pos_embed_type": "rope",
    },
    "vjepa2-vitg16-384": {
        "loader": "vjepa",
        "url": "https://dl.fbaipublicfiles.com/vjepa2/vitg-384.pt",
        "heads": 22,
        "num_frames": 64,
        "img_size": 384,
        "norm_eps": 1e-6,
        "pos_embed_type": "rope",
    },
    # Official Meta V-JEPA 2-AC predictor (facebookresearch/vjepa2)
    "vjepa2-ac-vitg": {
        "loader": "vjepa2_ac",
        "url": "https://dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt",
        "grid_size": (16, 16),
        "heads": 16,
        "rope_layout": "block",
    },
}

_IJEPA_TOP_KEY_MAP: dict[str, str] = {
    "patch_embed.proj.weight": "patch_embed.weight",
    "patch_embed.proj.bias": "patch_embed.bias",
    "pos_embed": "pos_embed",
    "norm.weight": "norm.weight",
    "norm.bias": "norm.bias",
}

_VIT_BLOCK_KEY_MAP: dict[str, str] = {
    "norm1.weight": "norm1.weight",
    "norm1.bias": "norm1.bias",
    "attn.qkv.weight": "qkv.weight",
    "attn.qkv.bias": "qkv.bias",
    "attn.proj.weight": "proj.weight",
    "attn.proj.bias": "proj.bias",
    "norm2.weight": "norm2.weight",
    "norm2.bias": "norm2.bias",
    "mlp.fc1.weight": "mlp.0.weight",
    "mlp.fc1.bias": "mlp.0.bias",
    "mlp.fc2.weight": "mlp.3.weight",
    "mlp.fc2.bias": "mlp.3.bias",
}

_BLOCK_KEY_RE = re.compile(r"^blocks\.(\d+)\.(.+)$")

_VJEPA2_AC_TOP_KEY_MAP: dict[str, str] = {
    "predictor_embed.weight": "predictor_embed.weight",
    "predictor_embed.bias": "predictor_embed.bias",
    "action_encoder.weight": "action_encoder.weight",
    "action_encoder.bias": "action_encoder.bias",
    "state_encoder.weight": "state_encoder.weight",
    "state_encoder.bias": "state_encoder.bias",
    "predictor_norm.weight": "norm.weight",
    "predictor_norm.bias": "norm.bias",
    "predictor_proj.weight": "proj.weight",
    "predictor_proj.bias": "proj.bias",
}

# Official VisionTransformerPredictorAC always allocates `extrinsics_encoder`, even when
# `use_extrinsics=False` (the released `vjepa2-ac-vitg.pt` configuration).
_VJEPA2_AC_IGNORED_KEYS: frozenset[str] = frozenset(
    {"extrinsics_encoder.weight", "extrinsics_encoder.bias"}
)

_VJEPA2_AC_BLOCK_KEY_MAP: dict[str, str] = {
    "norm1.weight": "norm1.weight",
    "norm1.bias": "norm1.bias",
    "attn.qkv.weight": "qkv.weight",
    "attn.qkv.bias": "qkv.bias",
    "attn.proj.weight": "proj.weight",
    "attn.proj.bias": "proj.bias",
    "norm2.weight": "norm2.weight",
    "norm2.bias": "norm2.bias",
    "mlp.fc1.weight": "fc1.weight",
    "mlp.fc1.bias": "fc1.bias",
    "mlp.fc2.weight": "fc2.weight",
    "mlp.fc2.bias": "fc2.bias",
}

_VJEPA2_AC_BLOCK_KEY_RE = re.compile(r"^predictor_blocks\.(\d+)\.(.+)$")


def list_pretrained_models() -> list[str]:
    """Return the sorted names of all built-in official pretrained model aliases."""
    return sorted(PRETRAINED_MODELS)


def _strip_wrapper_prefixes(
    key: str, *, strip_backbone: bool = False, strip_predictor: bool = False
) -> str:
    """Remove DDP (`module.`), `torch.compile` (`_orig_mod.`), and optional module prefixes."""
    cleaned = key.replace("._orig_mod.", ".")
    prefix_list = ["module.", "_orig_mod."]
    if strip_backbone:
        prefix_list.append("backbone.")
    if strip_predictor:
        prefix_list.append("predictor.")
    prefixes = tuple(prefix_list)
    changed = True
    while changed:
        changed = False
        for prefix in prefixes:
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix) :]
                changed = True
    return cleaned


def _download_pretrained_url(
    alias: str,
    url: str,
    *,
    cache_dir: str | Path | None = None,
) -> Path:
    """Download an official pretrained checkpoint URL into a local cache directory atomically."""
    if cache_dir is not None:
        cache_root = Path(cache_dir).expanduser()
    elif os.environ.get("CLEANJEPA_CACHE_DIR"):
        cache_root = Path(os.environ["CLEANJEPA_CACHE_DIR"]).expanduser()
    else:
        cache_root = Path(torch.hub.get_dir()) / "cleanjepa"

    url_name = Path(urlparse(url).path).name or f"{alias}.pt"
    dst = cache_root / f"{alias}_{url_name}"
    if dst.is_file() and dst.stat().st_size > 0:
        return dst

    cache_root.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.{os.getpid()}.tmp")
    try:
        torch.hub.download_url_to_file(url, str(tmp), progress=True)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return dst


def _load_official_checkpoint_file(path: str | Path) -> Mapping[str, Any]:
    """Load an official Meta `.pt`/`.pth.tar` checkpoint across PyTorch 2.1–2.x."""
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except (FileNotFoundError, IsADirectoryError, PermissionError):
        raise
    except Exception:
        # Official Meta checkpoints can contain non-tensor optimizer/scaler metadata rejected by
        # PyTorch >= 2.6 under `weights_only=True`.
        payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"Expected a mapping in checkpoint {path!r}, got {type(payload).__name__}."
        )
    return payload


def _resolve_official_payload(
    checkpoint_path_or_dict: str | Path | Mapping[str, Any],
) -> Mapping[str, Any]:
    """Accept either a local checkpoint path or an already-loaded mapping."""
    if isinstance(checkpoint_path_or_dict, (str, Path)):
        return _load_official_checkpoint_file(checkpoint_path_or_dict)
    if isinstance(checkpoint_path_or_dict, Mapping):
        return checkpoint_path_or_dict
    raise TypeError(
        "checkpoint_path_or_dict must be a path or mapping, "
        f"got {type(checkpoint_path_or_dict).__name__}."
    )


def _extract_official_subdict(
    state_dict: Mapping[str, Any], *, which: str, label: str
) -> Mapping[str, Any]:
    """Select `which` from a multi-component official checkpoint or return a flat state_dict."""
    if which in state_dict and isinstance(state_dict[which], Mapping):
        raw: Mapping[str, Any] = state_dict[which]
    elif any(
        isinstance(state_dict.get(k), Mapping) for k in ("target_encoder", "encoder", "predictor")
    ):
        available = sorted(k for k, v in state_dict.items() if isinstance(v, Mapping))
        raise KeyError(
            f"Requested sub-checkpoint {which!r} not found; available mappings: {available}."
        )
    else:
        raw = state_dict

    if not raw:
        raise ValueError(f"Official {label} state_dict is empty.")
    return raw


def _map_official_keys(
    items: list[tuple[str, str, torch.Tensor]],
    *,
    top_map: Mapping[str, str],
    block_re: re.Pattern[str],
    block_map: Mapping[str, str],
    label: str,
    ignored_keys: frozenset[str] = frozenset(),
) -> dict[str, torch.Tensor]:
    """Map stripped official `(raw_key, key, tensor)` entries 1-to-1 into CleanJepa keys."""
    converted: dict[str, torch.Tensor] = {}
    for raw_key, key, value in items:
        if key in ignored_keys:
            continue
        if key in top_map:
            dst_key = top_map[key]
        else:
            match = block_re.match(key)
            if match is None:
                raise ValueError(f"Unrecognized official {label} key: {raw_key!r}")
            block_idx, suffix = match.group(1), match.group(2)
            mapped_suffix = block_map.get(suffix)
            if mapped_suffix is None:
                raise ValueError(f"Unrecognized official {label} block key: {raw_key!r}")
            dst_key = f"blocks.{block_idx}.{mapped_suffix}"
        if dst_key in converted:
            raise ValueError(f"Duplicate target key {dst_key!r} while converting {raw_key!r}.")
        converted[dst_key] = value
    return converted


def _strip_tensor_items(
    raw: Mapping[str, Any],
    *,
    strip_backbone: bool = False,
    strip_predictor: bool = False,
) -> list[tuple[str, str, torch.Tensor]]:
    """Validate every value is a `Tensor` and strip wrapper prefixes from keys."""
    items: list[tuple[str, str, torch.Tensor]] = []
    for raw_key, value in raw.items():
        if not isinstance(value, torch.Tensor):
            raise ValueError(
                f"Expected Tensor for key {raw_key!r}, got {type(value).__name__}."
            )
        key = _strip_wrapper_prefixes(
            str(raw_key), strip_backbone=strip_backbone, strip_predictor=strip_predictor
        )
        items.append((str(raw_key), key, value))
    return items


def _infer_transformer_depth_and_mlp(
    converted: Mapping[str, torch.Tensor],
    embed_dim: int,
    label: str,
    *,
    fc1_key: str = "blocks.0.mlp.0.weight",
) -> tuple[int, float]:
    """Infer Transformer depth and MLP expansion ratio from converted CleanJepa block weights."""
    block_indices = {
        int(match.group(1))
        for key in converted
        if (match := _BLOCK_KEY_RE.match(key)) is not None
    }
    if not block_indices:
        raise ValueError(f"Converted {label} state_dict contains no transformer blocks.")
    depth = max(block_indices) + 1
    if fc1_key in converted:
        hidden = int(converted[fc1_key].shape[0])
        mlp_ratio = float(hidden) / float(embed_dim)
        if int(embed_dim * mlp_ratio) < hidden:
            mlp_ratio = math.nextafter(mlp_ratio, math.inf)
    else:
        mlp_ratio = 4.0
    return depth, mlp_ratio


def convert_official_ijepa_state_dict(
    state_dict: Mapping[str, Any],
    *,
    which: str = "target_encoder",
) -> dict[str, torch.Tensor]:
    """Convert an official ``facebookresearch/ijepa`` checkpoint to CleanJepa `ViTEncoder` keys."""
    raw = _extract_official_subdict(state_dict, which=which, label="I-JEPA")
    items = _strip_tensor_items(raw)
    return _map_official_keys(
        items,
        top_map=_IJEPA_TOP_KEY_MAP,
        block_re=_BLOCK_KEY_RE,
        block_map=_VIT_BLOCK_KEY_MAP,
        label="I-JEPA",
    )


def _build_and_load_vit_from_official(
    converted: Mapping[str, torch.Tensor],
    *,
    label: str,
    heads: int | None,
    img_size: int | None,
    device: torch.device | str,
    strict: bool,
    norm_eps: float,
    pos_embed_type: str,
) -> ViTEncoder:
    """Instantiate a `ViTEncoder` matching converted 2D official weights and load them."""
    if "patch_embed.weight" not in converted:
        raise ValueError(
            f"Converted {label} state_dict is missing required tensor 'patch_embed.weight'."
        )
    patch_w = converted["patch_embed.weight"]  # (D, C, P, P)
    if patch_w.ndim != 4 or patch_w.shape[2] != patch_w.shape[3]:
        raise ValueError(
            f"Expected square 4D patch_embed.weight, got shape {tuple(patch_w.shape)}."
        )
    embed_dim = int(patch_w.shape[0])
    in_chans = int(patch_w.shape[1])
    patch_size = int(patch_w.shape[2])

    if "pos_embed" in converted:
        pos_embed = converted["pos_embed"]  # (1, N, D)
        if pos_embed.ndim != 3 or pos_embed.shape[0] != 1 or pos_embed.shape[2] != embed_dim:
            raise ValueError(
                f"Unexpected pos_embed shape {tuple(pos_embed.shape)} for embed_dim={embed_dim}."
            )
        num_patches = int(pos_embed.shape[1])
        grid_size = math.isqrt(num_patches)
        if grid_size * grid_size != num_patches:
            raise ValueError(f"pos_embed token count {num_patches} is not a perfect square.")
        inferred_img_size = grid_size * patch_size
        if img_size is not None and int(img_size) != inferred_img_size:
            raise ValueError(
                f"img_size={img_size} conflicts with pos_embed token count {num_patches} "
                f"(expected img_size={inferred_img_size} for patch_size={patch_size})."
            )
        resolved_img_size = inferred_img_size
    else:
        if img_size is None:
            raise ValueError(
                f"Converted {label} state_dict has no 'pos_embed'; pass img_size= explicitly."
            )
        resolved_img_size = int(img_size)

    depth, mlp_ratio = _infer_transformer_depth_and_mlp(converted, embed_dim, label)

    resolved_heads = heads if heads is not None else _STANDARD_VIT_HEADS.get(embed_dim)
    if resolved_heads is None:
        raise ValueError(
            f"Cannot infer attention head count for embed_dim={embed_dim}; pass heads= explicitly."
        )

    encoder = ViTEncoder(
        img_size=resolved_img_size,
        patch_size=patch_size,
        in_chans=in_chans,
        embed_dim=embed_dim,
        depth=depth,
        heads=int(resolved_heads),
        mlp_ratio=mlp_ratio,
        dropout=0.0,
        use_cls_token=False,
        pos_embed_type=pos_embed_type,
        norm_eps=norm_eps,
    )
    encoder.load_state_dict(converted, strict=strict)
    encoder = encoder.to(device)
    encoder.eval()
    return encoder


def load_official_ijepa_encoder(
    checkpoint_path_or_dict: str | Path | Mapping[str, Any],
    *,
    which: str = "target_encoder",
    heads: int | None = None,
    device: torch.device | str = "cpu",
    strict: bool = True,
    norm_eps: float = 1e-6,
    pos_embed_type: str = "sincos",
) -> ViTEncoder:
    """Load an official ``facebookresearch/ijepa`` checkpoint into a CleanJepa `ViTEncoder`."""
    payload = _resolve_official_payload(checkpoint_path_or_dict)
    converted = convert_official_ijepa_state_dict(payload, which=which)
    return _build_and_load_vit_from_official(
        converted,
        label="I-JEPA",
        heads=heads,
        img_size=None,
        device=device,
        strict=strict,
        norm_eps=norm_eps,
        pos_embed_type=pos_embed_type,
    )


def convert_official_vjepa_state_dict(
    state_dict: Mapping[str, Any],
    *,
    which: str = "target_encoder",
) -> dict[str, torch.Tensor]:
    """Convert an official ``facebookresearch/jepa`` or ``facebookresearch/vjepa2`` checkpoint."""
    raw = _extract_official_subdict(state_dict, which=which, label="V-JEPA")
    items = _strip_tensor_items(raw, strip_backbone=True)

    # Determine 3D video (`tubelet_embed`) vs 2D image (`patch_embed`) before mapping keys so
    # `patch_embed.proj.bias` maps consistently regardless of dict iteration order.
    patch_prefix = "tubelet_embed"
    for _, key, value in items:
        if key == "patch_embed.proj.weight":
            if value.ndim == 5:
                patch_prefix = "tubelet_embed"
            elif value.ndim == 4:
                patch_prefix = "patch_embed"
            else:
                raise ValueError(
                    f"Expected 4D or 5D patch_embed.proj.weight, got shape {tuple(value.shape)}."
                )

    top_map = {
        "patch_embed.proj.weight": f"{patch_prefix}.weight",
        "patch_embed.proj.bias": f"{patch_prefix}.bias",
        "pos_embed": "pos_embed",
        "norm.weight": "norm.weight",
        "norm.bias": "norm.bias",
    }
    return _map_official_keys(
        items,
        top_map=top_map,
        block_re=_BLOCK_KEY_RE,
        block_map=_VIT_BLOCK_KEY_MAP,
        label="V-JEPA",
    )


def _resolve_vjepa_video_grid(
    num_tokens: int | None,
    tubelet_size: int,
    patch_size: int,
    num_frames: int | None,
    img_size: int | None,
) -> tuple[int, int]:
    """Resolve and validate `(num_frames, img_size)` for a 3D V-JEPA checkpoint."""
    if num_tokens is None:
        if num_frames is None or img_size is None:
            raise ValueError(
                "V-JEPA checkpoint has no 'pos_embed'; pass num_frames= and img_size= explicitly."
            )
        return int(num_frames), int(img_size)

    if num_frames is not None and img_size is not None:
        nf, isz = int(num_frames), int(img_size)
        if nf % tubelet_size != 0 or isz % patch_size != 0:
            raise ValueError(
                f"num_frames={nf} must be divisible by tubelet_size={tubelet_size} and "
                f"img_size={isz} must be divisible by patch_size={patch_size}."
            )
        expected = (nf // tubelet_size) * (isz // patch_size) ** 2
        if expected != num_tokens:
            raise ValueError(
                f"(num_frames={nf}, img_size={isz}) implies {expected} tokens, "
                f"but pos_embed has {num_tokens}."
            )
        return nf, isz

    if num_frames is not None:
        nf = int(num_frames)
        if nf % tubelet_size != 0:
            raise ValueError(f"num_frames={nf} must be divisible by tubelet_size={tubelet_size}.")
        t_grid = nf // tubelet_size
        if t_grid <= 0 or num_tokens % t_grid != 0:
            raise ValueError(
                f"pos_embed token count {num_tokens} is not divisible by temporal grid {t_grid}."
            )
        n_spatial = num_tokens // t_grid
        g = math.isqrt(n_spatial)
        if g * g != n_spatial:
            raise ValueError(
                f"Spatial token count {n_spatial} (from num_tokens={num_tokens}, num_frames={nf}) "
                "is not a perfect square."
            )
        return nf, g * patch_size

    if img_size is not None:
        isz = int(img_size)
        if isz % patch_size != 0:
            raise ValueError(f"img_size={isz} must be divisible by patch_size={patch_size}.")
        g = isz // patch_size
        n_spatial = g * g
        if n_spatial <= 0 or num_tokens % n_spatial != 0:
            raise ValueError(
                f"pos_embed token count {num_tokens} is not divisible by spatial grid {g}x{g}."
            )
        t_grid = num_tokens // n_spatial
        return t_grid * tubelet_size, isz

    # Neither num_frames nor img_size provided: infer using the standard 224x224 crop when exact.
    if 224 % patch_size == 0:
        g = 224 // patch_size
        n_spatial = g * g
        if num_tokens >= n_spatial and num_tokens % n_spatial == 0:
            return (num_tokens // n_spatial) * tubelet_size, 224
    raise ValueError(
        f"Cannot uniquely infer (num_frames, img_size) from pos_embed token count {num_tokens} "
        f"(tubelet_size={tubelet_size}, patch_size={patch_size}); pass num_frames=/img_size=."
    )


def load_official_vjepa_encoder(
    checkpoint_path_or_dict: str | Path | Mapping[str, Any],
    *,
    which: str = "target_encoder",
    num_frames: int | None = None,
    img_size: int | None = None,
    heads: int | None = None,
    device: torch.device | str = "cpu",
    strict: bool = True,
    norm_eps: float = 1e-6,
    pos_embed_type: str | None = None,
    uniform_power: bool = False,
    rope_theta: float = 10000.0,
) -> VideoViTEncoder | ViTEncoder:
    """Load an official ``facebookresearch/jepa`` (V-JEPA) or ``facebookresearch/vjepa2`` encoder."""
    payload = _resolve_official_payload(checkpoint_path_or_dict)
    converted = convert_official_vjepa_state_dict(payload, which=which)
    if "patch_embed.weight" in converted and "tubelet_embed.weight" not in converted:
        return _build_and_load_vit_from_official(
            converted,
            label="V-JEPA",
            heads=heads,
            img_size=img_size,
            device=device,
            strict=strict,
            norm_eps=norm_eps,
            pos_embed_type="sincos" if pos_embed_type is None else pos_embed_type,
        )

    if "tubelet_embed.weight" not in converted:
        raise ValueError(
            "Converted V-JEPA state_dict is missing 'tubelet_embed.weight' / 'patch_embed.weight'."
        )
    tube_w = converted["tubelet_embed.weight"]  # (D, C, T_tube, P, P)
    if tube_w.ndim != 5 or tube_w.shape[3] != tube_w.shape[4]:
        raise ValueError(
            f"Expected 5D square-spatial tubelet_embed.weight, got shape {tuple(tube_w.shape)}."
        )
    embed_dim = int(tube_w.shape[0])
    in_chans = int(tube_w.shape[1])
    tubelet_size = int(tube_w.shape[2])
    patch_size = int(tube_w.shape[3])

    num_tokens: int | None = None
    if "pos_embed" in converted:
        pos_embed = converted["pos_embed"]  # (1, N, D)
        if pos_embed.ndim != 3 or pos_embed.shape[0] != 1 or pos_embed.shape[2] != embed_dim:
            raise ValueError(
                f"Unexpected pos_embed shape {tuple(pos_embed.shape)} for embed_dim={embed_dim}."
            )
        num_tokens = int(pos_embed.shape[1])

    resolved_pos_embed_type = (
        ("sincos" if num_tokens is not None else "rope")
        if pos_embed_type is None
        else pos_embed_type
    )
    if resolved_pos_embed_type == "rope" and num_tokens is None:
        resolved_frames = (
            int(num_frames)
            if num_frames is not None
            else (16 if 16 % tubelet_size == 0 else tubelet_size)
        )
        resolved_img_size = (
            int(img_size)
            if img_size is not None
            else (256 if 256 % patch_size == 0 else patch_size * 16)
        )
    else:
        resolved_frames, resolved_img_size = _resolve_vjepa_video_grid(
            num_tokens=num_tokens,
            tubelet_size=tubelet_size,
            patch_size=patch_size,
            num_frames=num_frames,
            img_size=img_size,
        )
    depth, mlp_ratio = _infer_transformer_depth_and_mlp(converted, embed_dim, "V-JEPA")

    if heads is not None:
        resolved_heads: int | None = heads
    elif resolved_pos_embed_type == "rope" and embed_dim == 1408:
        # V-JEPA 2 ViT-g uses 22 heads (head_dim=64), whereas I-JEPA ViT-g uses 16.
        resolved_heads = 22
    else:
        resolved_heads = _STANDARD_VIT_HEADS.get(embed_dim)
    if resolved_heads is None:
        raise ValueError(
            f"Cannot infer attention head count for embed_dim={embed_dim}; pass heads= explicitly."
        )

    encoder = VideoViTEncoder(
        num_frames=resolved_frames,
        img_size=resolved_img_size,
        patch_size=patch_size,
        tubelet_size=tubelet_size,
        in_chans=in_chans,
        embed_dim=embed_dim,
        depth=depth,
        heads=int(resolved_heads),
        mlp_ratio=mlp_ratio,
        dropout=0.0,
        pos_embed_type=resolved_pos_embed_type,
        norm_eps=norm_eps,
        uniform_power=uniform_power,
        rope_theta=rope_theta,
    )
    encoder.load_state_dict(converted, strict=strict)
    encoder = encoder.to(device)
    encoder.eval()
    return encoder


def convert_official_vjepa2_ac_state_dict(
    state_dict: Mapping[str, Any],
    *,
    which: str = "predictor",
) -> dict[str, torch.Tensor]:
    """Convert an official ``facebookresearch/vjepa2`` `VisionTransformerPredictorAC` checkpoint."""
    raw = _extract_official_subdict(state_dict, which=which, label="V-JEPA 2-AC")
    items = _strip_tensor_items(raw, strip_backbone=True, strip_predictor=True)
    converted = _map_official_keys(
        items,
        top_map=_VJEPA2_AC_TOP_KEY_MAP,
        block_re=_VJEPA2_AC_BLOCK_KEY_RE,
        block_map=_VJEPA2_AC_BLOCK_KEY_MAP,
        label="V-JEPA 2-AC",
        ignored_keys=_VJEPA2_AC_IGNORED_KEYS,
    )
    if not converted:
        raise ValueError("Official V-JEPA 2-AC state_dict contains no predictor weights.")
    return converted


def load_official_vjepa2_ac_predictor(
    checkpoint_path_or_dict: str | Path | Mapping[str, Any],
    *,
    which: str = "predictor",
    grid_size: int | tuple[int, int] = (16, 16),
    heads: int | None = None,
    device: torch.device | str = "cpu",
    strict: bool = True,
    rope_layout: str = "block",
) -> ACPredictor:
    """Load an official ``facebookresearch/vjepa2`` V-JEPA 2-AC checkpoint into `ACPredictor`."""
    if rope_layout not in ("interleaved", "block"):
        raise ValueError(
            f"Unknown rope_layout={rope_layout!r}; expected 'interleaved' or 'block'."
        )
    payload = _resolve_official_payload(checkpoint_path_or_dict)
    converted = convert_official_vjepa2_ac_state_dict(payload, which=which)

    if "predictor_embed.weight" not in converted:
        raise ValueError(
            "Converted V-JEPA 2-AC state_dict is missing required tensor 'predictor_embed.weight'."
        )
    pe_w = converted["predictor_embed.weight"]  # (pred_dim, embed_dim)
    if pe_w.ndim != 2:
        raise ValueError(
            f"Expected 2D predictor_embed.weight, got shape {tuple(pe_w.shape)}."
        )
    pred_dim, embed_dim = int(pe_w.shape[0]), int(pe_w.shape[1])

    if "action_encoder.weight" not in converted:
        raise ValueError(
            "Converted V-JEPA 2-AC state_dict is missing required tensor 'action_encoder.weight'."
        )
    act_w = converted["action_encoder.weight"]  # (pred_dim, action_dim)
    if act_w.ndim != 2 or int(act_w.shape[0]) != pred_dim:
        raise ValueError(
            f"Expected action_encoder.weight of shape ({pred_dim}, action_dim), "
            f"got {tuple(act_w.shape)}."
        )
    action_dim = int(act_w.shape[1])

    if "state_encoder.weight" in converted:
        state_w = converted["state_encoder.weight"]  # (pred_dim, state_dim)
        if state_w.ndim != 2 or int(state_w.shape[0]) != pred_dim:
            raise ValueError(
                f"Expected state_encoder.weight of shape ({pred_dim}, state_dim), "
                f"got {tuple(state_w.shape)}."
            )
        state_dim = int(state_w.shape[1])
    else:
        state_dim = 0

    depth, mlp_ratio = _infer_transformer_depth_and_mlp(
        converted, pred_dim, "V-JEPA 2-AC", fc1_key="blocks.0.fc1.weight"
    )

    resolved_heads = heads if heads is not None else _STANDARD_VIT_HEADS.get(pred_dim)
    if resolved_heads is None:
        raise ValueError(
            f"Cannot infer attention head count for pred_dim={pred_dim}; pass heads= explicitly."
        )

    predictor = ACPredictor(
        embed_dim=embed_dim,
        action_dim=action_dim,
        grid_size=grid_size,
        state_dim=state_dim,
        pred_dim=pred_dim,
        depth=depth,
        heads=int(resolved_heads),
        mlp_ratio=mlp_ratio,
        rope_layout=rope_layout,
    )
    predictor.load_state_dict(converted, strict=strict)
    predictor = predictor.to(device)
    predictor.eval()
    return predictor


def load_official_alias(
    alias: str,
    *,
    device: torch.device | str = "cpu",
    strict: bool = True,
    cache_dir: str | Path | None = None,
    which: str | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Download and instantiate a built-in official Meta alias from `PRETRAINED_MODELS`."""
    spec = PRETRAINED_MODELS[alias]
    ckpt_path = _download_pretrained_url(alias, str(spec["url"]), cache_dir=cache_dir)
    loader = spec["loader"]
    if loader == "ijepa":
        bundle_kind = "encoder"
        model: nn.Module = load_official_ijepa_encoder(
            ckpt_path,
            which="target_encoder" if which is None else which,
            heads=spec.get("heads"),
            device=device,
            strict=strict,
            norm_eps=float(spec.get("norm_eps", 1e-6)),
            pos_embed_type=str(spec.get("pos_embed_type", "sincos")),
        )
    elif loader == "vjepa":
        bundle_kind = "encoder"
        model = load_official_vjepa_encoder(
            ckpt_path,
            which="target_encoder" if which is None else which,
            num_frames=spec.get("num_frames"),
            img_size=spec.get("img_size"),
            heads=spec.get("heads"),
            device=device,
            strict=strict,
            norm_eps=float(spec.get("norm_eps", 1e-6)),
            pos_embed_type=spec.get("pos_embed_type"),
            uniform_power=bool(spec.get("uniform_power", False)),
            rope_theta=float(spec.get("rope_theta", 10000.0)),
        )
    elif loader == "vjepa2_ac":
        bundle_kind = "predictor"
        model = load_official_vjepa2_ac_predictor(
            ckpt_path,
            which="predictor" if which is None else which,
            grid_size=spec.get("grid_size", (16, 16)),
            heads=spec.get("heads"),
            device=device,
            strict=strict,
            rope_layout=str(spec.get("rope_layout", "block")),
        )
    else:
        raise ValueError(f"Unknown pretrained loader {loader!r} for alias {alias!r}.")

    bundle = {
        "format": "official",
        "kind": bundle_kind,
        "alias": alias,
        "config": dict(spec),
        "checkpoint_path": str(ckpt_path),
    }
    return model, bundle
