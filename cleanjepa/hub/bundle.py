"""Hub-native `cleanjepa/v2` bundles: `save_pretrained`, `from_pretrained`, and `push_to_hub`.

A `cleanjepa/v2` bundle is a directory containing:
- ``model.safetensors``: weights in safetensors format with compile/DDP prefixes stripped.
- ``config.json``: JSON metadata with ``"format": "cleanjepa/v2"``, ``"kind"``
  (``"encoder"``, ``"predictor"``, ``"jepa"``, or ``"world_model"``), resolved ``"config"``,
  ``"provenance"``, and optional ``"metadata"``.
"""

from __future__ import annotations

import dataclasses
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

from cleanjepa.checkpoint import (
    CHECKPOINT_FORMAT,
    build_world_model,
    infer_action_dim,
    load_world_model,
    model_builder_action_dim,
)
from cleanjepa.configs import EncoderConfig, PredictorConfig, TrainConfig, to_dict
from cleanjepa.hub.official import (
    PRETRAINED_MODELS,
    _strip_wrapper_prefixes,
    list_pretrained_models,
    load_official_alias,
)
from cleanjepa.models import (
    ACPredictor,
    ARPredictor,
    FrozenDINOv2Encoder,
    HJEPAWorldModel,
    JEPAWorldModel,
    LeWAM,
    MaskedPredictor,
    TokenPredictor,
    VideoViTEncoder,
    ViTEncoder,
    VJEPA2ACWorldModel,
    build_encoder,
    build_predictor,
)
from cleanjepa.provenance import run_metadata
from cleanjepa.training import unwrap_model

HUB_FORMAT = "cleanjepa/v2"
WEIGHTS_FILENAME = "model.safetensors"
CONFIG_FILENAME = "config.json"
VALID_KINDS = ("encoder", "predictor", "jepa", "world_model")

_KNOWN_HUB_FORMATS = {HUB_FORMAT, CHECKPOINT_FORMAT}
_LEGACY_PT_SUFFIXES = {".pt", ".pth", ".ckpt", ".bin"}


def _plain_json(value: Any) -> Any:
    """Recursively convert dataclasses, tensors, paths, and tuples to JSON-safe Python values."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return to_dict(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _plain_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json(item) for item in value]
    return value


def _prepare_safetensors_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract a clean CPU contiguous state_dict safe for `safetensors.torch.save_file`."""
    from cleanjepa.systems.scaling import strip_fp8_tensor

    state: dict[str, torch.Tensor] = {}
    seen_storage: set[int] = set()
    for raw_key, tensor in model.state_dict().items():
        key = _strip_wrapper_prefixes(raw_key)
        cpu_tensor = strip_fp8_tensor(tensor).detach().cpu().contiguous()
        # safetensors rejects aliased tensors sharing underlying storage; clone duplicates safely.
        ptr = cpu_tensor.untyped_storage().data_ptr()
        if ptr in seen_storage:
            cpu_tensor = cpu_tensor.clone()
            ptr = cpu_tensor.untyped_storage().data_ptr()
        seen_storage.add(ptr)
        state[key] = cpu_tensor
    return state


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _infer_kind(model: nn.Module, config: Any, kind: str | None) -> str:
    """Infer or validate the `cleanjepa/v2` bundle kind."""
    if kind is not None:
        if kind not in VALID_KINDS:
            raise ValueError(f"Unknown model kind {kind!r}; expected one of {VALID_KINDS}.")
        return kind
    if isinstance(model, (JEPAWorldModel, LeWAM, HJEPAWorldModel, VJEPA2ACWorldModel)):
        return "world_model"
    if isinstance(model, (ViTEncoder, VideoViTEncoder, FrozenDINOv2Encoder)):
        return "encoder"
    if isinstance(model, (MaskedPredictor, ARPredictor, TokenPredictor, ACPredictor)):
        return "predictor"
    if isinstance(config, EncoderConfig):
        return "encoder"
    if isinstance(config, PredictorConfig):
        return "predictor"
    if isinstance(config, TrainConfig):
        return "jepa"
    if isinstance(config, Mapping):
        if "kind" in config and str(config["kind"]) in VALID_KINDS:
            return str(config["kind"])
        if "encoder" in config and isinstance(config["encoder"], Mapping):
            return "jepa"
        if "arch" in config or ("rep" in config and "head" in config):
            return "world_model"
        if "encoder" in config:
            return "encoder"
        if "predictor" in config:
            return "predictor"
    if isinstance(model, nn.ModuleDict) and "encoder" in model:
        return "jepa"
    if hasattr(model, "encoder") and hasattr(model, "predictor"):
        return "jepa"
    raise ValueError(
        f"Cannot infer model kind for {type(model).__name__}; pass kind explicitly ({VALID_KINDS})."
    )


def _flatten_extra(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Merge an optional nested `extra` dict into top-level keys without overwriting explicit keys."""
    out = dict(cfg)
    extra = out.get("extra")
    if isinstance(extra, Mapping):
        merged = dict(extra)
        merged.update({k: v for k, v in out.items() if k != "extra"})
        return merged
    return out


def _record_nondefault_model_attrs(model: nn.Module, cfg: dict[str, Any]) -> None:
    """Persist non-default architecture flags from `model` if missing from `cfg`."""
    flat = _flatten_extra(cfg)
    if isinstance(model, (ViTEncoder, VideoViTEncoder)):
        num_regs = getattr(model, "num_register_tokens", 0)
        if num_regs and "num_register_tokens" not in flat:
            cfg["num_register_tokens"] = int(num_regs)
    if isinstance(model, ViTEncoder):
        if not model.use_cls_token and "use_cls_token" not in flat:
            cfg["use_cls_token"] = False
        pos_type = getattr(model, "pos_embed_type", None)
        if pos_type is not None and pos_type != "learned" and "pos_embed_type" not in flat:
            cfg["pos_embed_type"] = pos_type
        norm_eps = getattr(model, "norm_eps", getattr(model.norm, "eps", 1e-5))
        if norm_eps != 1e-5 and "norm_eps" not in flat:
            cfg["norm_eps"] = float(norm_eps)
    elif isinstance(model, VideoViTEncoder):
        pos_type = getattr(model, "pos_embed_type", None)
        if pos_type is not None and pos_type != "learned" and "pos_embed_type" not in flat:
            cfg["pos_embed_type"] = pos_type
        norm_eps = getattr(model, "norm_eps", getattr(model.norm, "eps", 1e-5))
        if norm_eps != 1e-5 and "norm_eps" not in flat:
            cfg["norm_eps"] = float(norm_eps)
        uniform_power = getattr(model, "uniform_power", False)
        if uniform_power and "uniform_power" not in flat:
            cfg["uniform_power"] = True
        rope_theta = getattr(model, "rope_theta", 10000.0)
        if rope_theta != 10000.0 and "rope_theta" not in flat:
            cfg["rope_theta"] = float(rope_theta)
    elif isinstance(model, MaskedPredictor):
        pos_type = getattr(model, "pos_embed_type", None)
        if pos_type is not None and pos_type != "learned" and "pos_embed_type" not in flat:
            cfg["pos_embed_type"] = pos_type
        norm_eps = getattr(model, "norm_eps", getattr(model.norm, "eps", 1e-5))
        if norm_eps != 1e-5 and "norm_eps" not in flat:
            cfg["norm_eps"] = float(norm_eps)
        grid_size = getattr(model, "grid_size", None)
        if grid_size is not None and "grid_size" not in flat:
            cfg["grid_size"] = list(grid_size) if isinstance(grid_size, tuple) else grid_size
        uniform_power = getattr(model, "uniform_power", False)
        if uniform_power and "uniform_power" not in flat:
            cfg["uniform_power"] = True
        indep = getattr(model, "independent_targets", None)
        if indep and "independent_targets" not in flat:
            cfg["independent_targets"] = bool(indep)
    elif isinstance(model, ACPredictor):
        rope_layout = getattr(model, "rope_layout", "interleaved")
        if rope_layout != "interleaved" and "rope_layout" not in flat:
            cfg["rope_layout"] = str(rope_layout)


def _infer_model_config(model: nn.Module) -> dict[str, Any]:
    """Infer a `cleanjepa/v2` config dict directly from a built-in CleanJepa module."""
    inner = unwrap_model(model)
    if isinstance(inner, ViTEncoder):
        heads = int(inner.blocks[0].heads) if inner.blocks else 1
        mlp_ratio = (
            float(inner.blocks[0].mlp[0].out_features) / float(inner.embed_dim)
            if inner.blocks
            else 4.0
        )
        cfg: dict[str, Any] = {
            "name": "vit",
            "img_size": int(inner.img_size),
            "patch_size": int(inner.patch_size),
            "in_chans": int(inner.patch_embed.in_channels),
            "embed_dim": int(inner.embed_dim),
            "depth": len(inner.blocks),
            "heads": heads,
            "mlp_ratio": mlp_ratio,
        }
        _record_nondefault_model_attrs(inner, cfg)
        return cfg
    if isinstance(inner, VideoViTEncoder):
        mlp_ratio = (
            float(inner.blocks[0].mlp[0].out_features) / float(inner.embed_dim)
            if inner.blocks
            else 4.0
        )
        cfg = {
            "name": "video_vit",
            "num_frames": int(inner.t_grid * inner.tubelet_size),
            "img_size": int(inner.h_grid * inner.patch_size),
            "patch_size": int(inner.patch_size),
            "tubelet_size": int(inner.tubelet_size),
            "in_chans": int(inner.tubelet_embed.in_channels),
            "embed_dim": int(inner.embed_dim),
            "depth": len(inner.blocks),
            "heads": int(inner.heads),
            "mlp_ratio": mlp_ratio,
        }
        _record_nondefault_model_attrs(inner, cfg)
        return cfg
    if isinstance(inner, MaskedPredictor):
        heads = int(inner.blocks[0].heads) if inner.blocks else 1
        cfg = {
            "name": "masked",
            "num_tokens": int(inner.num_tokens),
            "enc_dim": int(inner.enc_dim),
            "pred_dim": int(inner.pred_dim),
            "depth": len(inner.blocks),
            "heads": heads,
            "num_mask_tokens": int(inner.mask_token.shape[0]),
        }
        _record_nondefault_model_attrs(inner, cfg)
        return cfg
    if isinstance(inner, ACPredictor):
        pred_dim = int(inner.predictor_embed.out_features)
        heads = int(inner.blocks[0].heads) if inner.blocks else 1
        mlp_ratio = (
            float(inner.blocks[0].fc1.out_features) / float(pred_dim)
            if inner.blocks
            else 4.0
        )
        cfg = {
            "name": "ac",
            "embed_dim": int(inner.embed_dim),
            "action_dim": int(inner.action_dim),
            "grid_size": list(inner.grid),
            "state_dim": int(inner.state_dim),
            "pred_dim": pred_dim,
            "depth": len(inner.blocks),
            "heads": heads,
            "mlp_ratio": mlp_ratio,
        }
        _record_nondefault_model_attrs(inner, cfg)
        return cfg
    if isinstance(inner, ARPredictor):
        first = inner.layers[0] if inner.layers else None
        return {
            "name": "ar",
            "num_frames": int(inner.frame_pos.shape[1]),
            "embed_dim": int(inner.frame_pos.shape[2]),
            "depth": len(inner.layers),
            "heads": int(first.heads) if first is not None else 16,
            "dim_head": int(first.dim_head) if first is not None else 64,
            "mlp_dim": int(first.mlp[1].out_features) if first is not None else 2048,
            "dropout": float(first.dropout) if first is not None else 0.1,
        }
    if isinstance(inner, TokenPredictor):
        first = inner.layers[0] if inner.layers else None
        return {
            "name": "token",
            "num_frames": int(inner.frame_pos.shape[1]),
            "num_tokens": int(inner.token_pos.shape[2]),
            "embed_dim": int(inner.frame_pos.shape[3]),
            "depth": len(inner.layers),
            "heads": int(first.heads) if first is not None else 16,
            "dim_head": int(first.dim_head) if first is not None else 64,
            "mlp_dim": int(first.mlp[1].out_features) if first is not None else 2048,
            "dropout": float(first.dropout) if first is not None else 0.1,
            "factorized": bool(inner.factorized),
        }
    if isinstance(inner, nn.ModuleDict) and "encoder" in inner:
        out: dict[str, Any] = {"encoder": _infer_model_config(inner["encoder"])}
        if "target_encoder" in inner:
            out["target_encoder"] = _infer_model_config(inner["target_encoder"])
        if "predictor" in inner:
            out["predictor"] = _infer_model_config(inner["predictor"])
        return out
    raise ValueError(
        f"Cannot infer config for {type(inner).__name__}; pass config= explicitly."
    )


def _resolve_config_for_save(model: nn.Module, config: Any, kind: str) -> dict[str, Any]:
    """Normalize a dataclass or mapping config into a JSON-serializable dict for `config.json`."""
    raw = _plain_json(config)
    if not isinstance(raw, dict):
        raise TypeError(f"config must be a mapping or dataclass instance, got {type(config).__name__}")
    if kind == "encoder" and isinstance(config, TrainConfig):
        raw = dict(raw["encoder"])
    elif kind == "predictor" and isinstance(config, TrainConfig):
        raw = dict(raw["predictor"])
    else:
        raw = dict(raw)

    if kind == "encoder":
        if "encoder" not in raw and "name" not in raw:
            if isinstance(model, VideoViTEncoder):
                raw["name"] = "video_vit"
            elif isinstance(model, FrozenDINOv2Encoder):
                raw["name"] = "dinov2"
            elif isinstance(model, ViTEncoder):
                raw["name"] = "vit"
        _record_nondefault_model_attrs(model, raw)
    elif kind == "predictor":
        if "predictor" not in raw and "name" not in raw:
            if isinstance(model, MaskedPredictor):
                raw["name"] = "masked"
            elif isinstance(model, ARPredictor):
                raw["name"] = "ar"
            elif isinstance(model, TokenPredictor):
                raw["name"] = "token"
            elif isinstance(model, ACPredictor):
                raw["name"] = "ac"
        _record_nondefault_model_attrs(model, raw)
    elif kind == "world_model":
        encoder = getattr(model, "encoder", None)
        if hasattr(encoder, "img_size"):
            raw["img_size"] = int(encoder.img_size)
        if hasattr(encoder, "patch_size"):
            raw["patch_size"] = int(encoder.patch_size)
    elif kind == "jepa":
        enc = (
            model["encoder"]
            if isinstance(model, nn.ModuleDict) and "encoder" in model
            else getattr(model, "encoder", None)
        )
        pred = (
            model["predictor"]
            if isinstance(model, nn.ModuleDict) and "predictor" in model
            else getattr(model, "predictor", None)
        )
        if isinstance(enc, nn.Module) and isinstance(raw.get("encoder"), dict):
            _record_nondefault_model_attrs(enc, raw["encoder"])
        if isinstance(pred, nn.Module) and isinstance(raw.get("predictor"), dict):
            _record_nondefault_model_attrs(pred, raw["predictor"])
    return raw


def save_pretrained(
    model: nn.Module,
    save_dir: str | Path,
    config: Mapping[str, Any] | Any | None = None,
    metadata: Mapping[str, Any] | None = None,
    *,
    kind: str | None = None,
) -> Path:
    """Save a model in the `cleanjepa/v2` Hub format (`model.safetensors` + `config.json`)."""
    from safetensors.torch import save_file

    inner = unwrap_model(model)
    resolved_input_cfg = _infer_model_config(inner) if config is None else config
    resolved_kind = _infer_kind(inner, resolved_input_cfg, kind)
    resolved_cfg = _resolve_config_for_save(inner, resolved_input_cfg, resolved_kind)
    state = _prepare_safetensors_state(model)

    directory = Path(save_dir)
    directory.mkdir(parents=True, exist_ok=True)
    weights_path = directory / WEIGHTS_FILENAME
    tmp_weights = weights_path.with_name(weights_path.name + ".tmp")
    try:
        save_file(state, tmp_weights, metadata={"format": HUB_FORMAT, "kind": resolved_kind})
        os.replace(tmp_weights, weights_path)
    except BaseException:
        tmp_weights.unlink(missing_ok=True)
        raise

    bundle: dict[str, Any] = {
        "format": HUB_FORMAT,
        "kind": resolved_kind,
        "config": resolved_cfg,
        "provenance": run_metadata(),
        "metadata": _plain_json(metadata) if metadata is not None else {},
    }
    if resolved_kind == "world_model":
        recorded = model_builder_action_dim(getattr(inner, "_source", inner))
        if recorded is not None:
            bundle["action_dim"] = recorded
        else:
            try:
                bundle["action_dim"] = infer_action_dim(resolved_cfg, state)
            except ValueError:
                pass

    _atomic_write_text(
        directory / CONFIG_FILENAME,
        json.dumps(bundle, indent=2, sort_keys=True) + "\n",
    )
    return directory


def _render_model_card(repo_id: str, bundle: Mapping[str, Any]) -> str:
    """Generate a concise Hugging Face Hub `README.md` model card for a `cleanjepa/v2` bundle."""
    kind = str(bundle.get("kind", "model"))
    fmt = str(bundle.get("format", HUB_FORMAT))
    return (
        "---\n"
        "library_name: cleanjepa\n"
        "tags: [cleanjepa, jepa, pytorch]\n"
        "---\n\n"
        f"# {repo_id}\n\n"
        f"CleanJepa `{kind}` checkpoint saved in the `{fmt}` format "
        f"(`{WEIGHTS_FILENAME}` + `{CONFIG_FILENAME}`).\n\n"
        "## Usage\n\n"
        "```python\n"
        "from cleanjepa import from_pretrained\n\n"
        f'model = from_pretrained("{repo_id}")\n'
        "```\n"
    )


def push_to_hub(
    model: nn.Module,
    repo_id: str,
    *,
    config: Mapping[str, Any] | Any | None = None,
    kind: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    commit_message: str = "Upload CleanJepa model",
    private: bool = False,
    token: str | None = None,
    exist_ok: bool = True,
) -> str:
    """Save a `cleanjepa/v2` bundle with a model card and upload it to Hugging Face Hub."""
    if not isinstance(repo_id, str) or not repo_id.strip():
        raise ValueError(f"repo_id must be a non-empty string, got {repo_id!r}.")
    clean_repo_id = repo_id.strip()

    from huggingface_hub import HfApi

    with tempfile.TemporaryDirectory(prefix="cleanjepa_hub_") as tmp_dir:
        bundle_dir = save_pretrained(
            model,
            tmp_dir,
            config,
            metadata=metadata,
            kind=kind,
        )
        bundle = json.loads((bundle_dir / CONFIG_FILENAME).read_text(encoding="utf-8"))
        _atomic_write_text(
            bundle_dir / "README.md",
            _render_model_card(clean_repo_id, bundle),
        )
        api = HfApi(token=token)
        repo_url = api.create_repo(
            repo_id=clean_repo_id,
            repo_type="model",
            private=private,
            exist_ok=exist_ok,
        )
        api.upload_folder(
            folder_path=str(bundle_dir),
            repo_id=clean_repo_id,
            repo_type="model",
            commit_message=commit_message,
        )
    return str(repo_url) if repo_url else f"https://huggingface.co/{clean_repo_id}"


def _resolve_source(source: str | Path, *, revision: str | None = None) -> Path:
    """Resolve a local path or Hugging Face Hub repo ID into a local file or directory."""
    path = Path(source).expanduser()
    if path.exists():
        return path
    text = str(source)
    has_drive = len(text) >= 2 and text[1] == ":" and text[0].isalpha()
    if text.startswith(("/", "./", "../", "~")) or has_drive or "\\" in text or "/" not in text:
        if "/" not in text and not text.startswith((".", "~")) and "\\" not in text:
            raise FileNotFoundError(
                f"Local checkpoint path does not exist and {source!r} is not a built-in "
                f"pretrained alias (available: {list_pretrained_models()})."
            )
        raise FileNotFoundError(f"Local checkpoint path does not exist: {source!r}")
    parts = text.split("/")
    if not all(parts):
        raise FileNotFoundError(f"Invalid checkpoint path or Hub repo ID: {source!r}")
    if len(parts) >= 3 and path.suffix.lower() in _LEGACY_PT_SUFFIXES:
        from huggingface_hub import hf_hub_download

        repo_id = "/".join(parts[:2])
        filename = "/".join(parts[2:])
        return Path(hf_hub_download(repo_id=repo_id, filename=filename, revision=revision))
    if len(parts) != 2:
        raise FileNotFoundError(
            f"Path {source!r} does not exist locally and is not a valid '<owner>/<repo>' Hub repo ID."
        )
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=text,
            revision=revision,
            allow_patterns=[CONFIG_FILENAME, WEIGHTS_FILENAME],
        )
    )


def _check_hub_format(bundle: Mapping[str, Any]) -> str:
    """Validate and return the format declared in `config.json`."""
    if "format" not in bundle:
        raise ValueError("config.json is missing required 'format' field.")
    fmt = str(bundle["format"])
    if fmt not in _KNOWN_HUB_FORMATS:
        raise ValueError(
            f"Unsupported hub format {fmt!r}; this version of CleanJepa reads "
            f"{sorted(_KNOWN_HUB_FORMATS)}. Upgrade CleanJepa to load it."
        )
    return fmt


def _build_jepa_from_config(
    cfg: Mapping[str, Any], state_dict: Mapping[str, torch.Tensor]
) -> nn.ModuleDict:
    """Rebuild a composite JEPA `nn.ModuleDict` from a `cleanjepa/v2` config and state_dict."""
    modules: dict[str, nn.Module] = {}
    if "encoder" not in cfg or not isinstance(cfg["encoder"], Mapping):
        raise ValueError("kind='jepa' bundle requires an 'encoder' config mapping.")
    modules["encoder"] = build_encoder(cfg["encoder"])
    if any(k.startswith("target_encoder.") for k in state_dict):
        target_cfg = cfg.get("target_encoder", cfg["encoder"])
        if not isinstance(target_cfg, Mapping):
            raise ValueError("kind='jepa' bundle 'target_encoder' config must be a mapping.")
        modules["target_encoder"] = build_encoder(target_cfg)
    if "predictor" in cfg and isinstance(cfg["predictor"], Mapping):
        if any(k.startswith("predictor.") for k in state_dict):
            modules["predictor"] = build_predictor(cfg["predictor"])
    return nn.ModuleDict(modules)


def load_world_model_for_eval(
    source: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[nn.Module, dict[str, Any], dict[str, torch.Tensor] | None]:
    """Load a world model from a `.pt` checkpoint or a `cleanjepa/v2` bundle.

    Args:
        source: A `train_wm.py`/`train_lewam.py` `.pt` checkpoint, a local `cleanjepa/v2`
            directory, or a Hub repo ID.
        device: Device for the model and the loaded tensors.

    Returns:
        `(model in eval mode, resolved training config, action_stats)`, where `action_stats`
        holds the (A_raw,) `mean` and `std` tensors planners use to undo action normalization,
        or None when the source has none.

    Raises:
        ValueError: The source is not a world model or its action statistics are malformed.
    """
    model, bundle = from_pretrained(source, device=device, return_config=True)
    if not isinstance(bundle, Mapping):
        raise ValueError(f"{source!r} did not load as a world-model bundle.")
    kind = bundle.get("kind")
    if kind not in (None, "world_model"):
        raise ValueError(f"{source!r} is a {kind!r} bundle, not a world model.")
    cfg = bundle.get("config") or bundle.get("args")
    if not isinstance(cfg, Mapping):
        raise ValueError(f"{source!r} has no resolved config.")
    stats = bundle.get("action_stats")
    if stats is None:
        metadata = bundle.get("metadata")
        if isinstance(metadata, Mapping):
            stats = metadata.get("action_stats")
    if stats is not None:
        if not isinstance(stats, Mapping) or not {"mean", "std"} <= set(stats):
            raise ValueError(f"{source!r} has malformed action_stats; expected 'mean' and 'std'.")
        stats = {key: torch.as_tensor(value, dtype=torch.float32) for key, value in stats.items()}
    return model, dict(cfg), stats


def from_pretrained(
    source: str | Path,
    *,
    device: torch.device | str = "cpu",
    revision: str | None = None,
    strict: bool = True,
    return_config: bool = False,
    cache_dir: str | Path | None = None,
    which: str | None = None,
) -> nn.Module | tuple[nn.Module, dict[str, Any]]:
    """Load a pretrained CleanJepa model from an official alias, local path, or Hub repo ID."""
    if (
        isinstance(source, str)
        and source in PRETRAINED_MODELS
        and not Path(source).expanduser().exists()
    ):
        model, bundle = load_official_alias(
            source, device=device, strict=strict, cache_dir=cache_dir, which=which
        )
        return (model, bundle) if return_config else model

    local = _resolve_source(source, revision=revision)

    # Legacy `.pt` checkpoint fallback via `cleanjepa.checkpoint.load_world_model`.
    if local.is_file():
        model, cfg, action_stats = load_world_model(local, device=device)
        if return_config:
            bundle: dict[str, Any] = {
                "format": CHECKPOINT_FORMAT,
                "kind": "world_model",
                "config": cfg,
                "action_stats": action_stats,
            }
            return model, bundle
        return model

    config_path = local / CONFIG_FILENAME
    weights_path = local / WEIGHTS_FILENAME
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing {CONFIG_FILENAME!r} in pretrained directory {local!r}.")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing {WEIGHTS_FILENAME!r} in pretrained directory {local!r}.")

    bundle = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(bundle, dict):
        raise ValueError(f"{CONFIG_FILENAME} must contain a JSON object.")
    fmt = _check_hub_format(bundle)

    from safetensors.torch import load_file

    # Load on CPU first for cross-backend safety (CPU/CUDA/MPS on PyTorch >= 2.1), then move.
    state_dict = load_file(str(weights_path), device="cpu")

    if fmt == CHECKPOINT_FORMAT:
        cfg = dict(bundle["args"])
        model_config = bundle.get("model_config")
        if isinstance(model_config, Mapping):
            cfg["model_config"] = model_config
            if model_config.get("arch") == "vjepa2_ac":
                cfg["arch"] = "vjepa2_ac"
        action_dim = infer_action_dim(cfg, state_dict, recorded=bundle.get("action_dim"))
        model = build_world_model(cfg, action_dim, device="cpu")
    else:
        kind = str(bundle.get("kind", ""))
        if kind not in VALID_KINDS:
            raise ValueError(f"Unknown model kind {kind!r}; expected one of {VALID_KINDS}.")
        cfg = bundle.get("config")
        if not isinstance(cfg, Mapping):
            raise ValueError("config.json 'config' field must be a JSON object.")
        if kind == "encoder":
            model = build_encoder(cfg)
        elif kind == "predictor":
            model = build_predictor(cfg)
        elif kind == "world_model":
            action_dim = infer_action_dim(cfg, state_dict, recorded=bundle.get("action_dim"))
            model = build_world_model(dict(cfg), action_dim, device="cpu")
        else:
            model = _build_jepa_from_config(cfg, state_dict)

    model.load_state_dict(state_dict, strict=strict)
    model = model.to(device)
    model.eval()
    return (model, bundle) if return_config else model
