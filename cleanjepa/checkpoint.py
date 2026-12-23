"""Rebuild world models (LeWM, DINO-WM, LpWM, token world models, INTACT, LeWAM) from training checkpoints.

A `recipes/train_wm.py` or `recipes/train_lewam.py` checkpoint is a dict saved with `torch.save`:

    {"format": "cleanjepa.wm/v1", "model": state_dict, "args": {flag: value},
     "action_stats": {"mean": (A_raw,), "std": (A_raw,)} or None, "data_fingerprint": ...,
     "provenance": ..., "args_resolved": True, "pixel_norm": "imagenet", "epoch": ...,
     "global_step": ..., optimizer state}

`args["arch"]` names the model: "jepa" (`JEPAWorldModel`, train_wm.py) or "lewam" (`LeWAM`,
train_lewam.py). Checkpoints written before the key existed are "jepa".

Checkpoints written before the format version existed have no "format" key and load as v1. A
checkpoint from a newer, unknown format is refused instead of being misread.

Settings that change computation without changing parameter shapes cannot be recovered from the
weights, so a missing setting falls back to the behavior of the code that wrote the checkpoint:
SiLU projector activation, joint (not factorized) predictor attention, and a projector. Synthetic
runs saved before `args_resolved` existed stored the unresolved image-size defaults (224, 14) but
trained at (56, 7).
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path

import torch

from cleanjepa.models import (
    ActionProposer,
    GoalValueCritic,
    HierarchicalLevel,
    HJEPAWorldModel,
    IntentActionActor,
    JEPAWorldModel,
    LeWAM,
    ViTEncoder,
    VJEPA2ACWorldModel,
    build_encoder,
    build_predictor,
)
from cleanjepa.regularizers import DSReg
from cleanjepa.training import strip_compile_prefix

CHECKPOINT_FORMAT = "cleanjepa.wm/v1"
VJEPA2AC_CHECKPOINT_FORMAT = "cleanjepa.vjepa2_ac/v1"
_KNOWN_FORMATS = {CHECKPOINT_FORMAT, VJEPA2AC_CHECKPOINT_FORMAT}
# The state_dict key whose input width is the action dimension, per architecture.
_ACTION_KEY = {
    "jepa": "action_encoder.net.0.weight",
    "lewam": "action_proj.weight",
    "hjepa": "level1.action_encoder.net.0.weight",
    "vjepa2_ac": "predictor.action_encoder.weight",
}
# Arguments build_world_model indexes, per architecture.
_REQUIRED_ARGS = {
    "jepa": ("embed_dim", "history_size", "rep", "head", "pred_depth", "pred_heads"),
    "lewam": (
        "embed_dim", "enc_depth", "enc_heads", "frameskip", "z_dim", "proj_hidden", "d_model", "n_heads", "depth",
        "dropout", "n_flow_steps", "num_actions_pred", "num_states_pred", "history_size", "goal_type",
        "action_head", "state_head", "flow_alpha_act", "flow_alpha_state",
    ),
    "hjepa": (
        "embed_dim", "history_size", "head", "pred_depth", "pred_heads", "num_levels", "strides", "windows",
        "upper_embed_dim", "upper_action_dim", "upper_encoder", "upper_pred_depth", "upper_pred_heads",
    ),
    "vjepa2_ac": (),
}  # fmt: skip


def arch_of(cfg: Mapping[str, object]) -> str:
    """The architecture a checkpoint's args describe; checkpoints from before `arch` existed are "jepa"."""
    arch = str(cfg.get("arch", "jepa"))
    if arch not in _ACTION_KEY:
        raise ValueError(f"Unknown arch={arch!r}; this version of CleanJepa builds {sorted(_ACTION_KEY)}.")
    return arch


def model_builder_action_dim(model: torch.nn.Module) -> int | None:
    """Action dimension argument expected by `build_world_model` for `model`.

    `LeWAM` takes the raw single-step action dim (`action_raw_dim`); all other world models take
    the per-model-step `action_dim`.
    """
    if isinstance(model, LeWAM):
        return int(model.action_raw_dim)
    action_dim = getattr(model, "action_dim", None)
    return int(action_dim) if action_dim is not None else None


def infer_action_dim(
    cfg: Mapping[str, object],
    state: Mapping[str, torch.Tensor],
    *,
    recorded: int | None = None,
) -> int:
    """Resolve `build_world_model`'s `action_dim` from a recorded value or legacy state_dict key."""
    if recorded is not None:
        return int(recorded)
    arch = arch_of(cfg)
    key = _ACTION_KEY[arch]
    if key not in state:
        raise ValueError(
            f"Cannot infer action_dim for arch={arch!r}: neither 'action_dim' nor {key!r} is present."
        )
    return int(state[key].shape[1])


def check_format(payload: dict) -> None:
    """Raise ValueError if `payload` declares a checkpoint format this version cannot read.

    A payload without a "format" key predates versioning and is read as `cleanjepa.wm/v1`.
    `cleanjepa.vjepa2_ac/v1` checkpoints are accepted and rebuilt as V-JEPA 2-AC world models.
    """
    fmt = payload.get("format", CHECKPOINT_FORMAT)
    if fmt not in _KNOWN_FORMATS:
        raise ValueError(
            f"Unsupported checkpoint format {fmt!r}; this version of CleanJepa reads {sorted(_KNOWN_FORMATS)}. "
            "Upgrade CleanJepa to load it."
        )


def _block_count(state: Mapping[str, torch.Tensor], prefix: str) -> int:
    """Number of transformer blocks in a state_dict, identified by their qkv weights."""
    return len({key.split(".")[2] for key in state if key.startswith(prefix) and key.endswith(".qkv.weight")})


def _infer_vjepa2ac_model_config(
    args: Mapping[str, object], state: Mapping[str, torch.Tensor], action_dim: int
) -> dict[str, object]:
    """Reconstruct the saved V-JEPA 2-AC encoder/predictor config for older checkpoints."""
    enc_kind = str(args.get("encoder", "vjepa"))
    img_size = int(args.get("img_size", 224))
    patch_size = int(args.get("patch_size", 14))
    if enc_kind == "dinov2":
        encoder_cfg: dict[str, object] = {
            "name": "dinov2",
            "dinov2_model": str(args.get("dinov2_model", "dinov2_vits14")),
            "img_size": img_size,
        }
        grid = img_size // 14
    elif enc_kind == "vit":
        weight = state.get("encoder.patch_embed.weight")
        if weight is not None:
            patch_size = int(weight.shape[-1])
            embed_dim = int(weight.shape[0])
        else:
            embed_dim = int(args.get("enc_dim", 192))
        encoder_cfg = {
            "name": "vit",
            "img_size": img_size,
            "patch_size": patch_size,
            "embed_dim": embed_dim,
            "depth": _block_count(state, "encoder.blocks.") or int(args.get("enc_depth", 6)),
            "heads": int(args.get("enc_heads", 3)),
            "use_cls_token": "encoder.cls_token" in state,
            "num_register_tokens": (
                int(state["encoder.register_tokens"].shape[1]) if "encoder.register_tokens" in state else 0
            ),
        }
        grid = img_size // patch_size
    else:
        weight = state.get("encoder.tubelet_embed.weight")
        if weight is not None:
            tubelet_size = int(weight.shape[2])
            patch_size = int(weight.shape[-1])
            embed_dim = int(weight.shape[0])
        else:
            tubelet_size = int(args.get("tubelet_size", 2))
            embed_dim = int(args.get("enc_dim", 192))
        encoder_cfg = {
            "name": "video_vit",
            "num_frames": tubelet_size,
            "img_size": img_size,
            "patch_size": patch_size,
            "tubelet_size": tubelet_size,
            "embed_dim": embed_dim,
            "depth": _block_count(state, "encoder.blocks.") or int(args.get("enc_depth", 6)),
            "heads": int(args.get("enc_heads", 3)),
            "pos_embed_type": "rope" if "encoder.pos_embed" not in state else "learned",
            "num_register_tokens": (
                int(state["encoder.register_tokens"].shape[1]) if "encoder.register_tokens" in state else 0
            ),
        }
        grid = img_size // patch_size
    pred_weight = state.get("predictor.predictor_embed.weight")
    predictor_cfg = {
        "name": "ac",
        "embed_dim": int(pred_weight.shape[1]) if pred_weight is not None else int(encoder_cfg["embed_dim"]),
        "action_dim": int(action_dim),
        "grid_size": [grid, grid],
        "state_dim": 0,
        "pred_dim": int(pred_weight.shape[0]) if pred_weight is not None else int(args.get("pred_dim", 1024)),
        "depth": _block_count(state, "predictor.blocks.") or int(args.get("pred_depth", 24)),
        "heads": int(args.get("pred_heads", 16)),
        "mlp_ratio": 4.0,
        "rope_layout": "interleaved",
    }
    return {
        "arch": "vjepa2_ac",
        "encoder": encoder_cfg,
        "predictor": predictor_cfg,
        "history_size": int(args.get("num_frames", 4)) - 1,
        "normalize_reps": not bool(args.get("no_normalize_reps", False)),
    }


def build_world_model(
    cfg: dict, action_dim: int, device: torch.device | str = "cpu"
) -> JEPAWorldModel | LeWAM | HJEPAWorldModel | VJEPA2ACWorldModel:
    """Build an untrained world model with the architecture that a training config describes.

    Args:
        cfg: Training arguments (`payload["args"]`), with resolved `img_size` and `patch_size`.
        action_dim: For "jepa", the model action dimension (raw action dim times frameskip); for
            "lewam", the raw action dimension of one environment step.
        device: Device for the parameters.

    Returns:
        JEPAWorldModel, LeWAM, HJEPAWorldModel, or VJEPA2ACWorldModel (per `cfg["arch"]`) in
        train mode.
    """
    img_size, patch_size = cfg.get("img_size", 224), cfg.get("patch_size", 14)
    arch = arch_of(cfg)
    if arch == "vjepa2_ac":
        model_config = cfg.get("model_config")
        if not isinstance(model_config, Mapping):
            raise ValueError("vjepa2_ac needs a 'model_config' mapping with encoder and predictor configs.")
        encoder_cfg = model_config.get("encoder")
        predictor_cfg = model_config.get("predictor")
        if not isinstance(encoder_cfg, Mapping) or not isinstance(predictor_cfg, Mapping):
            raise ValueError("vjepa2_ac model_config needs 'encoder' and 'predictor' mappings.")
        return VJEPA2ACWorldModel(
            build_encoder(dict(encoder_cfg)),
            build_predictor(dict(predictor_cfg)),
            history_size=int(model_config.get("history_size", int(cfg.get("num_frames", 2)) - 1)),
            normalize_reps=bool(model_config.get("normalize_reps", not cfg.get("no_normalize_reps", False))),
        ).to(device)
    if arch == "lewam":
        encoder = ViTEncoder(
            img_size=img_size, patch_size=patch_size, embed_dim=cfg["embed_dim"], depth=cfg["enc_depth"],
            heads=cfg["enc_heads"],
        )  # fmt: skip
        return LeWAM(
            encoder, action_dim, frameskip=cfg["frameskip"], z_dim=cfg["z_dim"], proj_hidden=cfg["proj_hidden"],
            d_model=cfg["d_model"], n_heads=cfg["n_heads"], depth=cfg["depth"], dropout=cfg["dropout"],
            n_flow_steps=cfg["n_flow_steps"], num_actions_pred=cfg["num_actions_pred"],
            num_states_pred=cfg["num_states_pred"], history_len=cfg["history_size"], goal_type=cfg["goal_type"],
            action_head=cfg["action_head"], state_head=cfg["state_head"], flow_alpha_act=cfg["flow_alpha_act"],
            flow_alpha_state=cfg["flow_alpha_state"],
        ).to(device)  # fmt: skip
    if arch == "hjepa":
        encoder = build_encoder({**cfg, "img_size": img_size, "patch_size": patch_size})
        state_dim = cfg.get("state_dim", cfg["embed_dim"])
        level1 = JEPAWorldModel(
            encoder=encoder,
            action_dim=action_dim,
            embed_dim=state_dim,
            history_size=cfg["history_size"],
            representation="cls",
            head_mode=cfg["head"],
            relu_out=(cfg.get("reg") == "rdmreg"),
            predictor_depth=cfg["pred_depth"],
            predictor_heads=cfg["pred_heads"],
            predictor_dim_head=int(cfg.get("pred_dim_head", 64)),
            predictor_mlp_dim=cfg.get("pred_mlp_dim", 2048),
            projector_hidden_dim=cfg.get("projector_hidden", 2048),
            projector_act=cfg.get("projector_act", "gelu"),
        )
        n_upper = int(cfg["num_levels"]) - 1
        strides = list(cfg["strides"])
        windows = list(cfg["windows"])
        upper_levels: list[HierarchicalLevel] = []
        prev_dim = state_dim
        for idx in range(n_upper):
            upper_dim = int(cfg["upper_embed_dim"])
            upper_levels.append(
                HierarchicalLevel(
                    input_dim=prev_dim,
                    embed_dim=upper_dim,
                    action_dim=int(cfg["upper_action_dim"]),
                    temporal_stride=int(strides[idx]),
                    temporal_window_size=int(windows[idx]),
                    history_size=int(cfg.get("upper_history_size", cfg["history_size"])),
                    encoder_type=str(cfg["upper_encoder"]),
                    encoder_hidden_dim=int(cfg.get("upper_encoder_hidden", 384)),
                    encoder_final_ln=bool(cfg.get("upper_encoder_final_ln", False)),
                    predictor_depth=int(cfg["upper_pred_depth"]),
                    predictor_heads=int(cfg["upper_pred_heads"]),
                    predictor_dim_head=int(cfg.get("pred_dim_head", 64)),
                    predictor_mlp_dim=int(cfg.get("upper_pred_mlp_dim", 2048)),
                    projector_hidden_dim=int(cfg.get("projector_hidden", 2048)),
                    projector_act=cfg.get("projector_act", "gelu"),
                    head_mode=cfg["head"],
                    action_encoder_dim=int(cfg.get("action_encoder_dim", 64)),
                    action_encoder_heads=int(cfg.get("action_encoder_heads", 2)),
                    action_encoder_layers=int(cfg.get("action_encoder_layers", 1)),
                    action_queue_size=int(cfg.get("action_queue_size", 4000)),
                )
            )
            prev_dim = upper_dim
        return HJEPAWorldModel(level1, upper_levels).to(device)
    encoder = build_encoder({**cfg, "img_size": img_size, "patch_size": patch_size})
    state_dim = cfg.get("state_dim", cfg["embed_dim"])
    intent_actor = None
    if cfg.get("intact", False):  # Checkpoints from before INTACT have no actor.
        intent_actor = IntentActionActor(
            state_dim, state_dim, action_dim, hidden_dim=cfg["intact_hidden"], depth=cfg["intact_depth"]
        )
    dsreg_head = None
    if cfg.get("dsreg", False):  # Checkpoints from before DSReg training have no head.
        dsreg_head = DSReg(
            state_dim, k=cfg["dsreg_k"], ridge=cfg["dsreg_ridge"], anchors=cfg["dsreg_anchors"],
            momentum=cfg["dsreg_momentum"],
        )  # fmt: skip
    goal_critic = action_proposer = None
    if cfg.get("playwm", False):  # Checkpoints from before PlayWM training have no critic/proposer.
        goal_critic = GoalValueCritic(
            state_dim, hidden_dim=cfg["playwm_hidden"], depth=cfg["playwm_depth"], gamma=cfg["playwm_gamma"]
        )
        action_proposer = ActionProposer(
            state_dim, action_dim, hidden_dim=cfg["playwm_hidden"], depth=cfg["playwm_depth"]
        )
    return JEPAWorldModel(
        encoder=encoder,
        action_dim=action_dim,
        embed_dim=state_dim,
        history_size=cfg["history_size"],
        representation=cfg["rep"],
        pool=cfg.get("pool", 2),
        head_mode=cfg["head"],
        relu_out=(cfg.get("reg") == "rdmreg"),
        predictor_depth=cfg["pred_depth"],
        predictor_heads=cfg["pred_heads"],
        # Joint and factorized predictors share identical state_dict keys and shapes, so a mismatch
        # here would load without error but run the wrong attention topology.
        factorized_predictor=cfg.get("factorized", False),
        use_projector=not cfg.get("no_projector", False),
        # Checkpoints from before this flag used SiLU; activations have no parameters to detect it.
        projector_act=cfg.get("projector_act", "silu"),
        intent_actor=intent_actor,
        dsreg_head=dsreg_head,
        goal_critic=goal_critic,
        action_proposer=action_proposer,
        # Checkpoints from before SplitJEPA training have one projector.
        split_invariant=cfg.get("split_invariant", 0),
        # Checkpoints from before Frozen Eyes have no compact adapter.
        frozen_eyes=cfg.get("frozen_eyes", False),
        frozen_readout=cfg.get("frozen_readout", "grid"),
        frozen_grid=cfg.get("frozen_grid", 2),
        frozen_adapter=cfg.get("frozen_adapter", "mlp"),
        frozen_adapter_hidden=cfg.get("frozen_adapter_hidden", 2048),
        predictor_head=cfg.get("predictor_head", "mlp"),
    ).to(device)


def resolve_config(payload: dict) -> dict:
    """Training arguments of a checkpoint, with the image sizes the run actually used."""
    cfg = dict(payload["args"])
    img_size, patch_size = cfg.get("img_size", 224), cfg.get("patch_size", 14)
    if cfg.get("synthetic") and not payload.get("args_resolved", False):
        # Older synthetic runs replaced these two default values without recording it.
        img_size = 56 if img_size == 224 else img_size
        patch_size = 7 if patch_size == 14 else patch_size
    cfg["img_size"], cfg["patch_size"] = img_size, patch_size
    return cfg


def load_world_model(
    path: str | Path, device: torch.device | str = "cpu"
) -> tuple[JEPAWorldModel | LeWAM | HJEPAWorldModel | VJEPA2ACWorldModel, dict, dict[str, torch.Tensor] | None]:
    """Rebuild a trained model from a `train_wm.py`, `train_lewam.py`, or `train_vjepa2_ac.py` checkpoint.

    Args:
        path: Checkpoint file.
        device: Device for the model and the loaded tensors.

    Returns:
        (model in eval mode, training args with resolved image sizes, action_stats). `action_stats`
        holds the `mean` and `std` (A_raw,) used to normalize training actions, or None for runs of the removed --synthetic flag
        runs and older checkpoints.
    """
    payload = torch.load(path, map_location=device)
    check_format(payload)
    cfg = resolve_config(payload)
    model_config = payload.get("model_config")
    if isinstance(model_config, Mapping):
        cfg["model_config"] = dict(model_config)
        if model_config.get("arch") == "vjepa2_ac":
            cfg["arch"] = "vjepa2_ac"
    if payload.get("format") == VJEPA2AC_CHECKPOINT_FORMAT:
        cfg["arch"] = "vjepa2_ac"
        if not isinstance(cfg.get("model_config"), Mapping):
            # Checkpoints saved before model_config was recorded still have the args and state shapes.
            action_dim = infer_action_dim(cfg, payload["model"], recorded=payload.get("action_dim"))
            cfg["model_config"] = _infer_vjepa2ac_model_config(cfg, payload["model"], action_dim)
    action_dim = infer_action_dim(cfg, payload["model"], recorded=payload.get("action_dim"))
    model = build_world_model(cfg, action_dim, device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, cfg, payload.get("action_stats")


def save_world_model(
    path: str | Path,
    model: torch.nn.Module,
    args: Mapping[str, object],
    action_stats: Mapping[str, torch.Tensor] | None = None,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    epoch: int = 0,
    global_step: int = 0,
    provenance: dict[str, object] | None = None,
    data_fingerprint: dict[str, object] | None = None,
    pixel_norm: str = "imagenet",
    extra: Mapping[str, object] | None = None,
) -> None:
    """Write a `cleanjepa.wm/v1` checkpoint that `load_world_model` can rebuild.

    `img_size`/`patch_size` are copied from the model's encoder (both `ViTEncoder` and
    `FrozenDINOv2Encoder` expose them), so the saved config records the sizes the run actually
    trained at even when `args` still holds unresolved defaults; `args_resolved` is set so
    `resolve_config` keeps them. The write is atomic (sibling temp file plus `os.replace`), so an
    interrupted save cannot truncate a previous `epoch_*.pt` resume point. Parameter names of
    `torch.compile`d submodules lose their `_orig_mod.` prefix, so the checkpoint loads into an
    uncompiled model. `extra` adds recipe state to the payload (e.g. `scheduler`, `scaler`,
    `steps_per_epoch`) and may not replace the keys above.

    Raises:
        ValueError: `args` lacks a key `build_world_model` indexes, or the state_dict has no
            `action_encoder.net.0.weight` ("lewam": `action_proj.weight`), where `load_world_model`
            reads the action dim from.
    """
    cfg = dict(args)
    encoder = getattr(model, "encoder", None)
    if hasattr(encoder, "img_size"):
        cfg["img_size"] = encoder.img_size
    if hasattr(encoder, "patch_size"):
        cfg["patch_size"] = encoder.patch_size
    arch = arch_of(cfg)
    required = _REQUIRED_ARGS[arch]
    if arch in ("jepa", "hjepa") and cfg.get("encoder", "vit") == "vit":
        required += ("enc_depth", "enc_heads")
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ValueError(f"args is missing the keys build_world_model indexes: {missing}.")
    # torch.compile wraps a submodule as `<name>._orig_mod`; load_world_model builds plain modules.
    state = strip_compile_prefix(model.state_dict())
    if _ACTION_KEY[arch] not in state:
        raise ValueError(
            f"model state_dict has no {_ACTION_KEY[arch]!r}; load_world_model reads the action dimension from that key."
        )
    action_dim = model_builder_action_dim(model)
    if action_dim is None:
        action_dim = infer_action_dim(cfg, state)
    payload = {
        "format": CHECKPOINT_FORMAT,
        "model": state,
        "args": cfg,
        "action_dim": action_dim,
        "action_stats": action_stats,
        "data_fingerprint": data_fingerprint,
        "provenance": provenance,
        "args_resolved": True,
        "pixel_norm": pixel_norm,
        "epoch": epoch,
        "global_step": global_step,
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    clash = sorted(set(extra or {}) & set(payload))
    if clash:
        raise ValueError(f"extra may not replace checkpoint keys {clash}.")
    payload.update(extra or {})
    _atomic_save(payload, Path(path))


# Everything load_world_model and the result provenance need; optimizer, scheduler, and scaler
# state exist only to resume training.
_INFERENCE_KEYS = (
    "format", "model", "args", "action_stats", "action_dim", "data_fingerprint", "provenance",
    "args_resolved", "pixel_norm", "epoch", "global_step", "model_config",
)  # fmt: skip


def export_world_model(src: str | Path, dst: str | Path) -> None:
    """Write an inference-only copy of a `cleanjepa.wm/v1` checkpoint.

    Keeps the weights, training args, action statistics, provenance, and dataset fingerprint, and
    drops the optimizer, scheduler, and scaler state, which is most of a training checkpoint's size.
    The copy loads with `load_world_model` on any device; it cannot resume training, and
    `train_wm.py --resume` refuses it.
    Tensors are moved to CPU and `_orig_mod.` prefixes from `torch.compile` are stripped, as in
    `save_world_model`.

    Args:
        src: Training checkpoint.
        dst: Output path; written atomically.

    Raises:
        ValueError: `src` is in an unknown checkpoint format.
    """
    _atomic_save(_inference_payload(src), Path(dst))


def _inference_payload(src: str | Path) -> dict:
    """The inference-only part of a checkpoint, with compile prefixes stripped and args resolved."""
    payload = torch.load(src, map_location="cpu")
    check_format(payload)
    out = {k: payload[k] for k in _INFERENCE_KEYS if k in payload}
    out["format"] = payload.get("format", CHECKPOINT_FORMAT)
    out["model"] = strip_compile_prefix(payload["model"])
    # Older checkpoints stored the unresolved synthetic image sizes; record the resolved ones.
    out["args"], out["args_resolved"] = resolve_config(payload), True
    return out


def export_world_model_safetensors(src: str | Path, dst: str | Path) -> None:
    """Write an inference bundle other runtimes can read: safetensors weights plus JSON config.

    The tensors are the same inference-only state as `export_world_model` (compiled prefixes
    stripped, optimizer and scaler dropped). `dst` is a directory that receives:

    - ``model.safetensors``: one tensor per parameter, standard safetensors;
    - ``config.json``: format, training args, resolved sizes, action statistics, provenance and
      the tensor names, so a non-PyTorch loader can rebuild the model without torch.

    Raises:
        ValueError: `src` is not a known checkpoint format.
    """
    from safetensors.torch import save_file

    out = _inference_payload(src)
    state: dict[str, torch.Tensor] = {}
    seen_storage: set[int] = set()
    for key, value in out["model"].items():
        tensor = value.detach().contiguous()
        ptr = tensor.untyped_storage().data_ptr()
        if ptr in seen_storage:
            tensor = tensor.clone()
        else:
            seen_storage.add(ptr)
        state[key] = tensor
    directory = Path(dst)
    directory.mkdir(parents=True, exist_ok=True)
    weights = directory / "model.safetensors"
    temp = weights.with_name(weights.name + ".tmp")
    try:
        save_file(state, temp, metadata={"format": str(out["format"])})
        os.replace(temp, weights)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise

    def plain(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().tolist()
        if isinstance(value, Mapping):
            return {key: plain(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(item) for item in value]
        return value

    config = {key: plain(value) for key, value in out.items() if key != "model"}
    config["tensors"] = {key: list(value.shape) for key, value in state.items()}
    cfg_path = directory / "config.json"
    cfg_tmp = cfg_path.with_name(cfg_path.name + ".tmp")
    try:
        cfg_tmp.write_text(json.dumps(config, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(cfg_tmp, cfg_path)
    except BaseException:
        cfg_tmp.unlink(missing_ok=True)
        raise


def _atomic_save(payload: dict, path: Path) -> None:
    """torch.save to a sibling temp file, then rename, so a crash never leaves a truncated file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # The temp name ends in ".tmp", so it never matches the `epoch_*.pt` glob prepare_save_dir uses.
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("wb") as f:
            torch.save(payload, f)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
