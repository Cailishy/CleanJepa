"""World-model YAML/preset/CLI configuration helpers shared by `recipes/train_wm.py`."""

from __future__ import annotations

import argparse
import copy
import sys
from collections.abc import Mapping, Sequence
from operator import attrgetter

from cleanjepa.configs.io import (
    apply_overrides,
    from_dict,
    load_config_mapping,
    set_values,
    to_dict,
)
from cleanjepa.configs.schema import WorldModelConfig

# Settings that may differ when resuming, because they do not change the experiment. The dataset file
# may move; its action statistics and number of steps per epoch are compared instead.
RESUME_FREE_ARGS = {
    "data", "num_workers", "compile", "save_dir", "resume", "log_every", "wandb", "wandb_project", "run_name",
    "deterministic", "val_batches", "preset", "config", "keep_last", "frozen_cache_dir",
}  # fmt: skip
# Values that checkpoints saved before these flags existed were trained with.
LEGACY_ARGS = {
    "factorized": False, "no_projector": False, "sigreg_quadrature": "hermite", "val_fraction": 0.0, "val_split_seed": 0,
    "val_group_key": "", "projector_act": "silu", "vicreg_std_correction": 0, "sadl_weight": 0.0, "intact": False,
    "intact_local_weight": 0.1, "intact_goal_weight": 0.05, "intact_mode": "goal_displacement", "intact_hidden": 1024,
    "intact_depth": 3, "dsreg": False, "dsreg_lr": 1e-2, "dsreg_k": 32, "dsreg_ridge": 1e-3, "dsreg_anchors": 256,
    "dsreg_obs_size": 16, "dsreg_momentum": 0.99, "dsreg_refit": 512, "dsreg_refit_steps": 1000, "dsreg_refit_restarts": 4,
    "splitjepa": False, "split_invariant": 0, "split_inv_weight": 1.0, "split_pair_key": "pos", "split_pair_axis": 0,
    "split_pair_bins": 0, "playwm": False, "playwm_gamma": 0.99, "playwm_tau": 0.5, "playwm_ema": 0.005,
    "playwm_beta": 10.0, "playwm_hidden": 512, "playwm_depth": 3, "playwm_lr": 3e-4,
    "frozen_eyes": False, "frozen_readout": "grid", "frozen_grid": 2, "frozen_adapter": "mlp",
    "frozen_adapter_hidden": 2048, "frozen_cache_dir": "", "predictor_head": "mlp",
    "rollout_steps": 0, "rollout_weight": 1.0,
}  # fmt: skip
# Settings that only matter for one regularizer.
REG_ARGS = {
    "sigreg_token_mode": "sigreg", "sigreg_quadrature": "sigreg", "rdm_p": "rdmreg", "rdm_mu": "rdmreg",
    "vicreg_std_correction": "vicreg",
}  # fmt: skip
DEFAULT_REG_WEIGHT = {"sigreg": 0.09, "rdmreg": 0.5, "vicreg": 0.09, "visreg": 0.5, "svreg": 0.5, "none": 0.0}
# Named flag defaults. `--preset` takes a comma-separated list applied left to right, and flags given on
# the command line override every preset. Method presets set the paper's model choices; `toy` sets the
# small sizes that suit the 16x16 toy square world (one model step per environment step).
PRESETS: dict[str, dict[str, object]] = {
    "lewm": {"rep": "cls", "head": "direct", "reg": "sigreg"},
    "lpwm": {"rep": "cls", "head": "direct", "reg": "rdmreg", "rdm_p": 1.0, "rdm_mu": 0.0},
    "vicreg": {"rep": "cls", "head": "direct", "reg": "vicreg"},
    "visreg": {"rep": "cls", "head": "direct", "reg": "visreg"},
    "svreg": {"rep": "cls", "head": "direct", "reg": "svreg"},
    "intact": {"rep": "cls", "head": "direct", "reg": "sigreg", "intact": True},
    "playwm": {"rep": "cls", "head": "direct", "reg": "sigreg", "playwm": True},
    # SplitJEPA's official representation loss uses VICReg with variance 1.0 and covariance 0.04.
    "splitjepa": {"rep": "cls", "head": "direct", "reg": "vicreg", "reg_weight": 0.04, "splitjepa": True},
    # Frozen Eyes: frozen DINOv2 + compact 2x2-grid adapter + linear predictor head + 5-step rollout.
    "frozen-eyes": {
        "encoder": "dinov2", "rep": "cls", "head": "direct", "frozen_eyes": True,
        "frozen_readout": "grid", "frozen_grid": 2, "frozen_adapter": "mlp",
        "predictor_head": "linear", "rollout_steps": 5, "reg": "sigreg",
        "embed_dim": 384, "state_dim": 192, "img_size": 224, "patch_size": 14,
    },
    # DINO-WM predicts raw frozen DINOv2 patch features, which cannot collapse: no projector or regularizer.
    "dino-wm": {
        "encoder": "dinov2", "rep": "patches", "pool": 1, "no_projector": True, "embed_dim": 384, "reg": "none",
        "img_size": 224, "patch_size": 14,
    },
    "toy": {
        "frameskip": 1, "history_size": 3, "img_size": 16, "patch_size": 4, "embed_dim": 64, "enc_depth": 4,
        "enc_heads": 4, "pred_depth": 2, "pred_heads": 4, "lr": 3e-4,
    },
}  # fmt: skip

# Choice fields are validated after parsing too: YAML and dotted overrides produce defaults, which
# argparse does not check against `choices`, and an unknown regularizer would silently disable it.
WM_CHOICES: dict[str, tuple[object, ...]] = {
    "rep": ("cls", "patches"),
    "head": ("direct", "residual"),
    "projector_act": ("gelu", "silu"),
    "reg": ("sigreg", "rdmreg", "vicreg", "visreg", "svreg", "none"),
    "sigreg_token_mode": ("framemean", "per_position"),
    "sigreg_quadrature": ("trapezoid", "hermite"),
    "vicreg_std_correction": (0, 1),
    "amp": ("none", "bf16", "fp16"),
    "compile": ("none", "default", "reduce-overhead"),
    "intact_mode": ("goal_displacement", "waypoint"),
    "frozen_readout": ("cls", "mean", "grid"),
    "frozen_adapter": ("linear", "mlp"),
    "predictor_head": ("mlp", "linear"),
}

# Dotted `WorldModelConfig` paths for the legacy flat flags. The flat names stay because
# `cleanjepa.wm/v1` checkpoints, every eval recipe, and the documented commands read them.
WM_LEGACY_FIELDS: dict[str, str] = {
    "encoder.name": "encoder",
    "encoder.img_size": "img_size",
    "encoder.patch_size": "patch_size",
    "encoder.embed_dim": "embed_dim",
    "encoder.depth": "enc_depth",
    "encoder.heads": "enc_heads",
    "encoder.dinov2_model": "dinov2_model",
    "encoder.modules": "encoder_module",
    "predictor.depth": "pred_depth",
    "predictor.heads": "pred_heads",
    "predictor.factorized": "factorized",
    "model.rep": "rep",
    "model.state_dim": "state_dim",
    "model.pool": "pool",
    "model.head": "head",
    "model.projector_act": "projector_act",
    "model.no_projector": "no_projector",
    "model.frozen_eyes": "frozen_eyes",
    "model.frozen_readout": "frozen_readout",
    "model.frozen_grid": "frozen_grid",
    "model.frozen_adapter": "frozen_adapter",
    "model.frozen_adapter_hidden": "frozen_adapter_hidden",
    "model.frozen_cache_dir": "frozen_cache_dir",
    "model.predictor_head": "predictor_head",
    "model.rollout_steps": "rollout_steps",
    "model.rollout_weight": "rollout_weight",
    "objective.name": "reg",
    "objective.weight": "reg_weight",
    "objective.sigreg_token_mode": "sigreg_token_mode",
    "objective.sigreg_quadrature": "sigreg_quadrature",
    "objective.rdm_p": "rdm_p",
    "objective.rdm_mu": "rdm_mu",
    "objective.vicreg_std_correction": "vicreg_std_correction",
    "optim.lr": "lr",
    "optim.weight_decay": "weight_decay",
    "optim.grad_clip": "grad_clip",
    "data.path": "data",
    "data.batch_size": "batch_size",
    "data.num_workers": "num_workers",
    "data.frameskip": "frameskip",
    "data.history_size": "history_size",
    "data.val_fraction": "val_fraction",
    "data.val_split_seed": "val_split_seed",
    "data.val_group_key": "val_group_key",
    "data.val_batches": "val_batches",
    "system.amp": "amp",
    "system.compile": "compile",
    "system.seed": "seed",
    "system.deterministic": "deterministic",
    "intact.enabled": "intact",
    "intact.local_weight": "intact_local_weight",
    "intact.goal_weight": "intact_goal_weight",
    "intact.mode": "intact_mode",
    "intact.hidden": "intact_hidden",
    "intact.depth": "intact_depth",
    "dsreg.enabled": "dsreg",
    "dsreg.lr": "dsreg_lr",
    "dsreg.k": "dsreg_k",
    "dsreg.ridge": "dsreg_ridge",
    "dsreg.anchors": "dsreg_anchors",
    "dsreg.obs_size": "dsreg_obs_size",
    "dsreg.momentum": "dsreg_momentum",
    "dsreg.refit": "dsreg_refit",
    "dsreg.refit_steps": "dsreg_refit_steps",
    "dsreg.refit_restarts": "dsreg_refit_restarts",
    "splitjepa.enabled": "splitjepa",
    "splitjepa.invariant": "split_invariant",
    "splitjepa.inv_weight": "split_inv_weight",
    "splitjepa.pair_key": "split_pair_key",
    "splitjepa.pair_axis": "split_pair_axis",
    "splitjepa.pair_bins": "split_pair_bins",
    "playwm.enabled": "playwm",
    "playwm.gamma": "playwm_gamma",
    "playwm.tau": "playwm_tau",
    "playwm.ema": "playwm_ema",
    "playwm.beta": "playwm_beta",
    "playwm.hidden": "playwm_hidden",
    "playwm.depth": "playwm_depth",
    "playwm.lr": "playwm_lr",
    "sadl_weight": "sadl_weight",
    "epochs": "epochs",
    "save_dir": "save_dir",
    "resume": "resume",
    "log_every": "log_every",
    "keep_last": "keep_last",
    "wandb": "wandb",
    "wandb_project": "wandb_project",
    "run_name": "run_name",
}


def resolve_presets(names: str) -> dict[str, object]:
    """Merge the comma-separated presets in `names`, later presets overriding earlier ones."""
    merged: dict[str, object] = {}
    for name in filter(None, (n.strip() for n in names.split(","))):
        if name not in PRESETS:
            raise ValueError(f"Unknown preset {name!r}; choose from {sorted(PRESETS)}.")
        merged.update(PRESETS[name])
    return merged


def legacy_args(cfg: WorldModelConfig) -> dict[str, object]:
    """Flat train_wm flag dict of a typed config (the command line and v1 checkpoint shape)."""
    return {flag: copy.deepcopy(attrgetter(path)(cfg)) for path, flag in WM_LEGACY_FIELDS.items()}


def apply_legacy_args(cfg: WorldModelConfig, flat: Mapping[str, object]) -> WorldModelConfig:
    """Set the legacy flat flags present in `flat` on a copy of `cfg`, rejecting unknown names."""
    unknown = sorted(set(flat) - set(WM_LEGACY_FIELDS.values()))
    if unknown:
        raise ValueError(
            f"Unknown world-model setting(s): {', '.join(unknown)}. "
            f"Valid settings: {', '.join(sorted(WM_LEGACY_FIELDS.values()))}."
        )
    values = {path: flat[flag] for path, flag in WM_LEGACY_FIELDS.items() if flag in flat}
    return set_values(cfg, values)


def _merge_mapping(base: Mapping[str, object], override: Mapping[str, object]) -> dict[str, object]:
    """Deep-merge a YAML mapping over a config dict, keeping unmentioned keys from `base`."""
    merged = dict(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            merged[key] = _merge_mapping(current, value)
        else:
            merged[key] = value
    return merged


def _split_config_args(tokens: Sequence[str]) -> tuple[str | None, str | None, list[str], list[str]]:
    """Separate `--config`, `--preset`, and dotted overrides from the legacy flags."""
    config_path = preset = None
    overrides: list[str] = []
    rest: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--config" or tok.startswith("--config="):
            if tok == "--config":
                if i + 1 >= len(tokens):
                    raise ValueError("--config requires a file path")
                config_path = tokens[i + 1]
                rest.extend(tokens[i : i + 2])
                i += 2
            else:
                config_path = tok.split("=", 1)[1]
                rest.append(tok)
                i += 1
            continue
        if tok == "--preset" or tok.startswith("--preset="):
            if tok == "--preset":
                if i + 1 < len(tokens):
                    preset = tokens[i + 1]
                rest.extend(tokens[i : i + 2])
                i += 2
            else:
                preset = tok.split("=", 1)[1]
                rest.append(tok)
                i += 1
            continue
        if tok == "--set" or tok.startswith("--set="):
            if tok == "--set":
                if i + 1 >= len(tokens):
                    raise ValueError("--set requires a key=value argument")
                overrides.append(tokens[i + 1])
                i += 2
            else:
                overrides.append(tok.split("=", 1)[1])
                i += 1
            continue
        if tok.startswith("--no-") and "." in tok[5:]:
            overrides.append(f"{tok[5:].replace('-', '_')}=false")
            i += 1
            continue
        if tok.startswith("--") and "." in tok[2:].split("=", 1)[0]:
            body = tok[2:]
            if "=" in body:
                key, value = body.split("=", 1)
                overrides.append(f"{key.replace('-', '_')}={value}")
                i += 1
            elif i + 1 >= len(tokens) or tokens[i + 1].startswith("--"):
                overrides.append(f"{body.replace('-', '_')}=true")
                i += 1
            else:
                overrides.append(f"{body.replace('-', '_')}={tokens[i + 1]}")
                i += 2
            continue
        rest.append(tok)
        i += 1
    return config_path, preset, overrides, rest


def _typed_config(config_path: str | None, preset: str | None, overrides: Sequence[str]) -> WorldModelConfig:
    """Build the typed config: defaults, then presets, then YAML, then dotted overrides."""
    flat = legacy_args(WorldModelConfig())
    if preset:
        flat.update(resolve_presets(preset))
    cfg = apply_legacy_args(WorldModelConfig(), flat)
    if config_path:
        cfg = from_dict(WorldModelConfig, _merge_mapping(to_dict(cfg), load_config_mapping(config_path)))
    return apply_overrides(cfg, overrides) if overrides else cfg


def parse_wm_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse `recipes/train_wm.py` CLI arguments combining YAML configs, presets, and flat flags."""
    tokens = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description="Train a composable JEPA World Model.")
    p.add_argument("--config", type=str, default=None,
                   help="YAML/JSON WorldModelConfig preset; dotted flags override it and --preset.")  # fmt: skip
    p.add_argument("--preset", type=str, default=None, help=f"Comma-separated flag presets: {', '.join(PRESETS)}.")
    # Defaults of the flat flags come from `WorldModelConfig` (after presets, YAML, and dotted overrides)
    # through `set_defaults` below, so the flags declare only their type, choices, and help text.
    # Data
    p.add_argument("--data", type=str,
                   help="HDF5 trajectory file: a local path or <owner>/<repo>/<file> of a Hugging Face dataset.")
    p.add_argument("--img-size", type=int)
    p.add_argument("--patch-size", type=int)
    p.add_argument("--history-size", type=int)
    p.add_argument("--frameskip", type=int)
    p.add_argument("--val-fraction", type=float,
                   help="Share of episodes (or of --val-group-key groups) held out for validation (0 = none).")  # fmt: skip
    p.add_argument("--val-split-seed", type=int, help="Fixes which episodes are held out, independent of --seed.")
    p.add_argument("--val-group-key", type=str,
                   help="Hold out whole groups of episodes that start alike in this column (e.g. state, for the "
                        "replays of one demonstration in LeWM's Push-T file); empty: every episode alone.")  # fmt: skip
    p.add_argument("--val-batches", type=int, help="Validation batches evaluated after each epoch.")
    # Architecture / composition
    p.add_argument(
        "--encoder",
        help="Trainable ViT (vit), frozen DINOv2 (dinov2), or a registered name (see --encoder-module).",
    )
    p.add_argument(
        "--encoder-module", action="append", metavar="MODULE",
        help="Import MODULE before building the model, for an encoder it registers with register_encoder (repeatable).",
    )  # fmt: skip
    p.add_argument("--dinov2-model", type=str)
    p.add_argument("--rep", choices=WM_CHOICES["rep"])
    p.add_argument("--state-dim", type=int,
                   help="Compact world-model state width (default: --embed-dim; Frozen Eyes uses 192).")  # fmt: skip
    p.add_argument("--pool", type=int, help="Spatial avg-pool factor when --rep patches.")
    p.add_argument("--head", choices=WM_CHOICES["head"])
    p.add_argument("--embed-dim", type=int)
    p.add_argument("--projector-act", choices=WM_CHOICES["projector_act"], help="Projector MLP activation (LeWM: gelu).")
    p.add_argument("--no-projector", action="store_true", help="Predict raw encoder features (needs --embed-dim to match the encoder).")
    p.add_argument("--enc-depth", type=int)
    p.add_argument("--enc-heads", type=int)
    p.add_argument("--pred-depth", type=int)
    p.add_argument("--pred-heads", type=int)
    p.add_argument("--factorized", action="store_true", help="Use factorized space-time attention in TokenPredictor.")
    p.add_argument("--frozen-eyes", action="store_true",
                   help="Frozen Eyes compact adapter over a frozen encoder (arXiv:2612.06637).")  # fmt: skip
    p.add_argument("--frozen-readout", choices=WM_CHOICES["frozen_readout"],
                   help="Frozen-eyes readout: CLS, mean patch tokens, or a g x g grid.")  # fmt: skip
    p.add_argument("--frozen-grid", type=int, help="g for the --frozen-readout grid (default 2).")
    p.add_argument("--frozen-adapter", choices=WM_CHOICES["frozen_adapter"],
                   help="Frozen-eyes adapter: linear affine map or affine + residual MLP.")  # fmt: skip
    p.add_argument("--frozen-adapter-hidden", type=int, help="Residual MLP hidden width.")
    p.add_argument("--frozen-cache-dir", type=str,
                   help="Optional directory for cached frozen-encoder readouts (needs --frozen-eyes).")  # fmt: skip
    p.add_argument("--predictor-head", choices=WM_CHOICES["predictor_head"],
                   help="Predictor output head: MLP (default) or linear (Frozen Eyes).")  # fmt: skip
    p.add_argument("--rollout-steps", type=int,
                   help="Autoregressive rollout loss steps (0 disables; Frozen Eyes uses 5).")  # fmt: skip
    p.add_argument("--rollout-weight", type=float, help="Weight of the rollout loss.")
    # Regularizers
    p.add_argument("--reg", choices=WM_CHOICES["reg"])
    p.add_argument("--reg-weight", type=float, help=f"Default per regularizer: {DEFAULT_REG_WEIGHT}.")
    p.add_argument("--sigreg-token-mode", choices=WM_CHOICES["sigreg_token_mode"])
    p.add_argument("--sigreg-quadrature", choices=WM_CHOICES["sigreg_quadrature"])
    p.add_argument("--rdm-p", type=float, help="RDMReg target shape: 1 = rectified Laplace (LpWM), 2 = Gaussian.")
    p.add_argument("--rdm-mu", type=float, help="RDMReg target mean before rectification.")
    p.add_argument("--vicreg-std-correction", type=int, choices=WM_CHOICES["vicreg_std_correction"], help="VICReg std: 1 = unbiased (official), 0 = biased.")
    p.add_argument("--sadl-weight", type=float,
                   help="Weight of the SADL bridge on the encoder features (0 = off; official 0.01). Needs --reg sigreg, --rep cls, and a projector.")
    # INTACT actor
    p.add_argument("--intact", action="store_true", help="Train INTACT's intent-to-action actor with the world model.")
    p.add_argument("--intact-local-weight", type=float, help="Weight of the local (observed) intent NLL.")
    p.add_argument("--intact-goal-weight", type=float, help="Weight of the goal intent NLL.")
    p.add_argument("--intact-mode", choices=WM_CHOICES["intact_mode"])
    p.add_argument("--intact-hidden", type=int, help="Actor MLP width.")
    p.add_argument("--intact-depth", type=int, help="Actor hidden layers.")
    # DSReg rotation head
    p.add_argument("--dsreg", action="store_true", help="Train the DSReg rotation head alongside the encoder (no encoder gradient).")
    p.add_argument("--dsreg-lr", type=float, help="Adam learning rate of the rotation head.")
    p.add_argument("--dsreg-k", type=int, help="Nearest neighbours per local Jacobian.")
    p.add_argument("--dsreg-ridge", type=float, help="Ridge penalty of the local regressions.")
    p.add_argument("--dsreg-anchors", type=int, help="Most anchors per batch (0 = every frame).")
    p.add_argument("--dsreg-obs-size", type=int, help="Frames are average-pooled to this size as DSReg's observations.")
    p.add_argument("--dsreg-momentum", type=float, help="Running-average momentum of the head's whitening.")
    p.add_argument("--dsreg-refit", type=int, help="Training frames of the final post-hoc refit (0 = no refit).")
    p.add_argument("--dsreg-refit-steps", type=int, help="Adam steps per restart of the refit (post-hoc default: 3000).")
    p.add_argument("--dsreg-refit-restarts", type=int,
                   help="Restarts of the refit, the trained rotation first (post-hoc default: 12).")
    # SplitJEPA heads
    p.add_argument("--splitjepa", action="store_true", help="Train SplitJEPA's invariant and variant heads on matched pairs.")
    p.add_argument("--split-invariant", type=int, help="d_H, invariant block width (default: half of --embed-dim).")
    p.add_argument("--split-inv-weight", type=float, help="Weight of MSE(z_H(a), z_H(b)) on matched pairs.")
    p.add_argument("--split-pair-key", type=str, help="Per-frame label in the data file that pairs share.")
    p.add_argument("--split-pair-axis", type=int, help="Label column the pairs share (toy: 0 = column x, 1 = row y).")
    p.add_argument("--split-pair-bins", type=int, help="Label bins over [0, 1] (0 = the toy file's size/square attributes, or integer labels by value).")
    # PlayWM critic and proposer heads
    p.add_argument("--playwm", action="store_true", help="Train PlayWM's GCIVL steps-to-goal critic and AWR proposer on detached latents.")
    p.add_argument("--playwm-gamma", type=float, help="GCIVL discount factor in (0, 1).")
    p.add_argument("--playwm-tau", type=float, help="GCIVL expectile parameter in (0, 1).")
    p.add_argument("--playwm-ema", type=float, help="EMA target update rate for the critic in (0, 1].")
    p.add_argument("--playwm-beta", type=float, help="AWR inverse temperature for the action proposer.")
    p.add_argument("--playwm-hidden", type=int, help="Critic and proposer MLP width.")
    p.add_argument("--playwm-depth", type=int, help="Critic and proposer MLP hidden layers.")
    p.add_argument("--playwm-lr", type=float, help="Adam learning rate for the critic and proposer heads.")
    # Optimization & runtime
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--weight-decay", type=float)
    p.add_argument("--grad-clip", type=float)
    p.add_argument("--amp", choices=WM_CHOICES["amp"], help="Mixed-precision mode.")
    p.add_argument("--compile", choices=WM_CHOICES["compile"], help="Optional torch.compile mode.")
    p.add_argument("--seed", type=int)
    p.add_argument("--deterministic", action="store_true", help="Bit-reproducible GPU runs where possible (slower).")
    p.add_argument("--num-workers", type=int)
    # Checkpointing & logging
    p.add_argument("--save-dir", type=str, help="Directory for checkpoints and metrics.jsonl.")
    p.add_argument("--resume", type=str, help="Checkpoint path to resume training from.")
    p.add_argument(
        "--keep-last",
        type=int,
        help="Keep only the newest N epoch_*.pt checkpoints (0 keeps every epoch).",
    )
    p.add_argument("--log-every", type=int)
    p.add_argument("--wandb", action="store_true", help="Log metrics to Weights & Biases (requires `wandb`).")
    p.add_argument("--wandb-project", type=str)
    p.add_argument("--run-name", type=str)
    try:
        config_path, preset, overrides, tokens = _split_config_args(tokens)
        cfg = _typed_config(config_path, preset, overrides)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    p.set_defaults(**legacy_args(cfg))
    args = p.parse_args(tokens)
    if not args.data:
        p.error("--data is required: pass an HDF5 trajectory file or set data.path in --config.")
    for name, choices in WM_CHOICES.items():
        value = getattr(args, name)
        if value not in choices:
            p.error(f"--{name.replace('_', '-')} must be one of {list(choices)}, got {value!r}.")

    # Resolve defaults here so that checkpoints record the values that were actually used.
    if args.state_dim is None:
        args.state_dim = args.embed_dim
    if args.state_dim < 1:
        p.error("--state-dim must be >= 1.")
    if args.reg_weight is None:
        args.reg_weight = DEFAULT_REG_WEIGHT[args.reg]
    if args.sadl_weight < 0:
        p.error("--sadl-weight must be non-negative.")
    if args.sadl_weight > 0 and (args.reg != "sigreg" or args.rep != "cls" or args.no_projector):
        p.error("--sadl-weight needs --reg sigreg, --rep cls, and a projector.")
    if args.intact and args.rep != "cls":
        p.error("--intact needs --rep cls: the actor acts on one latent per frame.")
    if args.dsreg:
        if args.rep != "cls":
            p.error("--dsreg needs --rep cls: the head rotates one latent per frame.")
        if min(args.dsreg_k, args.dsreg_obs_size, args.dsreg_refit_restarts) < 1 or min(args.dsreg_anchors, args.dsreg_refit, args.dsreg_refit_steps) < 0:
            p.error("--dsreg-k, --dsreg-obs-size, and --dsreg-refit-restarts must be >= 1; the other --dsreg counts >= 0.")
        if not 0.0 <= args.dsreg_momentum < 1.0:
            p.error("--dsreg-momentum must be in [0, 1).")
    if args.splitjepa:
        if args.rep != "cls" or args.no_projector or args.reg == "rdmreg":
            p.error("--splitjepa needs --rep cls, a projector, and no rdmreg: the heads split one projected latent per frame.")
        if args.split_invariant is None:
            args.split_invariant = args.state_dim // 2
        if not 0 < args.split_invariant < args.state_dim:
            p.error(f"--split-invariant must be in [1, {args.state_dim - 1}].")
        if args.sadl_weight > 0:
            p.error("--splitjepa cannot be combined with --sadl-weight: the matched frames have no encoder features in SADL's batch.")
        if args.split_inv_weight < 0 or args.split_pair_bins < 0:
            p.error("--split-inv-weight and --split-pair-bins must be non-negative.")
    else:
        args.split_invariant = 0
    if args.playwm:
        if args.rep != "cls":
            p.error("--playwm needs --rep cls: the critic and proposer act on one latent per frame.")
        if not (0.0 < args.playwm_gamma < 1.0) or not (0.0 < args.playwm_tau < 1.0) or not (0.0 < args.playwm_ema <= 1.0):
            p.error("--playwm-gamma and --playwm-tau must be in (0, 1), and --playwm-ema in (0, 1].")
        if args.playwm_beta <= 0.0 or args.playwm_lr <= 0.0 or min(args.playwm_hidden, args.playwm_depth) < 1:
            p.error("--playwm-beta and --playwm-lr must be > 0, and --playwm-hidden / --playwm-depth >= 1.")
    if args.rollout_steps < 0 or args.rollout_weight < 0:
        p.error("--rollout-steps and --rollout-weight must be non-negative.")
    if args.frozen_eyes:
        if args.rep != "cls" or args.no_projector:
            p.error("--frozen-eyes needs --rep cls and a projector: the adapter produces one compact state per frame.")
        if args.sadl_weight > 0:
            p.error("--frozen-eyes cannot be combined with --sadl-weight: SADL expects token features.")
        if args.splitjepa:
            p.error("--frozen-eyes cannot be combined with --splitjepa.")
        if args.frozen_grid < 1 or args.frozen_adapter_hidden < 1:
            p.error("--frozen-grid and --frozen-adapter-hidden must be >= 1.")
    elif args.frozen_cache_dir:
        p.error("--frozen-cache-dir needs --frozen-eyes: only a frozen encoder's readout is cacheable.")
    return args
