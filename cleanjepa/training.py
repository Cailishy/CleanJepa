"""Plain helper functions for training recipes: resume checks, run directories, seeding, schedules.

These are the pieces every training recipe repeats around its loop. They are free functions, not a
trainer: each recipe still writes its own loop (`loss.backward()`, `optimizer.step()`), checkpoint
dict, and validation, and calls these where it needs them.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Iterable, Mapping
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

import torch
from torch import nn

from cleanjepa.provenance import file_fingerprint

NOT_RECORDED = "<not recorded>"

# Dotted config keys that do not change experiment semantics across resume in pretrain recipes.
PRETRAIN_RESUME_FREE_KEYS: frozenset[str] = frozenset(
    {
        "resume",
        "save_dir",
        "log_every",
        "log_diagnostics",
        "eval_every",
        "keep_last",
        "data.path",
        "data.num_workers",
        "system.compile",
        "system.device",
        "encoder.extra.grad_checkpointing",
        "encoder.extra.grad_checkpointing_every_n",
        "encoder.extra.dist_strategy",
    }
)

# Additional dotted keys allowed to change on WSD stage-1 -> stage-2 cooldown resume.
WSD_COOLDOWN_FREE_KEYS: frozenset[str] = frozenset(
    {
        "epochs",
        "optim.min_lr",
        "objective.extra.wsd_cooldown",
        "objective.extra.wsd_decay_frac",
        "objective.extra.wsd_decay_type",
    }
)


def strip_compile_prefix(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip `torch.compile` `_orig_mod.` prefixes from state dict keys."""
    return {
        k.replace("._orig_mod.", ".").removeprefix("_orig_mod."): v for k, v in state.items()
    }


def json_safe(value: Any) -> Any:
    """Recursively convert `Path`, `Tensor`, and tuple values into JSON-serializable Python types."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def validate_pretrain_config(cfg: Any) -> None:
    """Validate common pretraining hyperparameters (epochs, batch size, optimizer, LR/WSD schedule)."""
    if cfg.epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {cfg.epochs}")
    if cfg.data.batch_size < 1:
        raise ValueError(f"data.batch_size must be >= 1, got {cfg.data.batch_size}")
    if cfg.optim.lr <= 0:
        raise ValueError(f"optim.lr must be > 0, got {cfg.optim.lr}")
    if getattr(cfg.system, "amp", "none") not in ("none", "bf16", "fp16", "fp8"):
        raise ValueError(
            f"Unsupported system.amp {cfg.system.amp!r}; expected 'none', 'bf16', 'fp16', or 'fp8'."
        )
    fp8_recipe = getattr(cfg.system, "fp8_recipe", "tensorwise")
    if fp8_recipe not in ("tensorwise", "rowwise", "rowwise_with_gw_hp"):
        raise ValueError(
            f"Unsupported system.fp8_recipe {fp8_recipe!r}; expected 'tensorwise', 'rowwise', "
            "or 'rowwise_with_gw_hp'."
        )
    if cfg.optim.optimizer not in ("adamw", "muon", "lars"):
        raise ValueError(
            f"Unsupported optimizer {cfg.optim.optimizer!r}; expected 'adamw', 'muon', or 'lars'."
        )
    if cfg.optim.schedule not in ("cosine", "wsd", "constant"):
        raise ValueError(
            f"Unsupported schedule {cfg.optim.schedule!r}; expected 'cosine', 'wsd', or 'constant'."
        )
    if cfg.optim.schedule == "wsd":
        decay_frac = float(cfg.objective.extra.get("wsd_decay_frac", 0.2))
        if not 0.0 <= decay_frac <= 1.0:
            raise ValueError(f"objective.extra.wsd_decay_frac must be in [0, 1], got {decay_frac}")
        decay_type = str(cfg.objective.extra.get("wsd_decay_type", "cosine"))
        if decay_type not in ("cosine", "linear", "sqrt"):
            raise ValueError(
                f"Unsupported wsd_decay_type {decay_type!r}; use 'cosine', 'linear', or 'sqrt'."
            )
        if bool(cfg.objective.extra.get("wsd_cooldown", False)) and cfg.resume is None:
            raise ValueError("objective.extra.wsd_cooldown=true requires --resume <checkpoint>.")
    elif bool(cfg.objective.extra.get("wsd_cooldown", False)):
        raise ValueError("objective.extra.wsd_cooldown=true requires optim.schedule='wsd'.")


def validate_pretrain_resume(
    ckpt: Mapping[str, Any],
    cfg: Any,
    expected_format: str,
    ignore_keys: set[str] | frozenset[str],
    *,
    is_wsd_cooldown: bool = False,
    saved_config: Mapping[str, Any] | None = None,
    dataset_fingerprint: Mapping[str, object] | None = None,
) -> tuple[int, int, int | None]:
    """Validate a pretraining checkpoint before resuming and return `(start_epoch, global_step, wsd_start)`.

    When `dataset_fingerprint` is provided and `ckpt["provenance"]["dataset_fingerprint"]` is
    recorded, refuses to resume if the fingerprint differs (allowing relocated `data.path` values
    with identical contents while preserving legacy checkpoints without a recorded fingerprint).
    """
    from cleanjepa.configs import config_mismatches

    if ckpt.get("format") != expected_format:
        raise SystemExit(
            f"--resume checkpoint format mismatch ({ckpt.get('format')!r} vs {expected_format!r})."
        )
    keys = ignore_keys | WSD_COOLDOWN_FREE_KEYS if is_wsd_cooldown else ignore_keys
    # Checkpoints saved before `system.fp8_recipe` existed used the default `"tensorwise"`.
    saved = dict(ckpt["config"] if saved_config is None else saved_config)
    sys_cfg = dict(saved.get("system", {}))
    sys_cfg.setdefault("fp8_recipe", "tensorwise")
    saved["system"] = sys_cfg
    mismatches = config_mismatches(saved, cfg, ignore=keys)
    if mismatches:
        details = ", ".join(f"{k}: {old!r} -> {new!r}" for k, (old, new) in mismatches.items())
        raise SystemExit(
            f"--resume config mismatch ({details}); start a new run to change settings."
        )
    provenance = ckpt.get("provenance")
    saved_fp = provenance.get("dataset_fingerprint") if isinstance(provenance, Mapping) else None
    if (
        saved_fp is not None
        and dataset_fingerprint is not None
        and saved_fp != dataset_fingerprint
    ):
        raise SystemExit(
            "--resume dataset mismatch "
            f"(checkpoint {saved_fp!r} vs current {dataset_fingerprint!r}); "
            "start a new run to change datasets."
        )
    if is_wsd_cooldown and int(ckpt["epoch"]) >= cfg.epochs:
        raise SystemExit(
            f"WSD cooldown requires epochs ({cfg.epochs}) > checkpoint epoch ({ckpt['epoch']})."
        )
    start_epoch = int(ckpt["epoch"]) + 1
    global_step = int(ckpt["global_step"])
    wsd_start = int(ckpt.get("wsd_cooldown_start_step", global_step)) if is_wsd_cooldown else None
    return start_epoch, global_step, wsd_start


def compute_wd(step: int, total_steps: int, optim: Any) -> float:
    """Compute cosine-scheduled weight decay from `optim.weight_decay` to `optim.weight_decay_end`."""
    from cleanjepa.optim import cosine_weight_decay

    return cosine_weight_decay(step, total_steps, optim.weight_decay, optim.weight_decay_end)


def update_ema(ema: Any, online: nn.Module, momentum: float) -> None:
    """Update EMA target weights from `online`, gathering FSDP2 DTensors when sharded."""
    raw = unwrap_model(online)
    if _has_dtensor(raw):
        with torch.no_grad():
            for p_t, p_o in zip(ema.target.parameters(), raw.parameters(), strict=True):
                src = p_o.full_tensor() if hasattr(p_o, "full_tensor") else p_o.data
                p_t.data.mul_(momentum).add_(src.to(p_t.device, p_t.dtype), alpha=1.0 - momentum)
            for b_t, b_o in zip(ema.target.buffers(), raw.buffers(), strict=True):
                src = b_o.full_tensor() if hasattr(b_o, "full_tensor") else b_o
                b_t.copy_(src.to(b_t.device, b_t.dtype))
    else:
        ema.update(raw, momentum=momentum)


def resume_mismatches(
    saved: Mapping[str, object],
    current: Mapping[str, object],
    free: Iterable[str] = (),
    legacy: Mapping[str, object] | None = None,
    scoped: Mapping[str, str] | None = None,
    scope: str | None = None,
) -> list[tuple[str, object, object]]:
    """Settings whose resumed value differs from the checkpoint's.

    Most of these mismatches would not crash: the optimizer state silently overrides a new learning
    rate, and a new epoch count reshapes an LR schedule that is already in progress. So a resume
    must compare every setting that defines the experiment.

    Args:
        saved: Arguments stored in the checkpoint (e.g. `ckpt["args"]`).
        current: Arguments of this run (e.g. `vars(args)`).
        free: Keys that may change on resume because they do not change the experiment (paths,
            worker counts, logging).
        legacy: Values that checkpoints saved before a key existed were trained with. A key missing
            from `saved` and from `legacy` compares as `NOT_RECORDED`.
        scoped: Keys that only matter for one variant, mapped to that variant (e.g.
            `{"rdm_p": "rdmreg"}`). They are compared only when the variant equals `scope`.
        scope: The variant of this run (e.g. `args.reg`).

    Returns:
        `(key, saved_value, current_value)` for each mismatch, in the order of `current`.
    """
    free, legacy, scoped = set(free), legacy or {}, scoped or {}
    mismatches = []
    for key, value in current.items():
        if key in free or scoped.get(key, scope) != scope:
            continue
        old = saved.get(key, legacy.get(key, NOT_RECORDED))
        if old != value:
            mismatches.append((key, old, value))
    return mismatches


def validate_parser_choices(parser: Any, args: Any) -> None:
    """Enforce argparse `choices` on values populated from YAML configs or presets.

    `argparse` checks `choices` only for explicit CLI tokens; values injected via `set_defaults`
    otherwise bypass validation and can silently run unsupported modes (e.g. `amp: fp16` without a
    GradScaler).
    """
    for action in parser._actions:
        value = getattr(args, action.dest, None)
        if action.choices is not None and value is not None and value not in action.choices:
            parser.error(f"{action.dest} must be one of {list(action.choices)}, got {value!r}.")


def validate_world_model_resume(
    ckpt: Mapping[str, Any],
    current_args: Mapping[str, object],
    action_stats: Mapping[str, torch.Tensor] | None,
    steps_per_epoch: int,
    data_fingerprint: Mapping[str, object] | None = None,
    *,
    free: Iterable[str] = (),
    legacy: Mapping[str, object] | None = None,
    scoped: Mapping[str, str] | None = None,
    scope: str | None = None,
    saved_args: Mapping[str, object] | None = None,
    require_recorded_stats: bool = False,
) -> None:
    """Refuse to resume a world-model run if settings, epoch length, or dataset properties changed."""
    saved = ckpt["args"] if saved_args is None else saved_args
    mismatches = resume_mismatches(saved, current_args, free, legacy, scoped, scope)
    if mismatches:
        key, saved_value, current = mismatches[0]
        raise SystemExit(
            f"--resume mismatch: checkpoint has {key}={saved_value!r}, but this run has {key}={current!r}."
        )
    saved_steps = ckpt.get("steps_per_epoch") if require_recorded_stats else ckpt.get("steps_per_epoch", steps_per_epoch)
    if saved_steps != steps_per_epoch:
        raise SystemExit(
            f"--resume mismatch: checkpoint has {saved_steps} steps per epoch, this run has {steps_per_epoch}."
        )
    saved_stats = ckpt.get("action_stats")
    if require_recorded_stats:
        if saved_stats is None or action_stats is None or any(
            not torch.equal(saved_stats[k].cpu(), action_stats[k].cpu()) for k in ("mean", "std")
        ):
            raise SystemExit("--resume mismatch: the dataset's action statistics differ from the checkpoint's.")
    elif saved_stats is not None and action_stats is not None:
        if any(not torch.equal(saved_stats[k].cpu(), action_stats[k].cpu()) for k in ("mean", "std")):
            raise SystemExit("--resume mismatch: the dataset's action statistics differ from the checkpoint's.")
    saved_print = ckpt.get("data_fingerprint")
    if require_recorded_stats:
        if saved_print != data_fingerprint:
            raise SystemExit(f"--resume mismatch: the dataset file changed ({saved_print} != {data_fingerprint}).")
    elif saved_print is not None and data_fingerprint is not None and saved_print != data_fingerprint:
        raise SystemExit(f"--resume mismatch: the dataset file changed ({saved_print} != {data_fingerprint}).")


def prepare_save_dir(save_dir: Path, resume: str | None, global_step: int) -> None:
    """Keep each run's outputs separate, and drop metric rows that a resumed run will log again.

    Resuming from a checkpoint inside `save_dir` truncates `metrics.jsonl` to rows with
    `step <= global_step`; any other run refuses a directory that already holds metrics or
    `epoch_*.pt` checkpoints.

    Args:
        save_dir: Run directory.
        resume: Checkpoint path this run resumes from, or None.
        global_step: Optimizer steps already taken by the resumed checkpoint.

    Raises:
        SystemExit: `save_dir` already contains another run.
    """
    metrics = save_dir / "metrics.jsonl"
    if resume is not None and Path(resume).resolve().parent == save_dir.resolve():
        if metrics.exists():
            rows = [
                line for line in metrics.read_text(encoding="utf-8").splitlines() if line.strip()
            ]
            kept = [line for line in rows if json.loads(line)["step"] <= global_step]
            metrics.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
    elif metrics.exists() or any(save_dir.glob("epoch_*.pt")):
        raise SystemExit(
            f"--save-dir {save_dir} already contains another run. Use a new directory."
        )


def prune_checkpoints(
    save_dir: Path,
    pattern: str = "epoch_*.pt",
    keep_last: int = 0,
) -> list[Path]:
    """Delete older numbered checkpoints matching `pattern`, keeping the newest `keep_last`.

    Only files whose stem ends in `_<int>` are considered, ordered numerically (so `9` precedes
    `10`); unnumbered files (e.g. `epoch_best.pt`) are never removed. `keep_last <= 0` keeps every
    checkpoint. Returns the removed paths.
    """
    if keep_last <= 0:
        return []

    def number(path: Path) -> int | None:
        parts = path.stem.rsplit("_", 1)
        if len(parts) != 2:
            return None
        try:
            return int(parts[1])
        except ValueError:
            return None

    numbered = [(n, path) for path in save_dir.glob(pattern) if (n := number(path)) is not None]
    checkpoints = [path for _, path in sorted(numbered, key=lambda item: item[0])]
    removed: list[Path] = []
    for path in checkpoints[:-keep_last]:
        path.unlink(missing_ok=True)
        removed.append(path)
    return removed


def append_jsonl(path: Path, record: Mapping[str, object]) -> None:
    """Append one JSON record as a line to `path`, creating its directory if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def dataset_fingerprint(
    path: str | Path | None,
    *,
    source: str | None = None,
    split: str | None = None,
    num_samples: int | None = None,
) -> dict[str, object]:
    """Build a lightweight, deterministic dataset fingerprint for checkpoint provenance.

    Args:
        path: Local file or directory path, or None/empty for in-memory or remote sources.
        source: Optional dataset source label (e.g. `"synthetic"`, `"hf"`).
        split: Optional split name (e.g. `"train"`).
        num_samples: Optional sample count when known (None for streaming iterables).

    Returns:
        JSON-serializable provenance dictionary.
    """
    if path:
        target = Path(path)
        if target.is_file():
            return {**file_fingerprint(target), "num_samples": num_samples}
        if target.is_dir():
            entries = sorted(p for p in target.rglob("*") if p.is_file())
            digest = hashlib.sha256(str(len(entries)).encode())
            for entry in entries[:4096]:
                rel = entry.relative_to(target).as_posix()
                digest.update(f"{rel}:{entry.stat().st_size}\n".encode())
            return {
                "dir_files": len(entries),
                "dir_sha256": digest.hexdigest(),
                "num_samples": num_samples,
            }
    return {
        "source": source,
        "split": split,
        "num_samples": num_samples,
    }


def seed_epoch(seed: int, epoch: int, *generators: torch.Generator) -> int:
    """Seed the global RNG and `generators` for one epoch, and return the epoch seed.

    Seeding each epoch from `(seed, epoch)` makes a resumed run repeat the same shuffling, dropout,
    and random projections as an uninterrupted one. The large stride keeps the epoch seeds of nearby
    run seeds apart.

    Args:
        seed: Run seed.
        epoch: Epoch number.
        *generators: Extra generators to reseed (e.g. a sampler's shuffle generator).

    Returns:
        The epoch seed `seed * 100_003 + epoch` (e.g. for `DistributedSampler.set_epoch`).
    """
    epoch_seed = seed * 100_003 + epoch
    torch.manual_seed(epoch_seed)
    for generator in generators:
        generator.manual_seed(epoch_seed)
    return epoch_seed


def warmup_cosine(total_steps: int, warmup_steps: int) -> Callable[[int], float]:
    """LR multiplier for `LambdaLR`: linear warmup to 1, then cosine decay to 0.

    Args:
        total_steps: Steps in the whole run.
        warmup_steps: Warmup steps (at least 1); step `s < warmup_steps` uses
            `(s + 1) / warmup_steps`.

    Returns:
        Function from the step index to the LR multiplier.
    """

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(max((step - warmup_steps) / max(1, total_steps - warmup_steps), 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


def make_lr_schedule(
    optim: Any,
    total_steps: int,
    steps_per_epoch: int,
    *,
    cooldown_start_step: int | None = None,
    decay_frac: float = 0.2,
    decay_type: str = "cosine",
) -> Callable[[int], float]:
    """Build a step-level LR schedule from `OptimConfig`/mapping, including WSD stage-2 cooldown.

    Args:
        optim: `OptimConfig` dataclass or plain mapping with `schedule`, `lr`, `min_lr`,
            `warmup_epochs`.
        total_steps: Total optimization steps in the run.
        steps_per_epoch: Optimizer steps per epoch.
        cooldown_start_step: When resuming into WSD stage-2 cooldown, the 0-based step at which
            decay begins; `None` uses `decay_frac` for single-stage WSD.
        decay_frac: Fraction of `total_steps` allocated to WSD decay when `cooldown_start_step`
            is None.
        decay_type: WSD decay shape (`"cosine"`, `"linear"`, or `"sqrt"`).

    Returns:
        Pure `step -> lr` callable.
    """
    from cleanjepa.optim import build_lr_schedule

    schedule_name = (
        str(optim["schedule"]) if isinstance(optim, Mapping) else str(optim.schedule)
    ).lower()
    if schedule_name != "wsd":
        return build_lr_schedule(optim, total_steps, steps_per_epoch=steps_per_epoch)

    if cooldown_start_step is not None:
        warmup_epochs = (
            int(optim.get("warmup_epochs", 0))
            if isinstance(optim, Mapping)
            else int(optim.warmup_epochs)
        )
        warmup_steps = max(0, warmup_epochs * steps_per_epoch)
        stable_steps = max(0, cooldown_start_step - warmup_steps)
        decay_steps = max(1, total_steps - cooldown_start_step)
        return build_lr_schedule(
            optim,
            total_steps,
            steps_per_epoch=steps_per_epoch,
            warmup_steps=warmup_steps,
            stable_steps=stable_steps,
            decay_steps=decay_steps,
            decay_type=decay_type,
        )

    return build_lr_schedule(
        optim,
        total_steps,
        steps_per_epoch=steps_per_epoch,
        decay_frac=decay_frac,
        decay_type=decay_type,
    )


def multiview_prediction_loss(z: torch.Tensor, num_global: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return FP32 MSE over (B, V, D) and the differentiable global center (B, 1, D)."""
    if not 1 <= num_global <= z.size(1):
        raise ValueError(f"Expected 1 <= num_global <= {z.size(1)}, got {num_global}.")
    z = z.float()
    center = z[:, :num_global].mean(dim=1, keepdim=True)
    return (z - center).square().mean(), center


def call_regularizer(reg_fn: nn.Module, emb: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
    """Invoke a regularizer returning either a scalar Tensor or `(loss, stats_dict)`."""
    out = reg_fn(emb)
    if isinstance(out, tuple):
        loss, raw_stats = out
        stats = {k: float(v.detach().item()) for k, v in raw_stats.items()}
        return loss, stats
    return out, {}


def resolve_amp(amp: str, device: torch.device) -> tuple[bool, torch.dtype, bool]:
    """Map an `--amp` choice to `(use_amp, amp_dtype, use_grad_scaler)` for `device`.

    Args:
        amp: "none", "bf16", "fp16", or "fp8". fp16 needs CUDA (for GradScaler) and falls back to
            bf16 elsewhere, with a printed note. fp8 pairs `apply_fp8` with bf16 autocast for
            non-FP8 ops (LayerNorm, attention); regularizers stay FP32 via `disable_autocast`.
        device: Training device.

    Returns:
        Whether autocast is enabled, its dtype, and whether a GradScaler is needed.

    Raises:
        ValueError: `amp` is not one of "none", "bf16", "fp16", "fp8". An unknown value must not
            silently change the training numerics, so it is refused like an unknown checkpoint format.
    """
    if amp == "none":
        # The dtype is unused while autocast is disabled, but PyTorch 2.1 rejects anything other
        # than bfloat16 for CPU autocast even then.
        return False, torch.bfloat16, False
    if amp in ("bf16", "fp8"):
        return True, torch.bfloat16, False
    if amp == "fp16":
        if device.type != "cuda":
            print(
                "[CleanJepa] --amp fp16 is only supported on CUDA; "
                f"falling back to bf16 on {device.type}."
            )
            return True, torch.bfloat16, False
        return True, torch.float16, True
    raise ValueError(f"Unsupported --amp {amp!r}; expected one of 'none', 'bf16', 'fp16', 'fp8'.")


def make_grad_scaler(enabled: bool) -> Any | None:
    """Return a CUDA `GradScaler` compatible with PyTorch 2.1+, or `None` when disabled."""
    if not enabled:
        return None
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda")
    return torch.cuda.amp.GradScaler()


def autocast_context(
    device: torch.device,
    amp: str | torch.dtype,
    *,
    enabled: bool = True,
) -> AbstractContextManager[Any]:
    """Return a PyTorch 2.1+ compatible autocast context for CPU/CUDA/MPS.

    Accepts either an AMP mode string (`"none"`, `"bf16"`, `"fp16"`, `"fp8"`) or a resolved
    `torch.dtype` paired with `enabled` (from `resolve_amp`). Returning `nullcontext()` when
    disabled avoids `torch.autocast(device_type="mps", enabled=False)` failing on PyTorch 2.1-2.3.
    """
    if isinstance(amp, torch.dtype):
        if not enabled:
            return nullcontext()
        return torch.autocast(device_type=device.type, dtype=amp, enabled=True)
    if amp not in ("none", "bf16", "fp16", "fp8"):
        raise ValueError(f"Unknown amp={amp!r}; expected one of ('none', 'bf16', 'fp16', 'fp8')")
    if not enabled or amp == "none" or device.type not in ("cuda", "cpu"):
        return nullcontext()
    # PyTorch 2.1 only allows bfloat16 for CPU autocast.
    amp_dtype = torch.float16 if (amp == "fp16" and device.type == "cuda") else torch.bfloat16
    return torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=True)


def unwrap_model(model: nn.Module) -> nn.Module:
    """Unwrap nested `DistributedDataParallel`/`DataParallel` (`.module`) and `torch.compile` (`._orig_mod`)."""
    current: Any = model
    seen: set[int] = set()
    while id(current) not in seen:
        seen.add(id(current))
        if hasattr(current, "_orig_mod") and isinstance(current._orig_mod, nn.Module):
            current = current._orig_mod
        elif isinstance(current, (nn.parallel.DistributedDataParallel, nn.DataParallel)):
            current = current.module
        else:
            break
    return current


def _has_dtensor(module: nn.Module) -> bool:
    """Return True if any parameter or buffer in `module` is an FSDP2/DTensor sharded tensor."""
    for tensor in (*module.parameters(), *module.buffers()):
        if hasattr(tensor, "full_tensor"):
            return True
    return False


def full_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return a plain CPU `state_dict` with DDP/compile unwrapped and FSDP2 DTensors gathered.

    When `model` is sharded with FSDP2, every rank must call this function together because
    `DTensor.full_tensor()` is a collective operation.
    """
    from cleanjepa.systems.scaling import strip_fp8_tensor

    unwrapped = unwrap_model(model)
    raw = unwrapped.state_dict()
    out: dict[str, torch.Tensor] = {}
    for key, value in raw.items():
        tensor = value.full_tensor() if hasattr(value, "full_tensor") else value
        out[key] = strip_fp8_tensor(tensor).detach().cpu()
    return out


def _has_dtensor_in_obj(obj: Any) -> bool:
    if hasattr(obj, "full_tensor"):
        return True
    if isinstance(obj, dict):
        return any(_has_dtensor_in_obj(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return any(_has_dtensor_in_obj(v) for v in obj)
    return False


def _gather_dtensors(obj: Any) -> Any:
    if hasattr(obj, "full_tensor"):
        return obj.full_tensor().detach().cpu()
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _gather_dtensors(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_gather_dtensors(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_gather_dtensors(v) for v in obj)
    return obj


def full_optimizer_state_dict(optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    """Return an optimizer `state_dict` with FSDP2 `DTensor` entries gathered to plain CPU tensors.

    Returns `optimizer.state_dict()` untouched when no `DTensor`s are present (CPU, single-GPU, or
    DDP). Under FSDP2, every rank must call this together because `DTensor.full_tensor()` is a
    collective operation; the resulting plain-tensor dict loads cleanly under PyTorch's default
    `torch.load(..., weights_only=True)`.
    """
    raw = optimizer.state_dict()
    if not _has_dtensor_in_obj(raw):
        return raw
    return _gather_dtensors(raw)


def _distribute_tensor_like(tensor: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Reshard a plain tensor onto `target`'s DTensor mesh and placements."""
    try:
        from torch.distributed.tensor import distribute_tensor
    except ImportError:
        from torch.distributed._tensor import distribute_tensor  # type: ignore[no-redef]

    return distribute_tensor(
        tensor.to(device=target.device, dtype=target.dtype),
        target.device_mesh,
        target.placements,
    )


def load_optimizer_state_dict(
    optimizer: torch.optim.Optimizer, state_dict: dict[str, Any]
) -> None:
    """Load an optimizer `state_dict`, resharding plain tensors onto FSDP2 `DTensor` parameters.

    Inverse of `full_optimizer_state_dict`: delegates to `optimizer.load_state_dict` when no
    optimizer parameter is sharded, and distributes full state tensors matching each sharded
    parameter's global shape back onto its `(device_mesh, placements)` under FSDP2.
    """
    params = [p for group in optimizer.param_groups for p in group["params"]]
    if not any(hasattr(p, "full_tensor") for p in params):
        optimizer.load_state_dict(state_dict)
        return

    param_by_id: dict[int, torch.Tensor] = {}
    for saved_group, cur_group in zip(
        state_dict.get("param_groups", ()), optimizer.param_groups, strict=True
    ):
        for pid, param in zip(saved_group["params"], cur_group["params"], strict=True):
            param_by_id[int(pid)] = param

    resharded_state: dict[Any, Any] = {}
    for pid, entry in state_dict.get("state", {}).items():
        param = param_by_id.get(int(pid))
        if param is not None and hasattr(param, "full_tensor") and isinstance(entry, dict):
            resharded_state[pid] = {
                k: (
                    _distribute_tensor_like(v, param)
                    if isinstance(v, torch.Tensor)
                    and not hasattr(v, "full_tensor")
                    and v.ndim > 0
                    and v.shape == param.shape
                    else v
                )
                for k, v in entry.items()
            }
        else:
            resharded_state[pid] = entry
    optimizer.load_state_dict({**state_dict, "state": resharded_state})


def wrap_distributed(
    model: nn.Module,
    *,
    device: torch.device,
    distributed: bool = False,
    strategy: str = "ddp",
    mp_dtype: torch.dtype | None = None,
    grad_checkpointing: bool = False,
    find_unused_parameters: bool = False,
    static_graph: bool = False,
    fp8: bool = False,
    fp8_recipe: str = "tensorwise",
) -> nn.Module:
    """Move `model` to `device`, apply optional checkpointing / FP8, and wrap DDP or FSDP2.

    Args:
        model: Unwrapped PyTorch module.
        device: Target device for this rank.
        distributed: Whether multi-rank training is active (`world_size > 1`).
        strategy: Distributed wrapper when `distributed=True`: `"ddp"` or `"fsdp2"`.
        mp_dtype: Optional mixed-precision compute dtype for FSDP2 (`torch.bfloat16`, etc.).
        grad_checkpointing: Apply `apply_activation_checkpointing` to Transformer blocks first.
        find_unused_parameters: Passed to `DistributedDataParallel` when `strategy == "ddp"`.
        static_graph: Passed to `DistributedDataParallel` when `strategy == "ddp"` (required when
            a module is invoked multiple times per backward pass with a fixed graph structure).
        fp8: Convert eligible `nn.Linear` layers with `apply_fp8` (requires optional `torchao`).
        fp8_recipe: `torchao.float8` scaling recipe when `fp8=True`.

    Returns:
        The prepared (and optionally distributed-wrapped) module.
    """
    if strategy not in ("ddp", "fsdp2"):
        raise ValueError(
            f"Unsupported distributed strategy {strategy!r}; expected 'ddp' or 'fsdp2'."
        )

    model = model.to(device)
    if grad_checkpointing:
        from cleanjepa.systems.scaling import apply_activation_checkpointing

        apply_activation_checkpointing(model)
    if fp8:
        from cleanjepa.systems.scaling import apply_fp8

        apply_fp8(model, recipe=fp8_recipe)

    if not distributed:
        return model

    if strategy == "fsdp2":
        from cleanjepa.systems.scaling import apply_fsdp2

        return apply_fsdp2(model, mp_dtype=mp_dtype)

    device_ids = [device.index] if device.type == "cuda" else None
    return nn.parallel.DistributedDataParallel(
        model,
        device_ids=device_ids,
        find_unused_parameters=find_unused_parameters,
        static_graph=static_graph,
    )


def _unwrap_for_export(model: nn.Module) -> nn.Module:
    unwrapped = unwrap_model(model)
    if isinstance(unwrapped, nn.ModuleDict):
        return nn.ModuleDict({k: unwrap_model(v) for k, v in unwrapped.items()})
    return unwrapped


class _GatheredStateProxy(nn.Module):
    """Thin proxy presenting a pre-gathered CPU `state_dict` for FSDP2 `save_pretrained`."""

    def __init__(self, source: nn.Module, gathered: dict[str, torch.Tensor]):
        super().__init__()
        self._source = source
        self._gathered = gathered

    def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        return self._gathered


def export_pretrained_bundle(
    model: nn.Module,
    save_dir: str | Path,
    config: Mapping[str, Any] | Any,
    *,
    kind: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    rank: int = 0,
    subdir: str = "pretrained",
) -> Path:
    """Rank-safe export of a trained model as a `cleanjepa/v2` bundle (`<save_dir>/<subdir>`).

    Unwraps DDP and `torch.compile` wrappers automatically. When `model` contains FSDP2
    `DTensor`s, gathers full CPU tensors across all ranks before rank 0 writes `model.safetensors`
    and `config.json`.

    Args:
        model: Trained encoder, predictor, `nn.ModuleDict`, or world model.
        save_dir: Training run directory.
        config: Resolved `EncoderConfig`, `PredictorConfig`, `TrainConfig`, or mapping.
        kind: Explicit `cleanjepa/v2` kind (`"encoder"`, `"predictor"`, `"jepa"`, `"world_model"`).
        metadata: Optional JSON-serializable metadata stored in `config.json`.
        rank: Global process rank; only rank 0 writes to disk.
        subdir: Target subdirectory under `save_dir` (default `"pretrained"`).

    Returns:
        Path to the exported bundle directory (`Path(save_dir) / subdir`).
    """
    out_dir = Path(save_dir) / subdir
    unwrapped = _unwrap_for_export(model)
    sharded = _has_dtensor(unwrapped)
    gathered = full_state_dict(unwrapped) if sharded else None

    if rank != 0:
        return out_dir

    from cleanjepa.hub import save_pretrained

    if sharded and gathered is not None:
        # Preserve config inference from the real unwrapped module while saving full CPU weights.
        from cleanjepa.hub.bundle import _infer_kind, _resolve_config_for_save

        resolved_kind = _infer_kind(unwrapped, config, kind)
        resolved_cfg = _resolve_config_for_save(unwrapped, config, resolved_kind)
        return save_pretrained(
            _GatheredStateProxy(unwrapped, gathered),
            out_dir,
            resolved_cfg,
            metadata=metadata,
            kind=resolved_kind,
        )

    return save_pretrained(unwrapped, out_dir, config, metadata=metadata, kind=kind)
