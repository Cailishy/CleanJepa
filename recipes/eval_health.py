"""Standalone latent-health, geometry, and rollout-drift report for encoders and world models.

Loads a `cleanjepa/v2` bundle, an official alias, or a legacy `.pt` encoder / `cleanjepa.wm/v1`
world-model checkpoint, then evaluates it on real data (`--data`) or a deterministic synthetic
image/video batch (`--synthetic` / `--synthetic-video`):

  - `geometry/*`: effective rank, mean/min per-dimension std, top-1/top-10 spectral energy, and
    isotropy (`min_std / mean_std`).
  - `noise/*`: cosine similarity and MSE between clean and Gaussian-perturbed inputs.
  - `rollout/*` (world models only): per-step latent MSE and cosine similarity over an open-loop
    rollout (using the HDF5 dataset's real actions normalized by the checkpoint's `action_stats`
    when `--data` is passed, or random actions under `--synthetic-video`), next to a copy-last-state
    (`identity`) baseline.
  - `random/*`: the same metrics for a reinitialized copy of the loaded model on the same inputs,
    so a trained model can be compared with its matched random-init baseline.

Real datasets reuse `cleanjepa.data` (`build_image_dataset`, `build_video_dataset`,
`HDF5TrajectoryDataset`, `resolve_data`, `episode_groups`, `split_episodes`) with deterministic
subsampling up to `--num-samples`, and record dataset provenance/fingerprints in the
`cleanjepa.result/v1` `data` field.

Examples:
  python recipes/eval_health.py --ckpt runs/lewm/epoch_10.pt --synthetic --out runs/lewm_health.json
  python recipes/eval_health.py --ckpt runs/wm/epoch_10.pt --synthetic-video --out runs/wm_health.json
  python recipes/eval_health.py --ckpt runs/ijepa/pretrained --data /path/to/imagenet/val --out runs/health.json
  python recipes/eval_health.py --ckpt runs/lewm/epoch_10.pt --data CleanJepa/toy-square/toy.h5 --held-out --out runs/health.json
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, IterableDataset, TensorDataset

from cleanjepa import (
    VideoViTEncoder,
    file_fingerprint,
    gpu_normalize_pixels,
    latent_geometry,
    noise_invariance,
    pick_device,
    rollout_drift,
)
from cleanjepa.data import (
    HDF5TrajectoryDataset,
    SyntheticImageDataset,
    SyntheticVideoDataset,
    build_image_dataset,
    build_video_dataset,
    episode_groups,
    resolve_data,
    split_episodes,
)
from cleanjepa.hub import from_pretrained
from cleanjepa.probes import (
    extract_features,
    infer_encoder_spatial_and_temporal,
    load_encoder_checkpoint,
)
from cleanjepa.results import make_result, write_result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Latent health, geometry, and rollout-drift report.")
    p.add_argument("--ckpt", required=True,
                   help="v2 bundle, official alias, or legacy encoder/world-model .pt checkpoint.")  # fmt: skip
    p.add_argument("--which", choices=["target_encoder", "encoder"], default="target_encoder",
                   help="Weight branch for official/EMA aliases (default: target_encoder).")  # fmt: skip
    p.add_argument(
        "--data", type=str, default=None,
        help="Real dataset: local image/video folder, HF dataset repo ID, or HDF5 file "
        "(local path or <owner>/<repo>/<file> on the Hub).",
    )  # fmt: skip
    p.add_argument(
        "--data-source",
        choices=["auto", "imagefolder", "hf", "webdataset", "hdf5", "video_folder"],
        default="auto",
        help="Dataset backend for --data (default: auto, inferred from model modality and path).",
    )
    p.add_argument(
        "--split", type=str, default="val",
        help="Split for --data (HF split or split subdirectory of an image/video folder; falls back to root).",
    )  # fmt: skip
    p.add_argument("--hf-name", type=str, default=None, help="Optional HF dataset config name (for --data-source hf).")
    p.add_argument("--image-key", type=str, default="image", help="Image column name for HF datasets.")
    p.add_argument("--label-key", type=str, default="label", help="Label column name for HF datasets.")
    p.add_argument(
        "--frameskip", type=int, default=None,
        help="Temporal stride for HDF5 trajectories/videos (world models default to checkpoint frameskip, else 1).",
    )  # fmt: skip
    p.add_argument(
        "--held-out", action="store_true",
        help="World models on HDF5 --data: evaluate only on episodes held out for validation during training.",
    )  # fmt: skip
    p.add_argument("--synthetic", action="store_true", help="Use a synthetic image batch.")
    p.add_argument("--synthetic-video", action="store_true", help="Use a synthetic video batch.")
    p.add_argument("--num-samples", type=int, default=32)
    p.add_argument("--img-size", type=int, default=32)
    p.add_argument("--frames", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--noise-std", type=float, default=0.1, help="Pixel noise std in [0, 1] units.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default=None, help="Output cleanjepa.result/v1 JSON path.")
    args = p.parse_args(argv)

    modes = sum(bool(x) for x in (args.data, args.synthetic, args.synthetic_video))
    if modes == 0:
        p.error("one of --data, --synthetic, or --synthetic-video is required")
    if modes > 1:
        p.error("choose only one of --data, --synthetic, or --synthetic-video")
    if args.held_out and not args.data:
        p.error("--held-out requires --data")
    if args.frameskip is not None and args.frameskip < 1:
        p.error(f"--frameskip must be >= 1, got {args.frameskip}")
    if min(args.num_samples, args.batch_size) < 1:
        p.error("--num-samples and --batch-size must be >= 1")
    if not 0.0 <= args.noise_std <= 1.0:
        p.error("--noise-std must be in [0, 1]")
    return args


def _is_video_encoder(encoder: torch.nn.Module) -> bool:
    return isinstance(encoder, VideoViTEncoder) or hasattr(encoder, "tubelet_embed")


def _is_world_model(model: torch.nn.Module) -> bool:
    return hasattr(model, "encode_pixels") and hasattr(model, "rollout")


def _encoder_of(model: torch.nn.Module) -> torch.nn.Module:
    return getattr(model, "encoder", model)


def _history_size(model: torch.nn.Module) -> int:
    """History frames of a flat, hierarchical, or LeWAM world model."""
    return int(getattr(model, "history_size", getattr(model, "history_len", 1)))


def _action_dim(model: torch.nn.Module) -> int:
    for owner in (model, getattr(model, "level1", None), getattr(model, "predictor", None)):
        enc = getattr(owner, "action_encoder", None)
        if enc is None:
            continue
        net = getattr(enc, "net", None)
        if net is not None and hasattr(net[0], "in_features"):
            return int(net[0].in_features)
        if hasattr(enc, "in_features"):
            return int(enc.in_features)
    raw, frameskip = getattr(model, "action_raw_dim", None), getattr(model, "frameskip", None)
    if raw is not None and frameskip is not None:
        return int(raw) * int(frameskip)
    raise SystemExit("Could not infer the model's action dimension.")


def _load_health_model(ckpt: str, device: torch.device, which: str) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Load an encoder or world model from a `.pt` checkpoint, v2 bundle, or Hub repo."""
    path = Path(ckpt)
    if path.is_file():
        payload = torch.load(str(path), map_location="cpu", mmap=True)
        if not isinstance(payload, dict):
            raise ValueError(f"Unsupported checkpoint payload type {type(payload).__name__} in {ckpt}")
        fmt = payload.get("format")
        is_encoder = fmt in ("cleanjepa.pretrain_image/v1", "cleanjepa.pretrain_video/v1") or (
            "config" in payload and ("encoder" in payload or "target" in payload)
        ) or ("encoder" in payload and "args" in payload)
        if is_encoder:
            # `.pt` encoder checkpoints may have only an online or only an EMA branch; `auto`
            # prefers the target branch when present, matching the official alias default.
            encoder_which = "encoder" if which == "encoder" else "auto"
            return load_encoder_checkpoint(str(path), device, which=encoder_which)
        model, cfg = from_pretrained(ckpt, device=device, return_config=True, which=which)
        if isinstance(cfg, dict) and "data_fingerprint" not in cfg and payload.get("data_fingerprint") is not None:
            cfg = {**cfg, "data_fingerprint": payload["data_fingerprint"]}
        return model, cfg
    model, cfg = from_pretrained(ckpt, device=device, return_config=True, which=which)
    return model, cfg


def _extract_action_stats(cfg: Mapping[str, Any]) -> dict[str, torch.Tensor] | None:
    """Read `(mean, std)` action normalization tensors from a checkpoint or v2 bundle config."""
    raw = cfg.get("action_stats")
    if raw is None and isinstance(cfg.get("metadata"), Mapping):
        raw = cfg["metadata"].get("action_stats")
    if raw is None:
        return None
    if not isinstance(raw, Mapping) or not {"mean", "std"} <= set(raw):
        raise ValueError("Checkpoint has malformed action_stats; expected 'mean' and 'std'.")
    return {k: torch.as_tensor(raw[k], dtype=torch.float32) for k in ("mean", "std")}


def _trained_data_fingerprint(cfg: Mapping[str, Any]) -> dict[str, Any] | None:
    """Read the training dataset fingerprint from a `.pt` checkpoint or v2 bundle metadata."""
    fp = cfg.get("data_fingerprint")
    if fp is None and isinstance(cfg.get("metadata"), Mapping):
        fp = cfg["metadata"].get("data_fingerprint")
    return dict(fp) if isinstance(fp, Mapping) else None


def _random_copy(module: torch.nn.Module, seed: int = 0) -> torch.nn.Module:
    """A matched-architecture copy at a fresh random init, for the random baseline.

    Modules with their own init (linear, conv, norm, embedding layers) are reset with
    `reset_parameters`, so norms start at the identity as in a newly built model. Parameters no
    module resets (learned tokens and position / frame embeddings) are drawn from N(0, 0.02), the
    scale the encoders use for them. Fixed sin-cos position embeddings are buffers and stay as they are.
    """
    clone = copy.deepcopy(module)
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(seed)
        reset_ids = set()
        for sub in clone.modules():
            reset = getattr(sub, "reset_parameters", None)
            if callable(reset):
                reset()
                reset_ids.update(id(p) for p in sub.parameters(recurse=False))
        for p in clone.parameters():
            if id(p) not in reset_ids:
                p.normal_(0.0, 0.02)
    return clone.eval()


def _infer_data_source(data: str, *, world: bool, video_encoder: bool) -> str:
    """Infer the dataset loader for `--data` when `--data-source auto` is used."""
    if world:
        return "hdf5"
    lower = data.lower()
    if lower.endswith((".h5", ".hdf5")):
        return "hdf5"
    p = Path(data).expanduser()
    if p.is_dir() or data.startswith(("/", "./", "../", "~")) or "\\" in data:
        return "video_folder" if video_encoder else "imagefolder"
    return "hdf5" if video_encoder else "hf"


def _directory_fingerprint(root: Path, files: Sequence[Path]) -> dict[str, object]:
    """Deterministic fingerprint of a local image/video folder from relative paths and file sizes."""
    digest = hashlib.sha256()
    total_bytes = 0
    for file_path in sorted(files):
        rel = file_path.relative_to(root).as_posix()
        size = file_path.stat().st_size
        total_bytes += size
        digest.update(f"{rel}\0{size}\n".encode())
    return {"num_files": len(files), "total_bytes": total_bytes, "manifest_sha256": digest.hexdigest()}


def _sample_indices(total: int, limit: int, seed: int) -> list[int]:
    """Deterministically select up to `limit` sorted distinct indices from `range(total)`."""
    if total < 1:
        raise SystemExit("Dataset is empty.")
    n = min(total, limit)
    if n == total:
        return list(range(total))
    gen = torch.Generator().manual_seed(seed)
    return sorted(torch.randperm(total, generator=gen)[:n].tolist())


def _held_out_episodes(
    ckpt: str,
    path: str,
    inner_cfg: Mapping[str, Any],
    trained_on: Mapping[str, Any] | None,
) -> list[int]:
    """Episodes of `path` that the training run which wrote `ckpt` held out for validation."""
    if trained_on is not None and dict(trained_on) != file_fingerprint(path):
        raise SystemExit(
            f"--held-out: {ckpt} was trained on another file than {path}, so its validation split does not apply."
        )
    val_fraction = inner_cfg.get("val_fraction")
    if not val_fraction:
        raise SystemExit("--held-out: the checkpoint recorded no --val-fraction, so it held out no episodes.")
    try:
        groups = episode_groups(path, str(inner_cfg.get("val_group_key") or "") or None)
    except ValueError as exc:
        raise SystemExit(f"--held-out: {exc}") from exc
    return split_episodes(list(groups), float(val_fraction), int(inner_cfg.get("val_split_seed", 0)), groups)[1]


def _synthetic_batch(
    args: argparse.Namespace, video: bool, img_size: int, frames: int
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    if video:
        ds = SyntheticVideoDataset(args.num_samples, frames, img_size, seed=args.seed)
    else:
        ds = SyntheticImageDataset(args.num_samples, img_size, seed=args.seed)
    clips = torch.stack([ds[i][0] for i in range(len(ds))])
    labels = torch.tensor([ds[i][1] for i in range(len(ds))], dtype=torch.long)
    data_meta: dict[str, object] = {
        "source": "synthetic",
        "modality": "video" if video else "image",
        "num_samples": len(clips),
    }
    return clips, labels, data_meta


def _load_hdf5_trajectories(
    args: argparse.Namespace,
    model: torch.nn.Module,
    cfg: Mapping[str, Any],
    inner_cfg: Mapping[str, Any],
    img_size: int,
    frames: int,
    frameskip: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    """Load deterministically subsampled uint8 HDF5 windows and normalized actions."""
    resolved_path, hub_source = resolve_data(args.data)
    episodes: list[int] | None = None
    if args.held_out:
        episodes = _held_out_episodes(args.ckpt, resolved_path, inner_cfg, _trained_data_fingerprint(cfg))

    try:
        ds = HDF5TrajectoryDataset(
            resolved_path,
            num_steps=frames,
            frameskip=frameskip,
            img_size=img_size,
            return_uint8=True,
            episodes=episodes,
        )
    except ImportError as exc:
        raise SystemExit(f"Install the HDF5 extras (`pip install -e '.[wm]'`) for HDF5 --data ({exc}).") from exc
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    expected_act_dim = _action_dim(model)
    if ds.action_dim != expected_act_dim:
        raise SystemExit(
            f"HDF5 action_dim={ds.action_dim} (raw {ds.raw_action_dim} x frameskip {frameskip}) "
            f"does not match model action_dim={expected_act_dim}."
        )

    action_stats = _extract_action_stats(cfg)
    action_norm = "dataset"
    if action_stats is not None:
        mean, std = action_stats["mean"], action_stats["std"]
        if mean.shape != (ds.raw_action_dim,) or std.shape != (ds.raw_action_dim,):
            raise SystemExit(
                f"Checkpoint action_stats shape {tuple(mean.shape)} does not match "
                f"HDF5 raw action_dim={ds.raw_action_dim}."
            )
        ds.act_mean = mean.float()
        ds.act_std = std.float().clamp_min(1e-6)
        action_norm = "checkpoint"

    indices = _sample_indices(len(ds), args.num_samples, args.seed)
    items = [ds[i] for i in indices]
    clips = torch.stack([it["pixels"] for it in items])  # (N, T, 3, H, W) uint8
    actions = torch.stack([it["action"][: frames - 1] for it in items])  # (N, T - 1, A) float32
    if ds._file is not None:
        ds._file.close()

    data_meta: dict[str, object] = {
        "source": "hdf5",
        "path": args.data,
        "fingerprint": file_fingerprint(resolved_path),
        "modality": "video",
        "num_samples": len(clips),
        "frames": frames,
        "frameskip": frameskip,
        "held_out": bool(args.held_out),
        "action_norm": action_norm,
    }
    if hub_source is not None:
        data_meta["hub"] = hub_source
    if episodes is not None:
        data_meta["num_episodes"] = len(episodes)
    return clips, actions, data_meta


def _load_real_encoder_data(
    args: argparse.Namespace,
    data_source: str,
    *,
    video_encoder: bool,
    img_size: int,
    frames: int,
    frameskip: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, object]]:
    """Load deterministically subsampled uint8 images or video clips for an encoder."""
    if args.held_out:
        raise SystemExit("--held-out applies to world-model HDF5 trajectory evaluation only.")

    resolved_path: str | None = None
    hub_source: dict[str, str] | None = None
    if data_source == "hdf5":
        resolved_path, hub_source = resolve_data(args.data)

    if video_encoder:
        if data_source not in ("video_folder", "hdf5"):
            raise SystemExit(
                f"Video encoders with --data require --data-source video_folder or hdf5, got {data_source!r}."
            )
        ds_cfg: dict[str, Any] = {
            "source": data_source,
            "path": resolved_path or args.data,
            "split": args.split,
            "num_frames": frames,
            "frameskip": frameskip,
            "img_size": img_size,
        }
        ds = build_video_dataset(ds_cfg)
    else:
        if data_source == "video_folder":
            raise SystemExit("Image encoders cannot use --data-source video_folder; use imagefolder, hf, webdataset, or hdf5.")
        ds_cfg = {
            "source": data_source,
            "path": resolved_path or args.data,
            "split": args.split,
            "img_size": img_size,
        }
        if data_source == "hf":
            if args.hf_name:
                ds_cfg["name"] = args.hf_name
            ds_cfg["image_key"] = args.image_key
            ds_cfg["label_key"] = args.label_key
        ds = build_image_dataset(ds_cfg)

    if isinstance(ds, IterableDataset):
        items = list(itertools.islice(ds, args.num_samples))
        if not items:
            raise SystemExit("Dataset yielded no samples.")
    else:
        indices = _sample_indices(len(ds), args.num_samples, args.seed)
        items = [ds[i] for i in indices]

    clips = torch.stack([it[0] if isinstance(it, tuple) else it for it in items])
    labels = torch.tensor(
        [int(it[1]) if isinstance(it, tuple) and len(it) > 1 else 0 for it in items],
        dtype=torch.long,
    )
    inner_ds = getattr(ds, "_inner", ds)
    if getattr(inner_ds, "_file", None) is not None:
        inner_ds._file.close()

    data_meta: dict[str, object] = {
        "source": data_source,
        "path": args.data,
        "modality": "video" if video_encoder else "image",
        "num_samples": len(clips),
    }
    if data_source == "hdf5" and resolved_path is not None:
        data_meta["fingerprint"] = file_fingerprint(resolved_path)
        if hub_source is not None:
            data_meta["hub"] = hub_source
    elif hasattr(ds, "root") and getattr(ds, "root", None) is not None and hasattr(ds, "samples"):
        data_meta["fingerprint"] = _directory_fingerprint(ds.root, [p for p, _ in ds.samples])
    if data_source == "hf":
        data_meta["split"] = args.split
        if args.hf_name:
            data_meta["name"] = args.hf_name
    if video_encoder:
        data_meta["frames"] = frames
        data_meta["frameskip"] = frameskip
    return clips, labels, data_meta


def _add_pixel_noise(clips: torch.Tensor, noise_std: float, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn(clips.shape, generator=gen) * (255.0 * noise_std)
    return (clips.float() + noise).round().clamp(0.0, 255.0).to(torch.uint8)


def _encoder_metrics(
    model: torch.nn.Module,
    clips: torch.Tensor,
    noisy_clips: torch.Tensor,
    labels: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, float]:
    encoder = _encoder_of(model)
    clean = DataLoader(TensorDataset(clips, labels), batch_size=args.batch_size)
    noisy = DataLoader(TensorDataset(noisy_clips, labels), batch_size=args.batch_size)
    clean_feat, _ = extract_features(encoder, clean, device=device)
    noisy_feat, _ = extract_features(encoder, noisy, device=device)
    out = {f"geometry/{k}": float(v) for k, v in latent_geometry(clean_feat).items()}
    out.update({f"noise/{k}": float(v) for k, v in noise_invariance(clean_feat, noisy_feat).items()})
    return out


def _world_metrics(
    model: torch.nn.Module,
    clips: torch.Tensor,
    noisy_clips: torch.Tensor,
    actions: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
    img_size: int | None = None,
) -> dict[str, float]:
    T = clips.size(1)
    init = _history_size(model)
    if T <= init:
        raise SystemExit(f"--frames={T} must exceed the model history_size={init}")
    enc_img_size = (
        int(img_size)
        if img_size is not None
        else int(getattr(getattr(model, "encoder", None), "img_size", args.img_size))
    )
    gt_chunks: list[torch.Tensor] = []
    noisy_chunks: list[torch.Tensor] = []
    pred_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for i in range(0, clips.size(0), args.batch_size):
            c_chunk = gpu_normalize_pixels(clips[i : i + args.batch_size].to(device), img_size=enc_img_size)
            n_chunk = gpu_normalize_pixels(noisy_clips[i : i + args.batch_size].to(device), img_size=enc_img_size)
            a_chunk = actions[i : i + args.batch_size].to(device)
            gt_b = model.encode_pixels(c_chunk)
            noisy_b = model.encode_pixels(n_chunk)
            pred_b = model.rollout(gt_b[:, :init], a_chunk)
            gt_chunks.append(gt_b.detach().float().cpu())
            noisy_chunks.append(noisy_b.detach().float().cpu())
            pred_chunks.append(pred_b.detach().float().cpu())
    gt = torch.cat(gt_chunks, dim=0)
    noisy = torch.cat(noisy_chunks, dim=0)
    pred = torch.cat(pred_chunks, dim=0)
    out = {f"geometry/{k}": float(v) for k, v in latent_geometry(gt).items()}
    out.update({f"noise/{k}": float(v) for k, v in noise_invariance(gt, noisy).items()})
    out.update({f"rollout/{k}": float(v) for k, v in rollout_drift(pred, gt, init).items()})
    return out


def main(argv: list[str] | None = None) -> dict[str, object]:
    args = parse_args(argv)
    device = pick_device(args.device)
    torch.manual_seed(args.seed)

    model, cfg = _load_health_model(args.ckpt, device, args.which)
    model = model.eval()
    world = _is_world_model(model)
    encoder = _encoder_of(model)
    video_enc = _is_video_encoder(encoder)
    inner = cfg.get("config", cfg) if isinstance(cfg, dict) else {}

    enc_cfg = inner.get("encoder") if isinstance(inner.get("encoder"), Mapping) else inner
    img_size, default_frames = infer_encoder_spatial_and_temporal(
        encoder, enc_cfg if isinstance(enc_cfg, Mapping) else {}, args.img_size, args.frames
    )
    frames = max(args.frames, _history_size(model) + 1) if world else (default_frames if video_enc else args.frames)
    frameskip = args.frameskip if args.frameskip is not None else int(inner.get("frameskip", 1) if world else 1)

    actions: torch.Tensor | None = None
    data_source: str | None = None
    if args.data is not None:
        data_source = (
            _infer_data_source(args.data, world=world, video_encoder=video_enc)
            if args.data_source == "auto"
            else args.data_source
        )
        video = world or video_enc
        if world:
            if data_source != "hdf5":
                raise SystemExit(
                    f"World-model health with --data requires an HDF5 trajectory file (--data-source hdf5), "
                    f"got {data_source!r}."
                )
            clips, actions, data_meta = _load_hdf5_trajectories(
                args, model, cfg, inner, img_size, frames, frameskip
            )
            labels = torch.zeros(clips.size(0), dtype=torch.long)
        else:
            clips, labels, data_meta = _load_real_encoder_data(
                args, data_source, video_encoder=video_enc, img_size=img_size, frames=frames, frameskip=frameskip
            )
    else:
        video = args.synthetic_video or world or video_enc
        if world and not args.synthetic_video:
            raise SystemExit("world-model health needs --synthetic-video (or --data <file.h5>)")
        if video and not args.synthetic_video:
            raise SystemExit("this checkpoint is a video encoder; use --synthetic-video (or --data)")
        if not video and args.synthetic_video:
            raise SystemExit("this checkpoint is an image encoder; use --synthetic (or --data)")
        clips, labels, data_meta = _synthetic_batch(args, video, img_size, frames)
        if world:
            act_gen = torch.Generator().manual_seed(args.seed + 2)
            actions = torch.randn(clips.size(0), clips.size(1) - 1, _action_dim(model), generator=act_gen)

    noisy_clips = _add_pixel_noise(clips, args.noise_std, seed=args.seed + 1)
    if world:
        assert actions is not None
        metrics = _world_metrics(model, clips, noisy_clips, actions, args, device, img_size=img_size)
        random_metrics = _world_metrics(
            _random_copy(model, args.seed), clips, noisy_clips, actions, args, device, img_size=img_size
        )
    else:
        metrics = _encoder_metrics(model, clips, noisy_clips, labels, args, device)
        random_metrics = _encoder_metrics(_random_copy(encoder, args.seed), clips, noisy_clips, labels, args, device)
    metrics.update({f"random/{k}": v for k, v in random_metrics.items()})

    config: dict[str, object] = {
        "ckpt": args.ckpt,
        "which": args.which,
        "synthetic": args.data is None,
        "modality": "video" if video else "image",
        "num_samples": int(clips.size(0)),
        "img_size": img_size,
        "frames": frames,
        "noise_std": args.noise_std,
        "seed": args.seed,
    }
    if args.data is not None:
        config.update(data=args.data, data_source=data_source, held_out=bool(args.held_out))
        if world or video_enc:
            config["frameskip"] = frameskip
    config["model"] = {
        k: inner.get(k)
        for k in ("arch", "kind", "encoder", "embed_dim", "history_size", "img_size")
        if inner.get(k) is not None
    }
    result = make_result(
        "health_world_model" if world else "health_encoder",
        metrics,
        config,
        data_meta,
        device=device,
    )
    for k, v in metrics.items():
        print(f"{k:32s} {v:.4f}")
    if args.out:
        write_result(args.out, result)
    return result


if __name__ == "__main__":
    main()
