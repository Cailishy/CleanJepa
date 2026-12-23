"""Disk-backed cache of fixed Frozen Eyes readouts for repeated adapter/predictor training.

Frozen Eyes (arXiv:2612.06637) keeps the visual encoder fixed, so its readout for a frame never
changes during a run. `build_frozen_feature_cache` encodes the training data once with
`JEPAWorldModel.frozen_encoder_readout`. Datasets that expose `frame_indices` get a per-frame
cache `(num_frames, m)` plus a `window_frames.npy` mapping, so overlapping windows share one
readout per frame; other datasets fall back to per-window `(num_windows, num_steps, m)` rows.
`FrozenFeatureDataset` adds each window's readout under `"features"`.

The cache is keyed by the dataset fingerprint, training split, and encoder/readout settings, so a
stale cache is refused instead of silently training on different features. Evaluation still
encodes raw frames online (`eval_plan.py` never uses this cache).
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from cleanjepa.accel import gpu_normalize_pixels

CACHE_FORMAT = "cleanjepa.frozen_features/v2"
FEATURES_FILENAME = "features.npy"
WINDOW_FRAMES_FILENAME = "window_frames.npy"
METADATA_FILENAME = "metadata.json"
WINDOW_LAYOUT = "windows"
FRAME_LAYOUT = "frames"


def _features_path(cache_dir: str | Path) -> Path:
    return Path(cache_dir) / FEATURES_FILENAME


def _window_frames_path(cache_dir: str | Path) -> Path:
    return Path(cache_dir) / WINDOW_FRAMES_FILENAME


def _metadata_path(cache_dir: str | Path) -> Path:
    return Path(cache_dir) / METADATA_FILENAME


def _read_metadata(cache_dir: str | Path) -> dict[str, Any] | None:
    metadata_path, features_path = _metadata_path(cache_dir), _features_path(cache_dir)
    if not metadata_path.is_file() or not features_path.is_file():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict) or metadata.get("format") != CACHE_FORMAT:
        raise ValueError(f"{cache_dir!r} is not a {CACHE_FORMAT} cache.")
    if metadata.get("layout") == FRAME_LAYOUT and not _window_frames_path(cache_dir).is_file():
        return None
    return metadata


def _window_frame_indices(dataset: Dataset) -> np.ndarray | None:
    """Return the dataset's `(num_windows, num_steps)` frame mapping, or None if it has none."""
    frame_indices = getattr(dataset, "frame_indices", None)
    if not callable(frame_indices):
        return None
    mapping = np.asarray([frame_indices(i) for i in range(len(dataset))], dtype=np.int64)
    if mapping.ndim != 2 or mapping.shape[0] != len(dataset) or mapping.shape[1] == 0:
        raise ValueError("dataset.frame_indices must return a non-empty 1-D row array per window.")
    if mapping.min() < 0:
        raise ValueError("dataset.frame_indices returned negative frame rows.")
    return mapping


class _FrameRowsDataset(Dataset):
    """Expose selected absolute frame rows through `dataset.read_frames` for DataLoader batching."""

    def __init__(self, dataset: Dataset, rows: np.ndarray):
        self.dataset = dataset
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.dataset.read_frames([int(self.rows[index])])[0]  # type: ignore[attr-defined]


def _check_cache_key(cache_dir: Path, cached_key: Any, expected_key: Mapping[str, Any]) -> None:
    if cached_key == expected_key:
        return
    detail = ""
    if isinstance(cached_key, Mapping):
        changed = sorted(k for k in set(cached_key) | set(expected_key) if cached_key.get(k) != expected_key.get(k))
        if changed:
            detail = f" (mismatched: {', '.join(changed)})"
    raise ValueError(
        f"Frozen-feature cache {cache_dir} belongs to a different dataset, split, encoder, "
        f"or readout{detail}; use a new --frozen-cache-dir or delete it."
    )


def _close_memmap(arr: np.memmap | None) -> None:
    if arr is not None and getattr(arr, "_mmap", None) is not None:
        arr._mmap.close()


def _normalize(
    pixels: torch.Tensor, model: torch.nn.Module, device: torch.device, img_size: int | None = None
) -> torch.Tensor:
    pixels = pixels.to(device)
    if pixels.dtype == torch.uint8:
        target_size = getattr(getattr(model, "encoder", None), "img_size", None)
        if target_size is None:
            target_size = img_size
        pixels = gpu_normalize_pixels(pixels, img_size=target_size)
    return pixels


def _encoder_weights_digest(encoder: torch.nn.Module) -> str:
    """SHA-256 digest of frozen encoder parameters and buffers.

    Pretrained encoders (such as DINOv2) produce the same digest across training seeds so caches
    are reused, while randomly initialized or modified encoders get a distinct digest.
    """
    digest = hashlib.sha256()
    for name, tensor in (*encoder.named_parameters(), *encoder.named_buffers()):
        cpu = tensor.detach().cpu().contiguous()
        if cpu.dtype == torch.bfloat16:
            # PyTorch 2.1 predates torch.uint16; int16 preserves the exact 16-bit representation.
            arr = cpu.view(torch.int16).numpy()
            dtype_str = "bfloat16"
        else:
            arr = cpu.numpy()
            dtype_str = arr.dtype.str
        digest.update(f"{name}:{tuple(arr.shape)}:{dtype_str}\n".encode())
        digest.update(arr.tobytes())
    return digest.hexdigest()


def frozen_cache_key(
    model: torch.nn.Module,
    data_fingerprint: Mapping[str, Any],
    episodes: Iterable[int] | None,
    num_windows: int,
    num_steps: int,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a JSON-serializable fingerprint for a Frozen Eyes readout cache."""
    encoder = getattr(model, "encoder", model)
    return {
        "data": dict(data_fingerprint),
        "episodes": None if episodes is None else sorted(int(i) for i in episodes),
        "windows": int(num_windows),
        "num_steps": int(num_steps),
        "frameskip": int(config["frameskip"]),
        "img_size": int(config["img_size"]),
        "patch_size": int(config["patch_size"]),
        "encoder": str(config["encoder"]),
        "encoder_modules": list(config.get("encoder_module", ())),
        "dinov2_model": str(config["dinov2_model"]),
        "enc_depth": int(config["enc_depth"]),
        "enc_heads": int(config["enc_heads"]),
        "embed_dim": int(config["embed_dim"]),
        "frozen_readout": str(config["frozen_readout"]),
        "frozen_grid": int(config["frozen_grid"]),
        "encoder_weights": _encoder_weights_digest(encoder),
    }


def build_frozen_feature_cache(
    model: torch.nn.Module,
    dataset: Dataset,
    cache_dir: str | Path,
    key: Mapping[str, Any],
    *,
    batch_size: int = 32,
    num_workers: int = 0,
    device: torch.device | str = "cpu",
    log_every: int = 0,
) -> Path:
    """Encode and store the training data's fixed Frozen Eyes readouts.

    Args:
        model: A `JEPAWorldModel` with `frozen_eyes=True`, on `device`.
        dataset: The training dataset whose item order defines the cache rows.
        cache_dir: Directory for `features.npy`, `metadata.json`, and (for frame datasets)
            `window_frames.npy`.
        key: JSON-serializable fingerprint of the dataset, split, encoder, and readout.
        batch_size: Frames or windows encoded per forward pass.
        num_workers: DataLoader workers while encoding.
        device: Device for the encoder forward passes.
        log_every: Print progress every N cached rows (0 disables).

    Returns:
        Path to `features.npy`.

    Raises:
        ValueError: The cache exists for a different key.
    """
    cache_dir = Path(cache_dir)
    metadata = _read_metadata(cache_dir)
    if metadata is not None:
        _check_cache_key(cache_dir, metadata.get("key"), key)
        return _features_path(cache_dir)

    if not getattr(model, "frozen_eyes", False) or not hasattr(model, "frozen_encoder_readout"):
        raise TypeError("frozen-feature caching needs a JEPAWorldModel with frozen_eyes=True.")
    if len(dataset) == 0:
        raise ValueError("cannot cache frozen features for an empty dataset.")

    cache_dir.mkdir(parents=True, exist_ok=True)
    temp_path = cache_dir / (FEATURES_FILENAME + ".tmp")
    mapping_temp = cache_dir / (WINDOW_FRAMES_FILENAME + ".tmp")
    metadata_temp = cache_dir / (METADATA_FILENAME + ".tmp")
    device = torch.device(device)
    img_size = int(key["img_size"]) if "img_size" in key else getattr(dataset, "img_size", None)
    was_training = model.training
    model.eval()
    frame_map = _window_frame_indices(dataset)
    cache: np.memmap | None = None
    try:
        if frame_map is not None:
            unique_frames, inverse = np.unique(frame_map, return_inverse=True)
            window_frames = inverse.reshape(frame_map.shape).astype(np.int64)
            loader = DataLoader(
                _FrameRowsDataset(dataset, unique_frames), batch_size=batch_size, shuffle=False,
                num_workers=num_workers, pin_memory=(device.type == "cuda"),
            )  # fmt: skip
            batches = iter(loader)
            first = _normalize(next(batches), model, device, img_size=img_size)
            with torch.no_grad():
                features = model.frozen_encoder_readout(first.unsqueeze(1)).squeeze(1)
            count, dim = len(unique_frames), features.size(-1)
            cache = np.lib.format.open_memmap(temp_path, mode="w+", dtype="float32", shape=(count, dim))
            offset = 0
            while True:
                end = offset + features.size(0)
                cache[offset:end] = features.detach().cpu().float().numpy()
                offset = end
                if log_every and offset % log_every == 0:
                    print(f"[CleanJepa] cached frozen frame features {offset}/{count}")
                try:
                    batch = _normalize(next(batches), model, device, img_size=img_size)
                except StopIteration:
                    break
                with torch.no_grad():
                    features = model.frozen_encoder_readout(batch.unsqueeze(1)).squeeze(1)
            if offset != count:
                raise RuntimeError(f"cached {offset} frames but the dataset has {count}.")
            cache.flush()
            _close_memmap(cache)  # flush and close the memmap before the atomic rename
            cache = None
            with open(mapping_temp, "wb") as handle:
                np.save(handle, window_frames)
            metadata = {
                "format": CACHE_FORMAT,
                "key": dict(key),
                "layout": FRAME_LAYOUT,
                "shape": [count, dim],
                "dtype": "float32",
                "window_count": len(dataset),
                "steps": int(window_frames.shape[1]),
            }
            metadata_temp.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(temp_path, _features_path(cache_dir))
            os.replace(mapping_temp, _window_frames_path(cache_dir))
            os.replace(metadata_temp, _metadata_path(cache_dir))
            layout = FRAME_LAYOUT
        else:
            loader = DataLoader(
                dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                pin_memory=(device.type == "cuda"),
            )  # fmt: skip
            batches = iter(loader)
            first = _normalize(next(batches)["pixels"], model, device, img_size=img_size)
            with torch.no_grad():
                features = model.frozen_encoder_readout(first)
            count, steps, dim = len(dataset), features.size(1), features.size(-1)
            cache = np.lib.format.open_memmap(
                temp_path, mode="w+", dtype="float32", shape=(count, steps, dim)
            )
            offset = 0
            while True:
                end = offset + features.size(0)
                cache[offset:end] = features.detach().cpu().float().numpy()
                offset = end
                if log_every and offset % log_every == 0:
                    print(f"[CleanJepa] cached frozen features {offset}/{count}")
                try:
                    batch = _normalize(next(batches)["pixels"], model, device, img_size=img_size)
                except StopIteration:
                    break
                with torch.no_grad():
                    features = model.frozen_encoder_readout(batch)
            if offset != count:
                raise RuntimeError(f"cached {offset} windows but the dataset has {count}.")
            cache.flush()
            _close_memmap(cache)  # flush and close the memmap before the atomic rename
            cache = None
            metadata = {
                "format": CACHE_FORMAT,
                "key": dict(key),
                "layout": WINDOW_LAYOUT,
                "shape": [count, steps, dim],
                "dtype": "float32",
            }
            metadata_temp.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            os.replace(temp_path, _features_path(cache_dir))
            os.replace(metadata_temp, _metadata_path(cache_dir))
            layout = WINDOW_LAYOUT
        if log_every:
            print(f"[CleanJepa] built frozen-feature cache in {cache_dir} ({layout}, {count} rows)")
    except BaseException:
        _close_memmap(cache)
        cache = None
        temp_path.unlink(missing_ok=True)
        mapping_temp.unlink(missing_ok=True)
        metadata_temp.unlink(missing_ok=True)
        raise
    finally:
        model.train(was_training)
    return _features_path(cache_dir)


class FrozenFeatureDataset(Dataset):
    """Wrap a trajectory dataset and add its cached Frozen Eyes readout under `"features"`.

    Args:
        dataset: The same dataset (and item order) the cache was built from.
        cache_dir: Directory written by `build_frozen_feature_cache`.
        key: The fingerprint used to build the cache.
    """

    def __init__(self, dataset: Dataset, cache_dir: str | Path, key: Mapping[str, Any]):
        self.dataset = dataset
        self._cache_dir = Path(cache_dir)
        metadata = _read_metadata(self._cache_dir)
        if metadata is None:
            raise ValueError(f"no frozen-feature cache in {cache_dir}; build it first.")
        _check_cache_key(self._cache_dir, metadata.get("key"), key)
        layout = metadata.get("layout", WINDOW_LAYOUT)
        shape = tuple(metadata["shape"])
        self.features = np.load(_features_path(self._cache_dir), mmap_mode="r", allow_pickle=False)
        if tuple(self.features.shape) != shape:
            raise ValueError(f"frozen-feature cache {cache_dir} has shape {self.features.shape}, not {shape}.")
        if layout == WINDOW_LAYOUT:
            if len(shape) != 3 or shape[0] != len(dataset):
                raise ValueError(f"frozen-feature cache {cache_dir} shape {shape} does not match {len(dataset)} windows.")
            self.window_frames: np.ndarray | None = None
            self._has_window_frames = False
        elif layout == FRAME_LAYOUT:
            if len(shape) != 2:
                raise ValueError(f"frozen-feature frame cache {cache_dir} must have shape (num_frames, m).")
            window_frames = np.load(_window_frames_path(self._cache_dir), mmap_mode="r", allow_pickle=False)
            if window_frames.ndim != 2 or window_frames.shape[0] != len(dataset):
                raise ValueError(
                    f"frozen-feature cache {cache_dir} window mapping {window_frames.shape} "
                    f"does not match {len(dataset)} windows."
                )
            if window_frames.shape[1] != metadata.get("steps"):
                raise ValueError(f"frozen-feature cache {cache_dir} window mapping has the wrong step count.")
            if window_frames.size and (window_frames.min() < 0 or window_frames.max() >= shape[0]):
                raise ValueError(f"frozen-feature cache {cache_dir} window mapping references missing frames.")
            self.window_frames = window_frames
            self._has_window_frames = True
        else:
            raise ValueError(f"frozen-feature cache {cache_dir} has unknown layout {layout!r}.")

    def __getstate__(self) -> dict[str, Any]:
        # Reopen read-only memmaps in spawned workers instead of serializing the cache array.
        return {**self.__dict__, "features": None, "window_frames": None}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self.features = np.load(_features_path(self._cache_dir), mmap_mode="r", allow_pickle=False)
        if self._has_window_frames:
            self.window_frames = np.load(_window_frames_path(self._cache_dir), mmap_mode="r", allow_pickle=False)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = dict(self.dataset[index])
        if self.window_frames is None:
            readout = self.features[index]
        else:
            readout = self.features[np.asarray(self.window_frames[index], dtype=np.int64)]
        item["features"] = torch.from_numpy(np.array(readout, dtype="float32"))
        return item
