"""Standard image datasets and GPU-friendly batch transforms for representation JEPA.

Provides lazy-imported loaders for local class-structured image folders (`ImageFolderDataset`),
Hugging Face Datasets map-style and streaming splits (`HFImageDataset`), WebDataset shards
(`WebDatasetImageDataset`), a deterministic pure-PyTorch synthetic dataset
(`SyntheticImageDataset`), a unified factory (`build_image_dataset`), and pure-PyTorch GPU batch
augmentation helpers (`gpu_random_resized_crop`, `gpu_multiview_crop`, `gpu_color_jitter`).

Optional libraries (`PIL`, `datasets`, `webdataset`, `numpy`, `h5py`) are imported lazily inside
constructors and loaders so core CleanJepa stays torch-only.
"""

from __future__ import annotations

import dataclasses
import io
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, IterableDataset

from cleanjepa.configs.schema import DataConfig
from cleanjepa.data.frames import HDF5FrameDataset
from cleanjepa.data.hub import resolve_data
from cleanjepa.masking.multiview import (
    MultiViewGenerator,
    color_jitter_batch,
    random_resized_crop_batch,
)

_PIL_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"})
_TENSOR_EXTENSIONS = frozenset({".pt", ".pth", ".npy"})
_SUPPORTED_EXTENSIONS = _PIL_EXTENSIONS | _TENSOR_EXTENSIONS
_VALID_SOURCES = ("hdf5", "imagefolder", "hf", "webdataset", "synthetic")


def _import_pil() -> Any:
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError(
            "Pillow (`PIL`) is required to load image files. "
            "Install with: pip install 'cleanjepa[vision]'"
        ) from exc
    return Image


def _import_datasets() -> Any:
    try:
        import datasets
    except ImportError as exc:
        raise ImportError(
            "Hugging Face `datasets` is required for HFImageDataset. "
            "Install with: pip install 'cleanjepa[vision]'"
        ) from exc
    return datasets


def _import_webdataset() -> Any:
    try:
        import webdataset
    except ImportError as exc:
        raise ImportError(
            "`webdataset` is required for WebDatasetImageDataset. "
            "Install with: pip install 'cleanjepa[vision]'"
        ) from exc
    return webdataset


def _resize_chw_uint8(img: torch.Tensor, img_size: int | None) -> torch.Tensor:
    """Resize a (C, H, W) uint8 tensor to (C, img_size, img_size) uint8 if needed."""
    if img_size is None:
        return img
    _, h, w = img.shape
    if h == img_size and w == img_size:
        return img
    resized = F.interpolate(
        img.unsqueeze(0).to(dtype=torch.float32),
        size=(img_size, img_size),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)
    return resized.round().clamp(0.0, 255.0).to(dtype=torch.uint8)


def _tensor_to_chw_uint8(tensor: torch.Tensor, img_size: int | None = None) -> torch.Tensor:
    """Normalize any 2D/3D image tensor to contiguous (3, H, W) uint8."""
    t = tensor
    if t.ndim == 2:
        t = t.unsqueeze(0).expand(3, -1, -1).contiguous()
    elif t.ndim == 3:
        # Accept both (C, H, W) and (H, W, C); prefer CHW when ambiguous.
        if t.shape[0] not in (1, 3, 4) and t.shape[-1] in (1, 3, 4):
            t = t.permute(2, 0, 1).contiguous()
        if t.shape[0] == 1:
            t = t.expand(3, -1, -1).contiguous()
        elif t.shape[0] == 4:
            t = t[:3].contiguous()
    else:
        raise ValueError(f"Expected 2D or 3D image tensor, got shape {tuple(t.shape)}.")

    if t.dtype != torch.uint8:
        if t.is_floating_point():
            if (
                t.numel() > 0
                and float(t.min().item()) >= 0.0
                and float(t.max().item()) <= 1.0 + 1e-3
            ):
                t = (t * 255.0).round().clamp(0.0, 255.0).to(dtype=torch.uint8)
            else:
                t = t.round().clamp(0.0, 255.0).to(dtype=torch.uint8)
        else:
            t = t.clamp(0, 255).to(dtype=torch.uint8)

    return _resize_chw_uint8(t.contiguous(), img_size)


def _pil_to_chw_uint8(pil_img: Any, img_size: int | None = None) -> torch.Tensor:
    """Convert a PIL Image to a contiguous (3, H, W) uint8 tensor."""
    rgb = pil_img.convert("RGB")
    if img_size is not None and rgb.size != (img_size, img_size):
        resample = getattr(getattr(rgb, "Resampling", None), "BILINEAR", None)
        if resample is None:
            Image = _import_pil()
            resample = getattr(Image, "Resampling", Image).BILINEAR
        rgb = rgb.resize((img_size, img_size), resample=resample)
    return torch.from_numpy(np.array(rgb, dtype=np.uint8, copy=True)).permute(2, 0, 1).contiguous()


def _load_image_file(path: Path, img_size: int | None = None) -> torch.Tensor:
    """Load an image or tensor file (`.pt`/`.pth`, `.npy`, or Pillow image) as `(3, H, W)` uint8."""
    ext = path.suffix.lower()
    if ext in {".pt", ".pth"}:
        tensor = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Expected a torch.Tensor in {path}, got {type(tensor).__name__}.")
        return _tensor_to_chw_uint8(tensor, img_size=img_size)
    if ext == ".npy":
        return _tensor_to_chw_uint8(torch.from_numpy(np.load(path)), img_size=img_size)
    Image = _import_pil()
    with Image.open(path) as pil_img:
        return _pil_to_chw_uint8(pil_img, img_size=img_size)


def _to_chw_uint8(image: Any, img_size: int | None = None) -> torch.Tensor:
    """Convert a tensor, PIL Image, bytes buffer, HF dict, or ndarray to (3, H, W) uint8."""
    if isinstance(image, torch.Tensor):
        return _tensor_to_chw_uint8(image, img_size=img_size)
    if hasattr(image, "convert") and hasattr(image, "tobytes"):
        return _pil_to_chw_uint8(image, img_size=img_size)
    if isinstance(image, (bytes, bytearray, memoryview)):
        Image = _import_pil()
        with Image.open(io.BytesIO(bytes(image))) as pil_img:
            return _pil_to_chw_uint8(pil_img, img_size=img_size)
    if isinstance(image, Mapping):
        raw_bytes = image.get("bytes")
        if raw_bytes is not None:
            return _to_chw_uint8(raw_bytes, img_size=img_size)
        raw_path = image.get("path")
        if raw_path is not None:
            Image = _import_pil()
            with Image.open(str(raw_path)) as pil_img:
                return _pil_to_chw_uint8(pil_img, img_size=img_size)
    if hasattr(image, "__array__"):
        return _tensor_to_chw_uint8(torch.as_tensor(image), img_size=img_size)
    raise TypeError(f"Unsupported image object type: {type(image).__name__}")


def _parse_label(raw: Any) -> int:
    if raw is None:
        return 0
    if isinstance(raw, int):
        return raw
    if isinstance(raw, torch.Tensor):
        return int(raw.item())
    if isinstance(raw, (bytes, bytearray)):
        text = raw.decode("utf-8", errors="ignore").strip()
        return int(text) if text else 0
    if isinstance(raw, str):
        text = raw.strip()
        return int(text) if text else 0
    return int(raw)


class ImageFolderDataset(Dataset):
    """Class-structured local image folder dataset (`root/<class>/<file>`).

    Supports standard image formats (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`, `.tif`, `.tiff`) via
    lazy-imported Pillow, plus raw `.pt`/`.pth` (pure PyTorch) and `.npy` (lazy NumPy) tensor files
    so CPU tests can run even without Pillow installed.

    Args:
        root: Directory containing one subdirectory per class.
        img_size: Optional target spatial size `(img_size, img_size)`. When set, every image is
            resized so DataLoader collation works across folders with varying image resolutions.
        transform: Optional callable applied to each `(3, H, W)` uint8 tensor.
        return_labels: If True (default), `__getitem__` returns `(image, label)`; if False, returns
            `image` only.

    Attributes:
        classes: Sorted list of class directory names.
        class_to_idx: Mapping from class name to integer label in `[0, len(classes))`.
        samples: Sorted list of `(path, class_index)` pairs.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        img_size: int | None = None,
        transform: Callable[[torch.Tensor], Any] | None = None,
        return_labels: bool = True,
    ) -> None:
        super().__init__()
        root_path = Path(root)
        if not root_path.is_dir():
            raise FileNotFoundError(f"ImageFolderDataset root does not exist: {root_path}")

        class_dirs = sorted(
            p for p in root_path.iterdir() if p.is_dir() and not p.name.startswith(".")
        )
        if not class_dirs:
            raise ValueError(f"No class subdirectories found under {root_path}.")

        self.root = root_path
        self.img_size = img_size
        self.transform = transform
        self.return_labels = return_labels
        self.classes = [d.name for d in class_dirs]
        self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}

        samples: list[tuple[Path, int]] = []
        for class_dir in class_dirs:
            label = self.class_to_idx[class_dir.name]
            for path in sorted(class_dir.rglob("*")):
                if path.is_file() and path.suffix.lower() in _SUPPORTED_EXTENSIONS:
                    samples.append((path, label))

        if not samples:
            raise ValueError(
                f"No supported image or tensor files found under {root_path} "
                f"(supported extensions: {sorted(_SUPPORTED_EXTENSIONS)})."
            )
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def _load_file(self, path: Path) -> torch.Tensor:
        return _load_image_file(path, img_size=self.img_size)

    def __getitem__(self, index: int) -> tuple[Any, int] | Any:
        """Load item `index` as `((3, H, W) uint8 tensor, label)` (or tensor if `return_labels=False`)."""
        path, label = self.samples[index]
        img = self._load_file(path)
        if self.transform is not None:
            img = self.transform(img)
        if self.return_labels:
            return img, label
        return img


class HFImageDataset(Dataset):
    """Wrapper around Hugging Face `datasets` supporting map-style and streaming image splits.

    When `streaming=False` (default), constructs a map-style `torch.utils.data.Dataset` supporting
    random access (`__len__`, `__getitem__`, and `DataLoader` samplers). When `streaming=True`,
    returns an `HFStreamingImageDataset` (`IterableDataset` subclass) so `DataLoader` iterates
    lazily over streamed shards.

    Args:
        path: Hugging Face dataset name or local script/directory (ignored if `dataset` is passed).
        name: Optional dataset configuration/subset name.
        split: Dataset split (e.g. `"train"`, `"validation"`).
        streaming: If True, stream examples via an `IterableDataset` instead of downloading eagerly.
        image_key: Column name holding images (default `"image"`).
        label_key: Column name holding integer labels (default `"label"`, or `None` for unlabeled).
        img_size: Optional target spatial size `(img_size, img_size)`.
        transform: Optional callable applied to each `(3, H, W)` uint8 tensor.
        dataset: Optional already-loaded HF dataset (or sequence/iterable of dicts for offline use).
        **load_kwargs: Extra keyword arguments forwarded to `datasets.load_dataset`.
    """

    def __new__(cls, *args: Any, streaming: bool = False, **kwargs: Any) -> HFImageDataset:
        if cls is HFImageDataset and streaming:
            return super().__new__(HFStreamingImageDataset)
        return super().__new__(cls)

    def __init__(
        self,
        path: str | None = None,
        *,
        name: str | None = None,
        split: str = "train",
        streaming: bool = False,
        image_key: str = "image",
        label_key: str | None = "label",
        img_size: int | None = None,
        transform: Callable[[torch.Tensor], Any] | None = None,
        dataset: Any = None,
        **load_kwargs: Any,
    ) -> None:
        super().__init__()
        self.path = path
        self.name = name
        self.split = split
        self.streaming = bool(streaming)
        self.image_key = image_key
        self.label_key = label_key
        self.img_size = img_size
        self.transform = transform

        if dataset is not None:
            self._dataset = dataset
        else:
            if not path:
                raise ValueError("HFImageDataset requires either `path` or an existing `dataset`.")
            datasets_mod = _import_datasets()
            self._dataset = datasets_mod.load_dataset(
                path,
                name=name,
                split=split,
                streaming=self.streaming,
                **load_kwargs,
            )

    def _format_row(self, row: Mapping[str, Any]) -> tuple[Any, int]:
        if self.image_key not in row:
            raise KeyError(
                f"Column {self.image_key!r} not found in HF dataset row (available: {list(row.keys())})."
            )
        img = _to_chw_uint8(row[self.image_key], img_size=self.img_size)
        if self.transform is not None:
            img = self.transform(img)
        label = _parse_label(row.get(self.label_key)) if self.label_key is not None else 0
        return img, label

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        """Return `(image, label)` for map-style HF dataset item `index`."""
        return self._format_row(self._dataset[index])


class HFStreamingImageDataset(IterableDataset, HFImageDataset):
    """Streaming `IterableDataset` view of a Hugging Face `datasets` image split."""

    def __iter__(self) -> Iterator[tuple[Any, int]]:
        for row in self._dataset:
            yield self._format_row(row)


class WebDatasetImageDataset(IterableDataset):
    """Lazy-imported `webdataset` shard loader yielding `(image, label)` tuples.

    Args:
        urls: Brace-expanded shard pattern (e.g. `"/data/imagenet-{000000..000127}.tar"`) or
            sequence of shard paths/URLs.
        img_size: Optional target spatial size `(img_size, img_size)`.
        image_key: WebDataset extension selector for images (default `"jpg;png;jpeg;webp"`).
        label_key: WebDataset extension selector for class labels (default `"cls"`, or `None`).
        shuffle_buffer: Shuffle buffer size passed to `WebDataset.shuffle` (`0` disables shuffle).
        resampled: Passed to `webdataset.WebDataset(..., resampled=resampled)`.
        transform: Optional callable applied to each `(3, H, W)` uint8 tensor.
        pipeline: Optional pre-built iterable of `(image, label)` or `(image,)` tuples (useful for
            offline tests without `webdataset` installed).
    """

    def __init__(
        self,
        urls: str | Sequence[str],
        *,
        img_size: int | None = None,
        image_key: str = "jpg;png;jpeg;webp",
        label_key: str | None = "cls",
        shuffle_buffer: int = 0,
        resampled: bool = False,
        transform: Callable[[torch.Tensor], Any] | None = None,
        pipeline: Any = None,
    ) -> None:
        super().__init__()
        self.urls = urls
        self.img_size = img_size
        self.image_key = image_key
        self.label_key = label_key
        self.shuffle_buffer = int(shuffle_buffer)
        self.resampled = bool(resampled)
        self.transform = transform

        if pipeline is not None:
            self._pipeline = pipeline
        else:
            if not urls:
                raise ValueError("WebDatasetImageDataset requires non-empty `urls`.")
            wds = _import_webdataset()
            ds = wds.WebDataset(urls, resampled=self.resampled)
            if self.shuffle_buffer > 0:
                ds = ds.shuffle(self.shuffle_buffer)
            ds = ds.decode("pil")
            if self.label_key is not None:
                ds = ds.to_tuple(self.image_key, self.label_key)
            else:
                ds = ds.to_tuple(self.image_key)
            self._pipeline = ds

    def __iter__(self) -> Iterator[tuple[Any, int]]:
        for sample in self._pipeline:
            if isinstance(sample, (tuple, list)):
                raw_img = sample[0]
                raw_label = sample[1] if len(sample) > 1 else 0
            else:
                raw_img = sample
                raw_label = 0
            img = _to_chw_uint8(raw_img, img_size=self.img_size)
            if self.transform is not None:
                img = self.transform(img)
            yield img, _parse_label(raw_label)



class SyntheticImageDataset(Dataset):
    """Deterministic pure-PyTorch synthetic clustered image dataset for CPU smoke tests.

    Each class has a distinct RGB color prototype and spatial quadrant pattern plus bounded
    per-sample noise so representation learning and linear/kNN probing have real learnable signal
    with zero external downloads or optional dependencies.

    Args:
        num_samples: Total number of images in the dataset.
        img_size: Square spatial resolution `(img_size, img_size)`.
        num_classes: Number of distinct classes (`>= 2`).
        seed: Random seed controlling class assignments and noise.
        transform: Optional callable applied to each `(3, H, W)` uint8 tensor.
    """

    def __init__(
        self,
        num_samples: int = 256,
        img_size: int = 32,
        num_classes: int = 4,
        seed: int = 0,
        transform: Callable[[torch.Tensor], Any] | None = None,
    ) -> None:
        super().__init__()
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}.")
        if img_size < 4:
            raise ValueError(f"img_size must be >= 4, got {img_size}.")
        if num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {num_classes}.")

        self.num_samples = int(num_samples)
        self.img_size = int(img_size)
        self.num_classes = int(num_classes)
        self.seed = int(seed)
        self.transform = transform
        self.classes = [f"class_{i}" for i in range(self.num_classes)]
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}

        gen = torch.Generator().manual_seed(self.seed)
        # Class prototypes: distinct base colors + spatial harmonic signature per class.
        colors = torch.randint(
            40, 215, (self.num_classes, 3, 1, 1), generator=gen, dtype=torch.float32
        )
        yy = torch.linspace(-1.0, 1.0, self.img_size).view(1, 1, self.img_size, 1)
        xx = torch.linspace(-1.0, 1.0, self.img_size).view(1, 1, 1, self.img_size)
        freqs = torch.arange(1, self.num_classes + 1, dtype=torch.float32).view(
            self.num_classes, 1, 1, 1
        )
        pattern = 35.0 * torch.sin(freqs * yy * 2.0 + freqs * xx)
        self._prototypes = (colors + pattern).clamp(0.0, 255.0)  # (K, 3, H, W)

        self._labels = torch.arange(self.num_samples, dtype=torch.long) % self.num_classes
        perm = torch.randperm(self.num_samples, generator=gen)
        self._labels = self._labels[perm]
        noise = (
            torch.randn((self.num_samples, 3, self.img_size, self.img_size), generator=gen) * 12.0
        )
        self._images = (
            (self._prototypes[self._labels] + noise).round().clamp(0.0, 255.0).to(torch.uint8)
        )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple[Any, int]:
        """Return `((3, H, W) uint8 tensor, int label)`."""
        img: Any = self._images[index]
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self._labels[index].item())


class _HDF5ImageDataset(Dataset):
    """Adapter presenting `HDF5FrameDataset` frames in the uniform `(C, H, W) uint8, label` format."""

    def __init__(
        self,
        path: str,
        *,
        img_size: int | None = None,
        transform: Callable[[torch.Tensor], Any] | None = None,
    ) -> None:
        super().__init__()
        self._inner = HDF5FrameDataset(path)
        self.img_size = img_size
        self.transform = transform

    def __len__(self) -> int:
        return len(self._inner)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        frame = self._inner[index]  # (H, W, C) uint8
        img = _tensor_to_chw_uint8(frame.permute(2, 0, 1).contiguous(), img_size=self.img_size)
        if self.transform is not None:
            img = self.transform(img)
        return img, 0


def _as_data_mapping(
    cfg: DataConfig | Mapping[str, object],
    overrides: Mapping[str, object],
) -> dict[str, Any]:
    if isinstance(cfg, Mapping):
        mapped: dict[str, Any] = dict(cfg)
    elif dataclasses.is_dataclass(cfg) and not isinstance(cfg, type):
        mapped = {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)}
        extra = mapped.pop("extra", None)
        if isinstance(extra, Mapping):
            mapped = {**extra, **mapped}
    else:
        raise TypeError(f"Expected Mapping or DataConfig, got {type(cfg).__name__}")
    mapped.update(overrides)
    return mapped


_SPLIT_DIR_NAMES = frozenset({"train", "val", "valid", "validation", "test", "eval"})


def _resolve_imagefolder_root(path: str | Path, split: str | None) -> Path:
    base = Path(path)
    if split:
        candidate = base / split
        if candidate.is_dir():
            has_subdirs = any(
                p.is_dir() and not p.name.startswith(".") for p in candidate.iterdir()
            )
            if has_subdirs:
                return candidate
            raise FileNotFoundError(
                f"ImageFolder split directory {candidate} has no class subdirectories."
            )
        if base.is_dir():
            for child in base.iterdir():
                if child.is_dir() and child.name.lower() in _SPLIT_DIR_NAMES:
                    if any(p.is_dir() and not p.name.startswith(".") for p in child.iterdir()):
                        raise FileNotFoundError(
                            f"ImageFolder split {split!r} not found under {base} "
                            f"(found split directory {child.name!r})."
                        )
    return base


def build_image_dataset(
    cfg: DataConfig | Mapping[str, object],
    **overrides: object,
) -> Dataset:
    """Build a standardized image dataset from a `DataConfig` or config mapping.

    Every dataset returned by this factory yields `(image, label)` tuples where `image` is a
    `(3, H, W)` `torch.uint8` tensor (resized to `img_size` if requested, or transformed by
    `transform` if provided) and `label` is an `int` (`0` for unlabeled sources such as HDF5).

    Args:
        cfg: `DataConfig` or mapping specifying `source`, `path`, `split`, and optional source keys.
        **overrides: Runtime overrides merged on top of `cfg` (e.g. `img_size=224`, `split="val"`,
            `transform=...`).

    Returns:
        A `torch.utils.data.Dataset` (or `IterableDataset` for streaming HF / WebDataset).

    Raises:
        ValueError: Unknown `source` or missing required path for that source.
    """
    mapping = _as_data_mapping(cfg, overrides)
    source = str(mapping.get("source", "hdf5")).lower()
    img_size_raw = mapping.get("img_size")
    img_size = None if img_size_raw is None else int(img_size_raw)
    transform = mapping.get("transform")
    if transform is not None and not callable(transform):
        raise TypeError(f"transform must be callable or None, got {type(transform).__name__}")

    if source == "hdf5":
        raw_path = str(mapping.get("path", ""))
        if not raw_path:
            raise ValueError("source='hdf5' requires a non-empty `path`.")
        resolved_path, _ = resolve_data(raw_path)
        return _HDF5ImageDataset(resolved_path, img_size=img_size, transform=transform)

    if source == "imagefolder":
        raw_path = str(mapping.get("path", ""))
        if not raw_path:
            raise ValueError("source='imagefolder' requires a non-empty `path`.")
        split = mapping.get("split")
        root = _resolve_imagefolder_root(raw_path, None if split is None else str(split))
        return ImageFolderDataset(
            root,
            img_size=img_size,
            transform=transform,
            return_labels=bool(mapping.get("return_labels", True)),
        )

    if source == "hf":
        raw_path = mapping.get("path")
        dataset_obj = mapping.get("dataset")
        if not raw_path and dataset_obj is None:
            raise ValueError("source='hf' requires a non-empty `path` (or `dataset`).")
        return HFImageDataset(
            None if not raw_path else str(raw_path),
            name=None if mapping.get("name") is None else str(mapping["name"]),
            split=str(mapping.get("split", "train")),
            streaming=bool(mapping.get("streaming", False)),
            image_key=str(mapping.get("image_key", "image")),
            label_key=None
            if mapping.get("label_key", "label") is None
            else str(mapping.get("label_key", "label")),
            img_size=img_size,
            transform=transform,
            dataset=dataset_obj,
        )

    if source == "webdataset":
        urls = mapping.get("urls", mapping.get("path"))
        pipeline_obj = mapping.get("pipeline")
        if not urls and pipeline_obj is None:
            raise ValueError(
                "source='webdataset' requires non-empty `path` or `urls` (or `pipeline`)."
            )
        return WebDatasetImageDataset(
            urls if urls is not None else "",
            img_size=img_size,
            image_key=str(mapping.get("image_key", "jpg;png;jpeg;webp")),
            label_key=None
            if mapping.get("label_key", "cls") is None
            else str(mapping.get("label_key", "cls")),
            shuffle_buffer=int(mapping.get("shuffle_buffer", 0)),
            resampled=bool(mapping.get("resampled", False)),
            transform=transform,
            pipeline=pipeline_obj,
        )

    if source == "synthetic":
        return SyntheticImageDataset(
            num_samples=int(mapping.get("num_samples", 256)),
            img_size=32 if img_size is None else img_size,
            num_classes=int(mapping.get("num_classes", 4)),
            seed=int(mapping.get("seed", 0)),
            transform=transform,
        )

    raise ValueError(f"Unknown data source {source!r}; valid sources are {list(_VALID_SOURCES)}.")


def gpu_random_resized_crop(
    images: torch.Tensor,
    size: int | tuple[int, int],
    *,
    scale: tuple[float, float] = (0.08, 1.0),
    ratio: tuple[float, float] = (0.75, 4.0 / 3.0),
    hflip_prob: float = 0.5,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """GPU-friendly vectorized random resized crop + horizontal flip via `F.grid_sample`.

    Args:
        images: Image batch `(B, C, H, W)` (float or uint8, CPU or GPU).
        size: Output spatial size `S` or `(H_out, W_out)`.
        scale: `(min, max)` cropped area fraction.
        ratio: `(min, max)` aspect ratio.
        hflip_prob: Horizontal flip probability in `[0, 1]`.
        generator: Optional `torch.Generator` for reproducibility.

    Returns:
        Cropped batch `(B, C, H_out, W_out)` on `images.device`.
    """
    return random_resized_crop_batch(
        images,
        size,
        scale=scale,
        ratio=ratio,
        hflip_prob=hflip_prob,
        generator=generator,
    )


def gpu_multiview_crop(
    images: torch.Tensor,
    *,
    num_global_views: int = 2,
    num_local_views: int = 6,
    global_size: int | tuple[int, int] | None = None,
    local_size: int | tuple[int, int] | None = None,
    global_scale: tuple[float, float] = (0.4, 1.0),
    local_scale: tuple[float, float] = (0.05, 0.4),
    ratio: tuple[float, float] = (0.75, 4.0 / 3.0),
    hflip_prob: float = 0.5,
    color_jitter: float = 0.0,
    generator: torch.Generator | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Generate `(global_views, local_views)` on GPU/CPU in pure PyTorch.

    Args:
        images: Image batch `(B, C, H, W)`.
        num_global_views: Number of global crops.
        num_local_views: Number of local crops.
        global_size: Spatial size for global views (`None` preserves input size).
        local_size: Spatial size for local views (`None` matches `global_size`).
        global_scale: Area fraction bounds for global crops.
        local_scale: Area fraction bounds for local crops.
        ratio: Aspect ratio bounds.
        hflip_prob: Horizontal flip probability per view.
        color_jitter: Optional color jitter strength (`0.0` disables jitter).
        generator: Optional `torch.Generator` for reproducibility.

    Returns:
        `(global_views, local_views)` lists of `(B, C, H_v, W_v)` tensors.
    """
    view_gen = MultiViewGenerator(
        num_global_views=num_global_views,
        num_local_views=num_local_views,
        global_size=global_size,
        local_size=local_size,
        global_scale=global_scale,
        local_scale=local_scale,
        aspect_ratio=ratio,
        hflip_prob=hflip_prob,
        color_jitter=color_jitter,
    )
    return view_gen(images, generator=generator)


def gpu_color_jitter(
    images: torch.Tensor,
    *,
    brightness: float = 0.4,
    contrast: float = 0.4,
    saturation: float = 0.2,
    prob: float = 0.8,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """GPU-friendly pure-PyTorch brightness/contrast/saturation jitter on `(B, C, H, W)`."""
    return color_jitter_batch(
        images,
        brightness=brightness,
        contrast=contrast,
        saturation=saturation,
        prob=prob,
        generator=generator,
    )
