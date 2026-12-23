"""Multimodal image-text datasets and deterministic tokenizers for VL-JEPA.

Provides a zero-dependency deterministic word hash tokenizer (`SimpleHashTokenizer`), an optional
lazy Hugging Face tokenizer wrapper (`HFTokenizerAdapter`), JSONL/JSON manifest pair loading
(`MultimodalPairDataset`), lazy Hugging Face image-text dataset loading (`HFMultimodalDataset`),
a deterministic pure-PyTorch paired image-caption benchmark (`SyntheticMultimodalDataset`), and a
unified factory (`build_multimodal_dataset`).

Optional libraries (`PIL`, `datasets`, `transformers`, `numpy`) are imported lazily inside
constructors and loaders so core CleanJepa stays torch-only.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset, IterableDataset

from cleanjepa.configs.schema import DataConfig
from cleanjepa.data.video import (
    SyntheticVideoDataset,
    _normalize_clip_tensor,
    load_clip_file,
)
from cleanjepa.data.vision import (
    _as_data_mapping,
    _load_image_file,
    _to_chw_uint8,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+|[^\s\w]")
_VALID_MULTIMODAL_SOURCES = ("jsonl", "hf", "synthetic", "video_jsonl", "synthetic_video")

_SYNTHETIC_COLORS: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("red", (225.0, 45.0, 45.0)),
    ("blue", (45.0, 85.0, 230.0)),
    ("green", (45.0, 205.0, 75.0)),
    ("yellow", (235.0, 215.0, 40.0)),
    ("cyan", (40.0, 210.0, 220.0)),
    ("magenta", (220.0, 50.0, 200.0)),
    ("orange", (235.0, 130.0, 35.0)),
    ("purple", (145.0, 65.0, 225.0)),
)
_SYNTHETIC_SHAPES: tuple[str, ...] = (
    "circle",
    "square",
    "horizontal stripe",
    "vertical stripe",
    "cross",
    "diamond",
    "ring",
    "checkerboard",
)
_SYNTHETIC_BACKGROUNDS: tuple[tuple[str, float], ...] = (
    ("dark", 35.0),
    ("light", 210.0),
)
_CAPTION_TEMPLATES: tuple[str, ...] = (
    "a photo of a {color} {shape} on a {bg} background",
    "an image showing a {color} {shape} against a {bg} canvas",
    "a clear picture of a {color} {shape} on a {bg} surface",
    "a centered {color} {shape} over a {bg} background",
)


def _import_transformers() -> Any:
    try:
        import transformers
    except ImportError as exc:
        raise ImportError(
            "Hugging Face `transformers` is required for HFTokenizerAdapter. "
            "Install with: pip install 'cleanjepa[multimodal]'"
        ) from exc
    return transformers


def _import_datasets_multimodal() -> Any:
    try:
        import datasets
    except ImportError as exc:
        raise ImportError(
            "Hugging Face `datasets` is required for HFMultimodalDataset. "
            "Install with: pip install 'cleanjepa[multimodal]'"
        ) from exc
    return datasets


def _extract_caption(row: Mapping[str, Any], text_key: str) -> str:
    if text_key in row and row[text_key] is not None:
        raw = row[text_key]
    elif text_key == "text" and "caption" in row and row["caption"] is not None:
        raw = row["caption"]
    else:
        raise KeyError(
            f"Text column {text_key!r} not found in record (available: {list(row.keys())})."
        )
    if isinstance(raw, (list, tuple)):
        for entry in raw:
            if entry is not None and str(entry).strip():
                return str(entry)
        return ""
    return str(raw)


def _parse_optional_label(row: Mapping[str, Any], label_key: str | None) -> int:
    if label_key is None or label_key not in row or row[label_key] is None:
        return 0
    val = row[label_key]
    if isinstance(val, torch.Tensor):
        return int(val.item())
    return int(val)


class SimpleHashTokenizer:
    """Deterministic pure-Python word hash tokenizer with zero external dependencies.

    Maps lowercased alphanumeric words and punctuation symbols into `[0, vocab_size)` via
    `hashlib.blake2b` (stable across Python processes and platforms), strictly avoiding collisions
    with `{pad_token_id, bos_token_id, eos_token_id}`.

    Args:
        vocab_size: Total vocabulary size (`>= 4`, default 8192).
        max_length: Fixed padded sequence length `L` (`>= 2`, default 32).
        pad_token_id: Padding token ID (default 0).
        bos_token_id: Beginning-of-sequence token ID (default 1).
        eos_token_id: End-of-sequence token ID (default 2).
    """

    def __init__(
        self,
        vocab_size: int = 8192,
        max_length: int = 32,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
    ) -> None:
        if vocab_size < 4:
            raise ValueError(f"vocab_size must be >= 4, got {vocab_size}.")
        if max_length < 2:
            raise ValueError(f"max_length must be >= 2, got {max_length}.")
        specials = (int(pad_token_id), int(bos_token_id), int(eos_token_id))
        if len(set(specials)) != 3 or any(not (0 <= s < vocab_size) for s in specials):
            raise ValueError(
                f"Special token IDs {specials} must be distinct integers in [0, {vocab_size})."
            )

        self.vocab_size = int(vocab_size)
        self.max_length = int(max_length)
        self.pad_token_id = int(pad_token_id)
        self.bos_token_id = int(bos_token_id)
        self.eos_token_id = int(eos_token_id)
        self._sorted_specials = tuple(sorted(specials))
        self._num_content_ids = self.vocab_size - 3

    def tokenize(self, text: str) -> list[str]:
        """Split `text` into lowercased alphanumeric words and punctuation tokens."""
        return _TOKEN_RE.findall(text.lower())

    def token_to_id(self, token: str) -> int:
        """Deterministically hash `token` to a non-special ID in `[0, vocab_size)`."""
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        slot = int.from_bytes(digest, byteorder="little", signed=False) % self._num_content_ids
        for special_id in self._sorted_specials:
            if slot >= special_id:
                slot += 1
        return slot

    def encode(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a single string to `(input_ids, attention_mask)` of shape `(L,)` int64."""
        max_content = self.max_length - 2
        tokens = self.tokenize(text)[:max_content]
        ids = [self.bos_token_id, *(self.token_to_id(tok) for tok in tokens), self.eos_token_id]
        seq_len = len(ids)

        input_ids = torch.full((self.max_length,), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((self.max_length,), dtype=torch.long)
        input_ids[:seq_len] = torch.tensor(ids, dtype=torch.long)
        attention_mask[:seq_len] = 1
        return input_ids, attention_mask

    def encode_batch(self, texts: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a sequence of `B` strings to `(input_ids, attention_mask)` of shape `(B, L)`."""
        if not texts:
            empty = torch.empty((0, self.max_length), dtype=torch.long)
            return empty, empty.clone()
        encoded = [self.encode(text) for text in texts]
        ids = torch.stack([pair[0] for pair in encoded], dim=0)
        masks = torch.stack([pair[1] for pair in encoded], dim=0)
        return ids, masks

    def __call__(self, text: str | Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a single string `(L,)` or sequence of strings `(B, L)`."""
        if isinstance(text, str):
            return self.encode(text)
        return self.encode_batch(text)


class HFTokenizerAdapter:
    """Lazy-imported adapter around Hugging Face `AutoTokenizer` matching `SimpleHashTokenizer`.

    Args:
        pretrained_name_or_path: Model or tokenizer identifier for `AutoTokenizer.from_pretrained`
            (ignored when `tokenizer` is provided).
        max_length: Fixed padded sequence length `L` (default 32).
        tokenizer: Optional pre-loaded Hugging Face tokenizer (useful for offline tests).
        **kwargs: Extra keyword arguments forwarded to `AutoTokenizer.from_pretrained`.
    """

    def __init__(
        self,
        pretrained_name_or_path: str | None = None,
        *,
        max_length: int = 32,
        tokenizer: Any = None,
        **kwargs: Any,
    ) -> None:
        if max_length < 1:
            raise ValueError(f"max_length must be >= 1, got {max_length}.")
        self.max_length = int(max_length)
        if tokenizer is not None:
            self._tokenizer = tokenizer
        else:
            if not pretrained_name_or_path:
                raise ValueError(
                    "HFTokenizerAdapter requires `pretrained_name_or_path` or `tokenizer`."
                )
            transformers = _import_transformers()
            self._tokenizer = transformers.AutoTokenizer.from_pretrained(
                pretrained_name_or_path, **kwargs
            )

        if getattr(self._tokenizer, "pad_token_id", None) is None:
            eos = getattr(self._tokenizer, "eos_token", None)
            if eos is not None and hasattr(self._tokenizer, "pad_token"):
                self._tokenizer.pad_token = eos
        self.pad_token_id = int(getattr(self._tokenizer, "pad_token_id", 0) or 0)
        try:
            tok_len: int | None = len(self._tokenizer)
        except TypeError:
            tok_len = None
        vocab_attr = getattr(self._tokenizer, "vocab_size", None)
        if tok_len is not None and vocab_attr is not None:
            self.vocab_size = max(int(tok_len), int(vocab_attr))
        elif tok_len is not None:
            self.vocab_size = int(tok_len)
        elif vocab_attr is not None:
            self.vocab_size = int(vocab_attr)
        else:
            raise ValueError("Tokenizer must define either __len__ or vocab_size.")

    def encode_batch(self, texts: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `B` strings to `(input_ids, attention_mask)` of shape `(B, L)` int64."""
        if not texts:
            empty = torch.empty((0, self.max_length), dtype=torch.long)
            return empty, empty.clone()
        out = self._tokenizer(
            list(texts),
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        ids = torch.as_tensor(out["input_ids"], dtype=torch.long)
        if "attention_mask" in out:
            mask = torch.as_tensor(out["attention_mask"], dtype=torch.long)
        else:
            mask = (ids != self.pad_token_id).to(dtype=torch.long)
        if ids.ndim == 1:
            ids = ids.unsqueeze(0)
            mask = mask.unsqueeze(0)
        return ids, mask

    def encode(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a single string to `(input_ids, attention_mask)` of shape `(L,)` int64."""
        ids, mask = self.encode_batch([text])
        return ids[0], mask[0]

    def __call__(self, text: str | Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a single string `(L,)` or sequence of strings `(B, L)`."""
        if isinstance(text, str):
            return self.encode(text)
        return self.encode_batch(text)


def _load_manifest_records(manifest_path: Path) -> list[dict[str, Any]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Multimodal manifest does not exist: {manifest_path}")
    text = manifest_path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if manifest_path.suffix.lower() == ".json":
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [dict(item) for item in parsed]
        if isinstance(parsed, Mapping):
            for key in ("records", "data", "samples", "items"):
                if isinstance(parsed.get(key), list):
                    return [dict(item) for item in parsed[key]]
        raise ValueError(f"Expected a JSON list of records in {manifest_path}.")

    records: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        item = json.loads(line)
        if not isinstance(item, Mapping):
            raise ValueError(f"Line {line_no} in {manifest_path} is not a JSON object.")
        records.append(dict(item))
    return records


def _load_image_entry(entry: Any, *, image_root: Path | None, img_size: int | None) -> torch.Tensor:
    if isinstance(entry, (str, Path)):
        path = Path(entry)
        if not path.is_absolute() and image_root is not None:
            path = image_root / path
        if not path.is_file():
            raise FileNotFoundError(f"Image file referenced by manifest does not exist: {path}")
        return _load_image_file(path, img_size=img_size)
    return _to_chw_uint8(entry, img_size=img_size)


class MultimodalPairDataset(Dataset):
    """JSONL/JSON image-text pair dataset returning `(image, input_ids, attention_mask, label)`.

    Reads JSONL or JSON manifests containing `{"image": ..., "text": ..., "label": optional}`
    records (also accepting `"caption"` when `"text"` is absent). Image paths support lazy Pillow
    loading (`.png`, `.jpg`, etc.) plus pure-PyTorch `.pt`/`.pth` and lazy `.npy` tensors.

    Args:
        manifest_path: Path to a `.jsonl` or `.json` manifest (ignored if `records` is provided).
        records: Optional in-memory sequence of record mappings.
        image_root: Base directory for resolving relative image paths (defaults to
            `manifest_path.parent` when `manifest_path` is provided).
        tokenizer: Tokenizer implementing `encode(str) -> (input_ids, attention_mask)` (defaults
            to `SimpleHashTokenizer()`).
        img_size: Optional target spatial size `(img_size, img_size)`.
        image_key: Field name holding image path or object (default `"image"`).
        text_key: Field name holding text caption (default `"text"`, falls back to `"caption"`).
        label_key: Optional field name holding integer class label (default `"label"`).
        transform: Optional callable applied to each `(3, H, W)` uint8 image tensor.
    """

    def __init__(
        self,
        manifest_path: str | Path | None = None,
        *,
        records: Sequence[Mapping[str, Any]] | None = None,
        image_root: str | Path | None = None,
        tokenizer: Any = None,
        img_size: int | None = None,
        image_key: str = "image",
        text_key: str = "text",
        label_key: str | None = "label",
        transform: Callable[[torch.Tensor], Any] | None = None,
    ) -> None:
        super().__init__()
        if records is not None:
            self.records: list[dict[str, Any]] = [dict(r) for r in records]
            self.manifest_path: Path | None = (
                Path(manifest_path) if manifest_path is not None else None
            )
            self.image_root: Path | None = Path(image_root) if image_root is not None else None
        else:
            if manifest_path is None:
                raise ValueError(
                    "MultimodalPairDataset requires either `manifest_path` or `records`."
                )
            mpath = Path(manifest_path)
            self.manifest_path = mpath
            self.records = _load_manifest_records(mpath)
            self.image_root = Path(image_root) if image_root is not None else mpath.parent

        if not self.records:
            raise ValueError("MultimodalPairDataset received zero records.")

        self.tokenizer = tokenizer if tokenizer is not None else SimpleHashTokenizer()
        self.img_size = img_size
        self.image_key = image_key
        self.text_key = text_key
        self.label_key = label_key
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[Any, torch.Tensor, torch.Tensor, int]:
        """Return `(image (3, H, W) uint8, input_ids (L,), attention_mask (L,), label)`."""
        row = self.records[index]
        if self.image_key not in row:
            raise KeyError(
                f"Image column {self.image_key!r} not found in record "
                f"(available: {list(row.keys())})."
            )
        img: Any = _load_image_entry(
            row[self.image_key], image_root=self.image_root, img_size=self.img_size
        )
        if self.transform is not None:
            img = self.transform(img)
        caption = _extract_caption(row, self.text_key)
        input_ids, attention_mask = self.tokenizer.encode(caption)
        label = _parse_optional_label(row, self.label_key)
        return img, input_ids, attention_mask, label


def _load_video_entry(
    entry: Any,
    *,
    video_root: Path | None,
    num_frames: int,
    frame_stride: int,
    sampling: str,
    backend: str,
    img_size: int | None,
) -> torch.Tensor:
    if isinstance(entry, (str, Path)):
        path = Path(entry)
        if not path.is_absolute() and video_root is not None:
            path = video_root / path
        if not path.is_file():
            raise FileNotFoundError(f"Video file referenced by manifest does not exist: {path}")
        return load_clip_file(
            path,
            num_frames=num_frames,
            frame_stride=frame_stride,
            sampling=sampling,
            backend=backend,
            img_size=img_size,
        )
    return _normalize_clip_tensor(
        torch.as_tensor(entry),
        num_frames=num_frames,
        frame_stride=frame_stride,
        sampling=sampling,
        img_size=img_size,
    )


class VideoTextDataset(MultimodalPairDataset):
    """JSONL/JSON video-text pair dataset returning `(clip, input_ids, attention_mask, label)`.

    Reads the same manifests as `MultimodalPairDataset` but with `{"video": ..., "text": ...,
    "label": optional}` records. Video entries may be container paths (decoded lazily through the
    existing `[video]` backends) or `.pt`/`.pth`/`.npy` tensors `(T, C, H, W)` for CPU-only tests.
    """

    def __init__(
        self,
        manifest_path: str | Path | None = None,
        *,
        records: Sequence[Mapping[str, Any]] | None = None,
        video_root: str | Path | None = None,
        tokenizer: Any = None,
        num_frames: int = 8,
        frame_stride: int = 1,
        sampling: str = "uniform",
        backend: str = "auto",
        img_size: int | None = None,
        video_key: str = "video",
        text_key: str = "text",
        label_key: str | None = "label",
        transform: Callable[[torch.Tensor], Any] | None = None,
    ) -> None:
        super().__init__(
            manifest_path,
            records=records,
            image_root=video_root,
            tokenizer=tokenizer,
            img_size=img_size,
            image_key=video_key,
            text_key=text_key,
            label_key=label_key,
            transform=transform,
        )
        self.num_frames = int(num_frames)
        self.frame_stride = int(frame_stride)
        self.sampling = sampling
        self.backend = backend

    def __getitem__(self, index: int) -> tuple[Any, torch.Tensor, torch.Tensor, int]:
        """Return `(clip (T, 3, H, W) uint8, input_ids (L,), attention_mask (L,), label)`."""
        row = self.records[index]
        if self.image_key not in row:
            raise KeyError(
                f"Video column {self.image_key!r} not found in record "
                f"(available: {list(row.keys())})."
            )
        clip = _load_video_entry(
            row[self.image_key],
            video_root=self.image_root,
            num_frames=self.num_frames,
            frame_stride=self.frame_stride,
            sampling=self.sampling,
            backend=self.backend,
            img_size=self.img_size,
        )
        if self.transform is not None:
            clip = self.transform(clip)
        caption = _extract_caption(row, self.text_key)
        input_ids, attention_mask = self.tokenizer.encode(caption)
        label = _parse_optional_label(row, self.label_key)
        return clip, input_ids, attention_mask, label


class HFMultimodalDataset(Dataset):
    """Lazy wrapper around Hugging Face `datasets` for paired image-text splits.

    Returns a map-style `Dataset` when `streaming=False` (default) and an
    `HFStreamingMultimodalDataset` (`IterableDataset` subclass) when `streaming=True`.

    Args:
        path: Hugging Face dataset name or local path (ignored when `dataset` is provided).
        name: Optional dataset configuration/subset name.
        split: Dataset split (default `"train"`).
        streaming: If True, stream rows via an `IterableDataset`.
        image_key: Column name holding images (default `"image"`).
        text_key: Column name holding captions (default `"text"`, falls back to `"caption"`).
        label_key: Optional column name holding integer labels (default `"label"`).
        tokenizer: Tokenizer implementing `encode(str)` (defaults to `SimpleHashTokenizer()`).
        img_size: Optional target spatial size `(img_size, img_size)`.
        transform: Optional callable applied to each `(3, H, W)` uint8 image tensor.
        dataset: Optional pre-loaded HF dataset or sequence/iterable of dicts for offline tests.
        **load_kwargs: Extra keyword arguments forwarded to `datasets.load_dataset`.
    """

    def __new__(cls, *args: Any, streaming: bool = False, **kwargs: Any) -> HFMultimodalDataset:
        if cls is HFMultimodalDataset and streaming:
            return super().__new__(HFStreamingMultimodalDataset)
        return super().__new__(cls)

    def __init__(
        self,
        path: str | None = None,
        *,
        name: str | None = None,
        split: str = "train",
        streaming: bool = False,
        image_key: str = "image",
        text_key: str = "text",
        label_key: str | None = "label",
        tokenizer: Any = None,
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
        self.text_key = text_key
        self.label_key = label_key
        self.tokenizer = tokenizer if tokenizer is not None else SimpleHashTokenizer()
        self.img_size = img_size
        self.transform = transform

        if dataset is not None:
            self._dataset = dataset
        else:
            if not path:
                raise ValueError(
                    "HFMultimodalDataset requires either `path` or an existing `dataset`."
                )
            datasets_mod = _import_datasets_multimodal()
            self._dataset = datasets_mod.load_dataset(
                path,
                name=name,
                split=split,
                streaming=self.streaming,
                **load_kwargs,
            )

    def _format_row(self, row: Mapping[str, Any]) -> tuple[Any, torch.Tensor, torch.Tensor, int]:
        if self.image_key not in row:
            raise KeyError(
                f"Image column {self.image_key!r} not found in HF row "
                f"(available: {list(row.keys())})."
            )
        img: Any = _to_chw_uint8(row[self.image_key], img_size=self.img_size)
        if self.transform is not None:
            img = self.transform(img)
        caption = _extract_caption(row, self.text_key)
        input_ids, attention_mask = self.tokenizer.encode(caption)
        label = _parse_optional_label(row, self.label_key)
        return img, input_ids, attention_mask, label

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> tuple[Any, torch.Tensor, torch.Tensor, int]:
        """Return `(image, input_ids, attention_mask, label)` for item `index`."""
        return self._format_row(self._dataset[index])


class HFStreamingMultimodalDataset(IterableDataset, HFMultimodalDataset):
    """Streaming `IterableDataset` view of a Hugging Face image-text split."""

    def __iter__(self) -> Iterator[tuple[Any, torch.Tensor, torch.Tensor, int]]:
        for row in self._dataset:
            yield self._format_row(row)


def _shape_mask(shape_name: str, yy: torch.Tensor, xx: torch.Tensor) -> torch.Tensor:
    """Return a float mask in [0, 1] of shape `(H, W)` for a synthetic geometric concept."""
    r = torch.sqrt(xx.pow(2) + yy.pow(2))
    if shape_name == "circle":
        return (r <= 0.55).to(torch.float32)
    if shape_name == "square":
        return ((xx.abs() <= 0.5) & (yy.abs() <= 0.5)).to(torch.float32)
    if shape_name == "horizontal stripe":
        return (yy.abs() <= 0.25).to(torch.float32)
    if shape_name == "vertical stripe":
        return (xx.abs() <= 0.25).to(torch.float32)
    if shape_name == "cross":
        return ((xx.abs() <= 0.18) | (yy.abs() <= 0.18)).to(torch.float32)
    if shape_name == "diamond":
        return ((xx.abs() + yy.abs()) <= 0.65).to(torch.float32)
    if shape_name == "ring":
        return ((r >= 0.35) & (r <= 0.65)).to(torch.float32)
    # checkerboard
    cell = ((xx >= 0.0) ^ (yy >= 0.0)).to(torch.float32)
    return cell


class SyntheticMultimodalDataset(Dataset):
    """Deterministic pure-PyTorch paired image-caption dataset for multimodal JEPA and retrieval.

    Each class combines a distinct RGB color, geometric shape, and background tone paired with
    matching natural-language captions and canonical zero-shot `.class_prompts`.

    Args:
        num_samples: Total number of paired `(image, text, label)` samples.
        img_size: Square spatial resolution `(img_size, img_size)` (`>= 8`).
        num_classes: Number of distinct visual-textual classes (`>= 2`).
        max_length: Token sequence length `L` passed to `SimpleHashTokenizer` (when `tokenizer` is
            None).
        vocab_size: Vocabulary size passed to `SimpleHashTokenizer` (when `tokenizer` is None).
        tokenizer: Optional custom tokenizer implementing `encode(str)` and `encode_batch`.
        seed: Random seed controlling class permutation, template choice, jitter, and pixel noise.
        transform: Optional callable applied to each `(3, H, W)` uint8 image tensor.

    Attributes:
        classes: Class concept names.
        class_to_idx: Mapping from class name to integer label.
        class_prompts: Canonical zero-shot prompt string for each class `0 .. num_classes - 1`.
        tokenizer: Tokenizer instance used to encode captions and prompts.
    """

    def __init__(
        self,
        num_samples: int = 256,
        img_size: int = 32,
        num_classes: int = 8,
        max_length: int = 16,
        vocab_size: int = 8192,
        tokenizer: Any = None,
        seed: int = 0,
        transform: Callable[[torch.Tensor], Any] | None = None,
    ) -> None:
        super().__init__()
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}.")
        if img_size < 8:
            raise ValueError(f"img_size must be >= 8, got {img_size}.")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}.")

        self.num_samples = int(num_samples)
        self.img_size = int(img_size)
        self.num_classes = int(num_classes)
        self.seed = int(seed)
        self.transform = transform
        self.tokenizer = (
            tokenizer
            if tokenizer is not None
            else SimpleHashTokenizer(vocab_size=vocab_size, max_length=max_length)
        )
        self.max_length = int(getattr(self.tokenizer, "max_length", max_length))

        # Assign distinct (color, shape, background) triplets for each class.
        specs: list[tuple[str, tuple[float, float, float], str, str, float]] = []
        n_colors = len(_SYNTHETIC_COLORS)
        n_shapes = len(_SYNTHETIC_SHAPES)
        for c in range(self.num_classes):
            color_name, rgb = _SYNTHETIC_COLORS[c % n_colors]
            shape_name = _SYNTHETIC_SHAPES[(c + (c // n_colors)) % n_shapes]
            bg_name, bg_val = _SYNTHETIC_BACKGROUNDS[(c // n_colors) % len(_SYNTHETIC_BACKGROUNDS)]
            specs.append((color_name, rgb, shape_name, bg_name, bg_val))

        self.classes = [f"{col}_{shp.replace(' ', '_')}_{bg}" for col, _, shp, bg, _ in specs]
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}
        self.class_prompts = [
            f"a photo of a {col} {shp} on a {bg} background" for col, _, shp, bg, _ in specs
        ]

        gen = torch.Generator().manual_seed(self.seed)
        labels = torch.arange(self.num_samples, dtype=torch.long) % self.num_classes
        perm = torch.randperm(self.num_samples, generator=gen)
        self._labels = labels[perm]

        yy = torch.linspace(-1.0, 1.0, self.img_size).view(self.img_size, 1)
        xx = torch.linspace(-1.0, 1.0, self.img_size).view(1, self.img_size)

        # Precompute (K, 3, H, W) clean class prototypes.
        prototypes = torch.empty((self.num_classes, 3, self.img_size, self.img_size))
        for c, (_, rgb, shape_name, _, bg_val) in enumerate(specs):
            mask = _shape_mask(shape_name, yy, xx).unsqueeze(0)  # (1, H, W)
            fg = torch.tensor(rgb, dtype=torch.float32).view(3, 1, 1)
            bg = torch.full((3, self.img_size, self.img_size), bg_val, dtype=torch.float32)
            prototypes[c] = bg * (1.0 - mask) + fg * mask

        noise = (
            torch.randn((self.num_samples, 3, self.img_size, self.img_size), generator=gen) * 8.0
        )
        self._images = (
            (prototypes[self._labels] + noise).round().clamp(0.0, 255.0).to(dtype=torch.uint8)
        )

        # Generate per-sample captions from template variations and pre-tokenize deterministically.
        tmpl_idx = torch.randint(0, len(_CAPTION_TEMPLATES), (self.num_samples,), generator=gen)
        self.captions: list[str] = []
        for i in range(self.num_samples):
            c = int(self._labels[i].item())
            col, _, shp, bg, _ = specs[c]
            tmpl = _CAPTION_TEMPLATES[int(tmpl_idx[i].item())]
            self.captions.append(tmpl.format(color=col, shape=shp, bg=bg))

        self._input_ids, self._attention_mask = self.tokenizer.encode_batch(self.captions)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple[Any, torch.Tensor, torch.Tensor, int]:
        """Return `(image (3, H, W) uint8, input_ids (L,), attention_mask (L,), int label)`."""
        img: Any = self._images[index]
        if self.transform is not None:
            img = self.transform(img)
        return (
            img,
            self._input_ids[index],
            self._attention_mask[index],
            int(self._labels[index].item()),
        )


class SyntheticVideoTextDataset(Dataset):
    """Deterministic pure-PyTorch video-caption dataset built on `SyntheticVideoDataset`.

    Each motion class gets distinct captions and zero-shot prompts, so video-text retrieval and
    classification run on CPU without downloading a dataset or installing a video decoder.
    """

    _CAPTION_TEMPLATES = (
        "a video of a shape moving in direction {direction}",
        "a clip where the object travels toward angle {direction}",
        "a moving shape following motion mode {direction}",
    )

    def __init__(
        self,
        num_samples: int = 128,
        num_frames: int = 8,
        img_size: int = 32,
        num_classes: int = 4,
        max_length: int = 16,
        vocab_size: int = 8192,
        tokenizer: Any = None,
        seed: int = 0,
        transform: Callable[[torch.Tensor], Any] | None = None,
    ) -> None:
        super().__init__()
        self.video = SyntheticVideoDataset(
            num_samples=num_samples,
            num_frames=num_frames,
            img_size=img_size,
            num_classes=num_classes,
            seed=seed,
            transform=transform,
        )
        self.tokenizer = (
            tokenizer
            if tokenizer is not None
            else SimpleHashTokenizer(vocab_size=vocab_size, max_length=max_length)
        )
        self.num_samples = int(num_samples)
        self.num_frames = int(num_frames)
        self.img_size = int(img_size)
        self.num_classes = int(num_classes)
        self.classes = [f"motion {i}" for i in range(self.num_classes)]
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}
        self.class_prompts = [
            f"a video moving in direction {i}" for i in range(self.num_classes)
        ]
        self._labels = self.video.labels
        gen = torch.Generator().manual_seed(seed + 1)
        choices = torch.randint(
            0, len(self._CAPTION_TEMPLATES), (self.num_samples,), generator=gen
        )
        labels = self._labels.tolist()
        self.captions = [
            self._CAPTION_TEMPLATES[int(choices[i])].format(direction=int(labels[i]))
            for i in range(self.num_samples)
        ]
        self._input_ids, self._attention_mask = self.tokenizer.encode_batch(self.captions)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple[Any, torch.Tensor, torch.Tensor, int]:
        """Return `(clip (T, 3, H, W) uint8, input_ids (L,), attention_mask (L,), label)`."""
        clip, label = self.video[index]
        return (
            clip,
            self._input_ids[index],
            self._attention_mask[index],
            int(label),
        )


def build_multimodal_dataset(
    cfg: DataConfig | Mapping[str, object],
    **overrides: object,
) -> Dataset:
    """Build a standardized multimodal image- or video-text dataset from a `DataConfig` or mapping.

    Every dataset returned by this factory yields 4-tuples `(vision, input_ids, attention_mask,
    label)`: `vision` is a `(3, H, W)` uint8 image or a `(T, 3, H, W)` uint8 clip (optionally
    transformed), `input_ids`/`attention_mask` are `(L,)` int64, and `label` is `int`.

    Args:
        cfg: `DataConfig` or mapping specifying `source` in `("jsonl", "hf", "synthetic",
            "video_jsonl", "synthetic_video")` plus source-specific keys (`path`, `split`,
            `img_size`, `num_frames`, `max_length`, `vocab_size`, etc.).
        **overrides: Runtime overrides merged on top of `cfg`.

    Returns:
        A `torch.utils.data.Dataset` (or `IterableDataset` for streaming HF splits).

    Raises:
        ValueError: Unknown `source` or missing required path for that source.
    """
    mapping = _as_data_mapping(cfg, overrides)
    source = str(mapping.get("source", "synthetic")).lower()
    img_size_raw = mapping.get("img_size")
    img_size = None if img_size_raw is None else int(img_size_raw)
    transform = mapping.get("transform")
    if transform is not None and not callable(transform):
        raise TypeError(f"transform must be callable or None, got {type(transform).__name__}")

    tokenizer = mapping.get("tokenizer")
    if tokenizer is None and ("vocab_size" in mapping or "max_length" in mapping):
        tokenizer = SimpleHashTokenizer(
            vocab_size=int(mapping.get("vocab_size", 8192)),
            max_length=int(mapping.get("max_length", 32)),
        )

    if source == "jsonl":
        raw_path = mapping.get("path")
        records = mapping.get("records")
        if not raw_path and records is None:
            raise ValueError("source='jsonl' requires a non-empty `path` (or `records`).")
        image_root = mapping.get("image_root")
        label_key = mapping.get("label_key", "label")
        return MultimodalPairDataset(
            None if not raw_path else str(raw_path),
            records=records,
            image_root=None if image_root is None else str(image_root),
            tokenizer=tokenizer,
            img_size=img_size,
            image_key=str(mapping.get("image_key", "image")),
            text_key=str(mapping.get("text_key", "text")),
            label_key=None if label_key is None else str(label_key),
            transform=transform,
        )

    if source == "video_jsonl":
        raw_path = mapping.get("path")
        records = mapping.get("records")
        if not raw_path and records is None:
            raise ValueError("source='video_jsonl' requires a non-empty `path` (or `records`).")
        video_root = mapping.get("video_root")
        label_key = mapping.get("label_key", "label")
        return VideoTextDataset(
            None if not raw_path else str(raw_path),
            records=records,
            video_root=None if video_root is None else str(video_root),
            tokenizer=tokenizer,
            num_frames=int(mapping.get("num_frames", 8)),
            frame_stride=int(mapping.get("frame_stride", mapping.get("frameskip", 1))),
            sampling=str(mapping.get("sampling", "uniform")),
            backend=str(mapping.get("backend", "auto")),
            img_size=img_size,
            video_key=str(mapping.get("video_key", "video")),
            text_key=str(mapping.get("text_key", "text")),
            label_key=None if label_key is None else str(label_key),
            transform=transform,
        )

    if source == "hf":
        raw_path = mapping.get("path")
        dataset_obj = mapping.get("dataset")
        if not raw_path and dataset_obj is None:
            raise ValueError("source='hf' requires a non-empty `path` (or `dataset`).")
        label_key = mapping.get("label_key", "label")
        return HFMultimodalDataset(
            None if not raw_path else str(raw_path),
            name=None if mapping.get("name") is None else str(mapping["name"]),
            split=str(mapping.get("split", "train")),
            streaming=bool(mapping.get("streaming", False)),
            image_key=str(mapping.get("image_key", "image")),
            text_key=str(mapping.get("text_key", "text")),
            label_key=None if label_key is None else str(label_key),
            tokenizer=tokenizer,
            img_size=img_size,
            transform=transform,
            dataset=dataset_obj,
        )

    if source == "synthetic":
        return SyntheticMultimodalDataset(
            num_samples=int(mapping.get("num_samples", 256)),
            img_size=32 if img_size is None else img_size,
            num_classes=int(mapping.get("num_classes", 8)),
            max_length=int(mapping.get("max_length", 16)),
            vocab_size=int(mapping.get("vocab_size", 8192)),
            tokenizer=tokenizer,
            seed=int(mapping.get("seed", 0)),
            transform=transform,
        )

    if source == "synthetic_video":
        return SyntheticVideoTextDataset(
            num_samples=int(mapping.get("num_samples", 128)),
            num_frames=int(mapping.get("num_frames", 8)),
            img_size=32 if img_size is None else img_size,
            num_classes=int(mapping.get("num_classes", 4)),
            max_length=int(mapping.get("max_length", 16)),
            vocab_size=int(mapping.get("vocab_size", 8192)),
            tokenizer=tokenizer,
            seed=int(mapping.get("seed", 0)),
            transform=transform,
        )

    raise ValueError(
        f"Unknown multimodal data source {source!r}; "
        f"valid sources are {list(_VALID_MULTIMODAL_SOURCES)}."
    )


__all__ = [
    "HFMultimodalDataset",
    "HFStreamingMultimodalDataset",
    "HFTokenizerAdapter",
    "MultimodalPairDataset",
    "SimpleHashTokenizer",
    "SyntheticMultimodalDataset",
    "SyntheticVideoTextDataset",
    "VideoTextDataset",
    "build_multimodal_dataset",
]
