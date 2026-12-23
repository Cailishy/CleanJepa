"""Video clip datasets and GPU-friendly spatiotemporal transforms for Video-JEPA.

Provides lazy-imported video loaders (`VideoClipDataset`, `HDF5VideoClipDataset`), a deterministic
pure-PyTorch synthetic motion-class dataset (`SyntheticVideoDataset`), a unified factory
(`build_video_dataset`), and a compile-friendly pure-PyTorch consistent-crop helper
(`gpu_video_random_resized_crop`).

Optional video/HDF5 libraries (`av`, `decord`, `torchvision`, `h5py`, `numpy`) are imported lazily
inside constructors and loaders so core CleanJepa stays torch-only.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from cleanjepa.configs.schema import DataConfig
from cleanjepa.data.hub import resolve_data
from cleanjepa.data.vision import _SPLIT_DIR_NAMES, _as_data_mapping
from cleanjepa.masking.multiview import random_resized_crop_batch

_VIDEO_EXTENSIONS = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"})
_TENSOR_CLIP_EXTENSIONS = frozenset({".pt", ".pth", ".npy"})
_SUPPORTED_CLIP_EXTENSIONS = _VIDEO_EXTENSIONS | _TENSOR_CLIP_EXTENSIONS
_VALID_VIDEO_SOURCES = ("hdf5", "video_folder", "synthetic")
_VALID_BACKENDS = ("auto", "av", "decord", "torchvision")
_VALID_SAMPLINGS = ("uniform", "center", "start")


def _sample_frame_indices(
    total_frames: int,
    num_frames: int,
    frame_stride: int = 1,
    sampling: str = "uniform",
) -> torch.Tensor:
    """Compute `num_frames` int64 frame indices in `[0, total_frames)`."""
    if total_frames < 1:
        raise ValueError(f"Video clip has no frames (total_frames={total_frames}).")
    if num_frames < 1:
        raise ValueError(f"num_frames must be >= 1, got {num_frames}.")
    if frame_stride < 1:
        raise ValueError(f"frame_stride must be >= 1, got {frame_stride}.")

    if sampling == "uniform":
        if num_frames == 1:
            return torch.tensor([total_frames // 2], dtype=torch.long)
        return (
            torch.linspace(0, total_frames - 1, steps=num_frames)
            .round()
            .long()
            .clamp(0, total_frames - 1)
        )
    if sampling == "start":
        return (torch.arange(num_frames, dtype=torch.long) * frame_stride).clamp(
            0, total_frames - 1
        )
    if sampling == "center":
        span = (num_frames - 1) * frame_stride + 1
        start = max(0, (total_frames - span) // 2)
        return (start + torch.arange(num_frames, dtype=torch.long) * frame_stride).clamp(
            0, total_frames - 1
        )
    raise ValueError(f"Unknown sampling={sampling!r}; expected one of {_VALID_SAMPLINGS}.")


def _normalize_clip_tensor(
    tensor: torch.Tensor,
    *,
    num_frames: int | None = None,
    frame_stride: int = 1,
    sampling: str = "uniform",
    img_size: int | None = None,
) -> torch.Tensor:
    """Convert a 4D clip tensor to contiguous `(T, 3, H, W)` uint8."""
    if tensor.ndim != 4:
        raise ValueError(f"Expected 4D video clip tensor, got shape {tuple(tensor.shape)}.")

    t = tensor
    # Detect layout among (T, C, H, W), (T, H, W, C), and (C, T, H, W); prefer (T, C, H, W).
    if t.shape[1] not in (1, 3, 4):
        if t.shape[-1] in (1, 3, 4):
            t = t.permute(0, 3, 1, 2).contiguous()
        elif t.shape[0] in (1, 3, 4):
            t = t.permute(1, 0, 2, 3).contiguous()
        else:
            raise ValueError(
                f"Cannot infer channel axis (1, 3, or 4 channels) for clip shape {tuple(t.shape)}."
            )

    if t.shape[1] == 1:
        t = t.expand(-1, 3, -1, -1).contiguous()
    elif t.shape[1] == 4:
        t = t[:, :3].contiguous()

    if num_frames is not None and (t.shape[0] != num_frames or frame_stride > 1):
        indices = _sample_frame_indices(t.shape[0], num_frames, frame_stride, sampling)
        t = t.index_select(0, indices)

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

    if img_size is not None and (t.shape[2] != img_size or t.shape[3] != img_size):
        resized = F.interpolate(
            t.to(dtype=torch.float32),
            size=(img_size, img_size),
            mode="bilinear",
            align_corners=False,
        )
        t = resized.round().clamp(0.0, 255.0).to(dtype=torch.uint8)

    return t.contiguous()


def _decode_with_av(path: Path, num_frames: int, frame_stride: int, sampling: str) -> torch.Tensor:
    try:
        import av
    except ImportError as exc:
        raise ImportError(
            "PyAV (`av`) is required to decode videos with backend='av'. "
            "Install with: pip install 'cleanjepa[video]'"
        ) from exc

    frames: list[torch.Tensor] = []
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            arr = frame.to_ndarray(format="rgb24")
            frames.append(torch.from_numpy(arr).permute(2, 0, 1).contiguous())
    if not frames:
        raise ValueError(f"No video frames decoded from {path}.")
    indices = _sample_frame_indices(len(frames), num_frames, frame_stride, sampling)
    return torch.stack([frames[int(i)] for i in indices.tolist()], dim=0)


def _decode_with_decord(
    path: Path, num_frames: int, frame_stride: int, sampling: str
) -> torch.Tensor:
    try:
        import decord
    except ImportError as exc:
        raise ImportError(
            "`decord` is required to decode videos with backend='decord'. "
            "Install with: pip install 'cleanjepa[video]'"
        ) from exc

    reader = decord.VideoReader(str(path))
    indices = _sample_frame_indices(len(reader), num_frames, frame_stride, sampling)
    batch = reader.get_batch(indices.tolist()).asnumpy()  # (T, H, W, 3) uint8
    return torch.from_numpy(batch).permute(0, 3, 1, 2).contiguous()


def _decode_with_torchvision(
    path: Path, num_frames: int, frame_stride: int, sampling: str
) -> torch.Tensor:
    try:
        import torchvision.io as tv_io
    except ImportError as exc:
        raise ImportError(
            "`torchvision` is required to decode videos with backend='torchvision'. "
            "Install with: pip install 'cleanjepa[video]'"
        ) from exc

    video, _, _ = tv_io.read_video(str(path), pts_unit="sec")  # (T, H, W, C) uint8
    if video.shape[0] < 1:
        raise ValueError(f"No video frames decoded from {path}.")
    indices = _sample_frame_indices(int(video.shape[0]), num_frames, frame_stride, sampling)
    return video.index_select(0, indices).permute(0, 3, 1, 2).contiguous()


def _decode_video_file(
    path: Path,
    *,
    num_frames: int,
    frame_stride: int,
    sampling: str,
    backend: str,
) -> torch.Tensor:
    if backend == "av":
        return _decode_with_av(path, num_frames, frame_stride, sampling)
    if backend == "decord":
        return _decode_with_decord(path, num_frames, frame_stride, sampling)
    if backend == "torchvision":
        return _decode_with_torchvision(path, num_frames, frame_stride, sampling)
    if backend != "auto":
        raise ValueError(f"Unknown backend={backend!r}; expected one of {_VALID_BACKENDS}.")

    for decoder in (_decode_with_av, _decode_with_decord, _decode_with_torchvision):
        try:
            return decoder(path, num_frames, frame_stride, sampling)
        except ImportError:
            continue
    raise ImportError(
        "Video decoding requires PyAV (`av`), `decord`, or `torchvision`. "
        "Install with: pip install 'cleanjepa[video]'"
    )


def load_clip_file(
    path: str | Path,
    *,
    num_frames: int,
    frame_stride: int = 1,
    sampling: str = "uniform",
    backend: str = "auto",
    img_size: int | None = None,
) -> torch.Tensor:
    """Load one clip as a contiguous `(T, 3, H, W)` uint8 tensor.

    `.pt`/`.pth` and `.npy` clips are read without video extras; standard containers use the
    lazy-imported PyAV, decord, or torchvision decoder (`backend="auto"` tries them in that order).
    """
    clip_path = Path(path)
    ext = clip_path.suffix.lower()
    if ext in {".pt", ".pth"}:
        tensor = torch.load(clip_path, map_location="cpu", weights_only=True)
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Expected a torch.Tensor in {clip_path}, got {type(tensor).__name__}.")
        return _normalize_clip_tensor(
            tensor,
            num_frames=num_frames,
            frame_stride=frame_stride,
            sampling=sampling,
            img_size=img_size,
        )
    if ext == ".npy":
        return _normalize_clip_tensor(
            torch.from_numpy(np.load(clip_path)),
            num_frames=num_frames,
            frame_stride=frame_stride,
            sampling=sampling,
            img_size=img_size,
        )
    if ext not in _VIDEO_EXTENSIONS:
        raise ValueError(
            f"Unsupported video clip extension {ext!r} for {clip_path}; "
            f"expected one of {sorted(_SUPPORTED_CLIP_EXTENSIONS)}."
        )
    raw = _decode_video_file(
        clip_path,
        num_frames=num_frames,
        frame_stride=frame_stride,
        sampling=sampling,
        backend=backend,
    )
    return _normalize_clip_tensor(raw, num_frames=None, img_size=img_size)


class VideoClipDataset(Dataset):
    """Local video folder or clip-list dataset returning `(clip, label)` tuples.

    Supports standard video containers (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`, `.m4v`) via
    lazy-imported `av` (PyAV) with `decord` and `torchvision` fallbacks, plus raw `.pt`/`.pth`
    (pure PyTorch) and `.npy` (lazy NumPy) clip tensors `(T, C, H, W)` uint8 so CPU tests run
    without video decoding extras installed.

    Args:
        root: Directory containing class subdirectories (`root/<class>/<clip>`) or clip files
            directly (unlabeled, label `0`). Ignored if `clip_list` is provided.
        clip_list: Optional explicit sequence of clip paths or `(path, label)` pairs.
        num_frames: Number of frames `T` sampled per clip.
        frame_stride: Temporal stride between sampled frames (used for `"start"` and `"center"`).
        img_size: Optional target spatial size `(img_size, img_size)`.
        transform: Optional callable applied to each `(T, 3, H, W)` uint8 clip tensor.
        return_labels: If True (default), `__getitem__` returns `(clip, label)`; else `clip`.
        backend: Video decoding backend: `"auto"` (tries `av`, `decord`, `torchvision`), `"av"`,
            `"decord"`, or `"torchvision"`.
        sampling: Frame sampling mode: `"uniform"` (default), `"center"`, or `"start"`.

    Attributes:
        classes: Sorted list of class names.
        class_to_idx: Mapping from class name to integer label.
        samples: List of `(path, label)` pairs.
    """

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        clip_list: Sequence[str | Path | tuple[str | Path, int]] | None = None,
        num_frames: int = 16,
        frame_stride: int = 1,
        img_size: int | None = None,
        transform: Callable[[torch.Tensor], Any] | None = None,
        return_labels: bool = True,
        backend: str = "auto",
        sampling: str = "uniform",
    ) -> None:
        super().__init__()
        if num_frames < 1:
            raise ValueError(f"num_frames must be >= 1, got {num_frames}.")
        if frame_stride < 1:
            raise ValueError(f"frame_stride must be >= 1, got {frame_stride}.")
        if backend not in _VALID_BACKENDS:
            raise ValueError(f"Unknown backend={backend!r}; expected one of {_VALID_BACKENDS}.")
        if sampling not in _VALID_SAMPLINGS:
            raise ValueError(f"Unknown sampling={sampling!r}; expected one of {_VALID_SAMPLINGS}.")

        self.num_frames = int(num_frames)
        self.frame_stride = int(frame_stride)
        self.img_size = img_size
        self.transform = transform
        self.return_labels = bool(return_labels)
        self.backend = backend
        self.sampling = sampling

        samples: list[tuple[Path, int]] = []
        if clip_list is not None:
            self.root: Path | None = Path(root) if root is not None else None
            for item in clip_list:
                if isinstance(item, tuple):
                    p, lbl = Path(item[0]), int(item[1])
                else:
                    p, lbl = Path(item), 0
                samples.append((p, lbl))
            unique_labels = sorted({lbl for _, lbl in samples})
            self.classes = [str(lbl) for lbl in unique_labels]
            self.class_to_idx = {str(lbl): lbl for lbl in unique_labels}
        else:
            if root is None:
                raise ValueError("VideoClipDataset requires either `root` or `clip_list`.")
            root_path = Path(root)
            if not root_path.is_dir():
                raise FileNotFoundError(f"VideoClipDataset root does not exist: {root_path}")
            self.root = root_path

            class_dirs = sorted(
                p for p in root_path.iterdir() if p.is_dir() and not p.name.startswith(".")
            )
            if class_dirs:
                self.classes = [d.name for d in class_dirs]
                self.class_to_idx = {name: idx for idx, name in enumerate(self.classes)}
                for class_dir in class_dirs:
                    label = self.class_to_idx[class_dir.name]
                    for path in sorted(class_dir.rglob("*")):
                        if path.is_file() and path.suffix.lower() in _SUPPORTED_CLIP_EXTENSIONS:
                            samples.append((path, label))
            else:
                self.classes = ["unlabeled"]
                self.class_to_idx = {"unlabeled": 0}
                for path in sorted(root_path.iterdir()):
                    if path.is_file() and path.suffix.lower() in _SUPPORTED_CLIP_EXTENSIONS:
                        samples.append((path, 0))

        if not samples:
            raise ValueError(
                f"No supported video or tensor clip files found "
                f"(supported extensions: {sorted(_SUPPORTED_CLIP_EXTENSIONS)})."
            )
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def _load_clip(self, path: Path) -> torch.Tensor:
        return load_clip_file(
            path,
            num_frames=self.num_frames,
            frame_stride=self.frame_stride,
            sampling=self.sampling,
            backend=self.backend,
            img_size=self.img_size,
        )

    def __getitem__(self, index: int) -> tuple[Any, int] | Any:
        """Load clip `index` as `((T, 3, H, W) uint8 tensor, int label)`."""
        path, label = self.samples[index]
        clip: Any = self._load_clip(path)
        if self.transform is not None:
            clip = self.transform(clip)
        if self.return_labels:
            return clip, label
        return clip


class HDF5VideoClipDataset(Dataset):
    """HDF5 episode clip dataset returning uniform `(T, 3, H, W)` uint8 clips and `int` labels.

    Wraps LeWM/CleanJepa HDF5 files containing a `pixels` column of shape `(L, H, W, C)` uint8.
    When `episode_idx`/`ep_idx` (and optionally `step_idx`) are present, clips never cross episode
    boundaries and can be filtered via `episodes` (e.g. from `split_episodes`). Handles are opened
    lazily per process so spawned DataLoader workers work cleanly.

    Args:
        path: Local HDF5 file path.
        num_frames: Number of frames `T` per clip.
        frameskip: Temporal stride between consecutive frames in the clip.
        img_size: Optional target spatial size `(img_size, img_size)`.
        episodes: Optional subset of episode IDs to include.
        label_key: Optional HDF5 dataset name containing per-row integer labels (defaults to
            `"label"`; uses `0` when absent or `None`).
        transform: Optional callable applied to each `(T, 3, H, W)` uint8 clip tensor.
        return_labels: If True (default), returns `(clip, label)`; else `clip`.

    Attributes:
        window_episodes: Episode ID of each clip window (empty when the file has no episode column).

    Requires optional `[wm]` extras (`h5py`, `hdf5plugin`).
    """

    def __init__(
        self,
        path: str | Path,
        *,
        num_frames: int = 16,
        frameskip: int = 1,
        img_size: int | None = None,
        episodes: Collection[int] | None = None,
        label_key: str | None = "label",
        transform: Callable[[torch.Tensor], Any] | None = None,
        return_labels: bool = True,
    ) -> None:
        super().__init__()
        if num_frames < 1:
            raise ValueError(f"num_frames must be >= 1, got {num_frames}.")
        if frameskip < 1:
            raise ValueError(f"frameskip must be >= 1, got {frameskip}.")

        try:
            import h5py
            import hdf5plugin  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                "`h5py` and `hdf5plugin` are required for HDF5VideoClipDataset. "
                "Install with: pip install 'cleanjepa[wm]'"
            ) from exc

        self.path = str(path)
        self.num_frames = int(num_frames)
        self.frameskip = int(frameskip)
        self.img_size = img_size
        self.label_key = label_key
        self.transform = transform
        self.return_labels = bool(return_labels)
        self._file: Any = None
        self._pid: int | None = None

        span = (self.num_frames - 1) * self.frameskip
        with h5py.File(self.path, "r") as f:
            total = len(f["pixels"])
            ep_key = "episode_idx" if "episode_idx" in f else ("ep_idx" if "ep_idx" in f else None)
            if ep_key is not None:
                ep = f[ep_key][:]
                idx = np.arange(max(0, total - span))
                ok_all = ep[idx + span] == ep[idx]
                if "step_idx" in f:
                    step = f["step_idx"][:]
                    ok_all &= step[idx + span] == step[idx] + span
                self.all_episodes = np.unique(ep[idx[ok_all]])
                ok = ok_all & np.isin(ep[idx], np.asarray(list(episodes))) if episodes is not None else ok_all
                self.indices = idx[ok]
                self.window_episodes = ep[self.indices]
            else:
                self.all_episodes = np.asarray([], dtype=np.int64)
                self.indices = np.arange(max(0, total - span))
                self.window_episodes = np.asarray([], dtype=np.int64)

            if len(self.indices) == 0:
                raise ValueError(
                    f"{self.path} has no contiguous window for num_frames={self.num_frames}, "
                    f"frameskip={self.frameskip}."
                )

            if self.label_key is not None and self.label_key in f:
                raw_labels = f[self.label_key][:]
                self._labels: list[int] | None = [int(raw_labels[i]) for i in self.indices]
            else:
                self._labels = None

    def _open(self) -> Any:
        pid = os.getpid()
        if self._file is None or self._pid != pid:
            import h5py
            import hdf5plugin  # noqa: F401

            self._file = h5py.File(self.path, "r")
            self._pid = pid
        return self._file

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[Any, int] | Any:
        """Load clip `index` as `((T, 3, H, W) uint8 tensor, int label)`."""
        f = self._open()
        start = int(self.indices[index])
        stop = start + (self.num_frames - 1) * self.frameskip + 1
        frames_np = f["pixels"][start : stop : self.frameskip]  # (T, H, W, C) uint8
        clip = _normalize_clip_tensor(
            torch.from_numpy(frames_np).permute(0, 3, 1, 2).contiguous(),
            num_frames=None,
            img_size=self.img_size,
        )
        if self.transform is not None:
            clip = self.transform(clip)
        label = self._labels[index] if self._labels is not None else 0
        if self.return_labels:
            return clip, label
        return clip

    def __getstate__(self) -> dict[str, Any]:
        return {**self.__dict__, "_file": None, "_pid": None}


class SyntheticVideoDataset(Dataset):
    """Deterministic pure-PyTorch moving-shape video dataset for zero-download CPU/GPU tests.

    Generates clips of shape `(T, 3, H, W)` uint8 where each class corresponds to a distinct
    spatiotemporal motion direction (`theta = 2 * pi * c / num_classes`) of a localized colored
    foreground patch moving across a mildly textured background with bounded per-frame noise.

    Args:
        num_samples: Total number of clips.
        num_frames: Temporal clip length `T` (`>= 2`).
        img_size: Square spatial resolution `(img_size, img_size)` (`>= 8`).
        num_classes: Number of distinct motion-direction classes (`>= 2`).
        seed: Random seed controlling clip class order, anchor jitter, and noise.
        transform: Optional callable applied to each `(T, 3, H, W)` uint8 clip tensor.
    """

    def __init__(
        self,
        num_samples: int = 128,
        num_frames: int = 8,
        img_size: int = 32,
        num_classes: int = 4,
        seed: int = 0,
        transform: Callable[[torch.Tensor], Any] | None = None,
    ) -> None:
        super().__init__()
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}.")
        if num_frames < 2:
            raise ValueError(f"num_frames must be >= 2, got {num_frames}.")
        if img_size < 8:
            raise ValueError(f"img_size must be >= 8, got {img_size}.")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}.")

        self.num_samples = int(num_samples)
        self.num_frames = int(num_frames)
        self.img_size = int(img_size)
        self.num_classes = int(num_classes)
        self.seed = int(seed)
        self.transform = transform
        self.classes = [f"motion_{i}" for i in range(self.num_classes)]
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}

        gen = torch.Generator().manual_seed(self.seed)
        labels = torch.arange(self.num_samples, dtype=torch.long) % self.num_classes
        perm = torch.randperm(self.num_samples, generator=gen)
        self._labels = labels[perm]  # (N,)
        self.labels = self._labels  # Public view for paired datasets that reuse the clips.

        # Motion directions on the unit circle: class c moves along (sin(theta), cos(theta)).
        angles = self._labels.to(torch.float32) * (2.0 * math.pi / float(self.num_classes))
        vy = torch.sin(angles)  # (N,)
        vx = torch.cos(angles)  # (N,)

        # Mild per-clip spatial background so static frames look textured yet non-trivial.
        yy = torch.linspace(-1.0, 1.0, self.img_size).view(1, 1, 1, self.img_size, 1)
        xx = torch.linspace(-1.0, 1.0, self.img_size).view(1, 1, 1, 1, self.img_size)
        bg = (85.0 + 15.0 * yy + 15.0 * xx).expand(
            self.num_samples, self.num_frames, 3, self.img_size, self.img_size
        )

        # Smooth trajectory in [-0.55, 0.55] with per-sample anchor jitter.
        t_pos = torch.linspace(-0.5, 0.5, self.num_frames).view(1, self.num_frames)
        jitter_y = (torch.rand((self.num_samples, 1), generator=gen) - 0.5) * 0.25
        jitter_x = (torch.rand((self.num_samples, 1), generator=gen) - 0.5) * 0.25
        cy = (jitter_y + vy.view(-1, 1) * t_pos * 1.1).view(
            self.num_samples, self.num_frames, 1, 1, 1
        )
        cx = (jitter_x + vx.view(-1, 1) * t_pos * 1.1).view(
            self.num_samples, self.num_frames, 1, 1, 1
        )

        radius = 0.24
        dist_sq = (yy - cy).pow(2) + (xx - cx).pow(2)  # (N, T, 1, H, W)
        blob = torch.exp(-dist_sq / (2.0 * (radius * 0.55) ** 2))

        # Distinct bright RGB foreground color per motion class angle.
        r_col = 175.0 + 60.0 * torch.cos(angles)
        g_col = 175.0 + 60.0 * torch.cos(angles + 2.0 * math.pi / 3.0)
        b_col = 175.0 + 60.0 * torch.cos(angles + 4.0 * math.pi / 3.0)
        fg = torch.stack((r_col, g_col, b_col), dim=1).view(self.num_samples, 1, 3, 1, 1)

        noise = (
            torch.randn(
                (self.num_samples, self.num_frames, 3, self.img_size, self.img_size), generator=gen
            )
            * 6.0
        )
        clips = bg * (1.0 - blob) + fg * blob + noise
        self._clips = clips.round().clamp(0.0, 255.0).to(torch.uint8)  # (N, T, 3, H, W)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> tuple[Any, int]:
        """Return `((T, 3, H, W) uint8 tensor, int label)`."""
        clip: Any = self._clips[index]
        if self.transform is not None:
            clip = self.transform(clip)
        return clip, int(self._labels[index].item())


def _resolve_video_folder_root(path: str | Path, split: str | None) -> Path:
    base = Path(path)
    if split:
        candidate = base / split
        if candidate.is_dir():
            has_entries = any(not p.name.startswith(".") for p in candidate.iterdir())
            if has_entries:
                return candidate
            raise FileNotFoundError(f"Video folder split directory {candidate} is empty.")
        if base.is_dir():
            for child in sorted(base.iterdir()):
                if child.is_dir() and child.name.lower() in _SPLIT_DIR_NAMES:
                    raise FileNotFoundError(
                        f"Video folder split {split!r} not found under {base} "
                        f"(found split directory {child.name!r})."
                    )
    return base


def build_video_dataset(
    cfg: DataConfig | Mapping[str, object],
    **overrides: object,
) -> Dataset:
    """Build a standardized video clip dataset from a `DataConfig` or config mapping.

    Every dataset returned by this factory yields `(clip, label)` tuples where `clip` is a
    `(T, 3, H, W)` `torch.uint8` tensor (or transformed if `transform` is provided) and `label`
    is an `int` (`0` for unlabeled sources).

    Args:
        cfg: `DataConfig` or mapping specifying `source`, `path`, `split`, `frameskip`, and
            optional keys (`num_frames`, `img_size`, `transform`, etc.).
        **overrides: Runtime overrides merged on top of `cfg` (e.g. `num_frames=8`, `img_size=64`,
            `split="val"`).

    Returns:
        A `torch.utils.data.Dataset` yielding `((T, 3, H, W) uint8, int)`.

    Raises:
        ValueError: Unknown `source` or missing required path for that source.
    """
    mapping = _as_data_mapping(cfg, overrides)
    source = str(mapping.get("source", "hdf5")).lower()
    img_size_raw = mapping.get("img_size")
    img_size = None if img_size_raw is None else int(img_size_raw)
    num_frames = int(mapping.get("num_frames", 16))
    transform = mapping.get("transform")
    if transform is not None and not callable(transform):
        raise TypeError(f"transform must be callable or None, got {type(transform).__name__}")

    if source == "hdf5":
        raw_path = str(mapping.get("path", ""))
        if not raw_path:
            raise ValueError("source='hdf5' requires a non-empty `path`.")
        resolved_path, _ = resolve_data(raw_path)
        episodes = mapping.get("episodes")
        label_key = mapping.get("label_key", "label")
        return HDF5VideoClipDataset(
            resolved_path,
            num_frames=num_frames,
            frameskip=int(mapping.get("frameskip", mapping.get("frame_stride", 1))),
            img_size=img_size,
            episodes=episodes,
            label_key=None if label_key is None else str(label_key),
            transform=transform,
            return_labels=bool(mapping.get("return_labels", True)),
        )

    if source == "video_folder":
        clip_list = mapping.get("clip_list")
        raw_path = str(mapping.get("path", ""))
        if not raw_path and clip_list is None:
            raise ValueError("source='video_folder' requires a non-empty `path` or `clip_list`.")
        split = mapping.get("split")
        root = (
            _resolve_video_folder_root(raw_path, None if split is None else str(split))
            if raw_path
            else None
        )
        return VideoClipDataset(
            root,
            clip_list=clip_list,
            num_frames=num_frames,
            frame_stride=int(mapping.get("frame_stride", mapping.get("frameskip", 1))),
            img_size=img_size,
            transform=transform,
            return_labels=bool(mapping.get("return_labels", True)),
            backend=str(mapping.get("backend", "auto")),
            sampling=str(mapping.get("sampling", "uniform")),
        )

    if source == "synthetic":
        return SyntheticVideoDataset(
            num_samples=int(mapping.get("num_samples", 128)),
            num_frames=num_frames,
            img_size=32 if img_size is None else img_size,
            num_classes=int(mapping.get("num_classes", 4)),
            seed=int(mapping.get("seed", 0)),
            transform=transform,
        )

    raise ValueError(
        f"Unknown video data source {source!r}; valid sources are {list(_VALID_VIDEO_SOURCES)}."
    )


def gpu_video_random_resized_crop(
    clips: torch.Tensor,
    size: int | tuple[int, int],
    *,
    scale: tuple[float, float] = (0.08, 1.0),
    ratio: tuple[float, float] = (0.75, 4.0 / 3.0),
    hflip_prob: float = 0.5,
    layout: str = "btchw",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply a temporally consistent random resized crop + flip across all `T` frames per clip.

    Folds the temporal and channel axes into a single channel dimension `(B, T * C, H, W)` (or
    `(B, C * T, H, W)`) so one fused `F.grid_sample` kernel computes the exact same spatial crop
    and horizontal flip for every frame in a clip with zero permute, zero input duplication, and
    `T`x smaller sampling grid memory.

    Args:
        clips: 5D video batch of shape `(B, T, C, H, W)` when `layout="btchw"` (default) or
            `(B, C, T, H, W)` when `layout="bcthw"`. Floating-point tensors keep their dtype;
            `uint8` tensors are scaled to `float32` in `[0, 1]`.
        size: Output spatial size `S` (square `S x S`) or `(H_out, W_out)`.
        scale: `(min, max)` cropped area fraction.
        ratio: `(min, max)` aspect ratio (width / height), sampled log-uniformly.
        hflip_prob: Probability in `[0, 1]` of horizontally flipping all frames of a clip together.
        layout: Input/output tensor layout: `"btchw"` (`(B, T, C, H, W)`) or `"bcthw"`
            (`(B, C, T, H, W)`).
        generator: Optional `torch.Generator` for deterministic crops and flips.

    Returns:
        Cropped video batch with the same layout as `clips` and spatial size `(H_out, W_out)`.
    """
    if clips.ndim != 5:
        raise ValueError(
            f"Expected 5D video batch ({layout.upper()}), got shape {tuple(clips.shape)}."
        )
    if layout not in ("btchw", "bcthw"):
        raise ValueError(f"Unknown layout={layout!r}; expected 'btchw' or 'bcthw'.")

    B, d1, d2, H, W = clips.shape
    # Fold (T, C) or (C, T) into channels: preserves exact memory order in both layouts.
    flat = clips.reshape(B, d1 * d2, H, W)
    cropped = random_resized_crop_batch(
        flat, size, scale=scale, ratio=ratio, hflip_prob=hflip_prob, generator=generator
    )
    return cropped.reshape(B, d1, d2, cropped.shape[-2], cropped.shape[-1])
