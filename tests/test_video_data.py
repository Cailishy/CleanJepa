"""Known-answer CPU tests for `cleanjepa.data.video` datasets and GPU video transforms."""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils.data import DataLoader

from cleanjepa.accel import gpu_normalize_pixels
from cleanjepa.configs import DataConfig
from cleanjepa.data import (
    HDF5VideoClipDataset,
    SyntheticVideoDataset,
    VideoClipDataset,
    build_video_dataset,
    gpu_video_random_resized_crop,
)
from cleanjepa.data import video as video_mod
from cleanjepa.models import VideoViTEncoder

try:
    import h5py
    import hdf5plugin  # noqa: F401

    HAS_H5PY = True
except ImportError:
    h5py = None
    HAS_H5PY = False


def test_video_clip_dataset_pt_folders_layouts_and_sampling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Block all video decoding libraries to prove pure-PyTorch .pt clips need no extras.
    for mod in ("av", "decord", "torchvision", "torchvision.io"):
        monkeypatch.setitem(sys.modules, mod, None)

    (tmp_path / "left").mkdir()
    (tmp_path / "right").mkdir()

    # Ramp clip: frame t has constant value t * 10 (T=10, C=3, H=12, W=12)
    ramp_tchw = torch.arange(10, dtype=torch.uint8).view(10, 1, 1, 1).expand(10, 3, 12, 12) * 10
    clip_thwc = torch.full((6, 10, 10, 3), 77, dtype=torch.uint8)
    clip_cthw = torch.full((1, 6, 8, 8), 150, dtype=torch.uint8)  # 1-channel grayscale

    torch.save(ramp_tchw, tmp_path / "left" / "a.pt")
    torch.save(clip_thwc, tmp_path / "right" / "b.pt")
    torch.save(clip_cthw, tmp_path / "right" / "c.pt")

    # Known-answer frame sampling: start with stride 2 -> frames [0, 2, 4, 6]
    ds_start = VideoClipDataset(
        tmp_path, num_frames=4, frame_stride=2, img_size=8, sampling="start"
    )
    assert ds_start.classes == ["left", "right"]
    assert ds_start.class_to_idx == {"left": 0, "right": 1}
    assert len(ds_start) == 3

    clip0, lbl0 = ds_start[0]
    assert clip0.shape == (4, 3, 8, 8) and clip0.dtype == torch.uint8 and lbl0 == 0
    assert [int(clip0[t, 0, 0, 0].item()) for t in range(4)] == [0, 20, 40, 60]

    # Known-answer frame sampling: center with stride 2 on T=10 -> span=7, start=1 -> [1, 3, 5, 7]
    ds_center = VideoClipDataset(
        tmp_path, num_frames=4, frame_stride=2, img_size=8, sampling="center"
    )
    clip0_c, _ = ds_center[0]
    assert [int(clip0_c[t, 0, 0, 0].item()) for t in range(4)] == [10, 30, 50, 70]

    # Uniform sampling on T=10, num_frames=4 -> round(linspace(0, 9, 4)) = [0, 3, 6, 9]
    ds_unif = VideoClipDataset(tmp_path, num_frames=4, img_size=8, sampling="uniform")
    clip0_u, _ = ds_unif[0]
    assert [int(clip0_u[t, 0, 0, 0].item()) for t in range(4)] == [0, 30, 60, 90]

    # Verify THWC and 1-channel CTHW conversion + DataLoader collation
    batch_clips, batch_labels = next(iter(DataLoader(ds_unif, batch_size=3, shuffle=False)))
    assert batch_clips.shape == (3, 4, 3, 8, 8) and batch_clips.dtype == torch.uint8
    assert batch_labels.tolist() == [0, 1, 1]
    assert torch.equal(batch_clips[1], torch.full((4, 3, 8, 8), 77, dtype=torch.uint8))
    assert torch.equal(batch_clips[2], torch.full((4, 3, 8, 8), 150, dtype=torch.uint8))

    # Flat folder & explicit clip_list & return_labels=False
    flat_dir = tmp_path / "flat"
    flat_dir.mkdir()
    torch.save(clip_thwc, flat_dir / "x.pt")
    ds_flat = VideoClipDataset(flat_dir, num_frames=4, img_size=8, return_labels=False)
    assert ds_flat.classes == ["unlabeled"]
    only_clip = ds_flat[0]
    assert isinstance(only_clip, torch.Tensor) and only_clip.shape == (4, 3, 8, 8)

    ds_list = VideoClipDataset(
        clip_list=[(tmp_path / "left" / "a.pt", 5), tmp_path / "right" / "b.pt"],
        num_frames=4,
        img_size=8,
    )
    assert ds_list[0][1] == 5 and ds_list[1][1] == 0


def test_video_clip_dataset_lazy_backends_and_missing_dep_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip_dir = tmp_path / "cls0"
    clip_dir.mkdir()
    mp4_path = clip_dir / "sample.mp4"
    mp4_path.write_bytes(b"fake-mp4")

    for mod in ("av", "decord", "torchvision", "torchvision.io"):
        monkeypatch.setitem(sys.modules, mod, None)

    ds_auto = VideoClipDataset(tmp_path, num_frames=4, img_size=8, backend="auto")
    with pytest.raises(ImportError, match=r"cleanjepa\[video\]"):
        _ = ds_auto[0]

    for backend in ("av", "decord", "torchvision"):
        ds_b = VideoClipDataset(tmp_path, num_frames=4, img_size=8, backend=backend)
        with pytest.raises(ImportError, match=r"cleanjepa\[video\]"):
            _ = ds_b[0]

    # Mock PyAV (`av`) decoder and verify auto-dispatch + exact pixels
    import numpy as np

    class FakeFrame:
        def __init__(self, val: int) -> None:
            self.val = val

        def to_ndarray(self, format: str = "rgb24") -> Any:
            assert format == "rgb24"
            return np.full((10, 10, 3), self.val, dtype=np.uint8)

    class FakeContainer:
        def __enter__(self) -> FakeContainer:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def decode(self, video: int = 0) -> list[FakeFrame]:
            return [FakeFrame(v * 20) for v in range(6)]

    fake_av = types.ModuleType("av")
    fake_av.open = lambda path: FakeContainer()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "av", fake_av)

    clip_av, lbl_av = ds_auto[0]
    assert lbl_av == 0 and clip_av.shape == (4, 3, 8, 8) and clip_av.dtype == torch.uint8
    # uniform on T=6, num_frames=4 -> round(linspace(0, 5, 4)) = [0, 2, 3, 5] -> [0, 40, 60, 100]
    assert [int(clip_av[t, 0, 0, 0].item()) for t in range(4)] == [0, 40, 60, 100]

    # Mock torchvision.io.read_video
    fake_tv = types.ModuleType("torchvision")
    fake_tv_io = types.ModuleType("torchvision.io")
    fake_tv_io.read_video = lambda p, pts_unit="sec": (  # type: ignore[attr-defined]
        torch.full((6, 12, 12, 3), 135, dtype=torch.uint8),
        torch.empty(0),
        {},
    )
    fake_tv.io = fake_tv_io  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torchvision", fake_tv)
    monkeypatch.setitem(sys.modules, "torchvision.io", fake_tv_io)

    ds_tv = VideoClipDataset(tmp_path, num_frames=4, img_size=8, backend="torchvision")
    clip_tv, _ = ds_tv[0]
    assert torch.equal(clip_tv, torch.full((4, 3, 8, 8), 135, dtype=torch.uint8))


def test_video_clip_dataset_error_cases(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires either"):
        VideoClipDataset()
    with pytest.raises(FileNotFoundError):
        VideoClipDataset(tmp_path / "missing")
    with pytest.raises(ValueError, match="No supported video"):
        VideoClipDataset(tmp_path)
    with pytest.raises(ValueError, match="Unknown backend"):
        VideoClipDataset(tmp_path, backend="unknown")
    with pytest.raises(ValueError, match="Unknown sampling"):
        VideoClipDataset(tmp_path, sampling="random_invalid")


def test_hdf5_video_clip_dataset_episode_boundaries_and_lazy_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    # 2-episode HDF5 payload: ep 0 has rows 0..4 (label 1), ep 1 has rows 5..9 (label 2).
    pixels = np.stack([np.full((10, 10, 3), i * 10, dtype=np.uint8) for i in range(10)], axis=0)
    ep_idx = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int64)
    step_idx = np.array([0, 1, 2, 3, 4, 0, 1, 2, 3, 4], dtype=np.int64)
    labels = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2], dtype=np.int64)

    if HAS_H5PY:
        assert h5py is not None
        h5_path = tmp_path / "episodes.h5"
        with h5py.File(h5_path, "w") as f:
            f.create_dataset("pixels", data=pixels)
            f.create_dataset("episode_idx", data=ep_idx)
            f.create_dataset("step_idx", data=step_idx)
            f.create_dataset("label", data=labels)
    else:
        h5_path = tmp_path / "mock.h5"
        store = {
            "pixels": pixels,
            "episode_idx": ep_idx,
            "step_idx": step_idx,
            "label": labels,
        }

        class FakeH5File:
            def __init__(self, path: str, mode: str = "r") -> None:
                self._store = store

            def __enter__(self) -> FakeH5File:
                return self

            def __exit__(self, *args: object) -> None:
                return None

            def __contains__(self, key: str) -> bool:
                return key in self._store

            def __getitem__(self, key: str) -> Any:
                return self._store[key]

        fake_h5py = types.ModuleType("h5py")
        fake_h5py.File = FakeH5File  # type: ignore[attr-defined]
        fake_plugin = types.ModuleType("hdf5plugin")
        monkeypatch.setitem(sys.modules, "h5py", fake_h5py)
        monkeypatch.setitem(sys.modules, "hdf5plugin", fake_plugin)

    # num_frames=3, frameskip=2 -> span=4 -> ONLY starts 0 (ep 0: [0,2,4]) and 5 (ep 1: [5,7,9])!
    ds = HDF5VideoClipDataset(h5_path, num_frames=3, frameskip=2, img_size=8)
    assert len(ds) == 2
    clip0, lbl0 = ds[0]
    clip1, lbl1 = ds[1]
    assert clip0.shape == (3, 3, 8, 8) and clip0.dtype == torch.uint8 and lbl0 == 1
    assert [int(clip0[t, 0, 0, 0].item()) for t in range(3)] == [0, 20, 40]
    assert lbl1 == 2 and [int(clip1[t, 0, 0, 0].item()) for t in range(3)] == [50, 70, 90]

    # Episode filtering + spawn-safe __getstate__
    ds_ep1 = HDF5VideoClipDataset(h5_path, num_frames=3, frameskip=2, img_size=8, episodes=[1])
    assert len(ds_ep1) == 1 and ds_ep1[0][1] == 2
    assert ds_ep1.__getstate__()["_file"] is None

    # Missing h5py raises actionable ImportError
    monkeypatch.setitem(sys.modules, "h5py", None)
    with pytest.raises(ImportError, match=r"cleanjepa\[wm\]"):
        HDF5VideoClipDataset(h5_path, num_frames=3)


def test_synthetic_video_dataset_motion_directions_and_video_vit() -> None:
    ds_a = SyntheticVideoDataset(num_samples=32, num_frames=8, img_size=32, num_classes=4, seed=11)
    ds_b = SyntheticVideoDataset(num_samples=32, num_frames=8, img_size=32, num_classes=4, seed=11)

    assert len(ds_a) == 32
    assert ds_a.classes == ["motion_0", "motion_1", "motion_2", "motion_3"]
    clip_a, lbl_a = ds_a[0]
    clip_b, lbl_b = ds_b[0]
    assert clip_a.shape == (8, 3, 32, 32) and clip_a.dtype == torch.uint8
    assert torch.equal(clip_a, clip_b) and lbl_a == lbl_b

    # Known-answer motion check: blob center moves along (cos(theta), sin(theta))
    yy = torch.linspace(-1.0, 1.0, 32).view(32, 1)
    xx = torch.linspace(-1.0, 1.0, 32).view(1, 32)
    expected_dirs = {0: (1.0, 0.0), 1: (0.0, 1.0), 2: (-1.0, 0.0), 3: (0.0, -1.0)}
    seen: set[int] = set()
    for i in range(len(ds_a)):
        clip, lbl = ds_a[i]
        if lbl in seen:
            continue
        seen.add(lbl)
        # Weight pixels above background to localize the moving foreground patch at t=0 and t=-1
        f0 = (clip[0].float().mean(dim=0) - 120.0).clamp_min(0.0)
        f1 = (clip[-1].float().mean(dim=0) - 120.0).clamp_min(0.0)
        x0 = float((f0 * xx).sum() / f0.sum().clamp_min(1e-6))
        y0 = float((f0 * yy).sum() / f0.sum().clamp_min(1e-6))
        x1 = float((f1 * xx).sum() / f1.sum().clamp_min(1e-6))
        y1 = float((f1 * yy).sum() / f1.sum().clamp_min(1e-6))
        ex, ey = expected_dirs[lbl]
        dot = (x1 - x0) * ex + (y1 - y0) * ey
        assert dot > 0.3, f"Class {lbl} moved ({x1 - x0:.2f}, {y1 - y0:.2f}), expected ({ex}, {ey})"
    assert seen == {0, 1, 2, 3}

    # End-to-end with gpu_normalize_pixels + VideoViTEncoder
    batch_u8, _ = next(iter(DataLoader(ds_a, batch_size=2)))
    normed = gpu_normalize_pixels(batch_u8, img_size=24)  # (B, T, 3, 24, 24)
    enc = VideoViTEncoder(
        num_frames=8, img_size=24, patch_size=8, tubelet_size=2, embed_dim=32, depth=1, heads=2
    )
    tokens = enc(normed.permute(0, 2, 1, 3, 4))  # (B, C, T, H, W) -> (B, N, D)
    assert tokens.shape == (2, enc.num_tokens, 32) and torch.isfinite(tokens).all()


def test_build_video_dataset_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Synthetic source
    ds_syn = build_video_dataset(
        DataConfig(source="synthetic"),
        num_samples=16,
        num_frames=4,
        img_size=16,
        num_classes=2,
        seed=3,
    )
    assert len(ds_syn) == 16 and ds_syn[0][0].shape == (4, 3, 16, 16)

    # video_folder with auto split resolution
    split_root = tmp_path / "kinetics_like"
    (split_root / "train" / "run").mkdir(parents=True)
    (split_root / "val" / "run").mkdir(parents=True)
    torch.save(
        torch.full((4, 3, 8, 8), 19, dtype=torch.uint8), split_root / "train" / "run" / "t.pt"
    )
    torch.save(torch.full((4, 3, 8, 8), 41, dtype=torch.uint8), split_root / "val" / "run" / "v.pt")

    tr = build_video_dataset(
        DataConfig(source="video_folder", path=str(split_root), split="train"),
        num_frames=4,
        img_size=8,
    )
    va = build_video_dataset(
        DataConfig(source="video_folder", path=str(split_root), split="val"),
        num_frames=4,
        img_size=8,
    )
    assert int(tr[0][0][0, 0, 0, 0].item()) == 19
    assert int(va[0][0][0, 0, 0, 0].item()) == 41

    # hdf5 source dispatch
    class FakeHDF5Video(torch.utils.data.Dataset):
        def __init__(self, path: str, **kwargs: Any) -> None:
            self.path = path
            self.kwargs = kwargs

        def __len__(self) -> int:
            return 1

        def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
            return torch.zeros((self.kwargs["num_frames"], 3, 8, 8), dtype=torch.uint8), 0

    monkeypatch.setattr(video_mod, "resolve_data", lambda p: (p, "local"))
    monkeypatch.setattr(video_mod, "HDF5VideoClipDataset", FakeHDF5Video)
    h5_ds = build_video_dataset(
        DataConfig(source="hdf5", path="/tmp/v.h5", frameskip=2), num_frames=6
    )
    assert h5_ds[0][0].shape == (6, 3, 8, 8) and h5_ds.kwargs["frameskip"] == 2

    with pytest.raises(ValueError, match="Unknown video data source"):
        build_video_dataset({"source": "bad_source"})


def test_gpu_video_random_resized_crop_known_answers_and_consistency() -> None:
    B, T, C, H, W = 3, 5, 3, 16, 16
    ramp = torch.linspace(0.0, 1.0, W).view(1, 1, 1, 1, W).expand(B, T, C, H, W).clone()

    # Exact identity in both layouts
    out_btchw = gpu_video_random_resized_crop(
        ramp,
        size=16,
        scale=(1.0, 1.0),
        ratio=(1.0, 1.0),
        hflip_prob=0.0,
        layout="btchw",
        generator=torch.Generator().manual_seed(0),
    )
    assert torch.allclose(out_btchw, ramp, atol=1e-5)

    ramp_bcthw = ramp.permute(0, 2, 1, 3, 4).contiguous()
    out_bcthw = gpu_video_random_resized_crop(
        ramp_bcthw,
        size=16,
        scale=(1.0, 1.0),
        ratio=(1.0, 1.0),
        hflip_prob=0.0,
        layout="bcthw",
        generator=torch.Generator().manual_seed(0),
    )
    assert torch.allclose(out_bcthw, ramp_bcthw, atol=1e-5)

    # Exact horizontal flip across all T frames
    flipped = gpu_video_random_resized_crop(
        ramp,
        size=16,
        scale=(1.0, 1.0),
        ratio=(1.0, 1.0),
        hflip_prob=1.0,
        layout="btchw",
        generator=torch.Generator().manual_seed(0),
    )
    assert torch.allclose(flipped, torch.flip(ramp, dims=[-1]), atol=1e-5)

    # Temporal consistency: identical input frames -> bit-identical cropped frames across T,
    # and btchw vs bcthw produce identical outputs under the same generator seed.
    base = (
        torch.rand((B, 1, C, H, W), generator=torch.Generator().manual_seed(5))
        .expand(B, T, C, H, W)
        .contiguous()
    )
    c1 = gpu_video_random_resized_crop(
        base,
        size=12,
        scale=(0.25, 0.75),
        hflip_prob=0.5,
        layout="btchw",
        generator=torch.Generator().manual_seed(99),
    )
    c2 = gpu_video_random_resized_crop(
        base.permute(0, 2, 1, 3, 4).contiguous(),
        size=12,
        scale=(0.25, 0.75),
        hflip_prob=0.5,
        layout="bcthw",
        generator=torch.Generator().manual_seed(99),
    ).permute(0, 2, 1, 3, 4)

    assert c1.shape == (B, T, C, 12, 12)
    assert torch.allclose(c1, c2, atol=1e-6)
    for b in range(B):
        for t in range(1, T):
            assert torch.equal(c1[b, t], c1[b, 0]), "crop must be identical across all T frames"

    # uint8 scaling check
    u8 = torch.full((2, 4, 3, 12, 12), 255, dtype=torch.uint8)
    u8_out = gpu_video_random_resized_crop(u8, size=8, generator=torch.Generator().manual_seed(1))
    assert u8_out.dtype == torch.float32 and torch.allclose(u8_out, torch.ones((2, 4, 3, 8, 8)))


def test_video_data_lazy_imports_on_module_load() -> None:
    code = (
        "import sys; "
        "import cleanjepa.data, cleanjepa.data.video; "
        "forbidden = {'av', 'decord', 'torchvision', 'h5py', "
        "'PIL', 'datasets', 'webdataset', 'einops'}; "
        "loaded = forbidden.intersection(sys.modules); "
        "assert not loaded, f'Eagerly imported optional deps: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_hdf5_video_clip_reopens_on_pid_change_and_filters_short_episodes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import os

    h5py = pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    import numpy as np

    path = tmp_path / "clips.h5"
    with h5py.File(path, "w") as f:
        # Episode 0 has 2 frames (too short for num_frames=4); episode 1 has 5 frames.
        f["episode_idx"] = np.array([0, 0, 1, 1, 1, 1, 1], dtype=np.int64)
        f["step_idx"] = np.array([0, 1, 0, 1, 2, 3, 4], dtype=np.int64)
        f["pixels"] = np.arange(7 * 8 * 8 * 3, dtype=np.uint8).reshape(7, 8, 8, 3)

    ds = HDF5VideoClipDataset(path, num_frames=4, frameskip=1, img_size=8)
    assert ds.all_episodes.tolist() == [1]
    clip0, _ = ds[0]
    handle0 = ds._file
    assert handle0 is not None and ds._pid == os.getpid()
    fake_pid = os.getpid() + 10_000
    monkeypatch.setattr(os, "getpid", lambda: fake_pid)
    clip1, _ = ds[0]
    assert ds._file is not handle0 and ds._pid == fake_pid
    assert torch.equal(clip0, clip1)
    handle0.close()
    ds._file.close()
