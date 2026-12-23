"""Known-answer CPU tests for `cleanjepa.data.vision` datasets and GPU batch transforms."""

from __future__ import annotations

import io
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset

from cleanjepa.accel import gpu_normalize_pixels
from cleanjepa.configs import DataConfig
from cleanjepa.data import (
    HFImageDataset,
    HFStreamingImageDataset,
    ImageFolderDataset,
    SyntheticImageDataset,
    WebDatasetImageDataset,
    build_image_dataset,
    gpu_color_jitter,
    gpu_multiview_crop,
    gpu_random_resized_crop,
)
from cleanjepa.data import vision as vision_mod

try:
    from PIL import Image as PILImage

    HAS_PIL = True
except ImportError:
    PILImage = None
    HAS_PIL = False


def _save_solid_png(
    path: Path, rgb: tuple[int, int, int], size: tuple[int, int], mode: str = "RGB"
) -> None:
    assert PILImage is not None
    path.parent.mkdir(parents=True, exist_ok=True)
    if mode == "L":
        img = PILImage.new("L", size, color=rgb[0])
    elif mode == "RGBA":
        img = PILImage.new("RGBA", size, color=(*rgb, 128))
    else:
        img = PILImage.new("RGB", size, color=rgb)
    img.save(path, format="PNG")


@pytest.mark.skipif(not HAS_PIL, reason="Pillow not installed")
def test_imagefolder_loads_real_pngs_and_collates(tmp_path: Path) -> None:
    _save_solid_png(tmp_path / "cat" / "c0.png", (200, 10, 20), size=(24, 16))
    _save_solid_png(tmp_path / "cat" / "c1_gray.png", (90, 90, 90), size=(12, 12), mode="L")
    _save_solid_png(tmp_path / "dog" / "d0.png", (10, 180, 240), size=(14, 20), mode="RGBA")

    ds = ImageFolderDataset(tmp_path, img_size=16)
    assert ds.classes == ["cat", "dog"]
    assert ds.class_to_idx == {"cat": 0, "dog": 1}
    assert len(ds) == 3

    img0, lbl0 = ds[0]
    assert img0.shape == (3, 16, 16) and img0.dtype == torch.uint8 and lbl0 == 0
    assert torch.equal(img0[0], torch.full((16, 16), 200, dtype=torch.uint8))
    assert torch.equal(img0[1], torch.full((16, 16), 10, dtype=torch.uint8))
    assert torch.equal(img0[2], torch.full((16, 16), 20, dtype=torch.uint8))

    img1, lbl1 = ds[1]
    assert img1.shape == (3, 16, 16) and lbl1 == 0
    assert torch.equal(img1, torch.full((3, 16, 16), 90, dtype=torch.uint8))

    img2, lbl2 = ds[2]
    assert img2.shape == (3, 16, 16) and lbl2 == 1
    assert torch.equal(img2[0], torch.full((16, 16), 10, dtype=torch.uint8))
    assert torch.equal(img2[1], torch.full((16, 16), 180, dtype=torch.uint8))
    assert torch.equal(img2[2], torch.full((16, 16), 240, dtype=torch.uint8))

    # DataLoader collation across different native resolutions works cleanly.
    batch_imgs, batch_labels = next(iter(DataLoader(ds, batch_size=3, shuffle=False)))
    assert batch_imgs.shape == (3, 3, 16, 16) and batch_imgs.dtype == torch.uint8
    assert batch_labels.tolist() == [0, 0, 1]

    # return_labels=False returns image tensor directly.
    ds_no_lbl = ImageFolderDataset(tmp_path, img_size=16, return_labels=False)
    only_img = ds_no_lbl[0]
    assert isinstance(only_img, torch.Tensor) and only_img.shape == (3, 16, 16)


def test_imagefolder_pt_tensors_work_without_pillow_and_lazy_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "alpha").mkdir()
    (tmp_path / "beta").mkdir()

    t_chw = torch.full((3, 8, 8), 42, dtype=torch.uint8)
    t_hwc = torch.full((10, 10, 3), 123, dtype=torch.uint8)
    torch.save(t_chw, tmp_path / "alpha" / "a.pt")
    torch.save(t_hwc, tmp_path / "beta" / "b.pt")

    # Block Pillow completely; pure-torch .pt files must still load.
    monkeypatch.setitem(sys.modules, "PIL", None)
    monkeypatch.setitem(sys.modules, "PIL.Image", None)

    ds = ImageFolderDataset(tmp_path, img_size=8)
    assert ds.classes == ["alpha", "beta"]
    img_a, lbl_a = ds[0]
    img_b, lbl_b = ds[1]
    assert lbl_a == 0 and torch.equal(img_a, t_chw)
    assert (
        lbl_b == 1
        and img_b.shape == (3, 8, 8)
        and torch.equal(img_b, torch.full((3, 8, 8), 123, dtype=torch.uint8))
    )

    # Attempting to load a .png without Pillow must raise an actionable ImportError.
    (tmp_path / "alpha" / "fake.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    ds_png = ImageFolderDataset(tmp_path, img_size=8)
    png_idx = next(i for i, (p, _) in enumerate(ds_png.samples) if p.suffix == ".png")
    with pytest.raises(ImportError, match=r"cleanjepa\[vision\]"):
        _ = ds_png[png_idx]


def test_imagefolder_error_cases(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ImageFolderDataset(tmp_path / "does_not_exist")
    with pytest.raises(ValueError, match="No class subdirectories"):
        ImageFolderDataset(tmp_path)
    (tmp_path / "empty_class").mkdir()
    with pytest.raises(ValueError, match="No supported image"):
        ImageFolderDataset(tmp_path)


def test_hf_image_dataset_map_and_streaming_and_lazy_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    t0 = torch.full((3, 12, 12), 55, dtype=torch.uint8)
    t1 = torch.full((3, 12, 12), 200, dtype=torch.uint8)
    rows: list[dict[str, Any]] = [{"image": t0, "label": 0}, {"image": t1, "label": 1}]

    if HAS_PIL:
        buf = io.BytesIO()
        assert PILImage is not None
        PILImage.new("RGB", (10, 10), color=(30, 60, 90)).save(buf, format="PNG")
        rows.append({"image": {"bytes": buf.getvalue()}, "label": 2})

    # Map-style HFImageDataset
    map_ds = HFImageDataset(dataset=rows, img_size=8, streaming=False)
    assert isinstance(map_ds, Dataset) and not isinstance(map_ds, IterableDataset)
    assert len(map_ds) == len(rows)
    img0, lbl0 = map_ds[0]
    assert (
        img0.shape == (3, 8, 8)
        and lbl0 == 0
        and torch.equal(img0, torch.full((3, 8, 8), 55, dtype=torch.uint8))
    )
    if HAS_PIL:
        img2, lbl2 = map_ds[2]
        assert lbl2 == 2
        assert torch.equal(img2[0], torch.full((8, 8), 30, dtype=torch.uint8))
        assert torch.equal(img2[1], torch.full((8, 8), 60, dtype=torch.uint8))
        assert torch.equal(img2[2], torch.full((8, 8), 90, dtype=torch.uint8))

    # Streaming HFImageDataset
    stream_ds = HFImageDataset(dataset=iter(rows), img_size=8, streaming=True)
    assert isinstance(stream_ds, HFImageDataset)
    assert isinstance(stream_ds, HFStreamingImageDataset)
    assert isinstance(stream_ds, IterableDataset)
    streamed = list(DataLoader(stream_ds, batch_size=2))
    assert streamed[0][0].shape == (2, 3, 8, 8)
    assert streamed[0][1].tolist() == [0, 1]

    # Missing `datasets` dependency error
    monkeypatch.setitem(sys.modules, "datasets", None)
    with pytest.raises(ImportError, match=r"cleanjepa\[vision\]"):
        HFImageDataset("cifar10", split="train")

    # Mocked `datasets.load_dataset` forwarding check
    recorded: dict[str, Any] = {}
    fake_datasets = types.ModuleType("datasets")

    def fake_load_dataset(path: str, **kwargs: Any) -> list[dict[str, Any]]:
        recorded["path"] = path
        recorded["kwargs"] = kwargs
        return rows[:2]

    fake_datasets.load_dataset = fake_load_dataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    wrapped = HFImageDataset(
        "fake/imagenet", name="mini", split="validation", streaming=False, img_size=8
    )
    assert recorded["path"] == "fake/imagenet"
    assert recorded["kwargs"] == {"name": "mini", "split": "validation", "streaming": False}
    assert len(wrapped) == 2


def test_webdataset_loader_pipeline_and_lazy_import(monkeypatch: pytest.MonkeyPatch) -> None:
    t0 = torch.full((3, 10, 10), 77, dtype=torch.uint8)
    t1 = torch.full((3, 10, 10), 144, dtype=torch.uint8)
    ds = WebDatasetImageDataset(
        "unused.tar",
        img_size=8,
        pipeline=[(t0, b"3\n"), (t1, "1")],
    )
    assert isinstance(ds, IterableDataset)
    items = list(ds)
    assert len(items) == 2
    assert items[0][0].shape == (3, 8, 8) and items[0][1] == 3
    assert items[1][0].shape == (3, 8, 8) and items[1][1] == 1

    # Missing `webdataset` raises actionable ImportError
    monkeypatch.setitem(sys.modules, "webdataset", None)
    with pytest.raises(ImportError, match=r"cleanjepa\[vision\]"):
        WebDatasetImageDataset("/tmp/shard-{000..001}.tar")

    # Mocked `webdataset` pipeline construction check
    calls: list[tuple[str, Any]] = []

    class FakeWDS:
        def __init__(self, urls: Any, resampled: bool = False) -> None:
            calls.append(("init", (urls, resampled)))

        def shuffle(self, buf: int) -> FakeWDS:
            calls.append(("shuffle", buf))
            return self

        def decode(self, mode: str) -> FakeWDS:
            calls.append(("decode", mode))
            return self

        def to_tuple(self, *keys: str) -> list[tuple[torch.Tensor, int]]:
            calls.append(("to_tuple", keys))
            return [(t0, 5)]

    fake_wds = types.ModuleType("webdataset")
    fake_wds.WebDataset = FakeWDS  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "webdataset", fake_wds)

    ds_mock = WebDatasetImageDataset(
        "shards-{0..3}.tar",
        img_size=8,
        shuffle_buffer=100,
        resampled=True,
    )
    out = list(ds_mock)
    assert len(out) == 1 and out[0][1] == 5
    assert calls == [
        ("init", ("shards-{0..3}.tar", True)),
        ("shuffle", 100),
        ("decode", "pil"),
        ("to_tuple", ("jpg;png;jpeg;webp", "cls")),
    ]


def test_synthetic_dataset_and_build_image_dataset_factory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Synthetic source: deterministic and class-separable
    ds_a = build_image_dataset(
        DataConfig(source="synthetic"), num_samples=40, img_size=16, num_classes=4, seed=5
    )
    ds_b = SyntheticImageDataset(num_samples=40, img_size=16, num_classes=4, seed=5)
    assert len(ds_a) == 40
    img_a, lbl_a = ds_a[0]
    img_b, lbl_b = ds_b[0]
    assert img_a.shape == (3, 16, 16) and img_a.dtype == torch.uint8
    assert torch.equal(img_a, img_b) and lbl_a == lbl_b

    # ImageFolder source with automatic `root/split` resolution
    split_root = tmp_path / "imagenet_like"
    (split_root / "train" / "c0").mkdir(parents=True)
    (split_root / "val" / "c0").mkdir(parents=True)
    torch.save(torch.full((3, 8, 8), 11, dtype=torch.uint8), split_root / "train" / "c0" / "t.pt")
    torch.save(torch.full((3, 8, 8), 22, dtype=torch.uint8), split_root / "val" / "c0" / "v.pt")

    train_ds = build_image_dataset(
        DataConfig(source="imagefolder", path=str(split_root), split="train"), img_size=8
    )
    val_ds = build_image_dataset(
        DataConfig(source="imagefolder", path=str(split_root), split="val"), img_size=8
    )
    assert int(train_ds[0][0][0, 0, 0].item()) == 11
    assert int(val_ds[0][0][0, 0, 0].item()) == 22

    # Direct folder without split subdir falls back to root directly
    direct_root = tmp_path / "direct"
    (direct_root / "c0").mkdir(parents=True)
    torch.save(torch.full((3, 8, 8), 33, dtype=torch.uint8), direct_root / "c0" / "x.pt")
    direct_ds = build_image_dataset(
        {"source": "imagefolder", "path": str(direct_root), "split": "train"}
    )
    assert int(direct_ds[0][0][0, 0, 0].item()) == 33

    # Missing split under a split-structured root must raise instead of turning `train/` into a class.
    missing_split_root = tmp_path / "split_only_train"
    (missing_split_root / "train" / "cat").mkdir(parents=True)
    torch.save(torch.zeros((3, 8, 8), dtype=torch.uint8), missing_split_root / "train" / "cat" / "a.pt")
    with pytest.raises(FileNotFoundError, match="val"):
        build_image_dataset(DataConfig(source="imagefolder", path=str(missing_split_root), split="val"))

    # DataConfig.extra passes source-specific keys through cleanly.
    extra_ds = build_image_dataset(
        DataConfig(source="synthetic", extra={"num_samples": 12, "num_classes": 3, "seed": 2}),
        img_size=8,
    )
    assert len(extra_ds) == 12

    # HDF5 source adapter: converts (H, W, C) uint8 -> (C, H, W) uint8 and returns label 0
    class FakeHDF5FrameDataset(Dataset):
        def __init__(self, path: str) -> None:
            self.path = path
            self.frames = [torch.full((12, 12, 3), 88, dtype=torch.uint8)]

        def __len__(self) -> int:
            return len(self.frames)

        def __getitem__(self, idx: int) -> torch.Tensor:
            return self.frames[idx]

    monkeypatch.setattr(vision_mod, "resolve_data", lambda p: (p, "local"))
    monkeypatch.setattr(vision_mod, "HDF5FrameDataset", FakeHDF5FrameDataset)
    h5_ds = build_image_dataset(DataConfig(source="hdf5", path="/tmp/fake.h5"), img_size=8)
    h5_img, h5_lbl = h5_ds[0]
    assert h5_img.shape == (3, 8, 8) and h5_img.dtype == torch.uint8 and h5_lbl == 0
    assert torch.equal(h5_img, torch.full((3, 8, 8), 88, dtype=torch.uint8))

    # HF and WebDataset sources through build_image_dataset
    hf_ds = build_image_dataset(
        {
            "source": "hf",
            "dataset": [{"image": torch.zeros((3, 8, 8), dtype=torch.uint8), "label": 4}],
        }
    )
    assert hf_ds[0][1] == 4
    wds_ds = build_image_dataset(
        {"source": "webdataset", "pipeline": [(torch.zeros((3, 8, 8), dtype=torch.uint8), 7)]}
    )
    assert next(iter(wds_ds))[1] == 7

    with pytest.raises(ValueError, match="Unknown data source"):
        build_image_dataset({"source": "unknown_source"})


def test_gpu_batch_transforms_known_answers_and_normalize_pipeline() -> None:
    B, C, H, W = 2, 3, 16, 16
    ramp = torch.linspace(0.0, 1.0, W).view(1, 1, 1, W).expand(B, C, H, W).clone()

    # Exact identity crop
    cropped_id = gpu_random_resized_crop(
        ramp,
        size=16,
        scale=(1.0, 1.0),
        ratio=(1.0, 1.0),
        hflip_prob=0.0,
        generator=torch.Generator().manual_seed(0),
    )
    assert torch.allclose(cropped_id, ramp, atol=1e-5)

    # Exact horizontal flip
    cropped_flip = gpu_random_resized_crop(
        ramp,
        size=16,
        scale=(1.0, 1.0),
        ratio=(1.0, 1.0),
        hflip_prob=1.0,
        generator=torch.Generator().manual_seed(0),
    )
    assert torch.allclose(cropped_flip, torch.flip(ramp, dims=[-1]), atol=1e-5)

    # Color jitter no-op when prob=0 and deterministic under generator
    assert torch.equal(gpu_color_jitter(ramp, prob=0.0), ramp)
    j1 = gpu_color_jitter(ramp, prob=1.0, generator=torch.Generator().manual_seed(3))
    j2 = gpu_color_jitter(ramp, prob=1.0, generator=torch.Generator().manual_seed(3))
    assert torch.equal(j1, j2)

    # End-to-end uint8 batch -> gpu_normalize_pixels -> gpu_multiview_crop
    ds = SyntheticImageDataset(num_samples=8, img_size=24, num_classes=2, seed=0)
    batch_u8, _ = next(iter(DataLoader(ds, batch_size=4)))
    normed = gpu_normalize_pixels(batch_u8, img_size=24)
    g_views, l_views = gpu_multiview_crop(
        normed,
        num_global_views=2,
        num_local_views=3,
        global_size=24,
        generator=torch.Generator().manual_seed(19),
    )
    assert len(g_views) == 2 and len(l_views) == 3
    assert all(v.shape == (4, 3, 24, 24) and torch.isfinite(v).all() for v in g_views + l_views)


def test_lazy_imports_on_module_load() -> None:
    code = (
        "import sys; "
        "import cleanjepa.masking, cleanjepa.data, cleanjepa.data.vision; "
        "forbidden = {'PIL', 'datasets', 'webdataset', 'torchvision', 'h5py', 'einops'}; "
        "loaded = forbidden.intersection(sys.modules); "
        "assert not loaded, f'Eagerly imported optional deps: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
