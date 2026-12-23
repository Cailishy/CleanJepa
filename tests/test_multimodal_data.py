"""Known-answer CPU tests for `cleanjepa.data.multimodal` datasets and tokenizers."""

from __future__ import annotations

import json
import os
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
from cleanjepa.data.multimodal import (
    HFMultimodalDataset,
    HFStreamingMultimodalDataset,
    HFTokenizerAdapter,
    MultimodalPairDataset,
    SimpleHashTokenizer,
    SyntheticMultimodalDataset,
    SyntheticVideoTextDataset,
    VideoTextDataset,
    build_multimodal_dataset,
)
from cleanjepa.data.video import SyntheticVideoDataset

try:
    from PIL import Image as PILImage

    HAS_PIL = True
except ImportError:
    PILImage = None
    HAS_PIL = False


def test_simple_hash_tokenizer_layout_specials_and_cross_process_determinism() -> None:
    tok = SimpleHashTokenizer(
        vocab_size=128, max_length=8, pad_token_id=0, bos_token_id=1, eos_token_id=2
    )

    ids, mask = tok("Red Circle!")
    assert ids.shape == (8,) and ids.dtype == torch.long
    assert mask.shape == (8,) and mask.dtype == torch.long
    # Tokens: [BOS, "red", "circle", "!", EOS, PAD, PAD, PAD] -> 5 valid, 3 pad
    assert ids[0].item() == 1
    assert ids[4].item() == 2
    assert ids[5:].tolist() == [0, 0, 0]
    assert mask.tolist() == [1, 1, 1, 1, 1, 0, 0, 0]
    assert all(3 <= int(i) < 128 for i in ids[1:4].tolist())

    # Truncation preserves BOS at 0 and EOS at max_length - 1
    long_ids, long_mask = tok("one two three four five six seven eight nine ten")
    assert long_ids[0].item() == 1 and long_ids[-1].item() == 2
    assert long_mask.tolist() == [1] * 8

    # Custom non-zero special IDs never collide with hashed content tokens
    custom = SimpleHashTokenizer(
        vocab_size=12, max_length=6, pad_token_id=5, bos_token_id=2, eos_token_id=9
    )
    special_set = {5, 2, 9}
    for word in ("red", "blue", "green", "circle", "square", "stripe", "ring", "cross", "0", "1"):
        tid = custom.token_to_id(word)
        assert 0 <= tid < 12 and tid not in special_set

    # Batch encoding and empty batch
    b_ids, b_mask = tok(["red circle", "blue square"])
    assert b_ids.shape == (2, 8) and b_mask.shape == (2, 8)
    assert torch.equal(b_ids[0], tok.encode("red circle")[0])
    e_ids, e_mask = tok.encode_batch([])
    assert e_ids.shape == (0, 8) and e_mask.shape == (0, 8)

    # Cross-process determinism independent of PYTHONHASHSEED
    expected = tok.encode("a photo of a red circle")[0].tolist()
    env = {**os.environ, "PYTHONHASHSEED": "424242"}
    code = (
        "from cleanjepa.data.multimodal import SimpleHashTokenizer; "
        "t = SimpleHashTokenizer(vocab_size=128, max_length=8); "
        "print(t.encode('a photo of a red circle')[0].tolist())"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True
    )
    assert proc.stdout.strip() == str(expected)


def test_hf_tokenizer_adapter_mock_and_lazy_import(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError, match=r"cleanjepa\[multimodal\]"):
        HFTokenizerAdapter("openai/clip-vit-base-patch16")

    class FakeHFTokenizer:
        vocab_size = 500
        pad_token_id = None
        eos_token = "<eos>"
        pad_token = None

        def __call__(
            self,
            texts: list[str],
            *,
            padding: str,
            truncation: bool,
            max_length: int,
            return_tensors: str,
        ) -> dict[str, torch.Tensor]:
            assert padding == "max_length" and truncation and return_tensors == "pt"
            ids = torch.zeros((len(texts), max_length), dtype=torch.long)
            mask = torch.zeros((len(texts), max_length), dtype=torch.long)
            for i, text in enumerate(texts):
                n = min(max_length, max(1, len(text.split())))
                ids[i, :n] = torch.arange(1, n + 1)
                mask[i, :n] = 1
            return {"input_ids": ids, "attention_mask": mask}

    fake_tr = types.ModuleType("transformers")

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(name: str, **kwargs: Any) -> FakeHFTokenizer:
            assert name == "fake/tok"
            return FakeHFTokenizer()

    fake_tr.AutoTokenizer = FakeAutoTokenizer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tr)

    adapter = HFTokenizerAdapter("fake/tok", max_length=6)
    assert adapter.vocab_size == 500
    ids, mask = adapter("hello world")
    assert ids.tolist() == [1, 2, 0, 0, 0, 0]
    assert mask.tolist() == [1, 1, 0, 0, 0, 0]
    b_ids, b_mask = adapter(["one", "one two three"])
    assert b_ids.shape == (2, 6) and b_mask[1].tolist() == [1, 1, 1, 0, 0, 0]


def test_multimodal_pair_dataset_jsonl_json_and_lazy_pil(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    torch.save(torch.full((3, 12, 12), 60, dtype=torch.uint8), img_dir / "a.pt")
    torch.save(torch.full((12, 12, 3), 180, dtype=torch.uint8), img_dir / "b.pt")

    manifest = tmp_path / "pairs.jsonl"
    lines = [
        json.dumps({"image": "imgs/a.pt", "text": "bright red circle", "label": 1}),
        json.dumps({"image": "imgs/b.pt", "caption": ["blue square", "alt caption"]}),
    ]
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Block Pillow to prove .pt manifests work with zero extra dependencies.
    monkeypatch.setitem(sys.modules, "PIL", None)
    monkeypatch.setitem(sys.modules, "PIL.Image", None)

    tok = SimpleHashTokenizer(vocab_size=256, max_length=10)
    ds = MultimodalPairDataset(manifest, tokenizer=tok, img_size=8)
    assert len(ds) == 2

    img0, ids0, mask0, lbl0 = ds[0]
    img1, ids1, mask1, lbl1 = ds[1]
    assert img0.shape == (3, 8, 8) and img0.dtype == torch.uint8 and lbl0 == 1
    assert torch.equal(img0, torch.full((3, 8, 8), 60, dtype=torch.uint8))
    assert torch.equal(ids0, tok.encode("bright red circle")[0])
    assert lbl1 == 0 and torch.equal(img1, torch.full((3, 8, 8), 180, dtype=torch.uint8))
    assert torch.equal(ids1, tok.encode("blue square")[0])

    # DataLoader collation check
    b_img, b_ids, b_mask, b_lbl = next(iter(DataLoader(ds, batch_size=2, shuffle=False)))
    assert b_img.shape == (2, 3, 8, 8) and b_ids.shape == (2, 10)
    assert b_mask.shape == (2, 10) and b_lbl.tolist() == [1, 0]

    # Attempting to load a PNG with Pillow blocked raises actionable ImportError
    fake_png = img_dir / "c.png"
    fake_png.write_bytes(b"\x89PNG\r\n\x1a\n")
    json_manifest = tmp_path / "pairs.json"
    json_manifest.write_text(
        json.dumps([{"image": "imgs/c.png", "text": "green ring", "label": 2}]), encoding="utf-8"
    )
    ds_png = MultimodalPairDataset(json_manifest, tokenizer=tok, img_size=8)
    with pytest.raises(ImportError, match=r"cleanjepa\[vision\]"):
        _ = ds_png[0]


@pytest.mark.skipif(not HAS_PIL, reason="Pillow not installed")
def test_multimodal_pair_dataset_real_png(tmp_path: Path) -> None:
    assert PILImage is not None
    png_path = tmp_path / "sample.png"
    PILImage.new("RGB", (14, 10), color=(210, 40, 80)).save(png_path, format="PNG")
    manifest = tmp_path / "m.json"
    manifest.write_text(
        json.dumps({"records": [{"image": "sample.png", "text": "a red patch", "label": 3}]}),
        encoding="utf-8",
    )
    ds = MultimodalPairDataset(manifest, img_size=8)
    img, ids, mask, lbl = ds[0]
    assert img.shape == (3, 8, 8) and lbl == 3 and mask.sum().item() == 5
    assert int(img[0, 0, 0].item()) == 210 and int(img[1, 0, 0].item()) == 40


def test_hf_multimodal_dataset_map_streaming_and_lazy_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        {"image": torch.full((3, 10, 10), 40, dtype=torch.uint8), "text": "red circle", "label": 0},
        {
            "image": torch.full((3, 10, 10), 90, dtype=torch.uint8),
            "caption": "blue box",
            "label": 1,
        },
    ]
    tok = SimpleHashTokenizer(vocab_size=256, max_length=8)

    map_ds = HFMultimodalDataset(dataset=rows, tokenizer=tok, img_size=8, streaming=False)
    assert isinstance(map_ds, Dataset) and not isinstance(map_ds, IterableDataset)
    assert len(map_ds) == 2
    img, ids, mask, lbl = map_ds[1]
    assert img.shape == (3, 8, 8) and lbl == 1 and torch.equal(ids, tok.encode("blue box")[0])

    stream_ds = HFMultimodalDataset(dataset=iter(rows), tokenizer=tok, img_size=8, streaming=True)
    assert isinstance(stream_ds, HFMultimodalDataset)
    assert isinstance(stream_ds, HFStreamingMultimodalDataset)
    assert isinstance(stream_ds, IterableDataset)
    batch = next(iter(DataLoader(stream_ds, batch_size=2)))
    assert batch[0].shape == (2, 3, 8, 8) and batch[3].tolist() == [0, 1]

    # Missing `datasets` dependency error
    monkeypatch.setitem(sys.modules, "datasets", None)
    with pytest.raises(ImportError, match=r"cleanjepa\[multimodal\]"):
        HFMultimodalDataset("fake/coco", split="train")


def test_synthetic_multimodal_dataset_and_factory(tmp_path: Path) -> None:
    ds_a = build_multimodal_dataset(
        DataConfig(source="synthetic"),
        num_samples=48,
        img_size=24,
        num_classes=12,
        max_length=16,
        vocab_size=512,
        seed=7,
    )
    ds_b = SyntheticMultimodalDataset(
        num_samples=48, img_size=24, num_classes=12, max_length=16, vocab_size=512, seed=7
    )
    assert len(ds_a) == 48 and len(ds_a.class_prompts) == 12
    assert len(set(ds_a.class_prompts)) == 12

    item_a = ds_a[0]
    item_b = ds_b[0]
    assert item_a[0].shape == (3, 24, 24) and item_a[0].dtype == torch.uint8
    assert item_a[1].shape == (16,) and item_a[2].shape == (16,)
    assert torch.equal(item_a[0], item_b[0]) and torch.equal(item_a[1], item_b[1])
    assert item_a[3] == item_b[3]

    # Known-answer visual-semantic correspondence: class 0 is red circle, class 1 is blue square.
    c0_imgs = [ds_a[i][0] for i in range(len(ds_a)) if ds_a[i][3] == 0]
    c1_imgs = [ds_a[i][0] for i in range(len(ds_a)) if ds_a[i][3] == 1]
    c0_center = torch.stack(c0_imgs).float()[:, :, 10:14, 10:14].mean(dim=(0, 2, 3))
    c1_center = torch.stack(c1_imgs).float()[:, :, 10:14, 10:14].mean(dim=(0, 2, 3))
    assert c0_center[0] > c0_center[1] + 100 and c0_center[0] > c0_center[2] + 100
    assert c1_center[2] > c1_center[0] + 100 and c1_center[2] > c1_center[1] + 100

    # Prompt batch encoding produces distinct sequences per class
    p_ids, p_mask = ds_a.tokenizer.encode_batch(ds_a.class_prompts)
    assert p_ids.shape == (12, 16) and p_mask.shape == (12, 16)
    assert len({tuple(row.tolist()) for row in p_ids}) == 12

    # End-to-end DataLoader + gpu_normalize_pixels
    imgs, ids, masks, lbls = next(iter(DataLoader(ds_a, batch_size=4)))
    normed = gpu_normalize_pixels(imgs, img_size=24)
    assert normed.shape == (4, 3, 24, 24) and torch.isfinite(normed).all()
    assert ids.shape == (4, 16) and masks.shape == (4, 16) and lbls.shape == (4,)

    # Factory dispatch for jsonl & hf & error on unknown source
    rec_ds = build_multimodal_dataset(
        {
            "source": "jsonl",
            "records": [{"image": torch.zeros((3, 8, 8), dtype=torch.uint8), "text": "hello"}],
            "max_length": 12,
            "vocab_size": 128,
        }
    )
    assert rec_ds[0][1].shape == (12,)
    hf_ds = build_multimodal_dataset(
        {
            "source": "hf",
            "dataset": [{"image": torch.zeros((3, 8, 8), dtype=torch.uint8), "text": "world"}],
            "max_length": 12,
        }
    )
    assert hf_ds[0][1].shape == (12,)
    with pytest.raises(ValueError, match="Unknown multimodal data source"):
        build_multimodal_dataset({"source": "invalid_mm"})


def test_multimodal_data_lazy_imports_on_module_load() -> None:
    code = (
        "import sys; "
        "import cleanjepa.data.multimodal; "
        "forbidden = {'PIL', 'datasets', 'transformers', 'tokenizers', "
        "'webdataset', 'h5py', 'av', 'decord', 'torchvision', 'einops'}; "
        "loaded = forbidden.intersection(sys.modules); "
        "assert not loaded, f'Eagerly imported optional deps: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_video_text_jsonl_dataset_and_factory(tmp_path: Path) -> None:
    clips = SyntheticVideoDataset(num_samples=6, num_frames=4, img_size=16, num_classes=3, seed=2)
    records = []
    for i in range(len(clips)):
        clip, label = clips[i]
        path = tmp_path / f"clip_{i}.pt"
        torch.save(clip, path)
        records.append({"video": path.name, "text": f"motion {label}", "label": label})
    manifest = tmp_path / "pairs.jsonl"
    manifest.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")

    dataset = build_multimodal_dataset(
        {
            "source": "video_jsonl",
            "path": str(manifest),
            "num_frames": 4,
            "img_size": 16,
            "max_length": 8,
            "vocab_size": 128,
        }
    )
    assert isinstance(dataset, VideoTextDataset) and len(dataset) == 6
    clip, ids, mask, label = dataset[0]
    assert clip.shape == (4, 3, 16, 16) and clip.dtype == torch.uint8
    assert ids.shape == (8,) and mask.shape == (8,) and label == records[0]["label"]

    batch = next(iter(DataLoader(dataset, batch_size=3)))
    assert batch[0].shape == (3, 4, 3, 16, 16)
    assert gpu_normalize_pixels(batch[0], img_size=16).shape == (3, 4, 3, 16, 16)

    # In-memory clips skip the file system and still use the same normalization path.
    memory = build_multimodal_dataset(
        {
            "source": "video_jsonl",
            "records": [{"video": torch.zeros(4, 3, 16, 16, dtype=torch.uint8), "text": "still"}],
            "num_frames": 4,
            "img_size": 16,
            "max_length": 8,
            "vocab_size": 128,
        }
    )
    assert memory[0][0].shape == (4, 3, 16, 16)

    with pytest.raises(KeyError, match="Video column"):
        build_multimodal_dataset(
            {"source": "video_jsonl", "records": [{"text": "missing"}]}
        )[0]
    missing = tmp_path / "missing.jsonl"
    missing.write_text('{"video": "nope.pt", "text": "x"}\n', encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Video file"):
        VideoTextDataset(missing)[0]


def test_synthetic_video_text_dataset_and_factory() -> None:
    dataset = build_multimodal_dataset(
        {
            "source": "synthetic_video",
            "num_samples": 12,
            "num_frames": 4,
            "img_size": 16,
            "num_classes": 3,
            "max_length": 8,
            "vocab_size": 128,
            "seed": 5,
        }
    )
    assert isinstance(dataset, SyntheticVideoTextDataset) and len(dataset) == 12
    assert len(dataset.class_prompts) == 3 and len(set(dataset.class_prompts)) == 3
    clip, ids, mask, label = dataset[0]
    assert clip.shape == (4, 3, 16, 16) and clip.dtype == torch.uint8
    assert ids.shape == (8,) and mask.shape == (8,)
    assert torch.equal(clip, dataset.video[0][0]) and label == int(dataset.video.labels[0])
    assert len(set(dataset.captions)) > 1

    ids_prompts, mask_prompts = dataset.tokenizer.encode_batch(dataset.class_prompts)
    assert ids_prompts.shape == (3, 8) and mask_prompts.shape == (3, 8)


def test_hf_tokenizer_adapter_counts_added_special_tokens() -> None:
    from cleanjepa.data.multimodal import HFTokenizerAdapter

    class _AddedTokensTokenizer:
        vocab_size = 100
        pad_token_id = 100

        def __len__(self) -> int:
            return 102  # 100 base + 2 added special tokens

        def __call__(self, texts, **kwargs):
            return {"input_ids": [[1, 101, 100]], "attention_mask": [[1, 1, 0]]}

    adapter = HFTokenizerAdapter(tokenizer=_AddedTokensTokenizer(), max_length=3)
    assert adapter.vocab_size == 102
