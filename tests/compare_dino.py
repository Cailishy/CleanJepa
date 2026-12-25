"""Paired single-device DINO experiment using the image recipe's training loop.

From the repo root after an editable install (train/ and val/ share class folders):

    python tests/compare_dino.py --config configs/dino_vit_s.yaml \
        --data.path /datasets/images --save_dir /results/pair42 --system.seed 42

Run on an A100 for GPU evidence. Use --v2-first to counterbalance order across pairs.
The first epoch warms up both paths. Throughput includes loading and training, excludes
checkpointing and the final frozen EMA probe. Use a fresh output directory per pair.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
from helpers import _load_recipe
from torch.utils.data import DataLoader

from cleanjepa import diagnose_training_step, gpu_normalize_pixels, pick_device
from cleanjepa.configs import TrainConfig, parse_config_cli, to_dict
from cleanjepa.probes import extract_features, linear_probe_evaluate, load_encoder_checkpoint
from cleanjepa.results import make_result, write_result
from cleanjepa.training import autocast_context, dataset_fingerprint


def reference_dino(
    raw_images,
    enc_run,
    proj_run,
    ema,
    ema_projector,
    objective,
    masker,
    mask_gen,
    img_size,
    use_cls,
    device,
    amp_dtype,
    use_amp,
    *,
    update_center=True,
):
    """Direct PyTorch multi-crop baseline, independent of relations and DINOLoss.forward."""
    global_views, local_views = masker(raw_images, generator=mask_gen)
    batch = raw_images.size(0)

    def encode(model, views):
        pixels = gpu_normalize_pixels(torch.cat(views))
        return model(pixels, return_tokens="cls")

    with autocast_context(device, amp_dtype, enabled=use_amp):
        if local_views and local_views[0].shape[-2:] != global_views[0].shape[-2:]:
            features = torch.cat([encode(enc_run, global_views), encode(enc_run, local_views)])
        else:
            features = encode(enc_run, global_views + local_views)
        student = proj_run(features).view(-1, batch, objective.out_dim).float()
        with torch.no_grad():
            teacher = (
                ema_projector(encode(ema, global_views))
                .view_as(student[: len(global_views)])
                .float()
            )

    targets = F.softmax((teacher - objective.center) / objective.teacher_temp, dim=-1)
    log_probs = F.log_softmax(student / objective.student_temp, dim=-1)
    pairs = [
        -(target * pred).sum(-1).mean()
        for i, target in enumerate(targets)
        for j, pred in enumerate(log_probs)
        if i != j
    ]
    loss = torch.stack(pairs).mean()
    with torch.no_grad():
        if update_center and objective.training:
            objective.center.mul_(objective.center_momentum).add_(
                teacher.mean((0, 1)), alpha=1 - objective.center_momentum
            )
        stats = {
            "teacher_entropy": -(targets * targets.clamp_min(1e-12).log()).sum(-1).mean(),
            "center_norm": objective.center.norm(),
        }
        cosine = F.cosine_similarity(student, teacher.mean(0), dim=-1).mean()
    return loss, loss, loss.new_zeros(()), cosine, features[:batch].detach().float(), stats


def _measure(name, argv, cfg, train, val, device, order):
    # A private module per arm keeps the production recipe and its defaults untouched.
    recipe = _load_recipe("pretrain_image")
    if name == "reference":
        recipe.dino_forward_loss = reference_dino
    folder = Path(cfg.save_dir) / name
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    recipe.main([*argv, "--save_dir", str(folder)])
    peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
    rates = [row["img_per_s"] for row in rows[1:]]
    # Equal, drop-last epochs: use the harmonic mean of the recipe's epoch rates.
    rate = statistics.harmonic_mean(rates)
    encoder, _ = load_encoder_checkpoint(
        str(folder / f"epoch_{cfg.epochs:02d}.pt"), device, which="target"
    )

    def features(dataset):
        loader = DataLoader(
            dataset, batch_size=cfg.data.batch_size, num_workers=cfg.data.num_workers
        )
        return extract_features(encoder, loader, device=device, pool="cls")

    x, y = features(train)
    held_out, labels = features(val)
    probe = linear_probe_evaluate(
        x, y, held_out, labels, num_classes=len(train.classes), seed=cfg.system.seed, device=device
    )
    report = diagnose_training_step(held_out)
    metrics = {
        "img_per_s": rate,
        "ms_per_step": 1000 * cfg.data.batch_size / rate,
        "loss": rows[-1]["loss"],
        "eff_rank": report.effective_rank,
        "emb_std": report.emb_std,
        "isotropy": report.isotropy,
        "probe_top1": probe["top1"],
    }
    if peak is not None:
        metrics["peak_allocated_mib"] = peak / 2**20
    result = make_result(
        "dino_" + name,
        metrics,
        {
            **to_dict(cfg),
            "order": order,
            "warmup_epochs_excluded": 1,
            "probe": "frozen EMA CLS, FP32 linear, 50 epochs, top1 percent",
            "epoch_img_per_s": rates,
        },
        {
            "train": len(train),
            "val": len(val),
            "classes": train.classes,
            "fingerprint": dataset_fingerprint(cfg.data.path),
        },
        device,
    )
    write_result(folder / "result.json", result)


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--v2-first", action="store_true")
    options, args = parser.parse_known_args(argv)
    args.extend(["--eval_every", "0", "--log_every", "0", "--no-log_diagnostics"])
    recipe = _load_recipe("pretrain_image")
    cfg = recipe.resolve_config(parse_config_cli(TrainConfig, args))
    if (
        cfg.objective.name != "dino"
        or cfg.encoder.name != "vit"
        or not cfg.encoder.extra["use_cls_token"]
    ):
        raise ValueError("Use the DINO ViT preset with CLS pooling")
    local_size = cfg.masking.extra.get("local_size", cfg.encoder.img_size)
    if cfg.masking.num_local_views and local_size % cfg.encoder.patch_size:
        raise ValueError("Local crop size must be divisible by the ViT patch size")
    if cfg.resume or cfg.epochs < 2 or int(os.environ.get("WORLD_SIZE", 1)) != 1:
        raise ValueError("Run at least two fresh epochs on one device")
    root = Path(cfg.data.path)
    if (
        cfg.data.source != "imagefolder"
        or cfg.data.split != "train"
        or not all((root / split).is_dir() for split in ("train", "val"))
    ):
        raise ValueError("Expected separate imagefolder train/ and val/ directories")
    train = recipe.build_image_dataset(cfg.data, img_size=cfg.encoder.img_size)
    val = recipe.build_image_dataset(cfg.data, split="val", img_size=cfg.encoder.img_size)
    if train.classes != val.classes or len(train.classes) < 2 or train.root.samefile(val.root):
        raise ValueError("Use disjoint train/val splits with identical class mappings")
    if set(p.resolve() for p, _ in train.samples).intersection(p.resolve() for p, _ in val.samples):
        raise ValueError("Probe examples must be held out from training")
    device = pick_device(cfg.system.device)
    order = ["v2", "reference"] if options.v2_first else ["reference", "v2"]
    output = Path(cfg.save_dir).resolve()
    if output.is_relative_to(root.resolve()):
        raise ValueError("Keep experiment output outside the dataset")
    output.mkdir(parents=True, exist_ok=False)
    for name in order:
        _measure(name, args, cfg, train, val, device, order)


if __name__ == "__main__":
    main()
