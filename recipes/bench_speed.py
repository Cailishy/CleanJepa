"""Measure training-step or planner-call speed with a fixed, documented protocol.

World-model training mode (`--mode train`, the default): build `JEPAWorldModel` from the flags
below, feed fixed random tensors (no data loading, so this measures the model and optimizer only),
run `--warmup` untimed steps (which also absorbs `torch.compile`), then time `--steps` steps, each
bracketed by CUDA synchronization.

Hierarchical training (`--mode hjepa`) measures the same step with two levels, stride 2,
CLS features, and SIGReg at each level. The model determines the required trajectory length.

Planning mode (`--mode plan`): build `JEPAWorldModel` and one planner (`cem`, `mppi`, or `grad`)
with the same flags, give it fixed random frames and a goal, warm up, then time `--steps`
synchronized `plan()` calls. `--amp bf16` measures the planner's bf16 rollout, and the result
records the setting. `--compile-rollout` compiles the CEM/MPPI rollout on CUDA (eager on CPU),
which captures CUDA graphs for the fixed benchmark shapes.

Image JEPA pretraining mode (`--mode image_pretrain`): benchmark
one full pretraining step for `--method ijepa` (multi-block masking + `MaskedPredictor` + EMA
update), `--method lejepa` (multi-view GPU crops + `MLPProjector` + `SIGReg`), `--method rdmreg`
(multi-view GPU crops + non-negative `MLPProjector` + `RDMReg`), or `--method visreg` / `--method svreg`
(multi-view crops + `MLPProjector` + `VISReg` / `SVReg`), reporting step ms, `images_per_s`, and peak GPU memory.

FP8 (`--amp fp8`, with `--fp8-recipe`) converts eligible linear layers through
`cleanjepa.apply_fp8` before compilation. It needs the optional `torchao` dependency; without it
the command fails with the install message from `apply_fp8`.

Video JEPA pretraining mode (`--mode video_pretrain`): benchmark one full V-JEPA 3D tubelet
pretraining step (`VideoViTEncoder` + `MaskedPredictor` + `EMAEncoder` + `MultiBlock3DMasker`
with static compile-safe mask lengths), reporting step ms, `clips_per_s`, `frames_per_s`, and
peak GPU memory.

Branch attention mode (`--mode branches`): forward+backward microbenchmark for independent
targets sharing a read-only prefix (`loop`, folded `B * K` SDPA, and
`execute_branch_transformer` `sdpa`/`packed`/supported CUDA `triton`).

All modes report the median and the 10th and 90th percentiles in milliseconds and peak GPU memory,
together with the run provenance. Results are only comparable on the same GPU with the same
software versions.

Examples:
  python recipes/bench_speed.py --amp fp16 --compile default --out bench_lewm.json
  python recipes/bench_speed.py --mode plan --planner cem --amp bf16 --img-size 16 --patch-size 4 \\
      --embed-dim 64 --enc-depth 4 --enc-heads 4 --pred-depth 2 --batch-size 8 \\
      --history-size 3 --horizon 3 --num-samples 300 --plan-iters 30 --out bench_plan.json
  python recipes/bench_speed.py --mode image_pretrain --method ijepa --amp bf16 --compile default \\
      --img-size 224 --patch-size 16 --embed-dim 768 --enc-depth 12 --enc-heads 12 \\
      --pred-dim 384 --pred-depth 6 --pred-heads 12 --batch-size 64 --out bench_ijepa.json
  python recipes/bench_speed.py --mode image_pretrain --method visreg --amp fp8 --fp8-recipe rowwise \\
      --img-size 224 --patch-size 16 --embed-dim 384 --enc-depth 12 --enc-heads 6 \\
      --batch-size 64 --out bench_visreg_fp8.json
  python recipes/bench_speed.py --mode video_pretrain --amp bf16 --compile default \\
      --num-frames 16 --tubelet-size 2 --img-size 224 --patch-size 16 --embed-dim 384 \\
      --enc-depth 12 --enc-heads 6 --pred-dim 192 --pred-depth 6 --pred-heads 6 \\
      --batch-size 16 --out bench_vjepa.json
  python recipes/bench_speed.py --mode branches --amp bf16 --batch-size 8 --pred-depth 6 \\
      --pred-dim 384 --pred-heads 6 --num-targets 4 --fixed-context-len 196 --fixed-target-len 32
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from cleanjepa import (
    FP8_RECIPES,
    EMAEncoder,
    HierarchicalLevel,
    HJEPAWorldModel,
    JEPAWorldModel,
    MLPProjector,
    RDMReg,
    SIGReg,
    StepProfiler,
    SVReg,
    VideoViTEncoder,
    VISReg,
    ViTEncoder,
    apply_fp8,
    build_planner,
    enable_fast_math,
    execute_branch_transformer,
    gpu_normalize_pixels,
    hjepa_level_losses,
    make_adamw,
    maybe_compile,
    run_metadata,
    visibility_attention_mask,
)
from cleanjepa.accel import pick_device, synchronize
from cleanjepa.models import MaskedPredictor
from cleanjepa.models.vit import TransformerBlock
from cleanjepa.training import autocast_context, make_grad_scaler, multiview_prediction_loss

_TRITON_IMAGE_METHODS: tuple[str, ...] = ("lejepa", "rdmreg")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Benchmark world-model training, image JEPA pretraining, or one planner call."
    )
    p.add_argument(
        "--mode",
        choices=["train", "hjepa", "plan", "image_pretrain", "video_pretrain", "branches"],
        default="train",
        help="What to time (default: train).",
    )
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--patch-size", type=int, default=14)
    p.add_argument("--embed-dim", type=int, default=192)
    p.add_argument("--enc-depth", type=int, default=12)
    p.add_argument("--enc-heads", type=int, default=3)
    p.add_argument("--pred-depth", type=int, default=6)
    p.add_argument("--pred-heads", type=int, default=16)
    p.add_argument(
        "--pred-dim", type=int, default=None, help="pretrain/branches: predictor/projector dim."
    )
    p.add_argument("--pred-dim-head", type=int, default=64)
    p.add_argument("--pred-mlp-dim", type=int, default=2048)
    p.add_argument("--projector-hidden-dim", type=int, default=2048)
    p.add_argument("--rep", choices=["cls", "patches"], default="cls")
    p.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Training trajectories/images, or tasks in planning.",
    )
    p.add_argument("--history-size", type=int, default=3)
    p.add_argument("--action-dim", type=int, default=10)
    p.add_argument("--amp", choices=["none", "bf16", "fp16", "fp8"], default="none")
    p.add_argument("--fp8-recipe", choices=FP8_RECIPES, default="tensorwise",
                   help="FP8 scaling recipe when --amp fp8 (default: tensorwise).")  # fmt: skip
    p.add_argument(
        "--compile",
        nargs="?",
        const="default",
        choices=["none", "default", "reduce-overhead"],
        default="none",
    )
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--steps", type=int, default=30, help="Timed steps or planner calls.")
    p.add_argument("--planner", choices=["cem", "mppi", "grad"], default="cem", help="plan mode only.")
    p.add_argument("--horizon", type=int, default=5, help="plan mode: planned action steps.")
    p.add_argument("--num-samples", type=int, default=300, help="plan mode: CEM/MPPI candidates per iteration.")
    p.add_argument("--plan-iters", type=int, default=30, help="plan mode: planner optimization iterations.")
    p.add_argument("--max-batch", type=int, default=None, help="plan mode: candidate rollouts at once.")
    p.add_argument("--compile-rollout", action="store_true",
                   help="plan mode: compile the CEM/MPPI rollout (CUDA; eager on CPU).")  # fmt: skip
    p.add_argument("--shared-history", action="store_true",
                   help="plan mode: share history prefix for CEM/MPPI via predict_branches.")  # fmt: skip
    p.add_argument(
        "--method",
        choices=["ijepa", "lejepa", "rdmreg", "visreg", "svreg"],
        default="ijepa",
        help="image_pretrain mode: pretraining method (default: ijepa).",
    )
    p.add_argument(
        "--num-targets",
        type=int,
        default=4,
        help="image_pretrain/video_pretrain/branches: target blocks K.",
    )
    p.add_argument(
        "--independent-targets",
        action="store_true",
        help="image_pretrain ijepa: predict each target block separately as in ijepa_vit_b.yaml.",
    )
    p.add_argument(
        "--fixed-context-len",
        type=int,
        default=None,
        help="ijepa/vjepa/branches: fixed context/prefix token length C.",
    )
    p.add_argument(
        "--fixed-target-len",
        type=int,
        default=None,
        help="ijepa/vjepa/branches: fixed per-block target token length M.",
    )
    p.add_argument(
        "--num-global-views",
        type=int,
        default=2,
        help="image_pretrain lejepa/rdmreg: global views per image.",
    )
    p.add_argument(
        "--num-local-views",
        type=int,
        default=6,
        help="image_pretrain lejepa/rdmreg: local views per image.",
    )
    p.add_argument(
        "--num-proj",
        type=int,
        default=1024,
        help="Number of random projections for image pretraining and H-JEPA regularizers.",
    )
    p.add_argument(
        "--use-triton",
        action="store_true",
        help="image_pretrain lejepa/rdmreg: request fused Triton regularizer kernels on CUDA.",
    )
    p.add_argument(
        "--num-frames",
        type=int,
        default=16,
        help="video_pretrain mode: frames per video clip.",
    )
    p.add_argument(
        "--tubelet-size",
        type=int,
        default=2,
        help="video_pretrain mode: temporal tubelet size.",
    )
    p.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device: auto (CUDA, then MPS, then CPU), cpu, mps, or cuda.",
    )
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args(argv)
    if args.shared_history:
        if args.mode != "plan":
            raise SystemExit(f"--shared-history requires --mode plan, got {args.mode!r}.")
        if args.planner not in ("cem", "mppi"):
            raise SystemExit(f"--shared-history requires --planner cem/mppi, got {args.planner!r}.")
        if args.compile_rollout:
            raise SystemExit("--shared-history cannot be combined with --compile-rollout.")
    if args.use_triton:
        if args.mode != "image_pretrain":
            raise SystemExit(f"--use-triton requires --mode image_pretrain, got {args.mode!r}.")
        if args.method not in _TRITON_IMAGE_METHODS:
            allowed = ", ".join(_TRITON_IMAGE_METHODS)
            raise SystemExit(
                f"--use-triton requires --method in ({allowed}), got {args.method!r}."
            )
    return args


def _maybe_apply_fp8(module: torch.nn.Module, args: argparse.Namespace) -> torch.nn.Module:
    """Convert eligible linears to FP8 before compilation when `--amp fp8` is selected."""
    if args.amp == "fp8":
        return apply_fp8(module, recipe=args.fp8_recipe)
    return module


def _benchmark_image_pretrain(
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
    measure,
) -> dict[str, object]:
    """Build and time one image JEPA pretraining step (ijepa, lejepa, rdmreg, visreg, or svreg)."""
    from cleanjepa.masking import MultiBlock2DMasker, MultiViewGenerator

    cuda = device.type == "cuda"
    use_amp = args.amp != "none"
    scaler = make_grad_scaler(cuda and args.amp == "fp16")
    mask_gen = torch.Generator().manual_seed(0)

    if args.method == "ijepa":
        encoder = ViTEncoder(
            args.img_size,
            args.patch_size,
            embed_dim=args.embed_dim,
            depth=args.enc_depth,
            heads=args.enc_heads,
            use_cls_token=False,
        ).to(device)
        ema = EMAEncoder(encoder).to(device)
        encoder = _maybe_apply_fp8(encoder, args)
        pred_dim = args.pred_dim if args.pred_dim is not None else args.embed_dim
        pred_heads = args.pred_heads if pred_dim % args.pred_heads == 0 else args.enc_heads
        predictor = _maybe_apply_fp8(
            MaskedPredictor(
                encoder.num_patches,
                args.embed_dim,
                pred_dim=pred_dim,
                depth=args.pred_depth,
                heads=pred_heads,
            ).to(device),
            args,
        )
        min_keep = min(10, max(1, encoder.num_patches // 4))
        k_targets = max(1, args.num_targets)
        num_target_blocks = k_targets if args.independent_targets else None
        keep_floor = min(max(1, min_keep), max(1, encoder.num_patches - k_targets))
        max_mb = max(1, (encoder.num_patches - keep_floor) // k_targets)
        default_mb = min(max(1, int(round(encoder.num_patches * 0.15))), max_mb)
        fixed_target_len = (
            args.fixed_target_len if args.fixed_target_len is not None else default_mb
        )
        remaining = max(1, encoder.num_patches - k_targets * fixed_target_len)
        default_mc = min(max(keep_floor, int(round(encoder.num_patches * 0.35))), remaining)
        fixed_context_len = (
            args.fixed_context_len if args.fixed_context_len is not None else default_mc
        )
        masker = MultiBlock2DMasker(
            grid_size=encoder.grid_size,
            num_targets=args.num_targets,
            min_keep=min_keep,
            fixed_context_len=fixed_context_len,
            fixed_target_len=fixed_target_len,
        )
        enc_run = maybe_compile(encoder, args.compile)
        pred_run = maybe_compile(predictor, args.compile)
        params = list(encoder.parameters()) + list(predictor.parameters())
        optimizer = make_adamw(params, lr=1e-3, weight_decay=0.04, device=device)
        pixels = torch.randn(args.batch_size, 3, args.img_size, args.img_size, device=device)

        def step_fn() -> None:
            ctx_idx, tgt_idx = masker(args.batch_size, generator=mask_gen, device=device)
            with (
                torch.no_grad(),
                autocast_context(device, dtype, enabled=use_amp),
            ):
                h = ema(pixels, return_tokens="patches")
                h = F.layer_norm(h.float(), (h.size(-1),))
                tgt = torch.gather(h, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, h.size(-1)))
            with autocast_context(device, dtype, enabled=use_amp):
                ctx = enc_run(pixels, mask_indices=ctx_idx, return_tokens="patches")
                pred = pred_run(ctx, ctx_idx, tgt_idx, num_target_blocks=num_target_blocks)
                loss = F.smooth_l1_loss(pred.float(), tgt)
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            ema.update(encoder, momentum=0.996)

        num_params = sum(p.numel() for p in params)
        regularizer_kernel: str | None = None
    else:
        encoder = ViTEncoder(
            args.img_size,
            args.patch_size,
            embed_dim=args.embed_dim,
            depth=args.enc_depth,
            heads=args.enc_heads,
            use_cls_token=True,
        ).to(device)
        encoder = _maybe_apply_fp8(encoder, args)
        pred_dim = args.pred_dim if args.pred_dim is not None else args.embed_dim
        projector = _maybe_apply_fp8(
            MLPProjector(
                args.embed_dim,
                pred_dim,
                hidden_dim=args.projector_hidden_dim,
                relu_out=(args.method == "rdmreg"),
            ).to(device),
            args,
        )
        masker = MultiViewGenerator(
            num_global_views=args.num_global_views,
            num_local_views=args.num_local_views,
            global_size=args.img_size,
            local_size=args.img_size,
        )
        regularizer_kernel = "torch"
        if cuda and args.use_triton:
            from cleanjepa.systems import HAS_TRITON

            if HAS_TRITON:
                regularizer_kernel = "triton"
        elif device.type == "mps":
            from cleanjepa.systems.mps_kernels import HAS_MPS_SHADERS, supports_mps_sort

            if (args.method == "lejepa" and HAS_MPS_SHADERS) or (
                args.method in ("rdmreg", "visreg") and supports_mps_sort(device, args.batch_size)
            ):
                regularizer_kernel = "mps"
        use_triton = regularizer_kernel == "triton"
        if args.method == "lejepa":
            reg = SIGReg(num_proj=args.num_proj, use_triton=use_triton).to(device)
        elif args.method == "rdmreg":
            reg = RDMReg(num_proj=args.num_proj, use_triton=use_triton).to(device)
        elif args.method == "svreg":
            reg = SVReg(num_proj=args.num_proj).to(device)
        else:
            reg = VISReg(num_proj=args.num_proj).to(device)
        reg_weight = {"lejepa": 0.05, "rdmreg": 0.5, "visreg": 0.5, "svreg": 0.5}[args.method]
        enc_run = maybe_compile(encoder, args.compile)
        proj_run = maybe_compile(projector, args.compile)
        params = list(encoder.parameters()) + list(projector.parameters())
        optimizer = make_adamw(params, lr=5e-4, weight_decay=0.05, device=device)
        raw_pixels = torch.randint(
            0,
            256,
            (args.batch_size, 3, args.img_size, args.img_size),
            dtype=torch.uint8,
            device=device,
        )

        def step_fn() -> None:
            global_views, local_views = masker(raw_pixels, generator=mask_gen)
            all_views = [*global_views, *local_views]
            num_views = len(all_views)
            num_global = len(global_views)
            stacked = gpu_normalize_pixels(torch.cat(all_views, dim=0))
            with autocast_context(device, dtype, enabled=use_amp):
                feats = enc_run(stacked, return_tokens="cls")
                z = (
                    proj_run(feats).reshape(num_views, args.batch_size, -1).transpose(0, 1)
                )  # (B, V, D)
            pred_loss, _ = multiview_prediction_loss(z, num_global)
            reg_out = reg(z)
            reg_loss = reg_out[0] if isinstance(reg_out, tuple) else reg_out
            loss = pred_loss + reg_weight * reg_loss
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

        num_params = sum(p.numel() for p in params)

    times_t = torch.tensor(measure(step_fn), dtype=torch.float64)
    median_ms = times_t.quantile(0.5).item()
    return {
        "mode": "image_pretrain",
        "method": args.method,
        "regularizer_kernel": regularizer_kernel,
        "config": vars(args),
        "median_ms": round(median_ms, 2),
        "p10_ms": round(times_t.quantile(0.1).item(), 2),
        "p90_ms": round(times_t.quantile(0.9).item(), 2),
        "images_per_s": round(args.batch_size / max(median_ms / 1000.0, 1e-9), 1),
        "peak_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if cuda else None,
        "params_m": round(num_params / 1e6, 2),
        "provenance": run_metadata(device),
    }


def _benchmark_video_pretrain(
    args: argparse.Namespace,
    device: torch.device,
    dtype: torch.dtype,
    measure,
) -> dict[str, object]:
    """Build and time one V-JEPA 3D tubelet pretraining step."""
    from cleanjepa.masking import MultiBlock3DMasker

    cuda = device.type == "cuda"
    use_amp = args.amp != "none"
    scaler = make_grad_scaler(cuda and args.amp == "fp16")
    mask_gen = torch.Generator().manual_seed(0)

    encoder = VideoViTEncoder(
        num_frames=args.num_frames,
        img_size=args.img_size,
        patch_size=args.patch_size,
        tubelet_size=args.tubelet_size,
        embed_dim=args.embed_dim,
        depth=args.enc_depth,
        heads=args.enc_heads,
    ).to(device)
    ema = EMAEncoder(encoder).to(device)
    encoder = _maybe_apply_fp8(encoder, args)
    pred_dim = args.pred_dim if args.pred_dim is not None else args.embed_dim
    pred_heads = args.pred_heads if pred_dim % args.pred_heads == 0 else args.enc_heads
    predictor = _maybe_apply_fp8(
        MaskedPredictor(
            encoder.num_tokens,
            args.embed_dim,
            pred_dim=pred_dim,
            depth=args.pred_depth,
            heads=pred_heads,
            num_mask_tokens=1,
            zero_init_mask_tokens=True,
        ).to(device),
        args,
    )

    grid_3d = (encoder.t_grid, encoder.h_grid, encoder.w_grid)
    num_tokens = encoder.num_tokens
    k_targets = max(1, args.num_targets)
    p_mask = 1.0 - (1.0 - 0.15) ** k_targets
    default_mc = max(1, min(num_tokens - 1, int(round(num_tokens * (1.0 - p_mask) * 0.55))))
    fixed_context_len = (
        args.fixed_context_len if args.fixed_context_len is not None else default_mc
    )
    default_mt = max(
        1,
        min(num_tokens - fixed_context_len, int(round(num_tokens * p_mask * 0.65))),
    )
    fixed_target_len = args.fixed_target_len if args.fixed_target_len is not None else default_mt
    min_keep = min(10, fixed_context_len)
    masker = MultiBlock3DMasker(
        grid_size=grid_3d,
        num_targets=k_targets,
        min_keep=min_keep,
        fixed_context_len=fixed_context_len,
        fixed_target_len=fixed_target_len,
    )

    enc_run = maybe_compile(encoder, args.compile)
    pred_run = maybe_compile(predictor, args.compile)
    params = list(encoder.parameters()) + list(predictor.parameters())
    optimizer = make_adamw(params, lr=6.25e-4, weight_decay=0.04, device=device)
    # VideoViTEncoder expects (B, C, T, H, W).
    video = torch.randn(
        args.batch_size, 3, args.num_frames, args.img_size, args.img_size, device=device
    )

    def step_fn() -> None:
        ctx_idx, tgt_idx = masker(args.batch_size, generator=mask_gen, device=device)
        with (
            torch.no_grad(),
            autocast_context(device, dtype, enabled=use_amp),
        ):
            h = ema(video)
            h = F.layer_norm(h.float(), (h.size(-1),))
            tgt = torch.gather(h, 1, tgt_idx.unsqueeze(-1).expand(-1, -1, h.size(-1)))
        with autocast_context(device, dtype, enabled=use_amp):
            ctx = enc_run(video, mask_indices=ctx_idx)
            pred = pred_run(ctx, ctx_idx, tgt_idx)
            loss = F.l1_loss(pred.float(), tgt)
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        ema.update(encoder, momentum=0.998)

    times_t = torch.tensor(measure(step_fn), dtype=torch.float64)
    median_ms = times_t.quantile(0.5).item()
    clips_per_s = args.batch_size / max(median_ms / 1000.0, 1e-9)
    return {
        "mode": "video_pretrain",
        "method": "vjepa",
        "config": vars(args),
        "median_ms": round(median_ms, 2),
        "p10_ms": round(times_t.quantile(0.1).item(), 2),
        "p90_ms": round(times_t.quantile(0.9).item(), 2),
        "clips_per_s": round(clips_per_s, 1),
        "frames_per_s": round(clips_per_s * args.num_frames, 1),
        "peak_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if cuda else None,
        "params_m": round(sum(p.numel() for p in params) / 1e6, 2),
        "provenance": run_metadata(device),
    }


def _emit_result(result: dict[str, object], out_path: str | None) -> None:
    text = json.dumps(result, indent=2)
    print(text)
    if out_path:
        Path(out_path).write_text(text + "\n")


def _build_branch_benchmark(
    batch_size: int, prefix_len: int, target_len: int, num_targets: int,
    dim: int, depth: int, heads: int, device: torch.device, amp: str = "none",
) -> tuple[
    nn.ModuleList, torch.Tensor, torch.Tensor, torch.Tensor,
    dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]],
]:
    """Build shared `TransformerBlock` stack, leaf inputs, and read-only prefix branch paths."""
    attn_dtype = {"none": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}.get(amp)
    if attn_dtype is None or (amp == "fp16" and device.type != "cuda"):
        raise ValueError(f"Unsupported --amp {amp!r} for --mode branches on {device.type}.")
    if prefix_len < 0 or min(batch_size, target_len, num_targets, dim, depth, heads) < 1:
        raise ValueError("Branches require prefix_len >= 0 and all other dims >= 1.")

    torch.manual_seed(0)
    blocks = nn.ModuleList([TransformerBlock(dim, heads) for _ in range(depth)]).to(device)
    prefix = torch.randn(batch_size, prefix_len, dim, device=device, requires_grad=True)
    b_shape = (batch_size, num_targets, target_len, dim)
    branches = torch.randn(b_shape, device=device, requires_grad=True)
    target = torch.randn(b_shape, device=device)
    mask = (
        visibility_attention_mask(prefix_len, target_len, visibility="isolated", device=device)
        if prefix_len else None
    )
    last_idx = depth - 1

    def run_loop(p: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        outs = []
        for k in range(num_targets):
            x = torch.cat([p, b[:, k]], dim=1) if prefix_len else b[:, k]
            for blk in blocks:
                x = blk(x, attn_mask=mask)
            outs.append(x[:, prefix_len:])
        return torch.stack(outs, dim=1)

    def run_folded(p: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        x = torch.cat([p[:, None].expand(-1, num_targets, -1, -1), b], dim=2) if prefix_len else b
        x = x.reshape(batch_size * num_targets, prefix_len + target_len, dim)
        for idx, blk in enumerate(blocks):
            # Final target queries see all folded keys; omitting mask skips prefix queries/proj.
            x = blk(x, output_start=prefix_len) if idx == last_idx else blk(x, attn_mask=mask)
        return x.reshape(b_shape)

    backends = ["sdpa", "packed"]
    from cleanjepa.systems.prefix_attn_kernel import supports_branch_prefix_triton

    if supports_branch_prefix_triton(dim // heads, device, attn_dtype, prefix_len=prefix_len):
        backends.append("triton")
    impls: dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
        "loop": run_loop, "folded": run_folded,
        **{
            f"shared_prefix_{b}": partial(
                execute_branch_transformer, blocks,
                visibility="isolated", context_reads_target=False, backend=b,
            )
            for b in backends
        },
    }
    return blocks, prefix, branches, target, impls


def _benchmark_branches(
    args: argparse.Namespace, device: torch.device, dtype: torch.dtype
) -> dict[str, object]:
    """Time forward+backward independent targets sharing a read-only prefix."""
    pred_dim = args.pred_dim if args.pred_dim is not None else args.embed_dim
    prefix_len = 64 if args.fixed_context_len is None else args.fixed_context_len
    target_len = 16 if args.fixed_target_len is None else args.fixed_target_len
    blocks, prefix, branches, target, impls = _build_branch_benchmark(
        args.batch_size, prefix_len, target_len, args.num_targets,
        pred_dim, args.pred_depth, args.pred_heads, device, amp=args.amp,
    )
    use_amp, profiler = args.amp != "none", StepProfiler(device)

    def run_step(fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]) -> None:
        with autocast_context(device, dtype, enabled=use_amp):
            loss = F.mse_loss(fn(prefix, branches).float(), target)
        loss.backward()

    order = list(impls)
    for step in range(-args.warmup, args.steps):
        if step == 0:
            synchronize(device)
            order = list(impls)
        for name in order:
            blocks.zero_grad(set_to_none=True)
            prefix.grad = branches.grad = None
            if step < 0:
                run_step(impls[name])
            else:
                with profiler.stage(name):
                    run_step(impls[name])
        order = order[1:] + order[:1]
    blocks.zero_grad(set_to_none=True)
    prefix.grad = branches.grad = None

    implementations = {}
    for name, stats in profiler.summary().items():
        t = torch.tensor(stats.samples_ms, dtype=torch.float64)
        implementations[name] = {
            "median_ms": float(t.quantile(0.5)), "p10_ms": float(t.quantile(0.1)),
            "p90_ms": float(t.quantile(0.9)),
            "peak_memory_mb": None if stats.peak_mib is None else round(stats.peak_mib, 1),
        }
    return {
        "mode": "branches", "config": vars(args),
        "shapes": {
            "batch_size": args.batch_size, "prefix_len": prefix_len, "target_len": target_len,
            "num_targets": args.num_targets, "dim": pred_dim, "depth": args.pred_depth,
            "heads": args.pred_heads, "head_dim": pred_dim // args.pred_heads,
        },
        "implementations": implementations, "provenance": run_metadata(device),
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.steps < 1:
        raise SystemExit("--steps must be at least 1.")
    if args.warmup < 0:
        raise SystemExit("--warmup must be at least 0.")
    if args.mode == "hjepa" and args.rep != "cls":
        raise SystemExit("--mode hjepa requires --rep cls.")
    if args.mode == "plan" and args.amp in ("fp16", "fp8"):
        raise SystemExit("--mode plan supports --amp none or bf16; fp16/fp8 are training-only options here.")
    torch.manual_seed(0)
    enable_fast_math()
    device = pick_device(args.device)
    cuda = device.type == "cuda"
    if args.amp == "fp16" and not cuda:
        raise SystemExit("--amp fp16 needs CUDA.")
    # "none" disables autocast; its placeholder dtype is bfloat16 because PyTorch 2.1 rejects any other
    # CPU autocast dtype even when autocast is disabled. FP8 uses BF16 autocast around converted linears.
    dtype = {"none": torch.bfloat16, "bf16": torch.bfloat16, "fp16": torch.float16, "fp8": torch.bfloat16}[args.amp]

    def sync() -> None:
        synchronize(device)

    def measure(fn) -> list[float]:
        for _ in range(args.warmup):
            fn()
        sync()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(args.steps):
            start = time.perf_counter()
            fn()
            sync()
            times.append((time.perf_counter() - start) * 1000)
        return times

    if args.mode == "image_pretrain":
        _emit_result(_benchmark_image_pretrain(args, device, dtype, measure), args.out)
        return
    if args.mode == "video_pretrain":
        _emit_result(_benchmark_video_pretrain(args, device, dtype, measure), args.out)
        return
    if args.mode == "branches":
        if args.compile != "none":
            raise SystemExit("--mode branches does not support --compile; use --compile none.")
        try:
            _emit_result(_benchmark_branches(args, device, dtype), args.out)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        return

    encoder = ViTEncoder(args.img_size, args.patch_size, embed_dim=args.embed_dim, depth=args.enc_depth, heads=args.enc_heads)
    model = JEPAWorldModel(
        encoder, args.action_dim, embed_dim=args.embed_dim, history_size=args.history_size,
        representation=args.rep, predictor_depth=args.pred_depth, predictor_heads=args.pred_heads,
        predictor_dim_head=args.pred_dim_head, predictor_mlp_dim=args.pred_mlp_dim,
        projector_hidden_dim=args.projector_hidden_dim,
    ).to(device)  # fmt: skip
    if args.mode == "hjepa":
        upper = HierarchicalLevel(
            input_dim=args.embed_dim, embed_dim=args.embed_dim, history_size=args.history_size,
            predictor_depth=args.pred_depth, predictor_heads=args.pred_heads,
            predictor_dim_head=args.pred_dim_head, predictor_mlp_dim=args.pred_mlp_dim,
            projector_hidden_dim=args.projector_hidden_dim,
        )
        model = HJEPAWorldModel(model, [upper]).to(device)
    model = _maybe_apply_fp8(model, args)
    level1 = model.level1 if args.mode == "hjepa" else model
    level1.encoder = maybe_compile(level1.encoder, args.compile)
    level1.predictor = maybe_compile(level1.predictor, args.compile)

    if args.mode in ("train", "hjepa"):
        if args.mode == "hjepa":
            T = model.required_level1_steps(rollout_steps=1)
            regs = {level: SIGReg(num_proj=args.num_proj).to(device) for level in (1, 2)}
        else:
            T = args.history_size + 1
            sigreg = SIGReg().to(device)
        optimizer = make_adamw(model.parameters(), lr=5e-5, weight_decay=1e-3, device=device)
        scaler = make_grad_scaler(cuda and args.amp == "fp16")

        pixels = torch.randn(args.batch_size, T, 3, args.img_size, args.img_size, device=device)
        actions = torch.randn(args.batch_size, T, args.action_dim, device=device)

        def train_step() -> None:
            with autocast_context(device, dtype, enabled=args.amp != "none"):
                if args.mode == "hjepa":
                    encoded = model.encode_hierarchical(pixels, actions, rollout_steps=1)
                    loss, _ = hjepa_level_losses(model, encoded, reg_fns=regs, reg_weights={1: 0.09, 2: 0.09})
                else:
                    emb = model.encode_pixels(pixels)
                    history = slice(None, args.history_size)
                    pred = model.predict(emb[:, history], model.encode_actions(actions)[:, history])
                    loss = (pred.float() - emb[:, 1:].float()).pow(2).mean() + 0.09 * sigreg(emb)
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None and scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

        times = measure(train_step)
        times_t = torch.tensor(times)
        median_ms = times_t.quantile(0.5).item()
        result = {
            "mode": args.mode,
            "config": vars(args),
            "median_ms": round(median_ms, 2),
            "p10_ms": round(times_t.quantile(0.1).item(), 2),
            "p90_ms": round(times_t.quantile(0.9).item(), 2),
            "trajectories_per_s": round(args.batch_size / (median_ms / 1000), 1),
            "peak_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if cuda else None,
            "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
            "provenance": run_metadata(device),
        }
    else:
        model.eval()
        planner = build_planner(
            args.planner, model, args.horizon, args.num_samples, args.plan_iters, args.max_batch,
            amp=args.amp, compile_rollout=args.compile_rollout, shared_history=args.shared_history,
        )
        init_pixels = torch.randn(args.batch_size, args.history_size, 3, args.img_size, args.img_size, device=device)
        goal_pixels = torch.randn(args.batch_size, 1, 3, args.img_size, args.img_size, device=device)
        past_actions = torch.randn(args.batch_size, args.history_size - 1, args.action_dim, device=device)

        def plan_step() -> None:
            planner.plan(init_pixels, goal_pixels, args.action_dim, past_actions=past_actions)

        times = measure(plan_step)
        times_t = torch.tensor(times)
        median_ms = times_t.quantile(0.5).item()
        result = {
            "mode": "plan",
            "config": vars(args),
            "planner": args.planner,
            "median_ms": round(median_ms, 2),
            "p10_ms": round(times_t.quantile(0.1).item(), 2),
            "p90_ms": round(times_t.quantile(0.9).item(), 2),
            "plans_per_s": round(1000 / median_ms, 2),
            "peak_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if cuda else None,
            "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
            "provenance": run_metadata(device),
        }
    _emit_result(result, args.out)


if __name__ == "__main__":
    main()
