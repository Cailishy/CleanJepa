"""Unified Multimodal Vision-Language JEPA pretraining recipe (VL-JEPA / LeJEPA / Muon + WSD).

Composes orthogonal CleanJepa primitives (`build_encoder`, `TextTransformerEncoder`,
`MultimodalJEPA`, `build_multimodal_dataset`, `build_objective`, `build_optimizer`,
`build_lr_schedule`, `apply_activation_checkpointing`) using typed `TrainConfig` YAML presets and
dotted CLI overrides (`parse_config_cli`) around a flat, explicit PyTorch training loop:

  1. **Anti-Collapse Multimodal JEPA** (`objective.name=sigreg|rdmreg|vicreg|visreg|svreg`, default):
     Predicts target-modality latent embeddings via `CrossModalPredictor` (vision -> text and
     optionally text -> vision when `predictor.extra.bidirectional=true`) with NO EMA and NO
     stop-gradient, while preventing collapse in both vision and text latent spaces via `SIGReg`
     (LeJEPA, Balestriero & LeCun, 2025), `RDMReg` (Rectified LpJEPA, non-negative `relu_out`),
     or `VICReg` (Bardes et al., 2022).

  2. **EMA Target Multimodal JEPA** (`objective.name=ema`):
     Predicts layer-normalized embeddings from a momentum-updated `EMAEncoder` copy of
     `MultimodalJEPA` with smooth-L1 loss and a linear EMA momentum schedule.

Differences from official VL-JEPA (Meta FAIR, 2025):
  - Trains both a lightweight pure-PyTorch `TextTransformerEncoder` (using `SimpleHashTokenizer`
    by default, or `HFTokenizerAdapter` when configured) and the vision encoder (`ViTEncoder` or
    `VideoViTEncoder`) end-to-end instead of relying on a frozen pretrained LLM/Gemma text target.
  - Supports video-text pairs (`data.source=video_jsonl` or `synthetic_video` with
    `encoder.name=video_vit`); clips are `(T, 3, H, W)` frames and the same cross-modal latent
    prediction loop runs unchanged.
  - Optional direct global alignment (`objective.extra.align_weight > 0`) follows X-JEPA
    (Kohankhaki et al., "Latent Prediction Needs Alignment", AACL-IJCNLP 2026,
    DOI 10.18653/2026.aacl-long.232, Eq. 7-8): keep the predictive loss and add a small symmetric
    InfoNCE on pooled vision/text latents. The paper's controlled image-text study finds
    prediction-only latent JEPA gives near-zero zero-shot retrieval, while λ=0.10 direct
    alignment reaches CLIP/SigLIP-level matching; this recipe applies the same term to video-text
    as an explicit hypothesis, with a fixed or optional CLIP-style learnable temperature
    (`objective.extra.align_learnable_temp=true`) and optional DDP all-gather.
  - Supports bidirectional cross-modal latent prediction (`vision -> text` and `text -> vision`)
    and non-EMA anti-collapse objectives (`SIGReg`, `RDMReg`, `VICReg`) alongside `EMAEncoder`.
  - Runs an explicit PyTorch loop (CPU/CUDA/MPS) with optional `torchrun` DDP / FSDP2
    (`encoder.extra.dist_strategy=ddp|fsdp2`), activation checkpointing
    (`encoder.extra.grad_checkpointing=true`), Muon + WSD, in-batch held-out retrieval
    (`val_i2t_r1`, `val_t2i_r1`) logging, and final-epoch `cleanjepa/v2` `save_pretrained` export
    of the trained vision encoder into `<save_dir>/pretrained`.

Examples:
  # VL-JEPA Base (ViT-S/16 + TextTransformer + SIGReg + Muon/WSD) on a JSONL manifest
  python recipes/pretrain_multimodal.py --config configs/vljepa_base.yaml \\
      --data.path /path/to/pairs.jsonl

  # Video-text VL-JEPA (VideoViT + the same text/predictor stack) on a video JSONL manifest
  python recipes/pretrain_multimodal.py --config configs/vljepa_video.yaml \\
      --data.path /path/to/video_pairs.jsonl

  # Fast CPU smoke run on built-in synthetic paired image-caption data
  python recipes/pretrain_multimodal.py --config configs/vljepa_base.yaml \\
      --data.source synthetic --data.batch_size 8 --data.num_workers 0 \\
      --encoder.img_size 32 --encoder.patch_size 8 --encoder.embed_dim 32 \\
      --encoder.depth 1 --encoder.heads 4 --predictor.pred_dim 32 --predictor.depth 1 \\
      --predictor.heads 4 --predictor.mlp_dim 64 \\
      --set predictor.extra.latent_dim=32 --set predictor.extra.text_embed_dim=32 \\
      --set predictor.extra.text_depth=1 --set predictor.extra.text_heads=4 \\
      --set predictor.extra.text_vocab_size=256 --set predictor.extra.text_max_seq_len=16 \\
      --objective.num_proj 32 --system.amp none --epochs 2 --save_dir runs/smoke_vljepa
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, IterableDataset, RandomSampler, Subset
from torch.utils.data.distributed import DistributedSampler

from cleanjepa import (
    EMAEncoder,
    build_encoder,
    build_objective,
    enable_fast_math,
    eval_mode,
    gpu_normalize_pixels,
    import_encoder_modules,
    latent_diagnostics,
    maybe_compile,
    pick_device,
    run_metadata,
    synchronize,
)
from cleanjepa.configs import (
    TrainConfig,
    parse_config_cli,
    save_config,
    to_dict,
)
from cleanjepa.data.multimodal import SimpleHashTokenizer, build_multimodal_dataset
from cleanjepa.distributed import all_gather_with_grad, cleanup_distributed, init_distributed
from cleanjepa.models.multimodal import MultimodalJEPA, TextTransformerEncoder
from cleanjepa.optim import (
    apply_lr_wd,
    build_optimizer,
    linear_ema_momentum,
)
from cleanjepa.systems import apply_activation_checkpointing
from cleanjepa.training import (
    PRETRAIN_RESUME_FREE_KEYS,
    append_jsonl,
    call_regularizer,
    compute_wd,
    dataset_fingerprint,
    export_pretrained_bundle,
    full_optimizer_state_dict,
    full_state_dict,
    load_optimizer_state_dict,
    make_lr_schedule,
    prepare_save_dir,
    prune_checkpoints,
    resolve_amp,
    seed_epoch,
    unwrap_model,
    update_ema,
    validate_pretrain_config,
    validate_pretrain_resume,
    wrap_distributed,
)

CHECKPOINT_FORMAT = "cleanjepa.pretrain_multimodal/v1"
RESUME_FREE_KEYS = PRETRAIN_RESUME_FREE_KEYS
MAX_VAL_BATCHES = 20
MAX_LOGIT_SCALE = math.log(100.0)


def resolve_config(cfg: TrainConfig) -> TrainConfig:
    """Validate and resolve derived multimodal architecture, tokenizer, and WSD defaults."""
    validate_pretrain_config(cfg)
    if cfg.objective.name not in ("sigreg", "rdmreg", "vicreg", "visreg", "svreg", "ema"):
        raise ValueError(
            f"Unsupported multimodal objective {cfg.objective.name!r}; "
            "expected 'sigreg', 'rdmreg', 'vicreg', 'visreg', 'svreg', or 'ema'."
        )

    video_source = cfg.data.source in ("video_jsonl", "synthetic_video")
    if video_source and cfg.encoder.name != "video_vit":
        raise ValueError(
            "Video-text data sources need encoder.name='video_vit' "
            f"(got {cfg.encoder.name!r})."
        )
    if cfg.encoder.name == "video_vit" and not video_source:
        raise ValueError(
            "encoder.name='video_vit' needs data.source='video_jsonl' or 'synthetic_video' "
            f"(got {cfg.data.source!r})."
        )

    cfg.encoder.extra.setdefault("grad_checkpointing", False)
    cfg.encoder.extra.setdefault("grad_checkpointing_every_n", 1)
    dist_strategy = str(cfg.encoder.extra.get("dist_strategy", "ddp")).lower()
    if dist_strategy not in ("ddp", "fsdp2"):
        raise ValueError(
            f"Unsupported encoder.extra.dist_strategy {dist_strategy!r}; "
            "expected 'ddp' or 'fsdp2'."
        )
    cfg.encoder.extra["dist_strategy"] = dist_strategy
    cfg.predictor.embed_dim = cfg.encoder.embed_dim

    p_extra = cfg.predictor.extra
    p_extra["latent_dim"] = int(p_extra.get("latent_dim", cfg.predictor.pred_dim or 256))
    p_extra["text_vocab_size"] = int(p_extra.get("text_vocab_size", 8192))
    p_extra["text_max_seq_len"] = int(p_extra.get("text_max_seq_len", 32))
    p_extra["text_embed_dim"] = int(p_extra.get("text_embed_dim", p_extra["latent_dim"]))
    p_extra["text_depth"] = int(p_extra.get("text_depth", 4))
    p_extra["text_heads"] = int(p_extra.get("text_heads", 4))
    p_extra["text_pad_token_id"] = int(p_extra.get("text_pad_token_id", 0))
    p_extra["bidirectional"] = bool(p_extra.get("bidirectional", True))
    p_extra["norm_eps"] = float(p_extra.get("norm_eps", 1e-6))

    # Direct global alignment from X-JEPA (arXiv/AACL 2026, DOI 10.18653/2026.aacl-long.232):
    # a small symmetric InfoNCE on pooled vision/text features. Default 0 keeps the previous
    # prediction-only objective byte-for-byte.
    cfg.objective.extra["align_weight"] = float(cfg.objective.extra.get("align_weight", 0.0))
    cfg.objective.extra["align_temp"] = float(cfg.objective.extra.get("align_temp", 0.07))
    cfg.objective.extra["align_learnable_temp"] = bool(
        cfg.objective.extra.get("align_learnable_temp", False)
    )
    if cfg.objective.extra["align_weight"] < 0:
        raise ValueError(
            f"objective.extra.align_weight must be >= 0, got {cfg.objective.extra['align_weight']}."
        )
    if cfg.objective.extra["align_temp"] <= 0:
        raise ValueError(
            f"objective.extra.align_temp must be > 0, got {cfg.objective.extra['align_temp']}."
        )

    if p_extra["text_embed_dim"] % p_extra["text_heads"] != 0:
        raise ValueError(
            f"text_embed_dim ({p_extra['text_embed_dim']}) must be divisible by "
            f"text_heads ({p_extra['text_heads']})."
        )
    if cfg.predictor.pred_dim % cfg.predictor.heads != 0:
        raise ValueError(
            f"predictor.pred_dim ({cfg.predictor.pred_dim}) must be divisible by "
            f"predictor.heads ({cfg.predictor.heads})."
        )
    return cfg


def build_multimodal_model(cfg: TrainConfig) -> MultimodalJEPA:
    """Build `MultimodalJEPA` (vision + text encoders and cross-modal predictors) from `cfg`."""
    vision_encoder = build_encoder(cfg.encoder)
    p_extra = cfg.predictor.extra
    text_encoder = TextTransformerEncoder(
        vocab_size=int(p_extra["text_vocab_size"]),
        max_seq_len=int(p_extra["text_max_seq_len"]),
        embed_dim=int(p_extra["text_embed_dim"]),
        depth=int(p_extra["text_depth"]),
        heads=int(p_extra["text_heads"]),
        norm_eps=float(p_extra["norm_eps"]),
        pad_token_id=int(p_extra["text_pad_token_id"]),
    )
    return MultimodalJEPA(
        vision_encoder=vision_encoder,
        text_encoder=text_encoder,
        latent_dim=int(p_extra["latent_dim"]),
        pred_dim=cfg.predictor.pred_dim,
        pred_depth=cfg.predictor.depth,
        pred_heads=cfg.predictor.heads,
        projector_hidden=cfg.predictor.mlp_dim,
        relu_out=(cfg.objective.name == "rdmreg"),
        norm_eps=float(p_extra["norm_eps"]),
    )


def _resume_config(saved: Mapping[str, Any]) -> dict[str, Any]:
    """Saved config with alignment defaults for checkpoints written before the option existed.

    Those runs trained with the prediction-only objective, so missing alignment keys mean
    `align_weight=0`, default temperature, and fixed temperature (`align_learnable_temp=False`).
    This keeps a default-off feature from blocking resume while still detecting a real change
    to any of those values.
    """
    cfg = dict(saved)
    objective = dict(cfg.get("objective", {}))
    extra = dict(objective.get("extra", {}))
    extra.setdefault("align_weight", 0.0)
    extra.setdefault("align_temp", 0.07)
    extra.setdefault("align_learnable_temp", False)
    objective["extra"] = extra
    cfg["objective"] = objective
    return cfg


def make_datasets(
    cfg: TrainConfig,
    tokenizer: SimpleHashTokenizer,
) -> tuple[Dataset[Any], Dataset[Any] | None]:
    """Build training and optional held-out validation multimodal datasets."""
    p_extra = cfg.predictor.extra
    ds_kwargs: dict[str, object] = {
        "img_size": cfg.encoder.img_size,
        "num_frames": cfg.encoder.num_frames,
        "frame_stride": cfg.data.frameskip,
        "tokenizer": tokenizer,
        "vocab_size": int(p_extra["text_vocab_size"]),
        "max_length": int(p_extra["text_max_seq_len"]),
    }
    train_ds = build_multimodal_dataset(cfg.data, **ds_kwargs)
    if cfg.eval_every <= 0 or isinstance(train_ds, IterableDataset):
        return train_ds, None

    total = len(train_ds)
    if total >= cfg.data.batch_size + 2:
        val_count = min(max(2, int(total * 0.1)), total - cfg.data.batch_size)
        perm = torch.randperm(total, generator=torch.Generator().manual_seed(0)).tolist()
        val_indices = perm[:val_count]
        train_indices = perm[val_count:]
        return Subset(train_ds, train_indices), Subset(train_ds, val_indices)
    return train_ds, None


@torch.no_grad()
def compute_retrieval_r1(vis_feats: torch.Tensor, txt_feats: torch.Tensor) -> tuple[float, float]:
    """Compute exact tie-safe image-to-text and text-to-image Recall@1 (%) in FP32.

    Args:
        vis_feats: `(N, D)` visual (or vision-predicted text) embeddings.
        txt_feats: `(N, D)` paired text embeddings.

    Returns:
        `(i2t_r1, t2i_r1)` percentages in `[0.0, 100.0]`.
    """
    v = F.normalize(vis_feats.detach().float(), dim=-1, eps=1e-8)
    t = F.normalize(txt_feats.detach().float(), dim=-1, eps=1e-8)
    sim = v @ t.T  # (N, N)
    diag = sim.diagonal()
    # Conservative tie-breaking: count every entry >= diag excluding self so collapsed constant
    # embeddings score 0% rather than 100% Recall@1.
    i2t_ranks = (sim >= diag.unsqueeze(1)).sum(dim=1) - 1
    t2i_ranks = (sim >= diag.unsqueeze(0)).sum(dim=0) - 1
    i2t_r1 = float((i2t_ranks == 0).float().mean().item() * 100.0)
    t2i_r1 = float((t2i_ranks == 0).float().mean().item() * 100.0)
    return i2t_r1, t2i_r1


class LogitScale(nn.Module):
    """Learnable CLIP-style logit scale ``log(1 / temperature)`` for cross-modal alignment."""

    def __init__(self, align_temp: float = 0.07) -> None:
        super().__init__()
        if align_temp <= 0:
            raise ValueError(f"align_temp must be > 0, got {align_temp}.")
        self.logit_scale = nn.Parameter(
            torch.tensor(math.log(1.0 / align_temp), dtype=torch.float32)
        )

    def forward(self) -> torch.Tensor:
        """Return FP32 effective temperature ``1 / exp(clamp(logit_scale, max=log(100)))``."""
        clamped = self.logit_scale.float().clamp(max=MAX_LOGIT_SCALE)
        return 1.0 / clamped.exp()


def _sync_and_clip_grads(
    model_params: Sequence[torch.Tensor],
    logit_scale_mod: LogitScale | None,
    max_norm: float,
    *,
    distributed: bool,
    fsdp2: bool,
) -> float:
    """Sync standalone `LogitScale` gradients across ranks and clip norms without mixing DTensor."""
    if distributed and logit_scale_mod is not None and logit_scale_mod.logit_scale.grad is not None:
        torch.distributed.all_reduce(
            logit_scale_mod.logit_scale.grad, op=torch.distributed.ReduceOp.AVG
        )
    if fsdp2 and logit_scale_mod is not None:
        scale_params = [p for p in logit_scale_mod.parameters() if p.grad is not None]
        gn_m = torch.nn.utils.clip_grad_norm_(model_params, float("inf"))
        gn_m_val = float((gn_m.full_tensor() if hasattr(gn_m, "full_tensor") else gn_m).item())
        gn_s_val = (
            float(torch.nn.utils.clip_grad_norm_(scale_params, float("inf")).item())
            if scale_params
            else 0.0
        )
        total_norm = math.hypot(gn_m_val, gn_s_val)
        if math.isfinite(max_norm) and total_norm > max_norm:
            coef = max_norm / (total_norm + 1e-6)
            for param in (*model_params, *scale_params):
                if param.grad is not None:
                    param.grad.mul_(coef)
        return total_norm
    params = (
        [*model_params, *logit_scale_mod.parameters()]
        if logit_scale_mod is not None
        else list(model_params)
    )
    gn = torch.nn.utils.clip_grad_norm_(params, max_norm)
    return float((gn.full_tensor() if hasattr(gn, "full_tensor") else gn).item())


def _effective_align_temp(
    logit_scale: LogitScale | nn.Parameter | torch.Tensor | None,
    fallback_temp: float,
) -> float | torch.Tensor:
    """Resolve FP32 alignment temperature from an optional learnable `logit_scale`."""
    if logit_scale is None:
        return fallback_temp
    if isinstance(logit_scale, LogitScale):
        return logit_scale()
    clamped = logit_scale.float().clamp(max=MAX_LOGIT_SCALE)
    return 1.0 / clamped.exp()


def cross_modal_alignment_loss(
    vis_feats: torch.Tensor,
    txt_feats: torch.Tensor,
    temperature: float | torch.Tensor = 0.07,
) -> torch.Tensor:
    """Symmetric InfoNCE between paired pooled vision and text features.

    Direct global alignment follows X-JEPA (Kohankhaki et al., "Latent Prediction Needs
    Alignment", AACL-IJCNLP 2026, DOI 10.18653/2026.aacl-long.232, Eq. 7-8): the prediction loss
    is kept and a small symmetric contrastive term is added on normalized pooled features,
    ``loss = prediction + align_weight * alignment``. The paper uses a learned temperature and
    finds weight 0.10 a representative setting; this implementation uses a fixed temperature by
    default so the alignment term adds no parameters to the checkpoint, with optional
    CLIP-style learnable temperature when ``align_learnable_temp=True``.

    Args:
        vis_feats: `(B, D)` pooled vision or video features.
        txt_feats: `(B, D)` pooled text features, paired row-wise with `vis_feats`.
        temperature: Positive logit temperature (scalar float or 0D tensor).

    Returns:
        Scalar symmetric InfoNCE loss.
    """
    if vis_feats.shape[0] != txt_feats.shape[0]:
        raise ValueError(
            f"vis_feats and txt_feats need the same batch size, got "
            f"{vis_feats.shape[0]} and {txt_feats.shape[0]}."
        )
    temp_val = float(temperature.detach()) if isinstance(temperature, torch.Tensor) else temperature
    if temp_val <= 0:
        raise ValueError(f"temperature must be > 0, got {temp_val}.")
    # Keep similarity matmul and temperature scaling in FP32 even when called under AMP.
    with torch.autocast(device_type=vis_feats.device.type, dtype=torch.bfloat16, enabled=False):
        v = F.normalize(vis_feats.float(), dim=-1, eps=1e-8)
        t = F.normalize(txt_feats.float(), dim=-1, eps=1e-8)
        temp = temperature.float() if isinstance(temperature, torch.Tensor) else temperature
        logits = v @ t.T / temp  # (B, B)
        labels = torch.arange(v.size(0), device=v.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def multimodal_forward_loss(
    pixels: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    model_run: nn.Module,
    ema: EMAEncoder | None,
    objective: nn.Module,
    bidirectional: bool,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    reg_weight: float,
    align_weight: float = 0.0,
    align_temp: float = 0.07,
    gather_batch: bool = False,
    logit_scale: LogitScale | nn.Parameter | torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    dict[str, float],
]:
    """Run one multimodal JEPA forward step (anti-collapse or EMA target).

    `align_weight > 0` adds the direct global alignment term from X-JEPA (Eq. 7-8); it uses the
    pooled online `z_vis`/`z_txt` pair, so it is available in both the anti-collapse and EMA paths.
    With DDP, `gather_batch` gathers both alignment sides and the regularizer batch across ranks.

    Returns:
        `(loss, pred_loss, reg_loss, cos_sim, vis_align, txt_align, direct_vis, direct_txt,
        extra_stats)` where `vis_align` (`pred_txt`) and `txt_align` (`z_txt` / EMA `tgt_txt`)
        have shape `(B, D)`, and `direct_vis`/`direct_txt` are the pooled online `z_vis`/`z_txt`
        used by the direct retrieval metric.
    """
    extra_stats: dict[str, float] = {}
    if ema is not None:
        with (
            torch.no_grad(),
            torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp),
        ):
            tgt_txt_raw = ema.target.encode_text(input_ids, attention_mask)
            tgt_txt = F.layer_norm(tgt_txt_raw.float(), (tgt_txt_raw.size(-1),))
            tgt_vis = None
            if bidirectional:
                tgt_vis_raw = ema.target.encode_vision(pixels)
                tgt_vis = F.layer_norm(tgt_vis_raw.float(), (tgt_vis_raw.size(-1),))
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model_run(pixels, input_ids, attention_mask)
            pred_txt = out["pred_txt"]
            v2t_loss = F.smooth_l1_loss(pred_txt.float(), tgt_txt)
            if bidirectional and tgt_vis is not None:
                t2v_loss = F.smooth_l1_loss(out["pred_vis"].float(), tgt_vis)
                pred_loss = 0.5 * (v2t_loss + t2v_loss)
            else:
                pred_loss = v2t_loss
        reg_loss = torch.zeros((), device=device, dtype=torch.float32)
        align_loss = torch.zeros((), device=device, dtype=torch.float32)
        if align_weight > 0:
            align_vis, align_txt = out["z_vis"], out["z_txt"]
            if gather_batch:
                align_vis, align_txt = all_gather_with_grad(align_vis), all_gather_with_grad(align_txt)
            eff_temp = _effective_align_temp(logit_scale, align_temp)
            align_loss = cross_modal_alignment_loss(align_vis, align_txt, eff_temp)
            extra_stats["align_loss"] = float(align_loss.detach().item())
            if isinstance(eff_temp, torch.Tensor):
                extra_stats["align_temp"] = float(eff_temp.detach().item())
        loss = pred_loss + align_weight * align_loss
        vis_align = pred_txt.detach().float()
        txt_align = tgt_txt.detach().float()
        direct_vis = out["z_vis"].detach().float()
        direct_txt = out["z_txt"].detach().float()
    else:
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model_run(pixels, input_ids, attention_mask)
            z_vis = out["z_vis"]
            z_txt = out["z_txt"]
            pred_txt = out["pred_txt"]
            pred_vis = out["pred_vis"]

            v2t_loss = (pred_txt.float() - z_txt.float()).square().mean()
            if bidirectional:
                t2v_loss = (pred_vis.float() - z_vis.float()).square().mean()
                pred_loss = 0.5 * (v2t_loss + t2v_loss)
            else:
                pred_loss = v2t_loss

            # Regularize both vision and text latent distributions independently across batch B.
            joint_emb = torch.stack([z_vis, z_txt], dim=1)  # (B, 2, D)
            if gather_batch:
                joint_emb = all_gather_with_grad(joint_emb)
            reg_loss, extra_stats = call_regularizer(objective, joint_emb)
            align_loss = torch.zeros((), device=device, dtype=torch.float32)
            if align_weight > 0:
                align_vis, align_txt = z_vis, z_txt
                if gather_batch:
                    align_vis, align_txt = all_gather_with_grad(align_vis), all_gather_with_grad(align_txt)
                eff_temp = _effective_align_temp(logit_scale, align_temp)
                align_loss = cross_modal_alignment_loss(align_vis, align_txt, eff_temp)
                extra_stats["align_loss"] = float(align_loss.detach().item())
                if isinstance(eff_temp, torch.Tensor):
                    extra_stats["align_temp"] = float(eff_temp.detach().item())
            loss = pred_loss + reg_weight * reg_loss + align_weight * align_loss
        vis_align = pred_txt.detach().float()
        txt_align = z_txt.detach().float()
        direct_vis = z_vis.detach().float()
        direct_txt = z_txt.detach().float()

    cos_sim = F.cosine_similarity(vis_align, txt_align, dim=-1).mean()
    return (
        loss,
        pred_loss,
        reg_loss,
        cos_sim,
        vis_align,
        txt_align,
        direct_vis,
        direct_txt,
        extra_stats,
    )


@torch.no_grad()
def validate(
    cfg: TrainConfig,
    val_loader: DataLoader[Any],
    model: nn.Module,
    ema: EMAEncoder | None,
    objective: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    logit_scale: LogitScale | nn.Parameter | torch.Tensor | None = None,
) -> dict[str, float]:
    """Evaluate held-out validation loss, latent health, and retrieval R@1 without mutating RNG."""
    cpu_rng_state = torch.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(0)

    bidirectional = bool(cfg.predictor.extra.get("bidirectional", True))
    modules_to_eval = [m for m in (model, ema) if m is not None]
    total_samples = 0
    sum_loss = 0.0
    sum_pred = 0.0
    sum_reg = 0.0
    sum_cos = 0.0
    vis_all: list[torch.Tensor] = []
    txt_all: list[torch.Tensor] = []
    direct_vis_all: list[torch.Tensor] = []
    direct_txt_all: list[torch.Tensor] = []

    try:
        with ExitStack() as stack:
            for mod in modules_to_eval:
                stack.enter_context(eval_mode(mod))
            for batch_idx, batch in enumerate(val_loader):
                if batch_idx >= MAX_VAL_BATCHES:
                    break
                images, input_ids, attention_mask, _ = batch
                non_blocking = device.type == "cuda"
                px = gpu_normalize_pixels(
                    images.to(device, non_blocking=non_blocking),
                    img_size=cfg.encoder.img_size,
                )
                input_ids = input_ids.to(device, non_blocking=non_blocking)
                attention_mask = attention_mask.to(device, non_blocking=non_blocking)
                bsz = px.size(0)
                loss, pred_loss, reg_loss, cos_sim, vis_align, txt_align, direct_vis, direct_txt, _ = (
                    multimodal_forward_loss(
                        pixels=px,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        model_run=model,
                        ema=ema,
                        objective=objective,
                        bidirectional=bidirectional,
                        device=device,
                        amp_dtype=amp_dtype,
                        use_amp=use_amp,
                        reg_weight=cfg.objective.weight,
                        align_weight=cfg.objective.extra["align_weight"],
                        align_temp=cfg.objective.extra["align_temp"],
                        logit_scale=logit_scale,
                    )
                )
                total_samples += bsz
                sum_loss += float(loss.item()) * bsz
                sum_pred += float(pred_loss.item()) * bsz
                sum_reg += float(reg_loss.item()) * bsz
                sum_cos += float(cos_sim.item()) * bsz
                vis_all.append(vis_align.cpu())
                txt_all.append(txt_align.cpu())
                direct_vis_all.append(direct_vis.cpu())
                direct_txt_all.append(direct_txt.cpu())
    finally:
        torch.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state(cuda_rng_state, device)

    if total_samples == 0:
        return {}
    all_vis = torch.cat(vis_all, dim=0)
    all_txt = torch.cat(txt_all, dim=0)
    diag = latent_diagnostics(all_vis)
    i2t_r1, t2i_r1 = compute_retrieval_r1(all_vis, all_txt)
    direct_i2t_r1, direct_t2i_r1 = compute_retrieval_r1(
        torch.cat(direct_vis_all, dim=0), torch.cat(direct_txt_all, dim=0)
    )
    return {
        "val_loss": sum_loss / total_samples,
        "val_pred_loss": sum_pred / total_samples,
        "val_reg_loss": sum_reg / total_samples,
        "val_cos_sim": sum_cos / total_samples,
        "val_eff_rank": float(diag["eff_rank"].item()),
        "val_emb_std": float(diag["emb_std"].item()),
        "val_i2t_r1": i2t_r1,
        "val_t2i_r1": t2i_r1,
        "val_direct_i2t_r1": direct_i2t_r1,
        "val_direct_t2i_r1": direct_t2i_r1,
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point for unified Multimodal Vision-Language JEPA pretraining."""
    cfg = resolve_config(parse_config_cli(TrainConfig, argv))

    if cfg.encoder.modules:
        import_encoder_modules(cfg.encoder.modules)

    rank, world_size, dist_device = init_distributed()
    distributed = world_size > 1
    is_main = rank == 0
    dist_strategy = str(cfg.encoder.extra.get("dist_strategy", "ddp")).lower()

    try:
        if cfg.data.batch_size % world_size != 0:
            raise SystemExit(
                f"data.batch_size={cfg.data.batch_size} must be divisible by "
                f"world_size={world_size}."
            )
        rank_batch = cfg.data.batch_size // world_size

        torch.manual_seed(cfg.system.seed)
        enable_fast_math()
        device = dist_device if distributed else pick_device(cfg.system.device)
        use_amp, amp_dtype, use_scaler = resolve_amp(cfg.system.amp, device)

        p_extra = cfg.predictor.extra
        tokenizer = SimpleHashTokenizer(
            vocab_size=int(p_extra["text_vocab_size"]),
            max_length=int(p_extra["text_max_seq_len"]),
            pad_token_id=int(p_extra["text_pad_token_id"]),
        )
        tokenizer_meta = {
            "type": "simple_hash",
            "vocab_size": tokenizer.vocab_size,
            "max_length": tokenizer.max_length,
            "pad_token_id": tokenizer.pad_token_id,
        }

        train_ds, val_ds = make_datasets(cfg, tokenizer)
        is_iterable = isinstance(train_ds, IterableDataset)
        shuffle_rng = torch.Generator()
        train_sampler: DistributedSampler[Any] | None = None
        pin_memory = device.type == "cuda"
        if is_iterable:
            train_loader: DataLoader[Any] = DataLoader(
                train_ds,
                batch_size=rank_batch,
                drop_last=True,
                num_workers=cfg.data.num_workers,
                pin_memory=pin_memory,
            )
            steps_per_epoch = int(cfg.objective.extra.get("steps_per_epoch", 1000))
        else:
            if distributed:
                train_sampler = DistributedSampler(
                    train_ds,
                    num_replicas=world_size,
                    rank=rank,
                    shuffle=True,
                    drop_last=True,
                    seed=cfg.system.seed,
                )
                sampler: Any = train_sampler
            else:
                sampler = RandomSampler(train_ds, generator=shuffle_rng)
            train_loader = DataLoader(
                train_ds,
                batch_size=rank_batch,
                sampler=sampler,
                drop_last=True,
                num_workers=cfg.data.num_workers,
                pin_memory=pin_memory,
                generator=torch.Generator(),
            )
            steps_per_epoch = len(train_loader)
            if steps_per_epoch == 0:
                raise SystemExit(
                    f"data.batch_size={cfg.data.batch_size} is larger than the training dataset "
                    f"({len(train_ds)} samples)."
                )

        val_loader: DataLoader[Any] | None = None
        if val_ds is not None:
            val_loader = DataLoader(
                val_ds,
                batch_size=min(rank_batch, len(val_ds)),
                shuffle=False,
                drop_last=False,
                num_workers=cfg.data.num_workers,
                pin_memory=pin_memory,
            )

        raw_model: nn.Module = build_multimodal_model(cfg).to(device)
        objective = build_objective(cfg.objective, online_encoder=raw_model).to(device)
        ema: EMAEncoder | None = objective if isinstance(objective, EMAEncoder) else None
        logit_scale_mod: LogitScale | None = (
            LogitScale(cfg.objective.extra["align_temp"]).to(device)
            if cfg.objective.extra["align_learnable_temp"]
            else None
        )
        bidirectional = bool(p_extra["bidirectional"])
        total_steps = cfg.epochs * steps_per_epoch

        start_epoch = 1
        global_step = 0
        wsd_cooldown_start_step: int | None = None
        is_wsd_cooldown = bool(cfg.objective.extra.get("wsd_cooldown", False))
        resume_ckpt: dict[str, Any] | None = None
        if cfg.resume is not None:
            ckpt = torch.load(cfg.resume, map_location=device)
            start_epoch, global_step, wsd_cooldown_start_step = validate_pretrain_resume(
                ckpt,
                cfg,
                CHECKPOINT_FORMAT,
                RESUME_FREE_KEYS,
                is_wsd_cooldown=is_wsd_cooldown,
                saved_config=_resume_config(ckpt["config"]),
            )
            raw_model.load_state_dict(ckpt["model"])
            if ema is not None and "target" in ckpt:
                ema.target.load_state_dict(ckpt["target"])
            if logit_scale_mod is not None and "logit_scale" in ckpt:
                logit_scale_mod.load_state_dict(ckpt["logit_scale"])
            resume_ckpt = ckpt

        grad_ckpt = bool(cfg.encoder.extra.get("grad_checkpointing", False))
        every_n = int(cfg.encoder.extra.get("grad_checkpointing_every_n", 1))
        if grad_ckpt and every_n != 1:
            apply_activation_checkpointing(raw_model, every_n=every_n, use_reentrant=False)
        mp_dtype = amp_dtype if (use_amp and dist_strategy == "fsdp2") else None
        model = wrap_distributed(
            raw_model,
            device=device,
            distributed=distributed,
            strategy=dist_strategy,
            mp_dtype=mp_dtype,
            grad_checkpointing=grad_ckpt and every_n == 1,
            find_unused_parameters=(not bidirectional or ema is not None),
            fp8=(cfg.system.amp == "fp8"),
            fp8_recipe=cfg.system.fp8_recipe,
        )

        opt_modules: nn.Module | Sequence[nn.Module] = (
            [model, logit_scale_mod] if logit_scale_mod is not None else model
        )
        optimizer = build_optimizer(opt_modules, cfg.optim, device=device)
        model_params = [p for p in model.parameters() if p.requires_grad]
        scaler = torch.amp.GradScaler("cuda") if use_scaler else None
        if resume_ckpt is not None:
            load_optimizer_state_dict(optimizer, resume_ckpt["optimizer"])
            if scaler is not None and "scaler" in resume_ckpt:
                scaler.load_state_dict(resume_ckpt["scaler"])

        lr_schedule = make_lr_schedule(
            cfg.optim,
            total_steps,
            steps_per_epoch,
            cooldown_start_step=wsd_cooldown_start_step,
            decay_frac=float(cfg.objective.extra.get("wsd_decay_frac", 0.2)),
            decay_type=str(cfg.objective.extra.get("wsd_decay_type", "cosine")),
        )

        save_dir = Path(cfg.save_dir) if cfg.save_dir else None
        if save_dir is not None and is_main:
            save_dir.mkdir(parents=True, exist_ok=True)
            prepare_save_dir(save_dir, cfg.resume, global_step)
            save_config(cfg, save_dir / "config.json")

        # Compile AFTER loading resume state and wrapping so checkpoints never store `_orig_mod.`.
        compile_mode = "default" if cfg.system.compile else "none"
        model_run = maybe_compile(model, compile_mode)

        num_samples = len(train_ds) if not is_iterable else None
        provenance: dict[str, object] = {
            **run_metadata(device),
            "data_source": cfg.data.source,
            "data_path": cfg.data.path,
            "dataset_fingerprint": dataset_fingerprint(
                cfg.data.path,
                source=cfg.data.source,
                split=cfg.data.split,
                num_samples=num_samples,
            ),
            "world_size": world_size,
            "dist_strategy": dist_strategy if distributed else "none",
        }

        for epoch in range(start_epoch, cfg.epochs + 1):
            epoch_seed = seed_epoch(cfg.system.seed, epoch, shuffle_rng)
            if train_sampler is not None:
                train_sampler.set_epoch(epoch_seed)
            model.train()

            step_in_epoch = 0
            t_window = time.perf_counter()
            samples_window = 0

            for batch in train_loader:
                if is_iterable and step_in_epoch >= steps_per_epoch:
                    break
                images, input_ids, attention_mask, _ = batch
                px = gpu_normalize_pixels(
                    images.to(device, non_blocking=pin_memory),
                    img_size=cfg.encoder.img_size,
                )
                input_ids = input_ids.to(device, non_blocking=pin_memory)
                attention_mask = attention_mask.to(device, non_blocking=pin_memory)

                lr = lr_schedule(global_step)
                wd = compute_wd(global_step, total_steps, cfg.optim)
                apply_lr_wd(optimizer, lr, wd)

                loss, pred_loss, reg_loss, cos_sim, vis_align, txt_align, _, _, extra_stats = (
                    multimodal_forward_loss(
                        pixels=px,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        model_run=model_run,
                        ema=ema,
                        objective=objective,
                        bidirectional=bidirectional,
                        device=device,
                        amp_dtype=amp_dtype,
                        use_amp=use_amp,
                        reg_weight=cfg.objective.weight,
                        align_weight=cfg.objective.extra["align_weight"],
                        align_temp=cfg.objective.extra["align_temp"],
                        gather_batch=distributed,
                        logit_scale=logit_scale_mod,
                    )
                )

                optimizer.zero_grad(set_to_none=True)
                max_norm = cfg.optim.grad_clip if cfg.optim.grad_clip > 0 else float("inf")
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    grad_norm = _sync_and_clip_grads(
                        model_params,
                        logit_scale_mod,
                        max_norm,
                        distributed=distributed,
                        fsdp2=(distributed and dist_strategy == "fsdp2"),
                    )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    grad_norm = _sync_and_clip_grads(
                        model_params,
                        logit_scale_mod,
                        max_norm,
                        distributed=distributed,
                        fsdp2=(distributed and dist_strategy == "fsdp2"),
                    )
                    optimizer.step()

                momentum: float | None = None
                if ema is not None:
                    momentum = linear_ema_momentum(
                        global_step,
                        total_steps,
                        start=cfg.objective.ema_start,
                        end=cfg.objective.ema_end,
                    )
                    update_ema(ema, model, momentum)

                global_step += 1
                step_in_epoch += 1
                samples_window += px.size(0) * world_size

                should_log = (
                    (cfg.log_every > 0 and global_step % cfg.log_every == 0)
                    or step_in_epoch == steps_per_epoch
                )
                if should_log and is_main:
                    synchronize(device)
                    elapsed = max(time.perf_counter() - t_window, 1e-6)
                    pairs_per_s = samples_window / elapsed
                    diag = latent_diagnostics(vis_align)
                    batch_i2t_r1, batch_t2i_r1 = compute_retrieval_r1(vis_align, txt_align)
                    record: dict[str, object] = {
                        "epoch": epoch,
                        "step": global_step,
                        "loss": float(loss.item()),
                        "pred_loss": float(pred_loss.item()),
                        "reg_loss": float(reg_loss.item()),
                        "cos_sim": float(cos_sim.item()),
                        "grad_norm": grad_norm,
                        "eff_rank": float(diag["eff_rank"].item()),
                        "emb_std": float(diag["emb_std"].item()),
                        "emb_min_std": float(diag["emb_min_std"].item()),
                        "i2t_r1": batch_i2t_r1,
                        "t2i_r1": batch_t2i_r1,
                        "lr": lr,
                        "wd": wd,
                        "pairs_per_s": round(pairs_per_s, 1),
                        **extra_stats,
                    }
                    if momentum is not None:
                        record["momentum"] = momentum
                    extra_msg = (
                        f"momentum={momentum:.5f}"
                        if momentum is not None
                        else f"reg={record['reg_loss']:.4f}"
                    )
                    print(
                        f"epoch {epoch:02d}/{cfg.epochs} step {global_step:05d} | "
                        f"loss={record['loss']:.4f} pred={record['pred_loss']:.4f} {extra_msg} "
                        f"cos={record['cos_sim']:.3f} i2t@1={batch_i2t_r1:.1f}% "
                        f"t2i@1={batch_t2i_r1:.1f}% grad={grad_norm:.2f} "
                        f"eff_rank={record['eff_rank']:.2f} lr={lr:.2e} {pairs_per_s:.1f} pairs/s"
                    )
                    if save_dir is not None:
                        append_jsonl(save_dir / "metrics.jsonl", record)
                    t_window = time.perf_counter()
                    samples_window = 0

            if val_loader is not None and cfg.eval_every > 0 and epoch % cfg.eval_every == 0:
                use_fsdp2 = distributed and dist_strategy == "fsdp2"
                if is_main or use_fsdp2:
                    val_model = model if use_fsdp2 else unwrap_model(model)
                    val_metrics = validate(
                        cfg=cfg,
                        val_loader=val_loader,
                        model=val_model,
                        ema=ema,
                        objective=objective,
                        device=device,
                        amp_dtype=amp_dtype,
                        use_amp=use_amp,
                        logit_scale=logit_scale_mod,
                    )
                    if val_metrics and is_main:
                        print(
                            f"epoch {epoch:02d}/{cfg.epochs} val | "
                            f"val_loss={val_metrics['val_loss']:.4f} "
                            f"val_cos={val_metrics['val_cos_sim']:.3f} "
                            f"val_i2t_r1={val_metrics['val_i2t_r1']:.1f}% "
                            f"val_t2i_r1={val_metrics['val_t2i_r1']:.1f}% "
                            f"val_eff_rank={val_metrics['val_eff_rank']:.2f}"
                        )
                        if save_dir is not None:
                            append_jsonl(
                                save_dir / "metrics.jsonl",
                                {"epoch": epoch, "step": global_step, **val_metrics},
                            )

            if save_dir is not None:
                model_state = full_state_dict(model)
                opt_state = full_optimizer_state_dict(optimizer)
                if is_main:
                    payload: dict[str, object] = {
                        "format": CHECKPOINT_FORMAT,
                        "config": to_dict(cfg),
                        "model": model_state,
                        "tokenizer": tokenizer_meta,
                        "optimizer": opt_state,
                        "epoch": epoch,
                        "global_step": global_step,
                        "provenance": provenance,
                    }
                    if ema is not None:
                        payload["target"] = ema.target.state_dict()
                    if logit_scale_mod is not None:
                        payload["logit_scale"] = logit_scale_mod.state_dict()
                    if scaler is not None and scaler.is_enabled():
                        payload["scaler"] = scaler.state_dict()
                    if wsd_cooldown_start_step is not None:
                        payload["wsd_cooldown_start_step"] = wsd_cooldown_start_step
                    torch.save(payload, save_dir / f"epoch_{epoch:02d}.pt")
                    prune_checkpoints(save_dir, keep_last=cfg.keep_last)

        if save_dir is not None:
            export_vision = (
                ema.target.vision_encoder
                if ema is not None
                else unwrap_model(model).vision_encoder
            )
            export_pretrained_bundle(
                export_vision,
                save_dir,
                cfg.encoder,
                kind="encoder",
                metadata={
                    "recipe": "pretrain_multimodal",
                    "objective": cfg.objective.name,
                    "epochs": cfg.epochs,
                },
                rank=rank,
            )
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
