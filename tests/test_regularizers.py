"""Anti-collapse regularizers, EMA, and the DDP gather gradient."""

import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from helpers import _exact_epps_pulley, _tiny_encoder
from torch import nn

from cleanjepa import (
    DSReg,
    EMAEncoder,
    RDMReg,
    SIGReg,
    SVReg,
    VICReg,
    VISReg,
    all_gather_with_grad,
)


def test_rdmreg_vicreg_and_ema():
    emb = torch.relu(torch.randn(16, 4, 32, requires_grad=True))
    rdm_loss, rdm_stats = RDMReg(num_proj=32)(emb)
    assert torch.isfinite(rdm_loss)
    assert 0.0 <= rdm_stats["rdm_active_frac"].item() <= 1.0

    vic_loss, vic_stats = VICReg()(emb)
    assert torch.isfinite(vic_loss)
    assert "vicreg_std" in vic_stats and "vicreg_cov" in vic_stats
    (rdm_loss + vic_loss).backward()

    enc = _tiny_encoder()
    ema = EMAEncoder(enc)
    before = ema.target.cls_token.detach().clone()
    with torch.no_grad():
        enc.cls_token.add_(1.0)
    ema.update(enc, momentum=0.9)
    assert torch.allclose(ema.target.cls_token, before + 0.1, atol=1e-5)


@pytest.mark.parametrize("correction", [1, 0])
def test_vicreg_matches_hand_computation(correction):
    # Columns [0, 0, 2, 2] and [-3, -1, 1, 3]: centered sums of squares 4 and 20, cross product 8.
    x = torch.tensor([[0.0, -3.0], [0.0, -1.0], [2.0, 1.0], [2.0, 3.0]])
    var = [4 / (4 - correction), 20 / (4 - correction)]  # Official code: unbiased, divide by B - 1 = 3.
    std_loss = sum(3.0 - math.sqrt(v + 1e-4) for v in var) / 2
    cov_loss = 2 * (8 / 3) ** 2 / 2  # Both off-diagonal entries 8 / (B - 1), squared, summed, / D.
    reg = VICReg(std_weight=2.0, cov_weight=0.5, target_std=3.0, std_correction=correction)
    loss, stats = reg(x)
    assert stats["vicreg_std"].item() == pytest.approx(std_loss, rel=1e-5)
    assert stats["vicreg_cov"].item() == pytest.approx(cov_loss, rel=1e-5)
    assert loss.item() == pytest.approx(2.0 * std_loss + 0.5 * cov_loss, rel=1e-5)
    # A single sample has no unbiased variance: it falls back to dividing by B, like the covariance.
    assert torch.isfinite(reg(x[:1])[0])


@pytest.mark.parametrize(
    "make_reg",
    [
        lambda: SIGReg(num_proj=8),
        lambda: RDMReg(num_proj=8),
        VICReg,
        lambda: VISReg(num_proj=8),
        lambda: SVReg(num_proj=8),
    ],
)
@pytest.mark.parametrize("shape", [(8, 16), (8, 2, 16), (8, 2, 4, 16)])
def test_regularizers_stay_fp32_under_autocast(make_reg, shape):
    reg = make_reg()
    emb = torch.rand(shape, dtype=torch.bfloat16)

    def loss_for(x):
        torch.manual_seed(0)
        out = reg(x)
        return out[0] if isinstance(out, tuple) else out

    expected = loss_for(emb.float())
    with torch.autocast("cpu", dtype=torch.bfloat16):
        x = emb.clone().requires_grad_(True)
        loss = loss_for(x)
    # Comparing values too: an FP32 output alone would not rule out half-precision intermediates.
    assert loss.dtype == torch.float32
    assert torch.equal(loss, expected)
    loss.backward()
    assert torch.isfinite(x.grad).all()


def _visreg_algorithm1(z: torch.Tensor, proj: torch.Tensor) -> torch.Tensor:
    """Line-by-line transcription of VISReg's Algorithm 1 (arXiv:2606.02572) for z: (N, D)."""
    mean = z.mean(dim=0)
    loss_center = mean.pow(2).mean()
    z_cent = z - mean
    std = z_cent.pow(2).mean(dim=0).sqrt()
    loss_scale = (1 - std).pow(2).mean()
    z_norm = z_cent / std.detach()
    p_sorted = (z_norm @ proj).sort(dim=0).values
    n = z.size(0)
    target = torch.special.ndtri(torch.arange(1, n + 1, dtype=torch.float64) / (n + 1)).float()
    loss_shape = (p_sorted - target[:, None]).pow(2).mean()
    return loss_scale + loss_shape + loss_center


def test_visreg_matches_algorithm1_values_and_gradients():
    gen = torch.Generator().manual_seed(0)
    z = (1.5 * torch.randn(64, 12, generator=gen) + 0.3).requires_grad_(True)
    torch.manual_seed(3)
    ours, stats = VISReg(num_proj=96, eps=0.0)(z)
    (grad_ours,) = torch.autograd.grad(ours, z)
    torch.manual_seed(3)
    proj = torch.randn(12, 96)  # Same draw as VISReg: Gaussian columns normalized to unit length.
    proj = proj / proj.norm(dim=0, keepdim=True)
    reference = _visreg_algorithm1(z, proj)
    (grad_ref,) = torch.autograd.grad(reference, z)
    assert ours.item() == pytest.approx(reference.item(), rel=1e-5)
    # The stop-gradient on sigma in (2) must match too, so compare the gradients, not only the value.
    assert torch.allclose(grad_ours, grad_ref, rtol=1e-4, atol=1e-6)
    total = stats["visreg_scale"] + stats["visreg_shape"] + stats["visreg_center"]
    assert total.item() == pytest.approx(ours.item(), rel=1e-6)


def test_visreg_matches_hand_computation():
    # One column [0, 0, 2, 2]: mean 1, biased std 1, so Z~ = [-1, -1, 1, 1]. With D = 1 every
    # direction is +-1 and the Gaussian quantiles are symmetric, so the slice count does not matter.
    x = torch.tensor([[0.0], [0.0], [2.0], [2.0]])
    q = [statistics.NormalDist().inv_cdf(i / 5) for i in range(1, 5)]
    shape = sum((v - qi) ** 2 for v, qi in zip([-1.0, -1.0, 1.0, 1.0], q, strict=True)) / 4
    reg = VISReg(num_proj=3, scale_weight=2.0, shape_weight=0.5, center_weight=3.0, eps=0.0)
    loss, stats = reg(x)
    assert stats["visreg_center"].item() == pytest.approx(1.0)
    assert stats["visreg_scale"].item() == pytest.approx(0.0, abs=1e-7)
    assert stats["visreg_shape"].item() == pytest.approx(shape, rel=1e-6)
    assert loss.item() == pytest.approx(0.5 * shape + 3.0, rel=1e-6)
    assert torch.allclose(VISReg.gaussian_quantiles(4), torch.tensor(q), atol=1e-6)


def test_visreg_collapse_is_closed_form_and_has_finite_gradients():
    # Identical rows: zero spread, so Z~ = 0, sigma = sqrt(eps), and L_shape is the mean squared quantile.
    eps = 1e-6
    row = torch.tensor([0.5, -1.0, 2.0])
    x = row.expand(16, 3).clone().requires_grad_(True)
    loss, stats = VISReg(num_proj=8, eps=eps)(x)
    assert stats["visreg_scale"].item() == pytest.approx((1 - math.sqrt(eps)) ** 2, rel=1e-6)
    assert stats["visreg_center"].item() == pytest.approx(row.square().mean().item(), rel=1e-6)
    assert stats["visreg_shape"].item() == pytest.approx(VISReg.gaussian_quantiles(16).square().mean().item())
    loss.backward()
    assert torch.isfinite(x.grad).all()


def test_visreg_shape_is_affine_invariant_and_lowest_for_gaussians():
    gen = torch.Generator().manual_seed(1)
    z = torch.randn(512, 16, generator=gen)
    reg = VISReg(num_proj=64, eps=0.0)

    def shape_of(x):
        torch.manual_seed(5)
        return reg(x)[1]["visreg_shape"].item()

    # Standardization in (2) removes per-dimension scale and shift before slicing.
    scale = torch.linspace(0.5, 4.0, 16)
    assert shape_of(scale * z - 2.0) == pytest.approx(shape_of(z), rel=1e-4)
    # Two clusters along every axis: random slices see a bimodal marginal, far from N(0, 1).
    bimodal = z + 4.0 * torch.randint(0, 2, (512, 1), generator=gen)
    assert shape_of(z) < 0.01
    assert shape_of(bimodal) > 10 * shape_of(z)


def test_visreg_regularizes_each_time_step_and_token_across_the_batch():
    # With D = 1 the result does not depend on the random directions, so groups compare exactly.
    gen = torch.Generator().manual_seed(2)
    x = torch.randn(32, 2, 3, 1, generator=gen) * torch.tensor([1.0, 3.0, 0.2]).view(1, 1, 3, 1)
    reg = VISReg(num_proj=4)
    per_group = [reg(x[:, t, n])[0] for t in range(2) for n in range(3)]
    assert reg(x)[0].item() == pytest.approx(torch.stack(per_group).mean().item(), rel=1e-6)
    assert reg(x[:, :, 0])[0].item() == pytest.approx((per_group[0] + per_group[3]).item() / 2, rel=1e-6)
    # A background that is the same in every image but differs across tokens is fully collapsed.
    static = x[:1].expand(32, 2, 3, 1)
    assert reg(static)[1]["visreg_scale"].item() > 0.99
    with pytest.raises(ValueError, match="2D, 3D, or 4D"):
        reg(torch.zeros(4))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_ema_matches_per_parameter_updates(dtype):
    online = nn.ModuleList([nn.Linear(4, 3), nn.Linear(3, 2, dtype=dtype)])
    ema = EMAEncoder(online)
    expected = [p.clone() for p in ema.target.parameters()]
    for momentum in (0.0, 0.996, 0.9, 1.0):
        with torch.no_grad():
            for ref, param in zip(expected, online.parameters(), strict=True):
                param.add_(torch.randn_like(param))
                ref.mul_(momentum).add_(param, alpha=1.0 - momentum)
        ema.update(online, momentum)
        for actual, ref in zip(ema.target.parameters(), expected, strict=True):
            assert torch.equal(actual, ref)


@pytest.mark.parametrize("affine", [True, False])
def test_ema_syncs_buffers_and_stays_in_eval_mode(affine):
    online = nn.Sequential(nn.BatchNorm1d(4, affine=affine), nn.Dropout(0.5))
    ema = EMAEncoder(online).train()
    assert not any(m.training for m in ema.target.modules())
    online(torch.randn(16, 4) + 3.0)
    ema.update(online, momentum=0.9)
    assert all(torch.equal(a, b) for a, b in zip(ema.target.buffers(), online.buffers(), strict=True))


DDP_CHECK = """
import copy
import sys
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from cleanjepa import SIGReg, all_gather_with_grad, cleanup_distributed, init_distributed

# File-based rendezvous avoids torchrun and TCP ports, which are unreliable on some machines.
dist.init_process_group("gloo", init_method=sys.argv[1], rank=int(sys.argv[2]), world_size=2)
rank, world_size, _ = init_distributed()
torch.manual_seed(0)
model, x = torch.nn.Linear(8, 8), torch.randn(32, 8)
full, reg = copy.deepcopy(model), SIGReg(num_proj=16)
# Give each rank its own projections: DDP must match the full-batch loss averaged over all of them.
for r in range(world_size):
    torch.manual_seed(r)
    (reg(full(x)) / world_size).backward()
ddp = DistributedDataParallel(model)
torch.manual_seed(rank)
reg(all_gather_with_grad(ddp(x.chunk(world_size)[rank]))).backward()
assert torch.allclose(model.weight.grad, full.weight.grad, rtol=1e-4, atol=1e-6)
# Also verify transposed (B, V, D) multi-view tensors (as in pretrain_image.py).
torch.manual_seed(1)
model_mv = torch.nn.Linear(8, 8)
full_mv = copy.deepcopy(model_mv)
x_mv = torch.randn(3, 16, 8)  # (V, B_total, D)
for r in range(world_size):
    torch.manual_seed(10 + r)
    z_full = full_mv(x_mv).transpose(0, 1)  # (B_total, V, D), non-contiguous
    (reg(z_full) / world_size).backward()
ddp_mv = DistributedDataParallel(model_mv)
torch.manual_seed(10 + rank)
z_local = ddp_mv(x_mv.chunk(world_size, dim=1)[rank]).transpose(0, 1)  # (B_local, V, D)
assert not z_local.is_contiguous()
reg(all_gather_with_grad(z_local)).backward()
assert torch.allclose(model_mv.weight.grad, full_mv.weight.grad, rtol=1e-4, atol=1e-6)
cleanup_distributed()
"""


def test_all_gather_with_grad_uses_contiguous_buffers_for_transposed_tensor(
    monkeypatch: pytest.MonkeyPatch,
):
    import torch.distributed as dist

    # Matches `z.reshape(V, B, D).transpose(0, 1)` in recipes/pretrain_image.py: non-contiguous
    # dense tensor whose transposed strides `torch.empty_like(x)` preserves unless x is contiguous.
    V, B, D = 3, 2, 4
    rank0 = torch.arange(V * B * D, dtype=torch.float32).reshape(V, B, D).transpose(0, 1)
    rank1 = (torch.arange(V * B * D, dtype=torch.float32).reshape(V, B, D) + 100.0).transpose(0, 1)
    assert not rank0.is_contiguous()
    assert not torch.empty_like(rank0).is_contiguous()

    z_local = rank0.clone().detach().requires_grad_(True)
    assert not z_local.is_contiguous()
    peer_flat = rank1.contiguous().reshape(-1)
    observed_buf_contiguous: list[bool] = []
    observed_stride_match: list[bool] = []

    def _fake_all_gather(tensor_list, tensor):
        assert tensor.is_contiguous()
        local_flat = tensor.reshape(-1)
        for buf, src_flat in zip(tensor_list, (local_flat, peer_flat), strict=True):
            observed_buf_contiguous.append(buf.is_contiguous())
            observed_stride_match.append(buf.stride() == tensor.stride())
            # Raw flat storage copy mirroring NCCL `newLikeFlat` + `ncclAllGather`.
            buf.as_strided((buf.numel(),), (1,)).copy_(src_flat)

    def _fake_all_reduce(tensor):
        assert tensor.is_contiguous()
        tensor.mul_(2.0)

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "all_gather", _fake_all_gather)
    monkeypatch.setattr(dist, "all_reduce", _fake_all_reduce)

    gathered = all_gather_with_grad(z_local)
    expected = torch.cat([rank0, rank1], dim=0)
    assert observed_buf_contiguous == [True, True]
    assert observed_stride_match == [True, True]
    assert torch.equal(gathered, expected)

    weights = torch.arange(gathered.numel(), dtype=torch.float32).reshape_as(gathered)
    (gathered * weights).sum().backward()
    assert z_local.grad is not None
    assert torch.equal(z_local.grad, 2.0 * weights[:B])


@pytest.mark.skipif(sys.platform == "win32", reason="gloo file rendezvous is POSIX-only")
def test_ddp_sigreg_gradient_matches_full_batch(tmp_path):
    script, rendezvous = tmp_path / "ddp_check.py", (tmp_path / "rendezvous").as_uri()
    script.write_text(DDP_CHECK)
    root = str(Path(__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": root, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "WORLD_SIZE": "2"}
    procs = [
        subprocess.Popen(
            [sys.executable, str(script), rendezvous, str(rank)],
            env={**env, "RANK": str(rank)}, stderr=subprocess.PIPE, text=True,
        )
        for rank in range(2)
    ]  # fmt: skip
    try:
        errors = [proc.communicate(timeout=120)[1] for proc in procs]
    finally:
        for proc in procs:
            proc.kill()
    assert all(proc.returncode == 0 for proc in procs), "\n".join(e[-2000:] for e in errors)


def test_default_sigreg_matches_closed_form():
    torch.manual_seed(0)
    noise = torch.randn(1024)
    for scale in (0.0, 0.5, 2.0, 5.0):
        x = scale * noise
        assert SIGReg(num_proj=1)(x[:, None]).item() == pytest.approx(_exact_epps_pulley(x), rel=0.03)
    # The 7-node Hermite rule scored this strongly non-Gaussian mixture as if it were N(0, 1).
    mixture = noise + 15.23 * torch.randint(-1, 2, (1024,))
    assert SIGReg(num_proj=1)(mixture[:, None]).item() == pytest.approx(_exact_epps_pulley(mixture), rel=0.15)


def test_rdmreg_target_and_loss():
    torch.manual_seed(0)
    device = torch.device("cpu")
    # Rectified Laplace and Gaussian: half the samples are 0 and E[x^2] is half the unit variance.
    for p in (1.0, 2.0):
        target = RDMReg(p=p).sample_target((200_000,), device)
        assert (target == 0).float().mean().item() == pytest.approx(0.5, abs=0.01)
        assert target.square().mean().item() == pytest.approx(0.5, abs=0.02)
    assert RDMReg().sigma == pytest.approx(math.sqrt(0.5))
    assert RDMReg(p=2.0).sigma == pytest.approx(1.0)

    # Tokens drawn from the target score far better than collapsed ones, with or without a patch axis.
    reg = RDMReg(num_proj=64)
    for shape in ((256, 32), (256, 2, 32), (256, 2, 4, 32)):
        matched, collapsed = reg.sample_target(shape, device), torch.zeros(shape)
        assert reg(matched)[0].item() < 0.1 * reg(collapsed)[0].item()
    # A static background that differs between patches but not between images must still score badly.
    static = reg.sample_target((1, 1, 64, 32), device).expand(256, 1, 64, 32)
    assert reg(static)[0].item() > 5 * reg(reg.sample_target((256, 1, 64, 32), device))[0].item()


def test_ema_momentum_is_linear():
    values = [EMAEncoder.linear_momentum(step, 10, base=0.998) for step in (0, 5, 10)]
    assert values == pytest.approx([0.998, 0.999, 1.0])


EMA_BASE, EMA_FINAL, EMA_TOTAL = 0.996, 1.0, 100


def test_cosine_momentum_endpoints_and_clamping():
    assert EMAEncoder.cosine_momentum(0, EMA_TOTAL) == EMA_BASE
    assert EMAEncoder.cosine_momentum(EMA_TOTAL, EMA_TOTAL) == EMA_FINAL
    assert EMAEncoder.cosine_momentum(EMA_TOTAL // 2, EMA_TOTAL) == pytest.approx((EMA_BASE + EMA_FINAL) / 2)
    # Progress is clamped to [0, 1] exactly as in linear_momentum.
    assert EMAEncoder.cosine_momentum(-5, EMA_TOTAL) == EMA_BASE
    assert EMAEncoder.cosine_momentum(EMA_TOTAL + 5, EMA_TOTAL) == EMA_FINAL
    assert EMAEncoder.cosine_momentum(3, 0) == EMA_FINAL  # max(total_steps, 1) clamps progress to 1


def test_cosine_momentum_shape():
    values = [EMAEncoder.cosine_momentum(s, EMA_TOTAL) for s in range(EMA_TOTAL + 1)]
    assert all(a <= b for a, b in zip(values[:-1], values[1:], strict=True))  # monotonically non-decreasing
    assert all(EMA_BASE <= v <= EMA_FINAL for v in values)
    # At intermediate steps the cosine matches the BYOL closed form and sits below the linear ramp.
    for step in (EMA_TOTAL // 4, EMA_TOTAL // 3):
        progress = step / EMA_TOTAL
        byol = EMA_FINAL + 0.5 * (EMA_BASE - EMA_FINAL) * (1.0 + math.cos(math.pi * progress))
        assert EMAEncoder.cosine_momentum(step, EMA_TOTAL) == pytest.approx(byol)
        assert EMAEncoder.cosine_momentum(step, EMA_TOTAL) < EMAEncoder.linear_momentum(step, EMA_TOTAL)
    # Both schedules agree at the start, midpoint, and end.
    for step in (0, EMA_TOTAL // 2, EMA_TOTAL):
        assert EMAEncoder.cosine_momentum(step, EMA_TOTAL) == pytest.approx(EMAEncoder.linear_momentum(step, EMA_TOTAL))


def test_momentum_schedule_dispatch():
    step = EMA_TOTAL // 4
    assert EMAEncoder.momentum_schedule("constant", step, EMA_TOTAL) == EMA_BASE
    assert EMAEncoder.momentum_schedule("linear", step, EMA_TOTAL) == EMAEncoder.linear_momentum(step, EMA_TOTAL)
    assert EMAEncoder.momentum_schedule("cosine", step, EMA_TOTAL) == EMAEncoder.cosine_momentum(step, EMA_TOTAL)
    with pytest.raises(ValueError):
        EMAEncoder.momentum_schedule("sine", step, EMA_TOTAL)


def test_update_with_cosine_schedule_matches_closed_form():
    """`update` with schedule-derived momenta reproduces m * target + (1 - m) * online exactly."""
    torch.manual_seed(0)
    online = nn.Linear(4, 4)
    ema = EMAEncoder(online)
    target_weight = next(ema.target.parameters())
    online_weight = next(online.parameters())
    for step in range(5):
        with torch.no_grad():
            for p in online.parameters():
                p.add_(torch.randn_like(p) * 0.1)
        momentum = EMAEncoder.momentum_schedule("cosine", step, 10)
        expected = momentum * target_weight + (1.0 - momentum) * online_weight
        ema.update(online, momentum)
        assert torch.allclose(next(ema.target.parameters()), expected, atol=1e-6)



class _OfficialLeWMSIGReg(torch.nn.Module):
    """SIGReg transcribed from the official LeWM code (github.com/lucas-maes/le-wm, module.py at
    commit 8edfeb3; MIT License, Copyright (c) 2026 Lucas Maes)."""

    def __init__(self, knots=17, num_proj=1024):
        super().__init__()
        self.num_proj = num_proj
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def forward(self, proj):
        A = torch.randn(proj.size(-1), self.num_proj, device=proj.device)
        A = A.div_(A.norm(p=2, dim=0))
        x_t = (proj @ A).unsqueeze(-1) * self.t
        err = (x_t.cos().mean(-3) - self.phi).square() + x_t.sin().mean(-3).square()
        statistic = (err @ self.weights) * proj.size(-2)
        return statistic.mean()


def test_lewm_loss_matches_official():
    # Official lejepa_forward (train.py) with history_size = 3 and num_preds = 1: the predictor
    # sees the first 3 frames, targets are frames 1..3, and SIGReg runs per time step over (T, B, D).
    gen = torch.Generator().manual_seed(0)
    emb = torch.randn(16, 4, 32, generator=gen) * 1.7 + 0.3  # (B, T, D)
    pred = torch.randn(16, 3, 32, generator=gen)  # (B, history_size, D)
    torch.manual_seed(0)
    official = (pred - emb[:, 1:]).pow(2).mean() + 0.09 * _OfficialLeWMSIGReg()(emb.transpose(0, 1))
    torch.manual_seed(0)
    ours = (pred - emb[:, 1:]).pow(2).mean() + 0.09 * SIGReg()(emb)  # As in recipes/train_wm.py.
    assert torch.allclose(ours, official, rtol=1e-6, atol=0)


def _official_sliced_wasserstein(features, projection_vectors, target_samples):
    """Core of `sliced_wasserstein_distance_for_one_view` from the official Rectified LpJEPA code
    (github.com/YilunKuang/rectified-lp-jepa, solo/losses/rectified_lpjepa.py at commit 5ae61ab;
    MIT License, Copyright 2021 solo-learn development team), with the target draw passed in."""
    projected_features = torch.matmul(features, projection_vectors.T)
    projected_targets = torch.matmul(target_samples, projection_vectors.T)
    sorted_features, _ = torch.sort(projected_features, dim=0)
    sorted_targets, _ = torch.sort(projected_targets, dim=0)
    return torch.mean(torch.mean((sorted_features - sorted_targets) ** 2, dim=0))


@pytest.mark.parametrize("p,mu", [(1.0, 0.0), (1.0, -0.5), (2.0, 0.3)])
def test_rdmreg_matches_official_sliced_wasserstein(p, mu):
    # Official `determine_sigma_for_lp_dist`: unit variance of GN_p before rectification.
    official_sigma = math.gamma(1 / p) ** 0.5 / (p ** (1 / p) * math.gamma(3 / p) ** 0.5)
    reg = RDMReg(p=p, mu=mu, num_proj=256)
    assert reg.sigma == pytest.approx(official_sigma, rel=1e-12)

    gen = torch.Generator().manual_seed(1)
    z = torch.relu(torch.randn(64, 24, generator=gen))
    target = torch.relu(mu + reg.sigma * torch.randn(64, 24, generator=gen))
    reg.sample_target = lambda shape, device: target.reshape(shape)  # Share the target draw.
    torch.manual_seed(2)
    ours = reg(z)[0]
    torch.manual_seed(2)
    proj = torch.randn(24, 256)  # Same draw as RDMReg; the official code holds these as rows.
    proj = proj / proj.norm(dim=0, keepdim=True)
    assert ours.item() == pytest.approx(_official_sliced_wasserstein(z, proj.T, target).item(), rel=1e-5)


def test_rdmreg_target_matches_official_sampler():
    # The official code samples p = 1 with torch's Laplace(mu, sigma) and p = 2 with mu + sigma * N(0, 1).
    torch.manual_seed(0)
    qs = torch.tensor([0.5, 0.6, 0.75, 0.9, 0.99])
    for p, mu in ((1.0, 0.0), (1.0, -0.5), (2.0, 0.0)):
        reg = RDMReg(p=p, mu=mu)
        if p == 1.0:
            official = torch.distributions.Laplace(mu, reg.sigma).sample((400_000,))
        else:
            official = mu + reg.sigma * torch.randn(400_000)
        ours = reg.sample_target((400_000,), torch.device("cpu"))
        assert torch.allclose(ours.quantile(qs), torch.relu(official).quantile(qs), atol=0.02)


# --- SADL -------------------------------------------------------------------------------------
# The official SADL code (github.com/zju3dv/SADL, src/model/collapse_study/regularizers.py at commit
# 45dc31a; MIT License, Copyright (c) 2026 the SADL authors), transcribed for the mode its world-model
# training uses (`CanonicalCapacityMatching(mode="reference_excitation_free_energy", demand_alpha=0.5,
# ridge=1e-3, snr=9.0)`), with the environment-variable fast paths and diagnostics removed.


def _official_canonical_capacity_fraction(h_cls, projected_latents, *, ridge, snr, eps):
    z_batch_first = projected_latents.transpose(0, 1)
    h = h_cls.reshape(-1, h_cls.size(-1)).float()
    z = z_batch_first.reshape(-1, z_batch_first.size(-1)).float()
    h = h - h.mean(dim=0, keepdim=True)
    z = z - z.mean(dim=0, keepdim=True)
    denominator = float(h.size(0))
    covariance_h = h.T @ h / denominator
    covariance_z = z.T @ z / denominator
    covariance_hz = h.T @ z / denominator
    scale_h = covariance_h.diagonal().mean().clamp_min(eps)
    scale_z = covariance_z.diagonal().mean().clamp_min(eps)
    eye_h = torch.eye(h.size(1), device=h.device, dtype=h.dtype)
    eye_z = torch.eye(z.size(1), device=z.device, dtype=z.dtype)
    chol_h = torch.linalg.cholesky(covariance_h + ridge * scale_h * eye_h)
    chol_z = torch.linalg.cholesky(covariance_z + ridge * scale_z * eye_z)
    left_whitened = torch.linalg.solve_triangular(chol_h, covariance_hz, upper=False)
    canonical = torch.linalg.solve_triangular(chol_z, left_whitened.T, upper=False).T
    if canonical.size(0) <= canonical.size(1):
        gram = canonical @ canonical.T
    else:
        gram = canonical.T @ canonical
    rank = gram.size(0)
    identity = torch.eye(rank, device=gram.device, dtype=gram.dtype)
    sign, logdet = torch.linalg.slogdet(identity + snr * gram)
    maximum = rank * math.log1p(snr)
    return (logdet / maximum).clamp(0.0, 1.0)


def _official_relative_excitation_capacity_fraction(values, *, snr, eps):
    flat = values.reshape(-1, values.size(-1)).float()
    centered = flat - flat.mean(dim=0, keepdim=True)
    covariance = centered.T @ centered / float(flat.size(0))
    total_energy = flat.square().mean().clamp_min(eps)
    relative_covariance = covariance / total_energy
    identity = torch.eye(relative_covariance.size(0), dtype=relative_covariance.dtype)
    sign, logdet = torch.linalg.slogdet(identity + snr * relative_covariance)
    maximum = relative_covariance.size(0) * math.log1p(snr)
    return (logdet / maximum).clamp(0.0, 1.0)


def _official_sadl_bridge(output_regularizer, h_cls, projected_latents, output_loss):
    """The bridge term of `CanonicalCapacityMatching.forward` (bridge_weight = 1).

    h_cls: (B, T, Dh); projected_latents: (T, B, D), as the official trainer passes them."""
    ridge, snr, eps, demand_alpha = 1e-3, 9.0, 1e-6, 0.5
    capacity = _official_canonical_capacity_fraction(
        h_cls.float(), projected_latents.detach().float(), ridge=ridge, snr=snr, eps=eps
    )
    with torch.no_grad():  # `_collapse_reference`
        output_energy_scale = output_regularizer(torch.zeros(projected_latents.shape)).float().reshape(())
    input_capacity = _official_relative_excitation_capacity_fraction(h_cls.float(), snr=snr, eps=eps)
    with torch.no_grad():
        output_excitation_capacity = _official_relative_excitation_capacity_fraction(
            projected_latents.detach(), snr=snr, eps=eps
        )
    mincut_capacity = torch.minimum(input_capacity, capacity)
    output_free_energy = (output_loss.float() / output_energy_scale).detach()
    external_demand = (1.0 - output_free_energy).clamp(0.0, 1.0)
    attainable_demand = output_excitation_capacity
    target_health = external_demand.pow(1.0 - demand_alpha) * attainable_demand.pow(demand_alpha)
    path_demand_free_energy = -torch.log(target_health + eps)
    capacity_gap = torch.relu(-torch.log(mincut_capacity + eps) - path_demand_free_energy)
    return capacity_gap.square()


def _sadl_inputs(h_scale, seed=0):
    """Encoder features h (B, T, Dh) built from a rank-2 signal plus `h_scale` noise and a large shared
    mean, and well-spread embeddings z (B, T, D) that depend on the same signal."""
    g = torch.Generator().manual_seed(seed)
    signal = torch.randn(32, 3, 2, generator=g)
    h = signal @ torch.randn(2, 24, generator=g) + 5.0 + h_scale * torch.randn(32, 3, 24, generator=g)
    z = torch.randn(32, 3, 16, generator=g) + signal @ torch.randn(2, 16, generator=g)
    return h, z


@pytest.mark.parametrize("h_scale", [0.01, 1.0])
def test_sadl_bridge_and_gradient_match_official(h_scale):
    from cleanjepa import SADL

    h, z = _sadl_inputs(h_scale)
    output_loss = SIGReg()(z)
    h_ours = h.clone().requires_grad_(True)
    ours, stats = SADL(SIGReg())(h_ours, z, output_loss)
    h_off = h.clone().requires_grad_(True)
    official = _official_sadl_bridge(_OfficialLeWMSIGReg(), h_off, z.transpose(0, 1), output_loss)
    assert ours.item() > 0  # Collapsed (0.01) and partly collapsed (1.0) encoders both open the bridge.
    assert ours.item() == pytest.approx(official.item(), rel=1e-5)
    ours.backward()
    official.backward()
    assert torch.allclose(h_ours.grad, h_off.grad, rtol=1e-4, atol=1e-9)
    supply = torch.minimum(stats["sadl_source"], stats["sadl_channel"])
    assert supply.item() < stats["sadl_demand"].item()


def test_sadl_bridge_is_exactly_zero_at_output_collapse_and_never_touches_z():
    from cleanjepa import SADL

    h, z = _sadl_inputs(0.01)
    sadl = SADL(SIGReg())
    # At complete output collapse D(z) = D(0), so there is no demand and the bridge is exactly zero.
    zeros = torch.zeros_like(z)
    loss, _ = sadl(h, zeros, SIGReg()(zeros))
    assert loss.item() == 0.0
    assert _official_sadl_bridge(_OfficialLeWMSIGReg(), h, zeros.transpose(0, 1), SIGReg()(zeros)).item() == 0.0
    # Only h gets gradients, even when z requires grad.
    z = z.clone().requires_grad_(True)
    h = h.clone().requires_grad_(True)
    loss, _ = sadl(h, z, SIGReg()(z))
    loss.backward()
    assert z.grad is None and h.grad.abs().sum() > 0


def test_sadl_collapse_energy_is_closed_form_and_keeps_the_rng_stream():
    from cleanjepa import SADL

    # Zeros project to zero on every direction, so D(0) = B * sum_k w_k (1 - phi_k)^2 for any draw.
    reg = SIGReg()
    expected = 32 * ((1 - reg.phi).square() @ reg.weights)
    torch.manual_seed(0)
    before = torch.rand(1)
    torch.manual_seed(0)
    d0 = SADL(reg).collapse_energy(torch.empty(32, 3, 16))
    assert torch.equal(torch.rand(1), before)
    assert d0.item() == pytest.approx(expected.item(), rel=1e-6)


def _svreg_eq1(z: torch.Tensor, proj: torch.Tensor, eps: float) -> torch.Tensor:
    """SVReg Eq. 1 (arXiv:2611.35007) for z: (N, D) and unit columns proj: (D, K), unbiased std."""
    std = ((z @ proj).var(dim=0) + eps).sqrt()  # std(z . u) for each direction u
    return torch.clamp(1 - std, min=0).pow(2).mean()  # E_u max(0, 1 - std)^2


def test_svreg_matches_eq1_values_and_gradients():
    gen = torch.Generator().manual_seed(0)
    z = (0.7 * torch.randn(64, 12, generator=gen) * torch.linspace(0.2, 1.5, 12) + 0.3).requires_grad_(True)
    torch.manual_seed(3)
    ours, stats = SVReg(num_proj=96)(z)
    (grad_ours,) = torch.autograd.grad(ours, z)
    torch.manual_seed(3)
    proj = torch.randn(12, 96)  # Same draw as SVReg: Gaussian columns normalized to unit length.
    proj = proj / proj.norm(dim=0, keepdim=True)
    reference = _svreg_eq1(z, proj, eps=1e-4)
    (grad_ref,) = torch.autograd.grad(reference, z)
    assert 0 < ours.item() == pytest.approx(reference.item(), rel=1e-5)
    assert torch.allclose(grad_ours, grad_ref, rtol=1e-4, atol=1e-7)
    assert stats["svreg_floor"].item() == pytest.approx(ours.item())


@pytest.mark.parametrize(("correction", "std"), [(1, math.sqrt(1 / 3)), (0, 0.5)])
def test_svreg_matches_hand_computation(correction, std):
    # One column [0, 0, 1, 1]: centered values +-0.5, sum of squares 1. With D = 1 every direction
    # is +-1, so the slice count does not matter.
    x = torch.tensor([[0.0], [0.0], [1.0], [1.0]])
    loss, stats = SVReg(num_proj=3, eps=0.0, correction=correction)(x)
    assert loss.item() == pytest.approx((1 - std) ** 2, rel=1e-6)
    assert stats["svreg_proj_std"].item() == pytest.approx(std, rel=1e-6)
    # Above the floor the hinge is inactive; target_std moves the floor.
    assert SVReg(num_proj=3, eps=0.0)(3 * x)[0].item() == 0.0
    floor_2 = SVReg(num_proj=3, eps=0.0, target_std=2.0, correction=correction)
    assert floor_2(x)[0].item() == pytest.approx((2 - std) ** 2)


def test_svreg_isotropic_batch_has_the_same_std_on_every_direction():
    # Rows +-a e_1, +-a e_2 have covariance (2 a^2 / 3) I, so std(z . u) = 0.5 for every unit u.
    a = math.sqrt(0.375)
    gen = torch.Generator().manual_seed(4)  # Any rotation of these rows gives the same answer.
    rotation = torch.linalg.qr(torch.randn(2, 2, generator=gen))[0]
    x = torch.tensor([[a, 0.0], [-a, 0.0], [0.0, a], [0.0, -a]]) @ rotation
    loss, stats = SVReg(num_proj=7, eps=0.0)(x)
    assert loss.item() == pytest.approx(0.25, rel=1e-5)
    assert stats["svreg_proj_std"].item() == pytest.approx(0.5, rel=1e-5)


def test_svreg_samples_directions_uniformly_on_the_sphere():
    # Diagonal covariance (0.3^2, 1.6^2) in D = 2: u = (cos t, sin t) with t ~ U[0, 2 pi), so the
    # loss is the circle average of max(0, 1 - sqrt(0.09 cos^2 t + 2.56 sin^2 t))^2.
    s = torch.tensor([0.3, 1.6], dtype=torch.float64)
    t = (torch.arange(100_000, dtype=torch.float64) + 0.5) * (2 * math.pi / 100_000)
    std = (s[0] ** 2 * t.cos() ** 2 + s[1] ** 2 * t.sin() ** 2).sqrt()
    expected = torch.clamp(1 - std, min=0).pow(2).mean().item()
    # Rows +-sqrt(2) s_j e_j have exactly this covariance under the unbiased estimator.
    a = (1.5 * s.square()).sqrt().float()
    x = torch.tensor([[a[0], 0.0], [-a[0], 0.0], [0.0, a[1]], [0.0, -a[1]]])
    torch.manual_seed(0)
    loss, _ = SVReg(num_proj=200_000, eps=0.0)(x)
    assert loss.item() == pytest.approx(expected, rel=1e-2)
    # The coordinate axes alone would give ((1 - 0.3)^2 + 0) / 2, a different value.
    assert abs(expected - 0.245) > 0.05


def test_svreg_collapse_is_closed_form_and_has_finite_gradients():
    # Identical rows: zero spread on every direction, so std = sqrt(eps).
    eps = 1e-4
    x = torch.tensor([0.5, -1.0, 2.0]).expand(16, 3).clone().requires_grad_(True)
    loss, stats = SVReg(num_proj=8, eps=eps)(x)
    assert loss.item() == pytest.approx((1 - math.sqrt(eps)) ** 2, rel=1e-6)
    loss.backward()
    assert torch.isfinite(x.grad).all()
    assert torch.isfinite(SVReg(num_proj=8)(x[:1])[0])  # One sample falls back to dividing by B.


def test_svreg_regularizes_each_time_step_and_token_across_the_batch():
    # With D = 1 the result does not depend on the random directions, so groups compare exactly.
    gen = torch.Generator().manual_seed(2)
    x = torch.randn(32, 2, 3, 1, generator=gen) * torch.tensor([0.5, 3.0, 0.2]).view(1, 1, 3, 1)
    reg = SVReg(num_proj=4)
    per_group = [reg(x[:, t, n])[0] for t in range(2) for n in range(3)]
    assert reg(x)[0].item() == pytest.approx(torch.stack(per_group).mean().item(), rel=1e-6)
    # A background that is the same in every image but differs across tokens is fully collapsed.
    static = x[:1].expand(32, 2, 3, 1)
    assert reg(static)[0].item() > 0.97
    # pool_time takes std over B * T: a latent that only moves over time is not collapsed there.
    moving = torch.tensor([-2.0, 2.0]).view(1, 2, 1).expand(32, 2, 1)
    assert reg(moving)[0].item() > 0.97
    assert SVReg(num_proj=4, pool_time=True)(moving)[0].item() == 0.0
    pooled = SVReg(num_proj=4, pool_time=True)
    per_token = torch.stack([reg(x.flatten(0, 1)[:, n])[0] for n in range(3)])
    assert pooled(x)[0].item() == pytest.approx(per_token.mean().item(), rel=1e-6)
    with pytest.raises(ValueError, match="2D, 3D, or 4D"):
        reg(torch.zeros(4))
    with pytest.raises(ValueError, match="correction"):
        SVReg(correction=2)


@pytest.mark.parametrize("inner", ["vicreg", "visreg", "svreg", "rdmreg"])
def test_sadl_accepts_inner_regularizers_that_return_stats(inner):
    # The registry lets SADL wrap any output regularizer; these return (loss, stats).
    from cleanjepa.regularizers.registry import build_objective

    torch.manual_seed(0)
    sadl = build_objective({"objective": "sadl", "output_regularizer": {"objective": inner}})
    h, z = torch.randn(16, 2, 24), torch.randn(16, 2, 8)
    inner_loss, _ = sadl.output_regularizer(z)
    d0 = sadl.collapse_energy(z)
    assert d0.ndim == 0 and torch.isfinite(d0) and d0 > 0
    loss, _ = sadl(h, z, inner_loss)
    assert torch.isfinite(loss)


def test_capacities_are_scale_and_rotation_invariant():
    from cleanjepa.regularizers.sadl import canonical_capacity, excitation_capacity

    g = torch.Generator().manual_seed(0)
    h, z = torch.randn(256, 8, generator=g), torch.randn(256, 6, generator=g)
    q = torch.linalg.qr(torch.randn(8, 8, generator=g))[0]
    assert canonical_capacity(3.0 * h @ q, z).item() == pytest.approx(canonical_capacity(h, z).item(), rel=1e-4)
    assert excitation_capacity(3.0 * h @ q).item() == pytest.approx(excitation_capacity(h).item(), rel=1e-4)
    # A constant feature has no centered energy and no capacity; an isotropic one is near the maximum.
    assert excitation_capacity(torch.ones(256, 8)).item() == 0.0
    assert excitation_capacity(torch.randn(4096, 8, generator=g)).item() > 0.98


# DSReg rotation head (cleanjepa.DSReg). In the linear world h = Q z, x = A z with unit Gaussian z
# the whitening is close to the identity, so the head's coordinates whiten(h) @ R^T are z mixed by
# T = Q^T W R^T, which DSReg drives to a signed permutation when A's footprints are distinct.

_FOOTPRINTS = torch.tensor([
    [1.0, 0.0, 0.0], [0.7, 0.0, 0.0], [-0.5, 1.2, 0.0],
    [0.0, 0.8, 0.6], [0.0, 0.0, -1.1], [0.0, 0.0, 0.9],
])  # fmt: skip


def _dsreg_batches(steps, n=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    Q = torch.linalg.qr(torch.randn(3, 3, generator=g))[0]
    for _ in range(steps):
        z = torch.randn(n, 3, generator=g)
        yield z, z @ Q.T, z @ _FOOTPRINTS.T, Q


def test_dsreg_head_learns_a_signed_permutation_without_touching_the_encoder():
    head = DSReg(3, k=16, anchors=0)
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    batches = list(_dsreg_batches(400))
    Q = batches[0][3]
    for _, h, x, _ in batches:
        emb = h.clone().requires_grad_(True)  # Stands in for the encoder's output.
        loss, stats = head(emb, x)
        opt.zero_grad()
        loss.backward()
        assert emb.grad is None  # Detached: the encoder receives no DSReg gradient.
        opt.step()
    assert stats["dsreg_criterion"] < stats["dsreg_identity"]
    with torch.no_grad():
        T = (Q.T @ head.whitening() @ head.rotation().T).abs()
    assert torch.equal(T.argmax(0).sort().values, torch.arange(3))
    assert (T.max(dim=1).values > 0.97).all() and (T.sum(dim=1) - T.max(dim=1).values < 0.15).all()


def test_dsreg_running_whitening():
    head = DSReg(2, momentum=0.75)
    a, b = torch.randn(50, 2) * torch.tensor([2.0, 0.5]) + 3.0, torch.randn(50, 2)
    head.update_whitening(a)  # The first batch sets the statistics.
    assert torch.allclose(head.mean, a.mean(0)) and torch.allclose(head.cov, torch.cov(a.T), atol=1e-5)
    head.update_whitening(b)
    assert torch.allclose(head.mean, 0.75 * a.mean(0) + 0.25 * b.mean(0), atol=1e-6)
    assert torch.allclose(head.cov, 0.75 * torch.cov(a.T) + 0.25 * torch.cov(b.T), atol=1e-5)
    W = head.whitening()
    assert torch.allclose(W @ head.cov @ W, torch.eye(2), atol=1e-4) and torch.allclose(W, W.T, atol=1e-6)
    # Eval mode leaves the statistics alone.
    head.eval()
    head(torch.randn(20, 2), torch.randn(20, 3))
    assert int(head.num_updates) == 2


def test_dsreg_refit_starts_from_the_trained_rotation():
    z, h, x, _ = next(_dsreg_batches(1, n=400, seed=1))
    head = DSReg(3, k=16)
    head.update_whitening(h)
    # A trained rotation that is already the optimum is kept (the refit's first start).
    from cleanjepa import fit_rotation, latent_mcc, local_jacobians

    jac = local_jacobians(head.whiten(h), x, k=16)
    best, _ = fit_rotation(jac, steps=600, restarts=4, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        head.start.copy_(best)
    info = head.refit(h, x, steps=1, lr=1e-12, restarts=1)
    assert info["criterion_after"] == info["criterion_before"]
    assert torch.allclose(head.rotation(), best, atol=1e-6) and torch.equal(head.raw, torch.zeros(3, 3))
    # From the identity, the refit reaches the signed permutation.
    with torch.no_grad():
        head.start.copy_(torch.eye(3))
    info = head.refit(h, x, steps=600, restarts=4, generator=torch.Generator().manual_seed(0))
    assert info["criterion_after"] < info["criterion_before"]
    with torch.no_grad():
        coords = head.whiten(h) @ head.rotation().T
    assert latent_mcc(z, coords) > 0.99 and latent_mcc(z, head.whiten(h)) < 0.95
    # From a trained rotation that is not the identity (nonzero A and R_0), the refit composes its
    # result with that rotation and still recovers the latents.
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        head.start.copy_(torch.linalg.qr(torch.randn(3, 3, generator=g))[0])
        head.raw.normal_(generator=g)
    trained = head.rotation().detach().clone()
    info = head.refit(h, x, steps=600, restarts=4, generator=torch.Generator().manual_seed(0))
    assert info["criterion_before"] == pytest.approx(l1_criterion_of(head, h, x, trained), rel=1e-5)
    with torch.no_grad():
        assert latent_mcc(z, head.whiten(h) @ head.rotation().T) > 0.99


def l1_criterion_of(head, h, x, rotation):
    from cleanjepa import l1_criterion, local_jacobians

    with torch.no_grad():
        return l1_criterion(local_jacobians(head.whiten(h), x, k=head.k, ridge=head.ridge), rotation).item()


def test_dsreg_uses_evenly_spaced_anchors():
    from cleanjepa import l1_criterion, local_jacobians

    g = torch.Generator().manual_seed(0)
    h, x = torch.randn(64, 3, generator=g), torch.randn(64, 5, generator=g)
    head = DSReg(3, k=8, anchors=8).eval()
    head.update_whitening(h)
    loss, _ = head(h, x)
    rows = torch.linspace(0, 63, 8).round().long()
    expected = l1_criterion(local_jacobians(head.whiten(h), x, k=8, ridge=head.ridge, anchors=rows), head.rotation())
    assert torch.allclose(loss, expected, atol=1e-6)
    full = DSReg(3, k=8, anchors=0).eval()
    full.update_whitening(h)
    assert not torch.allclose(full(h, x)[0], loss)  # anchors=0 uses every row.


@pytest.mark.parametrize("quadrature", ["trapezoid", "hermite"])
@pytest.mark.parametrize("shape", [(16, 12), (16, 3, 12), (16, 2, 4, 12)])
def test_sigreg_use_triton_matches_reference_forward_and_backward(quadrature, shape):
    from cleanjepa import ObjectiveConfig, build_objective

    reg_ref = SIGReg(quadrature=quadrature, num_proj=32, token_mode="per_position", use_triton=False)
    reg_tri = build_objective(
        ObjectiveConfig(
            name="sigreg",
            quadrature=quadrature,
            num_proj=32,
            token_mode="per_position",
            extra={"use_triton": True},
        )
    )
    assert isinstance(reg_tri, SIGReg) and reg_tri.use_triton is True
    assert reg_ref.use_triton is False

    torch.manual_seed(7)
    emb_ref = torch.randn(shape, dtype=torch.float32, requires_grad=True)
    emb_tri = emb_ref.detach().clone().requires_grad_(True)

    torch.manual_seed(123)
    loss_ref = reg_ref(emb_ref)
    loss_ref.backward()

    torch.manual_seed(123)
    loss_tri = reg_tri(emb_tri)
    loss_tri.backward()

    assert torch.allclose(loss_tri, loss_ref, atol=1e-5, rtol=1e-5)
    assert emb_ref.grad is not None and emb_tri.grad is not None
    assert torch.allclose(emb_tri.grad, emb_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("use_triton", [False, True])
def test_sigreg_batch_major_matches_per_view_and_contiguous_gelu_grad(use_triton: bool):
    B, V, D, reg = 6, 3, 16, SIGReg(num_proj=16, use_triton=use_triton)
    h = torch.randn(B, V, D, generator=torch.Generator().manual_seed(7)).requires_grad_(True)
    z = torch.nn.functional.gelu(h)
    seen: list[torch.Tensor] = []
    z.register_hook(seen.append)
    torch.manual_seed(11)
    loss = reg(z)
    loss.backward()
    h_views = [h.detach()[:, v].contiguous().requires_grad_(True) for v in range(V)]
    z_views = [torch.nn.functional.gelu(hv) for hv in h_views]
    torch.manual_seed(11)
    dirs = torch.nn.functional.normalize(torch.randn(D, reg.num_proj), dim=0, eps=1e-12)
    ang = [(zv @ dirs).unsqueeze(-1) * reg.t for zv in z_views]
    err = [(a.cos().mean(0) - reg.phi).square() + a.sin().mean(0).square() for a in ang]
    ref = torch.stack([(e @ reg.weights).mean() * B for e in err]).mean()
    ref_z = torch.stack(torch.autograd.grad(ref, z_views, retain_graph=True), dim=1)
    ref_h = torch.stack(torch.autograd.grad(ref, h_views), dim=1)
    assert len(seen) == 1 and seen[0].is_contiguous() and seen[0].stride() == z.stride()
    assert torch.allclose(loss, ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(seen[0], ref_z, atol=1e-5, rtol=1e-5)
    assert h.grad is not None and torch.isfinite(h.grad).all()
    assert torch.allclose(h.grad, ref_h, atol=1e-5, rtol=1e-5)


def test_sigreg_use_triton_cuda_matches_reference():
    from cleanjepa.systems import HAS_TRITON

    if not (HAS_TRITON and torch.cuda.is_available()):
        pytest.skip("Triton CUDA SIGReg test requires CUDA + triton")

    device = torch.device("cuda")
    reg_ref = SIGReg(quadrature="trapezoid", num_proj=128, use_triton=False).to(device)
    reg_tri = SIGReg(quadrature="trapezoid", num_proj=128, use_triton=True).to(device)

    torch.manual_seed(19)
    emb_ref = torch.randn(64, 32, device=device, dtype=torch.float32, requires_grad=True)
    emb_tri = emb_ref.detach().clone().requires_grad_(True)

    torch.manual_seed(321)
    loss_ref = reg_ref(emb_ref)
    loss_ref.backward()

    torch.manual_seed(321)
    loss_tri = reg_tri(emb_tri)
    loss_tri.backward()

    assert torch.allclose(loss_tri, loss_ref, atol=1e-5, rtol=1e-5)
    assert emb_ref.grad is not None and emb_tri.grad is not None
    assert torch.allclose(emb_tri.grad, emb_ref.grad, atol=1e-5, rtol=1e-5)


def test_visreg_caches_gaussian_quantiles():
    reg = VISReg(num_proj=16)
    x1 = torch.randn(12, 8)
    x2 = torch.randn(12, 8)
    x3 = torch.randn(20, 8)
    reg(x1)
    cached = reg._quantile_cache[(12, x1.device)]
    reg(x2)
    assert reg._quantile_cache[(12, x2.device)] is cached
    reg(x3)
    assert torch.equal(reg._quantile_cache[(20, x3.device)], VISReg.gaussian_quantiles(20, x3.device))


@pytest.mark.skipif(
    not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
    reason="MPS regularizer test requires Apple Silicon MPS",
)
@pytest.mark.parametrize("p", [1.0, 1.5, 2.0])
def test_rdmreg_sample_target_and_forward_on_mps(p: float):
    device = torch.device("mps")
    torch.manual_seed(71)
    reg = RDMReg(p=p, num_proj=64).to(device)
    samples = reg.sample_target((100_000,), device)
    assert samples.device.type == "mps" and samples.dtype == torch.float32
    assert torch.isfinite(samples).all()
    assert (samples >= 0).all()
    # Half of symmetric zero-mean GN_p lies above 0; active fraction is 0.5.
    assert (samples > 0).float().mean().item() == pytest.approx(0.5, abs=0.02)

    emb = torch.relu(torch.randn(16, 4, 32, device=device)).requires_grad_(True)
    loss, stats = reg(emb)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(emb.grad).all()
    assert 0.0 <= stats["rdm_active_frac"].item() <= 1.0
