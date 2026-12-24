"""Known-answer tests for `cleanjepa.systems` (activation checkpointing, FSDP2, Triton SIGReg)."""

from __future__ import annotations

import copy
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest
import torch
from helpers import rope_rotate
from torch import nn

from cleanjepa import (
    ACPredictor,
    ARPredictor,
    EMAEncoder,
    JEPAWorldModel,
    SIGReg,
    TokenPredictor,
    VideoViTEncoder,
    ViTEncoder,
)
from cleanjepa.models import MaskedPredictor
from cleanjepa.models.ac_predictor import ac_rope_cos_sin_3d
from cleanjepa.models.video_vit import rope_cos_sin_3d
from cleanjepa.models.vit import apply_rope
from cleanjepa.systems import (
    HAS_TRITON,
    apply_activation_checkpointing,
    apply_fsdp2,
    count_checkpointed_blocks,
    fused_apply_rope,
    fused_apply_rope_qk,
    fused_sigreg_epps_pulley,
    remove_activation_checkpointing,
)
from cleanjepa.systems import scaling as scaling_mod
from cleanjepa.systems.kernels import _sigreg_epps_pulley_analytic_backward


def _assert_forward_and_grad_parity(
    ref_model: nn.Module,
    ckpt_model: nn.Module,
    forward_fn,
    *,
    atol: float = 1e-6,
    rtol: float = 1e-6,
) -> None:
    """Assert bit-tight forward outputs, `state_dict` keys, and every parameter gradient match."""
    assert list(ref_model.state_dict().keys()) == list(ckpt_model.state_dict().keys())

    ref_model.zero_grad(set_to_none=True)
    ckpt_model.zero_grad(set_to_none=True)

    ref_out = forward_fn(ref_model)
    ckpt_out = forward_fn(ckpt_model)
    assert torch.allclose(ref_out, ckpt_out, atol=atol, rtol=rtol)

    ref_out.square().mean().backward()
    ckpt_out.square().mean().backward()

    for (name_r, p_r), (name_c, p_c) in zip(
        ref_model.named_parameters(), ckpt_model.named_parameters(), strict=True
    ):
        assert name_r == name_c
        if p_r.grad is None:
            assert p_c.grad is None
        else:
            assert p_c.grad is not None, f"Missing grad on checkpointed parameter {name_c!r}"
            assert torch.allclose(p_r.grad, p_c.grad, atol=atol, rtol=rtol), (
                f"Grad mismatch on {name_c!r}: max diff {(p_r.grad - p_c.grad).abs().max().item()}"
            )


@pytest.mark.parametrize("every_n", [1, 2])
@pytest.mark.parametrize("use_reentrant", [False, True])
def test_activation_checkpointing_vit_encoder_parity(every_n: int, use_reentrant: bool):
    torch.manual_seed(0)
    ref = ViTEncoder(img_size=16, patch_size=8, embed_dim=24, depth=4, heads=3, dropout=0.0)
    ckpt = copy.deepcopy(ref)
    apply_activation_checkpointing(ckpt, every_n=every_n, use_reentrant=use_reentrant)

    expected_count = 4 if every_n == 1 else 2
    assert count_checkpointed_blocks(ckpt) == expected_count

    x = torch.randn(2, 3, 16, 16, requires_grad=True)
    _assert_forward_and_grad_parity(ref, ckpt, lambda m: m(x, return_tokens="patches"))

    # Re-applying with a different every_n is idempotent and resets non-selected blocks cleanly.
    apply_activation_checkpointing(ckpt, every_n=3, use_reentrant=use_reentrant)
    assert count_checkpointed_blocks(ckpt) == 2  # blocks 0 and 3
    remove_activation_checkpointing(ckpt)
    assert count_checkpointed_blocks(ckpt) == 0


def test_activation_checkpointing_video_vit_and_masked_predictor_parity():
    torch.manual_seed(1)
    ref_vid = VideoViTEncoder(
        num_frames=4, img_size=16, patch_size=8, tubelet_size=2, embed_dim=24, depth=3, heads=3
    )
    ckpt_vid = apply_activation_checkpointing(copy.deepcopy(ref_vid), every_n=1)
    assert count_checkpointed_blocks(ckpt_vid) == 3
    video = torch.randn(2, 3, 4, 16, 16)
    _assert_forward_and_grad_parity(ref_vid, ckpt_vid, lambda m: m(video))

    ref_pred = MaskedPredictor(num_tokens=8, enc_dim=24, pred_dim=16, depth=3, heads=2)
    ckpt_pred = apply_activation_checkpointing(copy.deepcopy(ref_pred), every_n=1)
    assert count_checkpointed_blocks(ckpt_pred) == 3
    ctx = torch.randn(2, 4, 24)
    ctx_idx = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]])
    tgt_idx = torch.tensor([[4, 5], [0, 1]])
    _assert_forward_and_grad_parity(ref_pred, ckpt_pred, lambda m: m(ctx, ctx_idx, tgt_idx))


def test_activation_checkpointing_ar_token_ac_and_composite_world_model():
    torch.manual_seed(2)
    # ARPredictor (uses AdaLNBlock with keyword arg `is_causal=True`).
    ref_ar = ARPredictor(
        num_frames=3, embed_dim=24, depth=2, heads=3, dim_head=8, mlp_dim=48, dropout=0.0
    )
    ckpt_ar = apply_activation_checkpointing(copy.deepcopy(ref_ar))
    assert count_checkpointed_blocks(ckpt_ar) == 2
    seq = torch.randn(2, 3, 24)
    cond = torch.randn(2, 3, 24)
    _assert_forward_and_grad_parity(ref_ar, ckpt_ar, lambda m: m(seq, cond))

    # TokenPredictor (both joint and factorized topologies with `attn_mask` and `tokens_per_frame`).
    for factorized in (False, True):
        ref_tok = TokenPredictor(
            num_frames=2,
            num_tokens=4,
            embed_dim=24,
            depth=2,
            heads=3,
            dim_head=8,
            mlp_dim=48,
            dropout=0.0,
            factorized=factorized,
        )
        ckpt_tok = apply_activation_checkpointing(copy.deepcopy(ref_tok))
        toks = torch.randn(2, 2, 4, 24)
        cond_tok = torch.randn(2, 2, 24)
        _assert_forward_and_grad_parity(
            ref_tok, ckpt_tok, lambda m, t=toks, c=cond_tok: m(t, c)
        )

    # ACPredictor (uses ACBlock with tuple `pos` argument).
    ref_ac = ACPredictor(
        embed_dim=24, action_dim=2, grid_size=2, pred_dim=24, depth=2, heads=2, mlp_ratio=2.0
    )
    ckpt_ac = apply_activation_checkpointing(copy.deepcopy(ref_ac))
    assert count_checkpointed_blocks(ckpt_ac) == 2
    z = torch.randn(2, 2, 4, 24)
    act = torch.randn(2, 2, 2)
    _assert_forward_and_grad_parity(ref_ac, ckpt_ac, lambda m: m(z, act))

    # Composite JEPAWorldModel wraps BOTH encoder.blocks and predictor.layers in one call.
    enc = ViTEncoder(img_size=16, patch_size=8, embed_dim=24, depth=2, heads=3)
    wm = JEPAWorldModel(
        encoder=enc,
        action_dim=2,
        embed_dim=24,
        history_size=2,
        predictor_depth=2,
        predictor_heads=3,
        predictor_dim_head=8,
        predictor_mlp_dim=48,
        projector_hidden_dim=48,
        dropout=0.0,
    )
    apply_activation_checkpointing(wm, every_n=1)
    assert count_checkpointed_blocks(wm) == 4  # 2 encoder blocks + 2 predictor layers

    with pytest.raises(ValueError, match="every_n"):
        apply_activation_checkpointing(wm, every_n=0)


def test_activation_checkpointing_skips_checkpoint_in_eval_mode(monkeypatch: pytest.MonkeyPatch):
    model = ViTEncoder(img_size=16, patch_size=8, embed_dim=16, depth=2, heads=2)
    apply_activation_checkpointing(model)

    calls: list[int] = []

    def fail_if_called(*args, **kwargs):
        calls.append(1)
        raise AssertionError("checkpoint should not be invoked during eval()")

    monkeypatch.setattr(scaling_mod, "checkpoint", fail_if_called)
    model.eval()
    _ = model(torch.randn(1, 3, 16, 16))
    assert calls == []


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_activation_checkpointing_deepcopy_and_ema_use_cloned_weights(
    use_reentrant: bool, monkeypatch: pytest.MonkeyPatch
):
    torch.manual_seed(3)
    enc = ViTEncoder(img_size=16, patch_size=8, embed_dim=16, depth=2, heads=2, dropout=0.0)
    ref_init = copy.deepcopy(enc).eval()
    apply_activation_checkpointing(enc, every_n=1, use_reentrant=use_reentrant)

    # README workflow: EMAEncoder(enc) deep-copies an already-checkpointed encoder.
    ema = EMAEncoder(enc)
    cloned = copy.deepcopy(enc)
    x = torch.randn(2, 3, 16, 16)

    with torch.no_grad():
        expected_init = ref_init(x, return_tokens="patches")
        # Mutate the online encoder after copying; EMA and deepcopy must stay untouched.
        for param in enc.parameters():
            param.add_(1.5)
        ema_out = ema(x, return_tokens="patches")
        assert torch.allclose(ema_out, expected_init, atol=1e-6, rtol=1e-6)
        assert not torch.allclose(enc.eval()(x, return_tokens="patches"), ema_out, atol=1e-3)

    # EMA target stays in eval mode and skips checkpointing even while `enc` is in train mode.
    enc.train()
    orig_checkpoint = scaling_mod.checkpoint
    calls: list[int] = []

    def _spy_checkpoint(*args, **kwargs):
        calls.append(1)
        return orig_checkpoint(*args, **kwargs)

    monkeypatch.setattr(scaling_mod, "checkpoint", _spy_checkpoint)
    with torch.enable_grad():
        _ = ema.target(x, return_tokens="patches")
    assert calls == []

    # Independent training of the deep-copied model populates only its own gradients.
    enc.zero_grad(set_to_none=True)
    cloned.train()
    cloned.zero_grad(set_to_none=True)
    x_train = x.clone().requires_grad_(True)
    cloned(x_train, return_tokens="patches").square().mean().backward()
    assert len(calls) == 2
    assert all(p.grad is not None for p in cloned.blocks.parameters())
    assert all(p.grad is None for p in enc.parameters())

    # Removing checkpointing on the clone leaves the original wrapped.
    remove_activation_checkpointing(cloned)
    assert count_checkpointed_blocks(cloned) == 0
    assert count_checkpointed_blocks(enc) == 2


@pytest.mark.parametrize("video", [False, True], ids=["image", "video"])
def test_activation_checkpointing_reentrant_frozen_embeddings(
    video: bool, monkeypatch: pytest.MonkeyPatch
):
    torch.manual_seed(5)
    config = dict(img_size=16, patch_size=8, embed_dim=24, depth=2, heads=3)
    if video:
        ref = VideoViTEncoder(num_frames=4, tubelet_size=2, pos_embed_type="rope", **config)
        ref.tubelet_embed.requires_grad_(False)
        x = torch.randn(2, 3, 4, 16, 16)
    else:
        ref = ViTEncoder(use_cls_token=False, pos_embed_type="sincos", **config)
        ref.patch_embed.requires_grad_(False)
        x = torch.randn(2, 3, 16, 16)
    ckpt = apply_activation_checkpointing(copy.deepcopy(ref), use_reentrant=True)

    modes: list[bool] = []
    orig_checkpoint = scaling_mod.checkpoint

    def record_checkpoint(*args, use_reentrant, **kwargs):
        modes.append(use_reentrant)
        return orig_checkpoint(*args, use_reentrant=use_reentrant, **kwargs)

    monkeypatch.setattr(scaling_mod, "checkpoint", record_checkpoint)
    kwargs = {} if video else {"return_tokens": "patches"}
    _assert_forward_and_grad_parity(ref, ckpt, lambda m: m(x, **kwargs)[..., 0])
    assert modes == [False, True]


def test_activation_checkpointing_reentrant_tracks_kwarg_tensors():
    class _KwargBlock(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.proj = nn.Linear(dim, dim)

        def forward(self, x: torch.Tensor, *, cond: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
            return self.proj(x) + scale * cond

    class _KwargNet(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.cond_proj = nn.Linear(dim, dim)
            self.blocks = nn.ModuleList([_KwargBlock(dim), _KwargBlock(dim)])

        def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
            cond = self.cond_proj(c)
            for block in self.blocks:
                x = block(x, cond=cond, scale=0.5)
            return x

    torch.manual_seed(4)
    ref = _KwargNet(8)
    ckpt = copy.deepcopy(ref)
    apply_activation_checkpointing(ckpt, every_n=1, use_reentrant=True)

    # Non-grad positional input + shared non-leaf grad-requiring kwarg tensor across 2 blocks.
    x = torch.randn(3, 8)
    c_ref = torch.randn(3, 8, requires_grad=True)
    c_ckpt = c_ref.detach().clone().requires_grad_(True)

    ref_out = ref(x, c_ref)
    ckpt_out = ckpt(x, c_ckpt)
    assert ckpt_out.requires_grad
    assert torch.allclose(ref_out, ckpt_out, atol=1e-6, rtol=1e-6)

    ref_out.square().mean().backward()
    ckpt_out.square().mean().backward()
    assert c_ckpt.grad is not None
    assert torch.allclose(c_ref.grad, c_ckpt.grad, atol=1e-6, rtol=1e-6)
    for (name, p_r), (_, p_c) in zip(ref.named_parameters(), ckpt.named_parameters(), strict=True):
        assert p_c.grad is not None, f"Missing grad for {name}"
        assert torch.allclose(p_r.grad, p_c.grad, atol=1e-6, rtol=1e-6)


def test_apply_fsdp2_version_guard_and_bottom_up_sharding(monkeypatch: pytest.MonkeyPatch):
    model = ViTEncoder(img_size=16, patch_size=8, embed_dim=16, depth=2, heads=2)

    with pytest.raises(TypeError, match="mp_dtype"):
        apply_fsdp2(model, mp_dtype="bf16")  # type: ignore[arg-type]

    # Simulate PyTorch < 2.4 where `torch.distributed.fsdp` lacks `fully_shard`.
    fake_fsdp_mod = types.ModuleType("torch.distributed.fsdp")
    monkeypatch.setitem(sys.modules, "torch.distributed.fsdp", fake_fsdp_mod)
    with pytest.raises(RuntimeError, match="PyTorch >= 2.4"):
        apply_fsdp2(model)

    # Spy on FSDP2 calls to verify bottom-up order (blocks first, then root) and FP32 reduce dtype.
    shard_calls: list[tuple[nn.Module, dict[str, object]]] = []

    class _FakeMPPolicy:
        def __init__(self, *, param_dtype: torch.dtype, reduce_dtype: torch.dtype) -> None:
            self.param_dtype = param_dtype
            self.reduce_dtype = reduce_dtype

    def fake_fully_shard(mod: nn.Module, **kwargs):
        shard_calls.append((mod, kwargs))
        return mod

    monkeypatch.setattr(
        scaling_mod, "_resolve_fsdp2_apis", lambda: (fake_fully_shard, _FakeMPPolicy)
    )

    sentinel_mesh = object()
    returned = apply_fsdp2(
        model,
        mp_dtype=torch.bfloat16,
        reshard_after_forward=False,
        mesh=sentinel_mesh,
    )
    assert returned is model
    assert [m for m, _ in shard_calls] == [model.blocks[0], model.blocks[1], model]
    for _, kwargs in shard_calls:
        assert kwargs["reshard_after_forward"] is False
        assert kwargs["mesh"] is sentinel_mesh
        policy = kwargs["mp_policy"]
        assert isinstance(policy, _FakeMPPolicy)
        assert policy.param_dtype == torch.bfloat16
        assert policy.reduce_dtype == torch.float32


def test_fused_sigreg_epps_pulley_exact_closed_form_and_analytic_backward():
    assert isinstance(HAS_TRITON, bool)

    # Hand-derived closed form for N=1, M=1, K=1:
    #   L(p) = (cos(p*t) - phi)^2 + sin(p*t)^2 = 1 + phi^2 - 2*phi*cos(p*t)
    #   dL/dp = 2 * phi * t * sin(p*t)
    p = torch.tensor([[1.37]], dtype=torch.float32, requires_grad=True)
    t = torch.tensor([1.5], dtype=torch.float32)
    w = torch.tensor([1.0], dtype=torch.float32)
    phi = torch.exp(-t.square() / 2.0)

    loss = fused_sigreg_epps_pulley(p, t, w, phi, use_triton=False)
    expected_loss = 1.0 + phi.square() - 2.0 * phi * torch.cos(p.detach() * t)
    assert torch.allclose(loss, expected_loss.squeeze(), atol=1e-6, rtol=1e-6)

    (grad_auto,) = torch.autograd.grad(loss, p)
    expected_grad = 2.0 * phi * t * torch.sin(p.detach() * t)
    assert torch.allclose(grad_auto, expected_grad, atol=1e-6, rtol=1e-6)

    # Verify the analytical backward formula used by the Triton backward kernel against autograd
    # on non-power-of-two shapes (N=37, M=73, K=17).
    torch.manual_seed(11)
    sigreg = SIGReg(quadrature="trapezoid", knots=17, num_proj=73)
    proj = torch.randn(37, 73, dtype=torch.float32, requires_grad=True)
    loss_multi = fused_sigreg_epps_pulley(
        proj, sigreg.t, sigreg.weights, sigreg.phi, use_triton=False
    )
    grad_out = torch.tensor(2.75, dtype=torch.float32)
    (grad_ref,) = torch.autograd.grad(loss_multi, proj, grad_outputs=grad_out)

    with torch.no_grad():
        angle = proj.unsqueeze(-1) * sigreg.t
        diff_cos = angle.cos().mean(dim=0) - sigreg.phi
        mean_sin = angle.sin().mean(dim=0)
        grad_analytic = _sigreg_epps_pulley_analytic_backward(
            proj, diff_cos, mean_sin, sigreg.t, sigreg.weights, grad_out
        )
    assert torch.allclose(grad_analytic, grad_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("quadrature", ["trapezoid", "hermite"])
@pytest.mark.parametrize("shape", [(16, 12), (16, 3, 12), (16, 2, 4, 12)])
def test_fused_sigreg_matches_sigreg_forward_and_backward(
    quadrature: str, shape: tuple[int, ...]
):
    torch.manual_seed(21)
    sigreg = SIGReg(quadrature=quadrature, num_proj=64, token_mode="per_position")

    emb_ref = torch.randn(*shape, dtype=torch.float32, requires_grad=True)
    emb_fused = emb_ref.detach().clone().requires_grad_(True)

    # Run SIGReg with a fixed seed so random projection directions match identically.
    torch.manual_seed(99)
    loss_ref = sigreg(emb_ref)
    loss_ref.backward()

    torch.manual_seed(99)
    x = emb_fused.float()
    if x.ndim == 2:
        x_gbd = x.unsqueeze(0)
    elif x.ndim == 3:
        x_gbd = x.transpose(0, 1)
    else:
        B, T, N, D = x.shape
        x_gbd = x.permute(1, 2, 0, 3).reshape(T * N, B, D)
    proj_dirs = torch.randn(x_gbd.size(-1), sigreg.num_proj, device=x.device, dtype=x.dtype)
    proj_dirs = proj_dirs / proj_dirs.norm(p=2, dim=0, keepdim=True).clamp_min(1e-12)
    proj = x_gbd @ proj_dirs

    loss_fused = fused_sigreg_epps_pulley(
        proj, sigreg.t, sigreg.weights, sigreg.phi, use_triton=True
    )
    loss_fused.backward()

    assert torch.allclose(loss_fused, loss_ref, atol=1e-5, rtol=1e-5)
    assert emb_ref.grad is not None and emb_fused.grad is not None
    assert torch.allclose(emb_fused.grad, emb_ref.grad, atol=1e-5, rtol=1e-5)


def test_fused_sigreg_bf16_autocast_safety_and_validation():
    sigreg = SIGReg(quadrature="trapezoid", num_proj=32)
    proj = torch.randn(20, 32, dtype=torch.bfloat16, requires_grad=True)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss = fused_sigreg_epps_pulley(proj, sigreg.t, sigreg.weights, sigreg.phi)
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss)
    loss.backward()
    assert proj.grad is not None and torch.isfinite(proj.grad).all()

    with pytest.raises(ValueError, match="Expected 2D"):
        fused_sigreg_epps_pulley(torch.randn(10), sigreg.t, sigreg.weights, sigreg.phi)
    with pytest.raises(ValueError, match="same non-zero length"):
        fused_sigreg_epps_pulley(torch.randn(10, 8), sigreg.t[:-1], sigreg.weights, sigreg.phi)
    with pytest.raises(ValueError, match="uniform_step must be positive"):
        fused_sigreg_epps_pulley(
            torch.randn(10, 8), sigreg.t, sigreg.weights, sigreg.phi, uniform_step=0.0
        )


@pytest.mark.skipif(
    not (HAS_TRITON and torch.cuda.is_available()),
    reason="Triton CUDA kernel equivalence test requires CUDA + triton",
)
def test_fused_sigreg_triton_cuda_forward_and_backward_equivalence():
    torch.manual_seed(33)
    device = torch.device("cuda")
    sigreg = SIGReg(quadrature="trapezoid", num_proj=257).to(device)
    proj_ref = torch.randn(131, 257, device=device, dtype=torch.float32, requires_grad=True)
    proj_tri = proj_ref.detach().clone().requires_grad_(True)

    # General kernel (uniform_step=None)
    loss_ref = fused_sigreg_epps_pulley(
        proj_ref, sigreg.t, sigreg.weights, sigreg.phi, use_triton=False
    )
    loss_tri = fused_sigreg_epps_pulley(
        proj_tri, sigreg.t, sigreg.weights, sigreg.phi, use_triton=True
    )
    assert torch.allclose(loss_tri, loss_ref, atol=1e-5, rtol=1e-5)

    loss_ref.backward()
    loss_tri.backward()
    assert proj_ref.grad is not None and proj_tri.grad is not None
    assert torch.allclose(proj_tri.grad, proj_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(
    not (HAS_TRITON and torch.cuda.is_available()),
    reason="Triton CUDA kernel equivalence test requires CUDA + triton",
)
@pytest.mark.parametrize("n_samples,n_proj,knots", [(1, 17, 17), (131, 257, 2), (1024, 513, 17), (512, 129, 25)])
def test_fused_sigreg_phasor_splitn_cuda_parity(n_samples: int, n_proj: int, knots: int):
    torch.manual_seed(34)
    device = torch.device("cuda")
    sigreg = SIGReg(quadrature="trapezoid", knots=knots, num_proj=n_proj).to(device)
    proj_ref = torch.randn(n_samples, n_proj, device=device, dtype=torch.float32, requires_grad=True)
    proj_tri = proj_ref.detach().clone().requires_grad_(True)
    grad_out = torch.tensor(2.75, device=device, dtype=torch.float32)

    loss_ref = fused_sigreg_epps_pulley(
        proj_ref, sigreg.t, sigreg.weights, sigreg.phi, use_triton=False
    )
    loss_tri = fused_sigreg_epps_pulley(
        proj_tri,
        sigreg.t,
        sigreg.weights,
        sigreg.phi,
        use_triton=True,
        uniform_step=sigreg._uniform_step,
    )
    assert torch.allclose(loss_tri, loss_ref, atol=1e-5, rtol=1e-5)

    loss_ref.backward(grad_out)
    loss_tri.backward(grad_out)
    assert proj_ref.grad is not None and proj_tri.grad is not None
    assert torch.allclose(proj_tri.grad, proj_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(
    not (HAS_TRITON and torch.cuda.is_available()),
    reason="Triton CUDA kernel equivalence test requires CUDA + triton",
)
@pytest.mark.parametrize("quadrature", ["trapezoid", "hermite"])
def test_sigreg_module_triton_cuda_end_to_end_and_outliers(quadrature: str):
    device = torch.device("cuda")
    sig_ref = SIGReg(quadrature=quadrature, num_proj=128, use_triton=False).to(device)
    sig_tri = SIGReg(quadrature=quadrature, num_proj=128, use_triton=True).to(device)

    torch.manual_seed(35)
    # 10x outlier scale stresses phasor recurrence numerical stability.
    emb_ref = (torch.randn(256, 32, device=device, dtype=torch.float32) * 10.0).requires_grad_(True)
    emb_tri = emb_ref.detach().clone().requires_grad_(True)

    torch.manual_seed(77)
    loss_ref = sig_ref(emb_ref)
    loss_ref.backward()

    torch.manual_seed(77)
    loss_tri = sig_tri(emb_tri)
    loss_tri.backward()

    assert torch.allclose(loss_tri, loss_ref, atol=1e-4, rtol=1e-4)
    assert emb_ref.grad is not None and emb_tri.grad is not None
    assert torch.allclose(emb_tri.grad, emb_ref.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("layout", ["interleaved", "block"])
@pytest.mark.parametrize("head_dim", [12, 16, 64])
def test_fused_rope_cpu_fallback_and_ac_rope_layouts(layout: str, head_dim: int):
    torch.manual_seed(41)
    B, H, L = 2, 3, 10
    pos = (
        torch.arange(L) // 4,
        (torch.arange(L) % 4) // 2,
        torch.arange(L) % 2,
    )
    cos, sin = ac_rope_cos_sin_3d(head_dim, pos, layout=layout)
    qkv = torch.randn(B, L, 3, H, head_dim, requires_grad=True)
    q_ref, k_ref, _ = qkv.permute(2, 0, 3, 1, 4).unbind(0)

    q_expected = apply_rope(q_ref, cos, sin)
    k_expected = apply_rope(k_ref, cos, sin)

    # Interleaved layout must agree bit-for-bit with the per-axis reference `rope_rotate`.
    if layout == "interleaved":
        r = 2 * ((head_dim // 3) // 2)
        legacy = torch.cat(
            [*[rope_rotate(q_ref[..., i * r : (i + 1) * r], p) for i, p in enumerate(pos)], q_ref[..., 3 * r :]],
            dim=-1,
        )
        assert torch.allclose(q_expected, legacy, atol=1e-6, rtol=1e-6)

    q_single = fused_apply_rope(q_ref, cos, sin, use_triton=False)
    q_pair, k_pair = fused_apply_rope_qk(q_ref, k_ref, cos, sin, use_triton=False)
    assert torch.allclose(q_single, q_expected, atol=1e-6, rtol=1e-6)
    assert torch.allclose(q_pair, q_expected, atol=1e-6, rtol=1e-6)
    assert torch.allclose(k_pair, k_expected, atol=1e-6, rtol=1e-6)

    # 3D per-batch `(B, L, rot_dim)` tables must broadcast along heads (not batch) for both
    # `B != H` and `B == H`, and agree with explicit 4D `(B, 1, L, rot_dim)` tables.
    for batch_sz, heads_sz in ((2, 3), (3, 3)):
        angles_b = torch.randn(batch_sz, L, cos.size(-1))
        cos_3d, sin_3d = angles_b.cos(), angles_b.sin()
        cos_4d, sin_4d = cos_3d.unsqueeze(1), sin_3d.unsqueeze(1)
        qb = torch.randn(batch_sz, heads_sz, L, head_dim)
        kb = torch.randn(batch_sz, heads_sz, L, head_dim)
        assert torch.allclose(
            fused_apply_rope(qb, cos_3d, sin_3d, use_triton=False),
            apply_rope(qb, cos_4d, sin_4d),
            atol=1e-6,
            rtol=1e-6,
        )
        q3, k3 = fused_apply_rope_qk(qb, kb, cos_3d, sin_3d, use_triton=False)
        assert torch.allclose(q3, apply_rope(qb, cos_4d, sin_4d), atol=1e-6, rtol=1e-6)
        assert torch.allclose(k3, apply_rope(kb, cos_4d, sin_4d), atol=1e-6, rtol=1e-6)

    # Validation checks.
    with pytest.raises(ValueError, match="Expected 4D"):
        fused_apply_rope(torch.randn(2, 4, 8), cos, sin)
    with pytest.raises(ValueError, match="exceeds head_dim"):
        fused_apply_rope(torch.randn(B, H, L, 4), cos, sin)
    with pytest.raises(ValueError, match="must match"):
        fused_apply_rope_qk(q_ref, k_ref[..., :-2], cos, sin)


def test_video_vit_and_ac_predictor_use_triton_rope_parity():
    torch.manual_seed(42)
    video = torch.randn(2, 3, 4, 16, 16)
    mask_idx = torch.tensor([[0, 2, 5, 7], [1, 3, 4, 6]])
    for num_registers in (0, 4):
        ref_vid = VideoViTEncoder(
            num_frames=4,
            img_size=16,
            patch_size=8,
            tubelet_size=2,
            embed_dim=32,
            depth=2,
            heads=2,
            pos_embed_type="rope",
            num_register_tokens=num_registers,
            use_triton_rope=False,
        )
        tri_vid = VideoViTEncoder(
            num_frames=4,
            img_size=16,
            patch_size=8,
            tubelet_size=2,
            embed_dim=32,
            depth=2,
            heads=2,
            pos_embed_type="rope",
            num_register_tokens=num_registers,
            use_triton_rope=True,
        )
        tri_vid.load_state_dict(ref_vid.state_dict())
        _assert_forward_and_grad_parity(ref_vid, tri_vid, lambda m: m(video))
        _assert_forward_and_grad_parity(
            ref_vid, tri_vid, lambda m: m(video, mask_indices=mask_idx)
        )

    for layout in ("interleaved", "block"):
        ref_ac = ACPredictor(
            embed_dim=32,
            action_dim=2,
            grid_size=2,
            pred_dim=32,
            depth=2,
            heads=2,
            mlp_ratio=2.0,
            rope_layout=layout,
            use_triton_rope=False,
        )
        tri_ac = ACPredictor(
            embed_dim=32,
            action_dim=2,
            grid_size=2,
            pred_dim=32,
            depth=2,
            heads=2,
            mlp_ratio=2.0,
            rope_layout=layout,
            use_triton_rope=True,
        )
        tri_ac.load_state_dict(ref_ac.state_dict())
        z = torch.randn(2, 2, 4, 32)
        act = torch.randn(2, 2, 2)
        _assert_forward_and_grad_parity(ref_ac, tri_ac, lambda m, z_in=z, a_in=act: m(z_in, a_in))

        # Direct ACBlock call without precomputed `rope` kwarg must remain supported.
        mask = torch.ones(10, 10, dtype=torch.bool)
        pos = ref_ac.positions(2, z.device)
        x_blk = torch.randn(2, 10, 32)
        out_direct = ref_ac.blocks[0](x_blk, mask, pos)
        out_precomp = ref_ac.blocks[0](x_blk, mask, pos, rope=ac_rope_cos_sin_3d(16, pos, layout=layout))
        assert torch.allclose(out_direct, out_precomp, atol=1e-6, rtol=1e-6)


@pytest.mark.skipif(
    not (HAS_TRITON and torch.cuda.is_available()),
    reason="Triton CUDA RoPE equivalence test requires CUDA + triton",
)
@pytest.mark.parametrize("layout", ["interleaved", "block"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("masked", [False, True])
def test_fused_rope_triton_cuda_forward_and_backward_equivalence(
    layout: str, dtype: torch.dtype, masked: bool
):
    torch.manual_seed(43)
    device = torch.device("cuda")
    B, H, head_dim = 3, 12, 64  # rot_dim=60, unrotated tail_dim=4
    grid = (2, 4, 4)  # N=32

    if layout == "block":
        if masked:
            mask_idx = torch.stack([torch.randperm(32, device=device)[:17] for _ in range(B)])
            cos, sin = rope_cos_sin_3d(head_dim, grid, device=device, mask_indices=mask_idx)
            L = 17
        else:
            cos, sin = rope_cos_sin_3d(head_dim, grid, device=device)
            L = 32
    else:
        pos = (
            torch.arange(32, device=device) // 16,
            (torch.arange(32, device=device) % 16) // 4,
            torch.arange(32, device=device) % 4,
        )
        cos_full, sin_full = ac_rope_cos_sin_3d(head_dim, pos, layout="interleaved")
        if masked:
            mask_idx = torch.stack([torch.randperm(32, device=device)[:17] for _ in range(B)])
            cos = cos_full[0, 0, mask_idx].unsqueeze(1)  # (B, 1, 17, rot_dim)
            sin = sin_full[0, 0, mask_idx].unsqueeze(1)
            L = 17
        else:
            cos, sin = cos_full, sin_full
            L = 32

    # Non-contiguous QKV strided layout directly matching TransformerBlock & ACBlock.
    qkv_ref = torch.randn(B, L, 3, H, head_dim, device=device, dtype=dtype, requires_grad=True)
    qkv_tri = qkv_ref.detach().clone().requires_grad_(True)

    q_r, k_r, _ = qkv_ref.permute(2, 0, 3, 1, 4).unbind(0)
    q_t, k_t, _ = qkv_tri.permute(2, 0, 3, 1, 4).unbind(0)

    qo_r, ko_r = fused_apply_rope_qk(q_r, k_r, cos, sin, use_triton=False)
    qo_t, ko_t = fused_apply_rope_qk(q_t, k_t, cos, sin, use_triton=True)

    atol, rtol = (1e-5, 1e-5) if dtype == torch.float32 else (2e-2, 2e-2)
    assert torch.allclose(qo_t, qo_r, atol=atol, rtol=rtol)
    assert torch.allclose(ko_t, ko_r, atol=atol, rtol=rtol)

    # Asymmetric random upstream weights catch any transpose bug (such as naive `-sin` on block layout).
    w_q = torch.randn_like(qo_r)
    w_k = torch.randn_like(ko_r)
    (qo_r * w_q + ko_r * w_k).sum().backward()
    (qo_t * w_q + ko_t * w_k).sum().backward()

    assert qkv_ref.grad is not None and qkv_tri.grad is not None
    assert torch.allclose(qkv_tri.grad, qkv_ref.grad, atol=atol, rtol=rtol)

    # Single-tensor fused_apply_rope forward + backward parity.
    x_ref = torch.randn(B, H, L, head_dim, device=device, dtype=dtype, requires_grad=True)
    x_tri = x_ref.detach().clone().requires_grad_(True)
    y_ref = fused_apply_rope(x_ref, cos, sin, use_triton=False)
    y_tri = fused_apply_rope(x_tri, cos, sin, use_triton=True)
    assert torch.allclose(y_tri, y_ref, atol=atol, rtol=rtol)
    (y_ref * w_q).sum().backward()
    (y_tri * w_q).sum().backward()
    assert x_ref.grad is not None and x_tri.grad is not None
    assert torch.allclose(x_tri.grad, x_ref.grad, atol=atol, rtol=rtol)


def test_default_fp8_module_filter_and_recipe_validation():
    from cleanjepa.systems import FP8_RECIPES, apply_fp8, default_fp8_module_filter

    # Aligned Transformer linear layers pass; non-divisible dims, non-Linears, and boundary heads skip.
    assert default_fp8_module_filter(torch.nn.Linear(32, 64), "blocks.0.mlp.0") is True
    assert default_fp8_module_filter(torch.nn.Linear(30, 64), "blocks.0.mlp.0") is False
    assert default_fp8_module_filter(torch.nn.Linear(32, 10), "blocks.0.mlp.0") is False
    assert default_fp8_module_filter(torch.nn.LayerNorm(32), "blocks.0.norm1") is False
    assert default_fp8_module_filter(torch.nn.Linear(32, 64), "head") is False
    assert default_fp8_module_filter(torch.nn.Linear(32, 64), "encoder.patch_embed") is False
    assert default_fp8_module_filter(torch.nn.Linear(32, 64), "pred_head") is False

    assert "tensorwise" in FP8_RECIPES and "rowwise" in FP8_RECIPES
    with pytest.raises(ValueError, match="Unsupported FP8 recipe"):
        apply_fp8(torch.nn.Linear(32, 32), recipe="bogus")


def test_apply_fp8_missing_torchao_and_mock_conversion_with_clean_export(monkeypatch, tmp_path):
    from cleanjepa import RDMReg, SIGReg, from_pretrained, save_pretrained
    from cleanjepa.configs import TrainConfig
    from cleanjepa.systems import apply_fp8, default_fp8_module_filter
    from cleanjepa.systems import scaling as scaling_mod
    from cleanjepa.training import full_state_dict, resolve_amp, validate_pretrain_config

    # Config validation + resolve_amp("fp8") uses BF16 autocast with no GradScaler.
    cfg = TrainConfig()
    cfg.system.amp = "fp8"
    cfg.system.fp8_recipe = "rowwise"
    validate_pretrain_config(cfg)
    assert resolve_amp("fp8", torch.device("cpu")) == (True, torch.bfloat16, False)
    cfg.system.fp8_recipe = "unknown"
    with pytest.raises(ValueError, match="fp8_recipe"):
        validate_pretrain_config(cfg)

    # Regularizers stay strictly FP32 under FP8's BF16 autocast.
    emb = torch.randn(8, 32, dtype=torch.bfloat16)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=True):
        sig_loss = SIGReg(num_proj=16)(emb)
        rdm_loss, _ = RDMReg(num_proj=16)(emb)
    assert sig_loss.dtype == torch.float32 and rdm_loss.dtype == torch.float32

    # Missing torchao raises an actionable ImportError.
    def _raise_missing():
        raise ImportError(
            "apply_fp8 requires optional dependency 'torchao'. "
            "Install it with `pip install torchao` (or `pip install cleanjepa[fp8]`)."
        )

    monkeypatch.setattr(scaling_mod, "_resolve_torchao_fp8", _raise_missing)
    with pytest.raises(ImportError, match="pip install torchao"):
        apply_fp8(ViTEncoder(img_size=16, patch_size=8, embed_dim=32, depth=1, heads=4))

    # Mock torchao FP8 conversion + tensor subclass to verify checkpoints strip FP8 subclasses.
    class _FakeFP8Tensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor):
            return torch.Tensor._make_subclass(cls, data.detach().clone(), require_grad=data.requires_grad)

        def dequantize(self) -> torch.Tensor:
            return torch.Tensor(self.as_subclass(torch.Tensor).detach().clone())

    class _FakeFP8Config:
        def __init__(self, recipe: str = "tensorwise"):
            self.recipe = recipe

        @classmethod
        def from_recipe_name(cls, recipe: str) -> _FakeFP8Config:
            return cls(recipe)

    converted_fqns: list[str] = []

    def _fake_convert(module, *, config, module_filter_fn):
        assert isinstance(config, _FakeFP8Config) and config.recipe == "rowwise"
        for fqn, sub in module.named_modules():
            if module_filter_fn(sub, fqn):
                converted_fqns.append(fqn)
                sub.weight = torch.nn.Parameter(_FakeFP8Tensor(sub.weight.data))

    monkeypatch.setattr(scaling_mod, "_resolve_torchao_fp8", lambda: (_FakeFP8Config, _fake_convert))
    enc = ViTEncoder(img_size=16, patch_size=8, embed_dim=32, depth=1, heads=4)
    apply_fp8(enc, recipe="rowwise", module_filter_fn=default_fp8_module_filter)
    assert converted_fqns and all("patch_embed" not in name for name in converted_fqns)

    # full_state_dict and save_pretrained must emit plain torch.Tensor weights (no subclass leak).
    plain_sd = full_state_dict(enc)
    assert all(type(v) is torch.Tensor for v in plain_sd.values())
    save_pretrained(enc, tmp_path / "fp8_bundle")
    reloaded = from_pretrained(tmp_path / "fp8_bundle")
    assert all(type(v) is torch.Tensor for v in reloaded.state_dict().values())
    assert all(torch.equal(plain_sd[k], reloaded.state_dict()[k]) for k in plain_sd)


def test_mps_kernels_cpu_fallback_and_validation():
    from cleanjepa import VISReg
    from cleanjepa.systems import (
        mps_rdmreg_loss,
        mps_sigreg_epps_pulley,
        mps_visreg_shape_loss,
    )

    torch.manual_seed(51)
    sig = SIGReg(num_proj=16)
    proj = torch.randn(3, 12, 16, requires_grad=True)
    proj_ref = proj.detach().clone().requires_grad_(True)
    loss_mps_fb = mps_sigreg_epps_pulley(
        proj, sig.t, sig.weights, sig.phi, uniform_step=sig._uniform_step
    )
    loss_ref = fused_sigreg_epps_pulley(
        proj_ref, sig.t, sig.weights, sig.phi, use_triton=False, uniform_step=sig._uniform_step
    )
    loss_mps_fb.backward()
    loss_ref.backward()
    assert torch.allclose(loss_mps_fb, loss_ref, atol=1e-6, rtol=1e-6)
    assert torch.allclose(proj.grad, proj_ref.grad, atol=1e-6, rtol=1e-6)

    z = torch.relu(torch.randn(2, 15, 8)).requires_grad_(True)
    z_ref = z.detach().clone().requires_grad_(True)
    target = torch.relu(torch.randn(2, 15, 8))
    dirs = torch.randn(8, 20)
    dirs = dirs / dirs.norm(dim=0, keepdim=True)
    l_rdm = mps_rdmreg_loss(z, target, dirs, proj_chunk_size=8)
    l_rdm_ref = ((z_ref @ dirs).sort(dim=1).values - (target @ dirs).sort(dim=1).values).square().mean()
    l_rdm.backward()
    l_rdm_ref.backward()
    assert torch.allclose(l_rdm, l_rdm_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(z.grad, z_ref.grad, atol=1e-5, rtol=1e-5)

    norm = torch.randn(2, 15, 8, requires_grad=True)
    norm_ref = norm.detach().clone().requires_grad_(True)
    q = VISReg.gaussian_quantiles(15)
    l_vis = mps_visreg_shape_loss(norm, dirs, q, proj_chunk_size=8)
    l_vis_ref = ((norm_ref @ dirs).sort(dim=1).values - q.view(1, 15, 1)).square().mean()
    l_vis.backward()
    l_vis_ref.backward()
    assert torch.allclose(l_vis, l_vis_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(norm.grad, norm_ref.grad, atol=1e-5, rtol=1e-5)

    with pytest.raises(ValueError, match="Expected 2D"):
        mps_sigreg_epps_pulley(torch.randn(4), sig.t, sig.weights, sig.phi)
    with pytest.raises(ValueError, match="uniform_step"):
        mps_sigreg_epps_pulley(torch.randn(4, 4), sig.t, sig.weights, sig.phi, uniform_step=0.0)
    with pytest.raises(ValueError, match="target shape"):
        mps_rdmreg_loss(torch.randn(2, 4, 8), torch.randn(2, 5, 8), dirs)
    with pytest.raises(ValueError, match="target_quantiles"):
        mps_visreg_shape_loss(torch.randn(2, 15, 8), dirs, torch.randn(10))


@pytest.mark.skipif(
    not (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and hasattr(torch.mps, "compile_shader")
    ),
    reason="MPS Metal kernel equivalence test requires MPS + torch.mps.compile_shader",
)
@pytest.mark.parametrize("quadrature", ["trapezoid", "hermite"])
@pytest.mark.parametrize("batch_size", [16, 64, 128])
def test_mps_sigreg_metal_forward_and_backward_equivalence(quadrature: str, batch_size: int):
    from cleanjepa.systems import mps_sigreg_epps_pulley

    device = torch.device("mps")
    torch.manual_seed(61)
    sig = SIGReg(quadrature=quadrature, num_proj=130).to(device)
    # 10x outlier scale stresses phasor recurrence stability.
    proj_ref = (torch.randn(3, batch_size, 130, device=device) * 10.0).requires_grad_(True)
    proj_mps = proj_ref.detach().clone().requires_grad_(True)

    loss_ref = mps_sigreg_epps_pulley(
        proj_ref, sig.t, sig.weights, sig.phi, use_mps=False, uniform_step=sig._uniform_step
    )
    loss_mps = mps_sigreg_epps_pulley(
        proj_mps, sig.t, sig.weights, sig.phi, use_mps=True, uniform_step=sig._uniform_step
    )
    loss_ref.backward()
    loss_mps.backward()

    assert torch.allclose(loss_mps, loss_ref, atol=1e-4, rtol=1e-4)
    assert proj_ref.grad is not None and proj_mps.grad is not None
    assert torch.allclose(proj_mps.grad, proj_ref.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(
    not (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and hasattr(torch.mps, "compile_shader")
    ),
    reason="MPS Metal kernel equivalence test requires MPS + torch.mps.compile_shader",
)
@pytest.mark.parametrize("batch_size", [1, 17, 64, 128, 257])
@pytest.mark.parametrize("chunk_size", [64, 512])
def test_mps_rdmreg_metal_forward_and_backward_equivalence(batch_size: int, chunk_size: int):
    from cleanjepa.systems import mps_rdmreg_loss

    device = torch.device("mps")
    torch.manual_seed(62)
    z_ref = torch.relu(torch.randn(3, batch_size, 32, device=device)).requires_grad_(True)
    z_mps = z_ref.detach().clone().requires_grad_(True)
    target = torch.relu(torch.randn(3, batch_size, 32, device=device))
    proj = torch.randn(32, 130, device=device)
    proj = proj / proj.norm(dim=0, keepdim=True)

    loss_ref = mps_rdmreg_loss(z_ref, target, proj, proj_chunk_size=chunk_size, use_mps=False)
    loss_mps = mps_rdmreg_loss(z_mps, target, proj, proj_chunk_size=chunk_size, use_mps=True)
    loss_ref.backward()
    loss_mps.backward()

    assert torch.allclose(loss_mps, loss_ref, atol=1e-4, rtol=1e-4)
    assert z_ref.grad is not None and z_mps.grad is not None
    assert torch.allclose(z_mps.grad, z_ref.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(
    not (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
        and hasattr(torch.mps, "compile_shader")
    ),
    reason="MPS Metal kernel equivalence test requires MPS + torch.mps.compile_shader",
)
@pytest.mark.parametrize("batch_size", [1, 17, 64, 128, 257])
@pytest.mark.parametrize("groups", [1, 4])
def test_mps_visreg_metal_forward_and_backward_equivalence(batch_size: int, groups: int):
    from cleanjepa import VISReg
    from cleanjepa.systems import mps_visreg_shape_loss

    device = torch.device("mps")
    torch.manual_seed(63)
    norm_ref = torch.randn(groups, batch_size, 32, device=device, requires_grad=True)
    norm_mps = norm_ref.detach().clone().requires_grad_(True)
    proj = torch.randn(32, 130, device=device)
    proj = proj / proj.norm(dim=0, keepdim=True)
    q = VISReg.gaussian_quantiles(batch_size, device)

    loss_ref = mps_visreg_shape_loss(norm_ref, proj, q, proj_chunk_size=64, use_mps=False)
    loss_mps = mps_visreg_shape_loss(norm_mps, proj, q, proj_chunk_size=64, use_mps=True)
    loss_ref.backward()
    loss_mps.backward()

    assert torch.allclose(loss_mps, loss_ref, atol=1e-4, rtol=1e-4)
    assert norm_ref.grad is not None and norm_mps.grad is not None
    assert torch.allclose(norm_mps.grad, norm_ref.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(
    not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
    reason="MPS smoke test requires Apple Silicon MPS",
)
def test_mps_matmul_matches_cpu():
    torch.manual_seed(0)
    x = torch.randn(64, 64, device="mps")
    torch.mps.synchronize()
    expected = x.cpu() @ x.cpu()
    assert torch.allclose((x @ x).cpu(), expected, atol=1e-4, rtol=1e-4)


def test_cpu_attention_defers_optional_kernels() -> None:
    code = """
        import sys
        import torch
        before = set(sys.modules)
        import cleanjepa as cj

        p = torch.ones(1, 1, 3, 8)
        b = torch.ones(1, 2, 1, 2, 8)
        with torch.no_grad():
            for backend in ("auto", "sdpa", "triton"):
                _, out = cj.shared_prefix_sdpa(p, p, p, b, b, b, backend=backend)
                torch.testing.assert_close(out, b)

        loaded = set(sys.modules) - before
        assert "triton" not in loaded
        assert not any(m.startswith("cleanjepa.systems.") and "kernel" in m for m in loaded)
        assert "HAS_TRITON" in dir(cj) and "fused_branch_prefix_attention" in dir(cj.systems)
        from cleanjepa import HAS_TRITON, fused_branch_prefix_attention
        from cleanjepa.systems import prefix_attn_kernel
        assert isinstance(HAS_TRITON, bool)
        assert fused_branch_prefix_attention is prefix_attn_kernel.fused_branch_prefix_attention
        assert cj.systems.fused_branch_prefix_attention is fused_branch_prefix_attention
    """
    subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], cwd=Path(__file__).parents[1], check=True
    )
