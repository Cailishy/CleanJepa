"""Known-answer tests for CleanJepa 2.0 training diagnostics and cost analysis (Milestone 2)."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from cleanjepa import (
    StepProfiler,
    estimate_transformer_cost,
    gradient_norms,
    latent_diagnostics,
    prediction_residuals,
)


def test_prediction_residuals_known_answers_and_collapse_separation() -> None:
    torch.manual_seed(0)
    B, G, D = 32, 3, 8
    target = torch.randn(B, G, D)

    # Exact prediction -> mse=0, nmse=0, r2=1.
    exact = prediction_residuals(target, target, group_dim=1)
    torch.testing.assert_close(exact["mse_by_group"], torch.zeros(G), atol=1e-7, rtol=0.0)
    torch.testing.assert_close(exact["nmse_by_group"], torch.zeros(G), atol=1e-7, rtol=0.0)
    assert exact["r2_mean"].item() == pytest.approx(1.0, abs=1e-6)

    # Predicting the batch mean -> mse == target_var -> nmse == 1.0, r2 == 0.0.
    mean_pred = target.mean(dim=0, keepdim=True).expand_as(target)
    trivial = prediction_residuals(mean_pred, target, group_dim=1)
    torch.testing.assert_close(trivial["nmse_by_group"], torch.ones(G), atol=1e-5, rtol=1e-5)
    assert trivial["r2_mean"].item() == pytest.approx(0.0, abs=1e-5)

    # Controlled collapse vs healthy control at equally tiny raw MSE:
    # Collapsed representations have tiny scale + low variance, so raw MSE is tiny even though
    # predictor explains none of the variation (r2 <= 0) and emb_std collapses.
    collapsed_target = 1e-3 * torch.randn(B, G, D)
    collapsed_pred = collapsed_target.mean(dim=0, keepdim=True).expand_as(collapsed_target)
    healthy_target = torch.randn(B, G, D)
    healthy_pred = healthy_target + 1e-3 * torch.randn_like(healthy_target)

    c_res = prediction_residuals(collapsed_pred, collapsed_target)
    h_res = prediction_residuals(healthy_pred, healthy_target)
    c_diag = latent_diagnostics(collapsed_target)
    h_diag = latent_diagnostics(healthy_target)

    assert c_res["mse_mean"].item() < 1e-5 and h_res["mse_mean"].item() < 1e-5
    assert c_res["r2_mean"].item() < 0.05 and h_res["r2_mean"].item() > 0.99
    assert c_diag["emb_std"].item() < 1e-2 and h_diag["emb_std"].item() > 0.5

    with pytest.raises(ValueError, match="shapes differ"):
        prediction_residuals(target, target[:, :2])
    with pytest.raises(ValueError, match="group_dim"):
        prediction_residuals(target, target, group_dim=0)


def test_constant_group_makes_normalized_error_undefined() -> None:
    target = torch.tensor([[[-1.0], [2.0]], [[1.0], [2.0]]])
    res = prediction_residuals(target, target)
    assert res["mse_mean"] == 0
    torch.testing.assert_close(res["target_var_by_group"], torch.tensor([1.0, 0.0]))
    assert res["nmse_by_group"][0] == 0
    assert res["nmse_by_group"][1].isnan()
    assert res["nmse_mean"].isnan() and res["r2_mean"].isnan()


def test_gradient_norms_exact_l2_and_deduplication() -> None:
    lin1 = nn.Linear(2, 2, bias=False)
    lin2 = nn.Linear(2, 2, bias=False)
    frozen = nn.Linear(2, 2, bias=False)
    lin1.weight.grad = torch.tensor([[3.0, 0.0], [0.0, 4.0]])  # L2 = 5.0
    lin2.weight.grad = torch.tensor([[0.0, 12.0], [0.0, 0.0]])  # L2 = 12.0
    frozen.weight.grad = None

    norms = gradient_norms({"a": lin1, "b": lin2, "a_alias": lin1, "frozen": frozen})
    assert norms["a"] == pytest.approx(5.0, abs=1e-6)
    assert norms["b"] == pytest.approx(12.0, abs=1e-6)
    assert norms["frozen"] == 0.0
    # Shared parameter between "a" and "a_alias" is counted once: sqrt(5^2 + 12^2) = 13.0.
    assert norms["total"] == pytest.approx(13.0, abs=1e-6)


def test_step_profiler_and_transformer_cost_model() -> None:
    profiler = StepProfiler("cpu")
    with pytest.raises(ValueError, match="No stages"):
        profiler.limiting_stage()

    for _ in range(2):
        with profiler.stage("fast"):
            _ = torch.zeros(16)
    with profiler.stage("heavy"):
        x = torch.randn(64, 64)
        for _ in range(40):
            x = x @ x.T * 0.01

    summary = profiler.summary()
    assert set(summary) == {"fast", "heavy"}
    fast = summary["fast"]
    assert fast.calls == len(fast.samples_ms) == 2
    assert fast.mean_ms == sum(fast.samples_ms) / 2
    assert summary["heavy"].calls == 1
    assert profiler.limiting_stage() == "heavy"

    # Closed-form Transformer FLOPs check:
    # B=2, L=4, D=8, depth=1, mlp_ratio=4, K=1:
    # proj = 8 * 2 * 4 * 64 = 4096, attn = 4 * 2 * 16 * 8 = 1024, mlp = 16 * 2 * 4 * 64 = 8192 -> total = 13312.
    c1 = estimate_transformer_cost(2, 4, 8, depth=1, mlp_ratio=4.0, num_groups=1, bytes_per_elem=2)
    assert c1.forward_flops == pytest.approx(13312.0)
    assert c1.train_step_flops == pytest.approx(3.0 * 13312.0)
    assert c1.attn_flops_share == pytest.approx(1024.0 / 13312.0)

    # Scaling linearly in num_groups K and super-linearly in seq_len L.
    c4 = estimate_transformer_cost(2, 4, 8, depth=1, mlp_ratio=4.0, num_groups=4, bytes_per_elem=2)
    assert c4.forward_flops == pytest.approx(4.0 * c1.forward_flops)
    assert c4.activation_bytes == 4 * c1.activation_bytes

    c_long = estimate_transformer_cost(2, 8, 8, depth=1, mlp_ratio=4.0, num_groups=1, bytes_per_elem=2)
    assert c_long.attn_flops_share > c1.attn_flops_share
