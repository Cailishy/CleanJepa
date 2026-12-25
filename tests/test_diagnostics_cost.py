"""Known-answer tests for CleanJepa 2.0 training diagnostics and cost analysis (Milestone 2)."""

from __future__ import annotations

import json
import math

import pytest
import torch
from torch import nn

from cleanjepa import (
    PredictionRelation,
    StepProfiler,
    estimate_transformer_cost,
    execute_branch_transformer,
    gradient_norms,
    latent_diagnostics,
    prediction_residuals,
)
from cleanjepa.cost import (
    BackendSelection,
    estimate_branch_attention_cost,
    estimate_plan_cost,
    select_shared_prefix_backend,
)
from cleanjepa.evaluation import RepresentationReport, diagnose_training_step, training_log_metrics
from cleanjepa.models.vit import TransformerBlock
from cleanjepa.relations import plan_execution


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
    assert gradient_norms({}) == {"total": 0.0}
    assert gradient_norms({"frozen": frozen}) == {"frozen": 0.0, "total": 0.0}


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


def test_branch_attention_cost_hand_computed_all_strategies() -> None:
    # B=2, C=4, M=2, K=3, D=8, depth=2, mlp_ratio=4.0, bytes_per_elem=2:
    # D^2 = 64, elems/token/layer = (7 + 4) * 8 = 88, mlp_elems/token = (1 + 4) * 8 = 40.
    B, C, M, K, D, depth = 2, 4, 2, 3, 8, 2

    loop_cost = estimate_branch_attention_cost(B, C, M, K, D, depth, strategy="loop")
    folded_cost = estimate_branch_attention_cost(B, C, M, K, D, depth, strategy="folded_batch")
    ref_folded = estimate_transformer_cost(B, C + M, D, depth, num_groups=K)
    assert loop_cost == folded_cost == ref_folded
    # Hand-computed: tokens/layer = 3 * 6 = 18; proj=36864, attn=13824, mlp=73728 -> 124416.
    assert folded_cost.forward_flops == pytest.approx(124416.0)
    assert folded_cost.train_step_flops == pytest.approx(3.0 * 124416.0)
    assert folded_cost.attn_flops_share == pytest.approx(13824.0 / 124416.0)

    # Skipping final-layer prefix MLP removes K * C = 12 token-MLPs per batch item:
    # d_mlp = 4 * 4 * 2 * 12 * 64 = 24576 FLOPs, d_act = 2 * 12 * 40 * 2 = 1920 bytes.
    folded_skip = estimate_branch_attention_cost(
        B, C, M, K, D, depth, strategy="folded_batch", skip_final_prefix_mlp=True
    )
    assert folded_skip.forward_flops == pytest.approx(124416.0 - 24576.0)
    assert folded_skip.activation_bytes == folded_cost.activation_bytes - 1920

    # Dense packed_masked: tokens/layer = C + K*M = 10, attn_pairs = 10^2 = 100.
    packed_cost = estimate_branch_attention_cost(B, C, M, K, D, depth, strategy="packed_masked")
    ref_packed = estimate_transformer_cost(B, C + K * M, D, depth, num_groups=1)
    assert packed_cost == ref_packed
    # proj=20480, attn=12800, mlp=40960 -> 74240.
    assert packed_cost.forward_flops == pytest.approx(74240.0)

    # True two-phase shared_prefix: tokens/layer = 10, attn_pairs = 4^2 + 3*(4*2 + 2^2) = 52.
    # proj=20480, attn = 4 * 2 * 52 * 8 * 2 = 6656, mlp=40960 -> 68096.
    shared_cost = estimate_branch_attention_cost(B, C, M, K, D, depth, strategy="shared_prefix")
    assert shared_cost.forward_flops == pytest.approx(68096.0)
    assert shared_cost.attn_flops_share == pytest.approx(6656.0 / 68096.0)
    assert shared_cost.activation_bytes == packed_cost.activation_bytes

    # Wasted attention FLOPs in packed_masked = K*C*M (upper-right) + K*(K-1)*M^2 (cross-branch).
    wasted_pairs = K * C * M + K * (K - 1) * M * M  # 24 + 24 = 48
    expected_wasted_flops = 4.0 * B * wasted_pairs * D * depth  # 6144.0
    assert packed_cost.forward_flops - shared_cost.forward_flops == pytest.approx(
        expected_wasted_flops
    )

    # Causal shared_prefix halves only the C^2 and M^2 triangles, keeping rectangular C*M intact:
    # attn_pairs = 0.5*16 + 3*(8 + 0.5*4) = 38 -> attn = 4 * 2 * 38 * 8 * 2 = 4864 -> fwd = 66304.
    shared_causal = estimate_branch_attention_cost(
        B, C, M, K, D, depth, strategy="shared_prefix", causal=True
    )
    assert shared_causal.forward_flops == pytest.approx(66304.0)
    assert shared_causal.attn_flops_share == pytest.approx(4864.0 / 66304.0)

    # shared_prefix + skip_final_prefix_mlp subtracts C = 4 prefix MLP tokens:
    # d_mlp = 4 * 4 * 2 * 4 * 64 = 8192 FLOPs, d_act = 2 * 4 * 40 * 2 = 640 bytes.
    shared_skip = estimate_branch_attention_cost(
        B, C, M, K, D, depth, strategy="shared_prefix", skip_final_prefix_mlp=True
    )
    assert shared_skip.forward_flops == pytest.approx(68096.0 - 8192.0)
    assert shared_skip.activation_bytes == shared_cost.activation_bytes - 640

    # Sanity identity: for K=1 and causal=True, shared_prefix and folded_batch are identical.
    c_sp1 = estimate_branch_attention_cost(B, C, M, 1, D, depth, strategy="shared_prefix", causal=True)
    c_fb1 = estimate_branch_attention_cost(B, C, M, 1, D, depth, strategy="folded_batch", causal=True)
    assert c_sp1 == c_fb1

    # Boundary validation.
    with pytest.raises(ValueError, match="strategy"):
        estimate_branch_attention_cost(B, C, M, K, D, depth, strategy="unknown")
    with pytest.raises(ValueError, match="prefix_len"):
        estimate_branch_attention_cost(B, -1, M, K, D, depth, strategy="shared_prefix")
    with pytest.raises(ValueError, match="must be >= 1"):
        estimate_branch_attention_cost(B, C, 0, K, D, depth, strategy="shared_prefix")
    with pytest.raises(ValueError, match="mlp_ratio"):
        estimate_branch_attention_cost(B, C, M, K, D, depth, strategy="shared_prefix", mlp_ratio=0.0)


def test_branch_attention_cost_scaling_and_crossover() -> None:
    # Regime 1 (large prefix C, modest M): shared_prefix < packed_masked < folded_batch.
    kw_large_c = dict(batch_size=8, prefix_len=196, branch_len=16, num_branches=4, dim=384, depth=6)
    sp_lg = estimate_branch_attention_cost(**kw_large_c, strategy="shared_prefix")
    pm_lg = estimate_branch_attention_cost(**kw_large_c, strategy="packed_masked")
    fb_lg = estimate_branch_attention_cost(**kw_large_c, strategy="folded_batch")
    assert sp_lg.forward_flops < pm_lg.forward_flops < fb_lg.forward_flops
    assert sp_lg.activation_bytes < fb_lg.activation_bytes

    # Regime 2 (crossover: small prefix C, large branches M, high K):
    # Wasted K(K-1)M^2 cross-branch tiles make packed_masked WORSE than folded_batch,
    # while true two-phase shared_prefix beats both.
    kw_small_c = dict(batch_size=8, prefix_len=4, branch_len=64, num_branches=8, dim=64, depth=4)
    sp_sm = estimate_branch_attention_cost(**kw_small_c, strategy="shared_prefix")
    pm_sm = estimate_branch_attention_cost(**kw_small_c, strategy="packed_masked")
    fb_sm = estimate_branch_attention_cost(**kw_small_c, strategy="folded_batch")
    assert pm_sm.forward_flops > fb_sm.forward_flops
    assert sp_sm.forward_flops < fb_sm.forward_flops < pm_sm.forward_flops

    # Regime 3 (zero prefix C=0): shared_prefix matches folded_batch and still beats packed_masked.
    kw_zero_c = dict(batch_size=4, prefix_len=0, branch_len=16, num_branches=4, dim=64, depth=2)
    sp_z = estimate_branch_attention_cost(**kw_zero_c, strategy="shared_prefix")
    fb_z = estimate_branch_attention_cost(**kw_zero_c, strategy="folded_batch")
    pm_z = estimate_branch_attention_cost(**kw_zero_c, strategy="packed_masked")
    assert sp_z == fb_z
    assert sp_z.forward_flops < pm_z.forward_flops


def test_estimate_plan_cost_tracks_execution_plan() -> None:
    B, C, M, K, D, depth = 4, 32, 8, 4, 64, 3
    ctx_idx = torch.arange(B * C).reshape(B, C)
    tgt_idx = [torch.arange(k * B * M, (k + 1) * B * M).reshape(B, M) for k in range(K)]

    (plan_iso,) = plan_execution([
        PredictionRelation(f"p_{k}", "ctx", "tgt", ctx_idx, tgt_idx[k], visibility="isolated")
        for k in range(K)
    ])
    (plan_ijepa,) = plan_execution([
        PredictionRelation(
            f"i_{k}", "ctx", "tgt", ctx_idx, tgt_idx[k],
            visibility="isolated", context_reads_target=True,
        )
        for k in range(K)
    ])
    (plan_causal,) = plan_execution([
        PredictionRelation(f"c_{k}", "hist", "fut", condition=torch.randn(B, M, 2), visibility="causal")
        for k in range(K)
    ])
    (plan_joint,) = plan_execution([
        PredictionRelation(f"j_{k}", "ctx", "tgt", ctx_idx, tgt_idx[k], visibility="full")
        for k in range(K)
    ])

    shape = dict(batch_size=B, prefix_len=C, branch_len=M, dim=D, depth=depth)
    assert estimate_plan_cost(plan_iso, **shape) == estimate_branch_attention_cost(
        B, C, M, K, D, depth, strategy="shared_prefix", causal=False, skip_final_prefix_mlp=True
    )
    assert estimate_plan_cost(plan_ijepa, **shape) == estimate_branch_attention_cost(
        B, C, M, K, D, depth, strategy="folded_batch", causal=False, skip_final_prefix_mlp=True
    )
    assert estimate_plan_cost(plan_causal, **shape) == estimate_branch_attention_cost(
        B, C, M, K, D, depth, strategy="shared_prefix", causal=True, skip_final_prefix_mlp=True
    )
    assert estimate_plan_cost(plan_joint, **shape) == estimate_branch_attention_cost(
        B, C, M, K, D, depth, strategy="packed_masked", causal=False, skip_final_prefix_mlp=True
    )

    with pytest.raises(TypeError, match="ExecutionPlan"):
        estimate_plan_cost("not_a_plan", **shape)  # type: ignore[arg-type]


def test_estimate_plan_cost_3d_targets_separate_sources_and_validation() -> None:
    B, C, K, M, D, depth = 1, 3, 4, 2, 16, 2
    ctx = torch.arange(C).reshape(B, C)
    tgt_3d = torch.arange(K * M).reshape(B, K, M)
    tgt_2d = torch.arange(M).reshape(B, M)
    shape = dict(batch_size=B, prefix_len=C, branch_len=M, dim=D, depth=depth)

    # Single 3D (B, K, M), grouped 3D (B*R, K), and separate-source 2D (B*R, 1) known answers.
    modes = [
        ("isolated", False, "shared_prefix", False, 129152.0, 103168.0),
        ("causal", False, "shared_prefix", True, 127552.0, 101504.0),
        ("isolated", True, "folded_batch", False, 209408.0, 104704.0),
        ("full", True, "packed_masked", False, 138368.0, 104704.0),
    ]
    for vis, crt, strat, is_causal, flops_3d, flops_2d_sep in modes:
        kw = dict(visibility=vis, context_reads_target=crt)
        ref_kw = dict(strategy=strat, causal=is_causal, skip_final_prefix_mlp=True)
        (p_one,) = plan_execution([PredictionRelation("s", "ctx", "tgt", ctx, tgt_3d, **kw)])
        c_one = estimate_plan_cost(p_one, **shape)
        assert c_one == estimate_branch_attention_cost(B, C, M, K, D, depth, **ref_kw)
        assert c_one.forward_flops == pytest.approx(flops_3d)

        for srcs in ((ctx, ctx), (ctx.clone(), ctx.clone())):
            p_grp = plan_execution([
                PredictionRelation(f"g{i}", "ctx", "tgt", s, tgt_3d, **kw)
                for i, s in enumerate(srcs)
            ])
            assert len(p_grp) == 2
            assert all(estimate_plan_cost(p, **shape) == c_one for p in p_grp)

        (p_sep,) = plan_execution([
            PredictionRelation(f"d{i}", "ctx", "tgt", ctx.clone(), tgt_2d, **kw) for i in range(2)
        ])
        c_sep = estimate_plan_cost(p_sep, **shape)
        assert c_sep == estimate_branch_attention_cost(B * 2, C, M, 1, D, depth, **ref_kw)
        assert c_sep.forward_flops == pytest.approx(flops_2d_sep)

    # Dimension cross-checks against present indices on the first relation.
    (p3d,) = plan_execution([PredictionRelation("p3", "ctx", "tgt", None, tgt_3d)])
    (p2d,) = plan_execution([PredictionRelation("p2", "ctx", "tgt", ctx, tgt_2d)])
    (p4d,) = plan_execution([
        PredictionRelation("p4", "ctx", "tgt", ctx, torch.zeros(B, 1, K, M, dtype=torch.long))
    ])
    for plan_bad, bad_kw, match in [
        (p2d, {"batch_size": B + 1}, "source_indices"),
        (p2d, {"prefix_len": C + 1}, "source_indices"),
        (p2d, {"branch_len": M + 1}, "target_indices"),
        (p3d, {"batch_size": B + 1}, "target_indices"),
        (p3d, {"branch_len": M + 1}, "target_indices"),
        (p4d, {}, "target_indices"),
    ]:
        with pytest.raises(ValueError, match=match):
            estimate_plan_cost(plan_bad, **{**shape, **bad_kw})
    empty_plan = type(p2d)((), "single", "isolated", False, False, False, False, False, True, None)
    with pytest.raises(ValueError, match="relations"):
        estimate_plan_cost(empty_plan, **shape)


@pytest.mark.parametrize(
    ("visibility", "context_reads_target"),
    [
        ("isolated", False),
        ("causal", False),
        ("isolated", True),
        ("full", True),
    ],
)
def test_execute_branch_transformer_plan_validation_and_3d_targets(
    visibility: str,
    context_reads_target: bool,
) -> None:
    torch.manual_seed(0)
    B, C, K, M, D = 2, 3, 3, 2, 8
    blocks = [TransformerBlock(D, heads=2, mlp_ratio=2.0)]
    prefix = torch.randn(B, C, D)
    branches = torch.randn(B, K, M, D)
    source_indices = torch.arange(B * C).reshape(B, C)
    target_indices_2d = torch.arange(B * M).reshape(B, M)
    target_indices_3d = torch.arange(B * K * M).reshape(B, K, M)

    expected = execute_branch_transformer(
        blocks,
        prefix,
        branches,
        visibility=visibility,
        context_reads_target=context_reads_target,
    )

    (plan_3d,) = plan_execution(
        [
            PredictionRelation(
                "rel_3d",
                "ctx",
                "tgt",
                source_indices=source_indices,
                target_indices=target_indices_3d,
                visibility=visibility,
                context_reads_target=context_reads_target,
            )
        ]
    )
    (plan_2d,) = plan_execution(
        [
            PredictionRelation(
                f"rel_2d_{k}",
                "ctx",
                "tgt",
                source_indices=source_indices,
                target_indices=target_indices_2d,
                visibility=visibility,
                context_reads_target=context_reads_target,
            )
            for k in range(K)
        ]
    )
    for plan in (plan_3d, plan_2d):
        actual = execute_branch_transformer(blocks, prefix, branches, plan=plan)
        torch.testing.assert_close(actual, expected)
        with pytest.raises(ValueError, match="K="):
            execute_branch_transformer(blocks, prefix, branches[:, :2], plan=plan)

    (plan_distinct_sources,) = plan_execution(
        [
            PredictionRelation(
                f"distinct_{k}",
                "ctx",
                "tgt",
                source_indices=source_indices.clone(),
                target_indices=target_indices_2d,
                visibility=visibility,
                context_reads_target=context_reads_target,
            )
            for k in range(K)
        ]
    )
    with pytest.raises(ValueError, match="separately"):
        execute_branch_transformer(blocks, prefix, branches, plan=plan_distinct_sources)

    with pytest.raises(ValueError, match="source_indices"):
        execute_branch_transformer(blocks, prefix[:1], branches[:1], plan=plan_3d)
    with pytest.raises(ValueError, match="source_indices"):
        execute_branch_transformer(blocks, prefix[:, :2], branches, plan=plan_3d)
    with pytest.raises(ValueError, match="target_indices"):
        execute_branch_transformer(blocks, prefix, branches[:, :, :1], plan=plan_3d)


def test_select_shared_prefix_backend_hand_computed_and_sweeps() -> None:
    # Hand-computed small I-JEPA-like shape: B=8, C=196, M=16, K=4, D=384, H=6 (head_dim=64).
    # packed = (196 + 64)^2 = 67600; split = 196^2 + 4*(196*16 + 16^2) = 51984;
    # kv_expansion_bytes = 2 * 8 * 4 * 196 * 384 * 2 = 9633792.
    sel = select_shared_prefix_backend(
        8, 196, 16, 4, 384, 6, is_cuda=True, has_triton=True, grad_enabled=False
    )
    assert isinstance(sel, BackendSelection)
    assert sel.backend == "packed"
    assert sel.reason == "small_packed_zero_expansion"
    assert sel.packed_attn_pairs == pytest.approx(67600.0)
    assert sel.split_attn_pairs == pytest.approx(51984.0)
    assert sel.packed_overhead_ratio == pytest.approx(67600.0 / 51984.0)
    assert sel.kv_expansion_bytes == 9633792

    # Sequence-length threshold boundary: C + K*M = 2592 stays packed; 2593 leaves packed.
    at_limit = select_shared_prefix_backend(
        2, 1568, 256, 4, 256, 4, is_cuda=True, has_triton=True, grad_enabled=False
    )
    assert at_limit.packed_attn_pairs == pytest.approx(6718464.0)
    assert at_limit.split_attn_pairs == pytest.approx(4326400.0)
    assert at_limit.packed_overhead_ratio == pytest.approx(6718464.0 / 4326400.0)
    assert at_limit.backend == "packed" and at_limit.reason == "small_packed_zero_expansion"

    over_limit = select_shared_prefix_backend(
        2, 1569, 256, 4, 256, 4, is_cuda=True, has_triton=True, grad_enabled=False
    )
    assert over_limit.backend == "triton" and over_limit.reason == "large_seq_triton_zero_expansion"

    # Sweep K (B=4, C=64, M=32, D=256, H=4 fixed): ratio and KV expansion grow monotonically;
    # K=8 stays packed (ratio 3.57x <= 4.0x) while K=10 crosses 4.0x (4.24x) to split SDPA.
    k_results = [select_shared_prefix_backend(4, 64, 32, k, 256, 4) for k in (2, 8, 10, 16)]
    assert [r.backend for r in k_results] == ["packed", "packed", "sdpa", "sdpa"]
    assert all(
        a.packed_overhead_ratio < b.packed_overhead_ratio
        for a, b in zip(k_results[:-1], k_results[1:], strict=True)
    )
    assert all(
        a.kv_expansion_bytes < b.kv_expansion_bytes
        for a, b in zip(k_results[:-1], k_results[1:], strict=True)
    )

    # Sweep M (B=4, C=32, K=8, D=256, H=4 fixed): overhead ratio > 4.0 switches off packed even
    # when C + K*M <= 2592.
    m_small = select_shared_prefix_backend(4, 32, 4, 8, 256, 4)
    assert m_small.packed_attn_pairs == pytest.approx(4096.0)
    assert m_small.split_attn_pairs == pytest.approx(2176.0)
    assert m_small.backend == "packed" and m_small.reason == "small_packed_zero_expansion"

    m_large = select_shared_prefix_backend(4, 32, 32, 8, 256, 4)
    assert m_large.packed_attn_pairs == pytest.approx(82944.0)
    assert m_large.split_attn_pairs == pytest.approx(17408.0)
    assert m_large.packed_overhead_ratio == pytest.approx(82944.0 / 17408.0)
    assert m_large.backend == "sdpa" and m_large.reason == "large_seq_split_sdpa"

    # Sweep C (B=4, M=32, K=8, D=256, H=4 fixed): tiny C -> high ratio ("sdpa"), medium C ->
    # "packed", large C -> seq > 2592 ("sdpa").
    c_tiny = select_shared_prefix_backend(4, 4, 32, 8, 256, 4)
    c_mid = select_shared_prefix_backend(4, 256, 32, 8, 256, 4)
    c_big = select_shared_prefix_backend(4, 2400, 32, 8, 256, 4)
    assert (c_tiny.backend, c_mid.backend, c_big.backend) == ("sdpa", "packed", "sdpa")

    # Causal attention halves prefix/branch self-attention in split_pairs, raising overhead ratio
    # and flipping C=64, M=40, K=6 from packed (3.18x) to split (4.16x).
    non_causal = select_shared_prefix_backend(4, 64, 40, 6, 256, 4, causal=False)
    causal_sel = select_shared_prefix_backend(4, 64, 40, 6, 256, 4, causal=True)
    assert non_causal.split_attn_pairs == pytest.approx(29056.0)
    assert causal_sel.split_attn_pairs == pytest.approx(22208.0)
    assert non_causal.backend == "packed" and causal_sel.backend == "sdpa"


def test_select_shared_prefix_backend_triton_budget_degenerate_and_validation() -> None:
    # Large sequence (C + K*M = 3072 > 2592): check Triton eligibility flags and head_dim support.
    base = dict(batch_size=4, prefix_len=2048, branch_len=256, num_branches=4, dim=512, num_heads=8)
    for hd in (16, 32, 64, 128):
        sel = select_shared_prefix_backend(
            4, 2048, 256, 4, hd * 4, 4, is_cuda=True, has_triton=True, grad_enabled=False
        )
        assert sel.backend == "triton" and sel.reason == "large_seq_triton_zero_expansion"

    for bad_hd in (8, 48, 96, 256):
        sel = select_shared_prefix_backend(
            4, 2048, 256, 4, bad_hd * 4, 4, is_cuda=True, has_triton=True, grad_enabled=False
        )
        assert sel.backend == "sdpa" and sel.reason == "large_seq_split_sdpa"

    # float64 (bytes_per_elem=8) must reject Triton under both no_grad and tight memory budgets.
    for bpe in (2, 4):
        assert select_shared_prefix_backend(
            **base, is_cuda=True, has_triton=True, grad_enabled=False, bytes_per_elem=bpe
        ).backend == "triton"
    fp64_sel = select_shared_prefix_backend(
        **base, is_cuda=True, has_triton=True, grad_enabled=False, bytes_per_elem=8
    )
    assert fp64_sel.backend == "sdpa" and fp64_sel.reason == "large_seq_split_sdpa"
    fp64_budget = select_shared_prefix_backend(
        **base,
        is_cuda=True,
        has_triton=True,
        grad_enabled=False,
        bytes_per_elem=8,
        memory_budget_bytes=1,
    )
    assert fp64_budget.backend == "packed" and fp64_budget.reason == "memory_budget_packed"

    # Under autograd with ample VRAM (kv_expansion < 512 MiB), split SDPA wins over Triton;
    # at >= 512 MiB KV expansion, Triton wins when has_triton_backward=True.
    assert select_shared_prefix_backend(
        **base, is_cuda=True, has_triton=True, grad_enabled=True, has_triton_backward=False
    ).backend == "sdpa"
    assert select_shared_prefix_backend(
        **base, is_cuda=True, has_triton=True, grad_enabled=True, has_triton_backward=True
    ).backend == "sdpa"

    below_512m = select_shared_prefix_backend(
        31, 2048, 256, 4, 512, 8, is_cuda=True, has_triton=True,
        grad_enabled=True, has_triton_backward=True,
    )
    assert below_512m.kv_expansion_bytes == 31 * 16 * 1024 * 1024
    assert below_512m.backend == "sdpa" and below_512m.reason == "large_seq_split_sdpa"

    at_512m = select_shared_prefix_backend(
        32, 2048, 256, 4, 512, 8, is_cuda=True, has_triton=True,
        grad_enabled=True, has_triton_backward=True,
    )
    assert at_512m.kv_expansion_bytes == 512 * 1024 * 1024
    assert at_512m.backend == "triton" and at_512m.reason == "large_seq_triton_zero_expansion"

    assert select_shared_prefix_backend(
        32, 2048, 256, 4, 512, 8, is_cuda=True, has_triton=True,
        grad_enabled=True, has_triton_backward=False,
    ).backend == "sdpa"
    assert select_shared_prefix_backend(
        32, 2048, 256, 4, 512, 8, is_cuda=True, has_triton=True,
        grad_enabled=True, has_triton_backward=True, bytes_per_elem=8,
    ).backend == "sdpa"

    assert select_shared_prefix_backend(
        **base, is_cuda=False, has_triton=True, grad_enabled=False
    ).backend == "sdpa"
    assert select_shared_prefix_backend(
        **base, is_cuda=True, has_triton=False, grad_enabled=False
    ).backend == "sdpa"

    # Memory budget enforcement: kv_expansion_bytes = 2 * 4 * 4 * 2048 * 512 * 2 = 67108864.
    kv_bytes = 2 * 4 * 4 * 2048 * 512 * 2
    at_budget = select_shared_prefix_backend(
        **base, is_cuda=True, has_triton=True, grad_enabled=True, memory_budget_bytes=kv_bytes
    )
    assert at_budget.kv_expansion_bytes == kv_bytes
    assert at_budget.backend == "sdpa" and at_budget.reason == "large_seq_split_sdpa"

    over_budget_packed = select_shared_prefix_backend(
        **base, is_cuda=True, has_triton=True, grad_enabled=True, memory_budget_bytes=kv_bytes - 1
    )
    assert over_budget_packed.backend == "packed"
    assert over_budget_packed.reason == "memory_budget_packed"

    over_budget_triton = select_shared_prefix_backend(
        **base,
        is_cuda=True,
        has_triton=True,
        grad_enabled=True,
        has_triton_backward=True,
        memory_budget_bytes=kv_bytes - 1,
    )
    assert over_budget_triton.backend == "triton"
    assert over_budget_triton.reason == "memory_budget_triton"

    # Degenerate shapes always fall back to "sdpa" with reason "degenerate_shape".
    for shape in (
        (0, 32, 16, 4, 64, 4),
        (4, 0, 16, 4, 64, 4),
        (4, 32, 0, 4, 64, 4),
        (4, 32, 16, 0, 64, 4),
        (4, 32, 16, 1, 64, 4),
        (0, 0, 0, 0, 64, 4),
    ):
        deg = select_shared_prefix_backend(
            *shape, is_cuda=True, has_triton=True, grad_enabled=False, memory_budget_bytes=1
        )
        assert deg.backend == "sdpa" and deg.reason == "degenerate_shape"

    # Boundary validation errors name the offending field.
    for args, kwargs, match in (
        ((-1, 4, 4, 2, 16, 2), {}, "batch_size"),
        ((2, -1, 4, 2, 16, 2), {}, "prefix_len"),
        ((2, 4, -1, 2, 16, 2), {}, "branch_len"),
        ((2, 4, 4, -1, 16, 2), {}, "num_branches"),
        ((2, 4, 4, 2, 0, 2), {}, "dim"),
        ((2, 4, 4, 2, 16, 0), {}, "num_heads"),
        ((2, 4, 4, 2, 18, 4), {}, "divisible"),
        ((2, 4, 4, 2, 16, 2), {"bytes_per_elem": 0}, "bytes_per_elem"),
        ((2, 4, 4, 2, 16, 2), {"memory_budget_bytes": 0}, "memory_budget_bytes"),
    ):
        with pytest.raises(ValueError, match=match):
            select_shared_prefix_backend(*args, **kwargs)


def test_training_log_metrics_preserves_std_floor_and_flags_collapse() -> None:
    emb = torch.ones(8, 4)
    basic = training_log_metrics(emb, None)
    assert basic["emb_std"] == pytest.approx(1e-3)
    logged = training_log_metrics(emb, StepProfiler())
    report = logged.pop("diagnostics")
    assert logged == basic
    assert report["warnings"] == ["low_rank", "low_variance"]
    assert report["top1_energy"] == 0.0
    assert report["isotropy"] == 0.0


def test_diagnose_training_step_collapse_controls_and_healthy_report() -> None:
    torch.manual_seed(0)

    # 1. Constant-target collapse: tiny raw MSE, NaN NMSE/R2, explicit "constant_target" warning.
    healthy_emb = torch.randn(128, 16)
    const_target = torch.full((32, 3, 16), 2.5)
    const_pred = const_target + 1e-6 * torch.randn_like(const_target)
    const_rep = diagnose_training_step(healthy_emb, pred=const_pred, target=const_target)
    assert isinstance(const_rep, RepresentationReport)
    assert const_rep.pred_mse is not None and const_rep.pred_mse < 1e-10
    assert const_rep.target_var == pytest.approx(0.0, abs=1e-12)
    assert const_rep.nmse is not None and math.isnan(const_rep.nmse)
    assert const_rep.r2 is not None and math.isnan(const_rep.r2)
    assert "constant_target" in const_rep.warnings
    assert "high_nmse" not in const_rep.warnings
    assert "low_rank" not in const_rep.warnings
    assert "low_variance" not in const_rep.warnings

    # 1b. Small-scale varying targets (std=5e-3 -> target_var=2.5e-5 > 1e-8) must NOT trigger
    # "constant_target" (regression for std vs variance unit mismatch).
    small_base = torch.randn(32, 3, 16)
    small_base = small_base - small_base.mean(dim=0, keepdim=True)
    small_target = small_base / small_base.std(dim=0, unbiased=False, keepdim=True) * 5e-3
    small_pred = small_target + 1e-4 * torch.randn_like(small_target)
    small_rep = diagnose_training_step(healthy_emb, pred=small_pred, target=small_target)
    assert small_rep.target_var == pytest.approx(2.5e-5, rel=1e-4)
    assert small_rep.nmse is not None and not math.isnan(small_rep.nmse)
    assert "constant_target" not in small_rep.warnings

    # 2. Constant embeddings trigger both "low_rank" and "low_variance".
    zero_var_rep = diagnose_training_step(torch.full((32, 8), 3.0))
    assert zero_var_rep.emb_std == pytest.approx(0.0, abs=1e-12)
    assert zero_var_rep.effective_rank == pytest.approx(1.0, abs=1e-5)
    assert "low_rank" in zero_var_rep.warnings and "low_variance" in zero_var_rep.warnings

    # 3. Rank-1 collapse with unit per-dim std: std looks healthy, low_rank & isotropy catch it.
    rank1_emb = torch.randn(128, 1) @ torch.ones(1, 8)
    rank1_rep = diagnose_training_step(rank1_emb)
    assert rank1_rep.emb_std > 0.5 and rank1_rep.emb_min_std > 0.5
    assert rank1_rep.effective_rank == pytest.approx(1.0, abs=1e-4)
    assert rank1_rep.top1_energy == pytest.approx(1.0, abs=1e-5)
    assert rank1_rep.isotropy < 1e-5
    assert rank1_rep.warnings == ("low_rank",)

    # 4. Vanishing gradient and high-NMSE (mean predictor) warnings.
    frozen = nn.Linear(4, 4, bias=False)
    frozen.weight.grad = torch.zeros_like(frozen.weight)
    var_target = torch.randn(32, 3, 16)
    mean_pred = var_target.mean(dim=0, keepdim=True).expand_as(var_target)
    bad_rep = diagnose_training_step(
        healthy_emb, pred=mean_pred, target=var_target, modules={"frozen": frozen}
    )
    assert bad_rep.nmse == pytest.approx(1.0, abs=1e-5)
    assert bad_rep.r2 == pytest.approx(0.0, abs=1e-5)
    assert "vanishing_grad" in bad_rep.warnings and "high_nmse" in bad_rep.warnings

    # 5. Healthy control with grads, profiler, empty profiler, and JSON-serializable to_dict().
    lin = nn.Linear(2, 2, bias=False)
    lin.weight.grad = torch.tensor([[3.0, 0.0], [0.0, 4.0]])
    profiler = StepProfiler("cpu")
    with profiler.stage("fast"):
        _ = torch.zeros(16)
    with profiler.stage("heavy"):
        x = torch.randn(64, 64)
        for _ in range(40):
            x = x @ x.T * 0.01

    good_pred = var_target + 0.05 * torch.randn_like(var_target)
    healthy = diagnose_training_step(
        healthy_emb,
        pred=good_pred,
        target=var_target,
        modules={"enc": lin},
        profiler=profiler,
    )
    assert healthy.warnings == ()
    assert healthy.effective_rank > 10.0
    assert healthy.emb_std > 0.5 and healthy.isotropy > 0.2
    assert healthy.nmse is not None and healthy.nmse < 0.05
    assert healthy.r2 is not None and healthy.r2 > 0.95
    assert healthy.grad_norms == {"enc": pytest.approx(5.0), "total": pytest.approx(5.0)}
    assert healthy.limiting_stage == "heavy"
    assert healthy.stage_ms is not None and set(healthy.stage_ms) == {"fast", "heavy"}
    assert healthy.peak_mib == {"fast": None, "heavy": None}

    as_dict = healthy.to_dict()
    encoded = json.dumps(as_dict)
    decoded = json.loads(encoded)
    assert decoded["limiting_stage"] == "heavy"
    assert decoded["warnings"] == []
    assert decoded["grad_norms"]["total"] == pytest.approx(5.0)
    # Mutating to_dict() output must not mutate the frozen report.
    as_dict["grad_norms"]["total"] = -1.0  # type: ignore[index]
    assert healthy.grad_norms["total"] == pytest.approx(5.0)

    # Empty profiler leaves timing fields None instead of raising.
    empty_prof_rep = diagnose_training_step(healthy_emb, profiler=StepProfiler("cpu"))
    assert empty_prof_rep.stage_ms is None
    assert empty_prof_rep.peak_mib is None
    assert empty_prof_rep.limiting_stage is None

    # Validation: pred and target must be paired, and thresholds must be non-negative.
    with pytest.raises(ValueError, match="pred and target"):
        diagnose_training_step(healthy_emb, pred=good_pred)
    with pytest.raises(ValueError, match="pred and target"):
        diagnose_training_step(healthy_emb, target=var_target)
    with pytest.raises(ValueError, match="rank_collapse_threshold"):
        diagnose_training_step(healthy_emb, rank_collapse_threshold=-1.0)
    with pytest.raises(ValueError, match="var_collapse_threshold"):
        diagnose_training_step(healthy_emb, var_collapse_threshold=-1e-4)
    with pytest.raises(ValueError, match="grad_vanish_threshold"):
        diagnose_training_step(healthy_emb, grad_vanish_threshold=-1e-7)


def test_diagnose_training_step_zero_side_effects() -> None:
    def _run_loop(run_diagnostics: bool) -> tuple[
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[bool],
        torch.Tensor,
        torch.Tensor,
    ]:
        torch.manual_seed(1234)
        model = nn.Sequential(
            nn.Linear(8, 16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(16, 8),
        )
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        gen = torch.Generator().manual_seed(99)
        batches = [
            (torch.randn(16, 8, generator=gen), torch.randn(16, 8, generator=gen))
            for _ in range(4)
        ]

        last_grads: list[torch.Tensor] = []
        for x, y in batches[:3]:
            opt.zero_grad(set_to_none=True)
            profiler = StepProfiler("cpu")
            with profiler.stage("forward"):
                out = model(x)
            loss = (out - y).square().mean()
            loss.backward()
            if run_diagnostics:
                rep = diagnose_training_step(
                    out,
                    pred=out.reshape(16, 2, 4),
                    target=y.reshape(16, 2, 4),
                    modules={"model": model},
                    profiler=profiler,
                )
                assert rep.limiting_stage == "forward"
            last_grads = [
                p.grad.detach().clone() for p in model.parameters() if p.grad is not None
            ]
            opt.step()

        rng_state = torch.get_rng_state().clone()
        next_x, next_y = batches[3]
        next_loss = (model(next_x) - next_y).square().mean().detach().clone()
        params = [p.detach().clone() for p in model.parameters()]
        buffers = [b.detach().clone() for b in model.buffers()]
        modes = [m.training for m in model.modules()]
        return params, buffers, last_grads, modes, rng_state, next_loss

    params_a, buffers_a, grads_a, modes_a, rng_a, loss_a = _run_loop(False)
    params_b, buffers_b, grads_b, modes_b, rng_b, loss_b = _run_loop(True)

    assert modes_a == modes_b
    assert all(torch.equal(a, b) for a, b in zip(params_a, params_b, strict=True))
    assert all(torch.equal(a, b) for a, b in zip(buffers_a, buffers_b, strict=True))
    assert all(torch.equal(a, b) for a, b in zip(grads_a, grads_b, strict=True))
    assert torch.equal(rng_a, rng_b)
    assert torch.equal(loss_a, loss_b)
