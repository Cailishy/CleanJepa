"""Known-answer tests for CleanJepa 2.0 training diagnostics and cost analysis (Milestone 2)."""

from __future__ import annotations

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
from cleanjepa.cost import estimate_branch_attention_cost, estimate_plan_cost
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
