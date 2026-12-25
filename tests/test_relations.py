"""Known-answer tests for CleanJepa 2.0 prediction relations, graphs, visibility, and equivalence."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from cleanjepa import (
    EMAEncoder,
    JEPAWorldModel,
    MaskedPredictor,
    PredictionGraph,
    PredictionRelation,
    SIGReg,
    ViTEncoder,
    check_step_equivalence,
    check_visibility,
    visibility_attention_mask,
)
from cleanjepa.primitives import encode_once_and_gather
from cleanjepa.relations import ExecutionPlan, ReusePlan, analyze_reuse, plan_execution


def test_prediction_relation_and_graph_validation_and_grouping() -> None:
    ctx = torch.tensor([[0, 1, 2], [3, 4, 5]])
    t0 = torch.tensor([[6, 7], [8, 9]])
    t1 = torch.tensor([[10, 11], [12, 13]])
    t_var = torch.tensor([[10, 11, 12], [13, 14, 15]])

    r0 = PredictionRelation("b0", "ctx", "tgt", ctx, t0, group="targets", visibility="isolated")
    # Equal shapes make batching candidates even when the context positions differ.
    r1 = PredictionRelation("b1", "ctx", "tgt", ctx + 1, t1, group="targets", visibility="isolated")
    r_diff_len = PredictionRelation("b2", "ctx", "tgt", ctx, t_var, group="targets", visibility="isolated")
    r_joint = PredictionRelation("b3", "ctx", "tgt", ctx, t0, group="targets", visibility="full")

    graph = PredictionGraph((r0, r1, r_diff_len, r_joint))
    assert graph.nodes() == ("ctx", "tgt")
    assert graph.by_name("b1") is r1
    groups = graph.batch_groups()
    assert [[r.name for r in g] for g in groups] == [["b0", "b1"], ["b2"], ["b3"]]

    with pytest.raises(KeyError, match="missing"):
        graph.by_name("missing")
    with pytest.raises(ValueError, match="visibility"):
        PredictionRelation("bad", "a", "b", visibility="invalid")
    with pytest.raises(TypeError, match="integer tensor"):
        PredictionRelation("bad_idx", "a", "b", source_indices=torch.zeros(2, 3))
    with pytest.raises(ValueError, match="at least 2 dims"):
        PredictionRelation("bad_1d", "a", "b", source_indices=torch.tensor([0, 1]))
    with pytest.raises(ValueError, match="Duplicate relation name"):
        PredictionGraph((r0, r0))
    with pytest.raises(ValueError, match="at least one"):
        PredictionGraph(())


def test_prediction_relation_context_reads_target_and_stat_axes_validation() -> None:
    ctx = torch.tensor([[0, 1], [2, 3]])
    tgt = torch.tensor([[4, 5], [6, 7]])

    # Default resolution of context_reads_target from visibility.
    assert PredictionRelation("f", "ctx", "tgt", visibility="full").context_reads_target is True
    assert PredictionRelation("i", "ctx", "tgt", visibility="isolated").context_reads_target is False
    assert PredictionRelation("c", "ctx", "tgt", visibility="causal").context_reads_target is False

    # Isolated supports both False (prefix-isolated) and True (bidirectional per-block I-JEPA).
    r_prefix = PredictionRelation(
        "iso_prefix", "ctx", "tgt", ctx, tgt, visibility="isolated", context_reads_target=False
    )
    r_bidir = PredictionRelation(
        "iso_bidir", "ctx", "tgt", ctx, tgt, visibility="isolated", context_reads_target=True
    )
    r_stat0 = PredictionRelation(
        "stat0", "ctx", "tgt", ctx, tgt, visibility="isolated", stat_axes=(0,)
    )
    r_stat01 = PredictionRelation(
        "stat01", "ctx", "tgt", ctx, tgt, visibility="isolated", stat_axes=(0, 1)
    )
    assert r_prefix.context_reads_target is False
    assert r_bidir.context_reads_target is True
    assert r_stat0.stat_axes == (0,)
    assert r_stat01.stat_axes == (0, 1)

    # batch_groups separates differing context_reads_target and differing stat_axes.
    graph = PredictionGraph((r_prefix, r_bidir, r_stat0, r_stat01))
    assert [[r.name for r in g] for g in graph.batch_groups()] == [
        ["iso_prefix"],
        ["iso_bidir"],
        ["stat0"],
        ["stat01"],
    ]

    # Invalid visibility / context_reads_target combinations and types.
    with pytest.raises(ValueError, match="visibility='full'"):
        PredictionRelation("bad_full", "a", "b", visibility="full", context_reads_target=False)
    with pytest.raises(ValueError, match="visibility='causal'"):
        PredictionRelation("bad_causal", "a", "b", visibility="causal", context_reads_target=True)
    with pytest.raises(TypeError, match="context_reads_target"):
        PredictionRelation("bad_crt", "a", "b", visibility="isolated", context_reads_target=1)  # type: ignore[arg-type]

    # Invalid stat_axes boundaries.
    with pytest.raises(TypeError, match="tuple of ints"):
        PredictionRelation("bad_list", "a", "b", stat_axes=[0])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        PredictionRelation("bad_empty", "a", "b", stat_axes=())
    with pytest.raises(TypeError, match="must be ints"):
        PredictionRelation("bad_bool", "a", "b", stat_axes=(True,))
    with pytest.raises(ValueError, match="unique"):
        PredictionRelation("bad_dup", "a", "b", stat_axes=(0, 0))


def test_plan_execution_four_jepa_patterns_and_edge_cases() -> None:
    B, C, M, K = 2, 4, 2, 3
    ctx_idx = torch.arange(B * C).reshape(B, C)
    tgt_idx = [torch.arange(k * B * M, (k + 1) * B * M).reshape(B, M) for k in range(K)]

    # 1. I-JEPA bidirectional-isolated: context reads its own target block -> cannot share prefix.
    ijepa_rels = [
        PredictionRelation(
            f"ijepa_{k}", "ctx", "tgt", ctx_idx, tgt_idx[k],
            group="targets", visibility="isolated", context_reads_target=True,
        )
        for k in range(K)
    ]
    (ijepa_plan,) = plan_execution(ijepa_rels)
    assert ijepa_plan == ExecutionPlan(
        relations=tuple(ijepa_rels),
        strategy="folded_batch",
        visibility="isolated",
        context_reads_target=True,
        can_share_prefix=False,
        can_skip_final_prefix_mlp=True,
        causal_prefix=False,
        causal_branches=False,
        stop_gradient_target=True,
        stat_axes=None,
    )

    # 2. Prefix-isolated masked: context never reads targets + shared ctx_idx -> shared_prefix.
    prefix_iso_rels = [
        PredictionRelation(
            f"iso_{k}", "ctx", "tgt", ctx_idx, tgt_idx[k],
            group="targets", visibility="isolated", context_reads_target=False,
        )
        for k in range(K)
    ]
    (prefix_iso_plan,) = plan_execution(PredictionGraph(tuple(prefix_iso_rels)))
    assert prefix_iso_plan == ExecutionPlan(
        relations=tuple(prefix_iso_rels),
        strategy="shared_prefix",
        visibility="isolated",
        context_reads_target=False,
        can_share_prefix=True,
        can_skip_final_prefix_mlp=True,
        causal_prefix=False,
        causal_branches=False,
        stop_gradient_target=True,
        stat_axes=None,
    )

    # 3. Causal-branching world model / planner: shared history node + K action rollouts.
    actions = [torch.randn(B, 4, 2) for _ in range(K)]
    causal_rels = [
        PredictionRelation(
            f"branch_{k}", "history", "future", condition=actions[k],
            group="rollouts", visibility="causal", stat_axes=(0,),
        )
        for k in range(K)
    ]
    (causal_plan,) = plan_execution(causal_rels)
    assert causal_plan == ExecutionPlan(
        relations=tuple(causal_rels),
        strategy="shared_prefix",
        visibility="causal",
        context_reads_target=False,
        can_share_prefix=True,
        can_skip_final_prefix_mlp=True,
        causal_prefix=True,
        causal_branches=True,
        stop_gradient_target=True,
        stat_axes=(0,),
    )

    # 4. Joint V-JEPA: visibility="full" over shared context and K target blocks -> joint.
    joint_rels = [
        PredictionRelation(
            f"vjepa_{k}", "ctx", "tgt", ctx_idx, tgt_idx[k],
            group="targets", visibility="full", stop_gradient_target=False,
        )
        for k in range(K)
    ]
    (joint_plan,) = plan_execution(joint_rels)
    assert joint_plan == ExecutionPlan(
        relations=tuple(joint_rels),
        strategy="joint",
        visibility="full",
        context_reads_target=True,
        can_share_prefix=False,
        can_skip_final_prefix_mlp=True,
        causal_prefix=False,
        causal_branches=False,
        stop_gradient_target=False,
        stat_axes=None,
    )

    # Edge case: distinct source_indices objects (even with equal values!) MUST NOT share prefix.
    distinct_ctx_rels = [
        PredictionRelation(
            f"dist_{k}", "ctx", "tgt", ctx_idx.clone(), tgt_idx[k],
            group="targets", visibility="isolated", context_reads_target=False,
        )
        for k in range(2)
    ]
    (distinct_plan,) = plan_execution(distinct_ctx_rels)
    assert distinct_plan.strategy == "folded_batch"
    assert distinct_plan.can_share_prefix is False

    # Edge case: distinct source_indices with visibility="full" cannot pack into one joint prefix.
    distinct_full = [
        PredictionRelation(f"df_{k}", "ctx", "tgt", ctx_idx.clone(), tgt_idx[k], visibility="full")
        for k in range(2)
    ]
    (distinct_full_plan,) = plan_execution(distinct_full)
    assert distinct_full_plan.strategy == "folded_batch"
    assert distinct_full_plan.can_share_prefix is False

    # Edge case: singleton self-prediction without separate prefix cannot skip final prefix MLP.
    self_ar = PredictionRelation("ar", "tokens", "tokens", visibility="causal")
    (self_ar_plan,) = plan_execution([self_ar])
    assert self_ar_plan.strategy == "single"
    assert self_ar_plan.can_share_prefix is False
    assert self_ar_plan.can_skip_final_prefix_mlp is False
    assert self_ar_plan.causal_prefix is True and self_ar_plan.causal_branches is True

    # Mixed graph preserves first-appearance group order.
    mixed_plans = plan_execution([*prefix_iso_rels, self_ar, *ijepa_rels])
    assert [p.strategy for p in mixed_plans] == ["shared_prefix", "single", "folded_batch"]

    with pytest.raises(ValueError, match="at least one"):
        plan_execution([])


def test_plan_execution_3d_target_indices_splits_and_uses_true_k() -> None:
    B, C, K, M, PR = 2, 4, 3, 2, PredictionRelation
    ctx_idx, tgt_3d = torch.arange(B * C).reshape(B, C), torch.arange(B * K * M).reshape(B, K, M)
    for vis, crt, tgt, strategy, share in (
        ("isolated", False, tgt_3d, "shared_prefix", True),
        ("causal", False, tgt_3d, "shared_prefix", True),
        ("isolated", True, tgt_3d, "folded_batch", False),
        ("full", True, tgt_3d, "joint", False),
        ("isolated", False, tgt_3d[:, :1], "single", False),
        ("full", True, tgt_3d[:, :1], "joint", False),
    ):
        rel = PR("r", "ctx", "tgt", ctx_idx, tgt, visibility=vis, context_reads_target=crt)
        (plan,) = plan_execution([rel])
        assert plan.relations == (rel,) and plan.strategy == strategy
        assert plan.can_share_prefix is share
        assert plan.causal_prefix is plan.causal_branches is (vis == "causal")
    for vis, expected in (("isolated", "shared_prefix"), ("full", "joint")):
        r0 = PR("a", "ctx", "tgt", ctx_idx, tgt_3d, group="g", visibility=vis)
        r1 = PR("b", "ctx", "tgt", ctx_idx.clone(), tgt_3d, group="g", visibility=vis)
        plans = plan_execution([r0, r1])
        assert [[r.name for r in p.relations] for p in plans] == [["a"], ["b"]]
        got = [(p.strategy, p.can_share_prefix) for p in plans]
        assert got == [(expected, vis == "isolated")] * 2


def test_visibility_attention_mask_known_answer_matrices() -> None:
    # 2 context tokens + two target blocks of sizes 2 and 1 -> L = 5
    iso = visibility_attention_mask(2, [2, 1], visibility="isolated")
    expected_iso = torch.tensor(
        [
            [True, True, False, False, False],  # ctx 0 -> ctx only
            [True, True, False, False, False],  # ctx 1 -> ctx only
            [True, True, True, True, False],    # blk 0 tok 0 -> ctx + blk 0
            [True, True, True, True, False],    # blk 0 tok 1 -> ctx + blk 0
            [True, True, False, False, True],   # blk 1 tok 0 -> ctx + blk 1
        ]
    )
    assert torch.equal(iso, expected_iso)

    causal = visibility_attention_mask(0, 4, visibility="causal")
    assert torch.equal(causal, torch.tril(torch.ones(4, 4, dtype=torch.bool)))

    # Shared causal prefix of 2 + two causal branches of lengths 2 and 1 -> L = 5.
    branched_causal = visibility_attention_mask(2, [2, 1], visibility="causal")
    expected_bc = torch.tensor(
        [
            [True, False, False, False, False],  # prefix 0
            [True, True, False, False, False],   # prefix 1
            [True, True, True, False, False],    # branch 0 step 0 -> prefix + own step 0
            [True, True, True, True, False],     # branch 0 step 1 -> prefix + own steps 0..1
            [True, True, False, False, True],    # branch 1 step 0 -> prefix + own step 0 (isolated from branch 0)
        ]
    )
    assert torch.equal(branched_causal, expected_bc)

    full = visibility_attention_mask(1, [2, 1], visibility="full")
    assert torch.equal(full, torch.ones(4, 4, dtype=torch.bool))

    with pytest.raises(ValueError, match="context_len"):
        visibility_attention_mask(-1, 2, visibility="full")
    with pytest.raises(ValueError, match="Total sequence length"):
        visibility_attention_mask(0, 0, visibility="causal")


@pytest.mark.parametrize("c,k,m", [(3, 4, 2), (0, 4, 3), (2, 128, 2), (0, 128, 2)])
def test_visibility_attention_mask_equal_length_branches(c: int, k: int, m: int) -> None:
    q = torch.arange(c + k * m)[:, None]
    same = ((q - c) // m) == ((q.T - c) // m)
    ref_iso = (q.T < c) | same
    ref_cau = ref_iso & (q >= q.T)
    iso = visibility_attention_mask(c, [m] * k, visibility="isolated")
    cau = visibility_attention_mask(c, [m] * k, visibility="causal")
    assert iso.dtype is torch.bool and cau.dtype is torch.bool
    assert torch.equal(iso, ref_iso) and torch.equal(cau, ref_cau)
    assert int(iso.sum()) == c * c + k * m * (c + m)
    assert not iso[c, c + m] and not cau[c + (k - 1) * m, c]
    assert iso[c, c + 1] and not cau[c, c + 1] and not torch.equal(cau, q >= q.T)


def test_masked_prediction_isolation_and_loop_vs_batch_equivalence() -> None:
    torch.manual_seed(0)
    B, M, K, Mb, D = 3, 4, 3, 2, 16
    enc = ViTEncoder(img_size=16, patch_size=4, embed_dim=D, depth=1, heads=2, use_cls_token=False)
    teacher = EMAEncoder(enc)
    pred = MaskedPredictor(16, enc_dim=D, pred_dim=16, depth=2, heads=2, pos_embed_type="sincos")

    images = torch.randn(B, 3, 16, 16)
    order = torch.stack([torch.randperm(16) for _ in range(B)])
    ctx_idx = order[:, :M]
    tgt_ids = order[:, M : M + K * Mb].reshape(B, K, Mb)
    changed_ids = tgt_ids.clone()
    changed_ids[:, 1] = order[:, M + K * Mb : M + K * Mb + Mb]

    with torch.no_grad():
        target = F.layer_norm(teacher(images, return_tokens="patches"), (D,))
        target_blocks = target.gather(1, tgt_ids.flatten(1).unsqueeze(-1).expand(-1, -1, D)).reshape(B, K, Mb, D)

    def _loop_step() -> tuple[torch.Tensor, torch.Tensor]:
        src = enc(images, mask_indices=ctx_idx, return_tokens="patches")
        out = torch.stack([pred(src, ctx_idx, tgt_ids[:, k]) for k in range(K)], dim=1)
        return out, F.smooth_l1_loss(out, target_blocks)

    def _batch_step() -> tuple[torch.Tensor, torch.Tensor]:
        src = enc(images, mask_indices=ctx_idx, return_tokens="patches")
        out = pred(src, ctx_idx, tgt_ids, independent_targets=True)
        return out, F.smooth_l1_loss(out, target_blocks)

    eq = check_step_equivalence(_loop_step, _batch_step, [*enc.parameters(), *pred.parameters()])
    assert eq.passed and eq.max_output_delta < 1e-5 and eq.max_grad_delta < 1e-5

    src0 = enc(images, mask_indices=ctx_idx, return_tokens="patches").detach()
    iso_check = check_visibility(
        lambda s, ids: pred(s, ctx_idx, ids, independent_targets=True)[:, 0],
        (src0, tgt_ids),
        (src0, changed_ids),
        grad_input_index=0,
    )
    assert iso_check.passed
    assert iso_check.max_output_delta < 1e-6 and iso_check.max_grad_delta is not None and iso_check.max_grad_delta < 1e-6

    # Control: letting target blocks attend to each other changes block 0 output and source gradient.
    joint_control = check_visibility(
        lambda s, ids: pred(s, ctx_idx, ids, independent_targets=False)[:, 0],
        (src0, tgt_ids),
        (src0, changed_ids),
        grad_input_index=0,
    )
    assert not joint_control.passed
    assert joint_control.max_output_delta > 1e-4 and joint_control.max_grad_delta is not None and joint_control.max_grad_delta > 1e-4


def test_multiview_isolation_and_multistep_resume_dynamics() -> None:
    torch.manual_seed(7)
    B, V, in_dim, D = 6, 3, 12, 16
    views = torch.randn(B, V, in_dim)
    views_pert = views.clone()
    views_pert[:, 2] = torch.randn_like(views[:, 2])

    clean_enc = nn.Sequential(nn.Linear(in_dim, D), nn.LayerNorm(D), nn.GELU())
    bn_enc = nn.Sequential(nn.Linear(in_dim, D), nn.BatchNorm1d(D), nn.GELU())

    assert check_visibility(lambda x: clean_enc(x)[:, 0], (views,), (views_pert,), grad_input_index=0).passed
    assert not check_visibility(
        lambda x: bn_enc(x.reshape(B * V, in_dim)).reshape(B, V, D)[:, 0],
        (views,),
        (views_pert,),
        grad_input_index=0,
    ).passed

    # Direction 2: multi-step parameter updates match across an explicit checkpoint + resume split.
    sigreg = SIGReg(num_proj=32)

    def _step(model: nn.Module, opt: torch.optim.Optimizer, step_idx: int) -> None:
        torch.manual_seed(100 + step_idx)
        opt.zero_grad(set_to_none=True)
        z = model(views)
        loss = (z - z.mean(dim=1, keepdim=True)).square().mean() + 0.05 * sigreg(z)
        loss.backward()
        opt.step()

    m_full = copy.deepcopy(clean_enc)
    opt_full = torch.optim.AdamW(m_full.parameters(), lr=1e-2)
    for s in range(4):
        _step(m_full, opt_full, s)

    m_part = copy.deepcopy(clean_enc)
    opt_part = torch.optim.AdamW(m_part.parameters(), lr=1e-2)
    for s in range(2):
        _step(m_part, opt_part, s)
    saved_model = copy.deepcopy(m_part.state_dict())
    saved_opt = copy.deepcopy(opt_part.state_dict())

    m_resumed = copy.deepcopy(clean_enc)
    m_resumed.load_state_dict(saved_model)
    opt_resumed = torch.optim.AdamW(m_resumed.parameters(), lr=1e-2)
    opt_resumed.load_state_dict(saved_opt)
    for s in range(2, 4):
        _step(m_resumed, opt_resumed, s)

    for p_ref, p_res in zip(m_full.parameters(), m_resumed.parameters(), strict=True):
        torch.testing.assert_close(p_res, p_ref, atol=1e-6, rtol=1e-6)


def test_action_conditioned_causal_visibility_and_leak_detection() -> None:
    torch.manual_seed(3)
    enc = ViTEncoder(img_size=16, patch_size=8, embed_dim=16, depth=1, heads=2)
    wm = JEPAWorldModel(
        enc,
        action_dim=2,
        embed_dim=16,
        history_size=4,
        predictor_depth=1,
        predictor_heads=2,
        predictor_dim_head=8,
        predictor_mlp_dim=32,
        projector_hidden_dim=32,
        dropout=0.0,
    ).eval()

    B, T = 3, 4
    pixels = torch.randn(B, T, 3, 16, 16)
    actions = torch.randn(B, T - 1, 2)
    pixels_future = pixels.clone()
    pixels_future[:, 2:] = torch.randn_like(pixels[:, 2:])
    actions_future = actions.clone()
    actions_future[:, 2:] = torch.randn_like(actions[:, 2:])

    # In eval mode (running BN stats), JEPAWorldModel's causal ARPredictor must be strictly causal.
    causal_ok = check_visibility(
        lambda px, act: wm.predict(wm.encode_pixels(px[:, :-1]), wm.encode_actions(act))[:, :2],
        (pixels, actions),
        (pixels_future, actions_future),
        grad_input_index=0,
    )
    assert causal_ok.passed

    # Control: in training mode with pooled BatchNorm across (B*T), perturbing future pixels leaks into step 0!
    wm.train()
    pooled_bn_leak = check_visibility(
        lambda px, act: wm.predict(wm.encode_pixels(px[:, :-1]), wm.encode_actions(act))[:, :2],
        (pixels, actions),
        (pixels_future, actions_future),
        grad_input_index=0,
    )
    assert not pooled_bn_leak.passed
    assert pooled_bn_leak.max_output_delta > 1e-4


def test_equivalence_preserves_grads_and_distinguishes_unused_from_zero() -> None:
    x, branch = nn.Parameter(torch.tensor(2.0)), nn.Parameter(torch.tensor(4.0))
    x.grad = torch.tensor(7.0)

    def unused():
        return x, x.square()

    def zero():
        return x, x.square() + 0 * branch

    params = [x, branch]
    assert check_step_equivalence(unused, unused, params).passed
    mismatch = check_step_equivalence(unused, zero, params)
    assert not mismatch.passed and mismatch.max_grad_delta == float("inf")
    assert x.grad.item() == 7.0 and branch.grad is None

    # AdamW skips an unused parameter but applies weight decay to a zero gradient.
    opt = torch.optim.AdamW([branch], lr=0.1, weight_decay=0.5)
    for step, expected in [(unused, 4.0), (zero, 3.8)]:
        step()[1].backward()
        opt.step()
        assert branch.item() == pytest.approx(expected)


def test_analyze_reuse_masked_multiview_and_causal_graphs(monkeypatch: pytest.MonkeyPatch) -> None:
    B, C, M, K = 2, 4, 2, 3
    ctx_idx = torch.arange(B * C).reshape(B, C)
    ctx_long = torch.arange(B * (C + 2)).reshape(B, C + 2)
    tgt_idx = [torch.arange(k * B * M, (k + 1) * B * M).reshape(B, M) for k in range(K)]
    tgt_long = [torch.arange(k * B * (M + 1), (k + 1) * B * (M + 1)).reshape(B, M + 1) for k in range(2)]

    # 1. I-JEPA masked graph: bidirectional context_reads_target=True forbids prefix sharing.
    ijepa_rels = [
        PredictionRelation(
            f"ijepa_{k}", "ctx", "tgt", ctx_idx, tgt_idx[k],
            group="targets", visibility="isolated", context_reads_target=True,
        )
        for k in range(K)
    ]
    ijepa_reuse = analyze_reuse(ijepa_rels)
    assert isinstance(ijepa_reuse, ReusePlan)
    assert not hasattr(ijepa_reuse, "no_grad_nodes")
    assert ijepa_reuse.encode_order == ("ctx", "tgt")
    assert ijepa_reuse.grad_nodes == frozenset({"ctx"})
    assert ijepa_reuse.projection_groups == (("ijepa_0", "ijepa_1", "ijepa_2"),)
    assert len(ijepa_reuse.execution_plans) == 1
    assert ijepa_reuse.execution_plans[0].strategy == "folded_batch"
    assert ijepa_reuse.execution_plans[0].can_share_prefix is False

    # 2. V-JEPA two-group masked graph: short and long groups share local pre-masking projection
    # on "video" while keeping distinct transformer execution plans.
    vjepa_rels = [
        PredictionRelation(
            f"short_{k}", "video", "teacher", ctx_idx, tgt_idx[k],
            group="short", visibility="isolated", context_reads_target=False,
        )
        for k in range(2)
    ] + [
        PredictionRelation(
            f"long_{k}", "video", "teacher", ctx_long, tgt_long[k],
            group="long", visibility="isolated", context_reads_target=False,
        )
        for k in range(2)
    ]
    vjepa_reuse = analyze_reuse(PredictionGraph(tuple(vjepa_rels)))
    assert vjepa_reuse.encode_order == ("video", "teacher")
    assert vjepa_reuse.grad_nodes == frozenset({"video"})
    assert vjepa_reuse.projection_groups == (("short_0", "short_1", "long_0", "long_1"),)
    assert [p.strategy for p in vjepa_reuse.execution_plans] == ["shared_prefix", "shared_prefix"]
    assert all(p.can_share_prefix for p in vjepa_reuse.execution_plans)

    vjepa_no_plans = analyze_reuse(vjepa_rels, include_plans=False)
    assert vjepa_no_plans.encode_order == vjepa_reuse.encode_order
    assert vjepa_no_plans.grad_nodes == vjepa_reuse.grad_nodes
    assert vjepa_no_plans.projection_groups == vjepa_reuse.projection_groups
    assert vjepa_no_plans.execution_plans == ()

    # Distinct source_indices objects (even with equal values) still share pre-masking projection
    # on "video", but MUST reject transformer prefix sharing in execution_plans.
    distinct_rels = [
        PredictionRelation(
            f"dist_{k}", "video", "teacher", ctx_idx.clone(), tgt_idx[k],
            group="short", visibility="isolated", context_reads_target=False,
        )
        for k in range(2)
    ]
    distinct_reuse = analyze_reuse(distinct_rels)
    assert distinct_reuse.projection_groups == (("dist_0", "dist_1"),)
    assert len(distinct_reuse.execution_plans) == 1
    assert distinct_reuse.execution_plans[0].strategy == "folded_batch"
    assert distinct_reuse.execution_plans[0].can_share_prefix is False

    # 3. Multi-view (LeJEPA): differentiable cross-view graph vs stop-gradient teacher graph.
    lejepa_rels = [
        PredictionRelation("v0_to_v1", "v0", "v1", stop_gradient_target=False, stat_axes=(0,)),
        PredictionRelation("v0_to_v2", "v0", "v2", stop_gradient_target=False, stat_axes=(0,)),
        PredictionRelation("v1_to_v0", "v1", "v0", stop_gradient_target=False, stat_axes=(0,)),
        PredictionRelation("v1_to_v2", "v1", "v2", stop_gradient_target=False, stat_axes=(0,)),
    ]
    lejepa_reuse = analyze_reuse(lejepa_rels)
    assert lejepa_reuse.encode_order == ("v0", "v1", "v2")
    assert lejepa_reuse.grad_nodes == frozenset({"v0", "v1", "v2"})
    assert lejepa_reuse.projection_groups == (("v0_to_v1", "v0_to_v2"), ("v1_to_v0", "v1_to_v2"))

    distill_rels = [
        PredictionRelation("s0_to_t", "v0", "teacher_global", stop_gradient_target=True),
        PredictionRelation("s1_to_t", "v1", "teacher_global", stop_gradient_target=True),
    ]
    distill_reuse = analyze_reuse(distill_rels)
    assert distill_reuse.encode_order == ("v0", "teacher_global", "v1")
    assert distill_reuse.grad_nodes == frozenset({"v0", "v1"})
    assert distill_reuse.projection_groups == (("s0_to_t",), ("s1_to_t",))

    # 4. Causal action-conditioned graph: shared history prefix + stop-grad future target.
    actions = [torch.randn(B, 4, 2) for _ in range(K)]
    causal_rels = [
        PredictionRelation(
            f"rollout_{k}", "history", "future", condition=actions[k],
            group="rollouts", visibility="causal", stop_gradient_target=True, stat_axes=(0,),
        )
        for k in range(K)
    ]
    causal_reuse = analyze_reuse(causal_rels)
    assert causal_reuse.encode_order == ("history", "future")
    assert causal_reuse.grad_nodes == frozenset({"history"})
    assert causal_reuse.projection_groups == (("rollout_0", "rollout_1", "rollout_2"),)
    assert len(causal_reuse.execution_plans) == 1
    assert causal_reuse.execution_plans[0].strategy == "shared_prefix"
    assert causal_reuse.execution_plans[0].can_share_prefix is True
    assert causal_reuse.execution_plans[0].causal_prefix is True
    assert causal_reuse.execution_plans[0].causal_branches is True

    # encode_once_and_gather consumes analyze_reuse(..., include_plans=False): encodes each node
    # once with exact grad / no_grad placement without invoking plan_execution.
    grad_flags: dict[str, list[bool]] = {"v0": [], "v1": [], "teacher_global": []}
    lin = nn.Linear(4, 4)

    def _make_enc(node: str):
        def _enc(x: torch.Tensor) -> torch.Tensor:
            grad_flags[node].append(torch.is_grad_enabled())
            return lin(x)

        return _enc

    with monkeypatch.context() as mp:
        mp.setattr(
            "cleanjepa.relations.plan_execution",
            lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("plan_execution must not run")),
        )
        out = encode_once_and_gather(
            {n: _make_enc(n) for n in grad_flags},
            {n: torch.randn(B, 4) for n in grad_flags},
            distill_rels,
        )
    assert grad_flags == {"v0": [True], "v1": [True], "teacher_global": [False]}
    assert out["s0_to_t"][0].requires_grad and not out["s0_to_t"][1].requires_grad
    assert out["s1_to_t"][0].requires_grad and not out["s1_to_t"][1].requires_grad

    with pytest.raises(ValueError, match="at least one"):
        analyze_reuse([])
