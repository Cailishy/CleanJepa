"""CEM, MPPI, and gradient planners."""

import pytest
import torch
from helpers import TINY_MODEL, _AdditiveModel, _load_recipe, _planners, _tiny_encoder

from cleanjepa import (
    ActionProposer,
    CEMSolver,
    GoalValueCritic,
    GradientPlanner,
    HierarchicalLevel,
    HierarchicalPlanner,
    HJEPAWorldModel,
    JEPAWorldModel,
    MPPISolver,
    PlayWMPlanner,
    build_planner,
)
from cleanjepa.planners import MPCPolicy
from cleanjepa.planners._common import prepare_context, rollout_costs


def test_planner_output_shapes():
    enc = _tiny_encoder()
    model = JEPAWorldModel(
        enc,
        action_dim=2,
        embed_dim=32,
        history_size=2,
        representation="cls",
        predictor_depth=1,
        predictor_heads=4,
        predictor_dim_head=8,
        predictor_mlp_dim=64,
        projector_hidden_dim=64,
    ).eval()
    cem = CEMSolver(model, horizon=3, num_samples=16, topk=4, n_steps=2)
    init_px = torch.randn(2, 2, 3, 28, 28)
    goal_px = torch.randn(2, 1, 3, 28, 28)

    # Verify rollout length: H=2 history frames + (H-1)+K = 4 actions -> H+K = 5 frames
    init_emb = model.encode_pixels(init_px)
    roll = model.rollout(init_emb, torch.randn(2, 4, 2))
    assert roll.shape == (2, 5, 32)

    assert cem.plan(init_px, goal_px, action_dim=2).shape == (2, 3, 2)
    # Also verify single-frame history (H=1, n_past=0) across all three planners
    assert cem.plan(init_px[:, :1], goal_px, action_dim=2).shape == (2, 3, 2)

    mppi = MPPISolver(model, horizon=3, num_samples=16, n_steps=2, action_clip=1.0)
    plan_mppi = mppi.plan(init_px, goal_px, action_dim=2)
    assert plan_mppi.shape == (2, 3, 2)
    assert plan_mppi.abs().max() <= 1.0 + 1e-5

    grad = GradientPlanner(model, horizon=3, n_steps=3, num_restarts=4, action_clip=1.0)
    plan_grad = grad.plan(init_px, goal_px, action_dim=2)
    assert plan_grad.shape == (2, 3, 2)
    assert plan_grad.abs().max() <= 1.0 + 1e-5


@pytest.mark.parametrize("context", [torch.enable_grad, torch.no_grad, torch.inference_mode])
@pytest.mark.parametrize("representation", ["cls", "patches"])
def test_planners_leave_model_unchanged(context, representation):
    model = JEPAWorldModel(
        _tiny_encoder(), action_dim=2, embed_dim=32, history_size=2, representation=representation, **TINY_MODEL
    ).train()
    model.projector.eval()  # A mixed train/eval state must be restored exactly.
    modes = [m.training for m in model.modules()]
    state = {k: v.clone() for k, v in model.state_dict().items()}
    for planner in _planners(model):
        with context():
            history, goal, past = torch.randn(2, 2, 3, 28, 28), torch.randn(2, 1, 3, 28, 28), torch.randn(2, 1, 2)
            plan = planner.plan(history, goal, action_dim=2, past_actions=past)
        assert plan.shape == (2, 2, 2) and torch.isfinite(plan).all()
        assert [m.training for m in model.modules()] == modes
        assert all(p.requires_grad for p in model.parameters())
        assert all(torch.equal(v, state[k]) for k, v in model.state_dict().items())


def test_planners_reject_invalid_inputs():
    model = JEPAWorldModel(_tiny_encoder(), action_dim=2, embed_dim=32, history_size=3, **TINY_MODEL)
    history, goal = torch.randn(1, 3, 3, 28, 28), torch.randn(1, 1, 3, 28, 28)
    for planner in _planners(model):
        for wrong_len in (1, 3):
            with pytest.raises(ValueError, match="past_actions"):
                planner.plan(history, goal, action_dim=2, past_actions=torch.zeros(1, wrong_len, 2))
    for topk in (0, 9):
        with pytest.raises(ValueError, match="topk"):
            CEMSolver(model, num_samples=8, topk=topk)


@pytest.mark.parametrize(("clip", "target", "lr"), [(1.0, 0.9, 0.1), (0.05, 0.025, 0.01), (0.01, 0.005, 0.002)])
def test_gradient_planner_reaches_optimum_inside_bounds(clip, target, lr):
    torch.manual_seed(0)
    planner = GradientPlanner(_AdditiveModel(), horizon=1, n_steps=400, lr=lr, action_clip=clip)
    start, goal = torch.zeros(4, 1, 1, 1, 2), torch.full((4, 1, 1, 1, 2), target)
    plan = planner.plan(start, goal, action_dim=2)
    assert torch.allclose(plan, torch.full_like(plan, target), atol=0.1 * clip)


def _legacy_rollout(model, init_emb, action_seq):
    """The loop that JEPAWorldModel.rollout and GradientPlanner._diff_rollout each used to copy."""
    H, total_steps = init_emb.size(1), action_seq.size(1)
    emb = init_emb
    act_emb = model.encode_actions(action_seq)
    for step in range(H, total_steps + 1):
        ctx_emb = emb[:, -model.history_size :]
        ctx_act = act_emb[:, max(0, step - model.history_size) : step]
        emb = torch.cat([emb, model.predict(ctx_emb, ctx_act)[:, -1:]], dim=1)
    return emb


@pytest.mark.parametrize(("representation", "history_size", "n_init"), [("cls", 3, 1), ("cls", 2, 2), ("patches", 2, 1)])
def test_rollout_matches_legacy_loop_with_and_without_grad(representation, history_size, n_init):
    from cleanjepa.models.jepa import autoregressive_rollout

    torch.manual_seed(0)
    model = JEPAWorldModel(
        _tiny_encoder(), action_dim=2, embed_dim=32, history_size=history_size, representation=representation,
        **TINY_MODEL,
    ).eval()  # fmt: skip
    # AdaLN-zero starts with every action gate at 0, so predictions would ignore the actions and the
    # gradient check below would compare zeros. Random modulation weights make actions matter.
    for module in model.predictor.modules():
        if hasattr(module, "ada"):
            torch.nn.init.normal_(module.ada[-1].weight, std=0.2)
    init_emb = model.encode_pixels(torch.randn(2, n_init, 3, 28, 28)).detach()
    # K = 4 future steps, so the context window fills up and then slides.
    actions = torch.randn(2, n_init - 1 + 4, 2, requires_grad=True)

    expected = _legacy_rollout(model, init_emb, actions)
    assert expected.shape[1] == n_init + 4
    no_grad = model.rollout(init_emb, actions)
    assert torch.equal(no_grad, expected) and not no_grad.requires_grad

    # The differentiable version (used by GradientPlanner) gives the same values and gradients.
    got = autoregressive_rollout(model, init_emb, actions)
    assert torch.equal(got, expected)
    (grad_got,) = torch.autograd.grad(got[:, -1].square().sum(), actions)
    (grad_expected,) = torch.autograd.grad(expected[:, -1].square().sum(), actions)
    assert torch.equal(grad_got, grad_expected) and grad_got.abs().sum() > 0


class _ActionModel(torch.nn.Module):
    """Exact dynamics s' = s + a with a linear action encoder, so bf16 autocast changes rounding."""

    history_size = 2

    def __init__(self):
        super().__init__()
        self.action_encoder = torch.nn.Linear(2, 2, bias=False)
        with torch.no_grad():
            self.action_encoder.weight.copy_(torch.eye(2))

    def encode_pixels(self, pixels):
        return pixels.flatten(2)  # (B, T, 1, 1, 2) -> (B, T, 2)

    def encode_actions(self, actions):
        return self.action_encoder(actions)

    def predict(self, emb, act_emb):
        return emb + act_emb

    def rollout(self, init_emb, action_seq):
        # s_final = s_{H-1} + sum of the future actions; the past actions led to s_{H-1}.
        final = init_emb[:, -1:] + action_seq[:, self.history_size - 1 :].sum(dim=1, keepdim=True)
        return torch.cat([init_emb[:, :1], final], dim=1)

    def goal_cost(self, pred_emb, goal_emb):
        return (pred_emb[:, :, -1] - goal_emb).square().sum(dim=-1)


def test_bf16_costs_match_fp32_and_select_the_same_elites():
    # The candidates' final positions are 0.1, 0.7, ..., 3.1, so their costs differ by at least
    # 0.48: bf16 rounding cannot reorder them. CEM's elite choices must therefore be identical,
    # and with the same candidate draws its FP32 mean/std update must give exactly the same plan.
    model = _ActionModel()
    pixels = torch.zeros(1, 2, 1, 1, 2)
    goal = torch.zeros(1, 1, 1, 1, 2)
    scales = torch.tensor([0.1, 0.7, 1.3, 1.9, 2.5, 3.1])
    candidates = torch.zeros(1, len(scales), 2, 2)
    candidates[0, :, 0, 0] = scales

    with torch.no_grad():
        init_32, past_32, goal_32 = prepare_context(model, pixels, goal, 2, None, 1)
        costs_32 = rollout_costs(model, init_32, past_32, candidates, goal_32)
        init_16, past_16, goal_16 = prepare_context(model, pixels, goal, 2, None, 1, amp="bf16")
        costs_16 = rollout_costs(model, init_16, past_16, candidates, goal_16, amp="bf16")

    assert costs_32.dtype == costs_16.dtype == torch.float32
    torch.testing.assert_close(costs_32[0], scales.square(), rtol=0, atol=1e-6)
    # bf16 rounds the action encoder's output; 2e-2 is far below the 0.48 gap between costs.
    torch.testing.assert_close(costs_16, costs_32, rtol=0, atol=2e-2)
    elites_32 = costs_32.topk(3, dim=1, largest=False).indices
    elites_16 = costs_16.topk(3, dim=1, largest=False).indices
    assert torch.equal(elites_16, elites_32)

    plans = []
    for amp in (None, "bf16"):  # None exercises the FP32 default.
        torch.manual_seed(0)
        kwargs = {} if amp is None else {"amp": amp}
        planner = CEMSolver(model, horizon=2, num_samples=len(scales), topk=2, n_steps=3, **kwargs)
        plans.append(planner.plan(pixels, goal, action_dim=2))
    assert plans[0].dtype == torch.float32
    assert torch.equal(plans[1], plans[0])


def test_bf16_costs_stay_close_to_fp32_on_the_world_model():
    torch.manual_seed(0)
    model = JEPAWorldModel(
        _tiny_encoder(), action_dim=2, embed_dim=32, history_size=2, representation="cls", **TINY_MODEL
    ).eval()
    # AdaLN-zero starts with every action gate at 0, so actions would not change the costs.
    for module in model.predictor.modules():
        if hasattr(module, "ada"):
            torch.nn.init.normal_(module.ada[-1].weight, std=0.2)
    init_px, goal_px = torch.randn(1, 2, 3, 28, 28), torch.randn(1, 1, 3, 28, 28)
    candidates = torch.randn(1, 8, 2, 2)

    with torch.no_grad():
        init_32, past_32, goal_32 = prepare_context(model, init_px, goal_px, 2, None, 1)
        costs_32 = rollout_costs(model, init_32, past_32, candidates, goal_32)
        init_16, past_16, goal_16 = prepare_context(model, init_px, goal_px, 2, None, 1, amp="bf16")
        costs_16 = rollout_costs(model, init_16, past_16, candidates, goal_16, amp="bf16")

    assert costs_32.dtype == costs_16.dtype == torch.float32
    # bf16 changes the encoder and predictor forward passes only; costs are ranked in FP32.
    torch.testing.assert_close(costs_16, costs_32, rtol=0.02, atol=0.05)


def test_gradient_planner_bf16_reaches_the_goal_with_fp32_actions():
    model = _ActionModel()
    start = torch.zeros(1, 2, 1, 1, 2)
    goal = torch.zeros(1, 1, 1, 1, 2)
    goal[0, 0, 0, 0] = torch.tensor([0.3, -0.2])
    torch.manual_seed(0)
    planner = GradientPlanner(model, horizon=1, n_steps=300, lr=0.1, num_restarts=2, amp="bf16")
    plan = planner.plan(start, goal, action_dim=2)
    assert plan.dtype == torch.float32
    torch.testing.assert_close(plan[:, 0], goal.reshape(1, 2), rtol=0, atol=0.05)


def test_planners_reject_unknown_amp_and_the_direct_planner():
    from cleanjepa import build_planner

    model = _ActionModel()
    for make in (
        lambda: CEMSolver(model, amp="fp16"),
        lambda: MPPISolver(model, amp="fp16"),
        lambda: GradientPlanner(model, amp="fp16"),
    ):
        with pytest.raises(ValueError, match="amp"):
            make()
    with pytest.raises(ValueError, match="amp"):
        build_planner("direct", model, horizon=2, num_samples=0, n_steps=0, amp="bf16")
    assert build_planner("cem", model, horizon=2, num_samples=4, n_steps=1, amp="bf16").amp == "bf16"


def test_mppi_control_cost_is_optional():
    model = JEPAWorldModel(_tiny_encoder(), action_dim=2, embed_dim=32, history_size=2, **TINY_MODEL).eval()
    history, goal = torch.randn(1, 2, 3, 28, 28), torch.randn(1, 1, 3, 28, 28)

    def plan(**kwargs):
        torch.manual_seed(0)
        return MPPISolver(model, horizon=2, num_samples=16, n_steps=3, **kwargs).plan(history, goal, action_dim=2)

    assert torch.equal(plan(), plan(control_cost=0.0))
    assert not torch.equal(plan(), plan(control_cost=50.0))
    # noise_std=0 collapses every sample to the current mean, so the planner cannot move.
    assert not torch.equal(plan(), plan(noise_std=0.0))


def test_build_planner_forwards_mppi_noise_std():
    planner = build_planner("mppi", _AdditiveModel(), horizon=1, num_samples=8, n_steps=2, noise_std=0.25)
    assert planner.noise_std == 0.25


def test_compile_rollout_falls_back_to_eager_on_cpu():
    torch.manual_seed(0)
    model = JEPAWorldModel(
        _tiny_encoder(), action_dim=2, embed_dim=32, history_size=2, representation="cls", **TINY_MODEL
    ).eval()
    init_px, goal_px = torch.randn(1, 2, 3, 28, 28), torch.randn(1, 1, 3, 28, 28)
    planner = CEMSolver(model, horizon=2, num_samples=8, topk=2, n_steps=2, compile_rollout=True)
    assert planner.compile_rollout
    torch.manual_seed(0)
    fast = planner.plan(init_px, goal_px, action_dim=2)
    torch.manual_seed(0)
    eager = CEMSolver(model, horizon=2, num_samples=8, topk=2, n_steps=2).plan(init_px, goal_px, action_dim=2)
    assert torch.equal(fast, eager)
    assert planner._compiled_rollout is None  # CPU kept the eager rollout.


def test_playwm_and_hjepa_compile_rollout_via_build_planner_and_cuda_dispatch(monkeypatch):
    torch.manual_seed(0)
    playwm_model = JEPAWorldModel(
        _tiny_encoder(),
        action_dim=2,
        embed_dim=32,
        history_size=2,
        representation="cls",
        goal_critic=GoalValueCritic(32, hidden_dim=16, depth=1, gamma=0.99),
        action_proposer=ActionProposer(32, 2, hidden_dim=16, depth=1),
        **TINY_MODEL,
    ).eval()
    init_px, goal_px = torch.randn(2, 2, 3, 28, 28), torch.randn(2, 1, 3, 28, 28)

    pw_eager = build_planner("playwm", playwm_model, horizon=3, num_samples=6, n_steps=1, max_batch=4, seed=0)
    pw_comp = build_planner(
        "playwm", playwm_model, horizon=3, num_samples=6, n_steps=1, max_batch=4, compile_rollout=True, seed=0
    )
    assert isinstance(pw_comp, PlayWMPlanner) and pw_comp.compile_rollout is True and pw_comp.max_batch == 4
    plan_pw_eager = pw_eager.plan(init_px, goal_px, action_dim=2)
    plan_pw_comp = pw_comp.plan(init_px, goal_px, action_dim=2)
    assert torch.equal(plan_pw_comp, plan_pw_eager)
    assert pw_comp._compiled_rollout is None  # CPU kept the eager rollout.

    # Verify CUDA compilation dispatch, caching, and exception fallback without importing dynamo.
    compile_calls: list[str] = []

    def fake_compile(fn, *, mode=None):
        compile_calls.append(str(mode))

        def wrapped(*args, **kwargs):
            return fn(*args, **kwargs)

        return wrapped

    monkeypatch.setattr(torch, "compile", fake_compile)
    cuda_dev = torch.device("cuda")
    fn1 = pw_comp._rollout_for(cuda_dev)
    fn2 = pw_comp._rollout_for(cuda_dev)
    assert fn1 is fn2 and pw_comp._compiled_rollout is fn1 and compile_calls == ["reduce-overhead"]

    # Build a tiny 2-level H-JEPA model and verify build_planner wiring + CUDA dispatch + fallback.
    torch.manual_seed(0)
    lvl1 = JEPAWorldModel(
        _tiny_encoder(), action_dim=2, embed_dim=32, history_size=2, representation="cls", **TINY_MODEL
    )
    lvl2 = HierarchicalLevel(
        input_dim=32, embed_dim=32, action_dim=4, temporal_stride=2, temporal_window_size=1,
        history_size=2, encoder_hidden_dim=32, predictor_depth=1, predictor_heads=4,
        predictor_dim_head=8, predictor_mlp_dim=64, projector_hidden_dim=64,
        action_encoder_dim=16, action_encoder_heads=2, action_encoder_layers=1,
    )  # fmt: skip
    hjepa_model = HJEPAWorldModel(lvl1, [lvl2]).eval()
    hj_eager = build_planner("hjepa", hjepa_model, horizon=2, num_samples=4, n_steps=2, max_batch=3, seed=0)
    hj_comp = build_planner(
        "hjepa", hjepa_model, horizon=2, num_samples=4, n_steps=2, max_batch=3, compile_rollout=True, seed=0
    )
    assert isinstance(hj_comp, HierarchicalPlanner) and hj_comp.compile_rollout is True and hj_comp.max_batch == 3
    plan_hj_eager = hj_eager.plan(init_px[:, :1], goal_px, action_dim=2)
    plan_hj_comp = hj_comp.plan(init_px[:, :1], goal_px, action_dim=2)
    assert torch.equal(plan_hj_comp, plan_hj_eager)
    assert hj_comp._compiled_rollouts == {}  # CPU kept the eager rollout.

    hj_fn1 = hj_comp._rollout_for(1, 1, cuda_dev)
    hj_fn2 = hj_comp._rollout_for(1, 1, cuda_dev)
    hj_fn_l2 = hj_comp._rollout_for(2, 1, cuda_dev)
    assert hj_fn1 is hj_fn2 and hj_fn1 is not hj_fn_l2
    assert set(hj_comp._compiled_rollouts) == {(1, 1), (2, 1)}
    assert compile_calls == ["reduce-overhead"] * 3

    # Failing torch.compile falls back cleanly to eager without raising.
    def broken_compile(*args, **kwargs):
        raise RuntimeError("unsupported backend")

    monkeypatch.setattr(torch, "compile", broken_compile)
    pw_fallback = PlayWMPlanner(playwm_model, horizon=2, num_samples=4, compile_rollout=True, seed=0)
    assert pw_fallback._rollout_for(cuda_dev) == pw_fallback._rollout_chunk
    hj_fallback = HierarchicalPlanner(hjepa_model, horizon=2, num_samples=4, n_steps=1, compile_rollout=True, seed=0)
    assert callable(hj_fallback._rollout_for(1, 1, cuda_dev)) and (1, 1) in hj_fallback._compiled_rollouts


def test_compile_rollout_rejects_unsupported_planners_and_eval_plan_wiring():
    model = _AdditiveModel()
    for name in ("grad", "direct"):
        with pytest.raises(ValueError, match="compile_rollout"):
            build_planner(name, model, horizon=1, num_samples=8, n_steps=1, compile_rollout=True)

    eval_plan = _load_recipe("eval_plan")
    for name in ("cem", "mppi", "playwm", "hjepa"):
        args = eval_plan.parse_args(["--env", "toy", "--planner", name, "--max-batch", "4", "--compile-rollout"])
        assert args.max_batch == 4 and args.compile_rollout is True
    for bad in ("grad", "direct", "lewam"):
        with pytest.raises(SystemExit):
            eval_plan.parse_args(["--env", "toy", "--planner", bad, "--compile-rollout"])
    with pytest.raises(SystemExit):
        eval_plan.parse_args(["--env", "toy", "--max-batch", "0"])

    # Verify eval_plan.make_planner forwards both flags for cem, mppi, playwm, and hjepa.
    torch.manual_seed(0)
    wm = JEPAWorldModel(
        _tiny_encoder(),
        action_dim=2,
        embed_dim=32,
        history_size=2,
        representation="cls",
        goal_critic=GoalValueCritic(32, hidden_dim=16, depth=1),
        **TINY_MODEL,
    ).eval()
    for name, expected_cls in (("cem", CEMSolver), ("mppi", MPPISolver), ("playwm", PlayWMPlanner)):
        args = eval_plan.parse_args(["--env", "toy", "--planner", name, "--max-batch", "3", "--compile-rollout"])
        built = eval_plan.make_planner(args, wm, {}, torch.device("cpu"))
        assert isinstance(built, expected_cls)
        assert built.max_batch == 3 and built.compile_rollout is True

    lvl2 = HierarchicalLevel(
        input_dim=32, embed_dim=32, action_dim=4, temporal_stride=2, temporal_window_size=1,
        history_size=2, encoder_hidden_dim=32, predictor_depth=1, predictor_heads=4,
        predictor_dim_head=8, predictor_mlp_dim=64, projector_hidden_dim=64,
        action_encoder_dim=16, action_encoder_heads=2, action_encoder_layers=1,
    )  # fmt: skip
    hjepa = HJEPAWorldModel(wm, [lvl2]).eval()
    hj_args = eval_plan.parse_args(["--env", "toy", "--planner", "hjepa", "--max-batch", "3", "--compile-rollout"])
    built_hj = eval_plan.make_planner(hj_args, hjepa, {}, torch.device("cpu"))
    assert isinstance(built_hj, HierarchicalPlanner)
    assert built_hj.max_batch == 3 and built_hj.compile_rollout is True


def test_planner_options_compose_with_bf16():
    torch.manual_seed(0)
    model = JEPAWorldModel(
        _tiny_encoder(), action_dim=2, embed_dim=32, history_size=2, representation="cls", **TINY_MODEL
    ).eval()
    init_px, goal_px = torch.randn(2, 2, 3, 28, 28), torch.randn(2, 1, 3, 28, 28)
    init_mean = torch.randn(2, 2, 2)

    cem = CEMSolver(model, horizon=3, num_samples=8, topk=2, n_steps=2, amp="bf16")
    plan = cem.plan(init_px, goal_px, action_dim=2, init_mean=init_mean)
    assert plan.dtype == torch.float32 and torch.isfinite(plan).all()

    mppi = MPPISolver(model, horizon=3, num_samples=8, n_steps=2, noise_std=0.25, amp="bf16")
    plan = mppi.plan(init_px, goal_px, action_dim=2)
    assert plan.dtype == torch.float32 and torch.isfinite(plan).all()

    built = build_planner("mppi", model, 3, 8, 2, noise_std=0.25, amp="bf16")
    assert built.noise_std == 0.25 and built.amp == "bf16"


def test_mpc_warm_start_with_bf16_cem():
    torch.manual_seed(0)
    model = JEPAWorldModel(_tiny_encoder(), action_dim=2, embed_dim=32, history_size=1, **TINY_MODEL).eval()
    planner = CEMSolver(model, horizon=2, num_samples=4, topk=1, n_steps=1, amp="bf16")
    policy = MPCPolicy(
        planner, torch.zeros(2), torch.ones(2), img_size=28, history_size=1, receding_horizon=1, warm_start=True
    )
    policy.set_goal(torch.zeros(1, 3, 28, 28, dtype=torch.uint8))
    frames = torch.zeros(1, 3, 28, 28, dtype=torch.uint8)
    on = torch.ones(1, dtype=torch.bool)
    first = policy.act(frames, on)
    second = policy.act(frames, on)
    assert first.shape == second.shape == (1, 2)
    assert torch.isfinite(first).all() and torch.isfinite(second).all()
    assert policy.next_init.shape == (1, 1, 2)



def test_chunked_rollouts_score_before_reusing_the_output_buffer():
    model = _ActionModel()
    # Two tasks, three plans each. The first chunk crosses the task boundary.
    init = torch.zeros(2, 2, 1)
    past = torch.zeros(2, 1, 1)
    candidates = torch.arange(6.0).reshape(2, 3, 1, 1)
    goals = torch.tensor([1.0, 5.0]).reshape(2, 1, 1)
    buffer = torch.empty(4, 2, 1, dtype=torch.bfloat16)
    scored = []
    goal_cost = model.goal_cost

    def rollout(history, actions):
        out = buffer[: history.size(0)]
        return out.copy_(model.rollout(history, actions))

    def score(pred, goal):
        assert pred.dtype == torch.float32
        scored.append(pred.size(0) * pred.size(1))
        return goal_cost(pred, goal)

    model.goal_cost = score
    costs = rollout_costs(
        model, init, past, candidates, goals, max_batch=4, amp="bf16", rollout_fn=rollout
    )
    assert scored == [4, 2]
    assert torch.equal(costs, torch.tensor([[1.0, 0.0, 1.0], [4.0, 1.0, 0.0]]))


@pytest.mark.parametrize("representation", ["cls", "patches"])
def test_chunked_rollouts_give_the_same_plan(representation):
    # Candidates are independent in eval mode, so evaluating them in chunks (here 7 rows, which does
    # not divide B * S = 32) only bounds memory: the costs, and therefore the plan, are unchanged.
    torch.manual_seed(0)
    model = JEPAWorldModel(
        _tiny_encoder(), action_dim=2, embed_dim=32, history_size=2, representation=representation, **TINY_MODEL
    ).eval()
    # AdaLN-zero starts with every action gate at 0, so every candidate would get the same cost and
    # CEM's elites would be picked by float rounding, which differs across PyTorch builds.
    for module in model.predictor.modules():
        if hasattr(module, "ada"):
            torch.nn.init.normal_(module.ada[-1].weight, std=0.2)
    init_px, goal_px = torch.randn(2, 2, 3, 28, 28), torch.randn(2, 1, 3, 28, 28)

    with torch.no_grad():
        init_emb, past, goal_emb = prepare_context(model, init_px, goal_px, 2, None, 1)
        candidates = torch.randn(2, 16, 3, 2)
        costs = rollout_costs(model, init_emb, past, candidates, goal_emb)  # (B, S)
        chunked = rollout_costs(model, init_emb, past, candidates, goal_emb, max_batch=7)
    torch.testing.assert_close(chunked, costs, rtol=1e-5, atol=1e-6)
    # The candidates' costs differ by far more than rounding (~1e-7 here), so the elites are well defined.
    assert costs.sort(dim=1).values.diff(dim=1).min() > 1e-5

    for make in (
        lambda chunk: CEMSolver(model, horizon=3, num_samples=16, topk=4, n_steps=3, max_batch=chunk),
        lambda chunk: MPPISolver(model, horizon=3, num_samples=16, n_steps=3, max_batch=chunk),
    ):
        plans = []
        for chunk in (None, 7):
            torch.manual_seed(0)
            plans.append(make(chunk).plan(init_px, goal_px, action_dim=2))
        torch.testing.assert_close(plans[1], plans[0], rtol=1e-5, atol=1e-6)


def test_cem_warm_start_uses_the_shifted_tail_and_pads_the_last_step():
    model = _AdditiveModel()
    history = torch.zeros(1, 1, 1, 1, 2)
    goal = torch.zeros(1, 1, 1, 1, 2)
    planner = CEMSolver(model, horizon=3, num_samples=8, topk=2, n_steps=0)
    init_mean = torch.tensor([[[0.1, 0.2], [0.3, 0.4]]])  # Two carried steps, one new step.

    plan = planner.plan(history, goal, action_dim=2, init_mean=init_mean)
    torch.testing.assert_close(plan, torch.tensor([[[0.1, 0.2], [0.3, 0.4], [0.0, 0.0]]]), rtol=0, atol=0)
    # Without the option the fixed zero mean is unchanged.
    torch.testing.assert_close(planner.plan(history, goal, action_dim=2), torch.zeros(1, 3, 2), rtol=0, atol=0)
    # A full-horizon mean is used as-is.
    full = torch.ones(1, 3, 2)
    torch.testing.assert_close(planner.plan(history, goal, action_dim=2, init_mean=full), full, rtol=0, atol=0)
    for bad in (torch.zeros(1, 4, 2), torch.zeros(2, 2, 2)):
        with pytest.raises(ValueError, match="init_mean"):
            planner.plan(history, goal, action_dim=2, init_mean=bad)


class _AdditiveLeWAM(torch.nn.Module):
    """LeWAM stand-in with exact dynamics z' = z + a (frameskip 1, A = z_dim = 2) and a policy that
    returns its flow noise, so the proposals are the generator's draws."""

    frameskip, action_raw_dim, z_dim, num_actions_pred, num_states_pred = 1, 2, 2, 3, 1
    goal_type, goal_cond, state_head = "sampled", True, "mse"

    def __init__(self):
        super().__init__()
        self.policy_inputs = []

    def encode_pixels(self, pixels):
        return pixels.flatten(2)  # (B, T, 1, 1, 2) -> (B, T, 2)

    def sample_action_noise(self, batch_size, device, generator=None):
        return torch.randn(batch_size, self.num_actions_pred, 2, generator=generator)

    def sample_state_noise(self, batch_size, device, generator=None):
        return torch.randn(batch_size, 1, 2, generator=generator)

    def predict_actions(self, history, pad, z_goal=None, h_norm=None, action_noise=None, generator=None):
        self.policy_inputs.append((pad.clone(), h_norm.clone()))
        return action_noise

    def predict_states(self, history, pad, actions, state_noise=None, generator=None):
        return history[:, -1:] + actions[:, :1]


def _pixels(points):
    """(B, T, 2) latents -> (B, T, 1, 1, 2) 'frames' the stand-in encodes back to them."""
    return points[:, :, None, None, :]


def test_lewam_planner_best_of_k_picks_the_cheapest_policy_sample():
    from cleanjepa import LeWAMPlanner

    model = _AdditiveLeWAM()
    start, goal = torch.tensor([[[0.0, 0.0]]]), torch.tensor([[[0.4, -0.3]]])
    planner = LeWAMPlanner(model, horizon=1, num_proposals=6, grad_steps=0, generator=torch.Generator().manual_seed(0))
    plan = planner.plan(_pixels(start), _pixels(goal))
    proposals = torch.randn(6, 3, 2, generator=torch.Generator().manual_seed(0))[:, 0]  # first action of each sample
    best = ((proposals - goal[0, 0]).pow(2).mean(-1)).argmin()
    assert plan.shape == (1, 1, 2) and torch.equal(plan[0, 0], proposals[best])


def test_lewam_planner_gradient_steps_reach_the_exact_action():
    from cleanjepa import LeWAMPlanner

    model = _AdditiveLeWAM()
    start, goal = torch.tensor([[[0.1, 0.2]], [[0.0, 0.0]]]), torch.tensor([[[0.6, -0.3]], [[-0.2, 0.25]]])
    planner = LeWAMPlanner(model, horizon=1, num_proposals=4, grad_steps=300, lr=0.02, grad_clip=0.0,
                           generator=torch.Generator().manual_seed(1))  # fmt: skip
    plan = planner.plan(_pixels(start), _pixels(goal))
    assert torch.allclose(plan[:, 0], (goal - start)[:, 0], atol=5e-3)  # z + a = goal


def test_lewam_planner_scores_the_goal_step_and_conditions_on_the_horizon_left():
    """steps_to_goal=2 of horizon 4 imagines 2 steps and scores the second; the policy sees horizons 2 and 1."""
    from cleanjepa import LeWAMPlanner

    model = _AdditiveLeWAM()
    planner = LeWAMPlanner(model, horizon=4, num_proposals=3, grad_steps=0, h_max=4, generator=torch.Generator().manual_seed(2))
    pad = torch.tensor([[True, False]])
    plan = planner.plan(_pixels(torch.zeros(1, 2, 2)), _pixels(torch.ones(1, 1, 2)), history_pad=pad,
                        steps_to_goal=torch.tensor([2.0]))  # fmt: skip
    assert plan.shape == (1, 2, 2)
    (pad0, h0), (pad1, h1) = model.policy_inputs
    assert pad0.tolist() == [[True, False]] * 3 and pad1.tolist() == [[False, False]] * 3  # imagined frames are real
    assert torch.allclose(h0, torch.full((3,), 2 / 4)) and torch.allclose(h1, torch.full((3,), 1 / 4))
    # All four steps' noise was drawn up front: 4 x (action noise), then nothing else for an MSE state head.
    gen = torch.Generator().manual_seed(2)
    draws = [torch.randn(3, 3, 2, generator=gen) for _ in range(4)]
    cost = (draws[0][:, 0] + draws[1][:, 0] - 1).pow(2).mean(-1)
    assert torch.equal(plan[0], torch.stack([draws[0][cost.argmin(), 0], draws[1][cost.argmin(), 0]]))


def test_lewam_planner_refuses_terminal_goals_and_models_without_dynamics():
    from cleanjepa import LeWAMPlanner

    model = _AdditiveLeWAM()
    model.goal_type = "terminal"
    with pytest.raises(ValueError, match="terminal"):
        LeWAMPlanner(model)
    model.goal_type, model.num_states_pred = "sampled", 0
    with pytest.raises(ValueError, match="dynamics"):
        LeWAMPlanner(model)


def test_lewam_history_validation_left_padding_and_refinement_clipping():
    from cleanjepa import LeWAM, LeWAMPlanner, ViTEncoder

    torch.manual_seed(0)
    enc = ViTEncoder(img_size=16, patch_size=8, embed_dim=16, depth=1, heads=2, mlp_ratio=2.0)
    lewam = LeWAM(
        encoder=enc, action_dim=2, frameskip=1, z_dim=16, proj_hidden=32,
        d_model=16, n_heads=2, depth=1, history_len=2, num_states_pred=2, num_actions_pred=2,
    ).eval()

    # forward_mot rejects wrong history length or pad shape instead of broadcasting.
    z1 = lewam.encode_pixels(torch.randn(2, 1, 3, 16, 16))
    with pytest.raises(ValueError, match="history_len=2"):
        lewam.predict_states(z1, torch.zeros(2, 2, dtype=torch.bool), torch.zeros(2, 2, 2))
    z2 = lewam.encode_pixels(torch.randn(2, 2, 3, 16, 16))
    with pytest.raises(ValueError, match="history_pad"):
        lewam.predict_states(z2, torch.zeros(2, 1, dtype=torch.bool), torch.zeros(2, 2, 2))

    # Shorter history (H=1 for history_len=2) left-pads with pad=[True, False] in both plan and rollout.
    px1 = torch.randn(1, 1, 3, 16, 16)
    goal = torch.randn(1, 1, 3, 16, 16)
    pad_explicit = torch.tensor([[True, False]])
    p_short = LeWAMPlanner(
        lewam, horizon=2, num_proposals=3, grad_steps=1, lr=0.05, generator=torch.Generator().manual_seed(4)
    ).plan(px1, goal)
    p_padded = LeWAMPlanner(
        lewam, horizon=2, num_proposals=3, grad_steps=1, lr=0.05, generator=torch.Generator().manual_seed(4)
    ).plan(px1.expand(-1, 2, -1, -1, -1), goal, history_pad=pad_explicit)
    assert torch.equal(p_short, p_padded)

    roll_h1 = lewam.rollout(lewam.encode_pixels(px1), torch.randn(1, 2, 2))
    assert roll_h1.shape == (1, 3, 16)
    with pytest.raises(ValueError, match="history_len=2"):
        LeWAMPlanner(lewam, horizon=1, num_proposals=1, grad_steps=0).plan(
            px1.expand(-1, 3, -1, -1, -1), goal
        )

    # action_clip bounds the returned plan even at lr=0 when proposals exceed the clip bound.
    with torch.no_grad():
        for mod in lewam.action_out.modules():
            if isinstance(mod, torch.nn.Linear) and mod.bias is not None:
                mod.bias.fill_(5.0)
    clipped = LeWAMPlanner(
        lewam, horizon=2, num_proposals=4, grad_steps=1, lr=0.0, action_clip=0.5,
        generator=torch.Generator().manual_seed(0),
    ).plan(px1.expand(-1, 2, -1, -1, -1), goal)
    assert float(clipped.abs().max()) <= 0.5 + 1e-6

    # Per-proposal grad_clip: batching B=2 tasks matches independent B=1 runs exactly.
    class _FixedProposalLeWAM(_AdditiveLeWAM):
        def sample_action_noise(self, batch_size, device, generator=None):
            return torch.zeros(batch_size, self.num_actions_pred, 2, device=device)

    add_m = _FixedProposalLeWAM()
    s0, g0 = torch.tensor([[[0.0, 0.0]]]), torch.tensor([[[10.0, 0.0]]])
    s1, g1 = torch.tensor([[[0.0, 0.0]]]), torch.tensor([[[0.0, 5.0]]])
    kw = dict(horizon=1, num_proposals=1, grad_steps=3, lr=0.1, grad_clip=0.5, action_clip=0.0)
    batched = LeWAMPlanner(add_m, **kw).plan(
        _pixels(torch.cat([s0, s1], dim=0)), _pixels(torch.cat([g0, g1], dim=0))
    )
    single0 = LeWAMPlanner(add_m, **kw).plan(_pixels(s0), _pixels(g0))
    single1 = LeWAMPlanner(add_m, **kw).plan(_pixels(s1), _pixels(g1))
    torch.testing.assert_close(batched[:1], single0, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(batched[1:], single1, rtol=1e-6, atol=1e-6)


class _AdditiveIntactModel(torch.nn.Module):
    """World model stand-in with exact dynamics z' = z + a (A = D = 2), whose actor's mean action is
    its intent. It records the previous action the actor sees at each call."""

    history_size, representation = 3, "cls"

    def __init__(self):
        super().__init__()
        self.prev_seen = []
        self.intent_actor = self._actor

    def _actor(self, z, intent, prev_emb):
        self.prev_seen.append(prev_emb.clone())
        return intent, torch.zeros_like(intent)

    def encode_pixels(self, pixels):
        return pixels.flatten(2)  # (B, T, 1, 1, 2) -> (B, T, 2)

    def encode_actions(self, actions):
        return actions

    def predict(self, emb, act_emb):
        return emb + act_emb  # The next latent after every context frame.


@pytest.mark.parametrize(
    "mode,expected",
    [
        # Goal displacement: the first action reaches the goal, after which the intent is zero.
        ("goal_displacement", [[0.6, -0.3], [0.0, 0.0], [0.0, 0.0]]),
        # Waypoint: one third of the remaining displacement, then half of what is left, then the rest.
        ("waypoint", [[0.2, -0.1], [0.2, -0.1], [0.2, -0.1]]),
    ],
)
def test_direct_planner_follows_the_goal_intent_without_search(mode, expected):
    from cleanjepa import DirectPlanner, build_planner

    model = _AdditiveIntactModel()
    start, goal = torch.tensor([[[0.0, 0.0]]]), torch.tensor([[[0.6, -0.3]]])
    history = torch.cat([start, start], dim=1)  # (1, 2, 2): two history frames.
    past = torch.tensor([[[0.5, 0.5]]])  # (1, H - 1, A): the action that led to the newest frame.
    planner = build_planner("direct", model, horizon=3, num_samples=0, n_steps=0, intent_mode=mode)
    assert isinstance(planner, DirectPlanner)
    plan = planner.plan(_pixels(history), _pixels(goal), action_dim=2, past_actions=past)
    torch.testing.assert_close(plan, torch.tensor([expected]))
    # The actor sees the last past action first, then each action it planned.
    torch.testing.assert_close(torch.cat(model.prev_seen), torch.tensor([[0.5, 0.5], *expected[:2]]))


def test_direct_planner_needs_an_actor_and_a_valid_mode():
    from cleanjepa import DirectPlanner

    model = _AdditiveIntactModel()
    with pytest.raises(ValueError, match="intent mode"):
        DirectPlanner(model, horizon=2, intent_mode="search")
    model.intent_actor = None
    with pytest.raises(ValueError, match="INTACT actor"):
        DirectPlanner(model, horizon=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="compiled rollouts need CUDA")
def test_compiled_rollout_matches_eager_on_cuda():
    torch.manual_seed(0)
    model = JEPAWorldModel(
        _tiny_encoder(),
        action_dim=2,
        embed_dim=32,
        history_size=2,
        representation="cls",
        goal_critic=GoalValueCritic(32, hidden_dim=16, depth=1),
        action_proposer=ActionProposer(32, 2, hidden_dim=16, depth=1),
        **TINY_MODEL,
    ).to("cuda").eval()
    init_px, goal_px = torch.randn(1, 2, 3, 28, 28, device="cuda"), torch.randn(1, 1, 3, 28, 28, device="cuda")
    torch.manual_seed(0)
    eager = CEMSolver(model, horizon=2, num_samples=8, topk=2, n_steps=2).plan(init_px, goal_px, action_dim=2)
    torch.manual_seed(0)
    compiled_planner = CEMSolver(model, horizon=2, num_samples=8, topk=2, n_steps=2, compile_rollout=True)
    compiled = compiled_planner.plan(init_px, goal_px, action_dim=2)
    torch.testing.assert_close(compiled, eager, rtol=1e-4, atol=1e-4)
    assert compiled_planner._compiled_rollout is not None

    pw_eager = PlayWMPlanner(model, horizon=2, num_samples=8, max_batch=3, seed=0).plan(init_px, goal_px, action_dim=2)
    pw_compiled_planner = PlayWMPlanner(model, horizon=2, num_samples=8, max_batch=3, compile_rollout=True, seed=0)
    pw_compiled = pw_compiled_planner.plan(init_px, goal_px, action_dim=2)
    torch.testing.assert_close(pw_compiled, pw_eager, rtol=1e-4, atol=1e-4)
    assert pw_compiled_planner._compiled_rollout is not None

    lvl2 = HierarchicalLevel(
        input_dim=32, embed_dim=32, action_dim=4, temporal_stride=2, temporal_window_size=1,
        history_size=2, encoder_hidden_dim=32, predictor_depth=1, predictor_heads=4,
        predictor_dim_head=8, predictor_mlp_dim=64, projector_hidden_dim=64,
        action_encoder_dim=16, action_encoder_heads=2, action_encoder_layers=1,
    ).to("cuda")  # fmt: skip
    hjepa = HJEPAWorldModel(model, [lvl2]).eval()
    hj_eager = HierarchicalPlanner(
        hjepa, horizon=2, upper_horizon=2, num_samples=6, n_steps=2, max_batch=3, seed=0
    ).plan(init_px[:, :1], goal_px, action_dim=2)
    hj_compiled_planner = HierarchicalPlanner(
        hjepa, horizon=2, upper_horizon=2, num_samples=6, n_steps=2, max_batch=3, compile_rollout=True, seed=0
    )
    hj_compiled = hj_compiled_planner.plan(init_px[:, :1], goal_px, action_dim=2)
    torch.testing.assert_close(hj_compiled, hj_eager, rtol=1e-4, atol=1e-4)
    assert hj_compiled_planner._compiled_rollouts


def _active_cls_wm(history_size: int = 8) -> JEPAWorldModel:
    cfg = {**TINY_MODEL, "predictor_depth": 2}
    model = JEPAWorldModel(_tiny_encoder(), 2, 32, history_size, "cls", **cfg).eval()
    for blk in model.predictor.layers:
        torch.nn.init.normal_(blk.ada[-1].weight, std=0.2)
        torch.nn.init.normal_(blk.ada[-1].bias, std=0.2)
    return model


def test_shared_history_rollout_costs_chunking_and_isolation():
    torch.manual_seed(0)
    model = _active_cls_wm(history_size=8)
    init_px, goal_px = torch.randn(2, 8, 3, 28, 28), torch.randn(2, 1, 3, 28, 28)
    past, cands = torch.randn(2, 7, 2), torch.randn(2, 16, 3, 2)
    init_emb, past_a, goal_emb = prepare_context(model, init_px, goal_px, 2, past, 1)
    counts = [0]
    def count_qkv(_m, inp, _o):
        counts[0] += inp[0].numel() // 32
    hook = model.predictor.layers[0].to_qkv.register_forward_hook(count_qkv)
    eager = rollout_costs(model, init_emb, past_a, cands, goal_emb)
    flat_tok, counts[0] = counts[0], 0
    shared = rollout_costs(model, init_emb, past_a, cands, goal_emb, shared_history=True)
    hook.remove()
    assert flat_tok == 768 and counts[0] == 228 and shared.dtype == torch.float32
    torch.testing.assert_close(shared, eager, rtol=1e-4, atol=5e-5)
    assert torch.equal(shared.argmin(dim=1), eager.argmin(dim=1))
    orig_cost, seen = model.goal_cost, []
    def score(pred, goal):
        seen.append((pred.dtype, torch.is_autocast_cpu_enabled(), pred.size(0) * pred.size(1)))
        return orig_cost(pred, goal)
    model.goal_cost = score
    for cap, amp in ((7, "none"), (1, "none"), (7, "bf16")):
        seen.clear()
        got = rollout_costs(model, init_emb, past_a, cands, goal_emb, cap, amp, shared_history=True)
        assert seen and got.dtype == torch.float32
        assert all(d == torch.float32 and not ac and n <= cap for d, ac, n in seen)
        if amp == "none":
            torch.testing.assert_close(got, eager, rtol=1e-4, atol=5e-5)
    model.goal_cost = orig_cost
    pert_cands = cands.clone()
    pert_cands[:, 3] += 5.0
    pert = rollout_costs(model, init_emb, past_a, pert_cands, goal_emb, shared_history=True)
    keep = [i for i in range(16) if i != 3]
    torch.testing.assert_close(pert[:, keep], shared[:, keep], rtol=1e-5, atol=1e-5)
    assert (pert[:, 3] - shared[:, 3]).abs().min() > 1e-4
    with pytest.raises(ValueError, match="rollout_fn"):
        rollout_costs(model, init_emb, past_a, cands, goal_emb, None, "none", model.rollout, True)
    with pytest.raises(ValueError, match="eval"):
        rollout_costs(model.train(), init_emb, past_a, cands, goal_emb, shared_history=True)


def test_shared_history_planners_and_validation():
    torch.manual_seed(0)
    model = _active_cls_wm(history_size=4)
    init_px, goal_px = torch.randn(2, 4, 3, 28, 28), torch.randn(2, 1, 3, 28, 28)
    past = torch.randn(2, 3, 2)
    for make in (
        lambda sh: build_planner("cem", model, 3, 16, 2, max_batch=7, shared_history=sh),
        lambda sh: build_planner("mppi", model, 3, 16, 2, max_batch=7, shared_history=sh),
        lambda sh: CEMSolver(model, 3, 16, 2, 2, shared_history=sh),
        lambda sh: MPPISolver(model, 3, 16, 2, shared_history=sh),
    ):
        p0, p1 = make(False), make(True)
        assert not p0.shared_history and p1.shared_history
        torch.manual_seed(0)
        a0 = p0.plan(init_px, goal_px, action_dim=2, past_actions=past)
        torch.manual_seed(0)
        a1 = p1.plan(init_px, goal_px, action_dim=2, past_actions=past)
        torch.testing.assert_close(a1, a0, rtol=1e-4, atol=1e-4)
    patch_wm = JEPAWorldModel(_tiny_encoder(), 2, 32, representation="patches", **TINY_MODEL).eval()
    for bad in (
        lambda: CEMSolver(model, compile_rollout=True, shared_history=True),
        lambda: MPPISolver(model, compile_rollout=True, shared_history=True),
        lambda: build_planner("cem", model, 2, 8, 1, compile_rollout=True, shared_history=True),
        lambda: build_planner("mppi", model, 2, 8, 1, compile_rollout=True, shared_history=True),
        lambda: CEMSolver(_AdditiveModel(), shared_history=True),
        lambda: MPPISolver(patch_wm, shared_history=True),
        *[lambda n=n: build_planner(n, model, 2, 8, 1, shared_history=True)
          for n in ("grad", "direct", "playwm", "hjepa")],
    ):
        with pytest.raises(ValueError, match="shared_history"):
            bad()
    cem_tr = CEMSolver(model.train(), 2, 4, 1, 1, max_batch=1, shared_history=True)
    assert cem_tr.plan(init_px, goal_px, 2, past).shape == (2, 2, 2) and model.training
    model.rollout = model.rollout
    with pytest.raises(ValueError, match="shared_history"):
        CEMSolver(model, shared_history=True)


def test_eval_plan_shared_history():
    eval_plan = _load_recipe("eval_plan")
    model = _active_cls_wm(history_size=3)
    cpu_device = torch.device("cpu")

    for planner_name, expected_cls in (("cem", CEMSolver), ("mppi", MPPISolver)):
        for use_shared in (False, True):
            extra = ["--shared-history"] if use_shared else []
            args = eval_plan.parse_args(["--env", "toy", "--planner", planner_name, *extra])
            planner = eval_plan.make_planner(args, model, {}, cpu_device)
            assert isinstance(planner, expected_cls)
            assert planner.shared_history is use_shared

    custom_args = eval_plan.parse_args([
        "--env", "toy", "--planner", "cem", "--num-samples", "8",
        "--topk", "2", "--var-scale", "0.5", "--shared-history",
    ])
    custom_cem = eval_plan.make_planner(custom_args, model, {}, cpu_device)
    assert isinstance(custom_cem, CEMSolver) and custom_cem.shared_history is True
    assert (custom_cem.topk, custom_cem.var_scale) == (2, 0.5)

    for bad_planner in ("grad", "direct", "lewam", "playwm", "hjepa"):
        with pytest.raises(SystemExit):
            eval_plan.parse_args(["--env", "toy", "--planner", bad_planner, "--shared-history"])
    for planner_name in ("cem", "mppi"):
        with pytest.raises(SystemExit):
            eval_plan.parse_args([
                "--env", "toy", "--planner", planner_name,
                "--compile-rollout", "--shared-history",
            ])
