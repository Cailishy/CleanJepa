"""Acceleration helpers, provenance, determinism, the speed benchmark, and the public API."""

import ast
import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from helpers import _load_recipe, _tiny_encoder

import cleanjepa
from cleanjepa import (
    CEMSolver,
    JEPAWorldModel,
    all_gather_with_grad,
    cleanup_distributed,
    enable_fast_math,
    gpu_normalize_pixels,
    init_distributed,
    make_adamw,
    maybe_compile,
    pick_device,
    synchronize,
)


def test_accel_primitives_and_cem_clip():
    enable_fast_math()
    mod = torch.nn.Linear(8, 8)
    assert maybe_compile(mod, mode="none") is mod
    opt = make_adamw(mod.parameters(), lr=1e-3, weight_decay=1e-2, device=torch.device("cpu"))
    assert isinstance(opt, torch.optim.AdamW)

    # Device and weight_decay default cleanly when omitted.
    opt_auto = make_adamw(mod.parameters(), lr=1e-3)
    assert isinstance(opt_auto, torch.optim.AdamW)
    assert opt_auto.param_groups[0]["weight_decay"] == 0.0
    assert len(opt_auto.param_groups[0]["params"]) == 2


def test_make_adamw_preserves_generator_params_on_fused_fallback(monkeypatch):
    """A generator passed to make_adamw must not be exhausted if fused=True raises."""
    mod = torch.nn.Linear(4, 4)
    real_adamw = torch.optim.AdamW
    calls: list[dict] = []

    def fake_adamw(params, **kwargs):
        # Consume the iterable the way torch.optim.AdamW does before rejecting fused=True.
        materialized = list(params)
        calls.append({"n_params": len(materialized), "fused": kwargs.get("fused", False)})
        if kwargs.get("fused"):
            raise RuntimeError("fused unsupported on test device")
        return real_adamw(materialized, **kwargs)

    monkeypatch.setattr(torch.optim, "AdamW", fake_adamw)
    opt = make_adamw(mod.parameters(), lr=1e-3, weight_decay=1e-4, device="cuda")
    assert isinstance(opt, real_adamw)
    assert calls == [{"n_params": 2, "fused": True}, {"n_params": 2, "fused": False}]
    assert len(opt.param_groups[0]["params"]) == 2

    raw_u8 = torch.randint(0, 256, (2, 4, 3, 32, 32), dtype=torch.uint8)
    normed = gpu_normalize_pixels(raw_u8, img_size=28)
    assert normed.shape == (2, 4, 3, 28, 28)
    assert normed.dtype == torch.float32
    assert torch.isfinite(normed).all()

    rank, world_size, dev = init_distributed()
    assert rank == 0 and world_size == 1 and isinstance(dev, torch.device)
    x_dist = torch.randn(4, 8, requires_grad=True)
    assert all_gather_with_grad(x_dist) is x_dist
    cleanup_distributed()

    enc = _tiny_encoder()
    model = JEPAWorldModel(
        enc, action_dim=2, embed_dim=32, history_size=2,
        predictor_depth=1, predictor_heads=4, predictor_dim_head=8, predictor_mlp_dim=64, projector_hidden_dim=64,
    ).eval()
    cem = CEMSolver(model, horizon=3, num_samples=16, topk=4, n_steps=2, action_clip=0.5)
    plan = cem.plan(torch.randn(2, 1, 3, 28, 28), torch.randn(2, 1, 3, 28, 28), action_dim=2)
    assert plan.abs().max() <= 0.5 + 1e-5


def test_provenance_records_the_commit_the_process_imported(monkeypatch):
    # A long run whose checkout switches branches before it writes its result must still record the
    # commit of the code it loaded; reading git when the result is written relabels it.
    from cleanjepa import provenance

    before = provenance.run_metadata()
    monkeypatch.setattr(provenance, "_git", lambda *args: "f" * 40)  # The checkout moved on.
    after = provenance.run_metadata()
    assert (after["git_commit"], after["git_dirty"]) == (before["git_commit"], before["git_dirty"])


def test_provenance_ignores_a_checkout_the_package_is_only_nested_in(monkeypatch, tmp_path):
    # git searches parent directories: a package installed under another project's checkout must
    # not record that project's commit.
    from cleanjepa import provenance

    monkeypatch.setattr(provenance, "_git", lambda *args: str(provenance._REPO))
    assert provenance._own_checkout()
    monkeypatch.setattr(provenance, "_git", lambda *args: str(tmp_path))  # An enclosing checkout.
    assert not provenance._own_checkout()
    monkeypatch.setattr(provenance, "_git", lambda *args: None)  # Not in a checkout, or no git.
    assert not provenance._own_checkout()


def test_run_metadata_records_the_device_the_run_used(monkeypatch):
    from cleanjepa import provenance

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: "Fake GPU")
    monkeypatch.setattr(torch.backends.cudnn, "version", lambda: None)  # The real one needs a visible GPU.
    monkeypatch.setattr(provenance.platform, "processor", lambda: "Fake CPU")
    assert provenance.run_metadata()["device"] == "Fake GPU"  # No device given: the current behavior.
    assert provenance.run_metadata(torch.device("cuda"))["device"] == "Fake GPU"
    assert provenance.run_metadata(torch.device("cpu"))["device"] == "Fake CPU"  # CPU forced on a CUDA machine.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert provenance.run_metadata(torch.device("mps"))["device"] == "mps"
    assert provenance.run_metadata()["device"] == "Fake CPU"
    from cleanjepa.results import make_result

    assert make_result("k", {}, {}, device=torch.device("mps"))["provenance"]["device"] == "mps"


def test_run_metadata_handles_cuda_available_with_zero_devices(monkeypatch):
    from cleanjepa import provenance

    def fail(*args, **kwargs):
        raise AssertionError("CUDA device query should not run when device_count() == 0")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_name", fail)
    monkeypatch.setattr(torch.backends.cudnn, "version", fail)
    monkeypatch.setattr(provenance.platform, "processor", lambda: "Fake CPU")
    meta = provenance.run_metadata()
    assert meta["cuda"] is None
    assert meta["cudnn"] is None
    assert meta["device"] == "Fake CPU"


def test_package_version_matches_pyproject():
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
    assert match is not None
    assert cleanjepa.__version__ == match.group(1)


def test_provenance_and_dataset_fingerprint(tmp_path):
    from cleanjepa import file_fingerprint, run_metadata

    meta = run_metadata()
    for key in ("git_commit", "git_dirty", "python", "torch", "device", "argv", "deterministic", "time_utc"):
        assert key in meta
    json.dumps(meta)  # Must be storable in JSON results.
    data = tmp_path / "data.bin"
    data.write_bytes(bytes(range(256)) * 50_000)
    first = file_fingerprint(data, chunk=1024)
    assert first == file_fingerprint(data, chunk=1024)
    with data.open("r+b") as f:  # One changed byte in the middle is detected.
        f.seek(len(bytes(range(256)) * 25_000))
        f.write(b"\xff")
    assert file_fingerprint(data, chunk=1024) != first


def test_enable_determinism_sets_and_restores_flags():
    from cleanjepa import enable_determinism

    saved = (torch.are_deterministic_algorithms_enabled(), torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
    try:
        enable_determinism()
        assert torch.are_deterministic_algorithms_enabled() and not torch.backends.cudnn.benchmark
        assert torch.backends.cudnn.deterministic and os.environ["CUBLAS_WORKSPACE_CONFIG"]
    finally:
        torch.use_deterministic_algorithms(saved[0])
        torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = saved[1], saved[2]


def test_bench_speed_reports_protocol(monkeypatch, tmp_path):
    out = tmp_path / "bench.json"
    argv = ["bench_speed.py", "--img-size", "28", "--patch-size", "7", "--embed-dim", "32", "--enc-depth", "1"]
    argv += ["--enc-heads", "4", "--pred-depth", "1", "--batch-size", "2", "--warmup", "1", "--steps", "3", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    _load_recipe("bench_speed").main()
    result = json.loads(out.read_text())
    assert result["p10_ms"] <= result["median_ms"] <= result["p90_ms"]
    assert result["config"]["steps"] == 3 and "provenance" in result


@pytest.mark.parametrize("planner", ["cem", "mppi", "grad"])
@pytest.mark.parametrize("amp", ["none", "bf16"])
def test_bench_speed_plan_mode_reports_protocol(monkeypatch, tmp_path, planner, amp):
    out = tmp_path / "bench_plan.json"
    argv = [
        "bench_speed.py", "--mode", "plan", "--planner", planner, "--amp", amp,
        "--img-size", "28", "--patch-size", "7", "--embed-dim", "32", "--enc-depth", "1",
        "--enc-heads", "4", "--pred-depth", "1", "--batch-size", "2", "--history-size", "2",
        "--action-dim", "2", "--horizon", "2", "--num-samples", "4", "--plan-iters", "1",
        "--warmup", "0", "--steps", "2", "--out", str(out),
    ]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    bench = _load_recipe("bench_speed")
    ticks = iter([0.0, 0.010, 1.0, 1.030])  # Two plans taking 10 and 30 ms.
    monkeypatch.setattr(bench, "time", SimpleNamespace(perf_counter=ticks.__next__))
    bench.main()
    result = json.loads(out.read_text())
    assert result["mode"] == "plan" and result["planner"] == planner
    assert result["median_ms"] == 20.0
    assert result["plans_per_s"] == 50.0
    assert result["p10_ms"] <= result["median_ms"] <= result["p90_ms"]
    assert result["config"]["steps"] == 2 and result["config"]["amp"] == amp
    assert "provenance" in result and "peak_memory_mb" in result


def test_bench_speed_plan_compiled_rollout_flag(monkeypatch, tmp_path):
    out = tmp_path / "bench_plan.json"
    argv = [
        "bench_speed.py", "--mode", "plan", "--planner", "cem", "--compile-rollout",
        "--img-size", "28", "--patch-size", "7", "--embed-dim", "32", "--enc-depth", "1",
        "--enc-heads", "4", "--pred-depth", "1", "--batch-size", "2", "--history-size", "2",
        "--action-dim", "2", "--horizon", "2", "--num-samples", "4", "--plan-iters", "1",
        "--warmup", "0", "--steps", "3", "--out", str(out),
    ]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    _load_recipe("bench_speed").main()
    result = json.loads(out.read_text())
    assert result["config"]["compile_rollout"] is True
    assert result["mode"] == "plan" and result["planner"] == "cem"


def test_bench_speed_plan_shared_history(tmp_path):
    bench = _load_recipe("bench_speed")
    base_args = [
        "--mode", "plan", "--device", "cpu", "--img-size", "16", "--patch-size", "8",
        "--embed-dim", "16", "--enc-depth", "1", "--enc-heads", "2", "--pred-depth", "1",
        "--pred-heads", "2", "--pred-dim-head", "8", "--pred-mlp-dim", "32",
        "--projector-hidden-dim", "32", "--batch-size", "2", "--history-size", "3",
        "--action-dim", "2", "--horizon", "2", "--num-samples", "4", "--plan-iters", "1",
        "--warmup", "0", "--steps", "1",
    ]
    for planner_name in ("cem", "mppi"):
        for use_shared in (False, True):
            out_path = tmp_path / f"bench_{planner_name}_{use_shared}.json"
            extra = ["--shared-history"] if use_shared else []
            bench.main([*base_args, "--planner", planner_name, *extra, "--out", str(out_path)])
            result = json.loads(out_path.read_text())
            assert result["mode"] == "plan" and result["planner"] == planner_name
            assert result["config"]["shared_history"] is use_shared

    invalid_argvs = [
        ["--mode", "train", "--shared-history"],
        ["--mode", "hjepa", "--shared-history"],
        ["--mode", "plan", "--planner", "grad", "--shared-history"],
        ["--mode", "plan", "--planner", "cem", "--compile-rollout", "--shared-history"],
    ]
    for bad_argv in invalid_argvs:
        with pytest.raises(SystemExit):
            bench.main(bad_argv)


@pytest.mark.parametrize("amp", ["fp16", "fp8"])
def test_bench_speed_plan_mode_rejects_training_only_amp(monkeypatch, amp):
    argv = ["bench_speed.py", "--mode", "plan", "--amp", amp]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match=amp):
        _load_recipe("bench_speed").main()


@pytest.mark.parametrize("method", ["visreg", "svreg"])
def test_bench_speed_pretrain_reg_protocol(monkeypatch, tmp_path, method):
    out = tmp_path / "bench_pretrain.json"
    argv = [
        "bench_speed.py", "--mode", "image_pretrain", "--method", method, "--device", "cpu",
        "--img-size", "16", "--patch-size", "8", "--embed-dim", "16", "--enc-depth", "1",
        "--enc-heads", "2", "--pred-dim", "16", "--pred-depth", "1", "--pred-heads", "2",
        "--num-global-views", "2", "--num-local-views", "2", "--num-proj", "8",
        "--batch-size", "2", "--warmup", "0", "--steps", "2", "--out", str(out),
    ]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    _load_recipe("bench_speed").main()
    result = json.loads(out.read_text())
    assert result["mode"] == "image_pretrain" and result["method"] == method
    assert result["p10_ms"] <= result["median_ms"] <= result["p90_ms"]
    assert "images_per_s" in result and "provenance" in result


@pytest.mark.parametrize("amp", ["none", "bf16"])
def test_bench_speed_hjepa_protocol(tmp_path, amp):
    out = tmp_path / "hjepa.json"
    args = [
        "--mode", "hjepa", "--device", "cpu", "--amp", amp,
        "--img-size", "16", "--patch-size", "8", "--embed-dim", "16", "--enc-depth", "1",
        "--enc-heads", "2", "--pred-depth", "1", "--pred-heads", "2", "--pred-dim-head", "8",
        "--pred-mlp-dim", "32", "--projector-hidden-dim", "32", "--num-proj", "8",
        "--batch-size", "2", "--warmup", "0", "--steps", "2", "--out", str(out),
    ]  # fmt: skip
    _load_recipe("bench_speed").main(args)
    result = json.loads(out.read_text())
    assert result["mode"] == "hjepa" and result["config"]["amp"] == amp
    assert 0 < result["p10_ms"] <= result["median_ms"] <= result["p90_ms"]
    assert result["trajectories_per_s"] > 0 and result["params_m"] > 0
    assert result["peak_memory_mb"] is None and "provenance" in result


def test_bench_speed_hjepa_requires_cls():
    with pytest.raises(SystemExit, match="--rep cls"):
        _load_recipe("bench_speed").main(["--mode", "hjepa", "--rep", "patches"])


def test_bench_speed_fp8_missing_torchao(monkeypatch):
    from cleanjepa.systems import scaling

    def missing():
        raise ImportError("apply_fp8 requires optional dependency 'torchao'. Install it with `pip install torchao`.")

    monkeypatch.setattr(scaling, "_resolve_torchao_fp8", missing)
    argv = [
        "bench_speed.py", "--mode", "train", "--amp", "fp8",
        "--img-size", "16", "--patch-size", "8", "--embed-dim", "16", "--enc-depth", "1",
        "--enc-heads", "2", "--pred-depth", "1", "--batch-size", "2", "--warmup", "0", "--steps", "1",
    ]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ImportError, match="pip install torchao"):
        _load_recipe("bench_speed").main()


def test_bench_speed_fp8_mocked_conversion(monkeypatch, tmp_path):
    bench = _load_recipe("bench_speed")
    converted: list[str] = []

    def fake_apply(module, *, recipe="tensorwise", **kwargs):
        converted.append(recipe)
        return module

    monkeypatch.setattr(bench, "apply_fp8", fake_apply)
    out = tmp_path / "bench_fp8.json"
    argv = [
        "bench_speed.py", "--mode", "image_pretrain", "--method", "lejepa", "--amp", "fp8",
        "--fp8-recipe", "rowwise", "--img-size", "16", "--patch-size", "8", "--embed-dim", "16",
        "--enc-depth", "1", "--enc-heads", "2", "--pred-dim", "16", "--pred-depth", "1",
        "--pred-heads", "2", "--num-global-views", "2", "--num-local-views", "2",
        "--num-proj", "8", "--batch-size", "2", "--warmup", "0", "--steps", "2", "--out", str(out),
    ]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    bench.main()
    result = json.loads(out.read_text())
    assert converted and set(converted) == {"rowwise"}
    assert result["config"]["amp"] == "fp8" and result["config"]["fp8_recipe"] == "rowwise"


def test_public_api_exports_resolve():
    import importlib

    assert len(set(cleanjepa.__all__)) == len(cleanjepa.__all__)
    assert all(hasattr(cleanjepa, name) for name in cleanjepa.__all__)
    expected = {
        "latent_diagnostics", "effective_rank", "rollout_mse",
        "make_result", "write_result", "load_results", "summarize", "wilson", "paired_p",
        "build_world_model", "load_world_model", "save_world_model", "load_world_model_for_eval",
        "FrozenFeatureDataset", "build_frozen_feature_cache", "frozen_cache_key",
        "HDF5TrajectoryDataset", "HFImageDataset", "ImageFolderDataset", "SyntheticImageDataset",
        "resolve_data", "split_episodes", "Grid9World", "eval_mode",
        "FP8_RECIPES", "apply_fp8", "default_fp8_module_filter", "strip_fp8_tensor",
        "MaskedPredictor", "build_image_dataset", "LARS", "constant_lr", "linear_warmup_weight",
        "load_encoder_checkpoint", "VISReg", "HJEPAWorldModel", "HierarchicalPlanner",
    }  # fmt: skip
    assert expected <= set(cleanjepa.__all__)
    for subpkg in (
        "configs", "data", "hub", "masking", "models", "optim", "planners", "probes", "regularizers",
        "systems", "worlds",
    ):
        mod = importlib.import_module(f"cleanjepa.{subpkg}")
        assert len(set(mod.__all__)) == len(mod.__all__)
        assert all(hasattr(mod, name) for name in mod.__all__)


def test_recipes_import_only_public_library_names():
    # Recipes are standalone scripts: no recipe imports another recipe or a private library name.
    recipes = Path(__file__).resolve().parents[1] / "recipes"
    names = {path.stem for path in recipes.glob("*.py")}
    for path in sorted(recipes.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules, imported = [a.name for a in node.names], []
            elif isinstance(node, ast.ImportFrom):
                modules, imported = [node.module or ""], [a.name for a in node.names]
            else:
                continue
            for module in modules:
                parts = module.split(".")
                assert parts[0] not in names, f"{path.name} imports the recipe {module}"
                if parts[0] == "cleanjepa":
                    assert not any(p.startswith("_") for p in parts), f"{path.name} imports {module}"
                    assert not any(n.startswith("_") for n in imported), f"{path.name} imports {imported} from {module}"


def test_pick_device_prefers_cuda_then_mps_then_cpu(monkeypatch):
    for cuda, mps, expected in ((True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")):
        monkeypatch.setattr(torch.cuda, "is_available", lambda cuda=cuda: cuda)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda mps=mps: mps)
        assert pick_device("auto").type == expected
    assert pick_device("cpu") == torch.device("cpu")


@pytest.mark.skipif(os.environ.get("CLEANJEPA_TEST_CUDA") == "1", reason="the CUDA-only run keeps the GPU visible")
def test_suite_is_pinned_to_the_cpu():
    # conftest.py: recipes under test pick "auto" devices, and their known answers assume the CPU.
    assert pick_device("auto") == torch.device("cpu")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"


def test_pick_device_refuses_an_unavailable_backend(monkeypatch):
    # A latency measured on the CPU must not be reported as an MPS or CUDA number.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="MPS is not available"):
        pick_device("mps")
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        pick_device("cuda:1")


def test_synchronize_waits_on_the_device_backend(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: calls.append(("cuda", device)))
    monkeypatch.setattr(torch.mps, "synchronize", lambda: calls.append(("mps", None)))
    synchronize(torch.device("cpu"))
    synchronize(torch.device("mps"))
    synchronize(torch.device("cuda", 0))
    assert calls == [("mps", None), ("cuda", torch.device("cuda", 0))]
