"""Tests for `recipes/bench_speed.py --mode branches` and Triton support checks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from helpers import _load_recipe

from cleanjepa.systems import prefix_attn_kernel
from cleanjepa.systems.prefix_attn_kernel import supports_branch_prefix_triton

CPU_IMPLS = {"loop", "folded", "shared_prefix_sdpa", "shared_prefix_packed"}


@pytest.mark.parametrize(("prefix_len", "depth"), [(6, 2), (0, 2), (6, 1), (0, 1)])
def test_branch_benchmark_matches_loop_outputs_and_gradients(prefix_len: int, depth: int) -> None:
    bench = _load_recipe("bench_speed")
    blocks, prefix, branches, target, impls = bench._build_branch_benchmark(
        2, prefix_len, 4, 3, 32, depth, 2, torch.device("cpu")
    )
    assert set(impls) == CPU_IMPLS
    tracked = (prefix, branches, *blocks.parameters())

    def _run(fn):
        out = fn(prefix, branches)
        loss = F.mse_loss(out.float(), target)
        return out.detach(), torch.autograd.grad(loss, tracked, allow_unused=True)

    ref_out, ref_grads = _run(impls["loop"])
    assert (ref_grads[0] is not None) == (prefix_len > 0)
    assert all(g is not None for g in ref_grads[1:])
    for name, fn in impls.items():
        if name != "loop":
            out, grads = _run(fn)
            torch.testing.assert_close(out, ref_out, atol=1e-5, rtol=1e-4)
            for g_ref, g in zip(ref_grads, grads, strict=True):
                assert (g is None) == (g_ref is None)
                if g_ref is not None:
                    torch.testing.assert_close(g, g_ref, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("depth", [3, 1])
def test_branch_benchmark_folded_final_proj_sees_only_target_tokens(depth: int) -> None:
    blocks, prefix, branches, _, impls = _load_recipe("bench_speed")._build_branch_benchmark(
        2, 6, 4, 3, 32, depth, 2, torch.device("cpu")
    )
    proj_shapes: list[tuple[int, ...]] = []
    for blk in blocks:
        blk.proj.register_forward_pre_hook(lambda _, inp: proj_shapes.append(tuple(inp[0].shape)))
    impls["folded"](prefix, branches)
    assert proj_shapes == [(6, 10, 32)] * (depth - 1) + [(6, 4, 32)]


def test_branch_benchmark_cpu_cli_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bench = _load_recipe("bench_speed")
    out_file = tmp_path / "branches.json"
    bench.main([
        "--mode", "branches", "--device", "cpu", "--batch-size", "2", "--pred-depth", "2",
        "--pred-dim", "32", "--pred-heads", "2", "--num-targets", "2",
        "--fixed-context-len", "6", "--fixed-target-len", "4",
        "--warmup", "1", "--steps", "2", "--out", str(out_file),
    ])
    payload = json.loads(capsys.readouterr().out)
    assert payload == json.loads(out_file.read_text()) and payload["mode"] == "branches"
    assert payload["shapes"] == {
        "batch_size": 2, "prefix_len": 6, "target_len": 4, "num_targets": 2,
        "dim": 32, "depth": 2, "heads": 2, "head_dim": 16,
    }
    assert set(payload["implementations"]) == CPU_IMPLS and "provenance" in payload
    for row in payload["implementations"].values():
        assert 0 < row["p10_ms"] <= row["median_ms"] <= row["p90_ms"]
        assert row["peak_memory_mb"] is None


def test_branch_benchmark_unsupported_controls(monkeypatch: pytest.MonkeyPatch) -> None:
    bench = _load_recipe("bench_speed")
    monkeypatch.setattr(prefix_attn_kernel, "HAS_TRITON", True)
    assert supports_branch_prefix_triton(64, "cuda", torch.bfloat16, prefix_len=8)
    for case in ((64, "cpu", torch.float32, 8), (48, "cuda", torch.bfloat16, 8),
                 (64, "cuda", torch.float64, 8), (64, "cuda", torch.bfloat16, 0)):
        assert not supports_branch_prefix_triton(*case)
    monkeypatch.setattr(prefix_attn_kernel, "HAS_TRITON", False)
    assert not supports_branch_prefix_triton(64, "cuda", torch.bfloat16, prefix_len=8)
    for bad in (["--amp", "fp8"], ["--compile", "default"], ["--amp", "fp16"],
                ["--fixed-context-len", "-1"], ["--pred-dim", "15", "--pred-heads", "2"]):
        with pytest.raises(SystemExit):
            bench.main(["--mode", "branches", "--device", "cpu", *bad])
