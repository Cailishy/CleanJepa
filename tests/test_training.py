"""cleanjepa.training: resume checks, run directories, seeding, the LR schedule, and AMP modes."""

import json
import math

import pytest
import torch

from cleanjepa.training import (
    NOT_RECORDED,
    append_jsonl,
    autocast_context,
    make_grad_scaler,
    multiview_prediction_loss,
    prepare_save_dir,
    prune_checkpoints,
    resolve_amp,
    resume_mismatches,
    seed_epoch,
    warmup_cosine,
)


def test_multiview_loss_keeps_global_center_and_gradient_in_fp32() -> None:
    z = torch.tensor([256, 258, 260, 258], dtype=torch.bfloat16).view(1, 4, 1).requires_grad_()
    loss, center = multiview_prediction_loss(z, 2)
    # The midpoint of the two global views is not representable in BF16.
    torch.testing.assert_close(center, torch.tensor([[[257.0]]]))
    torch.testing.assert_close(loss, torch.tensor(3.0))
    (grad,) = torch.autograd.grad(loss, z)
    torch.testing.assert_close(grad.flatten().float(), torch.tensor([-1.5, -0.5, 1.5, 0.5]))
    for n in (0, 5):
        with pytest.raises(ValueError, match="num_global"):
            multiview_prediction_loss(z, n)


def test_resume_mismatches_free_legacy_and_scoped_keys():
    saved = {"lr": 1e-3, "epochs": 2, "save_dir": "a", "rdm_p": 1.0, "reg": "sigreg"}
    current = {"lr": 1e-3, "epochs": 3, "save_dir": "b", "rdm_p": 2.0, "quad": "trapezoid", "new": 1, "reg": "sigreg"}
    found = resume_mismatches(
        saved, current, free={"save_dir"}, legacy={"quad": "hermite"}, scoped={"rdm_p": "rdmreg"}, scope="sigreg"
    )
    # In the order of `current`: rdm_p is skipped (another regularizer's key), quad falls back to its
    # legacy value, and a key that is neither saved nor legacy is reported as not recorded.
    assert found == [("epochs", 2, 3), ("quad", "hermite", "trapezoid"), ("new", NOT_RECORDED, 1)]
    assert resume_mismatches(saved, current, free=current) == []
    # With its own regularizer the scoped key is compared.
    assert ("rdm_p", 1.0, 2.0) in resume_mismatches(saved, current, scoped={"rdm_p": "rdmreg"}, scope="rdmreg")


def test_prepare_save_dir_truncates_on_resume_and_refuses_other_runs(tmp_path):
    prepare_save_dir(tmp_path, None, 0)  # An empty directory is accepted.
    for step in (5, 10, 15):
        append_jsonl(tmp_path / "metrics.jsonl", {"step": step})
    with pytest.raises(SystemExit, match="another run"):
        prepare_save_dir(tmp_path, None, 0)
    prepare_save_dir(tmp_path, str(tmp_path / "epoch_01.pt"), 10)
    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert rows == [{"step": 5}, {"step": 10}]

    # Resuming from a checkpoint in another directory starts a new run there.
    other = tmp_path / "other"
    other.mkdir()
    (other / "epoch_02.pt").write_bytes(b"")
    with pytest.raises(SystemExit, match="another run"):
        prepare_save_dir(other, str(tmp_path / "epoch_01.pt"), 10)


def test_prune_checkpoints_orders_by_epoch_number(tmp_path):
    for epoch in (1, 2, 9, 10):
        (tmp_path / f"epoch_{epoch:02d}.pt").write_text("", encoding="utf-8")
    (tmp_path / "epoch_best.pt").write_text("", encoding="utf-8")  # Not an epoch number: never pruned.
    assert prune_checkpoints(tmp_path, keep_last=0) == []
    removed = prune_checkpoints(tmp_path, keep_last=2)
    assert sorted(path.name for path in removed) == ["epoch_01.pt", "epoch_02.pt"]
    assert sorted(path.name for path in tmp_path.glob("epoch_*.pt")) == ["epoch_09.pt", "epoch_10.pt", "epoch_best.pt"]


def test_append_jsonl_creates_parent_and_appends(tmp_path):
    path = tmp_path / "a" / "b.jsonl"
    append_jsonl(path, {"x": 1})
    append_jsonl(path, {"y": [2, 3]})
    assert path.read_text() == '{"x": 1}\n{"y": [2, 3]}\n'


def test_seed_epoch_seeds_global_and_extra_generators():
    gen = torch.Generator()
    assert seed_epoch(3, 2, gen) == 3 * 100_003 + 2
    first = (torch.rand(3), torch.rand(3, generator=gen))
    seed_epoch(3, 2, gen)
    second = (torch.rand(3), torch.rand(3, generator=gen))
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])
    assert torch.equal(first[0], first[1])  # Both start from the same epoch seed.


def test_warmup_cosine_known_values():
    f = warmup_cosine(total_steps=10, warmup_steps=2)
    assert [f(0), f(1)] == [0.5, 1.0]
    assert f(2) == 1.0 and f(10) == pytest.approx(0.0, abs=1e-12)
    assert f(6) == pytest.approx(0.5 * (1 + math.cos(math.pi * 4 / 8)))
    # Steps past total_steps clamp to 0 instead of bouncing back up along the cosine period.
    assert f(14) == pytest.approx(0.0, abs=1e-12)
    assert f(18) == pytest.approx(0.0, abs=1e-12)


def test_resolve_amp_documented_modes_on_cpu_and_cuda():
    # `resolve_amp` branches only on the device-type string, so plain `torch.device` objects (no CUDA
    # context) exercise every branch on CPU-only machines.
    cpu, cuda = torch.device("cpu"), torch.device("cuda")
    assert resolve_amp("none", cpu) == (False, torch.bfloat16, False)
    assert resolve_amp("none", cuda) == (False, torch.bfloat16, False)
    assert resolve_amp("bf16", cpu) == (True, torch.bfloat16, False)
    assert resolve_amp("bf16", cuda) == (True, torch.bfloat16, False)
    assert resolve_amp("fp8", cpu) == (True, torch.bfloat16, False)
    assert resolve_amp("fp8", cuda) == (True, torch.bfloat16, False)
    assert resolve_amp("fp16", cuda) == (True, torch.float16, True)


@pytest.mark.parametrize("device_type", ["cpu", "mps"])
def test_resolve_amp_fp16_falls_back_to_bf16_off_cuda(device_type, capsys):
    assert resolve_amp("fp16", torch.device(device_type)) == (True, torch.bfloat16, False)
    note = capsys.readouterr().out
    assert "--amp fp16 is only supported on CUDA" in note
    # The note names the run's actual device type, not a hard-coded "CPU".
    assert f"falling back to bf16 on {device_type}" in note


@pytest.mark.parametrize("amp", ["auto", "float16", "fp4", ""])
def test_resolve_amp_rejects_unknown_modes(amp):
    for device in (torch.device("cpu"), torch.device("cuda")):
        with pytest.raises(ValueError, match="none.*bf16.*fp16.*fp8"):
            resolve_amp(amp, device)


def test_prune_checkpoints_custom_pattern(tmp_path):
    from cleanjepa.training import prune_checkpoints

    for step in (2, 9, 10, 100):
        (tmp_path / f"ckpt_{step}.pt").write_text("", encoding="utf-8")
    (tmp_path / "ckpt_final.pt").write_text("", encoding="utf-8")
    removed = prune_checkpoints(tmp_path, pattern="ckpt_*.pt", keep_last=2)
    assert [p.name for p in removed] == ["ckpt_2.pt", "ckpt_9.pt"]
    assert sorted(p.name for p in tmp_path.glob("ckpt_*.pt")) == [
        "ckpt_10.pt",
        "ckpt_100.pt",
        "ckpt_final.pt",
    ]


def test_dataset_fingerprint_file_dir_and_fallback(tmp_path):
    from cleanjepa.training import dataset_fingerprint

    f = tmp_path / "sample.bin"
    f.write_bytes(b"cleanjepa")
    fp_file = dataset_fingerprint(f, num_samples=12)
    assert fp_file["num_samples"] == 12 and fp_file["size"] == 9 and "sampled_sha256" in fp_file

    sub = tmp_path / "imgs"
    (sub / "a").mkdir(parents=True)
    (sub / "a" / "0.pt").write_bytes(b"1234")
    (sub / "a" / "1.pt").write_bytes(b"56789")
    fp_dir1 = dataset_fingerprint(sub, num_samples=2)
    fp_dir2 = dataset_fingerprint(sub, num_samples=2)
    assert fp_dir1 == fp_dir2 and fp_dir1["dir_files"] == 2
    (sub / "a" / "1.pt").write_bytes(b"567890")
    assert dataset_fingerprint(sub, num_samples=2)["dir_sha256"] != fp_dir1["dir_sha256"]

    fp_syn = dataset_fingerprint("", source="synthetic", split="train", num_samples=64)
    assert fp_syn == {"source": "synthetic", "split": "train", "num_samples": 64}


def test_make_lr_schedule_and_call_regularizer():
    from cleanjepa.configs import OptimConfig
    from cleanjepa.training import call_regularizer, make_lr_schedule

    cos_sched = make_lr_schedule(
        OptimConfig(schedule="cosine", lr=1e-3, min_lr=1e-5, warmup_epochs=1),
        total_steps=40,
        steps_per_epoch=4,
    )
    assert cos_sched(0) == pytest.approx(2.5e-4) and cos_sched(4) == pytest.approx(1e-3)
    assert cos_sched(40) == pytest.approx(1e-5)

    wsd_sched = make_lr_schedule(
        OptimConfig(schedule="wsd", lr=1e-3, min_lr=1e-5, warmup_epochs=1),
        total_steps=40,
        steps_per_epoch=4,
        cooldown_start_step=30,
        decay_type="linear",
    )
    assert wsd_sched(3) == pytest.approx(1e-3) and wsd_sched(29) == pytest.approx(1e-3)
    assert wsd_sched(30) < 1e-3 and wsd_sched(39) == pytest.approx(1e-5)

    class _ScalarReg(torch.nn.Module):
        def forward(self, x):
            return x.pow(2).mean()

    class _TupleReg(torch.nn.Module):
        def forward(self, x):
            val = x.pow(2).mean()
            return val, {"norm": val.sqrt()}

    x = torch.ones(4, 4)
    loss_s, stats_s = call_regularizer(_ScalarReg(), x)
    assert loss_s.item() == pytest.approx(1.0) and stats_s == {}
    loss_t, stats_t = call_regularizer(_TupleReg(), x)
    assert loss_t.item() == pytest.approx(1.0) and stats_t == {"norm": pytest.approx(1.0)}


def test_wrap_distributed_unwrap_and_export_pretrained_bundle(tmp_path):
    from cleanjepa import ViTEncoder, from_pretrained
    from cleanjepa.configs import EncoderConfig
    from cleanjepa.systems.scaling import count_checkpointed_blocks
    from cleanjepa.training import (
        export_pretrained_bundle,
        full_optimizer_state_dict,
        full_state_dict,
        unwrap_model,
        wrap_distributed,
    )

    enc = ViTEncoder(
        img_size=28,
        patch_size=7,
        embed_dim=32,
        depth=2,
        heads=4,
        use_cls_token=False,
        pos_embed_type="sincos",
        norm_eps=1e-6,
    )
    wrapped = wrap_distributed(
        enc, device=torch.device("cpu"), distributed=False, grad_checkpointing=True
    )
    assert wrapped is enc and count_checkpointed_blocks(enc) == 2

    # Unwrap simulated torch.compile `_orig_mod` wrapper.
    class _CompiledProxy(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self._orig_mod = inner

    assert unwrap_model(_CompiledProxy(enc)) is enc

    with pytest.raises(ValueError, match="strategy"):
        wrap_distributed(enc, device=torch.device("cpu"), distributed=False, strategy="zero3")

    # full_state_dict gathers DTensor-like objects cleanly into plain CPU tensors.
    class _FakeDTensor:
        def __init__(self, t: torch.Tensor):
            self._t = t

        def full_tensor(self) -> torch.Tensor:
            return self._t

    class _ShardedMod(torch.nn.Module):
        def __init__(self, real: torch.nn.Module):
            super().__init__()
            self.real = real

        def state_dict(self, *args, **kwargs):
            return {k: _FakeDTensor(v) for k, v in self.real.state_dict().items()}

    gathered = full_state_dict(_ShardedMod(enc))
    assert set(gathered) == set(enc.state_dict())
    assert all(isinstance(v, torch.Tensor) and v.device.type == "cpu" for v in gathered.values())

    # full_optimizer_state_dict leaves plain optimizers untouched and gathers FSDP2 DTensor state.
    plain_opt = torch.optim.AdamW(enc.parameters(), lr=1e-3)
    plain_sd = full_optimizer_state_dict(plain_opt)
    assert plain_sd == plain_opt.state_dict()

    class _ShardedOpt:
        def state_dict(self):
            return {
                "state": {
                    0: {
                        "step": torch.tensor(3.0),
                        "exp_avg": _FakeDTensor(torch.ones(4, 4)),
                        "exp_avg_sq": _FakeDTensor(torch.full((4, 4), 2.0)),
                    }
                },
                "param_groups": [{"lr": 1e-3, "params": [0]}],
            }

    gathered_opt = full_optimizer_state_dict(_ShardedOpt())  # type: ignore[arg-type]
    assert isinstance(gathered_opt["state"][0]["exp_avg"], torch.Tensor)
    assert torch.equal(gathered_opt["state"][0]["exp_avg"], torch.ones(4, 4))
    assert torch.equal(gathered_opt["state"][0]["exp_avg_sq"], torch.full((4, 4), 2.0))
    assert gathered_opt["param_groups"][0]["lr"] == 1e-3
    # Verify plain-tensor checkpoint loads cleanly under weights_only=True.
    opt_ckpt = tmp_path / "opt_fsdp2.pt"
    torch.save({"optimizer": gathered_opt}, opt_ckpt)
    loaded_opt = torch.load(opt_ckpt, map_location="cpu", weights_only=True)
    assert torch.equal(loaded_opt["optimizer"]["state"][0]["exp_avg"], torch.ones(4, 4))

    # load_optimizer_state_dict delegates directly for plain optimizers and reshards FSDP2 states.
    from cleanjepa import training as training_mod
    from cleanjepa.training import load_optimizer_state_dict

    load_optimizer_state_dict(plain_opt, plain_sd)

    class _ShardedParam(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor):
            obj = torch.Tensor._make_subclass(cls, data, require_grad=True)
            obj.device_mesh = "fake_mesh"
            obj.placements = ("shard0",)
            return obj

        def full_tensor(self) -> torch.Tensor:
            return self.as_subclass(torch.Tensor)

    sharded_p = _ShardedParam(torch.zeros(4, 4))
    captured: dict[str, object] = {}

    class _RecordingOpt:
        param_groups = [{"params": [sharded_p]}]

        def load_state_dict(self, sd):
            captured["sd"] = sd

    redistributed: list[tuple[tuple[int, ...], str, tuple[str, ...]]] = []

    def _fake_distribute(tensor: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        redistributed.append((tuple(tensor.shape), target.device_mesh, target.placements))
        return _FakeDTensor(tensor)  # type: ignore[return-value]

    orig_dist = training_mod._distribute_tensor_like
    training_mod._distribute_tensor_like = _fake_distribute  # type: ignore[assignment]
    try:
        load_optimizer_state_dict(_RecordingOpt(), loaded_opt["optimizer"])  # type: ignore[arg-type]
    finally:
        training_mod._distribute_tensor_like = orig_dist  # type: ignore[assignment]
    assert redistributed == [((4, 4), "fake_mesh", ("shard0",)), ((4, 4), "fake_mesh", ("shard0",))]
    rec_state = captured["sd"]["state"][0]  # type: ignore[index]
    assert isinstance(rec_state["exp_avg"], _FakeDTensor)
    assert isinstance(rec_state["exp_avg_sq"], _FakeDTensor)
    assert torch.equal(rec_state["step"], torch.tensor(3.0))

    # Rank-safe export_pretrained_bundle: non-zero rank does not write; rank 0 round-trips cleanly.
    cfg = EncoderConfig(
        name="vit",
        img_size=28,
        patch_size=7,
        embed_dim=32,
        depth=2,
        heads=4,
        extra={"use_cls_token": False, "pos_embed_type": "sincos", "norm_eps": 1e-6},
    )
    out_r1 = export_pretrained_bundle(
        _CompiledProxy(enc), tmp_path, cfg, kind="encoder", rank=1
    )
    assert out_r1 == tmp_path / "pretrained" and not out_r1.exists()

    out_r0 = export_pretrained_bundle(
        _CompiledProxy(enc),
        tmp_path,
        cfg,
        kind="encoder",
        metadata={"epoch": 1},
        rank=0,
    )
    assert (out_r0 / "model.safetensors").is_file() and (out_r0 / "config.json").is_file()
    reloaded = from_pretrained(out_r0, device="cpu")
    assert isinstance(reloaded, ViTEncoder) and not reloaded.use_cls_token
    for k, v in enc.state_dict().items():
        assert torch.equal(reloaded.state_dict()[k], v)


def test_validate_parser_choices_and_world_model_resume():
    import argparse

    from cleanjepa.training import (
        unwrap_model,
        validate_parser_choices,
        validate_world_model_resume,
    )

    p = argparse.ArgumentParser()
    p.add_argument("--amp", choices=["none", "bf16"], default="none")
    p.set_defaults(amp="fp16")
    args = p.parse_args([])
    assert args.amp == "fp16"  # argparse alone skips choices on set_defaults
    with pytest.raises(SystemExit):
        validate_parser_choices(p, args)

    stats = {"mean": torch.tensor([0.1, -0.2]), "std": torch.tensor([1.0, 2.0])}
    fp = {"size": 123, "sha256": "abc"}
    ckpt = {
        "args": {"lr": 1e-4, "epochs": 5, "save_dir": "a"},
        "steps_per_epoch": 10,
        "action_stats": stats,
        "data_fingerprint": fp,
    }
    validate_world_model_resume(
        ckpt, {"lr": 1e-4, "epochs": 5, "save_dir": "b"}, stats, 10, fp, free={"save_dir"}
    )
    with pytest.raises(SystemExit, match="mismatch.*lr"):
        validate_world_model_resume(ckpt, {"lr": 2e-4, "epochs": 5, "save_dir": "b"}, stats, 10, fp, free={"save_dir"})
    with pytest.raises(SystemExit, match="steps per epoch"):
        validate_world_model_resume(ckpt, {"lr": 1e-4, "epochs": 5, "save_dir": "b"}, stats, 12, fp, free={"save_dir"})
    with pytest.raises(SystemExit, match="action statistics"):
        validate_world_model_resume(
            ckpt,
            {"lr": 1e-4, "epochs": 5, "save_dir": "b"},
            {"mean": torch.tensor([9.0, 0.0]), "std": stats["std"]},
            10,
            fp,
            free={"save_dir"},
        )
    with pytest.raises(SystemExit, match="dataset file changed"):
        validate_world_model_resume(
            ckpt, {"lr": 1e-4, "epochs": 5, "save_dir": "b"}, stats, 10, {"size": 999}, free={"save_dir"}
        )
    with pytest.raises(SystemExit, match="action statistics"):
        validate_world_model_resume(
            {"args": {"lr": 1e-4}, "steps_per_epoch": 10},
            {"lr": 1e-4},
            stats,
            10,
            fp,
            require_recorded_stats=True,
        )

    # unwrap_model handles nested _orig_mod wrappers and guards against cycles.
    inner = torch.nn.Linear(2, 2)

    class _CycleProxy(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._orig_mod = self

    class _Wrap(torch.nn.Module):
        def __init__(self, mod: torch.nn.Module) -> None:
            super().__init__()
            self._orig_mod = mod

    assert unwrap_model(_Wrap(_Wrap(inner))) is inner
    cycle = _CycleProxy()
    assert unwrap_model(cycle) is cycle


def test_make_grad_scaler_and_autocast_context_compat(monkeypatch):
    assert make_grad_scaler(False) is None

    monkeypatch.setattr(torch.amp, "GradScaler", lambda device: ("amp", device), raising=False)
    assert make_grad_scaler(True) == ("amp", "cuda")

    # Simulate PyTorch 2.1/2.2 where torch.amp.GradScaler does not exist yet.
    monkeypatch.delattr(torch.amp, "GradScaler", raising=False)
    monkeypatch.setattr(torch.cuda.amp, "GradScaler", lambda: ("cuda.amp", None))
    assert make_grad_scaler(True) == ("cuda.amp", None)

    # Enabled CPU bf16 autocast casts eligible matmuls for both string mode and resolved dtype.
    x = torch.ones(2, 2)
    with autocast_context(torch.device("cpu"), "bf16"):
        assert torch.nn.functional.linear(x, x).dtype == torch.bfloat16
    with autocast_context(torch.device("cpu"), torch.bfloat16, enabled=True):
        assert torch.nn.functional.linear(x, x).dtype == torch.bfloat16
    assert torch.nn.functional.linear(x, x).dtype == torch.float32

    # Disabled autocast must not invoke torch.autocast (PyTorch 2.1-2.3 rejects device_type="mps").
    def fail_autocast(*args, **kwargs):
        raise AssertionError("torch.autocast should not be called when disabled")

    monkeypatch.setattr(torch, "autocast", fail_autocast)
    with autocast_context(torch.device("mps"), torch.bfloat16, enabled=False):
        pass
    with autocast_context(torch.device("mps"), "none"):
        pass


def test_validate_pretrain_resume_dataset_fingerprint_and_legacy():
    from cleanjepa.configs import TrainConfig, to_dict
    from cleanjepa.training import PRETRAIN_RESUME_FREE_KEYS, validate_pretrain_resume

    fmt = "cleanjepa.pretrain_image/v1"
    cfg = TrainConfig(epochs=4)
    cfg.data.source = "imagefolder"
    cfg.data.path = "/old/location/images"
    cfg.data.split = "train"
    saved_fp = {"dir_files": 20, "dir_sha256": "a" * 64, "num_samples": 18}
    ckpt = {
        "format": fmt,
        "config": to_dict(cfg),
        "epoch": 1,
        "global_step": 10,
        "provenance": {"data_path": cfg.data.path, "dataset_fingerprint": dict(saved_fp)},
    }

    # Relocated data.path with identical provenance["dataset_fingerprint"] is accepted.
    relocated = TrainConfig(epochs=4)
    relocated.data.source = "imagefolder"
    relocated.data.path = "/relocated/location/images"
    relocated.data.split = "train"
    assert validate_pretrain_resume(
        ckpt,
        relocated,
        fmt,
        PRETRAIN_RESUME_FREE_KEYS,
        dataset_fingerprint=dict(saved_fp),
    ) == (2, 10, None)

    # Known-answer fingerprint mismatches (hash, file count, or split sample count) are rejected.
    for bad_fp in (
        {"dir_files": 20, "dir_sha256": "b" * 64, "num_samples": 18},
        {"dir_files": 21, "dir_sha256": "a" * 64, "num_samples": 18},
        {"dir_files": 20, "dir_sha256": "a" * 64, "num_samples": 20},
    ):
        with pytest.raises(SystemExit, match="dataset mismatch"):
            validate_pretrain_resume(
                ckpt,
                relocated,
                fmt,
                PRETRAIN_RESUME_FREE_KEYS,
                dataset_fingerprint=bad_fp,
            )

    # Legacy checkpoints without provenance or provenance["dataset_fingerprint"] remain resumable.
    different_fp = {"dir_files": 99, "dir_sha256": "c" * 64, "num_samples": 99}
    for legacy_ckpt in (
        {k: v for k, v in ckpt.items() if k != "provenance"},
        {**ckpt, "provenance": None},
        {**ckpt, "provenance": {"data_path": cfg.data.path}},
        {**ckpt, "provenance": {"dataset_fingerprint": None}},
    ):
        assert validate_pretrain_resume(
            legacy_ckpt,
            relocated,
            fmt,
            PRETRAIN_RESUME_FREE_KEYS,
            dataset_fingerprint=different_fp,
        ) == (2, 10, None)

    # Omitting dataset_fingerprint preserves backward compatibility for direct callers.
    assert validate_pretrain_resume(ckpt, relocated, fmt, PRETRAIN_RESUME_FREE_KEYS) == (
        2,
        10,
        None,
    )


def test_wrap_distributed_ddp_static_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleanjepa.training import wrap_distributed

    calls: list[dict[str, object]] = []

    def _fake_ddp(
        module: torch.nn.Module,
        *,
        device_ids: list[int] | None = None,
        find_unused_parameters: bool = False,
        static_graph: bool = False,
    ) -> torch.nn.Module:
        calls.append(
            {
                "module": module,
                "device_ids": device_ids,
                "find_unused_parameters": find_unused_parameters,
                "static_graph": static_graph,
            }
        )
        return module

    monkeypatch.setattr(torch.nn.parallel, "DistributedDataParallel", _fake_ddp)
    layer = torch.nn.Linear(4, 4)

    wrap_distributed(layer, device=torch.device("cpu"), distributed=True, strategy="ddp")
    wrap_distributed(
        layer,
        device=torch.device("cpu"),
        distributed=True,
        strategy="ddp",
        static_graph=True,
        find_unused_parameters=True,
    )

    assert len(calls) == 2
    assert calls[0] == {
        "module": layer,
        "device_ids": None,
        "find_unused_parameters": False,
        "static_graph": False,
    }
    assert calls[1] == {
        "module": layer,
        "device_ids": None,
        "find_unused_parameters": True,
        "static_graph": True,
    }
