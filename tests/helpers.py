"""Shared fixtures and helpers for the CleanJepa tests."""

import importlib.util
import json
import math
import sys
from pathlib import Path

import torch
from torch.utils.data import Dataset

from cleanjepa import CEMSolver, GradientPlanner, MPPISolver, ViTEncoder
from cleanjepa.worlds.toy import STEP_SIZE, render, step


def _tiny_encoder():
    return ViTEncoder(img_size=28, patch_size=7, embed_dim=32, depth=2, heads=4)


def _load_recipe(name):
    path = Path(__file__).resolve().parents[1] / "recipes" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"recipe_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TINY_TRAIN_ARGS = [
    "--img-size", "28", "--patch-size", "7", "--embed-dim", "32", "--enc-depth", "1", "--enc-heads", "4",
    "--pred-depth", "2", "--pred-heads", "2", "--batch-size", "8", "--num-workers", "0",
]  # fmt: skip


def _toy_episodes(n, steps, size, seed=0):
    """Random-action toy-world episodes: pos (n, T, 2), actions (n, T, 2) in [-1, 1], and uint8 frames
    (n, T, 3, H, W). Row t holds frame t and the action from it; the last action has no result."""
    g = torch.Generator().manual_seed(seed)
    pos = [torch.rand(n, 2, generator=g)]
    action = torch.rand(n, steps, 2, generator=g) * 2 - 1
    for t in range(steps - 1):
        pos.append(step(pos[-1], action[:, t]))
    pos = torch.stack(pos, dim=1)
    return pos, action, render(pos, size, dtype=torch.uint8)


def _toy_h5(path, episodes=284, steps=4, size=28, seed=0):
    """Write toy-world episodes in the LeWM HDF5 layout, as the CleanJepa/toy-square dataset stores them.

    The tests' local stand-in for data from the Hub. The default 284 episodes leave 256 training
    episodes after train_wm.py holds out 10% (28) for validation; 4 frames are one window at
    history_size 3 and frameskip 1.
    """
    import h5py

    pos, action, pixels = _toy_episodes(episodes, steps, size, seed)
    with h5py.File(path, "w") as f:
        f["pixels"] = pixels.permute(0, 1, 3, 4, 2).reshape(-1, size, size, 3).numpy()  # (N, H, W, 3)
        f["action"] = action.reshape(-1, 2).numpy()
        f["pos"] = pos.reshape(-1, 2).numpy()
        f["episode_idx"] = torch.arange(episodes).repeat_interleave(steps).numpy()
        f["step_idx"] = torch.arange(steps).repeat(episodes).numpy()
        f.attrs.update(world="cleanjepa.toy", step_size=STEP_SIZE, size=size)
    return str(path)


def _toy_data(directory, **kwargs):
    """Path of a toy-world HDF5 file (`_toy_h5`), written into `directory` on first use."""
    path = Path(directory) / "toy_data.h5"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        _toy_h5(path, **kwargs)
    return str(path)


def _replay_toy_data(directory, groups=4):
    """`_toy_data` where episode e starts where episode e % groups does, as replays of one demonstration
    do, so `episode_groups(path, "pos")` puts episodes e, e + groups, e + 2 * groups, ... in one group."""
    import h5py
    import numpy as np

    path = _toy_data(directory)
    with h5py.File(path, "r+") as f:
        steps = int(f["step_idx"][:].max()) + 1
        pos = f["pos"][:]
        firsts = pos[::steps]
        pos[::steps] = firsts[np.arange(len(firsts)) % groups]
        f["pos"][...] = pos
        return path, len(firsts)


def _held_out_group(episodes, groups=4, seed=0):
    """Episodes `split_episodes(..., val_fraction=1 / groups, seed)` holds out for `_replay_toy_data`:
    groups are ordered by their first episode, and the group drawn first goes to validation."""
    held = int(torch.randperm(groups, generator=torch.Generator().manual_seed(seed))[0])
    return list(range(held, episodes, groups))


def _toy_args(directory, **kwargs):
    """`--data` (a `_toy_data` file) and `--frameskip 1`, so one model step is one toy-world step."""
    return ["--data", _toy_data(directory, **kwargs), "--frameskip", "1"]


class _NormalizedDataset(Dataset):
    """Stands in for HDF5TrajectoryDataset (including its action stats) without h5py."""

    act_mean = torch.tensor([1.0, 2.0])
    act_std = torch.tensor([3.0, 4.0])

    all_episodes = list(range(16))

    def __init__(self, path, num_steps, frameskip, img_size, return_uint8, episodes=None):
        # One toy episode per episode id; each step repeats its 2-D action frameskip times, like
        # the (T, frameskip * A) action blocks of the HDF5 dataset.
        n = 16 if episodes is None else len(episodes)
        _, self.action, pixels = _toy_episodes(n, num_steps, img_size)
        self.pixels = pixels.float() / 255
        self.frameskip = frameskip
        self.action_dim = 2 * frameskip

    def __len__(self):
        return len(self.pixels)

    def __getitem__(self, i):
        return {"pixels": self.pixels[i], "action": self.action[i].repeat(1, self.frameskip)}


class _FakeCompiled(torch.nn.Module):
    """Mimics torch.compile's `_orig_mod.` state_dict prefix on any Python/PyTorch version."""

    def __init__(self, module):
        super().__init__()
        self._orig_mod = module

    def forward(self, *args, **kwargs):
        return self._orig_mod(*args, **kwargs)


def _placeholder_data(tmp_path):
    """A real file for --data when the dataset class itself is replaced (the run fingerprints the file)."""
    path = tmp_path / "placeholder.h5"
    path.write_bytes(b"placeholder")
    return str(path)


def _train(monkeypatch, train_wm, *extra):
    monkeypatch.setattr(sys, "argv", ["train_wm.py", *TINY_TRAIN_ARGS, *extra])
    train_wm.main()


TINY_MODEL = {
    "predictor_depth": 1, "predictor_heads": 4, "predictor_dim_head": 8,
    "predictor_mlp_dim": 64, "projector_hidden_dim": 64,
}  # fmt: skip


def _planners(model):
    return [
        CEMSolver(model, horizon=2, num_samples=8, topk=1, n_steps=2),
        MPPISolver(model, horizon=2, num_samples=8, n_steps=2),
        GradientPlanner(model, horizon=2, n_steps=2, num_restarts=2),
    ]


class _AdditiveModel(torch.nn.Module):
    """Exact dynamics s' = s + a, so the best one-step action is goal - start."""

    history_size = 1

    def encode_pixels(self, pixels):
        return pixels.flatten(2)

    def encode_actions(self, actions):
        return actions

    def predict(self, emb, act_emb):
        return emb + act_emb

    def goal_cost(self, pred_emb, goal_emb):
        return (pred_emb[:, :, -1] - goal_emb).square().sum(dim=-1)


def _write_square_h5(path, episodes=12, steps=30, size=28, seed=0):
    """Trajectories of a bright square with recorded positions; actions move it directly."""
    import h5py
    import numpy as np

    rng = np.random.default_rng(seed)
    pixels, pos_col, actions, ep_col, step_col = [], [], [], [], []
    for e in range(episodes):
        pos = rng.uniform(0.2, 0.8, 2)
        for t in range(steps):
            img = np.zeros((size, size, 3), np.uint8)
            x, y = (pos * (size - 6)).astype(int)
            img[y : y + 6, x : x + 6] = 255
            action = rng.uniform(-0.03, 0.03, 2)
            for column, value in ((pixels, img), (pos_col, pos.copy()), (actions, action), (ep_col, e), (step_col, t)):
                column.append(value)
            pos = np.clip(pos + action, 0.05, 0.95)
    with h5py.File(path, "w") as f:
        f["pixels"] = np.stack(pixels)
        f["pos"] = np.array(pos_col, np.float32)
        f["action"] = np.array(actions, np.float32)
        f["episode_idx"] = np.array(ep_col)
        f["step_idx"] = np.array(step_col)


def _exact_epps_pulley(x):
    """Closed form of n * integral |phi_hat(t) - exp(-t^2/2)|^2 exp(-t^2/2) dt for 1D samples (n,)."""
    x = x.double()
    pairwise = (-(x[:, None] - x[None]).square() / 2).exp().mean()
    cross = (-x.square() / 4).exp().mean() / math.sqrt(2)
    return (len(x) * math.sqrt(2 * math.pi) * (pairwise - 2 * cross + 1 / math.sqrt(3))).item()


def rope_rotate(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Rotary position embedding along the last axis.

    Adjacent pairs (2i, 2i + 1) rotate by the angle `pos * 10000^(-2i / d)`. Position 0 is the
    identity.

    Args:
        x: (..., L, d) queries or keys, d even.
        pos: (L,) positions (any real values).

    Returns:
        (..., L, d) rotated tensor, same dtype as x.
    """
    d = x.size(-1)
    omega = 1.0 / 10000 ** (torch.arange(d // 2, device=x.device, dtype=torch.float32) / (d / 2))
    angle = pos.float()[:, None] * omega  # (L, d / 2)
    # Each pair shares one frequency. The official code tiles the frequencies instead
    # (`repeat(..., 2)`), which its comments call a bug kept for compatibility with released weights.
    cos = angle.cos().repeat_interleave(2, dim=-1).to(x.dtype)  # (L, d)
    sin = angle.sin().repeat_interleave(2, dim=-1).to(x.dtype)
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)  # (..., L, d / 2) each
    rotated = torch.stack((-x2, x1), dim=-1).flatten(-2)  # (..., L, d)
    return x * cos + rotated * sin


def _check_training_diagnostics(main, make_args, tmp_path: Path) -> None:
    """Compare a CPU training run with the same run logging stage and geometry metrics."""
    plain, traced = tmp_path / "plain", tmp_path / "traced"
    main(make_args(plain, epochs=1, log_every=3))
    rng = torch.get_rng_state()
    main(make_args(traced, epochs=1, log_every=3, log_diagnostics=True))
    assert torch.equal(rng, torch.get_rng_state())

    baseline, observed = (
        torch.load(path / "epoch_01.pt", map_location="cpu") for path in (plain, traced)
    )
    for part in ("encoder", "predictor", "target", "optimizer"):
        torch.testing.assert_close(baseline[part], observed[part], rtol=0, atol=0)

    def rows(path):
        records = map(json.loads, (path / "metrics.jsonl").read_text().splitlines())
        return [row for row in records if "loss" in row]

    reference = rows(plain)
    last = baseline["global_step"]
    assert [row["step"] for row in reference] == [*range(3, last, 3), last]
    for before, after in zip(reference, rows(traced), strict=True):
        assert "diagnostics" not in before
        for key in ("step", "loss", "grad_norm", "eff_rank", "emb_std", "emb_min_std"):
            assert before[key] == after[key]
        report = after["diagnostics"]
        assert 0 <= report["isotropy"] <= 1
        assert 0 < report["top1_energy"] <= 1
        assert isinstance(report["warnings"], list)
        times = report["stage_ms"]
        assert set(times) == {"forward", "backward_update"}
        assert all(ms >= 0 for ms in times.values())
        assert report["limiting_stage"] == max(times, key=times.get)
