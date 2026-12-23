"""HDF5 trajectory data and episode splits."""

import pytest
import torch

from cleanjepa import gpu_normalize_pixels
from cleanjepa.data import HDF5FrameDataset, HDF5TrajectoryDataset


def test_hdf5_dataset_windows_and_actions(tmp_path):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    np = pytest.importorskip("numpy")
    lengths = (7, 3, 6)  # The middle episode is too short for a window.
    total = sum(lengths)
    actions = np.arange(2 * total, dtype=np.float32).reshape(total, 2)
    actions[1] = np.nan
    path = tmp_path / "data.h5"
    with h5py.File(path, "w") as f:
        f["pixels"] = np.random.default_rng(0).integers(0, 256, (total, 8, 8, 3), dtype=np.uint8)
        f["action"] = actions
        f["episode_idx"] = np.repeat(np.arange(3), lengths)
        f["step_idx"] = np.concatenate([np.arange(n) for n in lengths])

    kwargs = {"num_steps": 2, "frameskip": 2, "img_size": 8}
    data = HDF5TrajectoryDataset(str(path), **kwargs)
    raw = HDF5TrajectoryDataset(str(path), **kwargs, return_uint8=True)
    assert data.indices.tolist() == [0, 1, 2, 3, 10, 11, 12]
    assert data[0]["action"].shape == (2, 4)
    assert torch.equal(data[0]["action"][0, 2:], torch.zeros(2))  # A NaN action becomes the mean action.
    expected = (torch.from_numpy(actions[2:4]) - data.act_mean) / data.act_std
    assert torch.allclose(data[0]["action"][1], expected.flatten())
    assert torch.allclose(data[0]["pixels"], gpu_normalize_pixels(raw[0]["pixels"]), atol=1e-5)
    with pytest.raises(ValueError, match="consecutive steps"):
        HDF5TrajectoryDataset(str(path), num_steps=4, frameskip=2, img_size=8)

    # prev_action: the frameskip block before the window, or raw zeros when that block is not in the
    # window's episode (the episode starts at 0 and 10; window 11 would reach back into episode 1).
    prev = HDF5TrajectoryDataset(str(path), **kwargs, prev_action=True)
    assert "prev_action" not in data[0]

    def normalized(rows):
        return torch.nan_to_num((torch.from_numpy(rows) - data.act_mean) / data.act_std, nan=0.0).flatten()

    zeros = np.zeros((2, 2), np.float32)
    expected = {0: zeros, 1: zeros, 2: actions[0:2], 3: actions[1:3], 4: zeros, 5: zeros, 6: actions[10:12]}
    for i, rows in expected.items():
        assert torch.allclose(prev[i]["prev_action"], normalized(rows)), i
    assert torch.equal(prev[3]["action"], data[3]["action"])


def _frames_h5(tmp_path):
    """HDF5 file whose frame i is filled with the value i: (6, 4, 5, 3) uint8 pixels."""
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    np = pytest.importorskip("numpy")
    path = tmp_path / "frames.h5"
    with h5py.File(path, "w") as f:
        f["pixels"] = np.arange(6, dtype=np.uint8).reshape(6, 1, 1, 1) * np.ones((1, 4, 5, 3), np.uint8)
    return str(path)


def test_hdf5_frame_dataset_reads_every_row(tmp_path):
    data = HDF5FrameDataset(_frames_h5(tmp_path))
    assert len(data) == 6
    for i in range(6):
        assert torch.equal(data[i], torch.full((4, 5, 3), i, dtype=torch.uint8))


def test_hdf5_frame_dataset_loads_in_spawned_workers(tmp_path):
    # Spawn (the default on macOS and Windows) pickles the dataset into each worker; CI on Linux
    # forks by default, so this path is only covered when the test asks for spawn.
    data = HDF5FrameDataset(_frames_h5(tmp_path))
    data[0]  # Opens the file in this process: the handle must not be pickled with the dataset.
    loader = torch.utils.data.DataLoader(data, batch_size=2, num_workers=2, multiprocessing_context="spawn")
    frames = torch.cat(list(loader))
    assert torch.equal(frames[:, 0, 0, 0], torch.arange(6, dtype=torch.uint8))


def test_split_episodes_is_disjoint_and_stable():
    from cleanjepa.data import split_episodes

    train, val = split_episodes(range(20), 0.1, seed=3)
    assert len(val) == 2 and not set(train) & set(val) and sorted(train + val) == list(range(20))
    assert (train, val) == split_episodes(list(range(20))[::-1], 0.1, seed=3)  # Order of the ids does not matter.
    assert split_episodes(range(2), 0.01)[1] and split_episodes(range(2), 0.99)[0]  # One on each side.
    with pytest.raises(ValueError):
        split_episodes(range(1), 0.5)


def test_split_episodes_holds_out_whole_groups():
    from cleanjepa.data import split_episodes

    for seed in range(5):
        # Groups of one episode split exactly as without groups, so grouping changes nothing there.
        for fraction in (0.1, 0.3, 0.5):
            alone = {i: f"start {i}" for i in range(20)}
            assert split_episodes(range(20), fraction, seed, alone) == split_episodes(range(20), fraction, seed)
        # 30 episodes in 10 interleaved groups (episode i replays demonstration i % 10): 20% of the
        # groups are held out whole, the groups ordered by their first episode, as episodes are.
        train, val = split_episodes(range(30), 0.2, seed, {i: i % 10 for i in range(30)})
        held = torch.randperm(10, generator=torch.Generator().manual_seed(seed))[:2].tolist()
        assert val == sorted(g + k for g in held for k in (0, 10, 20))
        assert train == sorted(set(range(30)) - set(val))
    with pytest.raises(ValueError, match="at least 2 groups"):
        split_episodes(range(4), 0.5, groups=dict.fromkeys(range(4), 0))


def test_episode_groups_compare_first_steps(tmp_path):
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    np = pytest.importorskip("numpy")
    from cleanjepa.data import episode_groups

    # Episodes 4 and 9 start from state (1, 1), episodes 0 and 2 from (2, 2), and episode 7 from (3, 3),
    # which episode 4 passes through later. The rows are shuffled: only the steps tell which comes first.
    episodes = np.repeat([4, 0, 2, 9, 7], 3)
    steps = np.tile(np.arange(3), 5)
    state = np.full((15, 2), 5.0) + np.arange(15)[:, None]  # Later steps all differ...
    state[steps == 0] = [[1, 1], [2, 2], [2, 2], [1, 1], [3, 3]]
    state[(episodes == 4) & (steps == 2)] = [3, 3]  # ...except this one.
    rows = np.random.default_rng(0).permutation(15)
    path = tmp_path / "replays.h5"
    with h5py.File(path, "w") as f:
        f["episode_idx"], f["step_idx"], f["state"] = episodes[rows], steps[rows], state[rows]

    groups = episode_groups(str(path), "state")
    assert sorted(groups) == [0, 2, 4, 7, 9]
    assert groups[4] == groups[9] and groups[0] == groups[2]
    assert len({groups[4], groups[0], groups[7]}) == 3
    assert episode_groups(str(path)) == {e: e for e in (0, 2, 4, 7, 9)}
    with pytest.raises(ValueError, match="no column 'proprio'"):
        episode_groups(str(path), "proprio")


def _per_frame_window(data, i):
    """The original __getitem__: one HDF5 read per frame and one per action block."""
    f = data._open()
    start = int(data.indices[i])
    frame_ids = [start + t * data.frameskip for t in range(data.num_steps)]
    px = torch.stack([torch.from_numpy(f["pixels"][k]) for k in frame_ids], dim=0).permute(0, 3, 1, 2)
    if not data.return_uint8:
        px = px.float() / 255.0
        if px.shape[-1] != data.img_size or px.shape[-2] != data.img_size:
            px = torch.nn.functional.interpolate(
                px, size=(data.img_size, data.img_size), mode="bilinear", align_corners=False
            )
        px = (px - data.mean) / data.std
    blocks = []
    for t in range(data.num_steps):
        a = torch.from_numpy(f["action"][start + t * data.frameskip : start + (t + 1) * data.frameskip]).float()
        blocks.append(torch.nan_to_num((a - data.act_mean) / data.act_std, nan=0.0).reshape(-1))
    return {"pixels": px, "action": torch.stack(blocks, dim=0)}


@pytest.mark.parametrize("return_uint8", [True, False])
@pytest.mark.parametrize(("num_steps", "frameskip", "img_size"), [(4, 5, 8), (3, 2, 6), (1, 3, 8), (2, 1, 8)])
def test_hdf5_window_reads_match_per_frame_reads(tmp_path, num_steps, frameskip, img_size, return_uint8):
    """The strided two-read __getitem__ returns exactly what the per-frame reads returned."""
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("hdf5plugin")
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(0)
    lengths = (23, 4, 31)
    total = sum(lengths)
    actions = rng.normal(size=(total, 3)).astype(np.float32)
    actions[[0, 7, 30]] = np.nan
    path = tmp_path / "chunked.h5"
    with h5py.File(path, "w") as f:
        # Compressed chunks of 10 frames, like the real datasets (100 frames per chunk), so that
        # windows cross chunk boundaries.
        pixels = rng.integers(0, 256, (total, 8, 8, 3), dtype=np.uint8)
        f.create_dataset("pixels", data=pixels, chunks=(10, 8, 8, 3), compression="gzip")
        f.create_dataset("action", data=actions, chunks=(10, 3), compression="gzip")
        f["episode_idx"] = np.repeat(np.arange(3), lengths)
        f["step_idx"] = np.concatenate([np.arange(n) for n in lengths])

    data = HDF5TrajectoryDataset(
        str(path), num_steps=num_steps, frameskip=frameskip, img_size=img_size, return_uint8=return_uint8
    )
    side = 8 if return_uint8 else img_size  # uint8 frames are resized later, on the GPU.
    assert len(data) > 0
    for i in range(len(data)):
        got, expected = data[i], _per_frame_window(data, i)
        assert got["pixels"].shape == expected["pixels"].shape == (num_steps, 3, side, side)
        assert got["pixels"].dtype == expected["pixels"].dtype
        assert torch.equal(got["pixels"], expected["pixels"])
        assert torch.equal(got["action"], expected["action"])



def _world(level, agent, **kwargs):
    from cleanjepa.worlds.grid9 import Grid9World

    world = Grid9World(level, 1, **kwargs)
    world.agent = torch.tensor([agent])
    return world


def _move(world, action):
    world.step(torch.tensor([action]))
    return world.agent[0].tolist()


def test_grid9_renders_the_generator_pixels():
    # Hand-computed against the Grid9 dataset generator: background 235, grid lines 210 on every 8th
    # pixel, walls, a 6x6 block inset by one pixel, and a 32-pixel disc for the agent.
    from cleanjepa.worlds.grid9 import AGENT_RGB, BLOCK_RGB, DISTRACTOR_RGB, WALL_RGB

    def count(img, rgb):
        return int((img.permute(1, 2, 0) == torch.tensor(rgb, dtype=torch.uint8)).all(dim=-1).sum())

    img = _world("l1", [2, 6]).render()[0]  # (3, 72, 72)
    assert img.shape == (3, 72, 72) and img.dtype == torch.uint8
    assert img[:, 0, 0].tolist() == [210] * 3 and img[:, 1, 1].tolist() == [235] * 3
    assert img[:, 2 * 8 + 3, 6 * 8 + 3].tolist() == list(AGENT_RGB) and count(img, AGENT_RGB) == 32
    assert img[:, 3, 3 * 8 + 3].tolist() == list(WALL_RGB) and img[:, 8 + 3, 3 * 8 + 3].tolist() == [235] * 3
    assert count(img, WALL_RGB) == 2 * 8 * 64  # Two walls of 8 cells each.

    world = _world("l3", [0, 0])
    world.block = torch.tensor([[4, 5]])
    img = world.render()[0]
    assert count(img, BLOCK_RGB) == 36 and img[:, 4 * 8, 5 * 8 + 3].tolist() == [210] * 3

    world = _world("l2", [8, 8])
    world.slow = torch.tensor([[1.0, 2.0]])
    assert count(world.render()[0], DISTRACTOR_RGB) == 256  # 2x2 cells, drawn over the walls.
    world.slow = torch.tensor([[0.1875, 0.3125]])  # 1.5 and 2.5 pixels: halves round to even.
    rows = (world.render()[0].permute(1, 2, 0) == torch.tensor(DISTRACTOR_RGB, dtype=torch.uint8)).all(-1)
    assert rows.any(dim=1).nonzero()[0].item() == 2 and rows.any(dim=0).nonzero()[0].item() == 2
    world.flicker = torch.full((1, 9, 9, 3), 30)
    assert world.render()[0, :, 1, 1].tolist() == [255] * 3  # 235 + 30, clipped.


def test_grid9_dynamics_known_moves():
    assert _move(_world("l0", [0, 0]), 1) == [0, 0]  # Off the board: stays.
    assert _move(_world("l0", [0, 0]), 4) == [0, 1]
    assert _move(_world("l1", [0, 2]), 4) == [0, 2]  # Into the wall at column 3.
    assert _move(_world("l1", [1, 2]), 4) == [1, 3]  # Through its doorway.

    world = _world("l3", [4, 3])
    world.block = torch.tensor([[4, 4]])
    assert _move(world, 4) == [4, 4] and world.block[0].tolist() == [4, 5]  # Push.
    world = _world("l3", [4, 7])
    world.block = torch.tensor([[4, 8]])
    assert _move(world, 4) == [4, 7] and world.block[0].tolist() == [4, 8]  # Block against the edge.

    assert _move(_world("l4", [4, 4], slip_prob=1.0), 1) == [4, 5]  # Up slips clockwise to right.
    assert _move(_world("l4", [4, 4], slip_prob=1.0), 3) == [3, 4]  # Left slips to up.
    assert _move(_world("l4", [4, 4], slip_prob=1.0), 0) == [4, 4]  # Stay never slips.
    assert _move(_world("l4", [4, 4], slip_prob=0.0), 1) == [3, 4]

    world = _world("l5", [4, 4], wind_prob=1.0)
    world.wind = torch.tensor([2])  # Down.
    assert _move(world, 0) == [5, 4] and _move(world, 4) == [6, 5]  # Move, then blown.
    assert _move(world, 0) == [7, 5] and _move(world, 0) == [8, 5] and _move(world, 0) == [8, 5]  # The board edge stops the wind.
    world = _world("l5", [4, 4], wind_prob=0.0)
    assert _move(world, 1) == [3, 4]

    world = _world("l0", [4, 4]).clone()
    world.step(torch.tensor([1]), active=torch.tensor([False]))
    assert world.agent[0].tolist() == [4, 4]


def test_grid9_distractor_drifts_and_bounces():
    from cleanjepa.worlds.grid9 import Grid9World

    world = Grid9World("l2", 64, torch.Generator().manual_seed(0)).reset()
    agent = world.agent.clone()
    for _ in range(100):
        world.step(torch.zeros(64, dtype=torch.long))
        assert torch.allclose(world.vel.norm(dim=1), torch.full((64,), 0.22), atol=1e-5)  # Rotations keep the speed.
        assert world.slow.min() >= 0 and world.slow.max() <= 7
    assert torch.equal(world.agent, agent)  # Exogenous: stay keeps the agent in place.
    assert world.flicker.min() >= -45 and world.flicker.max() <= 45


def test_grid9_start_states_and_shortest_paths():
    from cleanjepa.worlds.grid9 import Grid9World, shortest_paths, to_discrete, walls

    world = Grid9World("l3", 500, torch.Generator().manual_seed(0)).reset()
    assert world.block.min() >= 1 and world.block.max() <= 7 and not (world.agent == world.block).all(1).any()
    world = Grid9World("l1", 500, torch.Generator().manual_seed(0)).reset()
    assert not walls("l1")[world.agent[:, 0], world.agent[:, 1]].any()

    cells = torch.stack(torch.meshgrid(torch.arange(9), torch.arange(9), indexing="ij"), -1).reshape(81, 2)
    manhattan = (cells[:, None] - cells[None]).abs().sum(-1).float()
    assert torch.equal(shortest_paths("l0"), manhattan)
    maze = shortest_paths("l1")
    # (0,0) -> doorway (1,3) -> (7,4) -> doorway (7,5) -> (0,8): 4 + 7 + 2 + 9 moves.
    assert maze[0, 8] == 22 and maze[3].isinf().all() and maze[0, 5].isinf()

    action = torch.tensor([[0.1, 0.2], [-0.5, 0.3], [0.5, 0.5], [0.2, -0.9], [0.0, 0.3], [0.0, -0.24]])
    assert to_discrete(action).tolist() == [0, 1, 2, 3, 4, 0]


def test_resolve_data_reads_local_files_and_downloads_hub_files(monkeypatch, tmp_path):
    from cleanjepa.data import resolve_data

    local = tmp_path / "local.h5"
    local.write_bytes(b"x")
    assert resolve_data(str(local)) == (str(local), None)  # An existing file never touches the network.
    for bad in ("missing.h5", "owner/repo", "owner//file.h5"):
        with pytest.raises(SystemExit, match="neither an existing file"):
            resolve_data(bad)

    huggingface_hub = pytest.importorskip("huggingface_hub")
    calls = []

    def fake_download(repo_id, filename, repo_type=None, **kwargs):
        calls.append((repo_id, filename, repo_type))
        return f"/cache/datasets--{repo_id.replace('/', '--')}/snapshots/0123abc/{filename}"

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    path, source = resolve_data("CleanJepa/grid9-l1-maze/grid_l1.h5")
    assert path.endswith("/snapshots/0123abc/grid_l1.h5")
    assert source == {"repo_id": "CleanJepa/grid9-l1-maze", "filename": "grid_l1.h5", "revision": "0123abc"}
    # A file in a subfolder of the repository: the commit is still the snapshot directory.
    _, source = resolve_data("owner/repo/train/part0.h5")
    assert source == {"repo_id": "owner/repo", "filename": "train/part0.h5", "revision": "0123abc"}
    assert calls == [("CleanJepa/grid9-l1-maze", "grid_l1.h5", "dataset"), ("owner/repo", "train/part0.h5", "dataset")]


def test_hdf5_pair_dataset_matches_frames_from_other_episodes(tmp_path):
    pytest.importorskip("h5py")
    import h5py
    import numpy as np
    from helpers import _toy_h5

    from cleanjepa.data import HDF5PairDataset, PairEpochSampler
    from cleanjepa.worlds.toy import square_corner

    path = _toy_h5(tmp_path / "toy.h5", episodes=40, steps=6, size=16)
    with h5py.File(path, "r") as f:
        pos, ep, pixels = f["pos"][:], f["episode_idx"][:], f["pixels"][:]
    kw = {"num_steps": 2, "frameskip": 1, "img_size": 16, "return_uint8": True, "episodes": list(range(30))}
    data = HDF5PairDataset(path, pair_axis=0, pair_bins=13, **kw)  # 16 - 4 + 1 pixel columns.
    column = square_corner(torch.from_numpy(pos)).numpy()[:, 0]
    assert np.array_equal(data.group, column)  # The bins are the square's pixel columns.
    for i in range(len(data)):
        anchor, row = int(data.indices[i]), data.partner_row(i, epoch=0)
        assert column[row] == column[anchor] and ep[row] != ep[anchor] and ep[row] < 30
    item = data[3]
    assert torch.equal(item["pair_pixels"], torch.from_numpy(pixels[data.partner_row(3, 0)]).permute(2, 0, 1))
    assert torch.equal(item["pixels"], HDF5TrajectoryDataset(path, **kw)[3]["pixels"])
    # The float path (CPU training) normalizes the matched frame exactly like the window's frames.
    flt = HDF5PairDataset(path, pair_axis=0, pair_bins=13, **{**kw, "return_uint8": False})
    expected = (item["pair_pixels"].float() / 255 - flt.mean[0]) / flt.std[0]
    assert torch.allclose(flt[3]["pair_pixels"], expected, atol=1e-6)
    assert torch.allclose(flt[3]["pixels"], HDF5TrajectoryDataset(path, **{**kw, "return_uint8": False})[3]["pixels"])
    # Index j carries the epoch: the same window gets a fresh, reproducible partner each epoch.
    n = len(data)
    rows = [data.partner_row(i, 1) for i in range(n)]
    assert rows != [data.partner_row(i, 0) for i in range(n)] and rows == [data.partner_row(i, 1) for i in range(n)]
    assert torch.equal(data[n + 3]["pair_pixels"], torch.from_numpy(pixels[rows[3]]).permute(2, 0, 1))
    sampler = PairEpochSampler(range(4), n)
    sampler.set_epoch(2)
    assert list(sampler) == [2 * n + i for i in range(4)] and len(sampler) == 4
    with pytest.raises(ValueError, match="size'/'square"):
        HDF5PairDataset(path, **kw)  # The helper's file records no square size.
    with pytest.raises(ValueError, match="no per-frame 'state'"):
        HDF5PairDataset(path, pair_key="state", pair_bins=13, **kw)


def test_hdf5_frame_reopens_on_pid_change_and_trajectory_skips_short_episodes(monkeypatch, tmp_path):
    import os

    import h5py
    import numpy as np

    from cleanjepa.data import HDF5FrameDataset, HDF5TrajectoryDataset

    path = tmp_path / "short_and_long.h5"
    with h5py.File(path, "w") as f:
        # Episode 0 has 2 frames (too short for num_steps=4); episode 1 has 6 frames (valid).
        f["episode_idx"] = np.array([0, 0, 1, 1, 1, 1, 1, 1], dtype=np.int64)
        f["step_idx"] = np.array([0, 1, 0, 1, 2, 3, 4, 5], dtype=np.int64)
        f["pixels"] = np.arange(8 * 4 * 4 * 3, dtype=np.uint8).reshape(8, 4, 4, 3)
        f["action"] = np.zeros((8, 2), dtype=np.float32)

    traj = HDF5TrajectoryDataset(str(path), num_steps=4, frameskip=1, img_size=4)
    assert traj.all_episodes.tolist() == [1]

    frames = HDF5FrameDataset(str(path))
    first = frames[0]
    first_handle = frames._file
    assert first_handle is not None and frames._pid == os.getpid()
    fake_pid = os.getpid() + 10_000
    monkeypatch.setattr(os, "getpid", lambda: fake_pid)
    second = frames[0]
    assert frames._file is not first_handle and frames._pid == fake_pid
    assert torch.equal(first, second)
    first_handle.close()
    frames._file.close()
