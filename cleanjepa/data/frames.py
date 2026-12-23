"""HDF5 frame dataset: single frames from a `pixels` column, for image JEPAs (I-JEPA).

Files come from `resolve_data` (`cleanjepa.data.hub`): a local path or a dataset on the Hugging Face Hub.
"""

from __future__ import annotations

import os
from typing import Any

import torch
from torch.utils.data import Dataset


class HDF5FrameDataset(Dataset):
    """Every row of an HDF5 `pixels` column as one uint8 frame, ignoring episodes and actions.

    The file is opened lazily in the process that reads it and never pickled, so DataLoader
    workers started with spawn (the default on macOS and Windows) open their own handle.

    Args:
        path: HDF5 file with a `pixels` dataset of shape (L, H, W, C), uint8.

    Requires optional `[wm]` extras (`h5py`, `hdf5plugin`).
    """

    def __init__(self, path: str):
        super().__init__()
        import h5py
        import hdf5plugin  # noqa: F401

        self.path, self._file, self._pid = path, None, None
        with h5py.File(path, "r") as f:
            self.length = len(f["pixels"])

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, i: int) -> torch.Tensor:
        """Row i -> frame (H, W, C), uint8."""
        pid = os.getpid()
        if self._file is None or self._pid != pid:
            import h5py
            import hdf5plugin  # noqa: F401

            self._file = h5py.File(self.path, "r")
            self._pid = pid
        return torch.from_numpy(self._file["pixels"][i])

    def __getstate__(self) -> dict[str, Any]:
        # An open h5py handle cannot be pickled; a copy sent to a spawned worker reopens the file.
        return {**self.__dict__, "_file": None, "_pid": None}
