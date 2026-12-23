"""Run provenance: what code, software, hardware, and data produced a result.

Every checkpoint and result file should carry `run_metadata()` so a number can be traced back to the
exact commit and environment that produced it, and `file_fingerprint()` for each dataset it used.
"""

from __future__ import annotations

import datetime
import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path

import torch

_REPO = Path(__file__).resolve().parents[1]


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(_REPO), *args], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _own_checkout() -> bool:
    """Whether `_REPO` is itself the top of a git checkout.

    git searches parent directories, so an installed package inside another project's checkout
    (e.g. its `.venv/`) would otherwise report that project's commit.
    """
    top = _git("rev-parse", "--show-toplevel")
    return top is not None and Path(top).resolve() == _REPO


# Read once, when the library is imported: that is the code this process runs. Reading git at call
# time would report whatever the checkout holds when a long run finishes, e.g. after a branch switch.
_OWN_CHECKOUT = _own_checkout()
_GIT_COMMIT = _git("rev-parse", "HEAD") if _OWN_CHECKOUT else None
_GIT_STATUS = _git("status", "--porcelain", "--untracked-files=no") if _OWN_CHECKOUT else None


def _cuda_available() -> bool:
    """Whether CUDA is available with at least one visible device.

    On Windows, setting `CUDA_VISIBLE_DEVICES=""` in Python can leave `torch.cuda.is_available()`
    True while `torch.cuda.device_count()` is 0, causing `cudnn.version()` to raise `ValueError`.
    """
    return torch.cuda.is_available() and torch.cuda.device_count() > 0


def _device_name(device: torch.device | None) -> str:
    """The hardware a run used: the CUDA device name, "mps", or the CPU name.

    With `device=None` the default device is assumed: CUDA when it is available, otherwise the CPU.
    """
    cpu = platform.processor() or platform.machine()
    if device is None:
        return torch.cuda.get_device_name() if _cuda_available() else cpu
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return "mps" if device.type == "mps" else cpu


def run_metadata(device: torch.device | None = None) -> dict[str, object]:
    """Describe the code and environment of the current process (JSON-serializable).

    `device` is the device the run used. Pass it when the run can use a device other than the default
    (`--device cpu` on a CUDA machine, or MPS), so `device` in the result names the hardware that ran it.

    The git fields describe the checkout when `cleanjepa` was imported, so a checkout that changes
    while the process runs does not relabel it. `git_dirty` is True when tracked files differed from
    the commit, so the commit alone does not reproduce the run. Both git fields are None outside a
    git checkout (e.g. a pip install).
    """
    cuda = _cuda_available()
    return {
        "time_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "argv": list(sys.argv),
        "git_commit": _GIT_COMMIT,
        "git_dirty": None if _GIT_STATUS is None else bool(_GIT_STATUS),
        "python": platform.python_version(),
        # torch.__version__ is a str subclass that weights_only checkpoint loading refuses to unpickle.
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda) if cuda else None,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "device": _device_name(device),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "hostname_hash": hashlib.sha256(platform.node().encode()).hexdigest()[:12],
    }


def file_fingerprint(path: str | os.PathLike, chunk: int = 4 << 20) -> dict[str, object]:
    """Identify a (possibly very large) file by its size and a hash of its start, middle, and end.

    Reading three chunks keeps this fast for multi-gigabyte datasets. It detects a replaced or
    regenerated file in practice, but unlike a full hash it cannot prove two files are identical.
    """
    path = Path(path)
    size = path.stat().st_size
    digest = hashlib.sha256(str(size).encode())
    with path.open("rb") as f:
        for offset in sorted({0, max(0, size // 2 - chunk // 2), max(0, size - chunk)}):
            f.seek(offset)
            digest.update(f.read(chunk))
    return {"size": size, "sampled_sha256": digest.hexdigest()}
