"""Run the whole suite on the CPU, also on a machine with a GPU.

The recipes pick CUDA (or MPS) when it is available, where TF32, autotuned kernels and
nondeterministic reductions break the suite's bitwise resume checks and known answers. The full
suite is pinned to the CPU everywhere; the macOS MPS CI job selects `-k mps` tests and checks
their collection-time `skipif` conditions before this fixture runs.

The CUDA-only tests (Triton kernel and compiled-rollout equivalence) are skipped under that pin. On a
CUDA machine, run them alone with `CLEANJEPA_TEST_CUDA=1 pytest -k cuda`, which leaves the GPU visible;
the rest of the suite is not meant to pass in that mode.
"""

from __future__ import annotations

import functools
import os

import pytest
import torch

# Hidden before CUDA initializes, and inherited by recipes the tests start as subprocesses.
# Use "-1" rather than "": on Windows, assigning "" removes the variable from the Win32/C
# environment while leaving it empty in os.environ, so CUDA Runtime still reports a GPU.
if os.environ.get("CLEANJEPA_TEST_CUDA") != "1":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"


@pytest.fixture(autouse=True)
def _no_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Report no MPS, which has no environment switch; tests that fake one patch it again on top.

    The stand-in keeps `__wrapped__`: torch._dynamo reads it from `torch.mps.is_available` when it
    is first imported, which can happen inside any test.
    """
    real = torch.backends.mps.is_available
    monkeypatch.setattr(torch.backends.mps, "is_available", functools.wraps(real)(lambda: False))
