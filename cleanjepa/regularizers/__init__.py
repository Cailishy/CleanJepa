from __future__ import annotations

from cleanjepa.regularizers.dino import DINOLoss
from cleanjepa.regularizers.dsreg import DSReg
from cleanjepa.regularizers.ema import EMAEncoder
from cleanjepa.regularizers.rdmreg import RDMReg
from cleanjepa.regularizers.registry import (
    OBJECTIVES,
    build_objective,
    list_objectives,
    register_objective,
)
from cleanjepa.regularizers.sadl import SADL
from cleanjepa.regularizers.sigreg import SIGReg
from cleanjepa.regularizers.svreg import SVReg
from cleanjepa.regularizers.vicreg import VICReg
from cleanjepa.regularizers.visreg import VISReg

__all__ = [
    "DINOLoss",
    "DSReg",
    "EMAEncoder",
    "OBJECTIVES",
    "RDMReg",
    "SADL",
    "SIGReg",
    "SVReg",
    "VICReg",
    "VISReg",
    "build_objective",
    "list_objectives",
    "register_objective",
]
