"""Health and environment information."""
from __future__ import annotations

import platform

import numpy as np
import scipy
from fastapi import APIRouter

from ..quantum.qiskit_bridge import QISKIT_AVAILABLE, QISKIT_VERSION

router = APIRouter(prefix="/api", tags=["system"])


def _version(mod: str) -> str | None:
    try:
        return __import__(mod).__version__
    except Exception:
        return None


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/info")
def info():
    return {
        "app": "Quantum Intelligence Lab",
        "version": "1.0.0",
        "python": platform.python_version(),
        "libraries": {
            "numpy": np.__version__, "scipy": scipy.__version__,
            "qiskit": QISKIT_VERSION if QISKIT_AVAILABLE else None,
            "pennylane": _version("pennylane"), "torch": _version("torch"),
            "sklearn": _version("sklearn"), "matplotlib": _version("matplotlib"),
        },
        "conventions": {
            "qubit_ordering": "big-endian: qubit 0 is the leftmost bit of |q0 q1 ... q(n-1)>",
            "physics_units": {"length": "nm", "energy": "eV", "time": "fs", "mass": "electron masses"},
        },
    }
