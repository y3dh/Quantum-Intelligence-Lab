"""Quantum feature maps |φ(x)> = U_φ(x)|0...0> for classical data x ∈ [0, π]^n.

angle  : U = ⊗_i RY(x_i)                                  (product state, depth 1)
zz     : Havlíček et al., Nature 567, 209 (2019) / Qiskit ZZFeatureMap, linear
         entanglement, repeated ``reps`` times:
             H^{⊗n} · Π_i P(2 x_i) · Π_{i<j, j=i+1} CX_{ij} P(2(π-x_i)(π-x_j))_j CX_{ij}
Each map also exposes an *operation list* so the circuit can be drawn and its
depth / gate counts reported with the generic circuit tools.
"""
from __future__ import annotations

import numpy as np

from ..quantum import batched as qb
from ..quantum.gates import H

FEATURE_MAPS = ("angle", "zz")


def encode(X: np.ndarray, kind: str, reps: int = 2) -> np.ndarray:
    """Return batched states of shape (B, 2, ..., 2)."""
    B, n = X.shape
    psi = qb.zero_states(B, n)
    if kind == "angle":
        for i in range(n):
            psi = qb.apply_1q(psi, qb.ry_batch(X[:, i]), i)
        return psi
    if kind == "zz":
        for _ in range(reps):
            for i in range(n):
                psi = qb.apply_1q(psi, H, i)
            for i in range(n):
                psi = qb.apply_1q(psi, qb.phase_batch(2 * X[:, i]), i)
            for i in range(n - 1):
                phi = 2 * (np.pi - X[:, i]) * (np.pi - X[:, i + 1])
                psi = qb.apply_diag_phase_pair(psi, i, i + 1, phi)
        return psi
    raise ValueError(f"Unknown feature map '{kind}'. Options: {FEATURE_MAPS}")


def operations(kind: str, n: int, reps: int = 2, symbolic: bool = True) -> list[dict]:
    """Gate list of the feature map (parameters given as placeholder 0 for drawing)."""
    ops: list[dict] = []
    if kind == "angle":
        ops += [{"gate": "RY", "targets": [i], "params": [0.0], "label": f"x{i}"} for i in range(n)]
    elif kind == "zz":
        for _ in range(reps):
            ops += [{"gate": "H", "targets": [i]} for i in range(n)]
            ops += [{"gate": "P", "targets": [i], "params": [0.0], "label": f"2x{i}"} for i in range(n)]
            for i in range(n - 1):
                ops += [
                    {"gate": "CX", "controls": [i], "targets": [i + 1]},
                    {"gate": "P", "targets": [i + 1], "params": [0.0], "label": f"φ{i}{i+1}"},
                    {"gate": "CX", "controls": [i], "targets": [i + 1]},
                ]
    else:
        raise ValueError(f"Unknown feature map '{kind}'")
    return ops
