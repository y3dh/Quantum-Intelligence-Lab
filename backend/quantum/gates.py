"""Unitary gate library.

All matrices are written in the computational basis {|0>, |1>} and are exactly
unitary (up to floating point). Rotation conventions follow the standard
textbook / Qiskit definitions:

    RX(θ) = exp(-i θ X / 2)      RY(θ) = exp(-i θ Y / 2)      RZ(θ) = exp(-i θ Z / 2)
    P(λ)  = diag(1, e^{iλ})
    U(θ, φ, λ) = [[cos(θ/2),          -e^{iλ} sin(θ/2)],
                  [e^{iφ} sin(θ/2),  e^{i(φ+λ)} cos(θ/2)]]

Controlled gates are not stored as large matrices: the simulator applies the
base (target) unitary on the subspace where every control qubit is |1>, which
is mathematically identical to the block-diagonal controlled unitary.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

SQRT2_INV = 1.0 / np.sqrt(2.0)

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = SQRT2_INV * np.array([[1, 1], [1, -1]], dtype=complex)
S = np.array([[1, 0], [0, 1j]], dtype=complex)
SDG = S.conj().T
T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
TDG = T.conj().T
SX = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex)
SWAP = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex
)


def rx(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def ry(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def rz(theta: float) -> np.ndarray:
    return np.array(
        [[np.exp(-1j * theta / 2), 0], [0, np.exp(1j * theta / 2)]], dtype=complex
    )


def phase(lam: float) -> np.ndarray:
    return np.array([[1, 0], [0, np.exp(1j * lam)]], dtype=complex)


def u3(theta: float, phi: float, lam: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array(
        [
            [c, -np.exp(1j * lam) * s],
            [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c],
        ],
        dtype=complex,
    )


@dataclass(frozen=True)
class GateSpec:
    """Static description of a gate kind."""

    name: str
    label: str
    n_targets: int
    n_controls: int
    n_params: int
    matrix: Callable[..., np.ndarray]
    description: str
    param_names: tuple[str, ...] = ()


def _const(m: np.ndarray) -> Callable[..., np.ndarray]:
    return lambda: m


GATES: dict[str, GateSpec] = {
    # --- single-qubit, fixed ---
    "I": GateSpec("I", "I", 1, 0, 0, _const(I2), "Identity"),
    "X": GateSpec("X", "X", 1, 0, 0, _const(X), "Pauli-X (bit flip)"),
    "Y": GateSpec("Y", "Y", 1, 0, 0, _const(Y), "Pauli-Y"),
    "Z": GateSpec("Z", "Z", 1, 0, 0, _const(Z), "Pauli-Z (phase flip)"),
    "H": GateSpec("H", "H", 1, 0, 0, _const(H), "Hadamard"),
    "S": GateSpec("S", "S", 1, 0, 0, _const(S), "Phase gate √Z"),
    "SDG": GateSpec("SDG", "S†", 1, 0, 0, _const(SDG), "Inverse phase gate"),
    "T": GateSpec("T", "T", 1, 0, 0, _const(T), "π/8 gate √S"),
    "TDG": GateSpec("TDG", "T†", 1, 0, 0, _const(TDG), "Inverse T gate"),
    "SX": GateSpec("SX", "√X", 1, 0, 0, _const(SX), "Square root of X"),
    # --- single-qubit, parameterised ---
    "RX": GateSpec("RX", "RX", 1, 0, 1, rx, "Rotation about X: exp(-iθX/2)", ("theta",)),
    "RY": GateSpec("RY", "RY", 1, 0, 1, ry, "Rotation about Y: exp(-iθY/2)", ("theta",)),
    "RZ": GateSpec("RZ", "RZ", 1, 0, 1, rz, "Rotation about Z: exp(-iθZ/2)", ("theta",)),
    "P": GateSpec("P", "P", 1, 0, 1, phase, "Phase shift diag(1, e^{iλ})", ("lambda",)),
    "U": GateSpec("U", "U", 1, 0, 3, u3, "General single-qubit unitary U(θ,φ,λ)", ("theta", "phi", "lambda")),
    # --- controlled (control count fixed, base unitary applied to target) ---
    "CX": GateSpec("CX", "CX", 1, 1, 0, _const(X), "Controlled-NOT"),
    "CY": GateSpec("CY", "CY", 1, 1, 0, _const(Y), "Controlled-Y"),
    "CZ": GateSpec("CZ", "CZ", 1, 1, 0, _const(Z), "Controlled-Z"),
    "CH": GateSpec("CH", "CH", 1, 1, 0, _const(H), "Controlled-Hadamard"),
    "CRX": GateSpec("CRX", "CRX", 1, 1, 1, rx, "Controlled RX", ("theta",)),
    "CRY": GateSpec("CRY", "CRY", 1, 1, 1, ry, "Controlled RY", ("theta",)),
    "CRZ": GateSpec("CRZ", "CRZ", 1, 1, 1, rz, "Controlled RZ", ("theta",)),
    "CP": GateSpec("CP", "CP", 1, 1, 1, phase, "Controlled phase", ("lambda",)),
    "CCX": GateSpec("CCX", "CCX", 1, 2, 0, _const(X), "Toffoli (doubly-controlled NOT)"),
    # --- multi-target ---
    "SWAP": GateSpec("SWAP", "SWAP", 2, 0, 0, _const(SWAP), "Swap two qubits"),
    "CSWAP": GateSpec("CSWAP", "CSWAP", 2, 1, 0, _const(SWAP), "Fredkin (controlled SWAP)"),
}

# Aliases accepted from clients.
ALIASES = {"CNOT": "CX", "TOFFOLI": "CCX", "FREDKIN": "CSWAP", "PHASE": "P", "U3": "U"}


def resolve_name(name: str) -> str:
    key = name.strip().upper()
    key = ALIASES.get(key, key)
    if key not in GATES:
        raise ValueError(f"Unknown gate '{name}'. Supported: {sorted(GATES)}")
    return key


def gate_matrix(name: str, params: list[float] | tuple[float, ...] = ()) -> np.ndarray:
    """Return the *target* unitary for a gate (without control structure)."""
    spec = GATES[resolve_name(name)]
    if len(params) != spec.n_params:
        raise ValueError(
            f"Gate {spec.name} expects {spec.n_params} parameter(s), got {len(params)}"
        )
    for p in params:
        if not np.isfinite(p):
            raise ValueError(f"Gate {spec.name} received a non-finite parameter: {p}")
    return spec.matrix(*params)


def is_unitary(m: np.ndarray, atol: float = 1e-10) -> bool:
    d = m.shape[0]
    return bool(np.allclose(m.conj().T @ m, np.eye(d), atol=atol))


def controlled(m: np.ndarray, n_controls: int = 1) -> np.ndarray:
    """Full matrix of a controlled-U (controls are the most significant qubits).

    Only used for documentation / testing; the simulator never builds it.
    """
    d = m.shape[0]
    full = np.eye(d * 2**n_controls, dtype=complex)
    full[-d:, -d:] = m
    return full


def catalogue() -> list[dict]:
    """Serializable gate catalogue for the frontend."""
    return [
        {
            "name": g.name,
            "label": g.label,
            "n_targets": g.n_targets,
            "n_controls": g.n_controls,
            "n_params": g.n_params,
            "param_names": list(g.param_names),
            "description": g.description,
        }
        for g in GATES.values()
    ]
