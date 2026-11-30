"""Dense state-vector simulator.

Conventions
-----------
* An n-qubit pure state is a complex vector of length 2**n.
* **Big-endian ordering**: qubit 0 is the *leftmost* (most significant) bit of
  the basis label, i.e. index ``k`` corresponds to ``|q0 q1 ... q_{n-1}>`` with
  ``k = sum_j q_j 2**(n-1-j)``. (Qiskit uses the opposite, little-endian,
  convention; :mod:`backend.quantum.qiskit_bridge` converts between them.)
* Gates are applied by tensor contraction on the reshaped ``(2,)*n`` tensor, so
  the full ``2**n x 2**n`` operator is never formed. Controlled gates act only on
  the slice where all controls are |1>.
"""
from __future__ import annotations

import numpy as np

NORM_TOL = 1e-9
MAX_QUBITS = 16


def zero_state(n_qubits: int) -> np.ndarray:
    if not 1 <= n_qubits <= MAX_QUBITS:
        raise ValueError(f"n_qubits must be in [1, {MAX_QUBITS}], got {n_qubits}")
    psi = np.zeros(2**n_qubits, dtype=complex)
    psi[0] = 1.0
    return psi


def normalize(psi: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(psi)
    if not np.isfinite(norm) or norm < 1e-15:
        raise ValueError("Cannot normalize a zero or non-finite state vector")
    return psi / norm


def n_qubits_of(psi: np.ndarray) -> int:
    n = int(round(np.log2(psi.size)))
    if 2**n != psi.size:
        raise ValueError(f"State length {psi.size} is not a power of two")
    return n


def apply_unitary(
    psi: np.ndarray,
    u: np.ndarray,
    targets: list[int] | tuple[int, ...],
    controls: list[int] | tuple[int, ...] = (),
) -> np.ndarray:
    """Return U applied to ``targets`` (conditioned on ``controls`` all being |1>)."""
    n = n_qubits_of(psi)
    targets, controls = list(targets), list(controls)
    k = len(targets)
    if u.shape != (2**k, 2**k):
        raise ValueError(f"Unitary shape {u.shape} does not match {k} target qubit(s)")
    all_q = targets + controls
    if len(set(all_q)) != len(all_q):
        raise ValueError(f"Targets {targets} and controls {controls} must be distinct")
    for q in all_q:
        if not 0 <= q < n:
            raise ValueError(f"Qubit index {q} out of range for {n} qubit(s)")

    tensor = psi.reshape([2] * n).copy()
    index: list[slice | int] = [slice(None)] * n
    for c in controls:
        index[c] = 1
    sub = tensor[tuple(index)]
    remaining = [q for q in range(n) if q not in controls]
    t_axes = [remaining.index(t) for t in targets]
    u_t = u.reshape([2] * (2 * k))
    out = np.tensordot(u_t, sub, axes=(list(range(k, 2 * k)), t_axes))
    out = np.moveaxis(out, list(range(k)), t_axes)
    tensor[tuple(index)] = out
    return tensor.reshape(-1)


def probabilities(psi: np.ndarray) -> np.ndarray:
    p = np.abs(psi) ** 2
    s = p.sum()
    return p / s if s > 0 else p


def marginal_probabilities(psi: np.ndarray, qubits: list[int]) -> np.ndarray:
    """Probability distribution over a subset of qubits (big-endian in given order)."""
    n = n_qubits_of(psi)
    p = probabilities(psi).reshape([2] * n)
    others = tuple(q for q in range(n) if q not in qubits)
    marg = p.sum(axis=others) if others else p
    # After summing, remaining axes are in ascending order; permute to requested order.
    asc = sorted(qubits)
    marg = np.transpose(marg, [asc.index(q) for q in qubits])
    return marg.reshape(-1)


def measure_qubit(
    psi: np.ndarray, qubit: int, rng: np.random.Generator
) -> tuple[int, np.ndarray]:
    """Projective Z-basis measurement of one qubit. Returns (outcome, collapsed state)."""
    n = n_qubits_of(psi)
    tensor = psi.reshape([2] * n)
    p1 = float(np.sum(np.abs(np.take(tensor, 1, axis=qubit)) ** 2))
    p1 = min(max(p1, 0.0), 1.0)
    outcome = int(rng.random() < p1)
    proj = tensor.copy()
    idx: list[slice | int] = [slice(None)] * n
    idx[qubit] = 1 - outcome
    proj[tuple(idx)] = 0.0
    return outcome, normalize(proj.reshape(-1))


def sample_counts(
    probs: np.ndarray, n_bits: int, shots: int, rng: np.random.Generator
) -> dict[str, int]:
    outcomes = rng.choice(probs.size, size=shots, p=probs / probs.sum())
    values, counts = np.unique(outcomes, return_counts=True)
    return {format(int(v), f"0{n_bits}b"): int(c) for v, c in zip(values, counts)}


def check_normalized(psi: np.ndarray, tol: float = NORM_TOL) -> float:
    """Return the norm deviation |<ψ|ψ> - 1|; raise if it exceeds ``tol``."""
    dev = abs(float(np.vdot(psi, psi).real) - 1.0)
    if dev > tol:
        raise FloatingPointError(f"State norm drifted by {dev:.3e}")
    return dev


def basis_labels(n: int) -> list[str]:
    return [format(i, f"0{n}b") for i in range(2**n)]
