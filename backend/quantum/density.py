"""Density matrices, partial traces and entanglement measures.

    ρ = |ψ><ψ|                               (pure state)
    ρ_A = Tr_B ρ                              (reduced state)
    S(ρ) = -Tr ρ log2 ρ = -Σ λ_i log2 λ_i     (von Neumann entropy, bits)
    purity  γ = Tr ρ²  ∈ [1/d, 1]
    concurrence (Wootters, two qubits):
        ρ̃ = (Y⊗Y) ρ* (Y⊗Y),  R = sqrt(sqrt(ρ) ρ̃ sqrt(ρ)),
        C = max(0, λ1 - λ2 - λ3 - λ4) with λ_i the eigenvalues of R (desc.)
"""
from __future__ import annotations

import numpy as np
from .gates import X, Y, Z
from .statevector import n_qubits_of

EIG_CUTOFF = 1e-12


def density_matrix(psi: np.ndarray) -> np.ndarray:
    return np.outer(psi, psi.conj())


def partial_trace(rho: np.ndarray, keep: list[int], n: int) -> np.ndarray:
    """Trace out every qubit not in ``keep`` (big-endian qubit indexing)."""
    keep = sorted(keep)
    trace = [q for q in range(n) if q not in keep]
    t = rho.reshape([2] * (2 * n))
    # Repeatedly contract a ket axis with its bra axis, highest index first so
    # the remaining axis numbers stay valid.
    cur_n = n
    for q in sorted(trace, reverse=True):
        t = np.trace(t, axis1=q, axis2=q + cur_n)
        cur_n -= 1
    d = 2 ** len(keep)
    return t.reshape(d, d)


def reduced_from_state(psi: np.ndarray, keep: list[int]) -> np.ndarray:
    n = n_qubits_of(psi)
    keep = sorted(keep)
    trace = [q for q in range(n) if q not in keep]
    t = psi.reshape([2] * n)
    t = np.transpose(t, keep + trace).reshape(2 ** len(keep), -1)
    return t @ t.conj().T


def von_neumann_entropy(rho: np.ndarray) -> float:
    evals = np.linalg.eigvalsh((rho + rho.conj().T) / 2)
    evals = evals[evals > EIG_CUTOFF]
    return float(max(0.0, -np.sum(evals * np.log2(evals))))


def purity(rho: np.ndarray) -> float:
    return float(np.real(np.trace(rho @ rho)))


def bloch_vector(rho1: np.ndarray) -> list[float]:
    """Bloch vector r = (Tr ρX, Tr ρY, Tr ρZ) of a single-qubit density matrix."""
    return [float(np.real(np.trace(rho1 @ P))) for P in (X, Y, Z)]


def psd_sqrt(m: np.ndarray) -> np.ndarray:
    """Square root of a positive semi-definite Hermitian matrix via eigh (robust when singular)."""
    w, v = np.linalg.eigh((m + m.conj().T) / 2)
    return (v * np.sqrt(np.clip(w, 0, None))) @ v.conj().T


def concurrence(rho: np.ndarray) -> float:
    """Wootters concurrence. λ_i are the square roots of the eigenvalues of ρ ρ̃
    (equivalently the eigenvalues of sqrt(sqrt(ρ) ρ̃ sqrt(ρ)))."""
    if rho.shape != (4, 4):
        raise ValueError("Concurrence is defined here for two-qubit states only")
    yy = np.kron(Y, Y)
    rho_tilde = yy @ rho.conj() @ yy
    sq = psd_sqrt(rho)
    lam = np.sqrt(np.clip(np.linalg.eigvalsh(sq @ rho_tilde @ sq), 0, None))
    lam = np.sort(lam)[::-1]
    return float(max(0.0, lam[0] - lam[1] - lam[2] - lam[3]))


def fidelity(rho: np.ndarray, sigma: np.ndarray) -> float:
    """Uhlmann fidelity F = (Tr sqrt(sqrt(ρ) σ sqrt(ρ)))²."""
    sq = psd_sqrt(rho)
    return float(np.real(np.trace(psd_sqrt(sq @ sigma @ sq))) ** 2)


def is_valid_density_matrix(rho: np.ndarray, atol: float = 1e-8) -> bool:
    herm = np.allclose(rho, rho.conj().T, atol=atol)
    tr = abs(np.trace(rho) - 1) < atol
    psd = np.min(np.linalg.eigvalsh((rho + rho.conj().T) / 2)) > -atol
    return bool(herm and tr and psd)


def complex_matrix_payload(m: np.ndarray) -> dict:
    return {"re": np.real(m).tolist(), "im": np.imag(m).tolist()}
