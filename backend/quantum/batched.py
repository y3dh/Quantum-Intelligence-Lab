"""Batched state-vector kernels used by the quantum machine-learning models.

States have shape ``(B, 2, 2, ..., 2)`` (one n-qubit state per data sample,
big-endian qubit axes 1..n). Single-qubit gates may carry a per-sample matrix of
shape ``(B, 2, 2)`` so that data-dependent encodings are applied to the whole
batch in one ``einsum``.
"""
from __future__ import annotations

import numpy as np


def zero_states(batch: int, n: int) -> np.ndarray:
    psi = np.zeros((batch,) + (2,) * n, dtype=complex)
    psi[(slice(None),) + (0,) * n] = 1.0
    return psi


def _axis(q: int) -> int:
    return q + 1  # axis 0 is the batch axis


def apply_1q(psi: np.ndarray, u: np.ndarray, q: int) -> np.ndarray:
    """Apply a (2,2) or per-sample (B,2,2) unitary to qubit q."""
    ax = _axis(q)
    psi = np.moveaxis(psi, ax, -1)
    if u.ndim == 2:
        out = psi @ u.T
    else:  # (B,2,2): out[b,...,i] = Σ_j u[b,i,j] psi[b,...,j]
        shape = psi.shape
        flat = psi.reshape(shape[0], -1, 2)
        out = np.einsum("bij,bkj->bki", u, flat).reshape(shape)
    return np.moveaxis(out, -1, ax)


def apply_cx(psi: np.ndarray, control: int, target: int) -> np.ndarray:
    out = psi.copy()
    idx = [slice(None)] * psi.ndim
    idx[_axis(control)] = 1
    sub = out[tuple(idx)]
    t_ax = _axis(target) - (1 if target > control else 0)
    out[tuple(idx)] = np.flip(sub, axis=t_ax)
    return out


def apply_diag_phase_pair(psi: np.ndarray, q1: int, q2: int, phi: np.ndarray) -> np.ndarray:
    """exp(i φ Z⊗Z / ...) style term used by the ZZ feature map:
    CX(q1,q2) · P(φ) on q2 · CX(q1,q2) multiplies |b1 b2> by e^{i φ (b1 XOR b2)}."""
    out = psi.copy()
    phase = np.exp(1j * phi).reshape((-1,) + (1,) * (psi.ndim - 1))
    for b1, b2 in ((0, 1), (1, 0)):
        idx = [slice(None)] * psi.ndim
        idx[_axis(q1)], idx[_axis(q2)] = b1, b2
        sl = tuple(idx)
        out[sl] = out[sl] * phase.reshape((-1,) + (1,) * (out[sl].ndim - 1))
    return out


def ry_batch(theta: np.ndarray) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    m = np.empty((theta.size, 2, 2), dtype=complex)
    m[:, 0, 0], m[:, 0, 1], m[:, 1, 0], m[:, 1, 1] = c, -s, s, c
    return m


def rz_batch(theta: np.ndarray) -> np.ndarray:
    m = np.zeros((theta.size, 2, 2), dtype=complex)
    m[:, 0, 0] = np.exp(-1j * theta / 2)
    m[:, 1, 1] = np.exp(1j * theta / 2)
    return m


def phase_batch(lam: np.ndarray) -> np.ndarray:
    m = np.zeros((lam.size, 2, 2), dtype=complex)
    m[:, 0, 0] = 1
    m[:, 1, 1] = np.exp(1j * lam)
    return m


def expval_z(psi: np.ndarray, q: int) -> np.ndarray:
    """<Z_q> for each sample in the batch."""
    p = np.abs(np.moveaxis(psi, _axis(q), 1)) ** 2
    p = p.reshape(p.shape[0], 2, -1).sum(axis=2)
    return p[:, 0] - p[:, 1]


def flatten(psi: np.ndarray) -> np.ndarray:
    return psi.reshape(psi.shape[0], -1)
