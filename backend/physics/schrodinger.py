"""Time-independent Schrödinger equation (TISE) in one dimension.

    -ħ²/(2m) ψ''(x) + V(x) ψ(x) = E ψ(x)

Discretisation
--------------
Second-order central finite differences on a uniform grid of N interior points
with spacing Δx and homogeneous Dirichlet boundary conditions ψ(x_0)=ψ(x_{N+1})=0
(equivalent to infinitely high walls at the domain edges):

    H_ii = 2C/Δx² + V_i ,   H_i,i±1 = -C/Δx² ,   C = ħ²/(2m)

H is real-symmetric tridiagonal and is diagonalised with LAPACK
(`scipy.linalg.eigh_tridiagonal`). The global truncation error of each
eigenvalue is O(Δx²). Eigenvectors are normalised so that Σ|ψ_i|² Δx = 1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh_tridiagonal

from .potentials import airy_energies, build_potential
from .units import HBAR_EV_FS, kinetic_constant

MAX_POINTS = 6000
MAX_STATES = 30


@dataclass
class TISEResult:
    x: np.ndarray
    potential: np.ndarray
    energies: np.ndarray
    wavefunctions: np.ndarray  # shape (n_states, N)
    dx: float
    C: float


def solve_tise(x: np.ndarray, V: np.ndarray, mass_me: float, n_states: int) -> TISEResult:
    if x.ndim != 1 or x.size != V.size:
        raise ValueError("x and V must be 1-D arrays of equal length")
    if x.size < 20 or x.size > MAX_POINTS:
        raise ValueError(f"Number of grid points must be in [20, {MAX_POINTS}]")
    if not 1 <= n_states <= min(MAX_STATES, x.size - 1):
        raise ValueError(f"n_states must be in [1, {MAX_STATES}]")
    if not np.all(np.isfinite(V)):
        raise ValueError("Potential contains non-finite values")
    dx = float(x[1] - x[0])
    C = kinetic_constant(mass_me)
    diag = 2 * C / dx**2 + V
    off = np.full(x.size - 1, -C / dx**2)
    E, vecs = eigh_tridiagonal(diag, off, select="i", select_range=(0, n_states - 1))
    psi = vecs.T / np.sqrt(dx)
    # Fix the arbitrary global sign: make the first significant lobe positive.
    for i in range(psi.shape[0]):
        j = int(np.argmax(np.abs(psi[i]) > 1e-3 * np.max(np.abs(psi[i]))))
        if psi[i, j] < 0:
            psi[i] *= -1
    return TISEResult(x, V, E, psi, dx, C)


def expectation_values(res: TISEResult, i: int) -> dict:
    """<x>, Δx, <p>, Δp, <T>, <V> and the uncertainty product Δx·Δp / (ħ/2).

    Momentum quantities use ħ k units (eV·fs/nm); for real bound eigenstates <p>=0.
    """
    psi, x, dx = res.wavefunctions[i], res.x, res.dx
    rho = psi**2
    ex = float(np.sum(x * rho) * dx)
    ex2 = float(np.sum(x**2 * rho) * dx)
    dpsi = np.gradient(psi, dx)
    # <p²> = ħ² ∫ |ψ'|² dx (integration by parts with Dirichlet BCs)
    ep2_over_hbar2 = float(np.sum(dpsi**2) * dx)
    sigma_x = float(np.sqrt(max(ex2 - ex**2, 0.0)))
    sigma_k = float(np.sqrt(ep2_over_hbar2))
    kinetic = float(res.C * ep2_over_hbar2)
    potential = float(np.sum(res.potential * rho) * dx)
    return {
        "mean_x": ex,
        "sigma_x": sigma_x,
        "sigma_k": sigma_k,
        "sigma_p": sigma_k * HBAR_EV_FS,
        "uncertainty_ratio": sigma_x * sigma_k / 0.5,  # Δx Δp / (ħ/2) ≥ 1
        "kinetic": kinetic,
        "potential": potential,
        "norm": float(np.sum(rho) * dx),
    }


def analytic_energies(kind: str, params: dict, mass_me: float, n: int) -> list[float] | None:
    """Closed-form eigenvalues where they exist (for validation)."""
    C = kinetic_constant(mass_me)
    if kind == "infinite_well":
        L = params["width"]
        return [float(C * (k * np.pi / L) ** 2) for k in range(1, n + 1)]
    if kind == "harmonic":
        hw = params["hbar_omega"]
        return [float(hw * (k + 0.5)) for k in range(n)]
    if kind == "linear":
        return airy_energies(params["field"], mass_me, n)
    return None


def solve_preset(kind: str, params: dict, mass_me: float, n_states: int, n_points: int) -> dict:
    x, V, meta = build_potential(kind, params, mass_me, n_points)
    res = solve_tise(x, V, mass_me, n_states)
    exact = analytic_energies(kind, params, mass_me, n_states)
    bound = meta.get("bound_threshold")
    states = []
    for i in range(len(res.energies)):
        ev = expectation_values(res, i)
        states.append(
            {
                "n": i,
                "energy": float(res.energies[i]),
                "exact_energy": exact[i] if exact else None,
                "relative_error": (abs(res.energies[i] - exact[i]) / abs(exact[i])) if exact and exact[i] else None,
                "bound": (res.energies[i] < bound) if bound is not None else True,
                "psi": res.wavefunctions[i].tolist(),
                "probability_density": (res.wavefunctions[i] ** 2).tolist(),
                **ev,
            }
        )
    return {
        "kind": kind,
        "params": params,
        "mass_me": mass_me,
        "grid": {"n_points": int(x.size), "dx": res.dx, "x_min": float(x[0]), "x_max": float(x[-1])},
        "x": x.tolist(),
        "potential": V.tolist(),
        "states": states,
        "kinetic_constant": res.C,
        "method": "Second-order finite differences, Dirichlet BCs, LAPACK tridiagonal eigensolver",
        "notes": meta.get("notes", []),
        "units": {"x": "nm", "energy": "eV", "mass": "m_e"},
    }
