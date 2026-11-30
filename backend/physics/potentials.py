"""Potential-energy presets for the 1-D TISE solver (units: nm, eV, m_e).

Each builder returns ``(x, V, meta)`` where ``x`` are the *interior* grid
points (the Dirichlet walls sit one Δx beyond each end).

Presets
-------
infinite_well  V = 0 on (0, L); walls at 0 and L.          E_n = C (nπ/L)²
harmonic       V = ½ m ω² x² = (ħω)²/(4C) · x²            E_n = ħω (n + ½)
finite_well    V = -V0 for |x| < a/2, 0 otherwise.          bound iff E < 0
double_well    V = V0 ((x/b)² - 1)²  (barrier V0 at x=0, minima at ±b)
linear         V = F x on (0, L), hard wall at x = 0 ("quantum bouncer").
               E_n = |a_n| (C F²)^{1/3}, a_n = zeros of Airy Ai.
"""
from __future__ import annotations

import numpy as np

from .units import kinetic_constant


def _req(params: dict, key: str, lo: float | None = 0.0, hi: float | None = None) -> float:
    if key not in params:
        raise ValueError(f"Missing parameter '{key}'")
    v = float(params[key])
    if not np.isfinite(v):
        raise ValueError(f"Parameter '{key}' must be finite")
    if lo is not None and v <= lo:
        raise ValueError(f"Parameter '{key}' must be > {lo}")
    if hi is not None and v > hi:
        raise ValueError(f"Parameter '{key}' must be ≤ {hi}")
    return v


def _interior(a: float, b: float, n: int) -> np.ndarray:
    return np.linspace(a, b, n + 2)[1:-1]


def build_potential(kind: str, params: dict, mass_me: float, n_points: int):
    C = kinetic_constant(mass_me)
    notes: list[str] = []
    if kind == "infinite_well":
        L = _req(params, "width", 0, 1e3)
        x = _interior(0.0, L, n_points)
        V = np.zeros_like(x)
        meta = {"bound_threshold": None}
    elif kind == "harmonic":
        hw = _req(params, "hbar_omega", 0, 1e3)
        k = hw**2 / (4 * C)
        # Domain: 1.6 × classical turning point of the n=30 level (wavefunctions
        # of every requested state decay to ~0 well before the walls).
        half = 1.6 * np.sqrt(30.5 * hw / k)
        x = _interior(-half, half, n_points)
        V = k * x**2
        meta = {"bound_threshold": None}
        notes.append(f"Domain ±{half:.3f} nm chosen so that hard walls do not perturb low-lying states.")
    elif kind == "finite_well":
        V0 = _req(params, "depth", 0, 1e3)
        a = _req(params, "width", 0, 1e3)
        decay = np.sqrt(C / V0)  # 1/κ for a deeply bound state
        half = a / 2 + max(12 * decay, a)
        x = _interior(-half, half, n_points)
        V = np.where(np.abs(x) < a / 2, -V0, 0.0)
        meta = {"bound_threshold": 0.0}
        notes.append("States with E ≥ 0 are box-quantised continuum states (artefact of finite domain).")
    elif kind == "double_well":
        V0 = _req(params, "barrier_height", 0, 1e3)
        b = _req(params, "separation", 0, 1e3)
        half = 2.2 * b
        x = _interior(-half, half, n_points)
        V = V0 * ((x / b) ** 2 - 1) ** 2
        meta = {"bound_threshold": None}
        notes.append("Near-degenerate pairs below the barrier exhibit tunnelling splitting ΔE.")
    elif kind == "linear":
        F = _req(params, "field", 0, 1e3)  # eV / nm
        L = _req(params, "width", 0, 1e3)
        x = _interior(0.0, L, n_points)
        V = F * x
        meta = {"bound_threshold": None}
        notes.append("Analytic Airy energies assume L → ∞; keep F·L well above the highest level.")
    else:
        raise ValueError(
            f"Unknown potential '{kind}'. Options: infinite_well, harmonic, finite_well, double_well, linear"
        )
    meta["notes"] = notes
    return x, V, meta


def airy_energies(field: float, mass_me: float, n: int) -> list[float]:
    from scipy.special import ai_zeros

    C = kinetic_constant(mass_me)
    zeros = ai_zeros(n)[0]
    return [float(-z * (C * field**2) ** (1 / 3)) for z in zeros]
