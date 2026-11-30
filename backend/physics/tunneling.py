"""Quantum tunnelling through 1-D potential barriers.

Two independent methods are provided so results can be cross-checked:

1. **Stationary scattering (transfer matrix).** For a piecewise-constant
   potential, ψ_j(x) = A_j e^{i k_j x} + B_j e^{-i k_j x} with
   k_j = sqrt((E - V_j)/C) (imaginary inside classically forbidden regions).
   Continuity of ψ and ψ' at each interface gives a 2×2 transfer matrix.
   T(E) = (k_out/k_in) |A_out|² with no wave incident from the right.
   For a single rectangular barrier the closed form is

       E < V0:  T = [1 + V0² sinh²(κa) / (4E(V0-E))]⁻¹,  κ = sqrt((V0-E)/C)
       E > V0:  T = [1 + V0² sin²(qa)  / (4E(E-V0))]⁻¹,  q = sqrt((E-V0)/C)

2. **Time-dependent wave packet (Crank–Nicolson).**
       (1 + iHΔt/2ħ) ψ^{n+1} = (1 - iHΔt/2ħ) ψ^n
   The Cayley form is exactly unitary, so the discrete norm is conserved to
   round-off; it is second-order accurate in Δt and Δx. Dirichlet walls bound
   the domain; the simulation length is chosen so the packet does not reach
   them before the transmitted/reflected probabilities have settled.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu

from .units import HBAR_EV_FS, group_velocity_nm_per_fs, kinetic_constant

E_EPS = 1e-9


# ---------------------------------------------------------------- stationary
def barrier_regions(kind: str, height: float, width: float, gap: float = 1.0) -> list[tuple[float, float, float]]:
    """Return [(x_start, x_end, V)] for the scattering region (V=0 outside)."""
    if height <= 0 or width <= 0:
        raise ValueError("Barrier height and width must be positive")
    if kind == "rectangular":
        return [(0.0, width, height)]
    if kind == "double":
        if gap <= 0:
            raise ValueError("Gap must be positive")
        return [(0.0, width, height), (width, width + gap, 0.0), (width + gap, 2 * width + gap, height)]
    if kind == "step":
        return [(0.0, np.inf, height)]
    raise ValueError("Barrier kind must be 'rectangular', 'double' or 'step'")


def transmission_transfer_matrix(E: float, regions: list[tuple[float, float, float]], C: float) -> float:
    if E <= 0:
        return 0.0
    pots = [0.0] + [r[2] for r in regions]
    bounds = [r[0] for r in regions]
    if not np.isfinite(regions[-1][1]):
        pass  # semi-infinite step: last region extends to +∞
    else:
        pots.append(0.0)
        bounds.append(regions[-1][1])

    def k_of(v: float) -> complex:
        d = E - v
        if abs(d) < E_EPS:
            d = E_EPS
        return np.sqrt(complex(d / C))

    ks = [k_of(v) for v in pots]

    def M(k: complex, x: float) -> np.ndarray:
        e1, e2 = np.exp(1j * k * x), np.exp(-1j * k * x)
        return np.array([[e1, e2], [1j * k * e1, -1j * k * e2]], dtype=complex)

    total = np.eye(2, dtype=complex)
    for j, x in enumerate(bounds):
        total = np.linalg.solve(M(ks[j + 1], x), M(ks[j], x)) @ total
    b0 = -total[1, 0] / total[1, 1]
    a_out = total[0, 0] + total[0, 1] * b0
    k_in, k_out = ks[0], ks[-1]
    if abs(k_out.imag) > 1e-12:  # evanescent outgoing wave -> no transmission
        return 0.0
    T = float((k_out.real / k_in.real) * abs(a_out) ** 2)
    return float(np.clip(T, 0.0, 1.0)) if np.isfinite(T) else 0.0


def transmission_rectangular_analytic(E: float, V0: float, a: float, C: float) -> float:
    if E <= 0:
        return 0.0
    if abs(E - V0) < 1e-12:
        return float(1.0 / (1.0 + V0 * a**2 / (4 * C)))
    if E < V0:
        kappa = np.sqrt((V0 - E) / C)
        x = kappa * a
        if x > 350:  # sinh² overflow: T ≈ 16E(V0-E)/V0² e^{-2κa} ≈ 0
            return 0.0
        return float(1.0 / (1.0 + V0**2 * np.sinh(x) ** 2 / (4 * E * (V0 - E))))
    q = np.sqrt((E - V0) / C)
    return float(1.0 / (1.0 + V0**2 * np.sin(q * a) ** 2 / (4 * E * (E - V0))))


def transmission_spectrum(
    kind: str, height: float, width: float, mass_me: float, e_max: float, n_energies: int = 400, gap: float = 1.0
) -> dict:
    if e_max <= 0 or not np.isfinite(e_max):
        raise ValueError("e_max must be positive")
    if not 10 <= n_energies <= 5000:
        raise ValueError("n_energies must be in [10, 5000]")
    C = kinetic_constant(mass_me)
    regions = barrier_regions(kind, height, width, gap)
    E = np.linspace(e_max / n_energies, e_max, n_energies)
    T_tm = np.array([transmission_transfer_matrix(e, regions, C) for e in E])
    out = {
        "energies": E.tolist(),
        "transmission": T_tm.tolist(),
        "reflection": (1 - T_tm).tolist(),
        "regions": [[r[0], (r[1] if np.isfinite(r[1]) else None), r[2]] for r in regions],
        "method": "Transfer matrix (piecewise-constant potential)",
    }
    if kind == "rectangular":
        T_an = np.array([transmission_rectangular_analytic(e, height, width, C) for e in E])
        out["transmission_analytic"] = T_an.tolist()
        out["max_abs_difference"] = float(np.max(np.abs(T_an - T_tm)))
    # Characteristic decay length for E = height/2 (WKB intuition).
    out["decay_length_half_height_nm"] = float(1.0 / np.sqrt((height / 2) / C))
    return out


# ------------------------------------------------------------- time-dependent
def simulate_wavepacket(
    energy: float,
    sigma: float,
    barrier_height: float,
    barrier_width: float,
    mass_me: float = 1.0,
    domain: float = 60.0,
    n_points: int = 1500,
    n_frames: int = 80,
    kind: str = "rectangular",
    gap: float = 1.0,
    duration_fs: float | None = None,
) -> dict:
    if energy <= 0 or sigma <= 0 or domain <= 0:
        raise ValueError("energy, sigma and domain must be positive")
    if not 200 <= n_points <= 6000:
        raise ValueError("n_points must be in [200, 6000]")
    if not 2 <= n_frames <= 300:
        raise ValueError("n_frames must be in [2, 300]")
    C = kinetic_constant(mass_me)
    regions = barrier_regions(kind, barrier_height, barrier_width, gap)
    if kind == "step":
        raise ValueError("Use 'rectangular' or 'double' for the wave-packet simulation")
    total_w = regions[-1][1]

    x = np.linspace(-domain / 2, domain / 2, n_points)
    dx = float(x[1] - x[0])
    shift = total_w / 2  # centre the barrier structure at x = 0
    V = np.zeros_like(x)
    grid_regions = []
    for (a, b, v) in regions:
        mask = (x >= a - shift) & (x < b - shift)
        if not mask.any():
            raise ValueError("Barrier narrower than the grid spacing; increase n_points")
        V[mask] = v
        idx = np.nonzero(mask)[0]
        # Cell-centred interpretation: each grid point represents [x_i - Δx/2, x_i + Δx/2].
        grid_regions.append((x[idx[0]] - dx / 2 + shift, x[idx[-1]] + dx / 2 + shift, v))

    k0 = np.sqrt(energy / C)
    lam = 2 * np.pi / k0
    if dx > lam / 8:
        raise ValueError(
            f"Grid too coarse: Δx={dx:.4f} nm vs de Broglie λ={lam:.4f} nm. Increase n_points or reduce domain."
        )
    x0 = -domain / 4
    if x0 + 4 * sigma > -shift:
        raise ValueError("Wave packet overlaps the barrier initially; reduce sigma or increase domain.")
    psi = (2 * np.pi * sigma**2) ** -0.25 * np.exp(-((x - x0) ** 2) / (4 * sigma**2)) * np.exp(1j * k0 * x)
    psi /= np.sqrt(np.sum(np.abs(psi) ** 2) * dx)

    v_g = group_velocity_nm_per_fs(energy, mass_me)
    if duration_fs is None:
        # Time for the packet centre to travel from x0 to ~3/8 of the domain past the barrier.
        duration_fs = (abs(x0) + domain * 0.3) / v_g
    if duration_fs <= 0 or not np.isfinite(duration_fs):
        raise ValueError("duration_fs must be positive")
    n_steps = int(np.clip(duration_fs / (0.02 * HBAR_EV_FS / max(energy, barrier_height)), 400, 8000))
    dt = duration_fs / n_steps

    # H = -C d²/dx² + V, Dirichlet walls
    main = 2 * C / dx**2 + V
    off = np.full(n_points - 1, -C / dx**2)
    H = diags([off, main, off], [-1, 0, 1], format="csc", dtype=complex)
    eye = diags([np.ones(n_points)], [0], format="csc", dtype=complex)
    A = (eye + 1j * dt / (2 * HBAR_EV_FS) * H).tocsc()
    B = (eye - 1j * dt / (2 * HBAR_EV_FS) * H).tocsr()
    lu = splu(A)

    left = x < (regions[0][0] - shift)
    right = x >= (total_w - shift)
    frame_every = max(1, n_steps // (n_frames - 1))
    stride = max(1, n_points // 500)

    frames, times, T_t, R_t, norms = [], [], [], [], []

    def record(step: int) -> None:
        dens = np.abs(psi) ** 2
        frames.append(dens[::stride].tolist())
        times.append(step * dt)
        T_t.append(float(np.sum(dens[right]) * dx))
        R_t.append(float(np.sum(dens[left]) * dx))
        norms.append(float(np.sum(dens) * dx))

    record(0)
    for step in range(1, n_steps + 1):
        psi = lu.solve(B @ psi)
        if step % frame_every == 0 or step == n_steps:
            record(step)

    # Energy-averaged stationary prediction for comparison:
    # T̄ = ∫ |φ(k)|² T(E(k)) dk with |φ(k)|² Gaussian of width σ_k = 1/(2σ).
    sigma_k = 1 / (2 * sigma)
    ks = np.linspace(max(k0 - 5 * sigma_k, 1e-6), k0 + 5 * sigma_k, 600)
    wk = np.exp(-((ks - k0) ** 2) / (2 * sigma_k**2))
    Ts = np.array([transmission_transfer_matrix(C * k**2, grid_regions, C) for k in ks])
    T_expected = float(np.sum(wk * Ts) / np.sum(wk))

    return {
        "x": x[::stride].tolist(),
        "potential": V[::stride].tolist(),
        "frames": frames,
        "times_fs": times,
        "transmitted": T_t,
        "reflected": R_t,
        "norm": norms,
        "max_norm_deviation": float(np.max(np.abs(np.array(norms) - 1))),
        "final_transmission": T_t[-1],
        "final_reflection": R_t[-1],
        "expected_transmission_stationary": T_expected,
        "transmission_at_mean_energy": transmission_transfer_matrix(energy, grid_regions, C),
        "effective_barrier_widths_nm": [float(b - a) for (a, b, v) in grid_regions if v > 0],
        "de_broglie_wavelength_nm": lam,
        "group_velocity_nm_per_fs": v_g,
        "dt_fs": dt,
        "n_steps": n_steps,
        "dx_nm": float(dx),
        "method": "Crank–Nicolson (Cayley) propagator, sparse LU, Dirichlet walls",
    }
