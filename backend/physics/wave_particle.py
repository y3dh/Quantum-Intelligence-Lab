"""Wave–particle duality: the double-slit experiment with massive particles.

Far-field (Fraunhofer) intensity for two slits of width w, centre separation d,
illuminated by particles of de Broglie wavelength λ = h/p:

    I(θ) ∝ cos²(π d sinθ / λ) · sinc²(π w sinθ / λ)       (coherent, no which-path info)
    I(θ) ∝ sinc²(π w sinθ / λ)                            (which-path known: incoherent sum
                                                            of the two single-slit patterns)

Screen position y = L tanθ. Individual detection events are drawn by Monte
Carlo sampling from the normalised I(y), showing how the interference pattern
emerges from discrete particle impacts. The "detector efficiency" η linearly
interpolates between the two cases (partial which-path information):
    I = (1-η) I_coherent + η I_incoherent
"""
from __future__ import annotations

import numpy as np

from .units import de_broglie_wavelength_nm


def double_slit(
    energy_ev: float,
    mass_me: float,
    slit_width_nm: float,
    slit_separation_nm: float,
    screen_distance_nm: float,
    n_particles: int,
    which_path: float = 0.0,
    seed: int | None = None,
    n_screen: int = 800,
) -> dict:
    for name, v in [("slit_width_nm", slit_width_nm), ("slit_separation_nm", slit_separation_nm),
                    ("screen_distance_nm", screen_distance_nm)]:
        if v <= 0 or not np.isfinite(v):
            raise ValueError(f"{name} must be positive")
    if slit_separation_nm <= slit_width_nm:
        raise ValueError("Slit separation must exceed slit width")
    if not 0 <= which_path <= 1:
        raise ValueError("which_path must be in [0, 1]")
    if not 0 <= n_particles <= 200_000:
        raise ValueError("n_particles must be in [0, 200000]")
    lam = de_broglie_wavelength_nm(energy_ev, mass_me)
    if lam >= slit_width_nm * 20:
        pass  # still valid, very broad pattern
    # Screen half-width: cover the central single-slit envelope out to the 3rd minimum.
    s = min(3 * lam / slit_width_nm, 0.95)
    theta_max = np.arcsin(s)
    y_max = screen_distance_nm * np.tan(theta_max)
    y = np.linspace(-y_max, y_max, n_screen)
    theta = np.arctan(y / screen_distance_nm)
    beta = np.pi * slit_width_nm * np.sin(theta) / lam
    alpha = np.pi * slit_separation_nm * np.sin(theta) / lam
    envelope = np.sinc(beta / np.pi) ** 2  # np.sinc(x) = sin(πx)/(πx)
    coherent = np.cos(alpha) ** 2 * envelope
    incoherent = 0.5 * envelope
    # Normalise both to unit area on the screen so they are comparable.
    dy = y[1] - y[0]
    coherent_n = coherent / (np.sum(coherent) * dy)
    incoherent_n = incoherent / (np.sum(incoherent) * dy)
    intensity = (1 - which_path) * coherent_n + which_path * incoherent_n

    rng = np.random.default_rng(seed)
    p = intensity / intensity.sum()
    idx = rng.choice(y.size, size=n_particles, p=p) if n_particles else np.array([], dtype=int)
    hits = y[idx] + rng.uniform(-dy / 2, dy / 2, size=idx.size)
    hist, edges = np.histogram(hits, bins=120, range=(-y_max, y_max))

    # Fringe visibility V = (Imax - Imin)/(Imax + Imin) near the centre.
    centre = np.abs(y) < screen_distance_nm * lam / slit_separation_nm
    seg = intensity[centre]
    visibility = float((seg.max() - seg.min()) / (seg.max() + seg.min())) if seg.size else 0.0

    return {
        "wavelength_nm": lam,
        "fringe_spacing_nm": float(screen_distance_nm * lam / slit_separation_nm),
        "y": y.tolist(),
        "intensity": intensity.tolist(),
        "coherent": coherent_n.tolist(),
        "incoherent": incoherent_n.tolist(),
        "hits": hits[:5000].tolist(),
        "histogram": {"counts": hist.tolist(), "edges": edges.tolist()},
        "visibility": visibility,
        "n_particles": int(n_particles),
        "method": "Fraunhofer far-field diffraction + Monte Carlo detection sampling",
    }
