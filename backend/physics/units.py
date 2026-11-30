"""Physical constants and the unit system used by the physics solvers.

Unit system (chosen so that electron-scale problems have O(1) numbers):

    length  : nanometre (nm)
    energy  : electron-volt (eV)
    time    : femtosecond (fs)
    mass    : electron masses (m_e)

Derived constants (CODATA 2018):

    ħ           = 0.6582119569 eV·fs
    ħ²/(2 m_e)  = 0.0380998212 eV·nm²     ("kinetic constant" C)
    h c         = 1239.84198 eV·nm

For a particle of mass m = μ m_e the kinetic constant is C(μ) = 0.0380998212/μ.
"""
from __future__ import annotations

import numpy as np

HBAR_EV_FS = 0.6582119569          # ħ in eV·fs
HBAR2_OVER_2ME = 0.0380998212      # ħ²/(2 m_e) in eV·nm²
ELECTRON_MASS_KG = 9.1093837015e-31
EV_J = 1.602176634e-19
PLANCK_EV_S = 4.135667696e-15


def kinetic_constant(mass_me: float) -> float:
    """ħ²/(2m) in eV·nm² for a particle of mass ``mass_me`` electron masses."""
    if not np.isfinite(mass_me) or mass_me <= 0:
        raise ValueError("Mass must be a positive, finite number of electron masses")
    return HBAR2_OVER_2ME / mass_me


def de_broglie_wavelength_nm(energy_ev: float, mass_me: float) -> float:
    """λ = h / p = 2π sqrt(ħ² / (2 m E))   [nm]."""
    if energy_ev <= 0:
        raise ValueError("Kinetic energy must be positive")
    return float(2 * np.pi * np.sqrt(kinetic_constant(mass_me) / energy_ev))


def wavenumber(energy_ev: float, mass_me: float) -> float:
    """k = sqrt(2 m E) / ħ   [nm⁻¹]."""
    return float(np.sqrt(energy_ev / kinetic_constant(mass_me)))


def group_velocity_nm_per_fs(energy_ev: float, mass_me: float) -> float:
    """v = ħk/m = 2 C k / ħ   [nm/fs]."""
    c = kinetic_constant(mass_me)
    return float(2 * c * wavenumber(energy_ev, mass_me) / HBAR_EV_FS)
