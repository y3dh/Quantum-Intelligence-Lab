import numpy as np
import pytest

from backend.physics.schrodinger import solve_preset
from backend.physics.tunneling import (
    barrier_regions,
    simulate_wavepacket,
    transmission_rectangular_analytic,
    transmission_transfer_matrix,
)
from backend.physics.units import kinetic_constant
from backend.physics.wave_particle import double_slit


def test_infinite_well_analytic():
    r = solve_preset("infinite_well", {"width": 2.0}, 1.0, 6, 2000)
    for s in r["states"]:
        assert s["relative_error"] < 1e-4
        assert s["norm"] == pytest.approx(1.0, abs=1e-6)


def test_harmonic_oscillator_and_uncertainty():
    r = solve_preset("harmonic", {"hbar_omega": 0.3}, 1.0, 5, 2500)
    for s in r["states"]:
        assert s["relative_error"] < 1e-3
        assert s["uncertainty_ratio"] >= 1 - 1e-3
    # Ground state of the HO saturates Heisenberg: Δx Δp = ħ/2
    assert r["states"][0]["uncertainty_ratio"] == pytest.approx(1.0, abs=2e-3)
    # Virial theorem for V ∝ x²: <T> = <V>
    s0 = r["states"][0]
    assert s0["kinetic"] == pytest.approx(s0["potential"], rel=5e-3)


def test_linear_potential_airy():
    r = solve_preset("linear", {"field": 5.0, "width": 4.0}, 1.0, 4, 3000)
    assert max(s["relative_error"] for s in r["states"]) < 1e-3


def test_mass_scaling():
    a = solve_preset("infinite_well", {"width": 1.0}, 1.0, 1, 1500)["states"][0]["energy"]
    b = solve_preset("infinite_well", {"width": 1.0}, 2.0, 1, 1500)["states"][0]["energy"]
    assert a / b == pytest.approx(2.0, rel=1e-6)


def test_finite_well_bound_states_below_zero():
    r = solve_preset("finite_well", {"depth": 2.0, "width": 1.0}, 1.0, 4, 2000)
    bound = [s for s in r["states"] if s["bound"]]
    assert len(bound) >= 1
    assert all(-2.0 < s["energy"] < 0 for s in bound)


@pytest.mark.parametrize("E", [0.1, 0.5, 0.99, 1.0, 1.01, 2.0, 5.0])
def test_transfer_matrix_vs_analytic(E):
    C = kinetic_constant(1.0)
    regions = barrier_regions("rectangular", 1.0, 0.6)
    assert transmission_transfer_matrix(E, regions, C) == pytest.approx(
        transmission_rectangular_analytic(E, 1.0, 0.6, C), abs=1e-6)


def test_double_barrier_resonance():
    C = kinetic_constant(1.0)
    regions = barrier_regions("double", 1.0, 0.3, gap=1.0)
    E = np.linspace(0.01, 0.99, 3000)
    T = np.array([transmission_transfer_matrix(e, regions, C) for e in E])
    assert T.max() > 0.99  # resonant tunnelling reaches full transmission


def test_step_potential_flux_conservation():
    C = kinetic_constant(1.0)
    # Analytic step transmission for E > V0: T = 4 k q / (k + q)²
    E, V0 = 2.0, 1.0
    k, q = np.sqrt(E / C), np.sqrt((E - V0) / C)
    assert transmission_transfer_matrix(E, barrier_regions("step", V0, 1.0), C) == pytest.approx(4 * k * q / (k + q) ** 2)
    assert transmission_transfer_matrix(0.5, barrier_regions("step", V0, 1.0), C) == 0.0


def test_wavepacket_unitary_and_consistent():
    r = simulate_wavepacket(0.8, 1.5, 1.0, 0.3, n_points=1500, n_frames=20)
    assert r["max_norm_deviation"] < 1e-8
    assert r["final_transmission"] + r["final_reflection"] == pytest.approx(1.0, abs=5e-3)
    assert r["final_transmission"] == pytest.approx(r["expected_transmission_stationary"], abs=0.02)


def test_double_slit():
    r = double_slit(50, 1, 0.5, 2.0, 1e6, 5000, 0.0, seed=0)
    assert r["wavelength_nm"] == pytest.approx(0.17344, rel=1e-3)  # 50 eV electron
    assert r["visibility"] > 0.95
    r2 = double_slit(50, 1, 0.5, 2.0, 1e6, 100, 1.0, seed=0)
    assert r2["visibility"] < 0.3
    with pytest.raises(ValueError):
        double_slit(50, 1, 2.0, 1.0, 1e6, 10)
