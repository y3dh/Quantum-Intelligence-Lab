import numpy as np
import pytest

from backend.quantum import bell
from backend.quantum import density as dm


@pytest.mark.parametrize("name", list(bell.BELL_STATES))
def test_bell_states_maximally_entangled(name):
    rho = dm.density_matrix(bell.bell_state(name))
    a = bell.analyze_two_qubit(rho)
    assert a["entropy_a"] == pytest.approx(1.0)
    assert a["concurrence"] == pytest.approx(1.0, abs=1e-7)
    assert a["purity"] == pytest.approx(1.0)
    assert a["purity_a"] == pytest.approx(0.5)


@pytest.mark.parametrize("name", list(bell.BELL_STATES))
def test_bell_circuits_prepare_states(name):
    from backend.quantum.circuit import Operation, final_state, validate
    ops = validate([Operation.from_dict(o) for o in bell.BELL_CIRCUITS[name]], 2)
    assert abs(np.vdot(bell.bell_state(name), final_state(ops, 2))) == pytest.approx(1.0)


def test_tsirelson_bound():
    rho = bell.werner_state("phi_plus", 1.0)
    assert bell.chsh_value(rho, *bell.OPTIMAL_ANGLES.values())["S"] == pytest.approx(2 * np.sqrt(2))


@pytest.mark.parametrize("p", [0.0, 0.2, 1 / 3, 0.5, 0.8, 1.0])
def test_werner_analytics(p):
    rho = bell.werner_state("phi_plus", p)
    assert dm.is_valid_density_matrix(rho)
    assert dm.concurrence(rho) == pytest.approx(max(0, (3 * p - 1) / 2), abs=1e-7)
    assert bell.chsh_value(rho, *bell.OPTIMAL_ANGLES.values())["S"] == pytest.approx(2 * np.sqrt(2) * p)


def test_product_state_unentangled():
    psi = np.kron([1, 0], [np.cos(0.3), np.sin(0.3)]).astype(complex)
    rho = dm.density_matrix(psi)
    assert dm.concurrence(rho) == pytest.approx(0, abs=1e-7)
    assert dm.von_neumann_entropy(dm.partial_trace(rho, [0], 2)) == pytest.approx(0, abs=1e-9)


def test_partial_trace_consistency():
    rng = np.random.default_rng(0)
    psi = rng.normal(size=8) + 1j * rng.normal(size=8)
    psi /= np.linalg.norm(psi)
    rho = dm.density_matrix(psi)
    for keep in ([0], [1], [2], [0, 2]):
        assert np.allclose(dm.partial_trace(rho, keep, 3), dm.reduced_from_state(psi, keep))


def test_lhv_respects_classical_bound():
    rng = np.random.default_rng(1)
    for _ in range(10):
        ang = rng.uniform(0, 2 * np.pi, 4)
        assert abs(bell.lhv_chsh(*ang, 20000, rng)["S"]) <= 2 + 0.05


def test_sampled_chsh_close_to_theory():
    rho = bell.werner_state("phi_plus", 1.0)
    rng = np.random.default_rng(5)
    s = bell.sample_chsh(rho, *bell.OPTIMAL_ANGLES.values(), 20000, rng)
    assert abs(s["S"] - 2 * np.sqrt(2)) < 5 * s["S_std_error"]
