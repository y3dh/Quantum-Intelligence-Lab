import numpy as np
import pytest

from backend.quantum import gates as g


@pytest.mark.parametrize("name", [n for n, s in g.GATES.items() if s.n_params == 0])
def test_fixed_gates_unitary(name):
    assert g.is_unitary(g.gate_matrix(name))


@pytest.mark.parametrize("name", [n for n, s in g.GATES.items() if s.n_params > 0])
@pytest.mark.parametrize("seed", range(5))
def test_parametric_gates_unitary(name, seed):
    rng = np.random.default_rng(seed)
    params = rng.uniform(-2 * np.pi, 2 * np.pi, g.GATES[name].n_params)
    assert g.is_unitary(g.gate_matrix(name, params))


def test_algebraic_identities():
    assert np.allclose(g.H @ g.Z @ g.H, g.X)
    assert np.allclose(g.S @ g.S, g.Z)
    assert np.allclose(g.T @ g.T, g.S)
    assert np.allclose(g.SX @ g.SX, g.X)
    assert np.allclose(g.X @ g.Y, 1j * g.Z)
    # RX(π) = -iX ; RZ(θ) equals P(θ) up to global phase e^{-iθ/2}
    assert np.allclose(g.rx(np.pi), -1j * g.X)
    th = 0.731
    assert np.allclose(g.rz(th), np.exp(-1j * th / 2) * g.phase(th))
    # U(θ, -π/2, π/2) = RX(θ)
    assert np.allclose(g.u3(th, -np.pi / 2, np.pi / 2), g.rx(th))


def test_rotation_matches_matrix_exponential():
    from scipy.linalg import expm
    th = 1.234
    for P, f in ((g.X, g.rx), (g.Y, g.ry), (g.Z, g.rz)):
        assert np.allclose(expm(-1j * th * P / 2), f(th))


def test_invalid_inputs():
    with pytest.raises(ValueError):
        g.gate_matrix("RX", [])
    with pytest.raises(ValueError):
        g.gate_matrix("NOPE")
    with pytest.raises(ValueError):
        g.gate_matrix("RY", [float("nan")])
    assert g.resolve_name("cnot") == "CX"
