import numpy as np
import pytest

from backend.quantum import gates as g
from backend.quantum.circuit import Operation, circuit_depth, final_state, run_circuit, validate
from backend.quantum.statevector import apply_unitary, marginal_probabilities, zero_state


def dense_operator(n, u, targets, controls=()):
    """Reference: build the full 2^n operator by brute force over basis states."""
    d = 2**n
    k = len(targets)
    op = np.zeros((d, d), dtype=complex)
    for col in range(d):
        bits = [(col >> (n - 1 - q)) & 1 for q in range(n)]
        if all(bits[c] == 1 for c in controls):
            sub = sum(bits[t] << (k - 1 - i) for i, t in enumerate(targets))
            for out in range(2**k):
                nb = bits.copy()
                for i, t in enumerate(targets):
                    nb[t] = (out >> (k - 1 - i)) & 1
                row = sum(b << (n - 1 - q) for q, b in enumerate(nb))
                op[row, col] += u[out, sub]
        else:
            op[col, col] = 1
    return op


@pytest.mark.parametrize("seed", range(10))
def test_apply_unitary_matches_dense(seed):
    rng = np.random.default_rng(seed)
    n = 4
    psi = rng.normal(size=16) + 1j * rng.normal(size=16)
    psi /= np.linalg.norm(psi)
    qs = rng.permutation(n)
    cases = [(g.u3(*rng.uniform(0, 3, 3)), [int(qs[0])], []),
             (g.X, [int(qs[0])], [int(qs[1])]),
             (g.ry(0.4), [int(qs[2])], [int(qs[0]), int(qs[1])]),
             (g.SWAP, [int(qs[0]), int(qs[3])], [int(qs[1])])]
    for u, t, c in cases:
        ref = dense_operator(n, u, t, c) @ psi
        assert np.allclose(apply_unitary(psi, u, t, c), ref)


def test_bell_state_and_counts():
    r = run_circuit([{"gate": "H", "targets": [0]}, {"gate": "CX", "controls": [0], "targets": [1]}], 2, 4000, seed=1)
    assert np.allclose(r["probabilities"], [0.5, 0, 0, 0.5])
    assert set(r["counts"]) <= {"00", "11"}
    assert abs(r["counts"]["00"] / 4000 - 0.5) < 0.05  # ~6σ tolerance
    for q in r["qubits"]:
        assert q["entropy"] == pytest.approx(1.0, abs=1e-9)
        assert np.allclose(q["bloch"], 0, atol=1e-9)


def test_norm_preserved_random_circuit():
    rng = np.random.default_rng(3)
    names = ["H", "X", "RY", "RZ", "CX", "CZ", "T", "U", "SWAP", "CCX"]
    ops = []
    for _ in range(200):
        nm = names[rng.integers(len(names))]
        spec = g.GATES[nm]
        qs = rng.choice(5, spec.n_targets + spec.n_controls, replace=False).tolist()
        ops.append({"gate": nm, "controls": qs[: spec.n_controls], "targets": qs[spec.n_controls:],
                    "params": rng.uniform(0, 6, spec.n_params).tolist()})
    r = run_circuit(ops, 5, 0)
    assert r["norm_deviation"] < 1e-10


def test_ordering_big_endian():
    r = run_circuit([{"gate": "X", "targets": [0]}], 3, 0)
    assert r["probabilities"][0b100] == pytest.approx(1)
    assert marginal_probabilities(final_state(validate([Operation("X", [2])], 3), 3), [2, 0]).tolist() == [0, 0, 1, 0]


def test_mid_circuit_measurement_trajectories():
    ops = [{"gate": "H", "targets": [0]}, {"gate": "MEASURE", "targets": [0]},
           {"gate": "H", "targets": [0]}, {"gate": "MEASURE", "targets": [0]}]
    r = run_circuit(ops, 1, 2000, seed=0)
    assert r["sampling_method"] == "trajectories"
    # Without the first measurement H·H = I would give 0 deterministically;
    # with it, the second outcome is uniformly random.
    assert abs(r["counts"]["0"] / 2000 - 0.5) < 0.06


def test_depth_and_validation():
    ops = validate([Operation("H", [0]), Operation("H", [1]), Operation("CX", [1], [0]), Operation("X", [2])], 3)
    assert circuit_depth(ops, 3) == 2
    with pytest.raises(ValueError):
        run_circuit([{"gate": "CX", "targets": [0], "controls": [0]}], 2)
    with pytest.raises(ValueError):
        run_circuit([{"gate": "H", "targets": [5]}], 2)
    with pytest.raises(ValueError):
        zero_state(0)


def test_matches_qiskit():
    from backend.quantum.qiskit_bridge import QISKIT_AVAILABLE, verify
    if not QISKIT_AVAILABLE:
        pytest.skip("qiskit not installed")
    rng = np.random.default_rng(11)
    names = [n for n in g.GATES]
    ops = []
    for _ in range(60):
        nm = names[rng.integers(len(names))]
        spec = g.GATES[nm]
        qs = rng.choice(4, spec.n_targets + spec.n_controls, replace=False).tolist()
        ops.append({"gate": nm, "controls": qs[: spec.n_controls], "targets": qs[spec.n_controls:],
                    "params": rng.uniform(-3, 3, spec.n_params).tolist()})
    res = verify(ops, 4)
    assert res["agrees"], res
