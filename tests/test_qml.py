import numpy as np
import pytest

from backend.machine_learning import datasets as ds
from backend.machine_learning.feature_maps import encode
from backend.machine_learning.kernels import QuantumKernelSVM
from backend.machine_learning.vqc import VQC
from backend.quantum.circuit import Operation, final_state, validate


def test_batched_encoding_matches_circuit_engine():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, np.pi, (5, 3))
    for kind in ("angle", "zz"):
        states = encode(X, kind, reps=2).reshape(5, -1)
        from backend.machine_learning.feature_maps import operations
        for i in range(5):
            ops = operations(kind, 3, 2)
            # fill in data-dependent parameters in order
            k = 0
            filled = []
            for o in ops:
                o = dict(o)
                if o["gate"] == "RY":
                    o["params"] = [X[i, o["targets"][0]]]
                elif o["gate"] == "P":
                    lbl = o["label"]
                    if lbl.startswith("2x"):
                        o["params"] = [2 * X[i, int(lbl[2:])]]
                    else:
                        a, b = int(lbl[1]), int(lbl[2])
                        o["params"] = [2 * (np.pi - X[i, a]) * (np.pi - X[i, b])]
                o.pop("label", None)
                filled.append(Operation.from_dict(o))
                k += 1
            ref = final_state(validate(filled, 3), 3)
            assert abs(np.vdot(ref, states[i])) == pytest.approx(1.0, abs=1e-10)


def test_parameter_shift_matches_finite_difference():
    rng = np.random.default_rng(1)
    X = rng.uniform(0, np.pi, (8, 2))
    y = rng.integers(0, 2, 8).astype(float)
    m = VQC(2, layers=2, seed=3)
    enc = encode(X, "angle")
    _, grad = m._loss_grad(enc, y)

    def loss(theta):
        z = m._expval(enc, theta)
        p = np.clip((1 - z) / 2, 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    h = 1e-6
    for idx in np.ndindex(m.theta.shape):
        tp, tm = m.theta.copy(), m.theta.copy()
        tp[idx] += h
        tm[idx] -= h
        assert grad[idx] == pytest.approx((loss(tp) - loss(tm)) / (2 * h), abs=1e-6)


def test_vqc_learns_linearly_separable():
    X, y, f, c = ds.builtin_dataset("blobs", 120, 0)
    d = ds.prepare(X, y, f, c, 2, 0.3, 0)
    m = VQC(2, layers=2, seed=0)
    h = m.fit(d.X_train, d.y_train, epochs=15, lr=0.1)
    assert h["loss"][-1] < h["loss"][0]
    assert np.mean(m.predict(d.X_test) == d.y_test) > 0.8


def test_quantum_kernel_properties():
    rng = np.random.default_rng(2)
    X = rng.uniform(0, np.pi, (10, 2))
    y = np.array([0, 1] * 5)
    k = QuantumKernelSVM("zz", 2)
    k.fit(X, y)
    K = k.K_train
    assert np.allclose(np.diag(K), 1)
    assert np.allclose(K, K.T)
    assert np.min(np.linalg.eigvalsh(K)) > -1e-10  # PSD
    assert k.circuit_evaluations == 45


def test_preprocessing_no_leakage_and_ranges():
    X, y, f, c = ds.builtin_dataset("breast_cancer", 200, 0)
    d = ds.prepare(X, y, f, c, 4, 0.3, 0)
    assert d.X_train.shape[1] == 4
    assert d.X_train.min() >= 0 and d.X_train.max() <= np.pi + 1e-12
    assert d.X_test.min() >= 0 and d.X_test.max() <= np.pi
    assert d.info["pca_explained_variance"] is not None


def test_csv_validation():
    with pytest.raises(ValueError):
        ds.read_csv_bytes(b"onlyonecolumn\n1\n2\n")
    df = ds.read_csv_bytes(b"a,b,label\n1,2,x\n3,4,y\n5,6,z\n")
    with pytest.raises(ValueError, match="exactly 2 classes"):
        ds.frame_to_xy(df, "label")
