"""Quantum kernel (fidelity kernel) classifier.

    k(x, x') = |<φ(x)|φ(x')>|²

On hardware each entry is estimated with a compute–uncompute circuit
U_φ(x')† U_φ(x) |0>, measuring the probability of the all-zeros outcome. Here
the states are simulated exactly, so the Gram matrix is |Φ_a Φ_b†|². With
``shots`` set, each entry is replaced by a binomial estimate to emulate
finite sampling. The kernel is used by a standard SVM (scikit-learn SVC with a
precomputed kernel).

Reported "circuit evaluations" = number of kernel entries a hardware run would
need: N(N-1)/2 for the symmetric training Gram matrix (diagonal is exactly 1)
plus N_test·N_train for prediction.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.svm import SVC

from ..quantum import batched as qb
from .feature_maps import encode


class QuantumKernelSVM:
    def __init__(self, feature_map: str = "zz", reps: int = 2, C: float = 1.0, shots: int | None = None, seed: int = 0):
        if C <= 0:
            raise ValueError("C must be positive")
        self.fmap, self.reps, self.C, self.shots = feature_map, reps, C, shots
        self.rng = np.random.default_rng(seed)
        self.circuit_evaluations = 0

    def _states(self, X: np.ndarray) -> np.ndarray:
        return qb.flatten(encode(X, self.fmap, self.reps))

    def _gram(self, A: np.ndarray, B: np.ndarray, symmetric: bool) -> np.ndarray:
        K = np.abs(A.conj() @ B.T) ** 2
        if symmetric:
            n = A.shape[0]
            self.circuit_evaluations += n * (n - 1) // 2
        else:
            self.circuit_evaluations += A.shape[0] * B.shape[0]
        if self.shots:
            K = self.rng.binomial(self.shots, np.clip(K, 0, 1)) / self.shots
            if symmetric:
                K = np.triu(K, 1)
                K = K + K.T + np.eye(K.shape[0])
        return K

    def fit(self, X: np.ndarray, y: np.ndarray) -> dict:
        t0 = time.perf_counter()
        self.X_train = X
        self.states_train = self._states(X)
        self.K_train = self._gram(self.states_train, self.states_train, symmetric=True)
        self.svm = SVC(kernel="precomputed", C=self.C)
        self.svm.fit(self.K_train, y)
        return {"train_time_s": time.perf_counter() - t0}

    def kernel(self, X: np.ndarray) -> np.ndarray:
        return self._gram(self._states(X), self.states_train, symmetric=False)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return self.svm.decision_function(self.kernel(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Monotone squashing of the SVM margin (not a calibrated probability)."""
        return 1 / (1 + np.exp(-2 * self.decision_function(X)))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.decision_function(X) >= 0).astype(int)

    @staticmethod
    def kernel_target_alignment(K: np.ndarray, y: np.ndarray) -> float:
        """A(K, yyᵀ) = <K, yyᵀ>_F / (‖K‖_F ‖yyᵀ‖_F) with labels mapped to ±1."""
        s = 2 * y - 1
        Y = np.outer(s, s)
        return float(np.sum(K * Y) / (np.linalg.norm(K) * np.linalg.norm(Y)))
