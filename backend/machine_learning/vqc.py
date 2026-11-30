"""Variational Quantum Classifier (VQC) with exact parameter-shift gradients.

Model
-----
    |ψ(x; θ)> = W(θ) U_φ(x) |0>^{⊗n}
    W(θ) = Π_{l=1..L} [ ENT · ⊗_i RZ(θ_{l,i,1}) RY(θ_{l,i,0}) ]   (hardware-efficient ansatz)
    ENT  = CX ring (i → i+1, and n-1 → 0 when n > 2)
    f(x; θ) = <Z_0>,     p(y=1 | x) = (1 - f) / 2

Loss: binary cross-entropy  L = -1/B Σ [y log p + (1-y) log(1-p)].

Gradient: every trainable gate is exp(-iθG/2) with G a Pauli, so the
parameter-shift rule is exact:
    ∂f/∂θ_k = [f(θ + π/2 e_k) - f(θ - π/2 e_k)] / 2
Each gradient therefore costs 2·P·B circuit evaluations (P parameters), which is
what we count and report — the same cost a hardware run would incur (excluding
shot repetitions).

Optional finite-shot mode replaces <Z_0> with a binomial estimate from
``shots`` measurements, emulating sampling noise.
"""
from __future__ import annotations

import time

import numpy as np

from ..quantum import batched as qb
from .feature_maps import encode, operations as fmap_ops
from .metrics import classification_metrics

EPS = 1e-7


class VQC:
    def __init__(self, n_qubits: int, layers: int = 2, feature_map: str = "angle", fmap_reps: int = 2,
                 shots: int | None = None, seed: int = 0):
        if not 1 <= n_qubits <= 10:
            raise ValueError("VQC supports 1–10 qubits")
        if not 1 <= layers <= 10:
            raise ValueError("layers must be in [1, 10]")
        self.n, self.L, self.fmap, self.reps, self.shots = n_qubits, layers, feature_map, fmap_reps, shots
        self.rng = np.random.default_rng(seed)
        self.theta = self.rng.uniform(-np.pi, np.pi, size=(layers, n_qubits, 2)) * 0.5
        self.circuit_evaluations = 0

    @property
    def n_params(self) -> int:
        return int(self.theta.size)

    # ------------------------------------------------------------------ forward
    def _ansatz(self, psi: np.ndarray, theta: np.ndarray) -> np.ndarray:
        n = self.n
        for l in range(self.L):
            for i in range(n):
                psi = qb.apply_1q(psi, qb.ry_batch(np.array([theta[l, i, 0]]))[0], i)
                psi = qb.apply_1q(psi, qb.rz_batch(np.array([theta[l, i, 1]]))[0], i)
            if n > 1:
                for i in range(n - 1):
                    psi = qb.apply_cx(psi, i, i + 1)
                if n > 2:
                    psi = qb.apply_cx(psi, n - 1, 0)
        return psi

    def _expval(self, encoded: np.ndarray, theta: np.ndarray) -> np.ndarray:
        self.circuit_evaluations += encoded.shape[0]
        z = qb.expval_z(self._ansatz(encoded, theta), 0)
        if self.shots:
            p0 = np.clip((1 + z) / 2, 0, 1)
            z = 2 * self.rng.binomial(self.shots, p0) / self.shots - 1
        return z

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = self._expval(encode(X, self.fmap, self.reps), self.theta)
        return np.clip((1 - z) / 2, 0, 1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(int)

    # ----------------------------------------------------------------- training
    def _loss_grad(self, enc: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
        z = self._expval(enc, self.theta)
        p = np.clip((1 - z) / 2, EPS, 1 - EPS)
        loss = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
        dL_dp = (p - y) / (p * (1 - p)) / y.size     # ∂L/∂p_i
        dL_dz = -0.5 * dL_dp                         # p = (1 - z)/2
        grad = np.zeros_like(self.theta)
        for idx in np.ndindex(self.theta.shape):
            tp, tm = self.theta.copy(), self.theta.copy()
            tp[idx] += np.pi / 2
            tm[idx] -= np.pi / 2
            dz = 0.5 * (self._expval(enc, tp) - self._expval(enc, tm))
            grad[idx] = float(np.sum(dL_dz * dz))
        return loss, grad

    def fit(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray | None = None, y_val: np.ndarray | None = None,
            epochs: int = 30, lr: float = 0.1, batch_size: int = 32, callback=None) -> dict:
        if not 1 <= epochs <= 500:
            raise ValueError("epochs must be in [1, 500]")
        if not 0 < lr <= 2:
            raise ValueError("learning rate must be in (0, 2]")
        y = y.astype(float)
        enc_all = encode(X, self.fmap, self.reps)
        m, v = np.zeros_like(self.theta), np.zeros_like(self.theta)
        b1, b2, step = 0.9, 0.999, 0
        history = {"epoch": [], "loss": [], "train_accuracy": [], "val_accuracy": [], "val_loss": []}
        t0 = time.perf_counter()
        for epoch in range(1, epochs + 1):
            order = self.rng.permutation(len(y))
            losses = []
            for s in range(0, len(y), batch_size):
                b = order[s:s + batch_size]
                loss, g = self._loss_grad(enc_all[b], y[b])
                losses.append(loss * len(b))
                step += 1
                m = b1 * m + (1 - b1) * g
                v = b2 * v + (1 - b2) * g**2
                self.theta -= lr * (m / (1 - b1**step)) / (np.sqrt(v / (1 - b2**step)) + 1e-8)
            history["epoch"].append(epoch)
            history["loss"].append(float(np.sum(losses) / len(y)))
            history["train_accuracy"].append(float(np.mean(self.predict(X) == y)))
            if X_val is not None and y_val is not None:
                pv = np.clip(self.predict_proba(X_val), EPS, 1 - EPS)
                history["val_loss"].append(float(-np.mean(y_val * np.log(pv) + (1 - y_val) * np.log(1 - pv))))
                history["val_accuracy"].append(float(np.mean((pv >= 0.5) == y_val)))
            if callback:
                callback(epoch, history)
        history["train_time_s"] = time.perf_counter() - t0
        return history

    # ------------------------------------------------------------- description
    def operations(self) -> list[dict]:
        ops = fmap_ops(self.fmap, self.n, self.reps)
        for l in range(self.L):
            for i in range(self.n):
                ops.append({"gate": "RY", "targets": [i], "params": [float(self.theta[l, i, 0])]})
                ops.append({"gate": "RZ", "targets": [i], "params": [float(self.theta[l, i, 1])]})
            if self.n > 1:
                ops += [{"gate": "CX", "controls": [i], "targets": [i + 1]} for i in range(self.n - 1)]
                if self.n > 2:
                    ops.append({"gate": "CX", "controls": [self.n - 1], "targets": [0]})
        ops.append({"gate": "MEASURE", "targets": [0]})
        return ops


def evaluate(model, X: np.ndarray, y: np.ndarray) -> dict:
    proba = model.predict_proba(X)
    return classification_metrics(y, (proba >= 0.5).astype(int), proba)
