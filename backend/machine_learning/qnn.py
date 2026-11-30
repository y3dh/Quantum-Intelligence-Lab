"""Hybrid Quantum Neural Network (PennyLane + PyTorch).

Architecture (data re-uploading, Pérez-Salinas et al., Quantum 4, 226 (2020)):

    for l in 1..L:
        AngleEmbedding(x, rotation=Y)                 # re-upload the features
        StronglyEntanglingLayers(W_l)                 # Rot gates + CNOT ladder
    outputs  <Z_i>  for every qubit i  ->  Linear(n, 1)  ->  sigmoid

The quantum layer is a ``qml.qnn.TorchLayer`` on the ``default.qubit``
simulator with backpropagation, so the whole hybrid model is trained end-to-end
with ``torch.optim.Adam`` and ``BCEWithLogitsLoss``.

Circuit-evaluation accounting: one forward simulation per sample per pass.
``hardware_equivalent_evaluations`` estimates what parameter-shift training on
a real device would require: (1 + 2P) evaluations per sample per step.
"""
from __future__ import annotations

import time

import numpy as np

try:  # pragma: no cover
    import pennylane as qml
    import torch

    AVAILABLE = True
except Exception:  # pragma: no cover
    AVAILABLE = False

from .metrics import classification_metrics


class HybridQNN:
    def __init__(self, n_qubits: int, layers: int = 2, seed: int = 0):
        if not AVAILABLE:
            raise RuntimeError("PennyLane and PyTorch are required for the QNN model")
        if not 1 <= n_qubits <= 8:
            raise ValueError("QNN supports 1–8 qubits")
        self.n, self.L = n_qubits, layers
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        dev = qml.device("default.qubit", wires=n_qubits)
        n = n_qubits

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(inputs, weights):
            for l in range(layers):
                qml.AngleEmbedding(inputs, wires=range(n), rotation="Y")
                qml.StronglyEntanglingLayers(weights[l : l + 1], wires=range(n))
            return [qml.expval(qml.PauliZ(i)) for i in range(n)]

        shape = {"weights": (layers, n, 3)}
        self.qlayer = qml.qnn.TorchLayer(circuit, shape)
        self.head = torch.nn.Linear(n, 1)
        self.model = torch.nn.Sequential(self.qlayer, self.head)
        self.circuit_evaluations = 0
        self.qnode = circuit

    @property
    def n_quantum_params(self) -> int:
        return self.L * self.n * 3

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def _logits(self, X: np.ndarray):
        self.circuit_evaluations += X.shape[0]
        return self.model(torch.tensor(X, dtype=torch.float64).float()).squeeze(-1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return torch.sigmoid(self._logits(X)).numpy().astype(float)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(int)

    def fit(self, X, y, X_val=None, y_val=None, epochs: int = 30, lr: float = 0.05, batch_size: int = 32, callback=None) -> dict:
        opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        lossf = torch.nn.BCEWithLogitsLoss()
        yt = torch.tensor(y, dtype=torch.float32)
        history = {"epoch": [], "loss": [], "train_accuracy": [], "val_accuracy": [], "val_loss": []}
        self.hardware_equivalent_evaluations = 0
        t0 = time.perf_counter()
        for epoch in range(1, epochs + 1):
            order = self.rng.permutation(len(y))
            total = 0.0
            for s in range(0, len(y), batch_size):
                b = order[s:s + batch_size]
                opt.zero_grad()
                loss = lossf(self._logits(X[b]), yt[b])
                loss.backward()
                opt.step()
                total += loss.item() * len(b)
                self.hardware_equivalent_evaluations += len(b) * (1 + 2 * self.n_quantum_params)
            history["epoch"].append(epoch)
            history["loss"].append(total / len(y))
            history["train_accuracy"].append(float(np.mean(self.predict(X) == y)))
            if X_val is not None:
                pv = np.clip(self.predict_proba(X_val), 1e-7, 1 - 1e-7)
                history["val_loss"].append(float(-np.mean(y_val * np.log(pv) + (1 - y_val) * np.log(1 - pv))))
                history["val_accuracy"].append(float(np.mean((pv >= 0.5) == y_val)))
            if callback:
                callback(epoch, history)
        history["train_time_s"] = time.perf_counter() - t0
        return history

    def circuit_depth(self) -> int:
        x = np.zeros(self.n)
        w = self.qlayer.weights.detach().numpy()
        specs = qml.specs(self.qnode)(torch.tensor(x), torch.tensor(w))
        res = specs.get("resources") if isinstance(specs, dict) else getattr(specs, "resources", None)
        return int(getattr(res, "depth", 0) or 0)


def evaluate(model, X, y) -> dict:
    p = model.predict_proba(X)
    return classification_metrics(y, (p >= 0.5).astype(int), p)
