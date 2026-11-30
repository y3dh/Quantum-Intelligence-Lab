"""Classical baselines: PyTorch MLP, RBF-kernel SVM and logistic regression."""
from __future__ import annotations

import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC


class TorchMLP:
    """Fully connected network: n → h → h → 1 with ReLU, trained with Adam + BCE."""

    def __init__(self, n_features: int, hidden: int = 16, seed: int = 0):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.model = torch.nn.Sequential(
            torch.nn.Linear(n_features, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
            torch.nn.Linear(hidden, 1),
        )

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def fit(self, X, y, X_val=None, y_val=None, epochs: int = 100, lr: float = 0.01, batch_size: int = 32) -> dict:
        opt = torch.optim.Adam(self.model.parameters(), lr=lr)
        lossf = torch.nn.BCEWithLogitsLoss()
        Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
        hist = {"epoch": [], "loss": [], "train_accuracy": [], "val_accuracy": []}
        t0 = time.perf_counter()
        for epoch in range(1, epochs + 1):
            order = self.rng.permutation(len(y))
            total = 0.0
            for s in range(0, len(y), batch_size):
                b = order[s:s + batch_size]
                opt.zero_grad()
                loss = lossf(self.model(Xt[b]).squeeze(-1), yt[b])
                loss.backward()
                opt.step()
                total += loss.item() * len(b)
            hist["epoch"].append(epoch)
            hist["loss"].append(total / len(y))
            hist["train_accuracy"].append(float(np.mean(self.predict(X) == y)))
            if X_val is not None:
                hist["val_accuracy"].append(float(np.mean(self.predict(X_val) == y_val)))
        hist["train_time_s"] = time.perf_counter() - t0
        return hist

    def predict_proba(self, X):
        with torch.no_grad():
            return torch.sigmoid(self.model(torch.tensor(X, dtype=torch.float32)).squeeze(-1)).numpy().astype(float)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)


class SklearnModel:
    def __init__(self, kind: str, seed: int = 0, C: float = 1.0):
        if kind == "svm_rbf":
            self.model = SVC(kernel="rbf", C=C, gamma="scale", random_state=seed)
        elif kind == "logistic":
            self.model = LogisticRegression(C=C, max_iter=2000, random_state=seed)
        else:
            raise ValueError(kind)
        self.kind = kind

    def fit(self, X, y) -> dict:
        t0 = time.perf_counter()
        self.model.fit(X, y)
        return {"train_time_s": time.perf_counter() - t0}

    def decision_function(self, X):
        return self.model.decision_function(X)

    def predict_proba(self, X):
        return 1 / (1 + np.exp(-self.decision_function(X)))

    def predict(self, X):
        return self.model.predict(X).astype(int)

    @property
    def n_params(self) -> int:
        if self.kind == "svm_rbf":  # support vectors × (features + dual coef) + bias
            sv = self.model.support_vectors_
            return int(sv.shape[0] * (sv.shape[1] + 1) + 1)
        return int(self.model.coef_.size + self.model.intercept_.size)
