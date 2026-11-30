"""Orchestrates a single quantum-ML training run (VQC, hybrid QNN or quantum kernel SVM)."""
from __future__ import annotations

import time

import numpy as np

from ..machine_learning import datasets as ds
from ..machine_learning.kernels import QuantumKernelSVM
from ..machine_learning.metrics import classification_metrics
from ..machine_learning.vqc import VQC
from ..quantum.circuit import Operation, circuit_depth, gate_counts

QML_MODELS = ("vqc", "qnn", "qkernel")


def _ops_stats(ops: list[dict], n: int) -> dict:
    o = [Operation.from_dict(x) for x in ops]
    o = [Operation(x.gate.upper(), x.targets, x.controls, x.params) for x in o]
    return {"depth": circuit_depth(o, n), "gate_counts": gate_counts(o)}


def _boundary(model, n_features: int, res: int = 35) -> dict | None:
    if n_features != 2:
        return None
    g = np.linspace(0, np.pi, res)
    xx, yy = np.meshgrid(g, g)
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    evals_before = getattr(model, "circuit_evaluations", 0)
    p = model.predict_proba(grid)
    if hasattr(model, "circuit_evaluations"):  # visualisation cost is not part of the experiment
        model.circuit_evaluations = evals_before
    return {"x": g.tolist(), "y": g.tolist(), "z": p.reshape(res, res).tolist()}


def build_model(kind: str, cfg: dict, n: int, seed: int):
    if kind == "vqc":
        return VQC(n, layers=cfg.get("layers", 2), feature_map=cfg.get("feature_map", "angle"),
                   fmap_reps=cfg.get("reps", 2), shots=cfg.get("shots") or None, seed=seed)
    if kind == "qkernel":
        return QuantumKernelSVM(feature_map=cfg.get("feature_map", "zz"), reps=cfg.get("reps", 2),
                                C=cfg.get("C", 1.0), shots=cfg.get("shots") or None, seed=seed)
    if kind == "qnn":
        from ..machine_learning.qnn import HybridQNN
        return HybridQNN(n, layers=cfg.get("layers", 2), seed=seed)
    raise ValueError(f"Unknown QML model '{kind}'. Options: {QML_MODELS}")


def run_qml(cfg: dict) -> dict:
    kind = cfg.get("model", "vqc")
    seed = int(cfg.get("seed", 42))
    n = int(cfg.get("n_qubits", 2))
    X, y, fnames, cnames, dname = ds.load_source(cfg.get("dataset", {"type": "builtin", "name": "moons"}), seed)
    data = ds.prepare(X, y, fnames, cnames, n, cfg.get("test_size", 0.3), seed, cfg.get("max_train", 200))
    model = build_model(kind, cfg, n, seed)

    t0 = time.perf_counter()
    history = None
    extra: dict = {}
    if kind in ("vqc", "qnn"):
        history = model.fit(data.X_train, data.y_train, data.X_test, data.y_test,
                            epochs=int(cfg.get("epochs", 30)), lr=float(cfg.get("lr", 0.1 if kind == "vqc" else 0.05)),
                            batch_size=int(cfg.get("batch_size", 32)))
    else:
        model.fit(data.X_train, data.y_train)
        extra["kernel_target_alignment"] = model.kernel_target_alignment(model.K_train, data.y_train)
        k = model.K_train
        order = np.argsort(data.y_train, kind="stable")
        sel = order[np.linspace(0, len(order) - 1, min(60, len(order))).astype(int)]
        extra["kernel_matrix"] = k[np.ix_(sel, sel)].tolist()
        extra["kernel_labels"] = data.y_train[sel].tolist()
    train_time = time.perf_counter() - t0
    train_evals = int(model.circuit_evaluations)

    t1 = time.perf_counter()
    p_test = model.predict_proba(data.X_test)
    infer_time = time.perf_counter() - t1
    p_train = model.predict_proba(data.X_train)
    test_metrics = classification_metrics(data.y_test, (p_test >= 0.5).astype(int), p_test)
    train_metrics = classification_metrics(data.y_train, (p_train >= 0.5).astype(int), p_train)

    if kind == "vqc":
        ops = model.operations()
        circuit = {"ops": ops, "n_qubits": n, **_ops_stats(ops, n)}
        n_params = model.n_params
    elif kind == "qkernel":
        from ..machine_learning.feature_maps import operations
        ops = operations(model.fmap, n, model.reps)
        circuit = {"ops": ops, "n_qubits": n, **_ops_stats(ops, n)}
        n_params = int(len(model.svm.support_) + 1)  # dual coefficients + bias
        extra["n_support_vectors"] = int(len(model.svm.support_))
    else:
        import pennylane as qml
        import torch
        drawing = qml.draw(model.qnode)(torch.tensor(data.X_train[0]), model.qlayer.weights.detach())
        try:
            depth = model.circuit_depth()
        except Exception:
            depth = None
        circuit = {"ops": None, "n_qubits": n, "depth": depth, "text_diagram": drawing}
        n_params = model.n_params
        extra["n_quantum_params"] = model.n_quantum_params
        extra["hardware_equivalent_evaluations"] = int(model.hardware_equivalent_evaluations)

    return {
        "model": kind,
        "dataset": {"name": dname, "feature_names": data.feature_names, "class_names": data.class_names, **data.info},
        "config": cfg,
        "history": history,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "train_time_s": train_time,
        "inference_time_s": infer_time,
        "inference_time_per_sample_ms": 1000 * infer_time / max(1, len(data.y_test)),
        "circuit_evaluations_train": train_evals,
        "circuit_evaluations_total": int(model.circuit_evaluations),
        "n_params": int(n_params),
        "n_qubits": n,
        "circuit": circuit,
        "decision_boundary": _boundary(model, data.X_train.shape[1]),
        "points": {
            "train": {"X": data.X_train.tolist(), "y": data.y_train.tolist()},
            "test": {"X": data.X_test.tolist(), "y": data.y_test.tolist()},
        } if data.X_train.shape[1] == 2 else None,
        "simulation_note": "Results are from exact classical simulation of the quantum circuits (no hardware noise).",
        **extra,
    }
