"""Quantum vs classical benchmarking on identical data splits.

For each repeat r = 0..R-1, a split is generated with seed ``seed + r`` and the
*same* processed arrays are given to every model. Metrics are aggregated as
mean ± sample standard deviation across repeats.

Resource metrics
----------------
* train / inference wall-clock time (``time.perf_counter``) on this machine;
* peak Python-heap memory during training (``tracemalloc``). NumPy buffers are
  tracked; allocations made by native libraries outside Python's allocator
  (notably PyTorch tensors) are **not**, so values for torch-based models are
  lower bounds;
* trainable parameters, qubits, circuit depth and circuit evaluations
  (quantum models only).

Library warm-up (PyTorch / PennyLane initialisation) is performed once before
any timed run so that one-off import costs are not attributed to a model.

Interpretation policy: the summary never claims a quantum advantage. It only
reports which models are best on *this* dataset and whether differences exceed
the run-to-run spread. All quantum models are classically simulated.
"""
from __future__ import annotations

import time
import tracemalloc

import numpy as np

from ..machine_learning import datasets as ds
from ..machine_learning.classical import SklearnModel, TorchMLP
from ..machine_learning.metrics import classification_metrics
from .qml_experiment import _ops_stats, build_model

ALL_MODELS = {
    "logistic": {"label": "Logistic regression", "family": "classical"},
    "svm_rbf": {"label": "SVM (RBF kernel)", "family": "classical"},
    "mlp": {"label": "Neural network (MLP, PyTorch)", "family": "classical"},
    "vqc": {"label": "Variational quantum classifier", "family": "quantum"},
    "qkernel": {"label": "Quantum kernel SVM", "family": "quantum"},
    "qnn": {"label": "Hybrid QNN (PennyLane)", "family": "quantum"},
}


def _train_one(kind: str, cfg: dict, data: ds.Prepared, seed: int) -> dict:
    n = data.X_train.shape[1]
    epochs = int(cfg.get("epochs", 30))
    res: dict = {"model": kind}
    tracemalloc.start()
    t0 = time.perf_counter()
    if kind == "mlp":
        m = TorchMLP(n, hidden=int(cfg.get("hidden", 16)), seed=seed)
        m.fit(data.X_train, data.y_train, epochs=max(epochs, 50), lr=0.01)
    elif kind in ("svm_rbf", "logistic"):
        m = SklearnModel(kind, seed=seed)
        m.fit(data.X_train, data.y_train)
    elif kind in ("vqc", "qnn"):
        m = build_model(kind, cfg, n, seed)
        m.fit(data.X_train, data.y_train, epochs=epochs, lr=0.1 if kind == "vqc" else 0.05)
    elif kind == "qkernel":
        m = build_model(kind, cfg, n, seed)
        m.fit(data.X_train, data.y_train)
    else:
        raise ValueError(f"Unknown model '{kind}'")
    res["train_time_s"] = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    res["peak_memory_mb"] = peak / 2**20
    train_evals = int(getattr(m, "circuit_evaluations", 0))

    t1 = time.perf_counter()
    p = m.predict_proba(data.X_test)
    res["inference_time_ms_per_sample"] = 1000 * (time.perf_counter() - t1) / len(data.y_test)
    test = classification_metrics(data.y_test, (p >= 0.5).astype(int), p)
    tr = m.predict(data.X_train)
    res["train_accuracy"] = float(np.mean(tr == data.y_train))
    res["test_accuracy"] = test["accuracy"]
    res["test_f1"] = test["f1"]
    res["test_roc_auc"] = test.get("roc_auc")
    res["confusion_matrix"] = test["confusion_matrix"]
    res["n_params"] = int(m.n_params) if hasattr(m, "n_params") else int(len(m.svm.support_) + 1)

    if ALL_MODELS[kind]["family"] == "quantum":
        res["n_qubits"] = n
        res["circuit_evaluations_train"] = train_evals
        res["circuit_evaluations_inference"] = int(m.circuit_evaluations) - train_evals
        if kind == "vqc":
            res["circuit_depth"] = _ops_stats(m.operations(), n)["depth"]
        elif kind == "qkernel":
            from ..machine_learning.feature_maps import operations
            # compute–uncompute circuit U†(x')U(x) has twice the feature-map depth
            res["circuit_depth"] = 2 * _ops_stats(operations(m.fmap, n, m.reps), n)["depth"]
        else:
            try:
                res["circuit_depth"] = m.circuit_depth()
            except Exception:
                res["circuit_depth"] = None
            res["hardware_equivalent_evaluations"] = int(m.hardware_equivalent_evaluations)
    return res


def _warm_up(models: list[str]) -> None:
    """Pay one-off library initialisation costs (PyTorch / PennyLane lazy imports,
    kernel JIT, allocator pools) *before* timing, so the first repeat is not
    penalised. Results of the warm-up are discarded."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0, np.pi, (8, 2))
    y = np.array([0, 1] * 4)
    if "mlp" in models:
        TorchMLP(2, seed=0).fit(X, y, epochs=2)
    if "qnn" in models:
        build_model("qnn", {"layers": 1}, 2, 0).fit(X, y, epochs=1)


def _agg(values: list) -> dict:
    v = np.array([x for x in values if x is not None], dtype=float)
    if v.size == 0:
        return {"mean": None, "std": None}
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if v.size > 1 else 0.0}


def run_benchmark(cfg: dict, progress=None) -> dict:
    models = cfg.get("models") or ["logistic", "svm_rbf", "mlp", "vqc", "qkernel"]
    for m in models:
        if m not in ALL_MODELS:
            raise ValueError(f"Unknown model '{m}'. Options: {list(ALL_MODELS)}")
    repeats = int(cfg.get("repeats", 3))
    if not 1 <= repeats <= 10:
        raise ValueError("repeats must be in [1, 10]")
    seed = int(cfg.get("seed", 42))
    n = int(cfg.get("n_qubits", 2))
    source = cfg.get("dataset", {"type": "builtin", "name": "moons"})

    _warm_up(models)
    runs: dict[str, list[dict]] = {m: [] for m in models}
    info = None
    for r in range(repeats):
        s = seed + r
        X, y, f, c, name = ds.load_source(source, s)
        data = ds.prepare(X, y, f, c, n, cfg.get("test_size", 0.3), s, cfg.get("max_train", 150))
        info = info or {"name": name, **data.info}
        for m in models:
            runs[m].append(_train_one(m, cfg, data, s))
            if progress:
                progress(r, m)

    keys = ["train_accuracy", "test_accuracy", "test_f1", "test_roc_auc", "train_time_s",
            "inference_time_ms_per_sample", "peak_memory_mb", "n_params", "circuit_depth",
            "circuit_evaluations_train", "circuit_evaluations_inference", "hardware_equivalent_evaluations"]
    summary = []
    for m in models:
        row = {"model": m, **ALL_MODELS[m]}
        for k in keys:
            vals = [run.get(k) for run in runs[m]]
            if any(v is not None for v in vals):
                row[k] = _agg(vals)
        row["n_qubits"] = n if ALL_MODELS[m]["family"] == "quantum" else None
        summary.append(row)

    return {
        "config": cfg,
        "dataset": info,
        "repeats": repeats,
        "summary": summary,
        "runs": runs,
        "interpretation": interpret(summary, repeats),
    }


def interpret(summary: list[dict], repeats: int) -> dict:
    ranked = sorted(summary, key=lambda r: r["test_accuracy"]["mean"], reverse=True)
    best = ranked[0]
    bm, bs = best["test_accuracy"]["mean"], best["test_accuracy"]["std"] or 0.0
    tied = [r["label"] for r in ranked[1:]
            if bm - r["test_accuracy"]["mean"] <= max(bs, r["test_accuracy"]["std"] or 0.0, 1e-9)]
    best_q = next((r for r in ranked if r["family"] == "quantum"), None)
    best_c = next((r for r in ranked if r["family"] == "classical"), None)
    lines = [
        f"Highest mean test accuracy: {best['label']} ({bm:.3f} ± {bs:.3f}, {repeats} repeat(s)).",
    ]
    if tied:
        lines.append("Within one standard deviation of the best (not distinguishable at this sample size): "
                     + ", ".join(tied) + ".")
    if best_q and best_c:
        d = best_q["test_accuracy"]["mean"] - best_c["test_accuracy"]["mean"]
        lines.append(f"Best quantum − best classical test accuracy: {d:+.3f}.")
        fastest = min(summary, key=lambda r: r["train_time_s"]["mean"])
        lines.append(f"Fastest training: {fastest['label']} ({fastest['train_time_s']['mean']:.3g} s).")
    if repeats < 3:
        lines.append("Fewer than 3 repeats: variance estimates are unreliable.")
    lines.append(
        "No quantum advantage is claimed. Quantum models were simulated exactly on classical hardware; "
        "accuracy differences on small, low-dimensional datasets do not imply computational advantage, and "
        "timings reflect simulation cost, not quantum-hardware execution."
    )
    return {"best_model": best["model"], "statements": lines}
