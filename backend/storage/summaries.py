"""Turn a raw module result into (metrics, compact_results) for storage.

Metrics are flat ``{name: number|string}`` dicts used for tables, comparison and
CSV export. Compact results keep only what the PDF report needs to redraw the
main figure (large arrays are down-sampled), so the database stays small.
"""
from __future__ import annotations

import numpy as np


def _ds(arr, n: int = 300) -> list:
    a = np.asarray(arr, dtype=float)
    if a.size <= n:
        return a.tolist()
    idx = np.linspace(0, a.size - 1, n).astype(int)
    return a[idx].tolist()


def summarize(module: str, r: dict) -> tuple[dict, dict]:
    fn = _SUMMARIZERS.get(module)
    if fn is None:
        raise ValueError(f"No summarizer for module '{module}'")
    try:
        return fn(r)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError(f"Result payload does not match module '{module}': missing {exc}") from exc


def _circuit(r: dict):
    probs = r["probabilities"]
    top = int(np.argmax(probs))
    n = r["n_qubits"]
    m = {
        "n_qubits": n, "depth": r["depth"], "n_gates": sum(r["gate_counts"].values()),
        "shots": r["shots"], "most_likely_state": format(top, f"0{n}b"), "max_probability": float(probs[top]),
        "mean_qubit_entropy": float(np.mean([q["entropy"] for q in r["qubits"]])),
    }
    compact = {"ops": r["ops"], "probabilities": probs if len(probs) <= 256 else None, "counts": r["counts"],
               "qubits": r["qubits"], "n_qubits": n}
    return m, compact


def _mechanics(r: dict):
    states = r["states"]
    m = {"potential": r["kind"], "n_states": len(states), "ground_energy_eV": states[0]["energy"],
         "grid_points": r["grid"]["n_points"], "mass_me": r["mass_me"]}
    if len(states) > 1:
        m["E1_minus_E0_eV"] = states[1]["energy"] - states[0]["energy"]
    errs = [s["relative_error"] for s in states if s.get("relative_error") is not None]
    if errs:
        m["max_relative_error_vs_analytic"] = float(max(errs))
    m["ground_uncertainty_ratio"] = states[0]["uncertainty_ratio"]
    compact = {"x": _ds(r["x"]), "potential": _ds(r["potential"]),
               "energies": [s["energy"] for s in states],
               "densities": [_ds(s["probability_density"]) for s in states[:6]]}
    return m, compact


def _tunneling(r: dict):
    if "frames" in r:  # wave packet
        m = {"mode": "wavepacket", "final_transmission": r["final_transmission"],
             "final_reflection": r["final_reflection"],
             "stationary_prediction": r["expected_transmission_stationary"],
             "max_norm_deviation": r["max_norm_deviation"], "de_broglie_nm": r["de_broglie_wavelength_nm"]}
        compact = {"times_fs": r["times_fs"], "transmitted": r["transmitted"], "reflected": r["reflected"]}
    else:
        T = np.asarray(r["transmission"])
        m = {"mode": "spectrum", "mean_transmission": float(T.mean()), "max_transmission": float(T.max()),
             "e_max_eV": float(r["energies"][-1])}
        if "max_abs_difference" in r:
            m["analytic_vs_transfer_matrix_max_diff"] = r["max_abs_difference"]
        compact = {"energies": _ds(r["energies"]), "transmission": _ds(r["transmission"])}
    return m, compact


def _wave(r: dict):
    m = {"wavelength_nm": r["wavelength_nm"], "fringe_spacing_nm": r["fringe_spacing_nm"],
         "visibility": r["visibility"], "n_particles": r["n_particles"]}
    return m, {"y": _ds(r["y"]), "intensity": _ds(r["intensity"]), "histogram": r["histogram"]}


def _entanglement(r: dict):
    m = {"state": r.get("state"), "visibility": r.get("visibility"), "concurrence": r["concurrence"],
         "entropy_A_bits": r["entropy_a"], "purity": r["purity"], "chsh_S_optimal": r.get("chsh_optimal", {}).get("S")}
    return m, {"density_matrix": r["density_matrix"]}


def _chsh(r: dict):
    m = {"S_theory": r["theory"]["S"], "S_measured": r["sampled"]["S"], "S_std_error": r["sampled"]["S_std_error"],
         "S_lhv_model": r["lhv"]["S"], "violates_classical_bound": r["violation"], "shots_per_setting": r["shots_per_setting"]}
    return m, {"theory": r["theory"], "sampled": {k: v for k, v in r["sampled"].items() if k != "counts"}, "lhv": r["lhv"]}


def _qml(r: dict):
    t = r["test_metrics"]
    m = {"model": r["model"], "dataset": r["dataset"]["name"], "n_qubits": r["n_qubits"],
         "test_accuracy": t["accuracy"], "test_f1": t["f1"], "test_roc_auc": t.get("roc_auc"),
         "train_accuracy": r["train_metrics"]["accuracy"], "train_time_s": r["train_time_s"],
         "n_params": r["n_params"], "circuit_depth": r["circuit"].get("depth"),
         "circuit_evaluations": r["circuit_evaluations_train"]}
    return m, {"history": r["history"], "confusion_matrix": t["confusion_matrix"]}


def _benchmark(r: dict):
    best = r["interpretation"]["best_model"]
    m = {"dataset": r["dataset"]["name"], "repeats": r["repeats"], "best_model": best,
         "n_models": len(r["summary"])}
    for row in r["summary"]:
        m[f"{row['model']}_test_acc"] = row["test_accuracy"]["mean"]
    compact = {"summary": r["summary"], "interpretation": r["interpretation"]}
    return m, compact


_SUMMARIZERS = {
    "simulator": _circuit, "circuit": _circuit, "mechanics": _mechanics, "tunneling": _tunneling,
    "wave_particle": _wave, "entanglement": _entanglement, "chsh": _chsh, "qml": _qml, "benchmark": _benchmark,
}
