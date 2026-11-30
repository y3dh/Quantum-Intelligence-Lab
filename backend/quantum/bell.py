"""Bell states, Werner states and the CHSH inequality.

Measurement settings are directions in the X–Z plane of the Bloch sphere:

    A(a) = cos(a) Z + sin(a) X        (eigenvalues ±1)

Correlator for a two-qubit state ρ:   E(a, b) = Tr[ρ (A(a) ⊗ B(b))]
CHSH combination:                     S = E(a,b) - E(a,b') + E(a',b) + E(a',b')

Any local-hidden-variable (LHV) theory obeys |S| ≤ 2; quantum mechanics allows
|S| ≤ 2√2 (Tsirelson bound), reached by |Φ+> with a=0, a'=π/2, b=π/4, b'=3π/4
(for |Φ+>, E(a, b) = cos(a - b)).

For the Werner state ρ_p = p |Φ+><Φ+| + (1-p) I/4:
    * S_max = 2√2 p                  (violation iff p > 1/√2)
    * concurrence C = max(0, (3p-1)/2)  (entangled iff p > 1/3)
"""
from __future__ import annotations

import numpy as np

from . import density as dm
from .gates import X, Z

INV_SQRT2 = 1 / np.sqrt(2)

BELL_STATES = {
    "phi_plus": np.array([1, 0, 0, 1], dtype=complex) * INV_SQRT2,
    "phi_minus": np.array([1, 0, 0, -1], dtype=complex) * INV_SQRT2,
    "psi_plus": np.array([0, 1, 1, 0], dtype=complex) * INV_SQRT2,
    "psi_minus": np.array([0, 1, -1, 0], dtype=complex) * INV_SQRT2,
}
BELL_LABELS = {
    "phi_plus": "|Φ⁺⟩ = (|00⟩ + |11⟩)/√2",
    "phi_minus": "|Φ⁻⟩ = (|00⟩ − |11⟩)/√2",
    "psi_plus": "|Ψ⁺⟩ = (|01⟩ + |10⟩)/√2",
    "psi_minus": "|Ψ⁻⟩ = (|01⟩ − |10⟩)/√2",
}
# Circuits preparing each Bell state from |00> (big-endian, q0 control).
BELL_CIRCUITS = {
    "phi_plus": [{"gate": "H", "targets": [0]}, {"gate": "CX", "controls": [0], "targets": [1]}],
    "phi_minus": [{"gate": "X", "targets": [0]}, {"gate": "H", "targets": [0]}, {"gate": "CX", "controls": [0], "targets": [1]}],
    "psi_plus": [{"gate": "H", "targets": [0]}, {"gate": "X", "targets": [1]}, {"gate": "CX", "controls": [0], "targets": [1]}],
    "psi_minus": [{"gate": "X", "targets": [0]}, {"gate": "H", "targets": [0]}, {"gate": "X", "targets": [1]}, {"gate": "CX", "controls": [0], "targets": [1]}],
}

OPTIMAL_ANGLES = {"a": 0.0, "a_prime": np.pi / 2, "b": np.pi / 4, "b_prime": 3 * np.pi / 4}


def bell_state(name: str) -> np.ndarray:
    if name not in BELL_STATES:
        raise ValueError(f"Unknown Bell state '{name}'. Options: {list(BELL_STATES)}")
    return BELL_STATES[name].copy()


def werner_state(name: str, visibility: float) -> np.ndarray:
    """ρ = p|B><B| + (1-p) I/4 with p = visibility ∈ [0, 1]."""
    if not 0.0 <= visibility <= 1.0:
        raise ValueError("visibility must be in [0, 1]")
    psi = bell_state(name)
    return visibility * dm.density_matrix(psi) + (1 - visibility) * np.eye(4) / 4


def observable(angle: float) -> np.ndarray:
    return np.cos(angle) * Z + np.sin(angle) * X


def correlator(rho: np.ndarray, a: float, b: float) -> float:
    return float(np.real(np.trace(rho @ np.kron(observable(a), observable(b)))))


def outcome_probabilities(rho: np.ndarray, a: float, b: float) -> dict[str, float]:
    """Joint probabilities P(α, β) for α, β ∈ {+1, -1}."""
    out = {}
    for sa, la in ((1, "+"), (-1, "-")):
        pa = (np.eye(2) + sa * observable(a)) / 2
        for sb, lb in ((1, "+"), (-1, "-")):
            pb = (np.eye(2) + sb * observable(b)) / 2
            out[la + lb] = float(np.real(np.trace(rho @ np.kron(pa, pb))))
    return out


def chsh_value(rho: np.ndarray, a: float, ap: float, b: float, bp: float) -> dict:
    e = {
        "ab": correlator(rho, a, b),
        "ab_prime": correlator(rho, a, bp),
        "a_prime_b": correlator(rho, ap, b),
        "a_prime_b_prime": correlator(rho, ap, bp),
    }
    s = e["ab"] - e["ab_prime"] + e["a_prime_b"] + e["a_prime_b_prime"]
    return {"correlators": e, "S": float(s)}


def sample_chsh(
    rho: np.ndarray, a: float, ap: float, b: float, bp: float, shots_per_setting: int, rng: np.random.Generator
) -> dict:
    """Monte-Carlo CHSH experiment: sample ±1 outcome pairs for each setting.

    Returns the estimated correlators, S and its standard error
    (σ_E² = (1 - E²)/N per setting; σ_S = sqrt(Σ σ_E²)).
    """
    if shots_per_setting < 1:
        raise ValueError("shots_per_setting must be ≥ 1")
    settings = {"ab": (a, b), "ab_prime": (a, bp), "a_prime_b": (ap, b), "a_prime_b_prime": (ap, bp)}
    est, var, counts = {}, 0.0, {}
    for key, (x, y) in settings.items():
        probs = outcome_probabilities(rho, x, y)
        labels = list(probs)
        p = np.clip(np.array([probs[k] for k in labels]), 0, None)
        draws = rng.multinomial(shots_per_setting, p / p.sum())
        c = dict(zip(labels, draws.tolist()))
        counts[key] = c
        e_hat = (c["++"] + c["--"] - c["+-"] - c["-+"]) / shots_per_setting
        est[key] = float(e_hat)
        var += (1 - e_hat**2) / shots_per_setting
    s = est["ab"] - est["ab_prime"] + est["a_prime_b"] + est["a_prime_b_prime"]
    return {"correlators": est, "S": float(s), "S_std_error": float(np.sqrt(var)), "counts": counts}


def lhv_correlator(a: float, b: float, n_samples: int, rng: np.random.Generator) -> float:
    """A deterministic local hidden-variable model.

    Each pair shares a hidden angle λ ~ U[0, 2π). Outcomes are
    A = sign(cos(a - λ)), B = sign(cos(b - λ)). This reproduces the classical
    "sawtooth" correlation E = 1 - 2|a-b|/π (for |a-b| ≤ π) and can never
    exceed |S| = 2.
    """
    lam = rng.uniform(0, 2 * np.pi, n_samples)
    A = np.sign(np.cos(a - lam))
    B = np.sign(np.cos(b - lam))
    return float(np.mean(A * B))


def lhv_chsh(a: float, ap: float, b: float, bp: float, n_samples: int, rng: np.random.Generator) -> dict:
    e = {
        "ab": lhv_correlator(a, b, n_samples, rng),
        "ab_prime": lhv_correlator(a, bp, n_samples, rng),
        "a_prime_b": lhv_correlator(ap, b, n_samples, rng),
        "a_prime_b_prime": lhv_correlator(ap, bp, n_samples, rng),
    }
    return {"correlators": e, "S": float(e["ab"] - e["ab_prime"] + e["a_prime_b"] + e["a_prime_b_prime"])}


def correlation_curve(rho: np.ndarray, n_points: int = 73) -> dict:
    """E(0, θ) for θ ∈ [0, 2π] for the given state and for the analytic LHV model."""
    thetas = np.linspace(0, 2 * np.pi, n_points)
    quantum = [correlator(rho, 0.0, t) for t in thetas]
    # Analytic sawtooth for the LHV model above (wrapped angle difference).
    d = np.abs((thetas + np.pi) % (2 * np.pi) - np.pi)
    classical = 1 - 2 * d / np.pi
    return {"theta": thetas.tolist(), "quantum": quantum, "lhv": classical.tolist()}


def analyze_two_qubit(rho: np.ndarray) -> dict:
    rho_a = dm.partial_trace(rho, [0], 2)
    rho_b = dm.partial_trace(rho, [1], 2)
    return {
        "density_matrix": dm.complex_matrix_payload(rho),
        "reduced_a": dm.complex_matrix_payload(rho_a),
        "reduced_b": dm.complex_matrix_payload(rho_b),
        "entropy_a": dm.von_neumann_entropy(rho_a),
        "entropy_b": dm.von_neumann_entropy(rho_b),
        "entropy_total": dm.von_neumann_entropy(rho),
        "purity": dm.purity(rho),
        "purity_a": dm.purity(rho_a),
        "concurrence": dm.concurrence(rho),
        "bloch_a": dm.bloch_vector(rho_a),
        "bloch_b": dm.bloch_vector(rho_b),
        "valid": dm.is_valid_density_matrix(rho),
    }
