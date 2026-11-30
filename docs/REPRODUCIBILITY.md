# Reproducibility

## Environment
Tested with Python 3.13, NumPy 2.5, SciPy 1.18, scikit-learn 1.9, Qiskit 2.6, PennyLane 0.45, PyTorch 2.15, FastAPI 0.165, Node 22 and Vite 5. `GET /api/info` reports the exact versions of a running instance, and the Overview page displays them.

```bash
pip install -r requirements.txt
```

```bash
cd frontend && npm ci
```

## Determinism
- Every stochastic operation takes an explicit seed: measurement sampling, CHSH sampling, double-slit detections, dataset generation, train/test splits, parameter initialisation and PyTorch initialisation. The seed is part of each stored experiment's `params`.
- Benchmark repeat r uses seed `seed + r` for every model.
- Saved experiments store the full request body, so `POST`ing those `params` back to the same endpoint reproduces the run. Wall-clock timings are the exception, since they depend on the machine.
- Bit-exact float equality across platforms or BLAS builds is not guaranteed. Differences are at round-off level (≲10⁻¹²).

## Validation checklist (all automated in `tests/`)
| Check | Tolerance |
|---|---|
| Every gate unitary, including random parameters | 1e-10 |
| Engine vs brute-force dense operator (random states, controls, SWAP) | allclose |
| Engine vs Qiskit Statevector (60 random gates, 4 qubits, all gate types) | 1e-9 |
| Norm preservation over 200 random gates | 1e-10 |
| Infinite well, harmonic oscillator and Airy energies vs analytic | < 1e-4 / 1e-3 relative |
| Oscillator ground state: Δx·Δp = ħ/2 and ⟨T⟩ = ⟨V⟩ | 2e-3 / 0.5% |
| Transfer matrix vs closed-form T(E), including E = V₀ | 1e-6 |
| Step potential T = 4kq/(k + q)² | 1e-6 |
| Double-barrier resonance reaches T > 0.99 | — |
| Crank–Nicolson norm drift; T + R = 1; agreement with stationary T̄ | 1e-8; 5e-3; 0.02 |
| Bell states: S(ρ_A) = 1, C = 1; Tsirelson 2√2; Werner C(p) and S(p) | 1e-7 |
| LHV model \|S\| ≤ 2 | statistical, 0.05 |
| Parameter-shift gradient vs central finite differences | 1e-6 |
| Batched feature-map encoder vs circuit engine | fidelity 1 ± 1e-10 |
| Quantum kernel symmetric, PSD, unit diagonal | 1e-10 |
| No preprocessing leakage; features within [0, π] | exact |

Run the suite with:

```bash
python -m pytest -v
```

## Known limitations and assumptions
- **Noise-free simulation.** No decoherence or gate errors. Optional shot noise only (VQC and kernel).
- **Classical simulation cost** grows as 2ⁿ. API limits are 12 qubits for circuits and 8 for QML.
- **Dirichlet walls** bound every physics domain. Continuum states in the finite well are box-quantised and flagged as unbound.
- **Wave-packet T** differs from the stationary prediction by finite-difference dispersion (≲1% at default settings). The stationary comparison uses the grid-discretised barrier width.
- **Double slit** assumes the Fraunhofer far field (L ≫ d²/λ) and ideal slits.
- **Memory metric** comes from tracemalloc and does not see PyTorch's native allocations, so it is a lower bound for MLP and QNN.
- **QNN circuit depth** is as reported by `qml.specs` (templates may not be fully decomposed).
- **Binary classification only** for all ML modules (the label column must have exactly two classes).
