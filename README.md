# Quantum Intelligence Lab

**An interactive research platform for quantum mechanics, quantum computing and quantum machine learning.**

Quantum Intelligence Lab combines a verified state-vector simulator, numerical Schrödinger solvers, an entanglement laboratory, quantum machine-learning models and a fair quantum-vs-classical benchmarking harness behind a React + FastAPI interface. Every number shown is computed live by a documented numerical method. Nothing is hard-coded, and no result is presented as evidence of quantum advantage.

![Overview](docs/screenshots/overview.jpg)

---

## Highlights

| Module | What it does | How it is validated |
|---|---|---|
| **Quantum State Simulator** | n-qubit state vectors, X/Y/Z/H/S/T/√X, RX/RY/RZ/P/U, CX/CY/CZ/CH/CRx/CRy/CRz/CP, Toffoli, SWAP, Fredkin. Step-through evolution, interactive Three.js Bloch spheres, Born-rule sampling, mid-circuit measurement | Unitarity tests on every gate; brute-force dense-operator comparison; **bit-for-bit agreement with Qiskit** (button in the UI + test suite) |
| **Quantum Mechanics Lab** | 1-D TISE by finite differences (infinite/finite well, harmonic oscillator, double well, linear potential), tunnelling (transfer matrix + Crank–Nicolson wave packets), double slit with particle-by-particle detection | Analytic eigenvalues (relative error ~10⁻⁶), Airy-function energies, closed-form T(E), virial theorem, Heisenberg bound, norm conservation ~10⁻¹² |
| **Entanglement Lab** | Bell and Werner states, density and reduced density matrices, von Neumann entropy, concurrence, Schmidt coefficients, CHSH tests sampled with error bars, local hidden-variable model | Tsirelson bound 2√2, Werner thresholds p = 1/3 and 1/√2, LHV model never exceeds 2 |
| **Quantum ML** | Variational quantum classifier (exact parameter-shift gradients), hybrid PennyLane + PyTorch QNN, quantum-kernel SVM, angle and ZZ feature maps, CSV upload, learning curves, confusion matrices, decision boundaries, Gram matrices | Parameter-shift gradient checked against finite differences; kernel is PSD with unit diagonal; batched encoder checked against the circuit engine |
| **Classical vs Quantum** | Logistic regression, RBF SVM, PyTorch MLP vs VQC, quantum kernel and QNN on **identical splits over repeated seeds**. Reports accuracy, F1, AUC, training/inference time, memory, parameters, qubits, depth and circuit evaluations | Conservative auto-interpretation; untimed library warm-up; mean ± std across repeats |
| **Circuit Builder** | Drag-and-drop editor (click-to-place on touch), gate inspector, templates (Bell, GHZ, Grover, QFT, teleportation, superdense coding), JSON import/export, OpenQASM 2 export | Same engine; Qiskit verification button |
| **Research Reports** | SQLite lab notebook, comparison tables and charts, CSV export, multi-page PDF reports with regenerated figures | API tests cover the full upload → train → save → export flow |

<table>
<tr><td><img src="docs/screenshots/simulator.jpg" alt="Simulator"/></td><td><img src="docs/screenshots/tunneling.jpg" alt="Tunnelling"/></td></tr>
<tr><td><img src="docs/screenshots/entanglement.jpg" alt="Entanglement"/></td><td><img src="docs/screenshots/qml.jpg" alt="Quantum ML"/></td></tr>
<tr><td><img src="docs/screenshots/benchmark.jpg" alt="Benchmark"/></td><td><img src="docs/screenshots/circuit_builder.jpg" alt="Circuit builder"/></td></tr>
</table>

More screenshots are in [`docs/screenshots/`](docs/screenshots).

---

## Quick start

**Requirements:** Python ≥ 3.10 (tested with 3.13), Node.js ≥ 18 (tested with 22).

```bash
git clone https://github.com/<your-username>/quantum-intelligence-lab.git
```

```bash
cd quantum-intelligence-lab
```

### 1. Backend (FastAPI)

```bash
python -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

```bash
uvicorn backend.main:app --reload --port 8000
```

Interactive API docs are served at <http://localhost:8000/docs>.

> PyTorch on PyPI ships with CUDA by default. For a smaller CPU-only install, run `pip install torch --index-url https://download.pytorch.org/whl/cpu` before installing the requirements.

### 2. Frontend (React + Vite)

```bash
cd frontend && npm install
```

```bash
npm run dev
```

Open <http://localhost:5173>. The dev server proxies `/api` to port 8000. For a production build, run `npm run build && npm run preview`, which serves on port 4173.

### 3. Tests

```bash
python -m pytest
```

The suite has 129 tests and finishes in about 6 s. It covers gates, the simulator, Qiskit cross-validation, physics solvers, entanglement measures, QML gradients and the full REST API.

---

## Repository layout

```
quantum-intelligence-lab/
├── backend/
│   ├── main.py                 FastAPI app, error handling, router registration
│   ├── api/                    REST routers (one per module) + pydantic validation
│   ├── quantum/                gates, state-vector engine, circuits, density matrices,
│   │                           Bell/CHSH, batched kernels, Qiskit bridge
│   ├── physics/                units, TISE solver, potentials, tunnelling, double slit
│   ├── machine_learning/       datasets & preprocessing, feature maps, VQC, QNN,
│   │                           quantum kernels, classical baselines, metrics
│   ├── simulations/            QML experiment runner, benchmarking harness
│   ├── visualization/          Matplotlib CSV/PDF report generation
│   └── storage/                SQLite persistence + result summarisation
├── frontend/                   React 18 + TypeScript + Tailwind + Plotly + Three.js
│   └── src/{pages,components,api,hooks,lib}
├── datasets/samples/           sample CSVs (moons, circles, xor, iris_binary) + generator
├── experiments/                SQLite database (created at runtime, git-ignored)
├── tests/                      pytest suite
└── docs/                       architecture, mathematics, API, reproducibility, screenshots
```

## Documentation

- [Architecture](docs/ARCHITECTURE.md): system diagram, data flow and design decisions
- [Mathematical reference](docs/MATHEMATICS.md): every equation, numerical method, unit and assumption
- [API reference](docs/API.md): all REST endpoints with examples
- [Reproducibility](docs/REPRODUCIBILITY.md): seeds, versions, validation checks and known limitations

## Scientific integrity policy

1. **Simulation, not experiment.** Every quantum result is a classical simulation, and the UI labels it that way. CHSH "experiments" sample from Born-rule probabilities of a simulated state.
2. **No fabricated or hard-coded results.** Each displayed value comes from an API call that performs the computation.
3. **No quantum-advantage claims.** The benchmark interpretation reports only which model did best on this dataset, whether the differences exceed the run-to-run spread, and an explicit disclaimer.
4. **Validated numerics.** Solvers are checked against closed-form results wherever they exist (see `tests/`).
5. **Documented assumptions.** Examples include Dirichlet walls, the Fraunhofer regime, tracemalloc's limits and grid-discretised barrier widths.

## Roadmap ideas

Noise models (Kraus channels, density-matrix simulation), the variational quantum eigensolver for small molecules, 2-D Schrödinger solvers, execution on real hardware through Qiskit Runtime, and background job queues for long benchmarks.

## License

[MIT](LICENSE)
