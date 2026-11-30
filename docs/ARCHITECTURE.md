# Architecture

## System overview

```mermaid
flowchart LR
  subgraph Browser["Frontend — React 18 + TypeScript (Vite)"]
    P[Pages<br/>Overview · Simulator · Mechanics · Entanglement<br/>Quantum ML · Benchmark · Circuit Builder · Reports · Settings]
    V[Visual components<br/>Plotly charts · Three.js Bloch sphere · SVG circuits]
    C[api/client.ts<br/>typed fetch + error mapping]
    P --> V
    P --> C
  end
  C -- "JSON over HTTP /api/*" --> R
  subgraph Server["Backend — FastAPI (Python)"]
    R[api/ routers<br/>pydantic validation]
    Q[quantum/<br/>gates · statevector · circuit<br/>density · bell · batched · qiskit_bridge]
    PH[physics/<br/>units · schrodinger · potentials<br/>tunneling · wave_particle]
    ML[machine_learning/<br/>datasets · feature_maps · vqc · qnn<br/>kernels · classical · metrics]
    S[simulations/<br/>qml_experiment · benchmark]
    VZ[visualization/<br/>reports — CSV / PDF]
    ST[storage/<br/>database · summaries]
    R --> Q & PH & S & ST & VZ
    S --> ML --> Q
    VZ --> ST
  end
  ST --> DB[(SQLite<br/>experiments/qil.sqlite3)]
  ML -. optional .-> PL[PennyLane + PyTorch]
  Q -. cross-check .-> QK[Qiskit]
```

## Layering rules

| Layer | Responsibility | May depend on |
|---|---|---|
| `quantum/`, `physics/` | Pure numerical engines with NumPy/SciPy only. No HTTP, no storage. | NumPy, SciPy (Qiskit optional, in `qiskit_bridge`) |
| `machine_learning/` | Models, encodings and preprocessing | `quantum/`, scikit-learn, PyTorch, PennyLane |
| `simulations/` | Multi-step workflows: train, evaluate, aggregate | `machine_learning/`, `quantum/` |
| `storage/` | Persistence and compact summaries of results | stdlib `sqlite3` |
| `visualization/` | Server-side figures for reports (Matplotlib Agg) | `storage` outputs |
| `api/` | Validation, HTTP mapping, auto-save policy | everything above |

Engines raise `ValueError` for invalid input. `backend/main.py` maps it to **HTTP 422** with the message, `FloatingPointError` to 500 and `RuntimeError` (for example, a missing optional library) to 503. The frontend shows these messages verbatim in an error banner.

## Request lifecycle (example: training a VQC)

1. The `QuantumML` page posts its config to `POST /api/qml/train`.
2. `api/qml.py` validates the body with pydantic (ranges, enums) and calls `simulations.qml_experiment.run_qml`.
3. `machine_learning.datasets.load_source` loads a built-in dataset or reads an uploaded CSV. `prepare` then performs the stratified split, StandardScaler, optional PCA and MinMax scaling to [0, π], fitted on training data only.
4. `VQC.fit` encodes the whole batch (`quantum.batched`), evaluates ⟨Z₀⟩ and computes exact parameter-shift gradients before each Adam update.
5. The runner collects metrics, the circuit operation list, the decision-boundary grid and the cost counters.
6. If auto-save is on, `storage.summaries.summarize("qml", result)` produces flat metrics plus compact plot data, which are stored in SQLite.
7. The JSON response is rendered with Plotly (curves, confusion matrices, contours) and the SVG circuit diagram.

## Key design decisions

- **Own state-vector engine plus Qiskit verification.** A small, readable NumPy engine (tensor contraction on the `(2,)*n` reshaped state; controlled gates act only on the control-1 slice) keeps the physics transparent and fast for ≤ 16 qubits. Qiskit serves as an independent oracle in tests and in the UI, not as a black box.
- **Big-endian qubit ordering** (qubit 0 is the leftmost ket label) matches textbook notation. The Qiskit bridge reverses axes explicitly.
- **Batched kernels for QML.** Data-dependent rotations are applied to all samples with one `einsum`, so parameter-shift training stays interactive (VQC on 140 samples takes under a second).
- **Physical units** (nm, eV, fs, mₑ) rather than dimensionless units, so parameters correspond to real nanostructures and electrons.
- **Two independent tunnelling methods** (stationary transfer matrix and time-dependent Crank–Nicolson) cross-validate each other.
- **Compact storage.** Raw results such as wave-packet frames can be megabytes. The database stores summaries sufficient to redraw the main figure and every metric needed for comparison.
- **Synchronous compute endpoints.** FastAPI runs `def` endpoints in a thread pool. Benchmarks are bounded (≤ 10 repeats, ≤ 600 training samples, ≤ 6 qubits) so requests finish within seconds to a minute. A job queue is a natural extension.

## Frontend structure

```
src/
├── api/            client.ts (fetch wrapper, downloads), types.ts
├── hooks/          useAction / useFetch (stale-result safe), useDebounced, usePlayer
├── lib/            settings context, formatting, quantum helpers
├── components/
│   ├── layout/     Sidebar
│   ├── ui/         Panel, NumberField (slider + validated input), Select, Tabs, Stat,
│   │               SaveButton, DatasetPicker (CSV upload & column selection) …
│   ├── plots/      Plot (theme-aware Plotly wrapper), ML plots
│   └── quantum/    BlochSphere (Three.js), CircuitDiagram (SVG), state views
└── pages/          one file per module, lazy-loaded
```

Pages are code-split with `React.lazy`. Slider-driven computations are debounced (150–300 ms) and superseded responses are discarded, so fast slider movement never shows stale results.
