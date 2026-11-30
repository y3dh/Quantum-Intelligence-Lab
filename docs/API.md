# API Reference

Base URL: `http://localhost:8000`. Interactive OpenAPI docs are at `/docs` (Swagger UI) and `/redoc`.

Invalid input returns **422** with `{"detail": "<human-readable message>"}`. A missing optional dependency returns **503**.

## System
| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | Liveness probe |
| GET | `/api/info` | Library versions, qubit ordering and unit conventions |

## Quantum simulator
| Method | Path | Body |
|---|---|---|
| GET | `/api/quantum/gates` | Gate catalogue (arity, parameters, description) |
| POST | `/api/quantum/run` | `{n_qubits ≤ 12, ops[], shots, seed?, include_steps}` |
| POST | `/api/quantum/verify` | Same body. Compares against Qiskit and returns fidelity and max deviation |
| POST | `/api/quantum/qasm` | Same body. Returns OpenQASM 2 |

Operation format: `{"gate": "CRY", "controls": [0], "targets": [2], "params": [1.5708]}`. `MEASURE` and `BARRIER` take `targets`.

```bash
curl -s localhost:8000/api/quantum/run -H 'Content-Type: application/json' -d '{"n_qubits":2,"shots":1000,"seed":1,"ops":[{"gate":"H","targets":[0]},{"gate":"CX","controls":[0],"targets":[1]}]}'
```

The response includes `statevector`, `amplitudes[]`, `probabilities[]`, `counts`, per-qubit `bloch`/`purity`/`entropy`, `depth`, `gate_counts`, `sampling_method`, `norm_deviation` and optionally `steps[]`.

## Quantum mechanics (units: nm, eV, fs, mₑ)
| Method | Path | Body (defaults) |
|---|---|---|
| GET | `/api/physics/presets` | Potential presets with parameter ranges |
| POST | `/api/physics/tise` | `{kind, params, mass_me=1, n_states=6, n_points=1200}` |
| POST | `/api/physics/tunneling/spectrum` | `{kind: rectangular\|double\|step, height, width, gap, mass_me, e_max, n_energies}` |
| POST | `/api/physics/tunneling/wavepacket` | `{energy, sigma, barrier_height, barrier_width, kind, gap, mass_me, domain, n_points, n_frames}` |
| POST | `/api/physics/double-slit` | `{energy_ev, mass_me, slit_width_nm, slit_separation_nm, screen_distance_nm, n_particles, which_path, seed}` |

## Entanglement
| Method | Path | Body |
|---|---|---|
| POST | `/api/entanglement/bell` | `{state: phi_plus\|phi_minus\|psi_plus\|psi_minus, visibility}` |
| POST | `/api/entanglement/chsh` | `{state, visibility, a, a_prime, b, b_prime, shots_per_setting, seed}` |
| GET | `/api/entanglement/werner-sweep?state=&points=` | Concurrence, S and entropy versus visibility |
| POST | `/api/entanglement/analyze` | `{n_qubits, ops[], subsystem[]}`. Returns bipartite entropy and Schmidt coefficients |

## Quantum ML
| Method | Path | Notes |
|---|---|---|
| GET | `/api/qml/datasets` | Built-in datasets and uploaded CSVs |
| GET | `/api/qml/datasets/builtin/{name}` | Raw preview data |
| POST | `/api/qml/datasets/upload` | multipart `file` (CSV ≤ 5 MB, ≤ 20 000 rows) |
| GET / DELETE | `/api/qml/datasets/uploads/{id}` | Describe or delete an upload |
| POST | `/api/qml/train` | See below |

```json
{
  "model": "vqc | qnn | qkernel",
  "dataset": {"type": "builtin", "name": "moons", "n_samples": 200},
  "n_qubits": 2, "layers": 2, "feature_map": "angle | zz", "reps": 2,
  "epochs": 30, "lr": 0.1, "batch_size": 32, "shots": null, "C": 1.0,
  "test_size": 0.3, "max_train": 200, "seed": 42, "save": null, "name": null
}
```

For uploaded data, use `"dataset": {"type": "upload", "dataset_id": 3, "label_column": "label", "feature_columns": ["f1", "f2"]}`. When `save` is null, the `auto_save_ml` setting applies.

## Benchmark
| Method | Path | Notes |
|---|---|---|
| GET | `/api/benchmark/models` | Available models |
| POST | `/api/benchmark/run` | `{dataset, models[], n_qubits, layers, feature_map, reps, epochs, repeats, test_size, max_train, seed}` |

The response contains `summary[]` (mean/std per metric), `runs` (per-repeat raw values) and `interpretation.statements[]`.

## Experiments, reports and settings
| Method | Path | Notes |
|---|---|---|
| POST | `/api/experiments` | `{module, name, params, result, notes, tags}`. The server computes metrics |
| GET | `/api/experiments?module=&limit=&offset=` | List |
| GET | `/api/experiments/stats` | Dashboard statistics |
| GET | `/api/experiments/compare?ids=1,2,3` | Aligned metric table |
| GET / PATCH / DELETE | `/api/experiments/{id}` | Detail, rename/notes, delete |
| GET | `/api/reports/csv?ids=` | CSV download (all experiments if `ids` is omitted) |
| GET | `/api/reports/pdf?ids=` | PDF report (latest 50 if `ids` is omitted) |
| GET / PUT | `/api/settings` | `default_shots`, `default_seed`, `auto_save_ml`, `max_qubits_builder`, `plot_precision` |
| POST | `/api/settings/reset` | Restore defaults |

Valid `module` values: `simulator, circuit, mechanics, tunneling, wave_particle, entanglement, chsh, qml, benchmark`.
