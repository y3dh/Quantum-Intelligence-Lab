"""Circuit model and executor built on the state-vector simulator.

A circuit is an ordered list of operations::

    {"gate": "H", "targets": [0]}
    {"gate": "CX", "controls": [0], "targets": [1]}
    {"gate": "RY", "targets": [2], "params": [1.5708]}
    {"gate": "MEASURE", "targets": [0]}

Measurement semantics
---------------------
* If every MEASURE is *terminal* (no later gate touches that qubit), the final
  state is computed once and ``shots`` samples are drawn from the exact Born
  distribution of the measured qubits.
* If a measurement is followed by gates on the same qubit (mid-circuit
  measurement), each shot is simulated as an independent trajectory with
  projective collapse, which is the physically correct procedure.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import density as dm
from .gates import GATES, gate_matrix, resolve_name
from .statevector import (
    apply_unitary,
    basis_labels,
    check_normalized,
    marginal_probabilities,
    measure_qubit,
    probabilities,
    sample_counts,
    zero_state,
)

MEASURE = "MEASURE"
BARRIER = "BARRIER"
MAX_SHOTS = 100_000
MAX_TRAJECTORY_SHOTS = 4096


@dataclass
class Operation:
    gate: str
    targets: list[int]
    controls: list[int] = field(default_factory=list)
    params: list[float] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict) -> "Operation":
        return cls(
            gate=str(d["gate"]),
            targets=[int(q) for q in d.get("targets", [])],
            controls=[int(q) for q in d.get("controls", []) or []],
            params=[float(p) for p in d.get("params", []) or []],
        )

    def to_dict(self) -> dict:
        return {
            "gate": self.gate,
            "targets": self.targets,
            "controls": self.controls,
            "params": self.params,
        }

    @property
    def qubits(self) -> list[int]:
        return self.controls + self.targets


def validate(ops: list[Operation], n_qubits: int) -> list[Operation]:
    """Normalise gate names and check arity / ranges. Raises ValueError."""
    clean: list[Operation] = []
    for i, op in enumerate(ops):
        name = op.gate.strip().upper()
        if name in (MEASURE, BARRIER):
            for q in op.targets:
                if not 0 <= q < n_qubits:
                    raise ValueError(f"Op {i}: qubit {q} out of range")
            clean.append(Operation(name, op.targets, [], []))
            continue
        name = resolve_name(name)
        spec = GATES[name]
        if len(op.targets) != spec.n_targets:
            raise ValueError(f"Op {i} ({name}): expects {spec.n_targets} target(s)")
        if len(op.controls) != spec.n_controls:
            raise ValueError(f"Op {i} ({name}): expects {spec.n_controls} control(s)")
        if len(op.params) != spec.n_params:
            raise ValueError(f"Op {i} ({name}): expects {spec.n_params} parameter(s)")
        qs = op.qubits
        if len(set(qs)) != len(qs):
            raise ValueError(f"Op {i} ({name}): control/target qubits must differ")
        for q in qs:
            if not 0 <= q < n_qubits:
                raise ValueError(f"Op {i} ({name}): qubit {q} out of range [0, {n_qubits - 1}]")
        for p in op.params:
            if not np.isfinite(p):
                raise ValueError(f"Op {i} ({name}): parameter must be finite")
        clean.append(Operation(name, op.targets, op.controls, op.params))
    return clean


def circuit_depth(ops: list[Operation], n_qubits: int) -> int:
    """Depth = length of the longest path, counting every non-barrier op as one layer."""
    level = [0] * n_qubits
    for op in ops:
        if op.gate == BARRIER:
            m = max((level[q] for q in op.targets or range(n_qubits)), default=0)
            for q in op.targets or range(n_qubits):
                level[q] = m
            continue
        qs = op.qubits
        m = max(level[q] for q in qs) + 1
        for q in qs:
            level[q] = m
    return max(level) if level else 0


def gate_counts(ops: list[Operation]) -> dict[str, int]:
    out: dict[str, int] = {}
    for op in ops:
        if op.gate != BARRIER:
            out[op.gate] = out.get(op.gate, 0) + 1
    return out


def _apply(psi: np.ndarray, op: Operation) -> np.ndarray:
    return apply_unitary(psi, gate_matrix(op.gate, op.params), op.targets, op.controls)


def final_state(ops: list[Operation], n_qubits: int, initial: np.ndarray | None = None) -> np.ndarray:
    """Unitary evolution ignoring measurements (used for analysis / tests)."""
    psi = zero_state(n_qubits) if initial is None else initial.astype(complex)
    for op in ops:
        if op.gate in (MEASURE, BARRIER):
            continue
        psi = _apply(psi, op)
    return psi


def _has_mid_circuit_measurement(ops: list[Operation]) -> bool:
    measured: set[int] = set()
    for op in ops:
        if op.gate == MEASURE:
            measured.update(op.targets)
        elif op.gate != BARRIER and measured.intersection(op.qubits):
            return True
    return False


def state_summary(psi: np.ndarray, n: int) -> dict:
    probs = probabilities(psi)
    qubits = []
    for q in range(n):
        rho_q = dm.reduced_from_state(psi, [q])
        qubits.append(
            {
                "qubit": q,
                "bloch": dm.bloch_vector(rho_q),
                "purity": dm.purity(rho_q),
                "entropy": dm.von_neumann_entropy(rho_q),
                "p1": float(np.real(rho_q[1, 1])),
            }
        )
    return {
        "statevector": {"re": psi.real.tolist(), "im": psi.imag.tolist()},
        "probabilities": probs.tolist(),
        "amplitudes": [
            {
                "basis": lbl,
                "re": float(a.real),
                "im": float(a.imag),
                "magnitude": float(abs(a)),
                "phase": float(np.angle(a)) if abs(a) > 1e-12 else 0.0,
                "probability": float(p),
            }
            for lbl, a, p in zip(basis_labels(n), psi, probs)
        ],
        "qubits": qubits,
        "norm": float(np.vdot(psi, psi).real),
    }


def run_circuit(
    raw_ops: list[dict],
    n_qubits: int,
    shots: int = 1024,
    seed: int | None = None,
    include_steps: bool = False,
) -> dict:
    """Execute a circuit and return a JSON-serialisable result."""
    if shots < 0 or shots > MAX_SHOTS:
        raise ValueError(f"shots must be in [0, {MAX_SHOTS}]")
    ops = validate([Operation.from_dict(o) for o in raw_ops], n_qubits)
    rng = np.random.default_rng(seed)

    psi = zero_state(n_qubits)
    steps = []
    if include_steps:
        steps.append({"index": -1, "op": None, **_compact(psi, n_qubits)})
    for i, op in enumerate(ops):
        if op.gate in (MEASURE, BARRIER):
            continue
        psi = _apply(psi, op)
        if include_steps:
            steps.append({"index": i, "op": op.to_dict(), **_compact(psi, n_qubits)})
    norm_dev = check_normalized(psi, tol=1e-8)

    measured: list[int] = []
    for op in ops:
        if op.gate == MEASURE:
            for q in op.targets:
                if q not in measured:
                    measured.append(q)
    # No explicit measurement => measure all qubits (standard "readout" convention).
    implicit = not measured
    if implicit:
        measured = list(range(n_qubits))

    counts: dict[str, int] = {}
    method = "none"
    if shots > 0:
        if _has_mid_circuit_measurement(ops):
            if shots > MAX_TRAJECTORY_SHOTS:
                raise ValueError(
                    f"Mid-circuit measurement requires per-shot trajectories; "
                    f"limit shots to {MAX_TRAJECTORY_SHOTS}"
                )
            method = "trajectories"
            counts = _run_trajectories(ops, n_qubits, measured, shots, rng)
        else:
            method = "born-sampling"
            marg = marginal_probabilities(psi, measured)
            counts = sample_counts(marg, len(measured), shots, rng)

    return {
        "n_qubits": n_qubits,
        "ops": [o.to_dict() for o in ops],
        "depth": circuit_depth(ops, n_qubits),
        "gate_counts": gate_counts(ops),
        "measured_qubits": measured,
        "implicit_measurement": implicit,
        "shots": shots,
        "counts": counts,
        "sampling_method": method,
        "norm_deviation": norm_dev,
        "steps": steps,
        **state_summary(psi, n_qubits),
    }


def _compact(psi: np.ndarray, n: int) -> dict:
    return {
        "probabilities": probabilities(psi).tolist(),
        "statevector": {"re": psi.real.tolist(), "im": psi.imag.tolist()},
        "bloch": [dm.bloch_vector(dm.reduced_from_state(psi, [q])) for q in range(n)],
    }


def _run_trajectories(
    ops: list[Operation], n: int, measured: list[int], shots: int, rng: np.random.Generator
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for _ in range(shots):
        psi = zero_state(n)
        record: dict[int, int] = {}
        for op in ops:
            if op.gate == BARRIER:
                continue
            if op.gate == MEASURE:
                for q in op.targets:
                    record[q], psi = measure_qubit(psi, q, rng)
            else:
                psi = _apply(psi, op)
        key = "".join(str(record.get(q, 0)) for q in measured)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))
