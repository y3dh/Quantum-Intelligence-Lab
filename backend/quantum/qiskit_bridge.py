"""Optional Qiskit interoperability: cross-validation and OpenQASM export.

Qiskit orders basis states little-endian (qubit 0 = rightmost bit). Our engine
is big-endian, so a Qiskit statevector is converted by reversing the qubit
axes of the reshaped tensor.
"""
from __future__ import annotations

import numpy as np

from .circuit import BARRIER, MEASURE, Operation, final_state, validate

try:  # pragma: no cover - availability depends on environment
    import qiskit
    from qiskit import QuantumCircuit, qasm2
    from qiskit.quantum_info import Statevector

    QISKIT_AVAILABLE = True
    QISKIT_VERSION = qiskit.__version__
except Exception:  # pragma: no cover
    QISKIT_AVAILABLE = False
    QISKIT_VERSION = None


def _require() -> None:
    if not QISKIT_AVAILABLE:
        raise RuntimeError("Qiskit is not installed. `pip install qiskit` to enable this feature.")


def to_qiskit(ops: list[Operation], n_qubits: int, with_measure: bool = True) -> "QuantumCircuit":
    _require()
    measured = sorted({q for o in ops if o.gate == MEASURE for q in o.targets})
    qc = QuantumCircuit(n_qubits, len(measured)) if (with_measure and measured) else QuantumCircuit(n_qubits)
    cmap = {q: i for i, q in enumerate(measured)}
    for op in ops:
        g, t, c, p = op.gate, op.targets, op.controls, op.params
        if g == BARRIER:
            qc.barrier(*(t or range(n_qubits)))
        elif g == MEASURE:
            if with_measure:
                for q in t:
                    qc.measure(q, cmap[q])
        elif g == "I":
            qc.id(t[0])
        elif g in ("X", "Y", "Z", "H", "S", "T", "SX"):
            getattr(qc, g.lower())(t[0])
        elif g == "SDG":
            qc.sdg(t[0])
        elif g == "TDG":
            qc.tdg(t[0])
        elif g in ("RX", "RY", "RZ"):
            getattr(qc, g.lower())(p[0], t[0])
        elif g == "P":
            qc.p(p[0], t[0])
        elif g == "U":
            qc.u(p[0], p[1], p[2], t[0])
        elif g in ("CX", "CY", "CZ", "CH"):
            getattr(qc, g.lower())(c[0], t[0])
        elif g in ("CRX", "CRY", "CRZ"):
            getattr(qc, g.lower())(p[0], c[0], t[0])
        elif g == "CP":
            qc.cp(p[0], c[0], t[0])
        elif g == "CCX":
            qc.ccx(c[0], c[1], t[0])
        elif g == "SWAP":
            qc.swap(t[0], t[1])
        elif g == "CSWAP":
            qc.cswap(c[0], t[0], t[1])
        else:  # pragma: no cover
            raise ValueError(f"No Qiskit mapping for {g}")
    return qc


def qiskit_statevector_big_endian(ops: list[Operation], n_qubits: int) -> np.ndarray:
    qc = to_qiskit(ops, n_qubits, with_measure=False)
    sv = np.asarray(Statevector.from_instruction(qc).data)
    return sv.reshape([2] * n_qubits).transpose(list(range(n_qubits))[::-1]).reshape(-1)


def verify(raw_ops: list[dict], n_qubits: int) -> dict:
    """Compare our final state with Qiskit's. Returns fidelity and max deviation."""
    ops = validate([Operation.from_dict(o) for o in raw_ops], n_qubits)
    ours = final_state(ops, n_qubits)
    ref = qiskit_statevector_big_endian(ops, n_qubits)
    fid = float(abs(np.vdot(ref, ours)) ** 2)
    return {
        "qiskit_version": QISKIT_VERSION,
        "fidelity": fid,
        "max_abs_deviation": float(np.max(np.abs(ours - ref))),
        "agrees": bool(np.allclose(ours, ref, atol=1e-9)),
    }


def to_qasm(raw_ops: list[dict], n_qubits: int) -> str:
    ops = validate([Operation.from_dict(o) for o in raw_ops], n_qubits)
    return qasm2.dumps(to_qiskit(ops, n_qubits))
