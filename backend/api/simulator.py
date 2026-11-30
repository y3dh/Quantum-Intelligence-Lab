"""Quantum state simulator / circuit execution endpoints."""
from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel, Field

from ..quantum import qiskit_bridge
from ..quantum.circuit import run_circuit
from ..quantum.gates import catalogue

router = APIRouter(prefix="/api/quantum", tags=["quantum simulator"])
MAX_API_QUBITS = 12


class Op(BaseModel):
    gate: str
    targets: list[int] = Field(default_factory=list)
    controls: list[int] = Field(default_factory=list)
    params: list[float] = Field(default_factory=list)


class CircuitRequest(BaseModel):
    n_qubits: int = Field(2, ge=1, le=MAX_API_QUBITS)
    ops: list[Op] = Field(default_factory=list, max_length=500)
    shots: int = Field(1024, ge=0, le=100_000)
    seed: int | None = None
    include_steps: bool = False


@router.get("/gates")
def gates():
    return {"gates": catalogue()}


@router.post("/run")
def run(req: CircuitRequest):
    if req.include_steps and req.n_qubits > 6:
        raise ValueError("Step-by-step output is limited to ≤ 6 qubits")
    return run_circuit([o.model_dump() for o in req.ops], req.n_qubits, req.shots, req.seed, req.include_steps)


@router.post("/verify")
def verify(req: CircuitRequest):
    """Cross-check the final state against Qiskit's Statevector simulator."""
    return qiskit_bridge.verify([o.model_dump() for o in req.ops], req.n_qubits)


@router.post("/qasm")
def qasm(req: CircuitRequest):
    return {"qasm": qiskit_bridge.to_qasm([o.model_dump() for o in req.ops], req.n_qubits)}
