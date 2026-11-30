"""Entanglement laboratory endpoints."""
from __future__ import annotations

from typing import Literal

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel, Field

from ..quantum import bell
from ..quantum import density as dm
from ..quantum.circuit import Operation, final_state, validate
from .simulator import Op

router = APIRouter(prefix="/api/entanglement", tags=["entanglement"])
BellName = Literal["phi_plus", "phi_minus", "psi_plus", "psi_minus"]


class BellRequest(BaseModel):
    state: BellName = "phi_plus"
    visibility: float = Field(1.0, ge=0, le=1, description="Werner mixing parameter p")


class CHSHRequest(BaseModel):
    state: BellName = "phi_plus"
    visibility: float = Field(1.0, ge=0, le=1)
    a: float = 0.0
    a_prime: float = float(np.pi / 2)
    b: float = float(np.pi / 4)
    b_prime: float = float(3 * np.pi / 4)
    shots_per_setting: int = Field(2000, ge=1, le=1_000_000)
    seed: int | None = None


class CircuitStateRequest(BaseModel):
    n_qubits: int = Field(2, ge=2, le=8)
    ops: list[Op] = Field(default_factory=list, max_length=300)
    subsystem: list[int] = Field(default_factory=lambda: [0])


@router.post("/bell")
def bell_state(req: BellRequest):
    rho = bell.werner_state(req.state, req.visibility)
    analysis = bell.analyze_two_qubit(rho)
    opt = bell.chsh_value(rho, *bell.OPTIMAL_ANGLES.values())
    return {
        "state": req.state, "label": bell.BELL_LABELS[req.state], "visibility": req.visibility,
        "circuit": bell.BELL_CIRCUITS[req.state],
        **analysis,
        "chsh_optimal": opt, "optimal_angles": bell.OPTIMAL_ANGLES,
        "correlation_curve": bell.correlation_curve(rho),
        "thresholds": {"entangled_if_visibility_above": 1 / 3, "chsh_violation_if_visibility_above": 1 / np.sqrt(2)},
    }


@router.post("/chsh")
def chsh(req: CHSHRequest):
    rho = bell.werner_state(req.state, req.visibility)
    rng = np.random.default_rng(req.seed)
    theory = bell.chsh_value(rho, req.a, req.a_prime, req.b, req.b_prime)
    sampled = bell.sample_chsh(rho, req.a, req.a_prime, req.b, req.b_prime, req.shots_per_setting, rng)
    lhv = bell.lhv_chsh(req.a, req.a_prime, req.b, req.b_prime, max(req.shots_per_setting, 20000), rng)
    sigmas = (abs(sampled["S"]) - 2) / sampled["S_std_error"] if sampled["S_std_error"] > 0 else float("inf")
    return {
        "state": req.state, "visibility": req.visibility, "shots_per_setting": req.shots_per_setting,
        "angles": {"a": req.a, "a_prime": req.a_prime, "b": req.b, "b_prime": req.b_prime},
        "theory": theory, "sampled": sampled, "lhv": lhv,
        "violation": bool(abs(sampled["S"]) > 2), "violation_sigma": float(sigmas),
        "bounds": {"classical": 2.0, "tsirelson": float(2 * np.sqrt(2))},
        "note": "Outcomes are sampled from Born-rule probabilities of a simulated state (not a physical experiment).",
    }


@router.post("/analyze")
def analyze(req: CircuitStateRequest):
    """Entanglement analysis of the pure state produced by an arbitrary circuit."""
    ops = validate([Operation.from_dict(o.model_dump()) for o in req.ops], req.n_qubits)
    psi = final_state(ops, req.n_qubits)
    keep = sorted(set(req.subsystem))
    if not keep or any(not 0 <= q < req.n_qubits for q in keep) or len(keep) >= req.n_qubits:
        raise ValueError("subsystem must be a non-empty proper subset of the qubits")
    rho_a = dm.reduced_from_state(psi, keep)
    out = {
        "subsystem": keep,
        "reduced_density_matrix": dm.complex_matrix_payload(rho_a),
        "entanglement_entropy": dm.von_neumann_entropy(rho_a),
        "max_entropy": float(min(len(keep), req.n_qubits - len(keep))),
        "purity": dm.purity(rho_a),
        "schmidt_coefficients": np.sqrt(np.clip(np.linalg.eigvalsh(rho_a)[::-1], 0, None)).tolist(),
    }
    if req.n_qubits == 2:
        out["concurrence"] = dm.concurrence(dm.density_matrix(psi))
    return out


@router.get("/werner-sweep")
def werner_sweep(state: BellName = "phi_plus", points: int = 41):
    """Concurrence, optimal CHSH value and entropy of ρ_p across visibilities p ∈ [0, 1]."""
    if not 3 <= points <= 201:
        raise ValueError("points must be in [3, 201]")
    ps = np.linspace(0, 1, points)
    out = {"visibility": ps.tolist(), "concurrence": [], "chsh_S": [], "entropy_total": [], "entropy_a": []}
    for p in ps:
        rho = bell.werner_state(state, float(p))
        out["concurrence"].append(dm.concurrence(rho))
        out["chsh_S"].append(bell.chsh_value(rho, *bell.OPTIMAL_ANGLES.values())["S"])
        out["entropy_total"].append(dm.von_neumann_entropy(rho))
        out["entropy_a"].append(dm.von_neumann_entropy(dm.partial_trace(rho, [0], 2)))
    return out
