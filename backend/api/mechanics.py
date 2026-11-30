"""Quantum mechanics laboratory endpoints (units: nm, eV, fs, m_e)."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from ..physics.schrodinger import solve_preset
from ..physics.tunneling import simulate_wavepacket, transmission_spectrum
from ..physics.wave_particle import double_slit

router = APIRouter(prefix="/api/physics", tags=["quantum mechanics"])

PRESETS = {
    "infinite_well": {"label": "Infinite square well", "params": {"width": {"default": 1.0, "min": 0.1, "max": 20, "unit": "nm"}}},
    "harmonic": {"label": "Harmonic oscillator", "params": {"hbar_omega": {"default": 0.5, "min": 0.01, "max": 10, "unit": "eV"}}},
    "finite_well": {"label": "Finite square well", "params": {
        "depth": {"default": 2.0, "min": 0.05, "max": 50, "unit": "eV"},
        "width": {"default": 1.0, "min": 0.1, "max": 20, "unit": "nm"}}},
    "double_well": {"label": "Double well (quartic)", "params": {
        "barrier_height": {"default": 0.3, "min": 0.01, "max": 20, "unit": "eV"},
        "separation": {"default": 1.0, "min": 0.1, "max": 10, "unit": "nm"}}},
    "linear": {"label": "Linear potential (quantum bouncer)", "params": {
        "field": {"default": 5.0, "min": 0.1, "max": 100, "unit": "eV/nm"},
        "width": {"default": 3.0, "min": 0.5, "max": 30, "unit": "nm"}}},
}


class TISERequest(BaseModel):
    kind: Literal["infinite_well", "harmonic", "finite_well", "double_well", "linear"] = "infinite_well"
    params: dict[str, float] = Field(default_factory=lambda: {"width": 1.0})
    mass_me: float = Field(1.0, gt=0, le=1e5)
    n_states: int = Field(6, ge=1, le=30)
    n_points: int = Field(1200, ge=100, le=6000)


class SpectrumRequest(BaseModel):
    kind: Literal["rectangular", "double", "step"] = "rectangular"
    height: float = Field(1.0, gt=0, le=100)
    width: float = Field(0.5, gt=0, le=20)
    gap: float = Field(1.0, gt=0, le=20)
    mass_me: float = Field(1.0, gt=0, le=1e5)
    e_max: float = Field(3.0, gt=0, le=500)
    n_energies: int = Field(400, ge=10, le=5000)


class WavepacketRequest(BaseModel):
    energy: float = Field(0.8, gt=0, le=50)
    sigma: float = Field(1.5, gt=0, le=20)
    barrier_height: float = Field(1.0, gt=0, le=50)
    barrier_width: float = Field(0.4, gt=0, le=10)
    kind: Literal["rectangular", "double"] = "rectangular"
    gap: float = Field(1.0, gt=0, le=10)
    mass_me: float = Field(1.0, gt=0, le=1e4)
    domain: float = Field(60.0, gt=5, le=400)
    n_points: int = Field(1500, ge=200, le=6000)
    n_frames: int = Field(80, ge=2, le=300)


class DoubleSlitRequest(BaseModel):
    energy_ev: float = Field(50.0, gt=0, le=1e6)
    mass_me: float = Field(1.0, gt=0, le=1e6)
    slit_width_nm: float = Field(0.5, gt=0)
    slit_separation_nm: float = Field(2.0, gt=0)
    screen_distance_nm: float = Field(1e6, gt=0)
    n_particles: int = Field(2000, ge=0, le=200_000)
    which_path: float = Field(0.0, ge=0, le=1)
    seed: int | None = None


@router.get("/presets")
def presets():
    return {"presets": PRESETS}


@router.post("/tise")
def tise(req: TISERequest):
    spec = PRESETS[req.kind]["params"]
    params = {k: float(req.params.get(k, v["default"])) for k, v in spec.items()}
    return solve_preset(req.kind, params, req.mass_me, req.n_states, req.n_points)


@router.post("/tunneling/spectrum")
def spectrum(req: SpectrumRequest):
    return transmission_spectrum(req.kind, req.height, req.width, req.mass_me, req.e_max, req.n_energies, req.gap)


@router.post("/tunneling/wavepacket")
def wavepacket(req: WavepacketRequest):
    return simulate_wavepacket(req.energy, req.sigma, req.barrier_height, req.barrier_width, req.mass_me,
                               req.domain, req.n_points, req.n_frames, req.kind, req.gap)


@router.post("/double-slit")
def slit(req: DoubleSlitRequest):
    return double_slit(req.energy_ev, req.mass_me, req.slit_width_nm, req.slit_separation_nm,
                       req.screen_distance_nm, req.n_particles, req.which_path, req.seed)
