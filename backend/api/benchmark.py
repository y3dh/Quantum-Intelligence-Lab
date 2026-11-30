"""Quantum vs classical benchmarking endpoint."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from ..simulations.benchmark import ALL_MODELS, run_benchmark
from ..storage import database as db
from ..storage.summaries import summarize
from .qml import DatasetSource

router = APIRouter(prefix="/api/benchmark", tags=["benchmark"])

ModelName = Literal["logistic", "svm_rbf", "mlp", "vqc", "qkernel", "qnn"]


class BenchmarkRequest(BaseModel):
    dataset: DatasetSource = Field(default_factory=DatasetSource)
    models: list[ModelName] = Field(default_factory=lambda: ["logistic", "svm_rbf", "mlp", "vqc", "qkernel"], min_length=1)
    n_qubits: int = Field(2, ge=1, le=6)
    layers: int = Field(2, ge=1, le=6)
    feature_map: Literal["angle", "zz"] = "angle"
    reps: int = Field(2, ge=1, le=3)
    epochs: int = Field(20, ge=1, le=200)
    repeats: int = Field(3, ge=1, le=10)
    test_size: float = Field(0.3, ge=0.1, le=0.5)
    max_train: int = Field(150, ge=10, le=600)
    seed: int = 42
    save: bool | None = None
    name: str | None = None


@router.get("/models")
def models():
    return {"models": [{"name": k, **v} for k, v in ALL_MODELS.items()]}


@router.post("/run")
def run(req: BenchmarkRequest):
    cfg = req.model_dump(exclude={"save", "name"})
    cfg["dataset"] = req.dataset.model_dump(exclude_none=True)
    result = run_benchmark(cfg)
    save = req.save if req.save is not None else db.get_settings()["auto_save_ml"]
    if save:
        metrics, compact = summarize("benchmark", result)
        name = req.name or f"Benchmark on {result['dataset']['name']} ({len(req.models)} models)"
        result["experiment_id"] = db.save_experiment("benchmark", name, cfg, metrics, compact)
    return result
