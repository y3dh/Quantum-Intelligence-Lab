"""Quantum machine learning endpoints: datasets and training."""
from __future__ import annotations

import re
import uuid
from typing import Literal

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from ..machine_learning import datasets as ds
from ..simulations.qml_experiment import run_qml
from ..storage import database as db
from ..storage.summaries import summarize

router = APIRouter(prefix="/api/qml", tags=["quantum machine learning"])


class DatasetSource(BaseModel):
    type: Literal["builtin", "upload"] = "builtin"
    name: str | None = "moons"
    n_samples: int = Field(200, ge=20, le=5000)
    dataset_id: int | None = None
    label_column: str | None = None
    feature_columns: list[str] | None = None


class TrainRequest(BaseModel):
    model: Literal["vqc", "qnn", "qkernel"] = "vqc"
    dataset: DatasetSource = Field(default_factory=DatasetSource)
    n_qubits: int = Field(2, ge=1, le=8)
    layers: int = Field(2, ge=1, le=8)
    feature_map: Literal["angle", "zz"] = "angle"
    reps: int = Field(2, ge=1, le=4)
    epochs: int = Field(30, ge=1, le=300)
    lr: float = Field(0.1, gt=0, le=2)
    batch_size: int = Field(32, ge=1, le=1024)
    shots: int | None = Field(None, ge=1, le=100_000)
    C: float = Field(1.0, gt=0, le=1e4)
    test_size: float = Field(0.3, ge=0.1, le=0.5)
    max_train: int = Field(200, ge=10, le=1000)
    seed: int = 42
    save: bool | None = None
    name: str | None = None


@router.get("/datasets")
def datasets():
    return {
        "builtin": [{"name": k, "description": v} for k, v in ds.BUILTIN.items()],
        "uploads": db.list_datasets(),
    }


@router.get("/datasets/builtin/{name}")
def builtin_preview(name: str, n_samples: int = 200, seed: int = 42):
    X, y, f, c = ds.builtin_dataset(name, n_samples, seed)
    return {"name": name, "feature_names": f, "class_names": c, "n_rows": int(len(y)),
            "n_features": int(X.shape[1]), "X": X[:, :2].tolist(), "y": y.tolist()}


@router.post("/datasets/upload")
async def upload(file: UploadFile = File(...)):
    content = await file.read()
    df = ds.read_csv_bytes(content)
    desc = ds.describe_frame(df)
    ds.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", file.filename or "dataset.csv")[:80]
    path = ds.UPLOAD_DIR / f"{uuid.uuid4().hex[:8]}_{safe}"
    path.write_bytes(content)
    ds_id = db.add_dataset(safe, str(path), desc["n_rows"], desc["columns"])
    return {"id": ds_id, "name": safe, **desc}


@router.get("/datasets/uploads/{ds_id}")
def upload_detail(ds_id: int):
    d = db.get_dataset(ds_id)
    if not d:
        raise HTTPException(404, "Dataset not found")
    import pandas as pd
    df = pd.read_csv(d["path"])
    return {"id": d["id"], "name": d["name"], **ds.describe_frame(df)}


@router.delete("/datasets/uploads/{ds_id}")
def delete_upload(ds_id: int):
    if not db.delete_dataset(ds_id):
        raise HTTPException(404, "Dataset not found")
    return {"deleted": ds_id}


@router.post("/train")
def train(req: TrainRequest):
    cfg = req.model_dump(exclude={"save", "name"})
    if req.dataset.type == "upload" and (req.dataset.dataset_id is None or not req.dataset.label_column):
        raise ValueError("Uploaded datasets require dataset_id and label_column")
    cfg["dataset"] = req.dataset.model_dump(exclude_none=True)
    result = run_qml(cfg)
    save = req.save if req.save is not None else db.get_settings()["auto_save_ml"]
    if save:
        metrics, compact = summarize("qml", result)
        name = req.name or f"{req.model.upper()} on {result['dataset']['name']} ({req.n_qubits}q)"
        result["experiment_id"] = db.save_experiment("qml", name, cfg, metrics, compact)
    return result
