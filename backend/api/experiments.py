"""Experiment storage (lab notebook) endpoints."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from ..storage import database as db
from ..storage.summaries import summarize

router = APIRouter(prefix="/api/experiments", tags=["experiments"])


class SaveRequest(BaseModel):
    module: str
    name: str = Field("", max_length=200)
    params: dict = Field(default_factory=dict)
    result: dict
    notes: str = Field("", max_length=5000)
    tags: list[str] = Field(default_factory=list)


class UpdateRequest(BaseModel):
    name: str | None = Field(None, max_length=200)
    notes: str | None = Field(None, max_length=5000)
    tags: list[str] | None = None


def parse_ids(ids: str) -> list[int]:
    try:
        out = [int(x) for x in ids.split(",") if x.strip()]
    except ValueError:
        raise ValueError("ids must be a comma-separated list of integers")
    if not out:
        raise ValueError("No experiment ids given")
    if len(out) > 50:
        raise ValueError("At most 50 experiments per request")
    return out


@router.post("")
def save(req: SaveRequest):
    metrics, compact = summarize(req.module, req.result)
    exp_id = db.save_experiment(req.module, req.name, req.params, metrics, compact, req.notes, req.tags)
    return {"id": exp_id, "metrics": metrics}


@router.get("")
def list_all(module: str | None = None, limit: int = Query(200, ge=1, le=1000), offset: int = Query(0, ge=0)):
    return {"experiments": db.list_experiments(module, limit, offset)}


@router.get("/stats")
def stats():
    return db.stats()


@router.get("/compare")
def compare(ids: str):
    exps = db.get_experiments(parse_ids(ids))
    keys: list[str] = []
    for e in exps:
        for k in e["metrics"]:
            if k not in keys:
                keys.append(k)
    return {
        "experiments": [{k: e[k] for k in ("id", "module", "name", "created_at", "params", "metrics")} for e in exps],
        "metric_keys": keys,
        "table": [{"metric": k, "values": [e["metrics"].get(k) for e in exps]} for k in keys],
    }


@router.get("/{exp_id}")
def get(exp_id: int):
    e = db.get_experiment(exp_id)
    if not e:
        raise HTTPException(404, "Experiment not found")
    return e


@router.patch("/{exp_id}")
def update(exp_id: int, req: UpdateRequest):
    if not db.update_experiment(exp_id, req.name, req.notes, req.tags):
        raise HTTPException(404, "Experiment not found or nothing to update")
    return db.get_experiment(exp_id)


@router.delete("/{exp_id}")
def delete(exp_id: int):
    if not db.delete_experiment(exp_id):
        raise HTTPException(404, "Experiment not found")
    return {"deleted": exp_id}
