"""User settings persisted in SQLite."""
from __future__ import annotations

from fastapi import APIRouter
from pydantic import BaseModel, Field

from ..storage import database as db

router = APIRouter(prefix="/api/settings", tags=["settings"])


class SettingsUpdate(BaseModel):
    default_shots: int | None = Field(None, ge=1, le=100_000)
    default_seed: int | None = Field(None, ge=0, le=2**31 - 1)
    auto_save_ml: bool | None = None
    max_qubits_builder: int | None = Field(None, ge=2, le=12)
    plot_precision: int | None = Field(None, ge=1, le=10)


@router.get("")
def get_settings():
    return db.get_settings()


@router.put("")
def put_settings(req: SettingsUpdate):
    return db.update_settings(req.model_dump(exclude_none=True))


@router.post("/reset")
def reset():
    return db.reset_settings()
