"""CSV / PDF report export."""
from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from ..storage import database as db
from ..visualization.reports import experiments_csv, experiments_pdf
from .experiments import parse_ids

router = APIRouter(prefix="/api/reports", tags=["reports"])


def _load(ids: str | None) -> list[dict]:
    if ids:
        exps = db.get_experiments(parse_ids(ids))
    else:
        exps = db.get_experiments([e["id"] for e in db.list_experiments(limit=50)])
    if not exps:
        raise HTTPException(404, "No experiments to export")
    return exps


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


@router.get("/csv")
def csv_report(ids: str | None = None):
    body = experiments_csv(_load(ids))
    return Response(body, media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="qil-experiments-{_stamp()}.csv"'})


@router.get("/pdf")
def pdf_report(ids: str | None = None):
    body = experiments_pdf(_load(ids))
    return Response(body, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="qil-report-{_stamp()}.pdf"'})
