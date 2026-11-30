"""Quantum Intelligence Lab — FastAPI application entry point.

Run from the repository root:

    uvicorn backend.main:app --reload --port 8000

Interactive API docs are served at /docs (Swagger UI) and /redoc.
"""
from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .api import benchmark, entanglement, experiments, mechanics, qml, reports, settings, simulator, system

log = logging.getLogger("qil")

app = FastAPI(
    title="Quantum Intelligence Lab API",
    version="1.0.0",
    description="Quantum state simulation, quantum mechanics solvers, entanglement experiments, "
    "quantum machine learning and benchmarking. All quantum results are classical simulations.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ValueError)
async def value_error_handler(_: Request, exc: ValueError):
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.exception_handler(FloatingPointError)
async def numeric_error_handler(_: Request, exc: FloatingPointError):
    return JSONResponse(status_code=500, content={"detail": f"Numerical error: {exc}"})


@app.exception_handler(RuntimeError)
async def runtime_error_handler(_: Request, exc: RuntimeError):
    log.exception("runtime error")
    return JSONResponse(status_code=503, content={"detail": str(exc)})


for r in (system, simulator, mechanics, entanglement, qml, benchmark, experiments, reports, settings):
    app.include_router(r.router)
