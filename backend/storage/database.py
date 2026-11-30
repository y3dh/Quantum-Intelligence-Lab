"""SQLite persistence for experiments, uploaded datasets and settings.

The database file defaults to ``experiments/qil.sqlite3`` and can be overridden
with the ``QIL_DB_PATH`` environment variable (the test-suite uses a temp file).
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_lock = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    module      TEXT NOT NULL,
    name        TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    params      TEXT NOT NULL,
    metrics     TEXT NOT NULL,
    results     TEXT NOT NULL,
    notes       TEXT DEFAULT '',
    tags        TEXT DEFAULT '[]'
);
CREATE INDEX IF NOT EXISTS idx_experiments_module ON experiments(module);
CREATE TABLE IF NOT EXISTS datasets (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    path        TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    n_rows      INTEGER NOT NULL,
    columns     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

DEFAULT_SETTINGS = {
    "default_shots": 1024,
    "default_seed": 42,
    "auto_save_ml": True,
    "max_qubits_builder": 8,
    "plot_precision": 4,
}

MODULES = {"simulator", "circuit", "mechanics", "tunneling", "wave_particle", "entanglement", "chsh", "qml", "benchmark"}


def db_path() -> Path:
    return Path(os.environ.get("QIL_DB_PATH", ROOT / "experiments" / "qil.sqlite3"))


@contextmanager
def connect():
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock:
        conn = sqlite3.connect(path)
        conn.row_factory = sqlite3.Row
        try:
            conn.executescript(SCHEMA)
            yield conn
            conn.commit()
        finally:
            conn.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _row(r: sqlite3.Row, full: bool = True) -> dict:
    d = {
        "id": r["id"], "module": r["module"], "name": r["name"], "created_at": r["created_at"],
        "params": json.loads(r["params"]), "metrics": json.loads(r["metrics"]),
        "notes": r["notes"], "tags": json.loads(r["tags"]),
    }
    if full:
        d["results"] = json.loads(r["results"])
    return d


def save_experiment(module: str, name: str, params: dict, metrics: dict, results: dict,
                    notes: str = "", tags: list[str] | None = None) -> int:
    if module not in MODULES:
        raise ValueError(f"Unknown module '{module}'. Options: {sorted(MODULES)}")
    name = (name or "").strip()[:200] or f"{module} experiment"
    with connect() as c:
        cur = c.execute(
            "INSERT INTO experiments(module,name,created_at,params,metrics,results,notes,tags) VALUES (?,?,?,?,?,?,?,?)",
            (module, name, _now(), json.dumps(params), json.dumps(metrics), json.dumps(results), notes[:5000],
             json.dumps(tags or [])),
        )
        return int(cur.lastrowid)


def list_experiments(module: str | None = None, limit: int = 200, offset: int = 0) -> list[dict]:
    q = "SELECT * FROM experiments"
    args: list = []
    if module:
        q += " WHERE module = ?"
        args.append(module)
    q += " ORDER BY id DESC LIMIT ? OFFSET ?"
    args += [limit, offset]
    with connect() as c:
        return [_row(r, full=False) for r in c.execute(q, args)]


def get_experiment(exp_id: int) -> dict | None:
    with connect() as c:
        r = c.execute("SELECT * FROM experiments WHERE id = ?", (exp_id,)).fetchone()
        return _row(r) if r else None


def get_experiments(ids: list[int]) -> list[dict]:
    out = [get_experiment(i) for i in ids]
    return [e for e in out if e]


def update_experiment(exp_id: int, name: str | None = None, notes: str | None = None, tags: list[str] | None = None) -> bool:
    sets, args = [], []
    if name is not None:
        sets.append("name = ?"); args.append(name.strip()[:200])
    if notes is not None:
        sets.append("notes = ?"); args.append(notes[:5000])
    if tags is not None:
        sets.append("tags = ?"); args.append(json.dumps(tags))
    if not sets:
        return False
    with connect() as c:
        cur = c.execute(f"UPDATE experiments SET {', '.join(sets)} WHERE id = ?", (*args, exp_id))
        return cur.rowcount > 0


def delete_experiment(exp_id: int) -> bool:
    with connect() as c:
        return c.execute("DELETE FROM experiments WHERE id = ?", (exp_id,)).rowcount > 0


def stats() -> dict:
    with connect() as c:
        total = c.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
        by_module = {r[0]: r[1] for r in c.execute("SELECT module, COUNT(*) FROM experiments GROUP BY module")}
        by_day = [
            {"day": r[0], "count": r[1]}
            for r in c.execute(
                "SELECT substr(created_at,1,10) d, COUNT(*) FROM experiments GROUP BY d ORDER BY d DESC LIMIT 30"
            )
        ][::-1]
        n_datasets = c.execute("SELECT COUNT(*) FROM datasets").fetchone()[0]
        ml_rows = [_row(r, full=False) for r in c.execute(
            "SELECT * FROM experiments WHERE module IN ('qml','benchmark') ORDER BY id DESC LIMIT 50")]
    return {"total": total, "by_module": by_module, "by_day": by_day, "n_datasets": n_datasets, "ml": ml_rows}


# ------------------------------------------------------------------ datasets
def add_dataset(name: str, path: str, n_rows: int, columns: list[dict]) -> int:
    with connect() as c:
        cur = c.execute(
            "INSERT INTO datasets(name,path,created_at,n_rows,columns) VALUES (?,?,?,?,?)",
            (name, path, _now(), n_rows, json.dumps(columns)),
        )
        return int(cur.lastrowid)


def list_datasets() -> list[dict]:
    with connect() as c:
        return [
            {"id": r["id"], "name": r["name"], "created_at": r["created_at"], "n_rows": r["n_rows"],
             "columns": json.loads(r["columns"])}
            for r in c.execute("SELECT * FROM datasets ORDER BY id DESC")
        ]


def get_dataset(ds_id: int) -> dict | None:
    with connect() as c:
        r = c.execute("SELECT * FROM datasets WHERE id = ?", (ds_id,)).fetchone()
        if not r:
            return None
        return {"id": r["id"], "name": r["name"], "path": r["path"], "n_rows": r["n_rows"],
                "columns": json.loads(r["columns"])}


def delete_dataset(ds_id: int) -> bool:
    ds = get_dataset(ds_id)
    if not ds:
        return False
    try:
        Path(ds["path"]).unlink(missing_ok=True)
    except OSError:
        pass
    with connect() as c:
        return c.execute("DELETE FROM datasets WHERE id = ?", (ds_id,)).rowcount > 0


# ------------------------------------------------------------------ settings
def get_settings() -> dict:
    out = dict(DEFAULT_SETTINGS)
    with connect() as c:
        for r in c.execute("SELECT key, value FROM settings"):
            out[r["key"]] = json.loads(r["value"])
    return out


def update_settings(values: dict) -> dict:
    unknown = set(values) - set(DEFAULT_SETTINGS)
    if unknown:
        raise ValueError(f"Unknown settings: {sorted(unknown)}")
    with connect() as c:
        for k, v in values.items():
            c.execute("INSERT INTO settings(key,value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                      (k, json.dumps(v)))
    return get_settings()


def reset_settings() -> dict:
    with connect() as c:
        c.execute("DELETE FROM settings")
    return get_settings()
