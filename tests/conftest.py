import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    """Every test gets an isolated SQLite database."""
    monkeypatch.setenv("QIL_DB_PATH", str(tmp_path / "test.sqlite3"))
    yield
