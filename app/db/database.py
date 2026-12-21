"""SQLite database initialization and connection context manager."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from app.config import get_settings
from app.db.schema import SCHEMA_SQL


def init_db(db_path: Path | str | None = None) -> Path:
    """Create parent directories and initialize all Annex C + auxiliary tables."""
    target = Path(db_path) if db_path is not None else get_settings().sqlite_path
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target))
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()
    return target


@contextmanager
def get_connection(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection with foreign keys enabled and dict-like row factory."""
    target = Path(db_path) if db_path is not None else get_settings().sqlite_path
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
