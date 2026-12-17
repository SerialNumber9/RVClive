"""SQLite registry for local voice models (.pth/.index or zero-shot reference clips)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from contextlib import closing, contextmanager
from pathlib import Path
import sqlite3
import time
from typing import Any, Iterator


@dataclass
class ModelRecord:
    id: int | None
    name: str
    engine: str  # "rvc" | "seed_vc"
    model_path: str
    index_path: str | None = None
    sample_rate: int = 40000
    version: str = "v2"
    recommended_pitch: int = 0
    notes: str = ""
    created_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModelRegistry:
    """Manages local voice model metadata in SQLite."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # sqlite3's own context manager commits but never closes; leaking handles
        # keeps the DB file locked on Windows.
        with closing(sqlite3.connect(str(self.db_path), timeout=10.0)) as conn:
            conn.row_factory = sqlite3.Row
            with conn:
                yield conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS models (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL,
                    engine TEXT NOT NULL,
                    model_path TEXT NOT NULL,
                    index_path TEXT,
                    sample_rate INTEGER NOT NULL DEFAULT 40000,
                    version TEXT NOT NULL DEFAULT 'v2',
                    recommended_pitch INTEGER NOT NULL DEFAULT 0,
                    notes TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL
                )
                """
            )

    def add_model(self, record: ModelRecord) -> ModelRecord:
        now = record.created_at or time.time()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO models (name, engine, model_path, index_path, sample_rate, version, recommended_pitch, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.name,
                    record.engine,
                    record.model_path,
                    record.index_path,
                    record.sample_rate,
                    record.version,
                    record.recommended_pitch,
                    record.notes,
                    now,
                ),
            )
            record.id = cur.lastrowid
            record.created_at = now
        return record

    def list_models(self) -> list[ModelRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM models ORDER BY created_at DESC").fetchall()
        return [ModelRecord(**dict(r)) for r in rows]

    def get_model(self, name: str) -> ModelRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM models WHERE name = ?", (name,)).fetchone()
        return ModelRecord(**dict(row)) if row else None

    def delete_model(self, name: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM models WHERE name = ?", (name,))
            return cur.rowcount > 0
