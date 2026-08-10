"""SQLite-backed store for the web layer's own state: uploaded datasets, runs,
and pending checkpoints.

This is metadata only. The dataset CSVs live on the filesystem (`data/
datasets/<id>/`), a run's `report.md`/`charts/`/`trace.jsonl` live on the
filesystem (`data/runs/<id>/`), and the engine's own output (`ReportModel`,
tool results) never touches SQLite -- it stays in the process that produced
it (`ds_agent_web.runner`). This table set only tracks identity and status
so the web layer can list, look up, and resume things across requests.

One `sqlite3.Connection` per `Store`, shared across the request-handling
event loop and the background threads that run the engine
(`check_same_thread=False`); a single lock serializes writes, which is
plenty for a solo-dev, single-process deployment (section 3.3's "tailnet is
the boundary" -- this is not built for concurrent multi-user load).
"""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    stored_path TEXT NOT NULL,
    row_count INTEGER,
    column_count INTEGER,
    size_bytes INTEGER,
    uploaded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL,
    status TEXT NOT NULL,
    output_dir TEXT NOT NULL,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (dataset_id) REFERENCES datasets (id)
);

CREATE TABLE IF NOT EXISTS checkpoints (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    trigger_type TEXT NOT NULL,
    question TEXT NOT NULL,
    default_value TEXT NOT NULL,
    context TEXT NOT NULL,
    status TEXT NOT NULL,
    answer TEXT,
    created_at TEXT NOT NULL,
    answered_at TEXT,
    FOREIGN KEY (run_id) REFERENCES runs (id)
);
"""

STATUS_PENDING = "pending"
STATUS_RUNNING = "running"
STATUS_AWAITING_CHECKPOINT = "awaiting_checkpoint"
STATUS_DONE = "done"
STATUS_ERROR = "error"

CHECKPOINT_PENDING = "pending"
CHECKPOINT_ANSWERED = "answered"


@dataclass(frozen=True)
class Dataset:
    id: str
    filename: str
    stored_path: str
    row_count: int | None
    column_count: int | None
    size_bytes: int | None
    uploaded_at: str


@dataclass(frozen=True)
class Run:
    id: str
    dataset_id: str
    status: str
    output_dir: str
    error: str | None
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class Checkpoint:
    id: str
    run_id: str
    trigger_type: str
    question: str
    default_value: Any
    context: dict
    status: str
    answer: str | None
    created_at: str
    answered_at: str | None


def _row_to_dataset(row: sqlite3.Row) -> Dataset:
    return Dataset(
        id=row["id"],
        filename=row["filename"],
        stored_path=row["stored_path"],
        row_count=row["row_count"],
        column_count=row["column_count"],
        size_bytes=row["size_bytes"],
        uploaded_at=row["uploaded_at"],
    )


def _row_to_run(row: sqlite3.Row) -> Run:
    return Run(
        id=row["id"],
        dataset_id=row["dataset_id"],
        status=row["status"],
        output_dir=row["output_dir"],
        error=row["error"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _row_to_checkpoint(row: sqlite3.Row) -> Checkpoint:
    return Checkpoint(
        id=row["id"],
        run_id=row["run_id"],
        trigger_type=row["trigger_type"],
        question=row["question"],
        default_value=json.loads(row["default_value"]),
        context=json.loads(row["context"]),
        status=row["status"],
        answer=row["answer"],
        created_at=row["created_at"],
        answered_at=row["answered_at"],
    )


class Store:
    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # -- datasets ----------------------------------------------------------

    def create_dataset(
        self,
        dataset_id: str,
        filename: str,
        stored_path: str,
        row_count: int | None,
        column_count: int | None,
        size_bytes: int | None,
        uploaded_at: str,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO datasets "
                "(id, filename, stored_path, row_count, column_count, size_bytes, uploaded_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (dataset_id, filename, stored_path, row_count, column_count, size_bytes, uploaded_at),
            )
            self._conn.commit()

    def get_dataset(self, dataset_id: str) -> Dataset | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM datasets WHERE id = ?", (dataset_id,)
            ).fetchone()
        return _row_to_dataset(row) if row else None

    def list_datasets(self) -> list[Dataset]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM datasets ORDER BY uploaded_at DESC"
            ).fetchall()
        return [_row_to_dataset(r) for r in rows]

    # -- runs ----------------------------------------------------------------

    def create_run(self, run_id: str, dataset_id: str, output_dir: str, created_at: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO runs (id, dataset_id, status, output_dir, error, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, NULL, ?, ?)",
                (run_id, dataset_id, STATUS_PENDING, output_dir, created_at, created_at),
            )
            self._conn.commit()

    def update_run_status(
        self, run_id: str, status: str, updated_at: str, error: str | None = None
    ) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE runs SET status = ?, error = ?, updated_at = ? WHERE id = ?",
                (status, error, updated_at, run_id),
            )
            self._conn.commit()

    def get_run(self, run_id: str) -> Run | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return _row_to_run(row) if row else None

    def list_runs(self) -> list[Run]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM runs ORDER BY created_at DESC").fetchall()
        return [_row_to_run(r) for r in rows]

    # -- checkpoints ---------------------------------------------------------

    def create_checkpoint(
        self,
        checkpoint_id: str,
        run_id: str,
        trigger_type: str,
        question: str,
        default_value: Any,
        context: dict,
        created_at: str,
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO checkpoints "
                "(id, run_id, trigger_type, question, default_value, context, status, "
                " answer, created_at, answered_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, NULL)",
                (
                    checkpoint_id,
                    run_id,
                    trigger_type,
                    question,
                    json.dumps(default_value, default=str),
                    json.dumps(context, default=str),
                    CHECKPOINT_PENDING,
                    created_at,
                ),
            )
            self._conn.commit()

    def answer_checkpoint(self, checkpoint_id: str, answer: str, answered_at: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE checkpoints SET status = ?, answer = ?, answered_at = ? WHERE id = ?",
                (CHECKPOINT_ANSWERED, answer, answered_at, checkpoint_id),
            )
            self._conn.commit()

    def get_checkpoint(self, checkpoint_id: str) -> Checkpoint | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM checkpoints WHERE id = ?", (checkpoint_id,)
            ).fetchone()
        return _row_to_checkpoint(row) if row else None

    def get_pending_checkpoint(self, run_id: str) -> Checkpoint | None:
        """The one checkpoint currently blocking this run's background thread,
        if any -- what a freshly loaded or reconnected run page renders, so
        the question form survives a page refresh even though the SSE queue
        itself is drain-once (see `routes.runs`).
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM checkpoints WHERE run_id = ? AND status = ? "
                "ORDER BY created_at DESC LIMIT 1",
                (run_id, CHECKPOINT_PENDING),
            ).fetchone()
        return _row_to_checkpoint(row) if row else None
