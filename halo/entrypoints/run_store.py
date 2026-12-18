"""SQLite log of an eval run and the rows it records."""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SCHEMA = """-- Experiment runs: one row per extract / eval / compare pass.
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    finished_at TEXT,
    meta_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_runs_kind ON runs(kind);
CREATE INDEX IF NOT EXISTS idx_runs_created ON runs(created_at);

-- Results: predictions, exports, scorecards — keyed by run + optional case.
CREATE TABLE IF NOT EXISTS results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    case_id TEXT,
    subject TEXT NOT NULL,
    kind TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(id)
);

CREATE INDEX IF NOT EXISTS idx_results_run ON results(run_id);
CREATE INDEX IF NOT EXISTS idx_results_case ON results(case_id);
CREATE INDEX IF NOT EXISTS idx_results_subject ON results(run_id, subject, kind);
"""


def default_store_path() -> Path:
    """Cwd-relative store used when a script omits ``--store``."""
    return Path("store/wse/runs.sqlite")


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _dumps(obj: Any) -> str:
    return json.dumps(obj)


def _loads(text: str | None, default: Any = None) -> Any:
    if not text:
        return default
    return json.loads(text)


@dataclass(frozen=True)
class Run:
    id: str
    kind: str
    status: str
    created_at: str
    finished_at: str | None
    meta: dict[str, Any]


@dataclass(frozen=True)
class Result:
    id: int
    run_id: str
    case_id: str | None
    subject: str
    kind: str
    payload: dict[str, Any]
    metrics: dict[str, Any]
    created_at: str


class RunStore:
    """Persistence for experiments: start a run, append result rows, query them."""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else default_store_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    # --- runs -----------------------------------------------------------------

    def start_run(self, kind: str, *, meta: dict[str, Any] | None = None, run_id: str | None = None) -> Run:
        rid = run_id or f"{kind}_{uuid.uuid4().hex[:10]}"
        created = _now()
        meta = meta or {}
        self._conn.execute(
            """
            INSERT INTO runs (id, kind, status, created_at, finished_at, meta_json)
            VALUES (?, ?, 'running', ?, NULL, ?)
            """,
            (rid, kind, created, _dumps(meta)),
        )
        self._conn.commit()
        return Run(id=rid, kind=kind, status="running", created_at=created, finished_at=None, meta=meta)

    def finish_run(self, run_id: str, *, status: str = "completed", meta_update: dict[str, Any] | None = None) -> Run:
        run = self.get_run(run_id)
        meta = {**run.meta, **(meta_update or {})}
        finished = _now()
        self._conn.execute(
            """
            UPDATE runs SET status = ?, finished_at = ?, meta_json = ?
            WHERE id = ?
            """,
            (status, finished, _dumps(meta), run_id),
        )
        self._conn.commit()
        return Run(
            id=run.id,
            kind=run.kind,
            status=status,
            created_at=run.created_at,
            finished_at=finished,
            meta=meta,
        )

    def get_run(self, run_id: str) -> Run:
        row = self._conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"unknown run_id={run_id}")
        return Run(
            id=row["id"],
            kind=row["kind"],
            status=row["status"],
            created_at=row["created_at"],
            finished_at=row["finished_at"],
            meta=_loads(row["meta_json"], {}),
        )

    def list_runs(self, *, kind: str | None = None, limit: int = 50) -> list[Run]:
        if kind:
            rows = self._conn.execute(
                "SELECT * FROM runs WHERE kind = ? ORDER BY created_at DESC LIMIT ?",
                (kind, limit),
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [
            Run(
                id=r["id"],
                kind=r["kind"],
                status=r["status"],
                created_at=r["created_at"],
                finished_at=r["finished_at"],
                meta=_loads(r["meta_json"], {}),
            )
            for r in rows
        ]

    # --- results --------------------------------------------------------------

    def add_result(
        self,
        run_id: str,
        *,
        subject: str,
        kind: str,
        payload: dict[str, Any],
        metrics: dict[str, Any] | None = None,
        case_id: str | None = None,
    ) -> int:
        cur = self._conn.execute(
            """
            INSERT INTO results (
                run_id, case_id, subject, kind, payload_json, metrics_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                case_id,
                subject,
                kind,
                _dumps(payload),
                _dumps(metrics or {}),
                _now(),
            ),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def results(
        self,
        run_id: str,
        *,
        subject: str | None = None,
        kind: str | None = None,
        case_id: str | None = None,
    ) -> list[Result]:
        clauses = ["run_id = ?"]
        args: list[Any] = [run_id]
        if subject is not None:
            clauses.append("subject = ?")
            args.append(subject)
        if kind is not None:
            clauses.append("kind = ?")
            args.append(kind)
        if case_id is not None:
            clauses.append("case_id = ?")
            args.append(case_id)
        sql = f"SELECT * FROM results WHERE {' AND '.join(clauses)} ORDER BY id"
        rows = self._conn.execute(sql, args).fetchall()
        return [
            Result(
                id=r["id"],
                run_id=r["run_id"],
                case_id=r["case_id"],
                subject=r["subject"],
                kind=r["kind"],
                payload=_loads(r["payload_json"], {}),
                metrics=_loads(r["metrics_json"], {}),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def result_payloads(self, run_id: str, *, subject: str, kind: str) -> list[dict[str, Any]]:
        return [r.payload for r in self.results(run_id, subject=subject, kind=kind)]
