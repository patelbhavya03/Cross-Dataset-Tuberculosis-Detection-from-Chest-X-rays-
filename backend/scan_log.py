"""Persistent SQLite scan log store (metadata only, never stores raw images).

Uses Python's built-in ``sqlite3`` module with automatic table creation and
one-time migration from any legacy ``artifacts/scan_logs.jsonl`` file.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tbxray.config import resolve_path

DEFAULT_DB_PATH = "artifacts/scan_logs.db"
LEGACY_JSONL_PATH = "artifacts/scan_logs.jsonl"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS scan_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    filename TEXT NOT NULL,
    tb_probability REAL NOT NULL,
    label TEXT NOT NULL,
    is_ood INTEGER NOT NULL,
    ood_score REAL NOT NULL,
    model_version TEXT NOT NULL,
    latency_ms REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_scan_logs_timestamp ON scan_logs (id DESC);
"""


def _connect(path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    db_path = resolve_path(path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA_SQL)
    _migrate_legacy_jsonl_if_needed(conn, db_path)
    return conn


def _migrate_legacy_jsonl_if_needed(conn: sqlite3.Connection, db_path: Path) -> None:
    """Import legacy JSONL scan logs once when using the default DB and it is empty."""
    if db_path.name != Path(DEFAULT_DB_PATH).name:
        return
    legacy = resolve_path(LEGACY_JSONL_PATH)
    if not legacy.is_file():
        return
    count = int(conn.execute("SELECT COUNT(*) FROM scan_logs").fetchone()[0])
    if count > 0:
        return
    rows: list[tuple[Any, ...]] = []
    for line in legacy.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        rows.append(
            (
                str(item.get("timestamp", datetime.now(UTC).isoformat(timespec="seconds"))),
                str(item.get("filename", "upload")),
                float(item.get("tb_probability", 0.0)),
                str(item.get("label", "")),
                1 if item.get("is_ood", False) else 0,
                float(item.get("ood_score", 0.0)),
                str(item.get("model_version", "")),
                float(item.get("latency_ms", 0.0)),
            )
        )
    if rows:
        conn.executemany(
            """
            INSERT INTO scan_logs
                (timestamp, filename, tb_probability, label, is_ood, ood_score, model_version, latency_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()


def append_scan_log(entry: dict[str, Any], path: str | Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Insert a single metadata-only scan entry into SQLite."""
    record = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "filename": str(entry.get("filename", "upload")),
        "tb_probability": float(entry.get("tb_probability", 0.0)),
        "label": str(entry.get("label", "")),
        "is_ood": bool(entry.get("is_ood", False)),
        "ood_score": float(entry.get("ood_score", 0.0)),
        "model_version": str(entry.get("model_version", "")),
        "latency_ms": float(entry.get("latency_ms", 0.0)),
    }
    with _connect(path) as conn:
        conn.execute(
            """
            INSERT INTO scan_logs
                (timestamp, filename, tb_probability, label, is_ood, ood_score, model_version, latency_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["timestamp"],
                record["filename"],
                record["tb_probability"],
                record["label"],
                1 if record["is_ood"] else 0,
                record["ood_score"],
                record["model_version"],
                record["latency_ms"],
            ),
        )
        conn.commit()
    return record


def read_scan_logs(limit: int = 100, path: str | Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return the most recent scan log entries from SQLite (newest first)."""
    with _connect(path) as conn:
        rows = conn.execute(
            """
            SELECT timestamp, filename, tb_probability, label, is_ood, ood_score, model_version, latency_ms
            FROM scan_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
    return [
        {
            "timestamp": row["timestamp"],
            "filename": row["filename"],
            "tb_probability": float(row["tb_probability"]),
            "label": row["label"],
            "is_ood": bool(row["is_ood"]),
            "ood_score": float(row["ood_score"]),
            "model_version": row["model_version"],
            "latency_ms": float(row["latency_ms"]),
        }
        for row in rows
    ]


def clear_scan_logs(path: str | Path = DEFAULT_DB_PATH) -> None:
    """Delete all stored scan log entries from SQLite."""
    with _connect(path) as conn:
        conn.execute("DELETE FROM scan_logs")
        conn.commit()
