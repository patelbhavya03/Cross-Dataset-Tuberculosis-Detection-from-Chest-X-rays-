"""Lightweight persistent scan log store (metadata only, never stores raw images)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tbxray.config import resolve_path

DEFAULT_LOG_PATH = "artifacts/scan_logs.jsonl"


def _resolve_log_path(path: str | Path = DEFAULT_LOG_PATH) -> Path:
    return resolve_path(path)


def append_scan_log(entry: dict[str, Any], path: str | Path = DEFAULT_LOG_PATH) -> dict[str, Any]:
    """Append a single metadata-only scan entry to the JSONL log file."""
    log_path = _resolve_log_path(path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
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
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return record


def read_scan_logs(limit: int = 100, path: str | Path = DEFAULT_LOG_PATH) -> list[dict[str, Any]]:
    """Return the most recent scan log entries (newest first)."""
    log_path = _resolve_log_path(path)
    if not log_path.is_file():
        return []
    lines = log_path.read_text(encoding="utf-8").splitlines()
    entries: list[dict[str, Any]] = []
    for line in reversed(lines):
        if not line.strip():
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
        if len(entries) >= limit:
            break
    return entries


def clear_scan_logs(path: str | Path = DEFAULT_LOG_PATH) -> None:
    """Remove all stored scan log entries."""
    log_path = _resolve_log_path(path)
    if log_path.is_file():
        log_path.unlink()
