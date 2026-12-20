"""Unit tests for the SQLite scan log store."""

from __future__ import annotations

from pathlib import Path

from backend.scan_log import append_scan_log, clear_scan_logs, read_scan_logs


def test_sqlite_scan_log_crud(tmp_path: Path) -> None:
    """Append, read newest-first, and clear work cleanly on SQLite."""
    db = tmp_path / "test_logs.db"
    assert read_scan_logs(path=db) == []

    append_scan_log(
        {
            "filename": "first.png",
            "tb_probability": 0.25,
            "label": "Low TB signal",
            "is_ood": False,
            "ood_score": 0.85,
            "model_version": "resnet18:test",
            "latency_ms": 120.5,
        },
        path=db,
    )
    append_scan_log(
        {
            "filename": "second.png",
            "tb_probability": 0.82,
            "label": "Elevated TB signal",
            "is_ood": True,
            "ood_score": 1.85,
            "model_version": "resnet18:test",
            "latency_ms": 135.0,
        },
        path=db,
    )

    logs = read_scan_logs(limit=10, path=db)
    assert len(logs) == 2
    assert logs[0]["filename"] == "second.png"
    assert logs[0]["is_ood"] is True
    assert logs[1]["filename"] == "first.png"
    assert logs[1]["is_ood"] is False

    clear_scan_logs(path=db)
    assert read_scan_logs(path=db) == []
