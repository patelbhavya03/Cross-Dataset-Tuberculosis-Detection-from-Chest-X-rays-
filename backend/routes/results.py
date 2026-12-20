"""Experiment results JSON API route."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter

from backend.scan_log import clear_scan_logs, read_scan_logs
from backend.schemas import ResultsResponse, ScanLogsResponse
from tbxray import DISCLAIMER
from tbxray.config import resolve_path

router = APIRouter(prefix="/api", tags=["results"])


def _read_json_if_exists(relative_path: str) -> dict[str, Any] | None:
    p = resolve_path(relative_path)
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


@router.get("/results", response_model=ResultsResponse)
async def get_results() -> ResultsResponse:
    """Return cross-dataset, shortcut-diagnosis, and before/after JSON results."""
    return ResultsResponse(
        baseline=_read_json_if_exists("results/cross_dataset_results.json"),
        mitigated=_read_json_if_exists("results/cross_dataset_results_mitigated.json"),
        shortcut_diagnosis=_read_json_if_exists("results/shortcut_diagnosis.json"),
        before_after=_read_json_if_exists("results/before_after_comparison.json"),
        eda_summary=_read_json_if_exists("results/eda_summary.json"),
        dashboard_metrics=_read_json_if_exists("results/dashboard_metrics.json"),
        disclaimer=DISCLAIMER,
    )


@router.get("/logs", response_model=ScanLogsResponse)
async def get_scan_logs(limit: int = 100) -> ScanLogsResponse:
    """Return recent metadata-only scan history logs (newest first)."""
    logs = read_scan_logs(limit=max(1, min(limit, 500)))
    return ScanLogsResponse(total=len(logs), logs=logs, disclaimer=DISCLAIMER)


@router.delete("/logs")
async def delete_scan_logs() -> dict[str, str]:
    """Clear stored scan history logs."""
    clear_scan_logs()
    return {"status": "cleared"}
