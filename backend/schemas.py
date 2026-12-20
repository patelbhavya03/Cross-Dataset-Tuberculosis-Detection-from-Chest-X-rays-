"""Pydantic v2 request/response schemas for the FastAPI backend."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    """Response schema for ``GET /health``."""

    model_config = ConfigDict(protected_namespaces=())

    status: str = "ok"
    model_version: str
    model_loaded: bool
    model_load_count: int
    is_fallback: bool
    ood_enabled: bool
    disclaimer: str


class PredictResponse(BaseModel):
    """Response schema for ``POST /predict``."""

    model_config = ConfigDict(protected_namespaces=())

    tb_probability: float = Field(ge=0.0, le=1.0)
    label: str
    confidence_note: str
    is_ood: bool
    ood_score: float
    ood_threshold: float
    gradcam_overlay_base64: str
    original_image_base64: str
    model_version: str
    is_fallback: bool
    latency_ms: float
    disclaimer: str


class ResultsResponse(BaseModel):
    """Response schema for ``GET /api/results``."""

    baseline: dict[str, Any] | None = None
    mitigated: dict[str, Any] | None = None
    shortcut_diagnosis: dict[str, Any] | None = None
    before_after: dict[str, Any] | None = None
    eda_summary: dict[str, Any] | None = None
    dashboard_metrics: dict[str, Any] | None = None
    disclaimer: str


class ScanLogsResponse(BaseModel):
    """Response schema for ``GET /api/logs``."""

    total: int
    logs: list[dict[str, Any]]
    disclaimer: str
