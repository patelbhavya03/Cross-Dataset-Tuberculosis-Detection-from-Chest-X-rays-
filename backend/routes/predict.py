"""Prediction endpoint route."""

from __future__ import annotations

import logging

from fastapi import APIRouter, File, HTTPException, Request, UploadFile

from backend.scan_log import append_scan_log
from backend.schemas import PredictResponse
from tbxray.inference.predictor import ImageValidationError, TBXrayPredictor

logger = logging.getLogger(__name__)
router = APIRouter(tags=["inference"])


@router.post("/predict", response_model=PredictResponse)
async def predict_image(request: Request, file: UploadFile = File(...)) -> PredictResponse:  # noqa: B008
    """Analyze an uploaded chest X-ray and return TB score, Grad-CAM, and OOD status."""
    predictor: TBXrayPredictor = request.app.state.predictor
    raw_bytes = await file.read()
    try:
        result = predictor.predict_bytes(raw_bytes, file.content_type)
    except ImageValidationError as exc:
        logger.info("Rejected upload (%d): %s", exc.status_code, exc)
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    append_scan_log(
        {
            "filename": file.filename or "upload",
            "tb_probability": result["tb_probability"],
            "label": result["label"],
            "is_ood": result["is_ood"],
            "ood_score": result["ood_score"],
            "model_version": result["model_version"],
            "latency_ms": result["latency_ms"],
        }
    )
    return PredictResponse(**result)
