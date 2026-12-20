"""FastAPI application entrypoint with single-load model lifespan."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from backend.routes import pages, predict, results
from backend.schemas import HealthResponse
from tbxray import DISCLAIMER, __version__
from tbxray.config import resolve_path
from tbxray.inference.predictor import TBXrayPredictor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the TB detection model once at startup."""
    logger.info("Starting TB-Xray API v%s — loading predictor once...", __version__)
    predictor = TBXrayPredictor.from_default_artifacts()
    app.state.predictor = predictor
    logger.info(
        "Predictor ready: %s (load_count=%d)", predictor.model_version, predictor.load_count
    )
    yield
    logger.info("Shutting down TB-Xray API.")


def create_app() -> FastAPI:
    """Create and configure the FastAPI app instance."""
    app = FastAPI(
        title="TB Detection from Chest X-rays API",
        version=__version__,
        description=(
            "Research demo for cross-dataset TB detection, shortcut diagnosis, "
            f"and Grad-CAM explainability. {DISCLAIMER}"
        ),
        lifespan=lifespan,
    )

    templates_dir = resolve_path("frontend/templates")
    static_dir = resolve_path("frontend/static")
    docs_dir = resolve_path("docs")

    app.state.templates = Jinja2Templates(directory=str(templates_dir))
    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    if docs_dir.is_dir():
        app.mount("/docs-assets", StaticFiles(directory=str(docs_dir)), name="docs-assets")

    app.include_router(predict.router)
    app.include_router(results.router)
    app.include_router(pages.router)

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health(request: Request) -> HealthResponse:
        predictor: TBXrayPredictor = request.app.state.predictor
        return HealthResponse(
            status="ok",
            model_version=predictor.model_version,
            model_loaded=True,
            model_load_count=predictor.load_count,
            is_fallback=predictor.is_fallback,
            ood_enabled=predictor.ood_detector.is_fitted,
            disclaimer=DISCLAIMER,
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error. Please try again later."},
        )

    return app


app = create_app()
