"""Server-rendered Jinja2 page routes."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from tbxray import DISCLAIMER

router = APIRouter(include_in_schema=False)


@router.get("/", response_class=HTMLResponse)
async def page_screen(request: Request) -> HTMLResponse:
    """Render the home Screening page."""
    return request.app.state.templates.TemplateResponse(
        request=request,
        name="screen.html",
        context={"active_page": "screen", "disclaimer": DISCLAIMER},
    )


@router.get("/dashboard", response_class=HTMLResponse)
async def page_dashboard(request: Request) -> HTMLResponse:
    """Render the Training Metrics & Scan Logs Dashboard page."""
    return request.app.state.templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={"active_page": "dashboard", "disclaimer": DISCLAIMER},
    )


@router.get("/results", response_class=HTMLResponse)
async def page_results(request: Request) -> HTMLResponse:
    """Render the cross-dataset Results page."""
    return request.app.state.templates.TemplateResponse(
        request=request,
        name="results.html",
        context={"active_page": "results", "disclaimer": DISCLAIMER},
    )


@router.get("/learn", response_class=HTMLResponse)
async def page_learn(request: Request) -> HTMLResponse:
    """Render the TB Information Learn page."""
    return request.app.state.templates.TemplateResponse(
        request=request,
        name="learn.html",
        context={"active_page": "learn", "disclaimer": DISCLAIMER},
    )
