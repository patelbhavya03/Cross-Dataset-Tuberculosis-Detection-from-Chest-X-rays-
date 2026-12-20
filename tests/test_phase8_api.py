"""Phase 8 API tests using FastAPI TestClient."""

from __future__ import annotations

import base64
import io

import numpy as np
from backend.main import create_app
from fastapi.testclient import TestClient
from PIL import Image

from tbxray.inference.predictor import MAX_UPLOAD_BYTES, TBXrayPredictor


def _make_png_bytes(size: tuple[int, int] = (64, 64)) -> bytes:
    arr = np.full((size[1], size[0]), 140, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="L").save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_single_model_load() -> None:
    """Health endpoint works and lifespan loads the model only once."""
    TBXrayPredictor.load_count = 0
    app = create_app()
    with TestClient(app) as client:
        r1 = client.get("/health")
        r2 = client.get("/health")
        assert r1.status_code == 200
        assert r2.status_code == 200
        body = r1.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["model_load_count"] == 1
        assert "not a medical diagnosis" in body["disclaimer"]


def test_predict_valid_png_and_validation_errors() -> None:
    """POST /predict accepts valid PNG and rejects bad type/size/corrupt/missing uploads."""
    app = create_app()
    with TestClient(app) as client:
        png = _make_png_bytes((64, 64))
        ok = client.post("/predict", files={"file": ("xray.png", png, "image/png")})
        assert ok.status_code == 200
        data = ok.json()
        assert 0.0 <= data["tb_probability"] <= 1.0
        assert isinstance(data["is_ood"], bool)
        assert "model_version" in data
        assert "not a medical diagnosis" in data["disclaimer"]
        decoded = base64.b64decode(data["gradcam_overlay_base64"])
        assert decoded.startswith(b"\x89PNG")

        # Wrong content type
        bad_type = client.post("/predict", files={"file": ("doc.txt", b"hello", "text/plain")})
        assert bad_type.status_code == 415

        # Corrupt image
        corrupt = client.post("/predict", files={"file": ("bad.png", b"not-a-png", "image/png")})
        assert corrupt.status_code == 400

        # Oversized file
        oversized = b"\x00" * (MAX_UPLOAD_BYTES + 10)
        too_big = client.post("/predict", files={"file": ("big.png", oversized, "image/png")})
        assert too_big.status_code == 413

        # Missing file
        missing = client.post("/predict")
        assert missing.status_code == 422


def test_results_api_docs_and_pages() -> None:
    """Results JSON API, OpenAPI docs, and all three HTML pages return 200."""
    app = create_app()
    with TestClient(app) as client:
        api_res = client.get("/api/results")
        assert api_res.status_code == 200
        assert "disclaimer" in api_res.json()

        assert client.get("/docs").status_code == 200
        for route in ("/", "/results", "/learn"):
            resp = client.get(route)
            assert resp.status_code == 200
            assert "not a medical diagnosis" in resp.text
