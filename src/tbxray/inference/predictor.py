"""Inference predictor wrapping model loading, Grad-CAM overlay, and OOD check."""

from __future__ import annotations

import base64
import io
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError

from tbxray import DISCLAIMER
from tbxray.config import resolve_path
from tbxray.data.transforms import apply_clahe, build_transforms, to_three_channel
from tbxray.explain.gradcam import compute_gradcam_map, overlay_gradcam
from tbxray.inference.ood import OODDetector
from tbxray.models.checkpoint import load_checkpoint
from tbxray.models.factory import build_model

logger = logging.getLogger(__name__)

ALLOWED_CONTENT_TYPES = {"image/png", "image/jpeg", "image/jpg"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MIN_IMAGE_DIM = 32
MAX_IMAGE_DIM = 10000

DEFAULT_CHECKPOINT_CANDIDATES = (
    "artifacts/cross_dataset/resnet18_combined_cropped.pt",
    "artifacts/cross_dataset/resnet18_shenzhen_mitigated.pt",
    "artifacts/cross_dataset/resnet18_shenzhen.pt",
    "artifacts/best_model.pt",
)


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails type, size, decode, or dimension checks."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def _encode_png_base64(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def validate_and_load_image(
    raw_bytes: bytes,
    content_type: str | None,
    *,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> np.ndarray:
    """Validate upload bytes and return a 2D uint8 grayscale numpy array."""
    if content_type is not None and content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise ImageValidationError(
            f"Unsupported file type '{content_type}'. Allowed: PNG, JPEG.",
            status_code=415,
        )
    if len(raw_bytes) == 0:
        raise ImageValidationError("Uploaded file is empty.", status_code=400)
    if len(raw_bytes) > max_bytes:
        raise ImageValidationError(
            f"File exceeds maximum size of {max_bytes // (1024 * 1024)} MB.",
            status_code=413,
        )
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            w, h = img.size
            if w < MIN_IMAGE_DIM or h < MIN_IMAGE_DIM:
                raise ImageValidationError(
                    f"Image dimensions ({w}x{h}) are too small (minimum {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM}).",
                    status_code=400,
                )
            if w > MAX_IMAGE_DIM or h > MAX_IMAGE_DIM:
                raise ImageValidationError(
                    f"Image dimensions ({w}x{h}) exceed maximum {MAX_IMAGE_DIM}x{MAX_IMAGE_DIM}.",
                    status_code=400,
                )
            return np.asarray(img.convert("L"), dtype=np.uint8)
    except UnidentifiedImageError as exc:
        raise ImageValidationError(
            "Uploaded file could not be decoded as a valid PNG or JPEG image.",
            status_code=400,
        ) from exc
    except OSError as exc:
        raise ImageValidationError(
            "Corrupt or truncated image file.",
            status_code=400,
        ) from exc


class TBXrayPredictor:
    """Stateful inference service loaded once during FastAPI lifespan startup."""

    load_count: int = 0

    def __init__(
        self,
        model: nn.Module,
        *,
        model_version: str,
        image_size: int = 224,
        use_clahe: bool = True,
        ood_detector: OODDetector | None = None,
        is_fallback: bool = False,
    ) -> None:
        self.model = model
        self.model.eval()
        self.device = next(model.parameters()).device
        self.model_version = model_version
        self.image_size = image_size
        self.use_clahe = use_clahe
        self.transform = build_transforms(image_size=image_size, is_train=False)
        self.ood_detector = ood_detector if ood_detector is not None else OODDetector()
        self.is_fallback = is_fallback

    @classmethod
    def from_default_artifacts(
        cls,
        checkpoint_path: str | Path | None = None,
        ood_stats_path: str | Path = "artifacts/ood_stats.json",
    ) -> TBXrayPredictor:
        """Load the best available checkpoint once (with offline fallback if missing)."""
        cls.load_count += 1
        ckpt: Path | None = None
        if checkpoint_path is not None:
            candidate = resolve_path(checkpoint_path)
            if candidate.is_file():
                ckpt = candidate
        else:
            for rel in DEFAULT_CHECKPOINT_CANDIDATES:
                candidate = resolve_path(rel)
                if candidate.is_file():
                    ckpt = candidate
                    break

        ood_path = resolve_path(ood_stats_path)
        ood = OODDetector.load(ood_path) if ood_path.is_file() else OODDetector()

        if ckpt is not None:
            logger.info("Loading model checkpoint from %s", ckpt)
            model, payload = load_checkpoint(ckpt, device="cpu")
            cfg = payload.get("config", {})
            image_size = int(cfg.get("image_size", 224))
            use_clahe = bool(cfg.get("data", {}).get("use_clahe", False))
            version = f"{payload.get('model_name', 'resnet18')}:{ckpt.stem}"
            return cls(
                model,
                model_version=version,
                image_size=image_size,
                use_clahe=use_clahe,
                ood_detector=ood,
                is_fallback=False,
            )

        logger.warning(
            "No trained checkpoint found; initializing untrained fallback resnet18 "
            "(for local/CI smoke tests only)."
        )
        model = build_model("resnet18", pretrained=False, num_classes=1)
        return cls(
            model,
            model_version="resnet18:untrained-fallback",
            image_size=224,
            use_clahe=False,
            ood_detector=ood,
            is_fallback=True,
        )

    @torch.no_grad()
    def extract_embedding(self, tensor: torch.Tensor) -> np.ndarray:
        """Extract pooled penultimate feature vector for OOD scoring."""
        inp = tensor.unsqueeze(0).to(self.device) if tensor.ndim == 3 else tensor.to(self.device)
        if hasattr(self.model, "forward_features"):
            feats = self.model.forward_features(inp)
            if feats.ndim == 4:
                vec = feats.mean(dim=(2, 3))
            elif feats.ndim == 3:
                vec = feats.mean(dim=1)
            else:
                vec = feats
            return vec[0].cpu().numpy().astype(np.float32)
        return np.zeros((1,), dtype=np.float32)

    def predict_bytes(self, raw_bytes: bytes, content_type: str | None) -> dict[str, Any]:
        """Run validation, TB prediction, OOD check, and Grad-CAM overlay on uploaded bytes."""
        t0 = time.perf_counter()
        gray = validate_and_load_image(raw_bytes, content_type)
        proc = apply_clahe(gray) if self.use_clahe else gray
        rgb = to_three_channel(proc)
        tensor = self.transform(image=rgb)["image"].to(torch.float32)

        with torch.no_grad():
            logit = self.model(tensor.unsqueeze(0).to(self.device))
            prob = float(torch.sigmoid(logit).item())

        embedding = self.extract_embedding(tensor)
        ood_score, is_ood = self.ood_detector.score(embedding)

        # Build Grad-CAM overlay and resized original for the frontend fade slider
        display_gray = np.asarray(
            Image.fromarray(gray, mode="L").resize(
                (self.image_size, self.image_size), Image.Resampling.BILINEAR
            ),
            dtype=np.uint8,
        )
        display_rgb = to_three_channel(display_gray)
        cam_map = compute_gradcam_map(self.model, tensor)
        overlay_rgb = overlay_gradcam(display_rgb, cam_map, alpha=0.50)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "tb_probability": round(prob, 4),
            "label": "Elevated TB signal" if prob >= 0.5 else "Low TB signal",
            "confidence_note": (
                "Probabilities are uncalibrated research outputs and can shift across hospitals."
            ),
            "is_ood": is_ood,
            "ood_score": ood_score,
            "ood_threshold": round(self.ood_detector.threshold, 4),
            "gradcam_overlay_base64": _encode_png_base64(overlay_rgb),
            "original_image_base64": _encode_png_base64(display_rgb),
            "model_version": self.model_version,
            "is_fallback": self.is_fallback,
            "latency_ms": latency_ms,
            "disclaimer": DISCLAIMER,
        }
