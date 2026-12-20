"""Feature-distance out-of-distribution (OOD) detector for chest X-rays.

Uses standardized diagonal Mahalanobis distance (mean Euclidean z-score)
against training-set backbone feature statistics saved in ``artifacts/``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


class OODDetector:
    """Lightweight diagonal-Mahalanobis OOD detector on embedding vectors."""

    def __init__(
        self,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
        threshold: float = 1.6,
        eps: float = 1e-4,
    ) -> None:
        self.mean = mean.astype(np.float32) if mean is not None else None
        self.std = std.astype(np.float32) if std is not None else None
        self.threshold = float(threshold)
        self.eps = float(eps)

    @property
    def is_fitted(self) -> bool:
        return self.mean is not None and self.std is not None

    def fit(self, embeddings: np.ndarray, quantile: float = 0.95) -> OODDetector:
        """Fit per-dimension mean/std and set threshold at training distance quantile."""
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] < 2:
            raise ValueError(f"Expected 2D embeddings with >=2 rows, got shape {arr.shape}")
        self.mean = arr.mean(axis=0)
        self.std = np.maximum(arr.std(axis=0), self.eps)
        dists = np.array([self.score(vec)[0] for vec in arr], dtype=np.float32)
        # Mild headroom above the quantile so normal in-domain X-rays don't false-alarm
        self.threshold = float(np.quantile(dists, quantile) * 1.2)
        return self

    def score(self, embedding: np.ndarray) -> tuple[float, bool]:
        """Return ``(ood_score, is_ood)`` for a single 1D embedding vector."""
        if not self.is_fitted or self.mean is None or self.std is None:
            return 0.0, False
        vec = np.asarray(embedding, dtype=np.float32).ravel()
        if vec.shape != self.mean.shape:
            return 0.0, False
        z = (vec - self.mean) / self.std
        rms_dist = float(np.sqrt(np.mean(np.square(z))))
        return round(rms_dist, 4), bool(rms_dist > self.threshold)

    def save(self, path: str | Path) -> Path:
        """Serialize detector statistics to JSON."""
        if not self.is_fitted or self.mean is None or self.std is None:
            raise ValueError("Cannot save an unfitted OODDetector.")
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "threshold": self.threshold,
            "eps": self.eps,
        }
        out.write_text(json.dumps(payload), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> OODDetector:
        """Load detector statistics from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            mean=np.array(data["mean"], dtype=np.float32),
            std=np.array(data["std"], dtype=np.float32),
            threshold=float(data["threshold"]),
            eps=float(data.get("eps", 1e-4)),
        )
