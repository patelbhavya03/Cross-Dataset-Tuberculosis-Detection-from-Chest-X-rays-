"""Reproducibility seeding and model checkpoint save/load utilities."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from tbxray.models.factory import build_model


def seed_everything(seed: int = 42) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_checkpoint(
    model: nn.Module,
    path: str | Path,
    *,
    model_name: str,
    epoch: int,
    val_auroc: float,
    config: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> Path:
    """Save model weights and training metadata to disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_name": model_name,
        "epoch": epoch,
        "val_auroc": float(val_auroc),
        "config": config,
        "state_dict": model.state_dict(),
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, out)
    return out


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Restore a model and metadata dict from a checkpoint file.

    Always instantiates the architecture with ``pretrained=False`` before
    loading the saved ``state_dict`` so no network download is needed.
    """
    ckpt_path = Path(path)
    payload: dict[str, Any] = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_name = str(payload["model_name"])
    cfg = payload.get("config", {})
    drop_rate = float(cfg.get("model", {}).get("drop_rate", 0.2))
    model = build_model(model_name, pretrained=False, num_classes=1, drop_rate=drop_rate)
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload
