"""Grad-CAM explainability wrapper and outside-lung attention quantification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget


def get_target_layer(model: nn.Module) -> nn.Module:
    """Resolve the last convolutional/feature layer suitable for Grad-CAM."""
    if hasattr(model, "layer4"):
        return model.layer4[-1]  # type: ignore[index,no-any-return]
    if hasattr(model, "features"):
        return model.features[-1]  # type: ignore[index,no-any-return]
    if hasattr(model, "conv_head"):
        return model.conv_head  # type: ignore[return-value]
    if hasattr(model, "stages"):
        return model.stages[-1]  # type: ignore[index,no-any-return]
    for module in reversed(list(model.modules())):
        if isinstance(module, nn.Conv2d):
            return module
    raise ValueError("Could not locate a convolutional target layer for Grad-CAM.")


def compute_gradcam_map(
    model: nn.Module,
    image_tensor: torch.Tensor,
    *,
    target_layer: nn.Module | None = None,
) -> np.ndarray:
    """Compute a normalized ``[0, 1]`` Grad-CAM heatmap for one ``(3, H, W)`` image.

    Args:
        model: Classification model returning a single logit ``(B, 1)``.
        image_tensor: Normalized input tensor of shape ``(3, H, W)`` or ``(1, 3, H, W)``.
        target_layer: Optional explicit layer; auto-resolved if omitted.

    Returns:
        2D ``float32`` array of shape ``(H, W)`` with values in ``[0.0, 1.0]``.
    """
    model.eval()
    device = next(model.parameters()).device
    inp = image_tensor.unsqueeze(0) if image_tensor.ndim == 3 else image_tensor
    inp = inp.to(device).float()

    layer = target_layer if target_layer is not None else get_target_layer(model)
    with GradCAM(model=model, target_layers=[layer]) as cam:
        targets = [ClassifierOutputTarget(0)]
        grayscale_cam = cam(input_tensor=inp, targets=targets)[0]

    arr = np.asarray(grayscale_cam, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(arr, 0.0, 1.0)


def overlay_gradcam(
    rgb_image: np.ndarray,
    cam_map: np.ndarray,
    *,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend a ``[0, 1]`` Grad-CAM heatmap onto a uint8 RGB image ``(H, W, 3)``."""
    h, w = rgb_image.shape[:2]
    cam_resized = cv2.resize(cam_map, (w, h)) if cam_map.shape[:2] != (h, w) else cam_map
    heat_bgr = cv2.applyColorMap(np.uint8(np.clip(cam_resized, 0, 1) * 255), cv2.COLORMAP_JET)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * rgb_image.astype(np.float32) + alpha * heat_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def attention_outside_mask(cam_map: np.ndarray, lung_mask: np.ndarray) -> float:
    """Return fraction of total Grad-CAM activation energy outside ``lung_mask``.

    ``lung_mask`` is treated as foreground where values > 0.
    """
    cam = np.maximum(np.asarray(cam_map, dtype=np.float64), 0.0)
    total = float(cam.sum())
    if total <= 1e-12:
        return 0.0
    mask = np.asarray(lung_mask) > 0
    if mask.shape != cam.shape:
        mask = cv2.resize(mask.astype(np.uint8), (cam.shape[1], cam.shape[0])) > 0
    outside = float(cam[~mask].sum())
    return float(np.clip(outside / total, 0.0, 1.0))


def save_gradcam_grid(
    samples: list[dict[str, Any]],
    out_path: str | Path,
    *,
    title: str = "Grad-CAM Explanations",
) -> Path:
    """Save a grid of Grad-CAM overlays with ground-truth, probability, and title."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = max(len(samples), 1)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 3.2 * rows))
    axes_flat = np.array(axes).reshape(-1)
    for idx, ax in enumerate(axes_flat):
        ax.axis("off")
        if idx < len(samples):
            item = samples[idx]
            ax.imshow(item["overlay"])
            ax.set_title(item["title"], fontsize=8.5)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
