"""Image preprocessing and augmentation transforms for chest X-rays.

Horizontal and vertical flips are intentionally excluded from training
augmentations because flipping swaps anatomical laterality (e.g., heart
position and costophrenic markers).
"""

from __future__ import annotations

import albumentations as albu
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def apply_clahe(
    gray: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization to a grayscale image."""
    if gray.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image for CLAHE, got shape {gray.shape}")
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray.astype(np.uint8, copy=False))


def to_three_channel(gray: np.ndarray) -> np.ndarray:
    """Convert a 2D grayscale image (H, W) into a 3-channel RGB image (H, W, 3)."""
    if gray.ndim == 2:
        return np.stack([gray, gray, gray], axis=-1)
    if gray.ndim == 3 and gray.shape[2] == 1:
        return np.repeat(gray, 3, axis=2)
    if gray.ndim == 3 and gray.shape[2] == 3:
        return gray
    raise ValueError(f"Unexpected image shape: {gray.shape}")


def build_transforms(
    image_size: int = 224,
    is_train: bool = False,
    strong_aug: bool = False,
) -> albu.Compose:
    """Build an albumentations transform pipeline for chest X-rays.

    Args:
        image_size: Target square output size (H = W = image_size).
        is_train: If True, include anatomy-preserving training augmentations.
        strong_aug: If True (and ``is_train``), apply stronger intensity/blur/erasing
            augmentations used in Phase 7 mitigation experiments.

    Returns:
        Configured ``albumentations.Compose`` transform returning a float32 tensor
        of shape ``(3, image_size, image_size)``.
    """
    ops: list[albu.BasicTransform] = []

    if is_train:
        crop_scale = (0.80, 1.0) if strong_aug else (0.90, 1.0)
        ops.extend(
            [
                albu.RandomResizedCrop(
                    size=(image_size, image_size),
                    scale=crop_scale,
                    ratio=(0.9, 1.1),
                    p=0.7,
                ),
                albu.Resize(height=image_size, width=image_size),
                albu.Rotate(limit=10 if strong_aug else 7, border_mode=cv2.BORDER_CONSTANT, p=0.5),
                albu.RandomBrightnessContrast(
                    brightness_limit=0.25 if strong_aug else 0.15,
                    contrast_limit=0.25 if strong_aug else 0.15,
                    p=0.6,
                ),
                albu.OneOf(
                    [
                        albu.GaussianBlur(blur_limit=(3, 5), p=1.0),
                        albu.GaussNoise(
                            var_limit=(10.0, 50.0) if strong_aug else (5.0, 25.0),
                            p=1.0,
                        ),
                    ],
                    p=0.35 if strong_aug else 0.25,
                ),
            ]
        )
        if strong_aug:
            hole_max = max(8, image_size // 10)
            ops.append(
                albu.CoarseDropout(
                    num_holes_range=(1, 6),
                    hole_height_range=(8, hole_max),
                    hole_width_range=(8, hole_max),
                    fill_value=0,
                    p=0.4,
                )
            )
    else:
        ops.append(albu.Resize(height=image_size, width=image_size))

    ops.extend(
        [
            albu.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )
    return albu.Compose(ops)


def denormalize_tensor(tensor: torch.Tensor) -> np.ndarray:
    """Convert a normalized ``(3, H, W)`` tensor back to uint8 ``(H, W, 3)`` for display."""
    arr = tensor.detach().cpu().numpy().transpose(1, 2, 0)
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    arr = np.clip((arr * std + mean) * 255.0, 0, 255).astype(np.uint8)
    return arr
