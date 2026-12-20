"""Lung segmentation (U-Net via segmentation-models-pytorch) and lung cropping.

Montgomery County CXR provides manual left and right lung masks. We train a
compact U-Net on Montgomery's *training* split (never using test images), then
use it to segment and tightly crop both Montgomery and Shenzhen X-rays so
non-lung shortcuts (black margins, hospital text, corner markers) are removed.

Honest limit: Shenzhen does not ship with manual lung masks, so cross-hospital
segmentation quality is inspected visually via ``docs/phase7_segmentation_overlay.png``
and guarded by area-fraction sanity bounds.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from tbxray.config import REPO_ROOT, resolve_path
from tbxray.data.transforms import IMAGENET_MEAN, IMAGENET_STD, to_three_channel
from tbxray.models.checkpoint import seed_everything

logger = logging.getLogger(__name__)


def build_lung_unet(encoder_name: str = "resnet18", pretrained: bool = True) -> nn.Module:
    """Create a binary U-Net for lung segmentation."""
    return smp.Unet(
        encoder_name=encoder_name,
        encoder_weights="imagenet" if pretrained else None,
        in_channels=3,
        classes=1,
    )


def load_montgomery_pair_mask(image_path: str | Path, image_size: int = 224) -> np.ndarray | None:
    """Load combined binary left+right manual lung mask for a Montgomery image."""
    stem = Path(image_path).stem
    base = REPO_ROOT / "data" / "raw" / "MontgomerySet" / "ManualMask"
    left_p = base / "leftMask" / f"{stem}.png"
    right_p = base / "rightMask" / f"{stem}.png"
    if not (left_p.is_file() and right_p.is_file()):
        return None
    left = np.asarray(
        Image.open(left_p).convert("L").resize((image_size, image_size), Image.Resampling.NEAREST)
    )
    right = np.asarray(
        Image.open(right_p).convert("L").resize((image_size, image_size), Image.Resampling.NEAREST)
    )
    return ((left > 0) | (right > 0)).astype(np.float32)


class _MontgomeryMaskDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, df: pd.DataFrame, image_size: int = 224) -> None:
        self.rows = []
        self.image_size = image_size
        for _, row in df.iterrows():
            mask = load_montgomery_pair_mask(str(row["image_path"]), image_size=image_size)
            if mask is not None:
                self.rows.append((str(row["image_path"]), mask))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        raw_p, mask = self.rows[idx]
        p = Path(raw_p)
        full = p if p.is_absolute() else REPO_ROOT / p
        with Image.open(full) as img:
            gray = np.asarray(
                img.convert("L").resize(
                    (self.image_size, self.image_size), Image.Resampling.BILINEAR
                ),
                dtype=np.uint8,
            )
        rgb = to_three_channel(gray).astype(np.float32) / 255.0
        rgb = (rgb - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(
            IMAGENET_STD, dtype=np.float32
        )
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1))
        mask_t = torch.from_numpy(mask).unsqueeze(0)
        return tensor, mask_t


def train_lung_unet(
    train_df: pd.DataFrame,
    *,
    checkpoint_path: str | Path = "artifacts/lung_unet_montgomery.pt",
    image_size: int = 224,
    epochs: int = 8,
    batch_size: int = 8,
    lr: float = 1e-3,
    seed: int = 42,
    pretrained: bool = True,
) -> Path:
    """Train a compact U-Net on Montgomery training lung masks and save weights."""
    seed_everything(seed)
    ds = _MontgomeryMaskDataset(train_df, image_size=image_size)
    if len(ds) == 0:
        raise ValueError("No Montgomery mask pairs found for U-Net training.")
    loader = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_lung_unet("resnet18", pretrained=pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    model.train()
    for epoch in range(1, epochs + 1):
        loss_sum = 0.0
        for imgs, masks in loader:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(imgs)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * imgs.size(0)
        logger.info("Lung U-Net epoch %d/%d | loss=%.4f", epoch, epochs, loss_sum / len(ds))

    out = resolve_path(checkpoint_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "image_size": image_size}, out)
    return out


def load_lung_unet(checkpoint_path: str | Path, device: str = "cpu") -> nn.Module:
    """Load trained lung U-Net weights from disk (offline, pretrained=False)."""
    payload = torch.load(resolve_path(checkpoint_path), map_location=device, weights_only=False)
    model = build_lung_unet("resnet18", pretrained=False)
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    return model


@torch.no_grad()
def predict_lung_mask(
    model: nn.Module,
    gray: np.ndarray,
    *,
    threshold: float = 0.5,
    image_size: int = 224,
) -> np.ndarray:
    """Predict a binary uint8 lung mask ``{0, 1}`` matching ``gray.shape``."""
    h, w = gray.shape[:2]
    resized = cv2.resize(gray, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    rgb = to_three_channel(resized).astype(np.float32) / 255.0
    rgb = (rgb - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(
        IMAGENET_STD, dtype=np.float32
    )
    inp = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0)
    device = next(model.parameters()).device
    prob = torch.sigmoid(model(inp.to(device)))[0, 0].cpu().numpy()
    mask = (prob >= threshold).astype(np.uint8)
    if mask.shape != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return mask


def crop_to_lung_bbox(
    gray: np.ndarray,
    mask: np.ndarray,
    *,
    pad_frac: float = 0.08,
    min_area_frac: float = 0.08,
    max_area_frac: float = 0.92,
    out_size: int = 224,
) -> tuple[np.ndarray, bool]:
    """Crop ``gray`` tightly around the predicted lung mask bounding box.

    Falls back to a central 75% crop (``used_fallback=True``) if the mask
    area fraction is outside ``[min_area_frac, max_area_frac]``.
    """
    h, w = gray.shape[:2]
    area_frac = float((mask > 0).mean())
    if area_frac < min_area_frac or area_frac > max_area_frac:
        my, mx = int(round(h * 0.125)), int(round(w * 0.125))
        cropped = gray[my : h - my, mx : w - mx]
        return cv2.resize(cropped, (out_size, out_size), interpolation=cv2.INTER_LINEAR), True

    ys, xs = np.where(mask > 0)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    py = int(round((y1 - y0) * pad_frac))
    px = int(round((x1 - x0) * pad_frac))
    y0, y1 = max(0, y0 - py), min(h, y1 + py)
    x0, x1 = max(0, x0 - px), min(w, x1 + px)

    # Mask outside lungs softly? Keep raw lung box to preserve mediastinal context.
    cropped = gray[y0:y1, x0:x1]
    if cropped.size == 0:
        return cv2.resize(gray, (out_size, out_size), interpolation=cv2.INTER_LINEAR), True
    return cv2.resize(cropped, (out_size, out_size), interpolation=cv2.INTER_LINEAR), False


def save_segmentation_overlay(
    samples: list[dict[str, object]],
    out_path: str | Path = "docs/phase7_segmentation_overlay.png",
) -> Path:
    """Save a visual grid showing original X-ray, predicted mask overlay, and lung crop."""
    out = resolve_path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = len(samples)
    fig, axes = plt.subplots(rows, 3, figsize=(8.5, 2.8 * max(rows, 1)))
    if rows == 1:
        axes = np.array(axes).reshape(1, 3)

    for i, item in enumerate(samples):
        gray = np.asarray(item["gray"])
        mask = np.asarray(item["mask"])
        crop = np.asarray(item["crop"])
        title = str(item["title"])

        axes[i, 0].imshow(gray, cmap="gray")
        axes[i, 0].set_title(f"{title} (original)", fontsize=8.5)
        axes[i, 1].imshow(gray, cmap="gray")
        axes[i, 1].imshow(mask, cmap="winter", alpha=0.35 * (mask > 0))
        axes[i, 1].set_title(f"mask area={mask.mean() * 100:.1f}%", fontsize=8.5)
        axes[i, 2].imshow(crop, cmap="gray")
        axes[i, 2].set_title("lung-cropped", fontsize=8.5)
        for j in range(3):
            axes[i, j].axis("off")

    fig.suptitle("Phase 7 — U-Net Lung Segmentation & Cropping", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
