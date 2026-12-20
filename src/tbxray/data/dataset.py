"""PyTorch Dataset driven by the unified TB chest X-ray manifest."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from tbxray.config import REPO_ROOT, resolve_path
from tbxray.data.transforms import (
    apply_clahe,
    build_transforms,
    denormalize_tensor,
    to_three_channel,
)


class TBXrayDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Manifest-driven PyTorch dataset for binary TB detection.

    Each sample returns ``(image_tensor, label_tensor)`` where:
    - ``image_tensor`` has shape ``(3, H, W)`` and dtype ``torch.float32``
    - ``label_tensor`` is a scalar ``torch.float32`` in ``{0.0, 1.0}``
    """

    def __init__(
        self,
        manifest: pd.DataFrame | str | Path,
        transform: Callable[..., dict[str, Any]] | None = None,
        use_clahe: bool = False,
        image_size: int = 224,
        base_dir: str | Path | None = None,
        return_meta: bool = False,
    ) -> None:
        if isinstance(manifest, str | Path):
            self.df = pd.read_csv(resolve_path(manifest)).reset_index(drop=True)
        else:
            self.df = manifest.reset_index(drop=True)

        self.transform = transform if transform is not None else build_transforms(image_size, False)
        self.use_clahe = use_clahe
        self.base_dir = resolve_path(base_dir) if base_dir is not None else REPO_ROOT
        self.return_meta = return_meta

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_image_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        return p if p.is_absolute() else self.base_dir / p

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        row = self.df.iloc[idx]
        img_path = self._resolve_image_path(str(row["image_path"]))
        with Image.open(img_path) as img:
            gray = np.asarray(img.convert("L"), dtype=np.uint8)

        if self.use_clahe:
            gray = apply_clahe(gray)

        rgb = to_three_channel(gray)
        image_tensor: torch.Tensor = self.transform(image=rgb)["image"].to(torch.float32)
        label_tensor = torch.tensor(float(row["label"]), dtype=torch.float32)

        if self.return_meta:
            meta = {
                "image_path": str(row["image_path"]),
                "source": str(row["source"]),
                "patient_id": str(row["patient_id"]),
            }
            return image_tensor, label_tensor, meta
        return image_tensor, label_tensor


def save_batch_grid(
    dataset: TBXrayDataset,
    out_path: str | Path = "docs/phase2_batch_grid.png",
    num_samples: int = 8,
    seed: int = 42,
) -> Path:
    """Save a visual grid of a single preprocessed batch to disk."""
    out = resolve_path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    generator = torch.Generator().manual_seed(seed)
    n = min(num_samples, len(dataset))
    loader = DataLoader(dataset, batch_size=n, shuffle=True, generator=generator)
    images, labels = next(iter(loader))

    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.8 * cols, 2.9 * rows))
    axes_flat = np.array(axes).reshape(-1)
    for i, ax in enumerate(axes_flat):
        ax.axis("off")
        if i < len(images):
            ax.imshow(denormalize_tensor(images[i]))
            lbl = "TB (1)" if float(labels[i]) >= 0.5 else "Normal (0)"
            ax.set_title(lbl, fontsize=9)
    fig.suptitle(f"Preprocessed Batch Sample (n={n}, CLAHE={dataset.use_clahe})", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
