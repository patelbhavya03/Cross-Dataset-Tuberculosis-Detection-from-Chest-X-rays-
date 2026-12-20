"""Phase 2 tests: transforms, Dataset, and patient-level stratified splits."""

from __future__ import annotations

from pathlib import Path

import albumentations as albu
import numpy as np
import pandas as pd
import torch
from PIL import Image

from tbxray.data.dataset import TBXrayDataset, save_batch_grid
from tbxray.data.splits import check_no_patient_leakage, create_splits
from tbxray.data.transforms import apply_clahe, build_transforms


def _make_fixture_manifest(tmp_path: Path, n_patients: int = 20) -> pd.DataFrame:
    """Create a tiny synthetic manifest with multi-image patients across 2 sources."""
    rows: list[dict[str, object]] = []
    img_dir = tmp_path / "imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    for source in ("montgomery", "shenzhen"):
        for pid_idx in range(n_patients):
            label = pid_idx % 2
            pid = f"{source}_{pid_idx:04d}"
            # 2 images per patient to verify grouping prevents leakage
            for view_idx in range(2):
                img_path = img_dir / f"{pid}_v{view_idx}.png"
                val = 80 + pid_idx * 5 + view_idx * 10
                arr = np.full((48, 64), min(val, 250), dtype=np.uint8)
                Image.fromarray(arr, mode="L").save(img_path)
                rows.append(
                    {
                        "image_path": str(img_path),
                        "label": label,
                        "source": source,
                        "patient_id": pid,
                        "width": 64,
                        "height": 48,
                    }
                )
    return pd.DataFrame(rows)


def test_splits_have_no_patient_leakage(tmp_path: Path) -> None:
    """No patient appears in more than one split, even with multiple images per patient."""
    df = _make_fixture_manifest(tmp_path, n_patients=20)
    splits = create_splits(df, output_dir=tmp_path / "splits", seed=42)
    check_no_patient_leakage(splits)
    assert set(splits["split"]) == {"train", "val", "test"}
    assert (tmp_path / "splits" / "montgomery_splits.csv").is_file()
    assert (tmp_path / "splits" / "shenzhen_splits.csv").is_file()
    assert (tmp_path / "splits" / "all_splits.csv").is_file()


def test_splits_are_deterministic_by_seed(tmp_path: Path) -> None:
    """Same seed produces identical splits; different seeds differ."""
    df = _make_fixture_manifest(tmp_path, n_patients=20)
    s1 = create_splits(df, output_dir=None, seed=42)
    s2 = create_splits(df, output_dir=None, seed=42)
    s3 = create_splits(df, output_dir=None, seed=99)

    assert s1["split"].tolist() == s2["split"].tolist()
    assert s1["split"].tolist() != s3["split"].tolist()


def test_dataset_tensor_shape_dtype_and_labels(tmp_path: Path) -> None:
    """Dataset returns float32 (3, H, W) image tensors and valid float32 labels."""
    df = _make_fixture_manifest(tmp_path, n_patients=4)
    ds = TBXrayDataset(df, image_size=64, use_clahe=True, base_dir=tmp_path)
    assert len(ds) == len(df)

    x, y = ds[0]
    assert isinstance(x, torch.Tensor)
    assert x.shape == (3, 64, 64)
    assert x.dtype == torch.float32
    assert torch.isfinite(x).all()
    assert y.dtype == torch.float32
    assert float(y) in {0.0, 1.0}


def test_train_transforms_exclude_flips() -> None:
    """Training transforms must not include horizontal or vertical flips."""
    tf = build_transforms(image_size=64, is_train=True, strong_aug=True)
    for t in tf.transforms:
        assert not isinstance(t, albu.HorizontalFlip | albu.VerticalFlip | albu.Flip)


def test_clahe_and_batch_grid(tmp_path: Path) -> None:
    """CLAHE preserves shape/dtype and batch visualization writes a PNG."""
    gray = np.arange(64 * 64, dtype=np.uint8).reshape(64, 64)
    out = apply_clahe(gray)
    assert out.shape == gray.shape
    assert out.dtype == np.uint8

    df = _make_fixture_manifest(tmp_path, n_patients=4)
    ds = TBXrayDataset(
        df,
        transform=build_transforms(image_size=64, is_train=True),
        use_clahe=True,
        base_dir=tmp_path,
    )
    grid = save_batch_grid(ds, out_path=tmp_path / "grid.png", num_samples=4)
    assert grid.is_file()
