"""Phase 7 tests: lung segmentation sanity, cropping, and before/after alignment."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tbxray.eval.mitigation import assert_identical_splits_and_seed, build_before_after_table
from tbxray.segmentation.lung_seg import build_lung_unet, crop_to_lung_bbox


def test_lung_unet_output_shape() -> None:
    """U-Net produces binary-logit mask matching input spatial dimensions."""
    model = build_lung_unet("resnet18", pretrained=False)
    model.eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 1, 64, 64)
    assert torch.isfinite(out).all()


def test_crop_to_lung_bbox_normal_and_fallback() -> None:
    """Bounding-box crop works for valid lung masks and falls back for degenerate masks."""
    gray = np.full((100, 100), 120, dtype=np.uint8)
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:80, 15:85] = 1

    cropped, used_fb = crop_to_lung_bbox(gray, mask, out_size=64)
    assert cropped.shape == (64, 64)
    assert not used_fb

    empty_mask = np.zeros((100, 100), dtype=np.uint8)
    cropped_fb, used_fb_empty = crop_to_lung_bbox(gray, empty_mask, out_size=64)
    assert cropped_fb.shape == (64, 64)
    assert used_fb_empty


def test_before_after_asserts_same_seed_and_splits() -> None:
    """Comparison builder enforces identical seed and evaluation cells."""
    base = {
        "seed": 42,
        "matrix_rows": [
            {
                "model": "resnet18",
                "train_source": "montgomery",
                "test_source": "shenzhen",
                "experiment_type": "cross_dataset",
                "n_test": 100,
                "auroc": 0.60,
                "specificity": 0.27,
                "sensitivity": 0.86,
                "ece": 0.06,
            }
        ],
    }
    mit_ok = {
        "seed": 42,
        "matrix_rows": [
            {
                **base["matrix_rows"][0],
                "auroc": 0.72,
            }
        ],
    }
    df = build_before_after_table(base, mit_ok)
    assert df.loc[0, "auroc_delta"] == pytest.approx(0.12)

    mit_bad = {"seed": 99, "matrix_rows": mit_ok["matrix_rows"]}
    with pytest.raises(AssertionError, match="Seed mismatch"):
        assert_identical_splits_and_seed(base, mit_bad)
