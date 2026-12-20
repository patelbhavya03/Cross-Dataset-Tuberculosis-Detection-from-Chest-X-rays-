"""Phase 6 tests: Grad-CAM shape/range, outside-lung metric, and shortcut probes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from tbxray.explain.gradcam import attention_outside_mask, compute_gradcam_map, overlay_gradcam
from tbxray.explain.shortcuts import (
    apply_spatial_probe,
    run_source_classifier,
    run_tb_probe_on_dataframe,
)
from tbxray.models.factory import build_model


def _make_shortcut_fixture(tmp_path: Path) -> pd.DataFrame:
    """Create a tiny 2-source fixture with border brightness encoding source."""
    img_dir = tmp_path / "imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for source, border_val in (("src_a", 0), ("src_b", 240)):
        for split, n in (("train", 4), ("test", 2)):
            for i in range(n):
                label = i % 2
                arr = np.full((64, 64), border_val, dtype=np.uint8)
                arr[12:52, 12:52] = 60 if label == 0 else 180
                p = img_dir / f"{source}_{split}_{i}.png"
                Image.fromarray(arr, mode="L").save(p)
                rows.append(
                    {
                        "image_path": str(p),
                        "label": label,
                        "source": source,
                        "patient_id": f"{source}_{split}_{i}",
                        "width": 64,
                        "height": 64,
                        "split": split,
                    }
                )
    return pd.DataFrame(rows)


def test_gradcam_shape_range_and_overlay() -> None:
    """Grad-CAM returns (H, W) in [0, 1] and overlay matches RGB uint8 shape."""
    model = build_model("resnet18", pretrained=False, num_classes=1)
    x = torch.randn(3, 64, 64)
    cam = compute_gradcam_map(model, x)
    assert cam.shape == (64, 64)
    assert cam.dtype == np.float32
    assert float(cam.min()) >= 0.0
    assert float(cam.max()) <= 1.0

    rgb = np.full((64, 64, 3), 128, dtype=np.uint8)
    overlay = overlay_gradcam(rgb, cam, alpha=0.45)
    assert overlay.shape == (64, 64, 3)
    assert overlay.dtype == np.uint8

    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:48, 16:48] = 1
    outside = attention_outside_mask(cam, mask)
    assert 0.0 <= outside <= 1.0


def test_spatial_probes_and_source_classifier(tmp_path: Path) -> None:
    """Spatial probe masks behave properly; source classifier and TB probes run end to end."""
    gray = np.full((64, 64), 100, dtype=np.uint8)
    assert np.array_equal(apply_spatial_probe(gray, "full"), gray)
    b_masked = apply_spatial_probe(gray, "border_masked", border_frac=0.15)
    assert b_masked[0, 0] == 0 and b_masked[32, 32] == 100
    b_only = apply_spatial_probe(gray, "border_only", border_frac=0.15)
    assert b_only[0, 0] == 100 and b_only[32, 32] == 0

    df = _make_shortcut_fixture(tmp_path)
    src_res = run_source_classifier(df, base_dir=tmp_path)
    assert src_res["full"]["accuracy"] == 1.0
    assert src_res["border_only"]["accuracy"] == 1.0

    model = build_model("resnet18", pretrained=False, num_classes=1)
    probe_rows = run_tb_probe_on_dataframe(
        model, df[df["split"] == "test"], image_size=64, base_dir=tmp_path
    )
    assert [r["probe_mode"] for r in probe_rows] == ["full", "border_masked", "border_only"]
