"""Phase 1 tests: manifest building, validation invariants, and EDA on synthetic fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from tbxray.data.eda import run_eda
from tbxray.data.manifest import MANIFEST_COLUMNS, build_manifest, validate_manifest


def _create_gray_png(path: Path, size: tuple[int, int] = (64, 48), val: int = 128) -> None:
    """Write a small synthetic grayscale PNG image."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size[1], size[0]), val, dtype=np.uint8)
    Image.fromarray(arr, mode="L").save(path)


def _make_synthetic_raw_tree(tmp_path: Path) -> Path:
    """Create a minimal synthetic tree mimicking Montgomery, Shenzhen, and TBX11K."""
    raw = tmp_path / "raw"
    _create_gray_png(raw / "MontgomerySet" / "CXR_png" / "MCUCXR_0001_0.png", (64, 48), 90)
    _create_gray_png(raw / "MontgomerySet" / "CXR_png" / "MCUCXR_0002_1.png", (64, 48), 110)
    _create_gray_png(raw / "ChinaSet_AllFiles" / "CXR_png" / "CHNCXR_0010_0.png", (80, 60), 120)
    _create_gray_png(raw / "ChinaSet_AllFiles" / "CXR_png" / "CHNCXR_0011_1.png", (80, 60), 140)
    _create_gray_png(raw / "TBX11K" / "imgs" / "health" / "h0001.png", (32, 32), 100)
    _create_gray_png(raw / "TBX11K" / "imgs" / "tb" / "t0001.png", (32, 32), 150)
    return raw


def test_build_and_validate_manifest_fixture(tmp_path: Path) -> None:
    """Manifest builder produces valid schema across all three dataset layouts."""
    raw = _make_synthetic_raw_tree(tmp_path)
    out_csv = tmp_path / "manifest.csv"

    df = build_manifest(raw_dir=raw, output_path=out_csv)
    assert list(df.columns) == MANIFEST_COLUMNS
    assert len(df) == 6
    assert out_csv.is_file()

    assert validate_manifest(df, base_dir=tmp_path) == []
    assert set(df["source"]) == {"montgomery", "shenzhen", "tbx11k"}
    assert set(df["label"]) == {0, 1}
    assert "montgomery_0001" in set(df["patient_id"])
    assert "shenzhen_0010" in set(df["patient_id"])
    assert "tbx11k_h0001" in set(df["patient_id"])


def test_validate_manifest_catches_errors(tmp_path: Path) -> None:
    """Validator flags duplicate paths, bad labels, missing source/patient_id, missing files."""
    raw = _make_synthetic_raw_tree(tmp_path)
    df = build_manifest(raw_dir=raw, output_path=None)

    bad = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    bad.loc[0, "label"] = 2
    bad.loc[1, "source"] = ""
    bad.loc[2, "patient_id"] = None
    bad.loc[3, "image_path"] = str(tmp_path / "does_not_exist.png")

    errors = validate_manifest(bad, base_dir=tmp_path)
    joined = " | ".join(errors)
    assert "Duplicate" in joined
    assert "labels" in joined
    assert "source" in joined
    assert "patient_id" in joined
    assert "Missing image files" in joined


def test_eda_runs_on_synthetic_fixture(tmp_path: Path) -> None:
    """EDA script produces summary files and plots from a synthetic manifest."""
    raw = _make_synthetic_raw_tree(tmp_path)
    manifest_csv = tmp_path / "manifest.csv"
    build_manifest(raw_dir=raw, output_path=manifest_csv)

    docs_dir = tmp_path / "docs"
    results_dir = tmp_path / "results"
    summary = run_eda(manifest_csv, docs_dir=docs_dir, results_dir=results_dir)

    assert summary["total_images"] == 6
    assert (results_dir / "eda_summary.json").is_file()
    assert (results_dir / "eda_summary.csv").is_file()
    assert (docs_dir / "eda_label_balance.png").is_file()
    assert (docs_dir / "eda_image_sizes.png").is_file()
    assert (docs_dir / "eda_intensity_histograms.png").is_file()
    assert (docs_dir / "eda_sample_grid_montgomery.png").is_file()
