"""Phase 5 tests: cross-dataset schema validation, anti-leakage, and reproducibility."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from tbxray.eval.cross_dataset import (
    assert_no_test_leakage,
    run_cross_dataset_experiments,
    validate_results_schema,
)


def _make_two_source_fixture(tmp_path: Path) -> pd.DataFrame:
    """Create a tiny synthetic 2-source split table for fast cross-dataset tests."""
    img_dir = tmp_path / "imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    rows: list[dict[str, object]] = []

    for source, shift in (("src_a", 0), ("src_b", 25)):
        for split, n_per_class in (("train", 3), ("val", 2), ("test", 2)):
            for label in (0, 1):
                for i in range(n_per_class):
                    base = (70 if label == 0 else 170) + shift
                    arr = np.clip(base + rng.normal(0, 10, (48, 48)), 0, 255).astype(np.uint8)
                    p = img_dir / f"{source}_{split}_{label}_{i}.png"
                    Image.fromarray(arr, mode="L").save(p)
                    rows.append(
                        {
                            "image_path": str(p),
                            "label": label,
                            "source": source,
                            "patient_id": f"{source}_{split}_{label}_{i}",
                            "width": 48,
                            "height": 48,
                            "split": split,
                        }
                    )
    return pd.DataFrame(rows)


def _tiny_cfg(seed: int = 42) -> dict[str, object]:
    return {
        "seed": seed,
        "image_size": 48,
        "models": ["resnet18"],
        "data": {"use_clahe": False, "strong_aug": False},
        "model": {"pretrained": False, "drop_rate": 0.0},
        "train": {
            "batch_size": 4,
            "epochs": 1,
            "lr": 1e-3,
            "scheduler": "cosine",
            "loss": "bce",
            "early_stopping_patience": 2,
            "amp": False,
            "device": "cpu",
        },
        "eval": {"bootstrap_samples": 30},
    }


def test_anti_leakage_assertion_catches_test_rows() -> None:
    """assert_no_test_leakage raises AssertionError if test data appears in train/val."""
    train = pd.DataFrame({"patient_id": ["p1"], "split": ["train"]})
    val = pd.DataFrame({"patient_id": ["p2"], "split": ["val"]})
    test = pd.DataFrame({"patient_id": ["p3"], "split": ["test"]})
    assert_no_test_leakage(train, val, test)

    leaked_train = pd.DataFrame({"patient_id": ["p3"], "split": ["test"]})
    with pytest.raises(AssertionError, match="leakage"):
        assert_no_test_leakage(leaked_train, val, test)

    overlap_test = pd.DataFrame({"patient_id": ["p1"], "split": ["test"]})
    with pytest.raises(AssertionError, match="overlap"):
        assert_no_test_leakage(train, val, overlap_test)


def test_cross_dataset_runner_schema_and_reproducibility(tmp_path: Path) -> None:
    """Runner produces schema-valid outputs and identical metrics for the same seed."""
    df = _make_two_source_fixture(tmp_path)
    res1 = run_cross_dataset_experiments(
        df,
        _tiny_cfg(seed=42),
        output_dir=tmp_path / "r1",
        artifacts_dir=tmp_path / "a1",
        base_dir=tmp_path,
        synthetic=True,
    )
    res2 = run_cross_dataset_experiments(
        df,
        _tiny_cfg(seed=42),
        output_dir=tmp_path / "r2",
        artifacts_dir=tmp_path / "a2",
        base_dir=tmp_path,
        synthetic=True,
    )

    assert validate_results_schema(res1) == []
    assert len(res1["matrix_rows"]) == 4  # 2x2
    assert len(res1["lodo_rows"]) == 2
    assert (tmp_path / "r1" / "cross_dataset_results.json").is_file()
    assert (tmp_path / "r1" / "cross_dataset_matrix.csv").is_file()
    assert (tmp_path / "r1" / "threshold_shift.csv").is_file()

    for r1, r2 in zip(res1["matrix_rows"], res2["matrix_rows"], strict=True):
        assert r1["auroc"] == pytest.approx(r2["auroc"], abs=1e-4)
        assert r1["threshold"] == pytest.approx(r2["threshold"], abs=1e-4)
