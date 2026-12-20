"""Phase 4 tests: metrics vs scikit-learn, bootstrap CIs, edge cases, and plots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from tbxray.eval.metrics import (
    bootstrap_ci,
    compute_all_metrics,
    compute_auprc,
    compute_auroc,
    evaluate_at_threshold,
    expected_calibration_error,
    select_threshold_for_sensitivity,
    select_threshold_youden,
    sensitivity_at_specificity,
    specificity_at_sensitivity,
)
from tbxray.eval.plots import plot_pr_curve, plot_reliability_diagram, plot_roc_curve


def test_metrics_match_sklearn_and_hand_computed() -> None:
    """Core metrics match scikit-learn and hand-computed confusion counts."""
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.4, 0.6, 0.35, 0.7, 0.85, 0.95])

    assert compute_auroc(y_true, y_prob) == pytest.approx(roc_auc_score(y_true, y_prob))
    assert compute_auprc(y_true, y_prob) == pytest.approx(average_precision_score(y_true, y_prob))

    op = evaluate_at_threshold(y_true, y_prob, threshold=0.5)
    # TP=3 (0.7,0.85,0.95), FN=1 (0.35), TN=3 (0.1,0.2,0.4), FP=1 (0.6)
    assert op["accuracy"] == pytest.approx(0.75)
    assert op["sensitivity"] == pytest.approx(0.75)
    assert op["specificity"] == pytest.approx(0.75)


def test_fixed_operating_points_and_thresholds() -> None:
    """Operating-point metrics and threshold selectors behave sensibly on separable data."""
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.05, 0.15, 0.25, 0.35, 0.65, 0.75, 0.85, 0.95])

    assert sensitivity_at_specificity(y_true, y_prob, 0.70) == pytest.approx(1.0)
    assert specificity_at_sensitivity(y_true, y_prob, 0.90) == pytest.approx(1.0)

    thr_youden = select_threshold_youden(y_true, y_prob)
    thr_sens = select_threshold_for_sensitivity(y_true, y_prob, 0.90)
    assert 0.35 < thr_youden <= 0.65
    assert 0.35 < thr_sens <= 0.65


def test_bootstrap_ci_contains_point_and_is_reproducible() -> None:
    """Bootstrap CI contains the point estimate and is deterministic for a given seed."""
    rng = np.random.default_rng(0)
    y_true = np.array([0] * 40 + [1] * 40)
    y_prob = np.concatenate([rng.uniform(0.0, 0.65, 40), rng.uniform(0.35, 1.0, 40)])

    ci1 = bootstrap_ci(y_true, y_prob, compute_auroc, n_boot=200, seed=42)
    ci2 = bootstrap_ci(y_true, y_prob, compute_auroc, n_boot=200, seed=42)

    assert ci1 == ci2
    assert ci1["lower"] is not None and ci1["upper"] is not None and ci1["point"] is not None
    assert ci1["lower"] <= ci1["point"] <= ci1["upper"]


def test_edge_cases_single_class_ties_empty() -> None:
    """Edge cases (empty, single-class, ties) return safe values without crashing."""
    assert compute_auroc([], []) is None
    assert compute_auprc([], []) is None
    assert expected_calibration_error([], []) is None
    assert evaluate_at_threshold([], [], 0.5)["accuracy"] is None

    # Single class
    assert compute_auroc([1, 1, 1], [0.2, 0.5, 0.9]) is None
    assert sensitivity_at_specificity([0, 0, 0], [0.1, 0.2, 0.3]) is None
    assert specificity_at_sensitivity([1, 1, 1], [0.1, 0.2, 0.3]) is None

    # All ties
    assert compute_auroc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    summary = compute_all_metrics([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5], n_boot=50, seed=1)
    assert summary["auroc"] == pytest.approx(0.5)


def test_calibration_ece_range() -> None:
    """ECE is 0.0 for perfectly calibrated binary predictions and bounded in [0, 1]."""
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.0, 0.0, 1.0, 1.0])
    assert expected_calibration_error(y_true, y_prob, n_bins=5) == pytest.approx(0.0)

    y_bad = np.array([1.0, 1.0, 0.0, 0.0])
    assert expected_calibration_error(y_true, y_bad, n_bins=5) == pytest.approx(1.0)


def test_plot_helpers_write_pngs(tmp_path: Path) -> None:
    """ROC, PR, and reliability diagram helpers produce PNG files."""
    y_true = [0, 0, 0, 1, 1, 1]
    y_prob = [0.1, 0.3, 0.4, 0.6, 0.8, 0.9]

    assert plot_roc_curve(y_true, y_prob, tmp_path / "roc.png").is_file()
    assert plot_pr_curve(y_true, y_prob, tmp_path / "pr.png").is_file()
    assert plot_reliability_diagram(y_true, y_prob, tmp_path / "cal.png").is_file()
