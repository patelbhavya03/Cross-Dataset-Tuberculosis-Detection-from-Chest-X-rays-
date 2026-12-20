"""Evaluation metrics, calibration, threshold selection, and bootstrap CIs.

Includes reference constants for the WHO Target Product Profile (TPP) minimum
TB triage criteria: sensitivity >= 0.90 and specificity >= 0.70.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

WHO_TRIAGE_MIN_SENSITIVITY = 0.90
WHO_TRIAGE_MIN_SPECIFICITY = 0.70


def _validate_arrays(
    y_true: np.ndarray | list[int] | list[float],
    y_prob: np.ndarray | list[float],
) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=np.int64).ravel()
    yp = np.asarray(y_prob, dtype=np.float64).ravel()
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true {yt.shape} vs y_prob {yp.shape}")
    return yt, yp


def _is_binary_present(yt: np.ndarray) -> bool:
    return yt.size > 0 and np.unique(yt).size == 2


def compute_auroc(
    y_true: np.ndarray | list[int] | list[float],
    y_prob: np.ndarray | list[float],
) -> float | None:
    """Return AUROC, or ``None`` for empty or single-class inputs."""
    yt, yp = _validate_arrays(y_true, y_prob)
    if not _is_binary_present(yt):
        return None
    return float(roc_auc_score(yt, yp))


def compute_auprc(
    y_true: np.ndarray | list[int] | list[float],
    y_prob: np.ndarray | list[float],
) -> float | None:
    """Return AUPRC (average precision), or ``None`` for empty/single-class inputs."""
    yt, yp = _validate_arrays(y_true, y_prob)
    if not _is_binary_present(yt):
        return None
    return float(average_precision_score(yt, yp))


def evaluate_at_threshold(
    y_true: np.ndarray | list[int] | list[float],
    y_prob: np.ndarray | list[float],
    threshold: float = 0.5,
) -> dict[str, float | None]:
    """Compute accuracy, sensitivity, specificity, and confusion counts at a threshold."""
    yt, yp = _validate_arrays(y_true, y_prob)
    if yt.size == 0:
        return {"threshold": threshold, "accuracy": None, "sensitivity": None, "specificity": None}

    preds = (yp >= threshold).astype(np.int64)
    tp = int(((preds == 1) & (yt == 1)).sum())
    tn = int(((preds == 0) & (yt == 0)).sum())
    fp = int(((preds == 1) & (yt == 0)).sum())
    fn = int(((preds == 0) & (yt == 1)).sum())

    accuracy = (tp + tn) / yt.size
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else None
    specificity = tn / (tn + fp) if (tn + fp) > 0 else None
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "sensitivity": float(sensitivity) if sensitivity is not None else None,
        "specificity": float(specificity) if specificity is not None else None,
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }


def sensitivity_at_specificity(
    y_true: np.ndarray | list[int] | list[float],
    y_prob: np.ndarray | list[float],
    target_specificity: float = WHO_TRIAGE_MIN_SPECIFICITY,
) -> float | None:
    """Return highest sensitivity achieved with specificity >= ``target_specificity``."""
    yt, yp = _validate_arrays(y_true, y_prob)
    if not _is_binary_present(yt):
        return None
    fpr, tpr, _ = roc_curve(yt, yp)
    spec = 1.0 - fpr
    valid = spec >= target_specificity - 1e-12
    return float(np.max(tpr[valid])) if np.any(valid) else 0.0


def specificity_at_sensitivity(
    y_true: np.ndarray | list[int] | list[float],
    y_prob: np.ndarray | list[float],
    target_sensitivity: float = WHO_TRIAGE_MIN_SENSITIVITY,
) -> float | None:
    """Return highest specificity achieved with sensitivity >= ``target_sensitivity``."""
    yt, yp = _validate_arrays(y_true, y_prob)
    if not _is_binary_present(yt):
        return None
    fpr, tpr, _ = roc_curve(yt, yp)
    spec = 1.0 - fpr
    valid = tpr >= target_sensitivity - 1e-12
    return float(np.max(spec[valid])) if np.any(valid) else 0.0


def select_threshold_youden(
    y_true: np.ndarray | list[int] | list[float],
    y_prob: np.ndarray | list[float],
) -> float:
    """Select threshold maximizing Youden's J (sensitivity + specificity - 1)."""
    yt, yp = _validate_arrays(y_true, y_prob)
    if not _is_binary_present(yt):
        return 0.5
    fpr, tpr, thresholds = roc_curve(yt, yp)
    j = tpr - fpr
    best_idx = int(np.argmax(j))
    thr = float(thresholds[best_idx])
    if not np.isfinite(thr):
        return 0.5
    return float(np.clip(thr, 0.0, 1.0))


def select_threshold_for_sensitivity(
    y_true: np.ndarray | list[int] | list[float],
    y_prob: np.ndarray | list[float],
    target_sensitivity: float = WHO_TRIAGE_MIN_SENSITIVITY,
) -> float:
    """Select highest threshold achieving at least ``target_sensitivity``."""
    yt, yp = _validate_arrays(y_true, y_prob)
    if not _is_binary_present(yt):
        return 0.5
    fpr, tpr, thresholds = roc_curve(yt, yp)
    valid = (tpr >= target_sensitivity - 1e-12) & np.isfinite(thresholds)
    if not np.any(valid):
        return 0.0
    spec = 1.0 - fpr[valid]
    valid_thrs = thresholds[valid]
    best_idx = int(np.argmax(spec))
    return float(np.clip(valid_thrs[best_idx], 0.0, 1.0))


def reliability_curve(
    y_true: np.ndarray | list[int] | list[float],
    y_prob: np.ndarray | list[float],
    n_bins: int = 10,
) -> dict[str, list[float]]:
    """Compute equal-width calibration bins for reliability diagrams and ECE."""
    yt, yp = _validate_arrays(y_true, y_prob)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_conf: list[float] = []
    bin_acc: list[float] = []
    bin_counts: list[float] = []
    bin_centers: list[float] = []

    if yt.size == 0:
        return {"conf": [], "acc": [], "counts": [], "centers": []}

    yp_clipped = np.clip(yp, 0.0, 1.0)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (yp_clipped >= lo) & (yp_clipped <= hi if i == n_bins - 1 else yp_clipped < hi)
        cnt = int(mask.sum())
        bin_counts.append(float(cnt))
        bin_centers.append(float(0.5 * (lo + hi)))
        if cnt > 0:
            bin_conf.append(float(yp_clipped[mask].mean()))
            bin_acc.append(float(yt[mask].mean()))
        else:
            bin_conf.append(float("nan"))
            bin_acc.append(float("nan"))

    return {"conf": bin_conf, "acc": bin_acc, "counts": bin_counts, "centers": bin_centers}


def expected_calibration_error(
    y_true: np.ndarray | list[int] | list[float],
    y_prob: np.ndarray | list[float],
    n_bins: int = 10,
) -> float | None:
    """Compute Expected Calibration Error (ECE) over equal-width bins."""
    yt, yp = _validate_arrays(y_true, y_prob)
    if yt.size == 0:
        return None
    curve = reliability_curve(yt, yp, n_bins=n_bins)
    total = float(yt.size)
    ece = 0.0
    for conf, acc, cnt in zip(curve["conf"], curve["acc"], curve["counts"], strict=True):
        if cnt > 0:
            ece += (cnt / total) * abs(acc - conf)
    return float(ece)


def bootstrap_ci(
    y_true: np.ndarray | list[int] | list[float],
    y_prob: np.ndarray | list[float],
    metric_fn: Callable[[np.ndarray, np.ndarray], float | None],
    *,
    n_boot: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float | int | None]:
    """Compute deterministic percentile bootstrap confidence interval for a metric."""
    yt, yp = _validate_arrays(y_true, y_prob)
    point = metric_fn(yt, yp)
    if yt.size == 0 or point is None or n_boot <= 0:
        return {"point": point, "lower": None, "upper": None, "n_valid": 0}

    rng = np.random.default_rng(seed)
    n = yt.size
    samples: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        val = metric_fn(yt[idx], yp[idx])
        if val is not None and np.isfinite(val):
            samples.append(float(val))

    if not samples:
        return {"point": float(point), "lower": None, "upper": None, "n_valid": 0}

    alpha = (1.0 - confidence) / 2.0
    lower = float(np.quantile(samples, alpha))
    upper = float(np.quantile(samples, 1.0 - alpha))
    return {
        "point": float(point),
        "lower": lower,
        "upper": upper,
        "n_valid": len(samples),
    }


def compute_all_metrics(
    y_true: np.ndarray | list[int] | list[float],
    y_prob: np.ndarray | list[float],
    *,
    threshold: float = 0.5,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute full suite of discrimination, operating-point, and calibration metrics."""
    yt, yp = _validate_arrays(y_true, y_prob)
    op = evaluate_at_threshold(yt, yp, threshold=threshold)
    auroc_ci = bootstrap_ci(yt, yp, compute_auroc, n_boot=n_boot, seed=seed)
    return {
        "n_samples": int(yt.size),
        "auroc": auroc_ci["point"],
        "auroc_ci_lower": auroc_ci["lower"],
        "auroc_ci_upper": auroc_ci["upper"],
        "auprc": compute_auprc(yt, yp),
        "accuracy": op["accuracy"],
        "sensitivity": op["sensitivity"],
        "specificity": op["specificity"],
        "threshold": float(threshold),
        "sens_at_70_spec": sensitivity_at_specificity(yt, yp, WHO_TRIAGE_MIN_SPECIFICITY),
        "spec_at_90_sens": specificity_at_sensitivity(yt, yp, WHO_TRIAGE_MIN_SENSITIVITY),
        "ece": expected_calibration_error(yt, yp, n_bins=10),
    }
