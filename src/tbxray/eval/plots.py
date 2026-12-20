"""Plot helpers for ROC curves, PR curves, and reliability diagrams."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from tbxray.eval.metrics import (
    WHO_TRIAGE_MIN_SENSITIVITY,
    WHO_TRIAGE_MIN_SPECIFICITY,
    compute_auprc,
    compute_auroc,
    expected_calibration_error,
    reliability_curve,
)


def plot_roc_curve(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    out_path: str | Path,
    *,
    title: str = "ROC Curve",
    show_who_target: bool = True,
) -> Path:
    """Save a ROC curve PNG with optional WHO triage target marker (90% sens / 70% spec)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    auc = compute_auroc(yt, yp)

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    if auc is not None:
        fpr, tpr, _ = roc_curve(yt, yp)
        ax.plot(fpr, tpr, color="#0d9488", linewidth=2.2, label=f"Model (AUROC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="#94a3b8", linewidth=1, label="Chance")
    if show_who_target:
        ax.scatter(
            [1.0 - WHO_TRIAGE_MIN_SPECIFICITY],
            [WHO_TRIAGE_MIN_SENSITIVITY],
            color="#e11d48",
            s=65,
            zorder=5,
            label="WHO Triage Min (90% Sens / 70% Spec)",
        )
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_pr_curve(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    out_path: str | Path,
    *,
    title: str = "Precision-Recall Curve",
) -> Path:
    """Save a Precision-Recall curve PNG."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    ap = compute_auprc(yt, yp)

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    if ap is not None:
        prec, rec, _ = precision_recall_curve(yt, yp)
        ax.plot(rec, prec, color="#0d9488", linewidth=2.2, label=f"Model (AUPRC={ap:.3f})")
    ax.set_xlabel("Recall (Sensitivity)")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_reliability_diagram(
    y_true: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    out_path: str | Path,
    *,
    title: str = "Reliability Diagram",
    n_bins: int = 10,
) -> Path:
    """Save a calibration reliability diagram PNG with ECE in the legend."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    curve = reliability_curve(y_true, y_prob, n_bins=n_bins)
    ece = expected_calibration_error(y_true, y_prob, n_bins=n_bins)

    confs = [c for c, cnt in zip(curve["conf"], curve["counts"], strict=True) if cnt > 0]
    accs = [a for a, cnt in zip(curve["acc"], curve["counts"], strict=True) if cnt > 0]

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.plot([0, 1], [0, 1], "--", color="#94a3b8", linewidth=1, label="Perfect calibration")
    if confs:
        label = f"Model (ECE={ece:.3f})" if ece is not None else "Model"
        ax.plot(confs, accs, "o-", color="#0d9488", linewidth=2.0, label=label)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Positive Fraction")
    ax.set_title(title)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
