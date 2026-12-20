"""Compute real Accuracy, Precision, Recall, and F1 Score for the Dashboard.

Evaluates saved checkpoints on the held-out test splits using strictly the
source *validation*-chosen threshold (zero test leakage) and saves
``results/dashboard_metrics.json``.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from tbxray.config import resolve_path
from tbxray.eval.cross_dataset import predict_dataframe
from tbxray.eval.metrics import compute_auroc, expected_calibration_error, select_threshold_youden
from tbxray.models.checkpoint import load_checkpoint

logger = logging.getLogger(__name__)


def _eval_one_pair(
    ckpt_path: str,
    df: pd.DataFrame,
    *,
    train_source: str,
    test_source: str,
    variant: str,
    use_clahe: bool,
) -> dict[str, Any]:
    model, payload = load_checkpoint(resolve_path(ckpt_path), device="cpu")
    val_df = df[(df["source"] == train_source) & (df["split"] == "val")].copy()
    test_df = df[(df["source"] == test_source) & (df["split"] == "test")].copy()

    val_y, val_p = predict_dataframe(model, val_df, image_size=224, use_clahe=use_clahe)
    thr = select_threshold_youden(val_y, val_p)

    yt, yp = predict_dataframe(model, test_df, image_size=224, use_clahe=use_clahe)
    preds = (yp >= thr).astype(int)

    acc = float(accuracy_score(yt, preds))
    prec = float(precision_score(yt, preds, zero_division=0))
    rec = float(recall_score(yt, preds, zero_division=0))
    f1 = float(f1_score(yt, preds, zero_division=0))
    auroc = compute_auroc(yt, yp)
    ece = expected_calibration_error(yt, yp, n_bins=10)

    return {
        "variant": variant,
        "model": str(payload.get("model_name", "resnet18")),
        "train_source": train_source,
        "test_source": test_source,
        "experiment_type": "within_dataset" if train_source == test_source else "cross_dataset",
        "n_test": int(len(yt)),
        "threshold": round(float(thr), 4),
        "val_auroc": round(float(payload.get("val_auroc", 0.0)), 4),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "auroc": round(float(auroc), 4) if auroc is not None else None,
        "ece": round(float(ece), 4) if ece is not None else None,
    }


def main() -> None:
    """Compute and save real Accuracy/Precision/Recall/F1 metrics for all saved checkpoints."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    base_df = pd.read_csv(resolve_path("data/manifests/splits/all_splits_224.csv"))
    crop_df = pd.read_csv(resolve_path("data/manifests/splits/all_splits_224_cropped.csv"))

    rows: list[dict[str, Any]] = []
    configs = [
        (
            "baseline",
            "artifacts/cross_dataset/resnet18_montgomery.pt",
            base_df,
            "montgomery",
            False,
        ),
        ("baseline", "artifacts/cross_dataset/resnet18_shenzhen.pt", base_df, "shenzhen", False),
        (
            "mitigated",
            "artifacts/cross_dataset/resnet18_montgomery_mitigated.pt",
            crop_df,
            "montgomery",
            True,
        ),
        (
            "mitigated",
            "artifacts/cross_dataset/resnet18_shenzhen_mitigated.pt",
            crop_df,
            "shenzhen",
            True,
        ),
    ]
    for variant, ckpt, df, src_a, use_clahe in configs:
        if not resolve_path(ckpt).is_file():
            logger.warning("Skipping missing checkpoint: %s", ckpt)
            continue
        for src_b in ("montgomery", "shenzhen"):
            rec = _eval_one_pair(
                ckpt,
                df,
                train_source=src_a,
                test_source=src_b,
                variant=variant,
                use_clahe=use_clahe,
            )
            rows.append(rec)
            logger.info(
                "%s | %s->%s | acc=%.3f prec=%.3f rec=%.3f f1=%.3f auroc=%.3f",
                variant,
                src_a,
                src_b,
                rec["accuracy"],
                rec["precision"],
                rec["recall"],
                rec["f1"],
                rec["auroc"] or 0.0,
            )

    active = next(
        (
            r
            for r in rows
            if r["variant"] == "mitigated"
            and r["train_source"] == "shenzhen"
            and r["test_source"] == "shenzhen"
        ),
        rows[0] if rows else None,
    )
    payload = {
        "active_model": "resnet18:resnet18_shenzhen_mitigated",
        "headline": active,
        "rows": rows,
    }
    out_path = resolve_path("results/dashboard_metrics.json")
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved %s", out_path)


if __name__ == "__main__":
    main()
