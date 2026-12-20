"""Train a combined Montgomery + Shenzhen lung-cropped model for higher accuracy.

Strictly obeys patient-level splits and zero test leakage:
- Train: ``split == "train"`` across both sources (n=559)
- Val: ``split == "val"`` across both sources (n=120) — checkpoint & threshold selection ONLY
- Test: ``split == "test"`` across both sources (n=121) — final honest evaluation ONLY
"""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from tbxray.config import resolve_path
from tbxray.eval.cross_dataset import assert_no_test_leakage, predict_dataframe
from tbxray.eval.metrics import compute_auroc, expected_calibration_error, select_threshold_youden
from tbxray.models.checkpoint import load_checkpoint
from tbxray.models.train import fit_from_dataframes

logger = logging.getLogger(__name__)


def _eval_subset(
    model: Any,
    df: pd.DataFrame,
    *,
    threshold: float,
    use_clahe: bool,
    image_size: int,
    label: str,
) -> dict[str, Any]:
    yt, yp = predict_dataframe(model, df, image_size=image_size, use_clahe=use_clahe)
    preds = (yp >= threshold).astype(int)
    acc = float(accuracy_score(yt, preds))
    prec = float(precision_score(yt, preds, zero_division=0))
    rec = float(recall_score(yt, preds, zero_division=0))
    f1 = float(f1_score(yt, preds, zero_division=0))
    auroc = compute_auroc(yt, yp)
    ece = expected_calibration_error(yt, yp, n_bins=10)
    rec_dict = {
        "variant": "combined_cropped",
        "model": "resnet18",
        "train_source": "combined",
        "test_source": label,
        "experiment_type": "combined_heldout",
        "n_test": int(len(yt)),
        "threshold": round(float(threshold), 4),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "auroc": round(float(auroc), 4) if auroc is not None else None,
        "ece": round(float(ece), 4) if ece is not None else None,
    }
    logger.info(
        "TEST [%s] n=%d | acc=%.4f prec=%.4f rec=%.4f f1=%.4f auroc=%.4f ece=%.4f (thr=%.4f)",
        label,
        len(yt),
        acc,
        prec,
        rec,
        f1,
        auroc or 0.0,
        ece or 0.0,
        threshold,
    )
    return rec_dict


def main() -> None:
    """Train and evaluate the combined Montgomery + Shenzhen model."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Train combined TB CXR model")
    parser.add_argument("--splits-csv", default="data/manifests/splits/all_splits_224_cropped.csv")
    parser.add_argument("--model", default="resnet18")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-clahe", action="store_true", default=True)
    parser.add_argument("--strong-aug", action="store_true", default=False)
    parser.add_argument(
        "--checkpoint", default="artifacts/cross_dataset/resnet18_combined_cropped.pt"
    )
    args = parser.parse_args()

    df = pd.read_csv(resolve_path(args.splits_csv))
    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()
    test_df = df[df["split"] == "test"].copy()
    assert_no_test_leakage(train_df, val_df, test_df)

    logger.info(
        "Combined splits | train=%d | val=%d | test=%d (zero patient/test leakage verified)",
        len(train_df),
        len(val_df),
        len(test_df),
    )

    cfg: dict[str, Any] = {
        "run_name": f"{args.model}_combined_cropped",
        "seed": args.seed,
        "image_size": 224,
        "data": {"use_clahe": bool(args.use_clahe), "strong_aug": bool(args.strong_aug)},
        "model": {"name": args.model, "pretrained": True, "drop_rate": 0.2},
        "train": {
            "batch_size": 16,
            "epochs": args.epochs,
            "lr": args.lr,
            "weight_decay": 1e-4,
            "grad_clip": 1.0,
            "scheduler": "cosine",
            "loss": "bce",
            "early_stopping_patience": 4,
            "amp": False,
            "device": "cpu",
        },
    }

    train_res = fit_from_dataframes(
        train_df,
        val_df,
        cfg,
        checkpoint_path=args.checkpoint,
        log_mlflow=False,
    )
    logger.info(
        "Finished training | best_val_auroc=%.4f (epoch %d)",
        train_res["best_val_auroc"],
        train_res["best_epoch"],
    )

    model, _ = load_checkpoint(resolve_path(args.checkpoint), device="cpu")
    val_y, val_p = predict_dataframe(model, val_df, image_size=224, use_clahe=args.use_clahe)

    # Select threshold strictly on validation split using Youden's J
    val_thr = select_threshold_youden(val_y, val_p)
    val_acc = float(accuracy_score(val_y, (val_p >= val_thr).astype(int)))
    logger.info("Validation Youden threshold=%.4f (val_acc=%.4f)", val_thr, val_acc)

    combined_metrics = _eval_subset(
        model,
        test_df,
        threshold=val_thr,
        use_clahe=args.use_clahe,
        image_size=224,
        label="combined",
    )
    sz_metrics = _eval_subset(
        model,
        test_df[test_df["source"] == "shenzhen"].copy(),
        threshold=val_thr,
        use_clahe=args.use_clahe,
        image_size=224,
        label="shenzhen",
    )
    mc_metrics = _eval_subset(
        model,
        test_df[test_df["source"] == "montgomery"].copy(),
        threshold=val_thr,
        use_clahe=args.use_clahe,
        image_size=224,
        label="montgomery",
    )

    # Also log 0.50 default threshold purely for reference
    preds_05 = (
        predict_dataframe(model, test_df, image_size=224, use_clahe=args.use_clahe)[1] >= 0.5
    ).astype(int)
    logger.info(
        "Combined test accuracy at default 0.50 threshold: %.4f",
        float(accuracy_score(test_df["label"].to_numpy(dtype=np.int64), preds_05)),
    )

    out_json = {
        "checkpoint": args.checkpoint,
        "seed": args.seed,
        "epochs": args.epochs,
        "best_val_auroc": round(float(train_res["best_val_auroc"]), 4),
        "best_epoch": int(train_res["best_epoch"]),
        "val_threshold": round(float(val_thr), 4),
        "combined_test": combined_metrics,
        "shenzhen_test": sz_metrics,
        "montgomery_test": mc_metrics,
        "history": train_res["history"],
    }
    resolve_path("results/combined_model_results.json").write_text(
        json.dumps(out_json, indent=2), encoding="utf-8"
    )
    logger.info("Saved results/combined_model_results.json")


if __name__ == "__main__":
    main()
