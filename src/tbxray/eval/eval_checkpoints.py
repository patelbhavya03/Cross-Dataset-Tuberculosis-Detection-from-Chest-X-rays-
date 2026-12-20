"""Evaluate already-trained per-source checkpoints into a cross-dataset matrix.

Useful when checkpoints are trained separately (e.g. on Colab/Kaggle GPU or
resumed after interruption) and we want to generate the exact same schema-valid
results JSON/CSV and threshold-shift tables locally.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from tbxray.config import resolve_path
from tbxray.eval.cross_dataset import (
    _evaluate_cell,
    assert_no_test_leakage,
    predict_dataframe,
    validate_results_schema,
)
from tbxray.eval.metrics import evaluate_at_threshold, select_threshold_youden
from tbxray.models.checkpoint import load_checkpoint

logger = logging.getLogger(__name__)


def evaluate_saved_checkpoints(
    splits_df: pd.DataFrame,
    artifacts_dir: str | Path = "artifacts/cross_dataset",
    *,
    models: list[str] | None = None,
    image_size: int = 224,
    use_clahe: bool = False,
    strong_aug: bool = False,
    n_boot: int = 500,
    seed: int = 42,
    output_dir: str | Path = "results",
    tag: str = "",
) -> dict[str, Any]:
    """Build cross-dataset matrix & threshold-shift CSV/JSON from saved checkpoints."""
    art_dir = resolve_path(artifacts_dir)
    out_dir = resolve_path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = sorted(splits_df["source"].astype(str).unique().tolist())
    model_list = models or ["resnet18"]

    matrix_rows: list[dict[str, Any]] = []
    shift_rows: list[dict[str, Any]] = []
    found_models: list[str] = []

    for model_name in model_list:
        any_found = False
        for src_a in sources:
            ckpt = art_dir / f"{model_name}_{src_a}{tag}.pt"
            if not ckpt.is_file():
                logger.warning("Missing checkpoint: %s", ckpt)
                continue
            any_found = True
            model, payload = load_checkpoint(ckpt, device="cpu")
            train_a = splits_df[
                (splits_df["source"] == src_a) & (splits_df["split"] == "train")
            ].copy()
            val_a = splits_df[(splits_df["source"] == src_a) & (splits_df["split"] == "val")].copy()
            val_y, val_p = predict_dataframe(
                model, val_a, image_size=image_size, use_clahe=use_clahe
            )
            src_thr = select_threshold_youden(val_y, val_p)
            logger.info(
                "Loaded %s (epoch=%s, val_auroc=%.4f, val_thr=%.4f)",
                ckpt.name,
                payload.get("epoch"),
                float(payload.get("val_auroc", 0.0)),
                src_thr,
            )

            for src_b in sources:
                test_b = splits_df[
                    (splits_df["source"] == src_b) & (splits_df["split"] == "test")
                ].copy()
                assert_no_test_leakage(train_a, val_a, test_b)
                exp_type = "within_dataset" if src_a == src_b else "cross_dataset"
                row, yt, yp = _evaluate_cell(
                    model,
                    test_b,
                    experiment_type=exp_type,
                    model_name=model_name,
                    train_source=src_a,
                    test_source=src_b,
                    source_threshold=src_thr,
                    image_size=image_size,
                    use_clahe=use_clahe,
                    n_boot=n_boot,
                    seed=seed,
                )
                matrix_rows.append(row)

                oracle_thr = select_threshold_youden(yt, yp)
                oracle_op = evaluate_at_threshold(yt, yp, threshold=oracle_thr)
                shift_rows.append(
                    {
                        "model": model_name,
                        "train_source": src_a,
                        "test_source": src_b,
                        "source_val_threshold": round(src_thr, 4),
                        "target_oracle_threshold": round(oracle_thr, 4),
                        "threshold_delta": round(oracle_thr - src_thr, 4),
                        "sens_at_source_thr": row["sensitivity"],
                        "spec_at_source_thr": row["specificity"],
                        "sens_at_oracle_thr": oracle_op["sensitivity"],
                        "spec_at_oracle_thr": oracle_op["specificity"],
                    }
                )
        if any_found:
            found_models.append(model_name)

    res: dict[str, Any] = {
        "schema_version": "1.0",
        "synthetic": False,
        "seed": seed,
        "models": found_models,
        "sources": sources,
        "image_size": image_size,
        "use_clahe": use_clahe,
        "strong_aug": strong_aug,
        "matrix_rows": matrix_rows,
        "lodo_rows": [],
        "threshold_shift_rows": shift_rows,
    }
    errors = validate_results_schema(res)
    if errors:
        raise ValueError(f"Invalid results schema: {errors}")

    (out_dir / f"cross_dataset_results{tag}.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8"
    )
    pd.DataFrame(matrix_rows).to_csv(out_dir / f"cross_dataset_matrix{tag}.csv", index=False)
    pd.DataFrame(shift_rows).to_csv(out_dir / f"threshold_shift{tag}.csv", index=False)
    return res


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Evaluate saved cross-dataset checkpoints")
    parser.add_argument("--splits-csv", default="data/manifests/splits/all_splits_224.csv")
    parser.add_argument("--artifacts-dir", default="artifacts/cross_dataset")
    parser.add_argument("--models", nargs="+", default=["resnet18"])
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--use-clahe", action="store_true")
    parser.add_argument("--strong-aug", action="store_true")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    df = pd.read_csv(resolve_path(args.splits_csv))
    res = evaluate_saved_checkpoints(
        df,
        artifacts_dir=args.artifacts_dir,
        models=args.models,
        image_size=args.image_size,
        use_clahe=args.use_clahe,
        strong_aug=args.strong_aug,
        output_dir=args.output_dir,
        tag=args.tag,
    )
    print("\nCROSS-DATASET MATRIX:")
    print(
        pd.DataFrame(res["matrix_rows"])[
            [
                "model",
                "train_source",
                "test_source",
                "n_test",
                "auroc",
                "auroc_ci_lower",
                "auroc_ci_upper",
                "sensitivity",
                "specificity",
                "ece",
            ]
        ].to_string(index=False)
    )
    print("\nTHRESHOLD SHIFT:")
    print(pd.DataFrame(res["threshold_shift_rows"]).to_string(index=False))


if __name__ == "__main__":
    main()
