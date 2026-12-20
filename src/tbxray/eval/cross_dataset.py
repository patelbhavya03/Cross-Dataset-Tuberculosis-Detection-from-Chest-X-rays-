"""Within-dataset, cross-dataset matrix, and leave-one-dataset-out runner.

Guarantees strictly no test-set leakage:
- Model training uses ONLY ``split == "train"``.
- Checkpoint selection & operating threshold selection use ONLY ``split == "val"``.
- Reported test metrics use ONLY ``split == "test"`` with the source validation threshold.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from tbxray.config import load_config, resolve_path
from tbxray.data.dataset import TBXrayDataset
from tbxray.data.transforms import build_transforms
from tbxray.eval.metrics import (
    compute_all_metrics,
    evaluate_at_threshold,
    select_threshold_youden,
)
from tbxray.models.checkpoint import load_checkpoint
from tbxray.models.train import fit_from_dataframes

logger = logging.getLogger(__name__)

REQUIRED_TOP_KEYS = {
    "schema_version",
    "synthetic",
    "seed",
    "models",
    "matrix_rows",
    "lodo_rows",
    "threshold_shift_rows",
}

REQUIRED_ROW_KEYS = {
    "experiment_type",
    "model",
    "train_source",
    "test_source",
    "n_test",
    "auroc",
    "auroc_ci_lower",
    "auroc_ci_upper",
    "auprc",
    "accuracy",
    "sensitivity",
    "specificity",
    "threshold",
    "sens_at_70_spec",
    "spec_at_90_sens",
    "ece",
}


def assert_no_test_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame | None = None,
) -> None:
    """Explicitly assert that no test-split rows enter training or validation."""
    if not train_df.empty and (train_df["split"] == "test").any():
        raise AssertionError("Test-set leakage detected in train_df!")
    if not val_df.empty and (val_df["split"] == "test").any():
        raise AssertionError("Test-set leakage detected in val_df!")
    train_patients = set(train_df["patient_id"].astype(str))
    val_patients = set(val_df["patient_id"].astype(str))
    if train_patients & val_patients:
        raise AssertionError("Patient overlap between train_df and val_df!")
    if test_df is not None:
        test_patients = set(test_df["patient_id"].astype(str))
        if (train_patients | val_patients) & test_patients:
            raise AssertionError("Patient overlap with test_df detected!")


@torch.no_grad()
def predict_dataframe(
    model: torch.nn.Module,
    df: pd.DataFrame,
    *,
    image_size: int = 224,
    use_clahe: bool = False,
    batch_size: int = 16,
    base_dir: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(y_true, y_prob)`` arrays for a DataFrame using eval transforms."""
    ds = TBXrayDataset(
        df,
        transform=build_transforms(image_size=image_size, is_train=False),
        use_clahe=use_clahe,
        base_dir=base_dir,
    )
    loader = DataLoader(ds, batch_size=min(batch_size, max(len(ds), 1)), shuffle=False)
    device = next(model.parameters()).device
    model.eval()
    ys: list[np.ndarray] = []
    ps: list[np.ndarray] = []
    for images, labels in loader:
        logits = model(images.to(device))
        probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()
        ys.append(labels.numpy().astype(np.int64))
        ps.append(probs.astype(np.float64))
    return (
        np.concatenate(ys) if ys else np.array([], dtype=np.int64),
        np.concatenate(ps) if ps else np.array([], dtype=np.float64),
    )


def validate_results_schema(data: dict[str, Any]) -> list[str]:
    """Validate the cross-dataset results JSON dictionary against its schema."""
    errors: list[str] = []
    missing_top = REQUIRED_TOP_KEYS - set(data.keys())
    if missing_top:
        errors.append(f"Missing top-level keys: {sorted(missing_top)}")
        return errors

    for section in ("matrix_rows", "lodo_rows"):
        rows = data.get(section, [])
        if not isinstance(rows, list):
            errors.append(f"{section} must be a list")
            continue
        for i, row in enumerate(rows):
            missing = REQUIRED_ROW_KEYS - set(row.keys())
            if missing:
                errors.append(f"{section}[{i}] missing keys: {sorted(missing)}")
    return errors


def _make_run_config(base_cfg: dict[str, Any], model_name: str, run_name: str) -> dict[str, Any]:
    return {
        "run_name": run_name,
        "seed": int(base_cfg.get("seed", 42)),
        "image_size": int(base_cfg.get("image_size", 224)),
        "data": dict(base_cfg.get("data", {})),
        "model": {
            **dict(base_cfg.get("model", {})),
            "name": model_name,
        },
        "train": dict(base_cfg.get("train", {})),
        "mlflow": dict(base_cfg.get("mlflow", {})),
    }


def _evaluate_cell(
    model: torch.nn.Module,
    test_df: pd.DataFrame,
    *,
    experiment_type: str,
    model_name: str,
    train_source: str,
    test_source: str,
    source_threshold: float,
    image_size: int,
    use_clahe: bool,
    n_boot: int,
    seed: int,
    base_dir: str | Path | None = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    yt, yp = predict_dataframe(
        model,
        test_df,
        image_size=image_size,
        use_clahe=use_clahe,
        base_dir=base_dir,
    )
    m = compute_all_metrics(yt, yp, threshold=source_threshold, n_boot=n_boot, seed=seed)
    row: dict[str, Any] = {
        "experiment_type": experiment_type,
        "model": model_name,
        "train_source": train_source,
        "test_source": test_source,
        "n_test": int(m["n_samples"]),
        "auroc": m["auroc"],
        "auroc_ci_lower": m["auroc_ci_lower"],
        "auroc_ci_upper": m["auroc_ci_upper"],
        "auprc": m["auprc"],
        "accuracy": m["accuracy"],
        "sensitivity": m["sensitivity"],
        "specificity": m["specificity"],
        "threshold": float(source_threshold),
        "sens_at_70_spec": m["sens_at_70_spec"],
        "spec_at_90_sens": m["spec_at_90_sens"],
        "ece": m["ece"],
    }
    return row, yt, yp


def run_cross_dataset_experiments(
    splits_df: pd.DataFrame,
    config: dict[str, Any],
    *,
    output_dir: str | Path = "results",
    artifacts_dir: str | Path = "artifacts/cross_dataset",
    base_dir: str | Path | None = None,
    log_mlflow: bool = False,
    synthetic: bool = False,
    tag: str = "",
) -> dict[str, Any]:
    """Run within-dataset, cross-dataset matrix, and LODO experiments."""
    out_dir = resolve_path(output_dir)
    art_dir = resolve_path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)

    seed = int(config.get("seed", 42))
    image_size = int(config.get("image_size", 224))
    use_clahe = bool(config.get("data", {}).get("use_clahe", False))
    n_boot = int(config.get("eval", {}).get("bootstrap_samples", 500))
    model_names = list(config.get("models", ["resnet18"]))
    sources = sorted(splits_df["source"].astype(str).unique().tolist())

    matrix_rows: list[dict[str, Any]] = []
    lodo_rows: list[dict[str, Any]] = []
    threshold_shift_rows: list[dict[str, Any]] = []

    for model_name in model_names:
        # 1. Within-dataset and cross-dataset matrix (train on A, test on B)
        for src_a in sources:
            df_a = splits_df[splits_df["source"] == src_a]
            train_a = df_a[df_a["split"] == "train"].copy()
            val_a = df_a[df_a["split"] == "val"].copy()
            assert_no_test_leakage(train_a, val_a)

            ckpt_path = art_dir / f"{model_name}_{src_a}{tag}.pt"
            run_cfg = _make_run_config(config, model_name, f"{model_name}_train_{src_a}{tag}")
            fit_from_dataframes(
                train_a,
                val_a,
                run_cfg,
                checkpoint_path=ckpt_path,
                base_dir=base_dir,
                log_mlflow=log_mlflow,
            )
            model, _ = load_checkpoint(ckpt_path, device="cpu")

            # Threshold selected STRICTLY on source validation set
            val_y, val_p = predict_dataframe(
                model,
                val_a,
                image_size=image_size,
                use_clahe=use_clahe,
                base_dir=base_dir,
            )
            src_thr = select_threshold_youden(val_y, val_p)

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
                    base_dir=base_dir,
                )
                matrix_rows.append(row)

                # Diagnostic-only threshold shift comparison (never used for test metrics)
                oracle_thr = select_threshold_youden(yt, yp)
                oracle_op = evaluate_at_threshold(yt, yp, threshold=oracle_thr)
                threshold_shift_rows.append(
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

        # 2. Leave-one-dataset-out (LODO)
        if len(sources) >= 2:
            for held_out in sources:
                train_lodo = splits_df[
                    (splits_df["source"] != held_out) & (splits_df["split"] == "train")
                ].copy()
                val_lodo = splits_df[
                    (splits_df["source"] != held_out) & (splits_df["split"] == "val")
                ].copy()
                test_lodo = splits_df[
                    (splits_df["source"] == held_out) & (splits_df["split"] == "test")
                ].copy()
                assert_no_test_leakage(train_lodo, val_lodo, test_lodo)

                train_label = "all_except_" + held_out
                ckpt_path = art_dir / f"{model_name}_lodo_{held_out}{tag}.pt"
                run_cfg = _make_run_config(config, model_name, f"{model_name}_lodo_{held_out}{tag}")
                fit_from_dataframes(
                    train_lodo,
                    val_lodo,
                    run_cfg,
                    checkpoint_path=ckpt_path,
                    base_dir=base_dir,
                    log_mlflow=log_mlflow,
                )
                model, _ = load_checkpoint(ckpt_path, device="cpu")
                val_y, val_p = predict_dataframe(
                    model,
                    val_lodo,
                    image_size=image_size,
                    use_clahe=use_clahe,
                    base_dir=base_dir,
                )
                src_thr = select_threshold_youden(val_y, val_p)
                row, _, _ = _evaluate_cell(
                    model,
                    test_lodo,
                    experiment_type="leave_one_dataset_out",
                    model_name=model_name,
                    train_source=train_label,
                    test_source=held_out,
                    source_threshold=src_thr,
                    image_size=image_size,
                    use_clahe=use_clahe,
                    n_boot=n_boot,
                    seed=seed,
                    base_dir=base_dir,
                )
                lodo_rows.append(row)

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "synthetic": synthetic,
        "seed": seed,
        "models": model_names,
        "sources": sources,
        "image_size": image_size,
        "use_clahe": use_clahe,
        "strong_aug": bool(config.get("data", {}).get("strong_aug", False)),
        "matrix_rows": matrix_rows,
        "lodo_rows": lodo_rows,
        "threshold_shift_rows": threshold_shift_rows,
    }
    schema_errors = validate_results_schema(payload)
    if schema_errors:
        raise ValueError(f"Generated invalid results schema: {schema_errors}")

    suffix = tag
    (out_dir / f"cross_dataset_results{suffix}.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    pd.DataFrame(matrix_rows).to_csv(out_dir / f"cross_dataset_matrix{suffix}.csv", index=False)
    pd.DataFrame(lodo_rows).to_csv(out_dir / f"leave_one_out{suffix}.csv", index=False)
    pd.DataFrame(threshold_shift_rows).to_csv(out_dir / f"threshold_shift{suffix}.csv", index=False)
    logger.info("Saved cross-dataset results to %s", out_dir)
    return payload


def main() -> None:
    """CLI entry point for cross-dataset experiments."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run cross-dataset TB evaluation matrix")
    parser.add_argument("--config", default="configs/eval_default.yaml")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    cfg = load_config(args.config)
    splits_csv = resolve_path(
        cfg.get("data", {}).get("splits_csv", "data/manifests/splits/all_splits_224.csv")
    )
    df = pd.read_csv(splits_csv)
    run_cross_dataset_experiments(
        df,
        cfg,
        output_dir=args.output_dir,
        log_mlflow=bool(cfg.get("mlflow", {}).get("enabled", False)),
        synthetic=False,
        tag=args.tag,
    )


if __name__ == "__main__":
    main()
