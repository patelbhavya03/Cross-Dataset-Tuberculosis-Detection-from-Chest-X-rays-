"""Phase 7 mitigation runner: lung cropping + CLAHE + strong aug + before/after."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from tbxray.config import REPO_ROOT, resolve_path
from tbxray.eval.eval_checkpoints import evaluate_saved_checkpoints
from tbxray.models.train import fit_from_dataframes
from tbxray.segmentation.lung_seg import (
    crop_to_lung_bbox,
    load_lung_unet,
    predict_lung_mask,
    save_segmentation_overlay,
    train_lung_unet,
)

logger = logging.getLogger(__name__)


def assert_identical_splits_and_seed(
    baseline_res: dict[str, Any],
    mitigated_res: dict[str, Any],
) -> None:
    """Assert before/after experiments used the exact same seed and test splits."""
    if baseline_res.get("seed") != mitigated_res.get("seed"):
        raise AssertionError(
            f"Seed mismatch: baseline={baseline_res.get('seed')} vs "
            f"mitigated={mitigated_res.get('seed')}"
        )
    b_pairs = [
        (r["model"], r["train_source"], r["test_source"], r["n_test"])
        for r in baseline_res["matrix_rows"]
    ]
    m_pairs = [
        (r["model"], r["train_source"], r["test_source"], r["n_test"])
        for r in mitigated_res["matrix_rows"]
    ]
    if sorted(b_pairs) != sorted(m_pairs):
        raise AssertionError(f"Evaluation cell mismatch: {b_pairs} vs {m_pairs}")


def build_lung_cropped_cache(
    splits_df: pd.DataFrame,
    unet_model: Any,
    *,
    cache_dir: str | Path = "data/processed/224_cropped",
    out_csv: str | Path = "data/manifests/splits/all_splits_224_cropped.csv",
    image_size: int = 224,
) -> tuple[pd.DataFrame, int, list[dict[str, object]]]:
    """Segment and crop every image in ``splits_df`` into a new cached folder."""
    dst_dir = resolve_path(cache_dir)
    dst_csv = resolve_path(out_csv)
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_csv.parent.mkdir(parents=True, exist_ok=True)

    new_paths: list[str] = []
    fallbacks = 0
    overlay_samples: list[dict[str, object]] = []
    seen_sources: dict[str, int] = {}

    for _, row in splits_df.iterrows():
        raw_p = Path(str(row["image_path"]))
        full_src = raw_p if raw_p.is_absolute() else REPO_ROOT / raw_p
        source = str(row["source"])
        with Image.open(full_src) as img:
            gray = np.asarray(img.convert("L"), dtype=np.uint8)
        mask = predict_lung_mask(unet_model, gray, image_size=image_size)
        crop, used_fb = crop_to_lung_bbox(gray, mask, out_size=image_size)
        if used_fb:
            fallbacks += 1

        target = dst_dir / source / f"{full_src.stem}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(crop, mode="L").save(target)

        try:
            rel = target.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        except ValueError:
            rel = target.resolve().as_posix()
        new_paths.append(rel)

        if seen_sources.get(source, 0) < 2 and str(row["split"]) == "test":
            overlay_samples.append(
                {
                    "gray": gray,
                    "mask": mask,
                    "crop": crop,
                    "title": f"{row['patient_id']} ({source})",
                }
            )
            seen_sources[source] = seen_sources.get(source, 0) + 1

    out_df = splits_df.copy()
    out_df["image_path"] = new_paths
    out_df.to_csv(dst_csv, index=False)
    logger.info(
        "Built lung-cropped cache (%d images, %d fallbacks) -> %s",
        len(out_df),
        fallbacks,
        dst_csv,
    )
    return out_df, fallbacks, overlay_samples


def build_before_after_table(
    baseline_res: dict[str, Any],
    mitigated_res: dict[str, Any],
) -> pd.DataFrame:
    """Create a side-by-side before/after comparison DataFrame."""
    assert_identical_splits_and_seed(baseline_res, mitigated_res)
    b_map = {
        (r["model"], r["train_source"], r["test_source"]): r for r in baseline_res["matrix_rows"]
    }
    rows: list[dict[str, Any]] = []
    for m in mitigated_res["matrix_rows"]:
        key = (m["model"], m["train_source"], m["test_source"])
        b = b_map[key]
        rows.append(
            {
                "model": m["model"],
                "train_source": m["train_source"],
                "test_source": m["test_source"],
                "experiment_type": m["experiment_type"],
                "n_test": m["n_test"],
                "auroc_before": b["auroc"],
                "auroc_after": m["auroc"],
                "auroc_delta": round(float(m["auroc"]) - float(b["auroc"]), 4),
                "spec_before": b["specificity"],
                "spec_after": m["specificity"],
                "sens_before": b["sensitivity"],
                "sens_after": m["sensitivity"],
                "ece_before": b["ece"],
                "ece_after": m["ece"],
            }
        )
    return pd.DataFrame(rows)


def plot_before_after(comp_df: pd.DataFrame, out_path: Path) -> Path:
    """Save grouped bar chart comparing baseline vs. mitigated AUROC."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [f"{r.train_source}→{r.test_source}" for r in comp_df.itertuples()]
    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.bar(x - width / 2, comp_df["auroc_before"], width, label="Baseline", color="#64748b")
    ax.bar(
        x + width / 2,
        comp_df["auroc_after"],
        width,
        label="Mitigated (Lung Crop + CLAHE + Strong Aug)",
        color="#0d9488",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("AUROC")
    ax.set_title("Before vs. After Mitigation — Cross-Dataset AUROC (resnet18)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    """Run full Phase 7 mitigation pipeline and save before/after comparison."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run Phase 7 mitigations")
    parser.add_argument("--splits-csv", default="data/manifests/splits/all_splits_224.csv")
    parser.add_argument("--baseline-json", default="results/cross_dataset_results.json")
    parser.add_argument("--unet-epochs", type=int, default=6)
    parser.add_argument("--clf-epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(resolve_path(args.splits_csv))
    mont_train = df[(df["source"] == "montgomery") & (df["split"] == "train")].copy()

    logger.info(
        "Step 1/4: Training lung U-Net on Montgomery training masks (%d images)...", len(mont_train)
    )
    unet_ckpt = train_lung_unet(
        mont_train,
        checkpoint_path="artifacts/lung_unet_montgomery.pt",
        image_size=224,
        epochs=args.unet_epochs,
        seed=args.seed,
        pretrained=True,
    )
    unet_model = load_lung_unet(unet_ckpt, device="cpu")

    logger.info("Step 2/4: Cropping both datasets with trained lung U-Net...")
    cropped_df, fallbacks, overlay_samples = build_lung_cropped_cache(df, unet_model)
    save_segmentation_overlay(overlay_samples, "docs/phase7_segmentation_overlay.png")

    logger.info("Step 3/4: Training mitigated resnet18 models (lung crop + CLAHE + strong aug)...")
    for src in ("montgomery", "shenzhen"):
        train_df = cropped_df[
            (cropped_df["source"] == src) & (cropped_df["split"] == "train")
        ].copy()
        val_df = cropped_df[(cropped_df["source"] == src) & (cropped_df["split"] == "val")].copy()
        cfg: dict[str, Any] = {
            "run_name": f"resnet18_{src}_mitigated",
            "seed": args.seed,
            "image_size": 224,
            "data": {"use_clahe": True, "strong_aug": True},
            "model": {"name": "resnet18", "pretrained": True, "drop_rate": 0.2},
            "train": {
                "batch_size": 16,
                "epochs": args.clf_epochs,
                "lr": 3e-4,
                "weight_decay": 1e-4,
                "grad_clip": 1.0,
                "scheduler": "cosine",
                "loss": "bce",
                "early_stopping_patience": 3,
                "amp": False,
                "device": "cpu",
            },
        }
        fit_from_dataframes(
            train_df,
            val_df,
            cfg,
            checkpoint_path=f"artifacts/cross_dataset/resnet18_{src}_mitigated.pt",
            log_mlflow=False,
        )

    logger.info("Step 4/4: Evaluating mitigated matrix & building before/after comparison...")
    mitigated_res = evaluate_saved_checkpoints(
        cropped_df,
        artifacts_dir="artifacts/cross_dataset",
        models=["resnet18"],
        image_size=224,
        use_clahe=True,
        strong_aug=True,
        n_boot=500,
        seed=args.seed,
        output_dir="results",
        tag="_mitigated",
    )

    baseline_res = json.loads(resolve_path(args.baseline_json).read_text(encoding="utf-8"))
    comp_df = build_before_after_table(baseline_res, mitigated_res)
    comp_df.to_csv(resolve_path("results/before_after_comparison.csv"), index=False)
    comp_payload = {
        "seed": args.seed,
        "fallbacks": fallbacks,
        "mitigations": ["unet_lung_cropping", "clahe", "strong_augmentation_coarse_dropout"],
        "rows": comp_df.to_dict(orient="records"),
    }
    resolve_path("results/before_after_comparison.json").write_text(
        json.dumps(comp_payload, indent=2), encoding="utf-8"
    )
    plot_before_after(comp_df, resolve_path("docs/phase7_before_after.png"))

    print("\nBEFORE VS AFTER COMPARISON:")
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
