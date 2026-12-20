"""Exploratory Data Analysis (EDA) for TB chest X-ray datasets.

Generates summary tables (CSV/JSON) in ``results/`` and plots in ``docs/``:
- Label balance per source
- Image width/height distributions per source
- Pixel intensity histograms per source (256-bin, normalized)
- Sample image grids per source for visual artifact inspection
"""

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

logger = logging.getLogger(__name__)


def _load_grayscale(path_str: str, max_side: int = 512) -> np.ndarray:
    """Load an image as uint8 grayscale, optionally downsampling for speed."""
    p = Path(path_str)
    full = p if p.is_absolute() else REPO_ROOT / p
    with Image.open(full) as img:
        gray = img.convert("L")
        if max(gray.size) > max_side:
            gray.thumbnail((max_side, max_side))
        return np.asarray(gray, dtype=np.uint8)


def compute_eda_summary(df: pd.DataFrame, max_hist_samples: int = 200) -> dict[str, Any]:
    """Compute per-source dataset statistics from a manifest DataFrame."""
    summary: dict[str, Any] = {"total_images": int(len(df)), "sources": {}}
    for source, group in df.groupby("source"):
        n_total = int(len(group))
        n_normal = int((group["label"] == 0).sum())
        n_tb = int((group["label"] == 1).sum())
        sample_paths = group["image_path"].head(max_hist_samples).tolist()

        border_fractions: list[float] = []
        pixel_means: list[float] = []
        pixel_stds: list[float] = []
        for path_str in sample_paths:
            arr = _load_grayscale(path_str)
            pixel_means.append(float(arr.mean()))
            pixel_stds.append(float(arr.std()))
            border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
            border_fractions.append(float((border < 10).mean()))

        summary["sources"][str(source)] = {
            "count": n_total,
            "normal": n_normal,
            "tb": n_tb,
            "tb_ratio": round(n_tb / n_total, 4) if n_total else 0.0,
            "unique_patients": int(group["patient_id"].nunique()),
            "width_min": int(group["width"].min()),
            "width_median": int(group["width"].median()),
            "width_max": int(group["width"].max()),
            "height_min": int(group["height"].min()),
            "height_median": int(group["height"].median()),
            "height_max": int(group["height"].max()),
            "intensity_mean": round(float(np.mean(pixel_means)), 2) if pixel_means else 0.0,
            "intensity_std": round(float(np.mean(pixel_stds)), 2) if pixel_stds else 0.0,
            "dark_border_fraction": (
                round(float(np.mean(border_fractions)), 4) if border_fractions else 0.0
            ),
        }
    return summary


def plot_label_balance(df: pd.DataFrame, out_path: Path) -> None:
    """Plot stacked normal vs. TB counts per dataset source."""
    counts = df.groupby(["source", "label"]).size().unstack(fill_value=0)
    counts = counts.rename(columns={0: "Normal (0)", 1: "TB (1)"})
    ax = counts.plot(kind="bar", stacked=True, color=["#0d9488", "#e11d48"], figsize=(7, 4))
    ax.set_title("Label Balance per Dataset Source")
    ax.set_xlabel("Source")
    ax.set_ylabel("Number of Images")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_image_sizes(df: pd.DataFrame, out_path: Path) -> None:
    """Plot scatter of image width vs. height coloured by source."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for source, group in df.groupby("source"):
        ax.scatter(group["width"], group["height"], label=str(source), alpha=0.6, s=22)
    ax.set_title("Image Dimensions Distribution by Source")
    ax.set_xlabel("Width (px)")
    ax.set_ylabel("Height (px)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_intensity_histograms(
    df: pd.DataFrame,
    out_path: Path,
    max_samples_per_source: int = 100,
) -> None:
    """Plot normalized grayscale pixel intensity histograms per source."""
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 256, 65)
    for source, group in df.groupby("source"):
        hist_acc = np.zeros(len(bins) - 1, dtype=np.float64)
        paths = group["image_path"].head(max_samples_per_source).tolist()
        for path_str in paths:
            arr = _load_grayscale(path_str)
            hist, _ = np.histogram(arr, bins=bins, density=True)
            hist_acc += hist
        if paths:
            hist_acc /= len(paths)
        centers = 0.5 * (bins[:-1] + bins[1:])
        ax.plot(centers, hist_acc, label=f"{source} (n={len(paths)})", linewidth=2)
    ax.set_title("Mean Grayscale Intensity Histogram per Source")
    ax.set_xlabel("Pixel Intensity (0–255)")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_sample_grid(
    df: pd.DataFrame,
    source: str,
    out_path: Path,
    per_class: int = 4,
) -> None:
    """Save a 2-row sample grid (Normal top row, TB bottom row) for one source."""
    subset = df[df["source"] == source]
    normals = subset[subset["label"] == 0].head(per_class)
    positives = subset[subset["label"] == 1].head(per_class)
    cols = max(len(normals), len(positives), 1)

    fig, axes = plt.subplots(2, cols, figsize=(2.6 * cols, 5.4))
    if cols == 1:
        axes = np.array(axes).reshape(2, 1)

    for row_idx, (label_name, frame) in enumerate([("Normal", normals), ("TB", positives)]):
        for col_idx in range(cols):
            ax = axes[row_idx, col_idx]
            ax.axis("off")
            if col_idx < len(frame):
                row = frame.iloc[col_idx]
                arr = _load_grayscale(str(row["image_path"]))
                ax.imshow(arr, cmap="gray", vmin=0, vmax=255)
                ax.set_title(f"{label_name} ({row['patient_id']})", fontsize=8)
    fig.suptitle(f"Sample Chest X-rays — {source}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_eda(
    manifest_path: str | Path = "data/manifests/manifest.csv",
    docs_dir: str | Path = "docs",
    results_dir: str | Path = "results",
) -> dict[str, Any]:
    """Run full EDA from a manifest CSV and write tables and plots."""
    mpath = resolve_path(manifest_path)
    df = pd.read_csv(mpath)
    out_docs = resolve_path(docs_dir)
    out_results = resolve_path(results_dir)
    out_docs.mkdir(parents=True, exist_ok=True)
    out_results.mkdir(parents=True, exist_ok=True)

    summary = compute_eda_summary(df)
    (out_results / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    rows = [{"source": k, **v} for k, v in summary["sources"].items()]
    pd.DataFrame(rows).to_csv(out_results / "eda_summary.csv", index=False)

    plot_label_balance(df, out_docs / "eda_label_balance.png")
    plot_image_sizes(df, out_docs / "eda_image_sizes.png")
    plot_intensity_histograms(df, out_docs / "eda_intensity_histograms.png")
    for source in sorted(df["source"].unique()):
        plot_sample_grid(df, str(source), out_docs / f"eda_sample_grid_{source}.png")

    logger.info("EDA complete: wrote summary to %s and plots to %s", out_results, out_docs)
    return summary


def main() -> None:
    """CLI entry point for EDA."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run EDA on TB CXR manifest")
    parser.add_argument("--manifest", default="data/manifests/manifest.csv")
    parser.add_argument("--docs-dir", default="docs")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()
    run_eda(args.manifest, docs_dir=args.docs_dir, results_dir=args.results_dir)


if __name__ == "__main__":
    main()
