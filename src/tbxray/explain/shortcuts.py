"""Shortcut-learning diagnosis: source classifier and border/center probes."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tbxray.config import REPO_ROOT, resolve_path
from tbxray.data.transforms import build_transforms, denormalize_tensor, to_three_channel
from tbxray.eval.metrics import compute_auroc
from tbxray.explain.gradcam import (
    attention_outside_mask,
    compute_gradcam_map,
    overlay_gradcam,
    save_gradcam_grid,
)
from tbxray.models.checkpoint import load_checkpoint

logger = logging.getLogger(__name__)


def apply_spatial_probe(gray: np.ndarray, mode: str, border_frac: float = 0.15) -> np.ndarray:
    """Apply a spatial masking probe to a 2D grayscale image.

    Modes:
        - ``"full"``: unmodified image
        - ``"border_masked"``: zero out the outer ``border_frac`` margin (hides text/padding)
        - ``"border_only"``: zero out the center, leaving ONLY the outer ``border_frac`` margin
    """
    if mode == "full":
        return gray
    h, w = gray.shape[:2]
    bh = max(1, int(round(h * border_frac)))
    bw = max(1, int(round(w * border_frac)))
    out = np.zeros_like(gray)
    if mode == "border_masked":
        out[bh : h - bh, bw : w - bw] = gray[bh : h - bh, bw : w - bw]
        return out
    if mode == "border_only":
        out[:, :] = gray
        out[bh : h - bh, bw : w - bw] = 0
        return out
    raise ValueError(f"Unknown probe mode '{mode}'")


def _load_gray(raw_path: str, base_dir: Path, image_size: int) -> np.ndarray:
    p = Path(raw_path)
    full = p if p.is_absolute() else base_dir / p
    with Image.open(full) as img:
        gray = img.convert("L").resize((image_size, image_size), Image.Resampling.BILINEAR)
        return np.asarray(gray, dtype=np.uint8)


def _extract_source_features(
    df: pd.DataFrame,
    *,
    mode: str,
    base_dir: Path,
    image_size: int = 64,
    border_frac: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract compact spatial/intensity features for the dataset-source classifier."""
    feats: list[np.ndarray] = []
    labels: list[str] = []
    for _, row in df.iterrows():
        gray = _load_gray(str(row["image_path"]), base_dir, image_size)
        probed = apply_spatial_probe(gray, mode=mode, border_frac=border_frac)
        small = (
            cv2.resize(probed, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        )
        hist, _ = np.histogram(probed, bins=16, range=(0, 256), density=True)
        stats = np.array(
            [probed.mean() / 255.0, probed.std() / 255.0, (probed < 10).mean()],
            dtype=np.float32,
        )
        feats.append(np.concatenate([small.ravel(), hist.astype(np.float32), stats]))
        labels.append(str(row["source"]))
    return np.vstack(feats), np.array(labels)


def run_source_classifier(
    splits_df: pd.DataFrame,
    *,
    base_dir: str | Path | None = None,
    border_frac: float = 0.15,
) -> dict[str, dict[str, float]]:
    """Train a lightweight classifier predicting hospital source (full vs border-only)."""
    root = resolve_path(base_dir) if base_dir is not None else REPO_ROOT
    train_df = splits_df[splits_df["split"] == "train"]
    test_df = splits_df[splits_df["split"] == "test"]
    results: dict[str, dict[str, float]] = {}
    for mode in ("full", "border_only"):
        x_tr, y_tr = _extract_source_features(
            train_df, mode=mode, base_dir=root, border_frac=border_frac
        )
        x_te, y_te = _extract_source_features(
            test_df, mode=mode, base_dir=root, border_frac=border_frac
        )
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, random_state=42))
        clf.fit(x_tr, y_tr)
        preds = clf.predict(x_te)
        acc = float(accuracy_score(y_te, preds))
        auc: float = 0.5
        if len(np.unique(y_te)) == 2:
            probs = clf.predict_proba(x_te)[:, 1]
            auc = float(roc_auc_score((y_te == clf.classes_[1]).astype(int), probs))
        results[mode] = {"accuracy": round(acc, 4), "auroc": round(auc, 4)}
    return results


@torch.no_grad()
def run_tb_probe_on_dataframe(
    model: torch.nn.Module,
    df: pd.DataFrame,
    *,
    image_size: int = 224,
    border_frac: float = 0.15,
    base_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Evaluate a TB model under full, border_masked, and border_only spatial probes."""
    root = resolve_path(base_dir) if base_dir is not None else REPO_ROOT
    tf = build_transforms(image_size=image_size, is_train=False)
    device = next(model.parameters()).device
    model.eval()
    rows: list[dict[str, Any]] = []
    for mode in ("full", "border_masked", "border_only"):
        ys: list[int] = []
        ps: list[float] = []
        for _, rec in df.iterrows():
            gray = _load_gray(str(rec["image_path"]), root, image_size)
            probed = apply_spatial_probe(gray, mode=mode, border_frac=border_frac)
            tensor = tf(image=to_three_channel(probed))["image"].unsqueeze(0).to(device)
            prob = float(torch.sigmoid(model(tensor)).item())
            ys.append(int(rec["label"]))
            ps.append(prob)
        auc = compute_auroc(ys, ps)
        rows.append(
            {
                "probe_mode": mode,
                "n_samples": len(ys),
                "auroc": round(auc, 4) if auc is not None else None,
            }
        )
    return rows


def plot_probe_bars(probe_df: pd.DataFrame, out_path: Path) -> Path:
    """Plot AUROC across full / border_masked / border_only probes per model-source pair."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pivot = probe_df.pivot(index="label", columns="probe_mode", values="auroc")
    cols = [c for c in ("full", "border_masked", "border_only") if c in pivot.columns]
    pivot = pivot[cols]
    ax = pivot.plot(kind="bar", figsize=(8, 4.4), color=["#0d9488", "#3b82f6", "#e11d48"])
    ax.axhline(0.5, linestyle="--", color="#64748b", linewidth=1, label="Chance (0.5)")
    ax.set_ylabel("AUROC")
    ax.set_xlabel("Trained Model → Evaluated Test Source")
    ax.set_title("Shortcut-Learning Probes: Full vs. Border-Masked vs. Border-Only")
    ax.set_ylim(0.0, 1.05)
    ax.tick_params(axis="x", rotation=15)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path


def _load_montgomery_lung_mask(image_path: str, image_size: int) -> np.ndarray | None:
    """Load combined left+right manual lung mask for a Montgomery image if available."""
    stem = Path(image_path).stem
    base = REPO_ROOT / "data" / "raw" / "MontgomerySet" / "ManualMask"
    left_p = base / "leftMask" / f"{stem}.png"
    right_p = base / "rightMask" / f"{stem}.png"
    if not (left_p.is_file() and right_p.is_file()):
        return None
    left = np.asarray(Image.open(left_p).convert("L").resize((image_size, image_size)))
    right = np.asarray(Image.open(right_p).convert("L").resize((image_size, image_size)))
    return ((left > 0) | (right > 0)).astype(np.uint8)


def main() -> None:
    """Run full Phase 6 shortcut-learning diagnosis on real checkpoints and data."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Run shortcut-learning diagnosis")
    parser.add_argument("--splits-csv", default="data/manifests/splits/all_splits_224.csv")
    parser.add_argument("--artifacts-dir", default="artifacts/cross_dataset")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--docs-dir", default="docs")
    args = parser.parse_args()

    df = pd.read_csv(resolve_path(args.splits_csv))
    art_dir = resolve_path(args.artifacts_dir)
    out_dir = resolve_path(args.output_dir)
    docs_dir = resolve_path(args.docs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Running dataset-source classifier (Montgomery vs Shenzhen)...")
    src_clf_res = run_source_classifier(df)
    logger.info("Source classifier results: %s", src_clf_res)

    probe_rows: list[dict[str, Any]] = []
    outside_lung_fractions: dict[str, list[float]] = {}
    tf = build_transforms(image_size=args.image_size, is_train=False)

    for src in ("montgomery", "shenzhen"):
        ckpt = art_dir / f"resnet18_{src}.pt"
        if not ckpt.is_file():
            logger.warning("Missing checkpoint %s, skipping", ckpt)
            continue
        model, _ = load_checkpoint(ckpt, device="cpu")
        test_df = df[(df["source"] == src) & (df["split"] == "test")].copy()
        res = run_tb_probe_on_dataframe(model, test_df, image_size=args.image_size)
        for r in res:
            probe_rows.append(
                {
                    "model": "resnet18",
                    "train_source": src,
                    "test_source": src,
                    "label": f"{src}→{src}",
                    **r,
                }
            )

        # Save Grad-CAM grid for up to 4 samples (2 normal, 2 TB) per source
        samples: list[dict[str, Any]] = []
        picked = pd.concat(
            [test_df[test_df["label"] == 0].head(2), test_df[test_df["label"] == 1].head(2)]
        )
        outside_vals: list[float] = []
        for _, rec in picked.iterrows():
            gray = _load_gray(str(rec["image_path"]), REPO_ROOT, args.image_size)
            tensor = tf(image=to_three_channel(gray))["image"]
            with torch.no_grad():
                prob = float(torch.sigmoid(model(tensor.unsqueeze(0))).item())
            cam = compute_gradcam_map(model, tensor)
            rgb = denormalize_tensor(tensor)
            overlay = overlay_gradcam(rgb, cam, alpha=0.45)
            title = f"{rec['patient_id']} | y={int(rec['label'])} p={prob:.2f}"
            if src == "montgomery":
                mask = _load_montgomery_lung_mask(str(rec["image_path"]), args.image_size)
                if mask is not None:
                    frac = attention_outside_mask(cam, mask)
                    outside_vals.append(frac)
                    title += f"\nout={frac * 100:.0f}%"
            samples.append({"overlay": overlay, "title": title})
        if outside_vals:
            outside_lung_fractions[src] = [round(v, 4) for v in outside_vals]
        save_gradcam_grid(
            samples,
            docs_dir / f"phase6_gradcam_{src}.png",
            title=f"Grad-CAM — resnet18 trained on {src}",
        )

    probe_df = pd.DataFrame(probe_rows)
    probe_df.to_csv(out_dir / "shortcut_probes.csv", index=False)
    if not probe_df.empty:
        plot_probe_bars(probe_df, docs_dir / "phase6_shortcut_probes.png")

    summary = {
        "source_classifier": src_clf_res,
        "tb_spatial_probes": probe_rows,
        "montgomery_outside_lung_energy_sample": outside_lung_fractions,
        "montgomery_outside_lung_mean": (
            round(float(np.mean(outside_lung_fractions["montgomery"])), 4)
            if "montgomery" in outside_lung_fractions
            else None
        ),
    }
    (out_dir / "shortcut_diagnosis.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info("Saved shortcut diagnosis to %s", out_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
