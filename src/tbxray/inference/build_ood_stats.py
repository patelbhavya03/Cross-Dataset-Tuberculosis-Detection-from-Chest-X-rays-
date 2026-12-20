"""Compute and save OOD detector feature statistics from training images."""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd
from PIL import Image

from tbxray.config import REPO_ROOT, resolve_path
from tbxray.data.transforms import apply_clahe, to_three_channel
from tbxray.inference.ood import OODDetector
from tbxray.inference.predictor import TBXrayPredictor

logger = logging.getLogger(__name__)


def main() -> None:
    """Fit diagonal-Mahalanobis OOD statistics from a sample of training images."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Fit OOD feature statistics")
    parser.add_argument("--splits-csv", default="data/manifests/splits/all_splits_224_cropped.csv")
    parser.add_argument("--source", default="shenzhen")
    parser.add_argument("--max-samples", type=int, default=80)
    parser.add_argument("--out", default="artifacts/ood_stats.json")
    args = parser.parse_args()

    predictor = TBXrayPredictor.from_default_artifacts()
    df = pd.read_csv(resolve_path(args.splits_csv))
    train_df = df[(df["source"] == args.source) & (df["split"] == "train")].head(args.max_samples)

    embeddings: list[np.ndarray] = []
    for _, row in train_df.iterrows():
        raw_p = resolve_path(str(row["image_path"]))
        if not raw_p.is_file():
            raw_p = REPO_ROOT / str(row["image_path"])
        with Image.open(raw_p) as img:
            gray = np.asarray(img.convert("L"), dtype=np.uint8)
        proc = apply_clahe(gray) if predictor.use_clahe else gray
        tensor = predictor.transform(image=to_three_channel(proc))["image"]
        embeddings.append(predictor.extract_embedding(tensor))

    detector = OODDetector().fit(np.vstack(embeddings), quantile=0.95)
    out_path = detector.save(resolve_path(args.out))
    logger.info(
        "Saved OOD stats (%d samples, dim=%d, threshold=%.4f) -> %s",
        len(embeddings),
        detector.mean.shape[0] if detector.mean is not None else 0,
        detector.threshold,
        out_path,
    )


if __name__ == "__main__":
    main()
