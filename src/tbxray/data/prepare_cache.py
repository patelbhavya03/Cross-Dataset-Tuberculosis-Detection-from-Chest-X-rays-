"""One-time image resize cache to speed up CPU experiments.

Reads raw chest X-rays listed in a splits CSV, resizes them to a target
square size (uint8 grayscale) under ``data/processed/<size>/``, and writes
an updated splits CSV pointing to the cached PNGs.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
from PIL import Image

from tbxray.config import REPO_ROOT, resolve_path

logger = logging.getLogger(__name__)


def build_resized_splits_csv(
    splits_csv: str | Path = "data/manifests/splits/all_splits.csv",
    cache_dir: str | Path = "data/processed/224",
    out_csv: str | Path = "data/manifests/splits/all_splits_224.csv",
    image_size: int = 224,
) -> Path:
    """Cache resized grayscale PNGs and write a splits CSV referencing them."""
    src_csv = resolve_path(splits_csv)
    dst_dir = resolve_path(cache_dir)
    dst_csv = resolve_path(out_csv)
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst_csv.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(src_csv)
    cached_paths: list[str] = []
    for _, row in df.iterrows():
        raw_p = Path(str(row["image_path"]))
        full_src = raw_p if raw_p.is_absolute() else REPO_ROOT / raw_p
        source = str(row["source"])
        target_path = dst_dir / source / f"{full_src.stem}.png"
        if not target_path.is_file():
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(full_src) as img:
                gray = img.convert("L").resize((image_size, image_size), Image.Resampling.BILINEAR)
                gray.save(target_path)
        try:
            rel = target_path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        except ValueError:
            rel = target_path.resolve().as_posix()
        cached_paths.append(rel)

    out_df = df.copy()
    out_df["image_path"] = cached_paths
    out_df["width"] = image_size
    out_df["height"] = image_size
    out_df.to_csv(dst_csv, index=False)
    logger.info("Cached %d images at %dx%d -> %s", len(out_df), image_size, image_size, dst_csv)
    return dst_csv


def main() -> None:
    """CLI entry point for building the resized image cache."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Pre-resize chest X-rays for fast training")
    parser.add_argument("--splits-csv", default="data/manifests/splits/all_splits.csv")
    parser.add_argument("--cache-dir", default="data/processed/224")
    parser.add_argument("--out-csv", default="data/manifests/splits/all_splits_224.csv")
    parser.add_argument("--image-size", type=int, default=224)
    args = parser.parse_args()
    build_resized_splits_csv(
        splits_csv=args.splits_csv,
        cache_dir=args.cache_dir,
        out_csv=args.out_csv,
        image_size=args.image_size,
    )


if __name__ == "__main__":
    main()
