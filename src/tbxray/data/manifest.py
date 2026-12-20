"""Unified manifest builder and validator for TB chest X-ray datasets.

Manifest schema (CSV):
    image_path, label, source, patient_id, width, height

Where:
    - image_path: path to the image file (POSIX-style relative to repo root when possible)
    - label: 0 (normal) or 1 (TB)
    - source: dataset identifier ("montgomery", "shenzhen", "tbx11k")
    - patient_id: deterministic patient identifier derived from filename
    - width, height: image dimensions in pixels
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import pandas as pd
from PIL import Image

from tbxray.config import REPO_ROOT, resolve_path

logger = logging.getLogger(__name__)

MANIFEST_COLUMNS = ["image_path", "label", "source", "patient_id", "width", "height"]

_NLM_PATTERN = re.compile(r"^(?:MCUCXR|CHNCXR)_(\d+)_([01])\.png$", re.IGNORECASE)
_IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


def _format_path(path: Path) -> str:
    """Return POSIX path relative to repo root when possible."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _image_size(path: Path) -> tuple[int, int]:
    """Read (width, height) from an image header without decoding full pixels."""
    with Image.open(path) as img:
        return int(img.width), int(img.height)


def _scan_nlm_source(cxr_dir: Path, source: str) -> list[dict[str, object]]:
    """Scan a Montgomery or Shenzhen ``CXR_png`` directory.

    Filename convention: ``MCUCXR_0001_0.png`` or ``CHNCXR_0001_1.png``,
    where the trailing digit is 0 (normal) or 1 (TB) and the middle digits
    form the patient/case ID (one PA image per patient as documented by NLM).
    """
    rows: list[dict[str, object]] = []
    if not cxr_dir.is_dir():
        return rows
    for img_path in sorted(cxr_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in _IMAGE_EXTS:
            continue
        match = _NLM_PATTERN.match(img_path.name)
        if not match:
            logger.warning("Skipping unrecognized %s filename: %s", source, img_path.name)
            continue
        case_id, label_str = match.group(1), match.group(2)
        width, height = _image_size(img_path)
        rows.append(
            {
                "image_path": _format_path(img_path),
                "label": int(label_str),
                "source": source,
                "patient_id": f"{source}_{case_id}",
                "width": width,
                "height": height,
            }
        )
    return rows


def _scan_tbx11k(tbx_dir: Path) -> list[dict[str, object]]:
    """Scan a TBX11K directory for binary normal-vs-TB classification.

    Uses ``imgs/health/`` (label=0) and ``imgs/tb/`` (label=1). ``imgs/sick/``
    is excluded because it contains non-TB pathologies. Because TBX11K does
    not expose a multi-view patient ID in filenames, each image stem is used
    as its ``patient_id``.
    """
    rows: list[dict[str, object]] = []
    mapping = [("health", 0), ("tb", 1)]
    for subdir, label in mapping:
        folder = tbx_dir / "imgs" / subdir
        if not folder.is_dir():
            continue
        for img_path in sorted(folder.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in _IMAGE_EXTS:
                continue
            width, height = _image_size(img_path)
            rows.append(
                {
                    "image_path": _format_path(img_path),
                    "label": label,
                    "source": "tbx11k",
                    "patient_id": f"tbx11k_{img_path.stem}",
                    "width": width,
                    "height": height,
                }
            )
    return rows


def build_manifest(
    raw_dir: str | Path = "data/raw",
    output_path: str | Path | None = "data/manifests/manifest.csv",
) -> pd.DataFrame:
    """Build a unified manifest DataFrame across all available datasets.

    Args:
        raw_dir: Root directory containing extracted dataset folders.
        output_path: Optional CSV path to write the manifest to.

    Returns:
        DataFrame with columns defined in ``MANIFEST_COLUMNS``.
    """
    root = resolve_path(raw_dir)
    rows: list[dict[str, object]] = []
    rows.extend(_scan_nlm_source(root / "MontgomerySet" / "CXR_png", "montgomery"))
    rows.extend(_scan_nlm_source(root / "ChinaSet_AllFiles" / "CXR_png", "shenzhen"))
    rows.extend(_scan_tbx11k(root / "TBX11K"))

    df = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    if not df.empty:
        df = df.sort_values(["source", "image_path"]).reset_index(drop=True)

    if output_path is not None:
        out = resolve_path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        logger.info("Wrote manifest with %d rows to %s", len(df), out)

    return df


def validate_manifest(df: pd.DataFrame, base_dir: str | Path | None = None) -> list[str]:
    """Validate manifest schema and integrity invariants.

    Args:
        df: Manifest DataFrame to validate.
        base_dir: Optional root directory used to resolve relative ``image_path`` entries.
            Defaults to the repository root.

    Returns:
        List of error messages. An empty list means validation passed.
    """
    errors: list[str] = []
    missing_cols = [c for c in MANIFEST_COLUMNS if c not in df.columns]
    if missing_cols:
        return [f"Missing required columns: {missing_cols}"]

    if df.empty:
        return ["Manifest is empty"]

    if df["image_path"].duplicated().any():
        dups = df.loc[df["image_path"].duplicated(), "image_path"].tolist()
        errors.append(f"Duplicate image paths found ({len(dups)}): {dups[:5]}")

    invalid_labels = sorted(set(df["label"].dropna().unique()) - {0, 1})
    if df["label"].isna().any() or invalid_labels:
        errors.append(f"Invalid or missing labels found: {invalid_labels}")

    for col in ("source", "patient_id"):
        if df[col].isna().any() or (df[col].astype(str).str.strip() == "").any():
            errors.append(f"Missing or blank values in column '{col}'")

    if (df["width"] <= 0).any() or (df["height"] <= 0).any():
        errors.append("Image dimensions (width, height) must be positive")

    root = resolve_path(base_dir) if base_dir is not None else REPO_ROOT
    missing_files: list[str] = []
    for raw_path in df["image_path"].astype(str):
        candidate = Path(raw_path)
        full_path = candidate if candidate.is_absolute() else root / candidate
        if not full_path.is_file():
            missing_files.append(raw_path)
    if missing_files:
        errors.append(f"Missing image files ({len(missing_files)}): {missing_files[:5]}")

    return errors


def main() -> None:
    """CLI entry point to build and validate the unified manifest."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Build unified TB CXR manifest CSV")
    parser.add_argument("--raw-dir", default="data/raw", help="Root raw data directory")
    parser.add_argument(
        "--output",
        default="data/manifests/manifest.csv",
        help="Destination CSV path",
    )
    args = parser.parse_args()

    df = build_manifest(raw_dir=args.raw_dir, output_path=args.output)
    errors = validate_manifest(df)
    if errors:
        for err in errors:
            logger.error("Validation error: %s", err)
        raise SystemExit(1)

    counts = df.groupby(["source", "label"]).size().unstack(fill_value=0)
    logger.info("Manifest valid (%d images).\n%s", len(df), counts.to_string())


if __name__ == "__main__":
    main()
