"""Dataset download and availability check helpers.

Supports automatic download of Montgomery and Shenzhen archives from a
verified Hugging Face mirror of the NLM/NIH collections. TBX11K requires
manual download from Kaggle (or user-provided credentials).
"""

from __future__ import annotations

import argparse
import logging
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from tbxray.config import resolve_path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DatasetSpec:
    """Metadata and mirror URL for a supported chest X-ray dataset."""

    name: str
    archive_name: str
    extracted_dir: str
    mirror_url: str | None
    approx_size: str
    manual_note: str


DATASETS: dict[str, DatasetSpec] = {
    "montgomery": DatasetSpec(
        name="montgomery",
        archive_name="MontgomerySet.zip",
        extracted_dir="MontgomerySet",
        mirror_url=(
            "https://huggingface.co/datasets/Famatsu123/"
            "montgomery-shenzhen-tuberculosis-cxr/resolve/main/MontgomerySet.zip"
        ),
        approx_size="~617 MB",
        manual_note="See data/README.md for official NLM URL and mirror details.",
    ),
    "shenzhen": DatasetSpec(
        name="shenzhen",
        archive_name="ChinaSet_AllFiles.zip",
        extracted_dir="ChinaSet_AllFiles",
        mirror_url=(
            "https://huggingface.co/datasets/Famatsu123/"
            "montgomery-shenzhen-tuberculosis-cxr/resolve/main/ChinaSet_AllFiles.zip"
        ),
        approx_size="~3.77 GB",
        manual_note="See data/README.md for official NLM URL and mirror details.",
    ),
    "tbx11k": DatasetSpec(
        name="tbx11k",
        archive_name="TBX11K.zip",
        extracted_dir="TBX11K",
        mirror_url=None,
        approx_size="~1.8 GB (varies by Kaggle package)",
        manual_note=(
            "TBX11K requires manual download from Kaggle into data/raw/TBX11K/. "
            "See data/README.md for exact instructions."
        ),
    ),
}


def check_available(raw_dir: str | Path = "data/raw") -> dict[str, bool]:
    """Return a mapping of dataset name -> whether its extracted folder exists."""
    root = resolve_path(raw_dir)
    return {name: (root / spec.extracted_dir).is_dir() for name, spec in DATASETS.items()}


def download_dataset(
    name: str,
    raw_dir: str | Path = "data/raw",
    extract: bool = True,
    force: bool = False,
) -> Path:
    """Download and optionally extract a supported dataset.

    Args:
        name: One of ``montgomery``, ``shenzhen``, ``tbx11k``.
        raw_dir: Destination directory for raw archives and extracted folders.
        extract: Whether to extract the zip archive after downloading.
        force: If True, re-download even if the archive already exists.

    Returns:
        Path to the extracted directory (or archive if ``extract=False``).

    Raises:
        ValueError: For unknown dataset names or datasets requiring manual download.
    """
    if name not in DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Expected one of: {list(DATASETS)}")
    spec = DATASETS[name]
    if spec.mirror_url is None:
        raise ValueError(spec.manual_note)

    root = resolve_path(raw_dir)
    root.mkdir(parents=True, exist_ok=True)
    archive_path = root / spec.archive_name
    extracted_path = root / spec.extracted_dir

    if extracted_path.is_dir() and not force:
        logger.info("Dataset '%s' already extracted at %s", name, extracted_path)
        return extracted_path

    if not archive_path.is_file() or force:
        logger.info("Downloading %s (%s) from %s", name, spec.approx_size, spec.mirror_url)
        req = urllib.request.Request(spec.mirror_url, headers={"User-Agent": "tbxray/0.1"})
        with urllib.request.urlopen(req, timeout=60) as resp, archive_path.open("wb") as dst:
            shutil.copyfileobj(resp, dst)
        logger.info("Saved %s (%d bytes)", archive_path, archive_path.stat().st_size)

    if extract:
        logger.info("Extracting %s into %s", archive_path, root)
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(root)
        return extracted_path
    return archive_path


def main() -> None:
    """CLI entry point for checking or downloading datasets."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="TB chest X-ray dataset helper")
    parser.add_argument("--check", action="store_true", help="Report local dataset status")
    parser.add_argument(
        "--dataset",
        choices=list(DATASETS),
        help="Dataset to download from mirror",
    )
    parser.add_argument("--raw-dir", default="data/raw", help="Raw data directory")
    parser.add_argument("--force", action="store_true", help="Re-download if present")
    args = parser.parse_args()

    if args.check or not args.dataset:
        status = check_available(args.raw_dir)
        for name, present in status.items():
            state = "PRESENT" if present else "MISSING"
            logger.info("%s: %s (%s)", name, state, DATASETS[name].approx_size)
        return

    download_dataset(args.dataset, raw_dir=args.raw_dir, force=args.force)


if __name__ == "__main__":
    main()
