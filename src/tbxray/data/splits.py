"""Deterministic patient-level stratified train/val/test splitting.

Guarantees that no ``patient_id`` appears in more than one split within a
source (and across the combined split table).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from tbxray.config import resolve_path

logger = logging.getLogger(__name__)


def split_source_patients(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign each patient in a single-source DataFrame to train/val/test.

    Stratifies at the *patient* level using each patient's max label so that
    all images for a patient stay together in one split.
    """
    if not abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    patients = (
        df.groupby("patient_id", as_index=False)["label"]
        .max()
        .sort_values("patient_id")
        .reset_index(drop=True)
    )
    stratify_all = patients["label"] if patients["label"].value_counts().min() >= 2 else None

    train_ids, temp_ids = train_test_split(
        patients["patient_id"],
        train_size=train_ratio,
        random_state=seed,
        stratify=stratify_all,
    )
    temp_df = patients[patients["patient_id"].isin(temp_ids)]
    relative_val = val_ratio / (val_ratio + test_ratio)
    stratify_temp = temp_df["label"] if temp_df["label"].value_counts().min() >= 2 else None

    val_ids, test_ids = train_test_split(
        temp_df["patient_id"],
        train_size=relative_val,
        random_state=seed,
        stratify=stratify_temp,
    )

    id_to_split: dict[str, str] = {}
    for pid in train_ids:
        id_to_split[str(pid)] = "train"
    for pid in val_ids:
        id_to_split[str(pid)] = "val"
    for pid in test_ids:
        id_to_split[str(pid)] = "test"

    out = df.copy()
    out["split"] = out["patient_id"].astype(str).map(id_to_split)
    return out


def create_splits(
    manifest: pd.DataFrame | str | Path = "data/manifests/manifest.csv",
    output_dir: str | Path | None = "data/manifests/splits",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Create deterministic patient-level stratified splits per source.

    Saves one CSV per source (``{source}_splits.csv``) and a combined
    ``all_splits.csv`` when ``output_dir`` is provided.
    """
    df = pd.read_csv(resolve_path(manifest)) if isinstance(manifest, str | Path) else manifest

    parts: list[pd.DataFrame] = []
    for source, group in sorted(df.groupby("source"), key=lambda item: str(item[0])):
        part = split_source_patients(
            group,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
        )
        parts.append(part)
        if output_dir is not None:
            out_dir = resolve_path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            part.to_csv(out_dir / f"{source}_splits.csv", index=False)

    combined = pd.concat(parts, ignore_index=True)
    if output_dir is not None:
        out_dir = resolve_path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        combined.to_csv(out_dir / "all_splits.csv", index=False)
        logger.info("Saved splits for %d images to %s", len(combined), out_dir)
    return combined


def check_no_patient_leakage(df: pd.DataFrame) -> None:
    """Raise AssertionError if any ``patient_id`` appears in more than one split."""
    splits_per_patient = df.groupby("patient_id")["split"].nunique()
    leaked = splits_per_patient[splits_per_patient > 1]
    if not leaked.empty:
        raise AssertionError(
            f"Patient leakage detected across splits for {len(leaked)} patients: "
            f"{leaked.index.tolist()[:5]}"
        )


def main() -> None:
    """CLI entry point to create and verify patient-level stratified splits."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Create patient-level stratified splits")
    parser.add_argument("--manifest", default="data/manifests/manifest.csv")
    parser.add_argument("--output-dir", default="data/manifests/splits")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    combined = create_splits(args.manifest, output_dir=args.output_dir, seed=args.seed)
    check_no_patient_leakage(combined)
    summary = combined.groupby(["source", "split", "label"]).size().unstack(fill_value=0)
    logger.info("Splits verified (zero patient leakage).\n%s", summary.to_string())


if __name__ == "__main__":
    main()
