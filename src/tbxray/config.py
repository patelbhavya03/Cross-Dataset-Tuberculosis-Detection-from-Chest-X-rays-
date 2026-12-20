"""Configuration loading utilities.

Loads YAML experiment configs into plain dictionaries and provides
path helpers rooted at the repository directory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config file and return it as a dictionary.

    Args:
        path: Path to the YAML file. Relative paths are resolved against the repo root.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If the file does not contain a mapping.
    """
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping, got {type(data).__name__}")
    return data


def resolve_path(relative: str | Path) -> Path:
    """Resolve a path relative to the repository root."""
    candidate = Path(relative)
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate
