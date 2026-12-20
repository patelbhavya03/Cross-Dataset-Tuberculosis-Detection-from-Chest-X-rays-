"""Phase 0 smoke tests: package imports and default config loads."""

from __future__ import annotations

import tbxray
from tbxray.config import load_config, resolve_path


def test_package_imports() -> None:
    """Package exposes a version and the medical disclaimer."""
    assert tbxray.__version__ == "0.1.0"
    assert "research demo" in tbxray.DISCLAIMER
    assert "not a medical diagnosis" in tbxray.DISCLAIMER


def test_default_config_loads() -> None:
    """Default YAML config is readable and contains expected keys."""
    cfg = load_config("configs/default.yaml")
    assert cfg["seed"] == 42
    assert cfg["image_size"] == 224
    assert cfg["model"]["name"] == "resnet50"
    assert resolve_path("configs/default.yaml").is_file()
