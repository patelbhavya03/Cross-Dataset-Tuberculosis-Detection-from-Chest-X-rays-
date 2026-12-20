"""Phase 3 tests: model factory, losses, overfit-one-batch, smoke run, checkpoints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from tbxray.models.checkpoint import load_checkpoint, save_checkpoint, seed_everything
from tbxray.models.factory import build_model
from tbxray.models.losses import build_loss
from tbxray.models.train import fit_from_dataframes


def _make_tiny_dfs(
    tmp_path: Path, n_train: int = 8, n_val: int = 4
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create tiny synthetic train/val DataFrames with class-separable brightness."""
    img_dir = tmp_path / "imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    def _build(count: int, prefix: str) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for i in range(count):
            label = i % 2
            base = 60 if label == 0 else 190
            arr = np.clip(base + rng.normal(0, 12, (64, 64)), 0, 255).astype(np.uint8)
            p = img_dir / f"{prefix}_{i}.png"
            Image.fromarray(arr, mode="L").save(p)
            rows.append(
                {
                    "image_path": str(p),
                    "label": label,
                    "source": "synthetic",
                    "patient_id": f"{prefix}_{i}",
                    "width": 64,
                    "height": 64,
                    "split": prefix,
                }
            )
        return pd.DataFrame(rows)

    return _build(n_train, "train"), _build(n_val, "val")


@pytest.mark.parametrize("name", ["resnet18", "densenet121", "efficientnet_b0"])
def test_model_factory_output_shape(name: str) -> None:
    """Model factory returns single-logit (B, 1) outputs."""
    model = build_model(name, pretrained=False, num_classes=1)
    model.eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 1)
    assert torch.isfinite(out).all()


def test_losses_produce_finite_scalar() -> None:
    """Both class-weighted BCE and focal loss produce valid scalars with gradients."""
    logits = torch.randn(6, 1, requires_grad=True)
    targets = torch.tensor([[0.0], [1.0], [0.0], [1.0], [1.0], [0.0]])

    for loss_fn in (build_loss("bce", pos_weight=1.5), build_loss("focal")):
        loss = loss_fn(logits, targets)
        assert loss.ndim == 0
        assert torch.isfinite(loss)
        loss.backward(retain_graph=True)


def test_overfit_one_batch() -> None:
    """Model can drive loss near zero on a single tiny synthetic batch."""
    seed_everything(42)
    model = build_model("resnet18", pretrained=False, num_classes=1, drop_rate=0.0)
    criterion = build_loss("bce")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    x = torch.randn(4, 3, 64, 64)
    y = torch.tensor([[0.0], [1.0], [0.0], [1.0]])

    model.train()
    initial_loss = 0.0
    final_loss = 0.0
    for step in range(35):
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        if step == 0:
            initial_loss = float(loss.item())
        final_loss = float(loss.item())

    assert final_loss < initial_loss
    assert final_loss < 0.05


def test_smoke_run_and_mlflow_tracking(tmp_path: Path) -> None:
    """2-epoch smoke run completes, logs an MLflow run, and saves a checkpoint."""
    train_df, val_df = _make_tiny_dfs(tmp_path)
    ckpt = tmp_path / "best.pt"
    mlruns_dir = tmp_path / "mlruns"
    cfg = {
        "run_name": "unit_smoke",
        "seed": 42,
        "image_size": 64,
        "data": {"use_clahe": False, "strong_aug": False},
        "model": {"name": "resnet18", "pretrained": False, "drop_rate": 0.0},
        "train": {
            "batch_size": 4,
            "epochs": 2,
            "lr": 1e-3,
            "scheduler": "cosine",
            "loss": "bce",
            "early_stopping_patience": 3,
            "amp": False,
            "device": "cpu",
        },
        "mlflow": {
            "tracking_uri": f"file:{mlruns_dir.as_posix()}",
            "experiment_name": "test-smoke",
        },
    }

    result = fit_from_dataframes(
        train_df,
        val_df,
        cfg,
        checkpoint_path=ckpt,
        base_dir=tmp_path,
        log_mlflow=True,
    )
    assert ckpt.is_file()
    assert len(result["history"]) == 2
    assert result["mlflow_run_id"] is not None
    assert mlruns_dir.is_dir()


def test_checkpoint_reproduces_identical_predictions(tmp_path: Path) -> None:
    """Reloading a saved checkpoint produces identical eval predictions."""
    seed_everything(7)
    model = build_model("resnet18", pretrained=False, num_classes=1, drop_rate=0.0)
    model.eval()
    x = torch.randn(3, 3, 64, 64)
    with torch.no_grad():
        expected = model(x)

    ckpt = save_checkpoint(
        model,
        tmp_path / "ckpt.pt",
        model_name="resnet18",
        epoch=1,
        val_auroc=0.9,
        config={"model": {"drop_rate": 0.0}},
    )
    reloaded, payload = load_checkpoint(ckpt, device="cpu")
    with torch.no_grad():
        actual = reloaded(x)

    assert payload["epoch"] == 1
    assert torch.allclose(expected, actual, atol=1e-6)
