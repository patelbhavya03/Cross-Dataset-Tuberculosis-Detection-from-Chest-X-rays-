"""Training loop for TB chest X-ray classifiers with MLflow tracking."""

from __future__ import annotations

import argparse
import logging
import time
import tracemalloc
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LRScheduler, OneCycleLR
from torch.utils.data import DataLoader

from tbxray.config import load_config, resolve_path
from tbxray.data.dataset import TBXrayDataset
from tbxray.data.transforms import build_transforms
from tbxray.models.checkpoint import save_checkpoint, seed_everything
from tbxray.models.factory import build_model
from tbxray.models.losses import build_loss

logger = logging.getLogger(__name__)


def _select_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def _compute_auroc(targets: np.ndarray, probs: np.ndarray) -> float:
    """Compute AUROC safely, returning 0.5 when only one class is present."""
    if len(targets) == 0 or len(np.unique(targets)) < 2:
        return 0.5
    return float(roc_auc_score(targets, probs))


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    *,
    grad_clip: float = 1.0,
    use_amp: bool = False,
    scaler: torch.amp.GradScaler | None = None,
    scheduler: LRScheduler | None = None,
    step_scheduler_per_batch: bool = False,
) -> float:
    """Run one training epoch and return mean loss."""
    model.train()
    total_loss = 0.0
    n_samples = 0
    amp_enabled = use_amp and device.type == "cuda"

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device).unsqueeze(1)
        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels)

        if amp_enabled and scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        if scheduler is not None and step_scheduler_per_batch:
            scheduler.step()

        bs = images.size(0)
        total_loss += float(loss.item()) * bs
        n_samples += bs

    return total_loss / max(n_samples, 1)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    """Evaluate a model on a DataLoader and return loss, AUROC, probs, and targets."""
    model.eval()
    total_loss = 0.0
    n_samples = 0
    all_targets: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for images, labels in loader:
        images = images.to(device)
        labels_col = labels.to(device).unsqueeze(1)
        logits = model(images)
        loss = criterion(logits, labels_col)
        probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()

        bs = images.size(0)
        total_loss += float(loss.item()) * bs
        n_samples += bs
        all_targets.append(labels.numpy())
        all_probs.append(probs)

    targets = np.concatenate(all_targets) if all_targets else np.array([], dtype=np.float32)
    probs_arr = np.concatenate(all_probs) if all_probs else np.array([], dtype=np.float32)
    return {
        "loss": total_loss / max(n_samples, 1),
        "auroc": _compute_auroc(targets, probs_arr),
        "targets": targets,
        "probs": probs_arr,
    }


def _build_scheduler(
    optimizer: torch.optim.Optimizer,
    name: str,
    epochs: int,
    steps_per_epoch: int,
    lr: float,
) -> tuple[LRScheduler | None, bool]:
    key = name.lower()
    if key == "cosine":
        return CosineAnnealingLR(optimizer, T_max=max(epochs, 1)), False
    if key == "onecycle":
        sched = OneCycleLR(
            optimizer,
            max_lr=lr,
            epochs=max(epochs, 1),
            steps_per_epoch=max(steps_per_epoch, 1),
        )
        return sched, True
    if key in {"none", ""}:
        return None, False
    raise ValueError(f"Unsupported scheduler '{name}'. Expected 'cosine', 'onecycle', or 'none'.")


def fit_from_dataframes(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    config: dict[str, Any],
    *,
    checkpoint_path: str | Path = "artifacts/best_model.pt",
    base_dir: str | Path | None = None,
    log_mlflow: bool = True,
) -> dict[str, Any]:
    """Train a classifier using explicit train/val DataFrames and a config dict.

    Returns a summary dictionary with history, best validation AUROC, timing,
    peak memory (MB), checkpoint path, and optional MLflow run ID.
    """
    seed = int(config.get("seed", 42))
    seed_everything(seed)

    model_cfg = config.get("model", {})
    train_cfg = config.get("train", {})
    data_cfg = config.get("data", {})
    mlflow_cfg = config.get("mlflow", {})

    image_size = int(config.get("image_size", 224))
    use_clahe = bool(data_cfg.get("use_clahe", False))
    strong_aug = bool(data_cfg.get("strong_aug", False))
    batch_size = int(train_cfg.get("batch_size", 16))
    epochs = int(train_cfg.get("epochs", 5))
    lr = float(train_cfg.get("lr", 3e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    patience = int(train_cfg.get("early_stopping_patience", 3))
    scheduler_name = str(train_cfg.get("scheduler", "cosine"))
    loss_name = str(train_cfg.get("loss", "bce"))
    pos_weight = train_cfg.get("pos_weight")
    use_amp = bool(train_cfg.get("amp", True))
    device = _select_device(str(train_cfg.get("device", "auto")))

    train_ds = TBXrayDataset(
        train_df,
        transform=build_transforms(image_size=image_size, is_train=True, strong_aug=strong_aug),
        use_clahe=use_clahe,
        base_dir=base_dir,
    )
    val_ds = TBXrayDataset(
        val_df,
        transform=build_transforms(image_size=image_size, is_train=False),
        use_clahe=use_clahe,
        base_dir=base_dir,
    )

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, max(len(train_ds), 1)),
        shuffle=True,
        generator=gen,
        num_workers=0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(batch_size, max(len(val_ds), 1)),
        shuffle=False,
        num_workers=0,
    )

    model_name = str(model_cfg.get("name", "resnet18"))
    pretrained = bool(model_cfg.get("pretrained", True))
    drop_rate = float(model_cfg.get("drop_rate", 0.2))
    model = build_model(model_name, pretrained=pretrained, num_classes=1, drop_rate=drop_rate).to(
        device
    )

    criterion = build_loss(
        loss_name=loss_name,
        pos_weight=float(pos_weight) if pos_weight is not None else None,
        focal_alpha=float(train_cfg.get("focal_alpha", 0.25)),
        focal_gamma=float(train_cfg.get("focal_gamma", 2.0)),
    ).to(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler, step_per_batch = _build_scheduler(
        optimizer, scheduler_name, epochs, len(train_loader), lr
    )
    scaler = torch.amp.GradScaler("cuda") if (use_amp and device.type == "cuda") else None

    ckpt_out = resolve_path(checkpoint_path)
    best_auroc = -1.0
    best_epoch = -1
    no_improve = 0
    history: list[dict[str, float]] = []
    epoch_times: list[float] = []

    tracemalloc.start()
    run_id: str | None = None

    def _run_epochs() -> None:
        nonlocal best_auroc, best_epoch, no_improve
        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            train_loss = train_one_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                device,
                grad_clip=grad_clip,
                use_amp=use_amp,
                scaler=scaler,
                scheduler=scheduler,
                step_scheduler_per_batch=step_per_batch,
            )
            if scheduler is not None and not step_per_batch:
                scheduler.step()

            val_metrics = evaluate_loader(model, val_loader, criterion, device)
            elapsed = time.perf_counter() - t0
            epoch_times.append(elapsed)

            rec = {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "val_loss": float(val_metrics["loss"]),
                "val_auroc": float(val_metrics["auroc"]),
                "epoch_sec": elapsed,
            }
            history.append(rec)
            logger.info(
                "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | val_auroc=%.4f | %.2fs",
                epoch,
                epochs,
                train_loss,
                rec["val_loss"],
                rec["val_auroc"],
                elapsed,
            )
            if log_mlflow:
                mlflow.log_metrics(
                    {
                        "train_loss": train_loss,
                        "val_loss": rec["val_loss"],
                        "val_auroc": rec["val_auroc"],
                        "epoch_sec": elapsed,
                    },
                    step=epoch,
                )

            if rec["val_auroc"] > best_auroc:
                best_auroc = rec["val_auroc"]
                best_epoch = epoch
                no_improve = 0
                save_checkpoint(
                    model,
                    ckpt_out,
                    model_name=model_name,
                    epoch=epoch,
                    val_auroc=best_auroc,
                    config=config,
                )
            else:
                no_improve += 1
                if patience > 0 and no_improve >= patience:
                    logger.info("Early stopping triggered at epoch %d", epoch)
                    break

    if log_mlflow:
        tracking_uri = str(mlflow_cfg.get("tracking_uri", "file:./mlruns"))
        experiment_name = str(mlflow_cfg.get("experiment_name", "tb-xray"))
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name=str(config.get("run_name", model_name))) as run:
            run_id = run.info.run_id
            mlflow.log_params(
                {
                    "seed": seed,
                    "model_name": model_name,
                    "pretrained": pretrained,
                    "image_size": image_size,
                    "use_clahe": use_clahe,
                    "strong_aug": strong_aug,
                    "batch_size": batch_size,
                    "epochs": epochs,
                    "lr": lr,
                    "loss": loss_name,
                    "scheduler": scheduler_name,
                    "device": str(device),
                    "train_rows": len(train_df),
                    "val_rows": len(val_df),
                }
            )
            _run_epochs()
            mlflow.log_metric("best_val_auroc", best_auroc)
            if ckpt_out.is_file():
                mlflow.log_artifact(str(ckpt_out))
    else:
        _run_epochs()

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "best_val_auroc": best_auroc,
        "best_epoch": best_epoch,
        "history": history,
        "mean_epoch_sec": float(np.mean(epoch_times)) if epoch_times else 0.0,
        "peak_memory_mb": round(peak_bytes / (1024 * 1024), 2),
        "checkpoint_path": str(ckpt_out),
        "mlflow_run_id": run_id,
        "device": str(device),
    }


def main() -> None:
    """CLI entry point for config-driven training."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Train TB CXR classifier")
    parser.add_argument("--config", default="configs/train_default.yaml")
    parser.add_argument("--checkpoint", default="artifacts/best_model.pt")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    splits_path = resolve_path(
        cfg.get("data", {}).get("splits_csv", "data/manifests/splits/all_splits.csv")
    )
    df = pd.read_csv(splits_path)

    source_filter = cfg.get("data", {}).get("source")
    if source_filter:
        df = df[df["source"] == source_filter]

    train_df = df[df["split"] == "train"].copy()
    val_df = df[df["split"] == "val"].copy()

    max_train = cfg.get("train", {}).get("max_train_samples")
    max_val = cfg.get("train", {}).get("max_val_samples")
    if max_train:
        train_df = train_df.head(int(max_train))
    if max_val:
        val_df = val_df.head(int(max_val))

    result = fit_from_dataframes(
        train_df,
        val_df,
        cfg,
        checkpoint_path=args.checkpoint,
        log_mlflow=not args.no_mlflow,
    )
    logger.info(
        "Done | best_val_auroc=%.4f (epoch %d) | %.2fs/epoch | peak_mem=%.1f MB | run_id=%s",
        result["best_val_auroc"],
        result["best_epoch"],
        result["mean_epoch_sec"],
        result["peak_memory_mb"],
        result["mlflow_run_id"],
    )


if __name__ == "__main__":
    main()
