"""Loss functions for binary TB classification."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as nn_func


class BinaryFocalLossWithLogits(nn.Module):
    """Binary focal loss operating directly on raw logits for numerical stability."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute mean binary focal loss."""
        bce = nn_func.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        alpha_factor = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
        focal_weight = alpha_factor * (1.0 - pt).pow(self.gamma)
        return (focal_weight * bce).mean()


def build_loss(
    loss_name: str = "bce",
    pos_weight: float | None = None,
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
) -> nn.Module:
    """Create a binary classification loss module.

    Args:
        loss_name: ``"bce"`` or ``"focal"``.
        pos_weight: Optional positive-class weight for ``bce`` (imbalanced data).
        focal_alpha: Alpha balancing factor for focal loss.
        focal_gamma: Focusing parameter for focal loss.
    """
    key = loss_name.lower()
    if key == "bce":
        weight = torch.tensor([pos_weight], dtype=torch.float32) if pos_weight is not None else None
        return nn.BCEWithLogitsLoss(pos_weight=weight)
    if key == "focal":
        return BinaryFocalLossWithLogits(alpha=focal_alpha, gamma=focal_gamma)
    raise ValueError(f"Unsupported loss '{loss_name}'. Expected 'bce' or 'focal'.")
