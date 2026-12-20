"""Model factory built on ``timm`` for binary TB detection (single logit)."""

from __future__ import annotations

import timm
import torch.nn as nn

MODEL_ALIASES: dict[str, str] = {
    "resnet50": "resnet50",
    "densenet121": "densenet121",
    "efficientnet": "efficientnet_b0",
    "efficientnet_b0": "efficientnet_b0",
    "convnext_tiny": "convnext_tiny",
    "resnet18": "resnet18",
}


def build_model(
    name: str = "resnet50",
    pretrained: bool = True,
    num_classes: int = 1,
    drop_rate: float = 0.2,
) -> nn.Module:
    """Instantiate a ``timm`` classification model with single-logit output.

    Args:
        name: Architecture alias or exact ``timm`` model name.
        pretrained: Whether to download/load ImageNet pretrained weights.
        num_classes: Output logits (1 for binary BCE/focal loss).
        drop_rate: Classifier dropout rate.

    Returns:
        PyTorch ``nn.Module`` mapping ``(B, 3, H, W)`` to ``(B, num_classes)``.
    """
    timm_name = MODEL_ALIASES.get(name.lower(), name)
    return timm.create_model(
        timm_name,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=drop_rate,
    )


def list_supported_models() -> list[str]:
    """Return sorted list of canonical model aliases."""
    return sorted(MODEL_ALIASES.keys())
