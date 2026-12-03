"""U-Net with a ResNet-34 encoder initialised from torchvision's ImageNet weights (D7).

We build the smp U-Net without weights and load torchvision's `ResNet34_Weights.IMAGENET1K_V1`
(BSD-3 licence, no acceptance step) into the encoder, so the pretrained source is unambiguous.
"""
from __future__ import annotations

import segmentation_models_pytorch as smp
import torch


def load_torchvision_resnet34(encoder: torch.nn.Module, weights_path: str | None = None) -> None:
    """Load ImageNet ResNet-34 weights into an smp ResNet encoder (keys match torchvision, minus fc).

    weights_path: a local copy of the torchvision checkpoint (resnet34-b627a593.pth), e.g. when
    the Kaggle notebook has no internet. Otherwise torchvision downloads and caches it.
    """
    if weights_path:
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
    else:
        from torchvision.models import ResNet34_Weights, resnet34
        state = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1).state_dict()
    state = {k: v for k, v in state.items() if not k.startswith("fc.")}
    encoder.load_state_dict(state, strict=True)


def build_model(pretrained: bool = True, weights_path: str | None = None) -> torch.nn.Module:
    """Single-channel logits (B, 1, H, W) for the road band."""
    model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
    if pretrained:
        load_torchvision_resnet34(model.encoder, weights_path)
    return model


class BceDiceLoss(torch.nn.Module):
    """BCE + soft Dice on logits. Dice is computed over the whole batch so empty tiles are fine."""

    def __init__(self, bce_weight: float = 0.5, smooth: float = 1.0):
        super().__init__()
        self.bce = torch.nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prob = torch.sigmoid(logits)
        inter = (prob * target).sum()
        dice = 1 - (2 * inter + self.smooth) / (prob.sum() + target.sum() + self.smooth)
        return self.bce_weight * self.bce(logits, target) + (1 - self.bce_weight) * dice
