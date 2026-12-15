"""Segmentation models: single-channel logits (B, 1, H, W) for the road band.

- "resnet34" (default, D7): smp U-Net whose encoder gets torchvision's `ResNet34_Weights.IMAGENET1K_V1`
  (BSD-3 licence, no acceptance step), so the pretrained source is unambiguous.
- "dinov2_vits14" (allowed by D7 since 3 Dec, once declared on the forum): DINOv2 ViT-S/14 encoder with a light conv
  decoder. Weights: timm `vit_small_patch14_dinov2.lvd142m` (Hugging Face repo
  `timm/vit_small_patch14_dinov2.lvd142m`, a conversion of Meta's facebook/dinov2-small), licence
  tagged apache-2.0 in timm's metadata. Must be declared on the forum before any run (AGENTS.md).
- "convnext_small" (approved in D7 and declared on the forum, 6 Dec): smp U-Net with timm
  ConvNeXt-Small (V1) at native 256 px;
  weights `convnext_small.fb_in22k_ft_in1k` (ImageNet-22k pretrain, ImageNet-1k fine-tune, Meta).
  Licence checked 6 Dec: upstream facebookresearch/ConvNeXt is MIT, the timm Hugging Face card says
  apache-2.0, no gating; neither states a weights-specific licence. Never ConvNeXt-V2 (CC-BY-NC
  weights) or `dinov3_*` tags.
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


def load_timm_features(features: torch.nn.Module, tag: str, weights_path: str | None = None) -> None:
    """Load the pretrained weights of timm `tag` into an smp `tu-` encoder (timm FeatureListNet).

    Builds the same features_only model with the explicit tag, so the weight source is unambiguous
    (smp's encoder_weights="imagenet" would pick timm's default tag). Keys must match exactly.
    """
    import timm

    overlay = {"file": weights_path} if weights_path else None
    ref = timm.create_model(
        tag,
        pretrained=True,
        features_only=True,
        out_indices=features.feature_info.out_indices,
        pretrained_cfg_overlay=overlay,
    )
    features.load_state_dict(ref.state_dict(), strict=True)


ENCODERS = ("resnet34", "dinov2_vits14", "convnext_small", "dinov3_vitl16_sat", "dinov3_vitl16_sat_r34")
VIT_ENCODERS = ("dinov2_vits14", "dinov3_vitl16_sat", "dinov3_vitl16_sat_r34")
CONVNEXT_TIMM_TAG = "convnext_small.fb_in22k_ft_in1k"
DINOV2_TIMM_NAME = "vit_small_patch14_dinov2.lvd142m"
DINOV2_INPUT = 448  # 256 px tile resized to 448 -> 32 x 32 tokens of 14 px (8 px of the original)
DINOV2_LAYERS = (2, 5, 8, 11)  # blocks whose outputs feed the decoder
# E12 (D7 updated by Pablo, 10 Dec): DINOv3 ViT-L/16 pretrained on SAT-493M (satellite imagery), timm tag below
# (Hugging Face repo timm/vit_large_patch16_dinov3.sat493m, not gated; DINOv3 License, copy in outputs/dinov3_license/).
# 256 px tile -> 16 x 16 tokens of 16 px. Same decoder as DINOv2; 4 blocks at the same relative depths.
DINOV3_SAT_TAG = "vit_large_patch16_dinov3.sat493m"
DINOV3_LAYERS = (5, 11, 17, 23)
DINOV3_SAT_MEAN = (0.430, 0.411, 0.296)  # the tag's pretrained_cfg (timm 1.0.31): not ImageNet's statistics
DINOV3_SAT_STD = (0.213, 0.156, 0.143)
IMAGENET_MEAN = (0.485, 0.456, 0.406)  # what roadseg.dataset applies to every tile
IMAGENET_STD = (0.229, 0.224, 0.225)


def _conv_block(cin: int, cout: int) -> torch.nn.Sequential:
    return torch.nn.Sequential(
        torch.nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        torch.nn.BatchNorm2d(cout),
        torch.nn.ReLU(inplace=True),
        torch.nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        torch.nn.BatchNorm2d(cout),
        torch.nn.ReLU(inplace=True),
    )


class DinoV2Seg(torch.nn.Module):
    """DINOv2 ViT-S/14 features (4 blocks, 1/8 of the tile) + conv stem skips at 1/1, 1/2, 1/4.

    The ViT alone sees 8 px per token, too coarse for a 1 m (3.4 px) buffer, so a shallow CNN on the
    full-resolution image supplies the fine detail through U-Net style skips.
    """

    def __init__(
        self,
        pretrained: bool = True,
        weights_path: str | None = None,
        input_size: int = DINOV2_INPUT,
        timm_name: str = DINOV2_TIMM_NAME,
        layers: tuple = DINOV2_LAYERS,
        patch: int = 14,
        vit_stats: tuple | None = None,
        cnn_branch: str | None = None,
    ):
        """timm_name / layers / patch: other ViTs (roadseg.bench timing; E12 DINOv3). vit_stats = (mean, std) the
        ViT was pretrained with: the ImageNet-normalised tile is re-normalised to them for the ViT branch only
        (the conv stem keeps ImageNet normalisation). Buffers are not persistent: checkpoints keep their keys.
        cnn_branch="resnet34" (E16): the 1/2 and 1/4 skips come from torchvision's ImageNet ResNet-34 (conv1-bn-relu,
        then maxpool + layer1, 64 channels each, BSD-3, no acceptance step) instead of two shallow random conv blocks."""
        super().__init__()
        import timm

        if input_size % patch:
            raise ValueError(f"ViT input size must be a multiple of the {patch} px patch, got {input_size}")
        self.input_size = input_size
        self.layers = list(layers)
        if vit_stats is not None:
            mean, std = (torch.tensor(v, dtype=torch.float32).view(1, 3, 1, 1) for v in vit_stats)
            in_mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
            in_std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
            # x_vit = (x * in_std + in_mean - mean) / std = x * scale + shift
            self.register_buffer("vit_scale", in_std / std, persistent=False)
            self.register_buffer("vit_shift", (in_mean - mean) / std, persistent=False)
        else:
            self.vit_scale = self.vit_shift = None
        overlay = {"file": weights_path} if weights_path else None
        self.encoder = timm.create_model(
            timm_name, pretrained=pretrained, img_size=input_size, num_classes=0, pretrained_cfg_overlay=overlay
        )
        dim = self.encoder.embed_dim
        self.fuse = torch.nn.Sequential(
            torch.nn.Conv2d(dim * len(self.layers), 256, 1, bias=False),
            torch.nn.BatchNorm2d(256),
            torch.nn.ReLU(inplace=True),
        )
        self.stem1 = _conv_block(3, 32)  # 1/1
        self.cnn_branch = cnn_branch
        if cnn_branch == "resnet34":
            from torchvision.models import ResNet34_Weights, resnet34

            r = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
            self.stem2 = torch.nn.Sequential(r.conv1, r.bn1, r.relu)  # 1/2, 64 ch, from the image
            self.stem4 = torch.nn.Sequential(r.maxpool, r.layer1)  # 1/4, 64 ch
        elif cnn_branch is None:
            self.stem2 = torch.nn.Sequential(torch.nn.MaxPool2d(2), _conv_block(32, 64))  # 1/2
            self.stem4 = torch.nn.Sequential(torch.nn.MaxPool2d(2), _conv_block(64, 64))  # 1/4
        else:
            raise ValueError(f"unknown cnn_branch {cnn_branch!r}")
        self.dec4 = _conv_block(256 + 64, 128)
        self.dec2 = _conv_block(128 + 64, 64)
        self.dec1 = _conv_block(64 + 32, 32)
        self.head = torch.nn.Conv2d(32, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Decoder output at full resolution (B, 32, H, W), before the 1 x 1 head."""
        import torch.nn.functional as F

        h, w = x.shape[-2:]
        s1 = self.stem1(x)
        s2 = self.stem2(x if self.cnn_branch else s1)
        s4 = self.stem4(s2)
        xv = x if self.vit_scale is None else x * self.vit_scale + self.vit_shift
        if xv.shape[-2:] != (self.input_size, self.input_size):
            xv = F.interpolate(xv, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        feats = self.encoder.forward_intermediates(xv, indices=self.layers, output_fmt="NCHW", intermediates_only=True)
        f = self.fuse(torch.cat(feats, dim=1))  # (B, 256, n, n), n = input_size / patch (32 at 448 for 14 px)
        f = F.interpolate(f, size=s4.shape[-2:], mode="bilinear", align_corners=False)
        f = self.dec4(torch.cat([f, s4], 1))
        f = F.interpolate(f, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        f = self.dec2(torch.cat([f, s2], 1))
        f = F.interpolate(f, size=(h, w), mode="bilinear", align_corners=False)
        return self.dec1(torch.cat([f, s1], 1))


class OrientationUnet(torch.nn.Module):
    """E09: an smp U-Net with a second head on the same decoder output for road orientation classes.

    model(x) returns the mask logits only (inference unchanged); model(x, with_orientation=True)
    returns (mask logits (B, 1, H, W), orientation logits (B, n_classes, H, W)).
    """

    def __init__(self, unet: torch.nn.Module, n_classes: int):
        super().__init__()
        self.unet = unet
        channels = unet.segmentation_head[0].in_channels
        self.orientation_head = torch.nn.Conv2d(channels, n_classes, kernel_size=3, padding=1)

    @property
    def encoder(self) -> torch.nn.Module:
        return self.unet.encoder

    def forward(self, x: torch.Tensor, with_orientation: bool = False):
        decoded = self.unet.decoder(self.unet.encoder(x))
        mask = self.unet.segmentation_head(decoded)
        return (mask, self.orientation_head(decoded)) if with_orientation else mask


class LineHeadNet(torch.nn.Module):
    """E14: a second 1-channel head on the last decoder features predicts a thin soft centre line.

    model(x, with_line=True) -> (band logits, line logits) for training. model(x) -> logits of the MIX
    p = mix * sigmoid(band) + (1 - mix) * sigmoid(line), so every consumer (validation, predict, TTA) that applies a
    sigmoid gets the mixed probability unchanged. mix = 1: band only; mix = 0: line only.
    """

    def __init__(self, net: torch.nn.Module, mix: float = 0.5):
        super().__init__()
        self.net = net
        self.mix = float(mix)
        if isinstance(net, DinoV2Seg):
            channels = net.head.in_channels
        else:
            channels = net.segmentation_head[0].in_channels
        self.line_head = torch.nn.Conv2d(channels, 1, kernel_size=3, padding=1)

    @property
    def encoder(self) -> torch.nn.Module:
        return self.net.encoder

    def both(self, x: torch.Tensor):
        if isinstance(self.net, DinoV2Seg):
            f = self.net.features(x)
            return self.net.head(f), self.line_head(f)
        f = self.net.decoder(self.net.encoder(x))
        return self.net.segmentation_head(f), self.line_head(f)

    def forward(self, x: torch.Tensor, with_line: bool = False):
        band, line = self.both(x)
        if with_line:
            return band, line
        p = self.mix * torch.sigmoid(band.float()) + (1 - self.mix) * torch.sigmoid(line.float())
        return torch.logit(p.clamp(1e-6, 1 - 1e-6))


class UpscaledInput(torch.nn.Module):
    """E11: the tile is enlarged x`scale` (bilinear) before the network and the logits are brought back to
    the tile size (bilinear; for x2 that is the mean of each 2 x 2 block), so the loss, the threshold and the
    vectoriser still work at 256 px, as with DINOv2's internal resize.
    """

    def __init__(self, net: torch.nn.Module, scale: int):
        super().__init__()
        self.net = net
        self.scale = scale

    @property
    def encoder(self) -> torch.nn.Module:
        return self.net.encoder

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        import torch.nn.functional as F

        h, w = x.shape[-2:]
        big = F.interpolate(x, size=(h * self.scale, w * self.scale), mode="bilinear", align_corners=False)
        return F.interpolate(self.net(big), size=(h, w), mode="bilinear", align_corners=False)


def build_model(
    pretrained: bool = True,
    weights_path: str | None = None,
    encoder: str = "resnet34",
    vit_input: int = DINOV2_INPUT,
    orientation_classes: int = 0,
    input_scale: int = 1,
    line_head: bool = False,
    line_mix: float = 0.5,
) -> torch.nn.Module:
    """Single-channel logits (B, 1, H, W) for the road band. `model.encoder` is the pretrained part.

    orientation_classes > 0 (E09, U-Net encoders only): wrap in OrientationUnet (second decoder head).
    input_scale > 1 (E11, U-Net encoders only): wrap in UpscaledInput (DINOv2 has its own vit_input).
    line_head (E14): wrap in LineHeadNet (second head, soft centre line; model(x) returns the mixed map).
    """
    model = _build_base(pretrained, weights_path, encoder, vit_input)
    if (orientation_classes or input_scale != 1) and encoder in VIT_ENCODERS:
        raise ValueError("orientation head and input_scale are implemented for the U-Net encoders only")
    if orientation_classes and input_scale != 1:
        raise ValueError("orientation head and input_scale cannot be combined")
    if line_head and (orientation_classes or input_scale != 1):
        raise ValueError("the line head cannot be combined with the orientation head or input_scale")
    if line_head:
        return LineHeadNet(model, line_mix)
    if orientation_classes:
        model = OrientationUnet(model, orientation_classes)
    if input_scale != 1:
        model = UpscaledInput(model, input_scale)
    return model


def _build_base(pretrained, weights_path, encoder, vit_input) -> torch.nn.Module:
    if encoder == "resnet34":
        model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
        if pretrained:
            load_torchvision_resnet34(model.encoder, weights_path)
        return model
    if encoder == "dinov2_vits14":
        return DinoV2Seg(pretrained=pretrained, weights_path=weights_path, input_size=vit_input)
    if encoder == "dinov3_vitl16_sat":
        return DinoV2Seg(
            pretrained=pretrained,
            weights_path=weights_path,
            input_size=vit_input,
            timm_name=DINOV3_SAT_TAG,
            layers=DINOV3_LAYERS,
            patch=16,
            vit_stats=(DINOV3_SAT_MEAN, DINOV3_SAT_STD),
        )
    if encoder == "dinov3_vitl16_sat_r34":  # E16: E12 with an ImageNet ResNet-34 full-resolution branch
        return DinoV2Seg(
            pretrained=pretrained,
            weights_path=weights_path,
            input_size=vit_input,
            timm_name=DINOV3_SAT_TAG,
            layers=DINOV3_LAYERS,
            patch=16,
            vit_stats=(DINOV3_SAT_MEAN, DINOV3_SAT_STD),
            cnn_branch="resnet34",
        )
    if encoder == "convnext_small":
        model = smp.Unet(encoder_name="tu-convnext_small", encoder_weights=None, in_channels=3, classes=1)
        if pretrained:
            load_timm_features(model.encoder.model, CONVNEXT_TIMM_TAG, weights_path)
        return model
    raise ValueError(f"unknown encoder {encoder!r}; choose from {ENCODERS}")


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
