"""Model definitions: a compact from-scratch CNN and adapted ImageNet backbones."""
from __future__ import annotations

import torch
import torch.nn as nn

from . import config as C


class DeepFERCNN(nn.Module):
    """Compact VGG-style CNN designed for 48x48 grayscale faces (trained from scratch).

    Four double-conv blocks (32-64-128-256), batch normalisation, max pooling,
    dropout, global average pooling and a 7-way linear head.  About 0.8 M
    parameters: small enough to train from scratch on FER2013 without a GPU.
    """

    def __init__(self, num_classes: int = C.NUM_CLASSES, base: int = 32, dropout: float = 0.35):
        super().__init__()
        b = base
        self.features = nn.Sequential(
            nn.Conv2d(1, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
            nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.05),

            nn.Conv2d(b, b * 2, 3, padding=1, bias=False), nn.BatchNorm2d(b * 2), nn.ReLU(inplace=True),
            nn.Conv2d(b * 2, b * 2, 3, padding=1, bias=False), nn.BatchNorm2d(b * 2), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.08),

            nn.Conv2d(b * 2, b * 4, 3, padding=1, bias=False), nn.BatchNorm2d(b * 4), nn.ReLU(inplace=True),
            nn.Conv2d(b * 4, b * 4, 3, padding=1, bias=False), nn.BatchNorm2d(b * 4), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.10),

            nn.Conv2d(b * 4, b * 8, 3, padding=1, bias=False), nn.BatchNorm2d(b * 8), nn.ReLU(inplace=True),
            nn.Conv2d(b * 8, b * 8, 3, padding=1, bias=False), nn.BatchNorm2d(b * 8), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout2d(0.12),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(b * 8, num_classes),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build_transfer_model(arch: str = "resnet18", num_classes: int = C.NUM_CLASSES,
                         pretrained: bool = True, dropout: float = 0.30) -> nn.Module:
    """ImageNet-pretrained backbone adapted to 48x48 -> 96x96 replicated-RGB faces.

    * ``resnet18``: stride-1 3x3 stem and no max-pool so a 96x96 face keeps a 3x3
      feature map; the 512-d pooled features feed a dropout + linear head.
    * ``mobilenet_v3_small``: lightweight depthwise backbone, head replaced by
      dropout + linear on its 576-d pooled features.
    * ``efficientnet_b0``: 1280-d pooled features, dropout + linear head.
    """
    from torchvision import models

    if arch == "resnet18":
        w = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.resnet18(weights=w)
        m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        m.maxpool = nn.Identity()
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(512, num_classes))
        return m

    if arch == "mobilenet_v3_small":
        w = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.mobilenet_v3_small(weights=w)
        # torchvision's classifier is Linear(576, 1024) -> Hardswish -> Dropout -> Linear(1024, 1000);
        # the pooled feature dim feeding it is 576 (classifier[0].in_features).
        in_f = m.classifier[0].in_features
        m.classifier = nn.Sequential(
            nn.Linear(in_f, 256), nn.Hardswish(inplace=True), nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )
        return m

    if arch == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.efficientnet_b0(weights=w)
        in_f = m.classifier[-1].in_features
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
        return m

    raise ValueError(f"Unknown architecture: {arch}")


def configure_finetune(model: nn.Module, arch: str, mode: str = "partial") -> list[str]:
    """Freeze/unfreeze backbone parameters and return the names of trainable modules.

    mode = ``partial`` : early layers frozen, last stages + head trained (default).
    mode = ``full``    : whole network fine-tuned at a lower backbone learning rate.
    mode = ``frozen``  : backbone frozen, only the classifier head trained (linear probe).
    """
    if mode not in {"partial", "full", "frozen"}:
        raise ValueError(mode)

    for p in model.parameters():
        p.requires_grad = True
    if mode == "full":
        return ["all"]

    for p in model.parameters():
        p.requires_grad = False

    def unfreeze(module: nn.Module) -> None:
        for p in module.parameters():
            p.requires_grad = True

    if arch == "resnet18":
        if mode == "partial":
            for block in (model.layer3, model.layer4, model.fc):
                unfreeze(block)
            return ["layer3", "layer4", "fc"]
        unfreeze(model.fc)
        return ["fc"]

    if arch == "mobilenet_v3_small":
        if mode == "partial":
            for idx in (8, 9, 10, 11, 12):
                unfreeze(model.features[idx])
        unfreeze(model.classifier)
        return ["features[8:13]", "classifier"]

    if arch == "efficientnet_b0":
        if mode == "partial":
            for idx in (5, 6, 7, 8):
                unfreeze(model.features[idx])
        unfreeze(model.classifier)
        return ["features[5:9]", "classifier"]

    raise ValueError(f"Unknown architecture: {arch}")


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Number of parameters (optionally only trainable ones)."""
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))


def build_model(name: str, pretrained: bool = True, dropout: float = 0.30) -> nn.Module:
    """Factory for all candidate neural architectures used in the project."""
    if name == "deepfer_cnn":
        return DeepFERCNN(dropout=0.35)
    return build_transfer_model(name, pretrained=pretrained, dropout=dropout)
