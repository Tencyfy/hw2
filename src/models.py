from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
from torchvision import models


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.fc(self.pool(x))
        return x * scale


class CBAMBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16, spatial_kernel: int = 7) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)

        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=spatial_kernel, padding=spatial_kernel // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)

        ca = torch.sigmoid(self.mlp(torch.mean(x, dim=(2, 3), keepdim=True)) + self.mlp(torch.amax(x, dim=(2, 3), keepdim=True)))
        x = x * ca

        sa = torch.sigmoid(self.spatial(torch.cat([avg, mx], dim=1)))
        return x * sa


class ResNetWithAttention(nn.Module):
    def __init__(self, backbone: nn.Module, channels: int, num_classes: int, attention: str | None):
        super().__init__()
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.avgpool = backbone.avgpool
        self.fc = nn.Linear(channels, num_classes)

        if attention == "se":
            self.attn = SEBlock(channels)
        elif attention == "cbam":
            self.attn = CBAMBlock(channels)
        else:
            self.attn = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.attn(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


@dataclass
class ModelBuildResult:
    model: nn.Module
    feature_dim: int


def _build_resnet(name: str, num_classes: int, pretrained: bool, attention: str | None) -> ModelBuildResult:
    if name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet18(weights=weights)
        feat_dim = 512
    elif name == "resnet34":
        weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.resnet34(weights=weights)
        feat_dim = 512
    else:
        raise ValueError(f"Unsupported ResNet: {name}")

    model = ResNetWithAttention(backbone=backbone, channels=feat_dim, num_classes=num_classes, attention=attention)
    return ModelBuildResult(model=model, feature_dim=feat_dim)


def _build_transformer(name: str, num_classes: int, pretrained: bool) -> ModelBuildResult:
    try:
        import timm
    except ImportError as exc:
        raise ImportError("timm is required for ViT/Swin models") from exc

    if name == "vit_tiny":
        model = timm.create_model("vit_tiny_patch16_224", pretrained=pretrained, num_classes=num_classes)
        feat_dim = model.num_features
    elif name == "swin_t":
        model = timm.create_model("swin_tiny_patch4_window7_224", pretrained=pretrained, num_classes=num_classes)
        feat_dim = model.num_features
    else:
        raise ValueError(f"Unsupported transformer model: {name}")

    return ModelBuildResult(model=model, feature_dim=feat_dim)


def build_model(
    model_name: str,
    num_classes: int = 102,
    pretrained: bool = True,
    attention: str | None = None,
) -> ModelBuildResult:
    model_name = model_name.lower()
    if model_name in {"resnet18", "resnet34"}:
        return _build_resnet(model_name, num_classes, pretrained, attention)
    if model_name in {"vit_tiny", "swin_t"}:
        return _build_transformer(model_name, num_classes, pretrained)
    raise ValueError(f"Unknown model_name: {model_name}")
