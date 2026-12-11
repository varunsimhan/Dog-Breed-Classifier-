"""Model definitions: a from-scratch CNN baseline and ImageNet-pretrained backbones."""
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

ARCHS = ("simple_cnn", "mobilenet_v3_large", "efficientnet_b0", "resnet50")


class SimpleCNN(nn.Module):
    """4-block VGG-style CNN trained from scratch (baseline for the transfer-learning study)."""

    def __init__(self, num_classes: int, dropout: float = 0.3):
        super().__init__()

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_model(arch: str, num_classes: int, pretrained: bool = True, dropout: float = 0.3) -> nn.Module:
    if arch == "simple_cnn":
        return SimpleCNN(num_classes, dropout)
    if arch == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, num_classes))
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.classifier[1].in_features, num_classes))
    elif arch == "mobilenet_v3_large":
        m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None)
        m.classifier[2] = nn.Dropout(dropout)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, num_classes)
    else:
        raise ValueError(f"Unknown arch '{arch}'. Choose from {ARCHS}")
    return m


def head_module(model: nn.Module, arch: str) -> nn.Module:
    return model.fc if arch == "resnet50" else model.classifier


def set_backbone_trainable(model: nn.Module, arch: str, trainable: bool) -> None:
    """trainable=False -> freeze everything except the classification head."""
    for p in model.parameters():
        p.requires_grad = trainable
    for p in head_module(model, arch).parameters():
        p.requires_grad = True


def cam_target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Last convolutional stage -- used by Grad-CAM."""
    return model.layer4[-1] if arch == "resnet50" else model.features[-1]


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(Path(path), map_location=device, weights_only=True)
    model = build_model(ckpt["arch"], len(ckpt["class_names"]), pretrained=False, dropout=ckpt.get("dropout", 0.3))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt
