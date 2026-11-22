from __future__ import annotations

import warnings
from pathlib import Path

import torch
from torch import nn
from torchvision import models


def _load_local_resnet_weights(net: nn.Module, pretrained_path: str | Path) -> None:
    try:
        state = torch.load(pretrained_path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(pretrained_path, map_location="cpu")
    if isinstance(state, dict):
        state = state.get("state_dict") or state.get("model") or state
    if not isinstance(state, dict):
        raise RuntimeError(f"Unsupported pretrained state type: {type(state)!r}")
    cleaned = {}
    for key, value in state.items():
        key = str(key)
        for prefix in ("module.", "model.", "backbone."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
        cleaned[key] = value
    missing, unexpected = net.load_state_dict(cleaned, strict=False)
    if missing:
        warnings.warn(f"Local ResNet pretrained weights missing keys: {missing[:8]}")
    classifier_unexpected = [key for key in unexpected if key.startswith("fc.")]
    other_unexpected = [key for key in unexpected if not key.startswith("fc.")]
    if other_unexpected:
        warnings.warn(f"Local ResNet pretrained weights had unexpected keys: {other_unexpected[:8]}")
    elif classifier_unexpected:
        warnings.warn("Local ResNet pretrained classifier keys were ignored.")


def _make_resnet(name: str, pretrained: bool, pretrained_path: str | Path | None = None) -> tuple[nn.Module, int]:
    if name == "resnet18":
        factory = models.resnet18
        weights_enum = models.ResNet18_Weights
        out_channels = 512
    elif name == "resnet50":
        factory = models.resnet50
        weights_enum = models.ResNet50_Weights
        out_channels = 2048
    else:
        raise ValueError(f"Unsupported ResNet: {name}")

    weights = None if pretrained_path else (weights_enum.DEFAULT if pretrained else None)
    try:
        net = factory(weights=weights)
    except Exception as exc:  # pragma: no cover - depends on local weight cache.
        warnings.warn(f"Could not load pretrained {name} weights ({exc}); using random init.")
        net = factory(weights=None)
    if pretrained_path:
        _load_local_resnet_weights(net, pretrained_path)
    body = nn.Sequential(
        net.conv1,
        net.bn1,
        net.relu,
        net.maxpool,
        net.layer1,
        net.layer2,
        net.layer3,
        net.layer4,
    )
    return body, out_channels


def _make_mobilenet(pretrained: bool) -> tuple[nn.Module, int]:
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    try:
        net = models.mobilenet_v3_small(weights=weights)
    except Exception as exc:  # pragma: no cover
        warnings.warn(f"Could not load pretrained mobilenet weights ({exc}); using random init.")
        net = models.mobilenet_v3_small(weights=None)
    return net.features, 576


class TinyCNN(nn.Module):
    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, feature_dim, 3, stride=2, padding=1),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FeatureBackbone(nn.Module):
    def __init__(
        self,
        name: str = "resnet18",
        feature_dim: int = 256,
        pretrained: bool = False,
        pretrained_path: str | Path | None = None,
        freeze_bn: bool = False,
    ) -> None:
        super().__init__()
        name = name.lower()
        self.name = name
        self.feature_dim = feature_dim
        self.freeze_bn = bool(freeze_bn)
        if name == "tiny_cnn":
            self.body = TinyCNN(feature_dim)
            self.project = nn.Identity()
        elif name in {"resnet18", "resnet50"}:
            body, out_channels = _make_resnet(name, pretrained, pretrained_path=pretrained_path)
            self.body = body
            self.project = nn.Sequential(
                nn.Conv2d(out_channels, feature_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(feature_dim),
                nn.ReLU(inplace=True),
            )
        elif name in {"mobilenet_v3_small", "mobilenet"}:
            body, out_channels = _make_mobilenet(pretrained)
            self.body = body
            self.project = nn.Sequential(
                nn.Conv2d(out_channels, feature_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(feature_dim),
                nn.ReLU(inplace=True),
            )
        else:
            raise ValueError(f"Unknown backbone: {name}")
        if self.freeze_bn:
            self._freeze_batch_norm()

    def _freeze_batch_norm(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_bn:
            self._freeze_batch_norm()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.project(self.body(x))
