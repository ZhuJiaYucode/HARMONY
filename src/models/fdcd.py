from __future__ import annotations

import torch
from torch import nn

from .backbone import FeatureBackbone
from .classifier import ClassSpecificLinear
from .decomposition import FeatureDecomposer
from .gated_head import GatedClassifier
from .label_wise import LabelWiseAttention


ClassSpecificClassifier = ClassSpecificLinear


class BaselineMultiLabelModel(nn.Module):
    def __init__(
        self,
        backbone: str = "resnet18",
        pretrained: bool = False,
        pretrained_path: str | None = None,
        freeze_bn: bool = False,
        feature_dim: int = 256,
        num_classes: int = 20,
    ) -> None:
        super().__init__()
        self.backbone = FeatureBackbone(
            backbone,
            feature_dim=feature_dim,
            pretrained=pretrained,
            pretrained_path=pretrained_path,
            freeze_bn=freeze_bn,
        )
        self.label_wise = LabelWiseAttention(num_classes=num_classes, feature_dim=feature_dim)
        self.classifier = ClassSpecificLinear(num_classes=num_classes, feature_dim=feature_dim)

    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        fmap = self.backbone(images)
        return self.label_wise(fmap)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.extract_features(images)
        logits = self.classifier(z)
        return {"logits": logits, "Z": z}


class FDCDModel(nn.Module):
    def __init__(
        self,
        backbone: str = "resnet18",
        pretrained: bool = False,
        pretrained_path: str | None = None,
        freeze_bn: bool = False,
        feature_dim: int = 256,
        num_classes: int = 20,
        decomposer: FeatureDecomposer | None = None,
        head: GatedClassifier | None = None,
    ) -> None:
        super().__init__()
        self.backbone = FeatureBackbone(
            backbone,
            feature_dim=feature_dim,
            pretrained=pretrained,
            pretrained_path=pretrained_path,
            freeze_bn=freeze_bn,
        )
        self.label_wise = LabelWiseAttention(num_classes=num_classes, feature_dim=feature_dim)
        self.decomposer = decomposer or FeatureDecomposer(num_classes=num_classes, feature_dim=feature_dim)
        self.head = head or GatedClassifier(num_classes=num_classes, feature_dim=feature_dim)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        fmap = self.backbone(images)
        z = self.label_wise(fmap)
        z_res, z_cooc = self.decomposer(z)
        out = self.head(z_res, z_cooc)
        out.update({"Z": z, "Z_res": z_res, "Z_cooc": z_cooc})
        return out
