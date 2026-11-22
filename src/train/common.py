from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, Subset

from src.datasets import (
    COCOLongTailDataset,
    PositiveLabelBudgetDataset,
    SyntheticMultiLabelDataset,
    VOCMultiLabelDataset,
    VOCLongTailDataset,
)
from src.models import BaselineMultiLabelModel
from src.utils.config import get_section
from src.utils.io import stage_dirs


def output_dirs(config: dict[str, Any]) -> dict[str, Path]:
    return stage_dirs(config.get("output_dir", "runs/default"))


def feature_source_dirs(config: dict[str, Any]) -> dict[str, Path]:
    cache_cfg = get_section(config, "cache")
    source_output_dir = cache_cfg.get("source_output_dir")
    if not source_output_dir:
        return output_dirs(config)
    root = Path(source_output_dir)
    features = root / "features"
    if not features.exists():
        raise FileNotFoundError("Run stable_debug first or set cache.source_output_dir.")
    return {
        "root": root,
        "checkpoints": root / "checkpoints",
        "features": features,
        "logs": root / "logs",
    }


def _subset(dataset: Dataset, limit: int | None) -> Dataset:
    if limit is None or limit <= 0 or limit >= len(dataset):
        return dataset
    return Subset(dataset, list(range(limit)))


def _apply_positive_label_budget(
    dataset: Dataset,
    config: dict[str, Any],
    split_name: str,
) -> Dataset:
    section = get_section(config, "positive_label_budget")
    if split_name != "train" or not bool(section.get("enabled", False)):
        return dataset
    return PositiveLabelBudgetDataset(
        dataset,
        visible_positive_fraction=float(
            section.get("visible_positive_fraction", 1.0)
        ),
        mask_seed=int(section.get("mask_seed", config.get("seed", 42))),
        fit_fraction=float(section.get("fit_fraction", 0.8)),
        split_seed=int(section.get("split_seed", 20260905)),
        partition=str(section.get("partition", "fit")),
        unknown_value=float(section.get("unknown_value", -1.0)),
    )


def build_dataset(config: dict[str, Any], split_name: str, synthetic: bool = False) -> Dataset:
    seed = int(config.get("seed", 42))
    dataset_cfg = get_section(config, "dataset")
    synthetic_cfg = get_section(config, "synthetic")
    model_cfg = get_section(config, "model")
    name = str(dataset_cfg.get("name", "voc")).lower()
    if synthetic or name == "synthetic":
        total = int(synthetic_cfg.get("num_samples", 128))
        if split_name == "train":
            num_samples = total
            split_seed = seed
        elif split_name == "val":
            num_samples = max(16, total // 4)
            split_seed = seed + 1
        else:
            num_samples = max(16, total // 4)
            split_seed = seed + 2
        dataset = SyntheticMultiLabelDataset(
            num_samples=num_samples,
            num_classes=int(synthetic_cfg.get("num_classes", model_cfg.get("num_classes", 20))),
            image_size=int(synthetic_cfg.get("image_size", dataset_cfg.get("image_size", 64))),
            seed=split_seed,
            imbalance=bool(synthetic_cfg.get("imbalance", True)),
            cooccurrence=bool(synthetic_cfg.get("cooccurrence", True)),
        )
        return _apply_positive_label_budget(dataset, config, split_name)

    root = dataset_cfg.get("root", "D:/voc/VOCdevkit")
    image_size = int(dataset_cfg.get("image_size", 224))
    train_split = dataset_cfg.get("train_split", "trainval")
    val_split = dataset_cfg.get("val_split", "val")
    test_split = dataset_cfg.get("test_split", "test")
    if name in {
        "coco",
        "coco_lt",
        "cocolt",
        "vg",
        "vg_lt",
        "visual_genome",
        "visual_genome_lt",
    }:
        if split_name == "train":
            split = train_split
            ann_file = dataset_cfg.get("train_file")
            augment = True
        elif split_name == "val":
            split = val_split
            ann_file = dataset_cfg.get("val_file")
            augment = False
        else:
            split = test_split
            ann_file = dataset_cfg.get("test_file", dataset_cfg.get("val_file"))
            augment = False
        if not ann_file:
            raise ValueError(f"{name} config missing dataset.{split_name}_file")
        dataset = COCOLongTailDataset(
            root=root,
            ann_file=ann_file,
            split=split,
            image_size=image_size,
            use_augmentation=augment,
            image_dir=dataset_cfg.get("image_dir"),
            class_split_file=dataset_cfg.get("class_split_file"),
            class_freq_file=dataset_cfg.get("class_freq_file"),
            class_names_file=dataset_cfg.get("class_names_file"),
            num_classes=int(model_cfg.get("num_classes", dataset_cfg.get("num_classes", 80))),
        )
        limit_key = f"limit_{split_name}"
        dataset = _subset(dataset, dataset_cfg.get(limit_key))
        return _apply_positive_label_budget(dataset, config, split_name)

    if split_name == "train":
        split = train_split
        year = dataset_cfg.get("year", 2012)
        augment = True
        use_lt = bool(dataset_cfg.get("use_voc_lt", False))
    elif split_name == "val":
        split = val_split
        year = dataset_cfg.get("year", 2012)
        augment = False
        use_lt = False
    else:
        split = test_split
        year = dataset_cfg.get("test_year", dataset_cfg.get("year", "VOCtest"))
        augment = False
        use_lt = False

    if use_lt:
        dataset_split_seed = int(dataset_cfg.get("split_seed", seed))
        dataset: Dataset = VOCLongTailDataset(
            root=root,
            year=year,
            split=split,
            image_size=image_size,
            use_augmentation=augment,
            imbalance_factor=float(dataset_cfg.get("imbalance_factor", 20)),
            seed=dataset_split_seed,
            split_index_path=Path("data_splits")
            / (
                f"voc_lt_if{dataset_cfg.get('imbalance_factor', 20)}_"
                f"seed{dataset_split_seed}.json"
            ),
            use_nc_voclt=bool(dataset_cfg.get("use_nc_voclt", True)),
            nc_project_path=dataset_cfg.get("nc_project_path"),
        )
    else:
        dataset = VOCMultiLabelDataset(
            root=root,
            year=year,
            split=split,
            image_size=image_size,
            use_augmentation=augment,
        )

    limit_key = f"limit_{split_name}"
    dataset = _subset(dataset, dataset_cfg.get(limit_key))
    return _apply_positive_label_budget(dataset, config, split_name)


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def build_baseline_model(config: dict[str, Any]) -> BaselineMultiLabelModel:
    model_cfg = get_section(config, "model")
    return BaselineMultiLabelModel(
        backbone=str(model_cfg.get("backbone", "resnet18")),
        pretrained=bool(model_cfg.get("pretrained", False)),
        pretrained_path=model_cfg.get("pretrained_path"),
        freeze_bn=bool(model_cfg.get("freeze_bn", False)),
        feature_dim=int(model_cfg.get("feature_dim", 256)),
        num_classes=int(model_cfg.get("num_classes", 20)),
    )


def load_baseline_state_compatible(model: BaselineMultiLabelModel, state_dict: dict[str, torch.Tensor]) -> list[str]:
    """Load baseline checkpoints across the old shared-head and new per-class head."""

    model_state = model.state_dict()
    adapted = {}
    skipped: list[str] = []
    for key, value in state_dict.items():
        if key not in model_state:
            skipped.append(key)
            continue
        target = model_state[key]
        if value.shape == target.shape:
            adapted[key] = value
            continue
        if key == "classifier.weight" and value.ndim == 2 and value.shape[0] == 1 and target.ndim == 2:
            adapted[key] = value.repeat(target.shape[0], 1)
            continue
        if key == "classifier.bias" and value.ndim == 1 and value.numel() == 1 and target.ndim == 1:
            adapted[key] = value.repeat(target.shape[0])
            continue
        skipped.append(key)
    missing, unexpected = model.load_state_dict(adapted, strict=False)
    skipped.extend([f"missing:{key}" for key in missing])
    skipped.extend([f"unexpected:{key}" for key in unexpected])
    return skipped


def move_batch(batch, device: torch.device):
    images, labels, image_ids = batch
    return images.to(device, non_blocking=True), labels.to(device, non_blocking=True).float(), image_ids


@torch.no_grad()
def collect_logits(model, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    logits_all = []
    labels_all = []
    for batch in loader:
        images, labels, _ = move_batch(batch, device)
        logits_all.append(model(images)["logits"].detach().cpu())
        labels_all.append(labels.detach().cpu())
    return torch.cat(logits_all, dim=0), torch.cat(labels_all, dim=0)
