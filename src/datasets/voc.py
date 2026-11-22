from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

VOC_CLASSES = [
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor",
]


def build_voc_transform(image_size: int = 224, train: bool = False) -> Callable:
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.65, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )


def _candidate_year_dirs(root: Path, year: str | int, split: str) -> list[Path]:
    value = str(year)
    candidates: list[Path] = []
    if value.lower() in {"test", "voctest"}:
        candidates.append(root / "VOCtest")
    elif value.upper().startswith("VOC"):
        candidates.append(root / value)
    else:
        candidates.append(root / f"VOC{value}")

    if split == "test":
        candidates.extend([root / "VOCtest", root / "VOC2007", root / "VOC2012"])
    else:
        candidates.extend([root / "VOC2012", root / "VOC2007"])

    seen = set()
    unique = []
    for path in candidates:
        key = path.resolve() if path.exists() else path
        if key not in seen:
            unique.append(path)
            seen.add(key)
    return unique


def resolve_voc_year_dir(root: str | Path, year: str | int, split: str) -> Path:
    root = Path(root)
    for candidate in _candidate_year_dirs(root, year, split):
        if (candidate / "ImageSets" / "Main").is_dir() and (candidate / "JPEGImages").is_dir():
            return candidate
    tried = ", ".join(str(p) for p in _candidate_year_dirs(root, year, split))
    raise FileNotFoundError(f"Could not find a VOC split directory. Tried: {tried}")


def _read_class_file(path: Path) -> dict[str, int]:
    values: dict[str, int] = {}
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            parts = raw.strip().split()
            if len(parts) < 2:
                continue
            values[parts[0]] = 1 if int(float(parts[-1])) > 0 else 0
    return values


class VOCMultiLabelDataset(Dataset):
    """PASCAL VOC multi-label dataset backed by ImageSets/Main txt files."""

    classes = VOC_CLASSES

    def __init__(
        self,
        root: str | Path,
        year: str | int = 2012,
        split: str = "trainval",
        image_size: int = 224,
        use_augmentation: bool = False,
        transform: Callable | None = None,
        classes: list[str] | None = None,
    ) -> None:
        self.root = Path(root)
        self.year = year
        self.split = split
        self.classes = classes or VOC_CLASSES
        self.year_dir = resolve_voc_year_dir(self.root, year, split)
        self.main_dir = self.year_dir / "ImageSets" / "Main"
        self.image_dir = self.year_dir / "JPEGImages"
        self.transform = transform or build_voc_transform(image_size, train=use_augmentation)
        self.image_ids, self.labels = self._read_split()

    def _read_split(self) -> tuple[list[str], torch.Tensor]:
        class_maps: list[dict[str, int]] = []
        image_ids: list[str] = []
        seen: set[str] = set()
        for cls_name in self.classes:
            path = self.main_dir / f"{cls_name}_{self.split}.txt"
            if not path.exists():
                raise FileNotFoundError(f"Missing VOC split file: {path}")
            values = _read_class_file(path)
            class_maps.append(values)
            for image_id in values:
                if image_id not in seen:
                    image_ids.append(image_id)
                    seen.add(image_id)

        labels = torch.zeros(len(image_ids), len(self.classes), dtype=torch.float32)
        for class_idx, values in enumerate(class_maps):
            for sample_idx, image_id in enumerate(image_ids):
                labels[sample_idx, class_idx] = float(values.get(image_id, 0))
        return image_ids, labels

    def _image_path(self, image_id: str) -> Path:
        base = self.image_dir / image_id
        if base.suffix:
            return base
        for suffix in (".jpg", ".jpeg", ".png"):
            candidate = base.with_suffix(suffix)
            if candidate.exists():
                return candidate
        return base.with_suffix(".jpg")

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        image_id = self.image_ids[index]
        image = Image.open(self._image_path(image_id)).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[index].clone(), image_id
