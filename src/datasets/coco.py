from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import torch
from PIL import Image
from torch.utils.data import Dataset

from .voc import build_voc_transform


COCO_CLASSES = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
]


def _load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _resolve_path(path: str | Path | None, base: Path) -> Path | None:
    if path is None:
        return None
    value = Path(path)
    return value if value.is_absolute() else base / value


def _is_native_coco(payload: Any) -> bool:
    return isinstance(payload, dict) and all(key in payload for key in ("images", "annotations", "categories"))


def _native_samples(payload: dict[str, Any], image_dir: str) -> tuple[list[dict[str, Any]], list[str]]:
    categories = sorted(payload["categories"], key=lambda item: int(item["id"]))
    cat_to_idx = {int(category["id"]): idx for idx, category in enumerate(categories)}
    classes = [str(category.get("name", category["id"])) for category in categories]
    image_info = {int(image["id"]): image for image in payload["images"]}
    labels = {image_id: [0] * len(classes) for image_id in image_info}
    for ann in payload["annotations"]:
        image_id = int(ann["image_id"])
        category_id = int(ann["category_id"])
        if image_id in labels and category_id in cat_to_idx:
            labels[image_id][cat_to_idx[category_id]] = 1

    samples: list[dict[str, Any]] = []
    for image_id in sorted(image_info):
        file_name = Path(str(image_info[image_id]["file_name"])).name
        samples.append(
            {
                "image_id": image_id,
                "file_name": f"{image_dir}/{file_name}",
                "labels": labels[image_id],
            }
        )
    return samples, classes


def _load_class_split(path: Path | None) -> dict[str, list[int]] | None:
    if path is None or not path.exists():
        return None
    payload = _load_json(path)
    if not isinstance(payload, dict):
        return None
    result: dict[str, list[int]] = {}
    for key in ("head", "middle", "medium", "tail"):
        values = payload.get(key)
        if isinstance(values, list):
            result[key] = [int(value) for value in values]
    return result or None


def _load_class_counts(path: Path | None, samples: list[dict[str, Any]]) -> list[int]:
    if path is not None and path.exists():
        payload = _load_json(path)
        if isinstance(payload, dict):
            values = payload.get("class_freq") or payload.get("frequency")
            if isinstance(values, list):
                return [int(value) for value in values]
        if isinstance(payload, list):
            return [int(value) for value in payload]

    if not samples:
        return []
    num_classes = len(samples[0]["labels"])
    counts = [0] * num_classes
    for sample in samples:
        for idx, value in enumerate(sample["labels"]):
            counts[idx] += int(float(value) > 0)
    return counts


def _load_class_names(
    path: Path | None,
    *,
    num_classes: int,
    fallback: list[str],
) -> list[str]:
    if path is None or not path.exists():
        names = list(fallback)
    else:
        payload = _load_json(path)
        values = payload.get("classes") if isinstance(payload, dict) else payload
        if not isinstance(values, list):
            raise ValueError(f"Unsupported class-name format: {path}")
        names = [str(value.get("name", index)) if isinstance(value, dict) else str(value) for index, value in enumerate(values)]
    if len(names) < num_classes:
        names.extend(str(index) for index in range(len(names), num_classes))
    return names[:num_classes]


class COCOLongTailDataset(Dataset):
    """Long-tail multi-label JSON dataset, including COCO-LT and VG-LT."""

    classes = COCO_CLASSES

    def __init__(
        self,
        root: str | Path,
        ann_file: str | Path,
        split: str = "train",
        image_size: int = 224,
        use_augmentation: bool = False,
        image_dir: str | None = None,
        transform: Callable | None = None,
        class_split_file: str | Path | None = None,
        class_freq_file: str | Path | None = None,
        class_names_file: str | Path | None = None,
        num_classes: int = 80,
    ) -> None:
        self.root = Path(root)
        self.ann_file = _resolve_path(ann_file, Path.cwd())
        if self.ann_file is None:
            raise ValueError("COCO dataset requires dataset.train_file/val_file/test_file or ann_file")
        payload = _load_json(self.ann_file)
        if _is_native_coco(payload):
            inferred_dir = image_dir or ("train2017" if "train" in split else "val2017")
            self.samples, self.classes = _native_samples(payload, inferred_dir)
        else:
            if not isinstance(payload, list):
                raise ValueError(f"Unsupported COCO annotation format: {self.ann_file}")
            self.samples = payload
            self.classes = _load_class_names(
                _resolve_path(class_names_file, Path.cwd()),
                num_classes=num_classes,
                fallback=COCO_CLASSES,
            )

        self.split = split
        self.transform = transform or build_voc_transform(image_size, train=use_augmentation)
        self.image_ids = [str(sample.get("image_id", Path(str(sample.get("file_name", idx))).stem)) for idx, sample in enumerate(self.samples)]
        self.labels = torch.as_tensor([sample["labels"] for sample in self.samples], dtype=torch.float32)
        self.num_classes = int(self.labels.shape[1]) if self.labels.ndim == 2 else num_classes
        self.classes = list(self.classes[: self.num_classes])
        self.class_split = _load_class_split(_resolve_path(class_split_file, Path.cwd()))
        self.class_counts = _load_class_counts(_resolve_path(class_freq_file, Path.cwd()), self.samples)

    def _image_path(self, sample: dict[str, Any]) -> Path:
        raw = sample.get("path") or sample.get("file_name")
        if raw is None:
            raise KeyError("COCO sample needs file_name or path")
        path = Path(str(raw))
        return path if path.is_absolute() else self.root / path

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        sample = self.samples[index]
        image = Image.open(self._image_path(sample)).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.labels[index].clone(), self.image_ids[index]


COCOMultiLabelDataset = COCOLongTailDataset
