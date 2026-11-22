"""VOC dataset backed by a verified, protocol-specific immutable label manifest."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image
import torch
from torch.utils.data import Dataset

from src.utils.voc_label_protocol import validate_manifest
from .voc import VOC_CLASSES, build_voc_transform


class LockedVOCManifestDataset(Dataset):
    def __init__(self, manifest_path: str | Path, year_dir: str | Path, *, expected_samples: int,
                 image_size: int = 224, use_augmentation: bool = False, transform=None):
        manifest_path, year_dir = Path(manifest_path), Path(year_dir)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        validate_manifest(manifest, expected_samples, VOC_CLASSES)
        self.year_dir = year_dir
        self.main_dir = year_dir / "ImageSets/Main"
        self.image_dir = year_dir / "JPEGImages"
        annotation_dir = year_dir / "Annotations"
        if Path(manifest["annotation_dir"]).resolve() != annotation_dir.resolve():
            raise ValueError("manifest belongs to a different annotation directory/year")
        if not self.image_dir.is_dir() or not self.main_dir.is_dir():
            raise FileNotFoundError("explicit VOC year directory is incomplete; no year fallback")
        if set(manifest["annotation_sha256"]) != set(manifest["image_ids"]):
            raise ValueError("annotation hashes do not cover the exact image manifest")
        for image_id in manifest["image_ids"]:
            if hashlib.sha256((annotation_dir / f"{image_id}.xml").read_bytes()).hexdigest() != manifest["annotation_sha256"][image_id]:
                raise ValueError("annotation changed after label manifest freeze")
            if not (self.image_dir / f"{image_id}.jpg").is_file():
                raise FileNotFoundError(f"missing image in explicit year directory: {image_id}")
        self.classes = list(manifest["class_names"])
        self.image_ids = list(manifest["image_ids"])
        self.labels = torch.tensor(manifest["labels"], dtype=torch.float32)
        self.class_counts = list(manifest["class_counts"])
        self.class_split = manifest["class_split"]
        self.split_source = manifest["label_policy"]
        self.manifest_path = manifest_path
        self.transform = transform or build_voc_transform(image_size, train=use_augmentation)

    def _image_path(self, image_id: str) -> Path:
        return self.image_dir / f"{image_id}.jpg"

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        with Image.open(self._image_path(image_id)) as source:
            image = source.convert("RGB")
        return self.transform(image), self.labels[index].clone(), image_id
