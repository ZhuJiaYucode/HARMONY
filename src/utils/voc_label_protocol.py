"""Explicit, immutable image-level VOC labels matching the NC XML convention."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET


POLICY = "nc_xml_object_presence_including_difficult_v1"


def read_xml_presence(path: str | Path, class_names: list[str]) -> list[int]:
    if not class_names or len(set(class_names)) != len(class_names):
        raise ValueError("empty or duplicate class vocabulary")
    positions = {name: index for index, name in enumerate(class_names)}
    labels = [0] * len(class_names)
    for obj in ET.parse(path).getroot().findall("object"):
        name = (obj.findtext("name") or "").strip().lower()
        if name not in positions:
            raise ValueError(f"unknown VOC object class: {name!r}")
        # NC uses presence of every XML object, not signed classification-file labels.
        labels[positions[name]] = 1
    return labels


def canonical_split_ids(saved: dict, available_ids: list[str], expected_samples: int) -> list[str]:
    ids = saved.get("image_ids")
    if not isinstance(ids, list) or len(ids) != expected_samples or not all(isinstance(value, str) for value in ids):
        raise ValueError("canonical image IDs required; numeric-index fallback is forbidden")
    if len(set(ids)) != len(ids) or len(set(available_ids)) != len(available_ids):
        raise ValueError("duplicate image ID")
    if set(ids) - set(available_ids):
        raise ValueError("canonical training image missing from declared VOC year")
    return list(ids)


def validate_manifest(manifest: dict, expected_samples: int, class_names: list[str]) -> None:
    if manifest.get("label_policy") != POLICY or manifest.get("reference_labels_verified") is not True:
        raise ValueError("explicit NC label policy and verified canonical reference required")
    ids, rows = manifest["image_ids"], manifest["labels"]
    canonical_split_ids(dict(image_ids=ids), ids, expected_samples)
    if manifest["class_names"] != class_names or len(set(class_names)) != len(class_names):
        raise ValueError("class order differs")
    if len(rows) != expected_samples or any(len(row) != len(class_names) for row in rows):
        raise ValueError("label dimensions differ")
    if any(value not in (0, 1) for row in rows for value in row):
        raise ValueError("NC presence labels must be binary")
    counts = [sum(row[index] for row in rows) for index in range(len(class_names))]
    if counts != manifest["class_counts"]:
        raise ValueError("class counts differ from actual labels")
    groups = manifest["class_split"]
    if set(groups) != {"head", "medium", "tail"}:
        raise ValueError("canonical Head/Medium/Tail groups required")
    flattened = [index for name in ("head", "medium", "tail") for index in groups[name]]
    if sorted(flattened) != list(range(len(class_names))):
        raise ValueError("class groups must be a disjoint complete partition")


def build_manifest(*, annotation_dir: str | Path, image_ids: list[str], class_names: list[str],
                   class_split: dict, canonical_labels: list[list[int]],
                   expected_samples: int) -> dict:
    annotation_dir = Path(annotation_dir)
    canonical_split_ids(dict(image_ids=image_ids), image_ids, expected_samples)
    labels, sources = [], {}
    for image_id in image_ids:
        if Path(image_id).name != image_id or "/" in image_id or "\\" in image_id:
            raise ValueError("image ID must not contain a path")
        path = annotation_dir / f"{image_id}.xml"
        labels.append(read_xml_presence(path, class_names))
        sources[image_id] = hashlib.sha256(path.read_bytes()).hexdigest()
    if labels != canonical_labels:
        raise ValueError("XML labels differ from canonical NC labels; audit required, no automatic repair")
    result = dict(label_policy=POLICY, reference_labels_verified=True, image_ids=list(image_ids),
        labels=labels, class_names=list(class_names), class_split=class_split,
        class_counts=[sum(row[index] for row in labels) for index in range(len(class_names))],
        annotation_dir=str(annotation_dir), annotation_sha256=sources,
        labels_used_as_prediction_inputs=False, numeric_index_reload=False)
    validate_manifest(result, expected_samples, class_names)
    return result


def manifest_digest(manifest: dict) -> str:
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
