from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np


NC_CANDIDATES = [
    "~/Desktop/NC",
    "~/Desktop/MLC-NC",
    "~/Desktop/mlc-nc",
    "~/Desktop/AAAI25_MLC-NC-main",
    "~/Desktop/MLC-NC-RAW-84.22",
]


def find_nc_project(explicit_path: str | Path | None = None) -> Path | None:
    if explicit_path:
        path = Path(explicit_path).expanduser()
        return path if path.exists() else None

    candidates = [Path(p).expanduser() for p in NC_CANDIDATES]
    for desktop in (Path("~/Desktop").expanduser(), Path("~/桌面").expanduser()):
        if desktop.exists():
            candidates.extend([p for p in desktop.iterdir() if p.is_dir() and "nc" in p.name.lower()])

    scored: list[tuple[int, Path]] = []
    needles = ("voc", "longtail", "class_split", "class_freq", "get_voc", "metrics", "validate")
    for candidate in candidates:
        if not candidate.exists():
            continue
        files = [p.name.lower() for p in candidate.rglob("*") if p.is_file()]
        score = sum(any(needle in name for name in files) for needle in needles)
        nested = candidate / "MLC-NC-RAW"
        if nested.exists():
            nested_files = [p.name.lower() for p in nested.rglob("*") if p.is_file()]
            nested_score = sum(any(needle in name for name in nested_files) for needle in needles)
            scored.append((nested_score + 2, nested))
        scored.append((score, candidate))
    if not scored:
        return None
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[0][1]


def _load_pickle(path: Path) -> Any:
    with path.open("rb") as handle:
        return pickle.load(handle)


def inspect_nc_voclt_files(path: str | Path) -> dict[str, str | None]:
    root = Path(path)
    longtail = root / "appendix" / "VOCdevkit" / "longtail2012"
    return {
        "root": str(root),
        "longtail_dir": str(longtail) if longtail.exists() else None,
        "img_id": str(longtail / "img_id.txt") if (longtail / "img_id.txt").exists() else None,
        "class_split": str(longtail / "class_split.pkl") if (longtail / "class_split.pkl").exists() else None,
        "class_freq": str(longtail / "class_freq.pkl") if (longtail / "class_freq.pkl").exists() else None,
    }


def load_nc_class_split(path: str | Path) -> dict[str, list[int]] | None:
    files = inspect_nc_voclt_files(path)
    split_path = files.get("class_split")
    if not split_path:
        return None
    raw = _load_pickle(Path(split_path))
    return {
        "head": sorted(int(x) for x in raw.get("head", [])),
        "medium": sorted(int(x) for x in raw.get("middle", raw.get("medium", []))),
        "tail": sorted(int(x) for x in raw.get("tail", [])),
    }


def load_nc_voclt_indices(path: str | Path, image_ids: list[str]) -> dict[str, Any] | None:
    files = inspect_nc_voclt_files(path)
    img_path = files.get("img_id")
    freq_path = files.get("class_freq")
    if not img_path or not freq_path:
        return None

    nc_image_ids = [line.strip()[:11] for line in Path(img_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    raw_freq = _load_pickle(Path(freq_path))
    labels = np.asarray(raw_freq.get("gt_labels"), dtype=np.float32)
    if labels.ndim != 2 or labels.shape[0] != len(nc_image_ids):
        raise ValueError("NC VOC-LT labels do not match img_id.txt")

    id_to_index = {image_id: idx for idx, image_id in enumerate(image_ids)}
    train_indices = []
    kept_labels = []
    kept_ids = []
    for row_idx, image_id in enumerate(nc_image_ids):
        if image_id in id_to_index:
            train_indices.append(id_to_index[image_id])
            kept_labels.append(labels[row_idx])
            kept_ids.append(image_id)

    class_split = load_nc_class_split(path)
    class_counts = labels.sum(axis=0).astype(int).tolist()
    return {
        "train_indices": train_indices,
        "image_ids": kept_ids,
        "labels": np.asarray(kept_labels, dtype=np.float32),
        "class_counts": class_counts,
        "class_split": class_split,
        "class_order": list(range(labels.shape[1])),
        "source": "nc_project",
        "nc_project_path": str(path),
    }


def load_nc_metrics_config(path: str | Path) -> dict[str, Any]:
    validate = Path(path) / "validate_voc.py"
    threshold = 0.5
    if validate.exists():
        text = validate.read_text(encoding="utf-8", errors="ignore")
        if "--thr" in text and "default=0.75" in text:
            threshold = 0.75
    return {"threshold": threshold, "metric_style": "nc", "uses_per_class_ap": True}


def save_split_json(split: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = {}
    for key, value in split.items():
        if isinstance(value, np.ndarray):
            clean[key] = value.tolist()
        else:
            clean[key] = value
    path.write_text(json.dumps(clean, indent=2), encoding="utf-8")
