from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def torch_save(data: Any, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    torch.save(data, path)


def torch_load(path: str | Path, map_location=None) -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # Older PyTorch does not expose weights_only.
        return torch.load(path, map_location=map_location)


def stage_dirs(output_dir: str | Path) -> dict[str, Path]:
    root = ensure_dir(output_dir)
    return {
        "root": root,
        "checkpoints": ensure_dir(root / "checkpoints"),
        "features": ensure_dir(root / "features"),
        "logs": ensure_dir(root / "logs"),
    }
