from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import Subset

from src.train.common import build_dataset
from src.train.train_semantic_harmony import _class_text_features
from src.utils.config import load_config
from src.utils.io import stage_dirs


def run(config: str | Path | dict) -> Path:
    cfg = load_config(config)
    dataset = build_dataset(cfg, "train")
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    class_names = getattr(dataset, "classes", None)
    if not class_names:
        raise ValueError("class-text caching requires dataset-provided class names")
    device = torch.device(
        str(cfg.get("device", "cuda")) if torch.cuda.is_available() else "cpu"
    )
    root = stage_dirs(cfg["output_dir"])["root"]
    features = _class_text_features(
        cfg,
        [str(name) for name in class_names],
        device,
        root,
    )
    path = root / "features" / "class_text_features.pt"
    print(
        json.dumps(
            {
                "classes": len(class_names),
                "feature_dim": int(features.shape[-1]),
                "path": str(path),
                "uses_test": False,
            }
        ),
        flush=True,
    )
    return path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cache frozen SD class-text features without fitting a posterior."
    )
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
