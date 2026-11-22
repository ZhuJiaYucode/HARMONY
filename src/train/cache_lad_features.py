from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from src.models.diffusion_features import build_timestep_feature_extractor
from src.train.common import build_dataset, make_loader, move_batch, output_dirs
from src.utils.config import get_section, load_config
from src.utils.io import torch_save
from src.utils.memory import get_device
from src.utils.seed import set_seed


def diffusion_feature_path(config: dict[str, Any], split: str) -> Path:
    return output_dirs(config)["features"] / f"lad_diffusion_features_{split}.pt"


@torch.no_grad()
def _cache_split(extractor, loader, device: torch.device, fp16: bool) -> dict[str, Any]:
    extractor.eval()
    diffusion_features = []
    labels_all = []
    image_ids_all: list[str] = []
    for batch in tqdm(loader, desc="cache LAD diffusion features", leave=False):
        images, labels, image_ids = move_batch(batch, device)
        features = extractor.extract(images).detach().cpu()
        if fp16:
            features = features.half()
        diffusion_features.append(features)
        labels_all.append(labels.detach().cpu().bool())
        image_ids_all.extend(list(image_ids))
    return {
        "Fdiff": torch.cat(diffusion_features, dim=0),
        "labels": torch.cat(labels_all, dim=0),
        "image_ids": image_ids_all,
    }


def run(config: str | dict[str, Any], synthetic: bool = False) -> dict[str, Path]:
    cfg = load_config(config)
    set_seed(int(cfg.get("seed", 42)))
    dirs = output_dirs(cfg)
    device = get_device(str(cfg.get("device", "auto")))
    diff_cfg = get_section(cfg, "diffusion_features")
    batch_size = int(diff_cfg.get("batch_size", 1))
    fp16_cache = bool(diff_cfg.get("cache_fp16", diff_cfg.get("fp16", True)))
    extractor_cfg = dict(diff_cfg)
    extractor_cfg.setdefault("seed", int(cfg.get("seed", 42)))
    extractor = build_timestep_feature_extractor(extractor_cfg, device=device)

    paths: dict[str, Path] = {}
    for split in ("train", "val", "test"):
        print(f"[lad_diffusion_cache] split={split} started", flush=True)
        dataset = build_dataset(cfg, split, synthetic=synthetic)
        loader = make_loader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=int(get_section(cfg, "train_baseline").get("num_workers", 0)),
        )
        data = _cache_split(extractor, loader, device, fp16=fp16_cache)
        base_dataset = dataset.dataset if hasattr(dataset, "dataset") else dataset
        if hasattr(base_dataset, "class_split"):
            data["class_split"] = getattr(base_dataset, "class_split")
        if hasattr(base_dataset, "class_counts"):
            data["class_counts"] = getattr(base_dataset, "class_counts")
        path = dirs["features"] / f"lad_diffusion_features_{split}.pt"
        torch_save(data, path)
        paths[split] = path
        print(
            f"[lad_diffusion_cache] split={split} done "
            f"samples={int(data['Fdiff'].shape[0])} timesteps={int(data['Fdiff'].shape[1])} "
            f"feature_dim={int(data['Fdiff'].shape[2])} path={path}",
            flush=True,
        )
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/voc_4gb.yaml")
    parser.add_argument("--synthetic", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.config, synthetic=args.synthetic)


if __name__ == "__main__":
    main()
