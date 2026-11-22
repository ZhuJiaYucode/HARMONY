from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Subset
from tqdm import tqdm

from src.models import compute_prototypes
from src.train.common import (
    build_baseline_model,
    build_dataset,
    load_baseline_state_compatible,
    make_loader,
    move_batch,
    output_dirs,
)
from src.utils.config import get_section, load_config
from src.utils.dependency import compute_dependency_matrix
from src.utils.io import torch_load, torch_save
from src.utils.memory import get_device
from src.utils.seed import set_seed


def select_baseline_checkpoint(dirs: dict[str, Path], ckpt: str | Path | None = None) -> Path:
    if ckpt:
        checkpoint_path = Path(ckpt)
    else:
        best_path = dirs["checkpoints"] / "baseline_best.pt"
        latest_path = dirs["checkpoints"] / "baseline.pt"
        checkpoint_path = best_path if best_path.exists() else latest_path
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Baseline checkpoint not found for feature cache: {checkpoint_path}")
    return checkpoint_path


@torch.no_grad()
def _cache_split(model, loader, device: torch.device, fp16: bool) -> dict[str, Any]:
    model.eval()
    features = []
    baseline_logits = []
    labels_all = []
    image_ids_all: list[str] = []
    for batch in tqdm(loader, desc="cache features", leave=False):
        images, labels, image_ids = move_batch(batch, device)
        out = model(images)
        z = out["Z"].detach().cpu()
        logits = out["logits"].detach().cpu()
        if fp16:
            z = z.half()
            logits = logits.half()
        features.append(z)
        baseline_logits.append(logits)
        labels_all.append(labels.detach().cpu())
        image_ids_all.extend(list(image_ids))
    return {
        "Z": torch.cat(features, dim=0),
        "baseline_logits": torch.cat(baseline_logits, dim=0),
        "labels": torch.cat(labels_all, dim=0),
        "image_ids": image_ids_all,
    }


def run(
    config: str | dict[str, Any],
    ckpt: str | Path | None = None,
    synthetic: bool = False,
    splits: list[str] | tuple[str, ...] | None = None,
) -> dict[str, Path]:
    cfg = load_config(config)
    set_seed(int(cfg.get("seed", 42)))
    dirs = output_dirs(cfg)
    device = get_device(str(cfg.get("device", "auto")))
    cache_cfg = get_section(cfg, "cache")
    dep_cfg = get_section(cfg, "dependency")
    batch_size = int(cache_cfg.get("batch_size", 8))
    fp16 = bool(cache_cfg.get("fp16", True))

    checkpoint_path = select_baseline_checkpoint(dirs, ckpt=ckpt)
    print(f"Loading baseline checkpoint for feature cache: {checkpoint_path}")
    checkpoint = torch_load(checkpoint_path, map_location=device)
    model = build_baseline_model(cfg).to(device)
    skipped = load_baseline_state_compatible(model, checkpoint["model"])
    if skipped:
        print(f"baseline checkpoint loaded with compatible shape adaptation; skipped={skipped[:8]}")

    configured_splits = splits or cache_cfg.get(
        "splits", ("train", "val", "test")
    )
    if isinstance(configured_splits, str):
        configured_splits = [
            value.strip() for value in configured_splits.split(",") if value.strip()
        ]
    requested_splits = tuple(configured_splits)
    invalid_splits = set(requested_splits).difference({"train", "val", "test"})
    if invalid_splits:
        raise ValueError(f"Unsupported feature-cache splits: {sorted(invalid_splits)}")
    if "train" not in requested_splits:
        raise ValueError("feature caching requires the train split for prototypes")

    paths: dict[str, Path] = {}
    for split in requested_splits:
        dataset = build_dataset(cfg, split, synthetic=synthetic)
        loader = make_loader(dataset, batch_size=batch_size, shuffle=False, num_workers=int(get_section(cfg, "train_baseline").get("num_workers", 0)))
        data = _cache_split(model, loader, device, fp16=fp16)
        base_dataset = dataset
        while isinstance(base_dataset, Subset):
            base_dataset = base_dataset.dataset
        if hasattr(base_dataset, "class_split"):
            data["class_split"] = getattr(base_dataset, "class_split")
        if hasattr(base_dataset, "class_counts"):
            data["class_counts"] = getattr(base_dataset, "class_counts")
        if hasattr(base_dataset, "split_source"):
            data["split_source"] = getattr(base_dataset, "split_source")
        if hasattr(base_dataset, "label_budget_manifest"):
            data["positive_label_budget_manifest"] = getattr(
                base_dataset, "label_budget_manifest"
            )
        path = dirs["features"] / f"features_{split}.pt"
        torch_save(data, path)
        paths[split] = path

    train_data = torch_load(paths["train"], map_location="cpu")
    train_features = train_data["Z"].float()
    train_labels = train_data["labels"].float().clamp_min(0.0)
    prototypes = compute_prototypes(train_features, train_labels)
    dependency = compute_dependency_matrix(
        train_labels,
        method=str(dep_cfg.get("method", "conditional_lift")),
        clamp_negative=bool(dep_cfg.get("clamp_negative", True)),
        normalize=dep_cfg.get("normalize", "none"),
    )
    proto_path = dirs["features"] / "prototypes.pt"
    dep_path = dirs["features"] / "dependency_A.pt"
    torch_save({"P": prototypes}, proto_path)
    torch_save({"A": dependency}, dep_path)
    paths["prototypes"] = proto_path
    paths["dependency"] = dep_path
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/voc_4gb.yaml")
    parser.add_argument("--ckpt", default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.config, ckpt=args.ckpt, synthetic=args.synthetic, splits=args.splits)


if __name__ == "__main__":
    main()
