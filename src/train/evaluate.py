from __future__ import annotations

import argparse
from typing import Any

import torch

from src.train.common import feature_source_dirs, output_dirs
from src.train.train_lad_head import (
    evaluate_lad_head,
    load_diffusion_score_split,
    load_lad_head_from_checkpoint,
    load_lad_split,
    resolve_tail_classes,
)
from src.utils.config import get_section, load_config
from src.utils.io import save_json, torch_load
from src.utils.memory import get_device


def _run_fdcd(config: dict[str, Any], split: str) -> dict:
    from src.train.train_fdcd_head import (
        _load_cooc_diffusion,
        evaluate_head,
        load_adversary_from_checkpoint,
        load_decomposed_split,
        load_head_from_checkpoint,
        load_sanitizer_from_checkpoint,
    )

    dirs = output_dirs(config)
    feature_dirs = feature_source_dirs(config)
    device = get_device(str(config.get("device", "auto")))
    dependency = torch_load(feature_dirs["features"] / "dependency_A.pt", map_location="cpu")["A"]
    train_features = torch_load(feature_dirs["features"] / "features_train.pt", map_location="cpu")
    class_split = train_features.get("class_split")
    head = load_head_from_checkpoint(config, device=device)
    sanitizer = load_sanitizer_from_checkpoint(config, device=device)
    adversary = load_adversary_from_checkpoint(config, device=device)
    cooc_diffusion = _load_cooc_diffusion(config, device)
    z_res, z_cooc, labels = load_decomposed_split(config, split)
    metrics = evaluate_head(
        head,
        z_res,
        z_cooc,
        labels,
        device,
        config,
        dependency=dependency,
        class_split=class_split,
        sanitizer=sanitizer,
        adversary=adversary,
        cooc_diffusion=cooc_diffusion,
    )
    save_json(metrics, dirs["logs"] / "eval_metrics.json")
    return metrics


def run(config: str | dict[str, Any], split: str = "test") -> dict:
    cfg = load_config(config)
    if str(cfg.get("method", "lad_mlc")).lower() in {"fdcd", "legacy_fdcd"}:
        return _run_fdcd(cfg, split)

    dirs = output_dirs(cfg)
    device = get_device(str(cfg.get("device", "auto")))
    train_visual, _, _, train_labels, train_meta = load_lad_split(cfg, "train")
    del train_visual
    class_split = train_meta.get("class_split")
    train_counts = train_meta.get("class_counts")
    counts = train_labels.sum(dim=0) if train_counts is None else train_counts
    if not hasattr(counts, "detach"):
        counts = torch.tensor(counts, dtype=torch.float32)
    tail_classes = resolve_tail_classes(
        train_labels,
        class_split,
        tail_ratio=float(get_section(cfg, "lad_head").get("tail_ratio", 1 / 3)),
    )
    visual_features, diffusion_features, baseline_logits, labels, meta = load_lad_split(cfg, split)
    diffusion_scores = load_diffusion_score_split(cfg, split, labels, image_ids=meta.get("image_ids"))
    from src.train.train_lad_head import load_raw_diffusion_score_split

    raw_diffusion_scores = load_raw_diffusion_score_split(cfg, split, labels, image_ids=meta.get("image_ids"))
    head = load_lad_head_from_checkpoint(cfg, device=device)
    metrics = evaluate_lad_head(
        head,
        visual_features,
        diffusion_features,
        baseline_logits,
        labels,
        device,
        cfg,
        diffusion_scores=diffusion_scores,
        raw_diffusion_scores=raw_diffusion_scores,
        class_split=class_split,
        counts=counts,
        tail_classes=tail_classes,
    )
    save_json(metrics, dirs["logs"] / "eval_metrics.json")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/voc_4gb.yaml")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.config, split=args.split)


if __name__ == "__main__":
    main()
