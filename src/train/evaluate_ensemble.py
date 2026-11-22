from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.train.common import feature_source_dirs
from src.train.eval_cached_baseline import load_classifier_from_checkpoint, select_baseline_checkpoint
from src.train.train_fdcd_head import load_decomposed_split, load_head_from_checkpoint, load_sanitizer_from_checkpoint
from src.utils.config import get_section, load_config
from src.utils.io import save_json, torch_load
from src.utils.memory import get_device
from src.utils.metrics import evaluate_multilabel


@torch.no_grad()
def _fdcd_logits(cfg: dict[str, Any], split: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    head = load_head_from_checkpoint(cfg, device=device)
    sanitizer = load_sanitizer_from_checkpoint(cfg, device=device)
    z_res, z_cooc, labels = load_decomposed_split(cfg, split)
    loader = DataLoader(TensorDataset(z_res, z_cooc, labels), batch_size=int(get_section(cfg, "fdcd_head").get("batch_size", 256)))
    logits = []
    for batch_res, batch_cooc, _ in loader:
        batch_res = batch_res.to(device).float()
        batch_cooc = batch_cooc.to(device).float()
        if sanitizer is not None:
            batch_res = sanitizer(batch_res)
        logits.append(head(batch_res, batch_cooc)["logits"].detach().cpu())
    return torch.cat(logits, dim=0), labels


@torch.no_grad()
def _baseline_logits(cfg: dict[str, Any], split: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    classifier = load_classifier_from_checkpoint(select_baseline_checkpoint(cfg), device)
    dirs = feature_source_dirs(cfg)
    data = torch_load(dirs["features"] / f"features_{split}.pt", map_location="cpu")
    z = data["Z"].float()
    labels = data["labels"].float()
    loader = DataLoader(TensorDataset(z, labels), batch_size=int(get_section(cfg, "cache").get("batch_size", 256)))
    logits = []
    for batch_z, _ in loader:
        logits.append(classifier(batch_z.to(device).float()).detach().cpu())
    return torch.cat(logits, dim=0), labels


def run(
    fdcd_configs: list[str],
    baseline_configs: list[str],
    output_dir: str | Path,
    split: str = "test",
) -> dict[str, Any]:
    if not fdcd_configs and not baseline_configs:
        raise ValueError("At least one FDCD or baseline config is required.")
    configs = [load_config(path) for path in [*fdcd_configs, *baseline_configs]]
    device = get_device(str(configs[0].get("device", "auto")))
    logits_all = []
    labels_ref = None
    for cfg in configs[: len(fdcd_configs)]:
        logits, labels = _fdcd_logits(cfg, split, device)
        logits_all.append(logits)
        labels_ref = labels if labels_ref is None else labels_ref
        if not torch.equal(labels_ref, labels):
            raise ValueError("FDCD ensemble member labels do not match.")
    for cfg in configs[len(fdcd_configs) :]:
        logits, labels = _baseline_logits(cfg, split, device)
        logits_all.append(logits)
        labels_ref = labels if labels_ref is None else labels_ref
        if not torch.equal(labels_ref, labels):
            raise ValueError("Baseline ensemble member labels do not match.")

    logits = torch.stack(logits_all, dim=0).mean(dim=0)
    labels = labels_ref.float()
    ref_cfg = configs[0]
    feature_dirs = feature_source_dirs(ref_cfg)
    dependency = torch_load(feature_dirs["features"] / "dependency_A.pt", map_location="cpu")["A"]
    train_features = torch_load(feature_dirs["features"] / "features_train.pt", map_location="cpu")
    class_split = train_features.get("class_split")
    eval_cfg = get_section(ref_cfg, "eval")
    dep_cfg = get_section(ref_cfg, "dependency")
    metrics = evaluate_multilabel(
        logits,
        labels,
        threshold=float(eval_cfg.get("threshold", 0.5)),
        counts=labels.sum(dim=0),
        dependency=dependency,
        topk=int(dep_cfg.get("topk", 2)),
        pred_topk=eval_cfg.get("topk"),
        class_split=class_split,
    )
    metrics["split"] = split
    metrics["ensemble_fdcd_configs"] = fdcd_configs
    metrics["ensemble_baseline_configs"] = baseline_configs
    metrics["ensemble_size"] = len(logits_all)
    out_dir = Path(output_dir)
    save_json(metrics, out_dir / "logs" / "eval_metrics.json")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fdcd-configs", nargs="*", default=[])
    parser.add_argument("--baseline-configs", nargs="*", default=[])
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = run(args.fdcd_configs, args.baseline_configs, args.output_dir, split=args.split)
    print(f"ensemble mAP: {metrics.get('mAP')}")
    print(f"head_AP/medium_AP/tail_AP: {metrics.get('head_AP')} {metrics.get('medium_AP')} {metrics.get('tail_AP')}")
    print(f"dependency_FPR: {metrics.get('dependency_FPR')}")


if __name__ == "__main__":
    main()
