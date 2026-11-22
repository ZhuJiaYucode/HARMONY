from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.train.common import feature_source_dirs, output_dirs
from src.utils.config import get_section, load_config
from src.utils.io import save_json, torch_load
from src.utils.metrics import evaluate_multilabel


def _load_class_specific_linear_class():
    path = Path(__file__).resolve().parents[1] / "models" / "classifier.py"
    spec = importlib.util.spec_from_file_location("_fdcd_classifier", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load classifier module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ClassSpecificLinear


ClassSpecificLinear = _load_class_specific_linear_class()


def select_baseline_checkpoint(cfg: dict[str, Any]) -> Path:
    dirs = feature_source_dirs(cfg)
    best_path = dirs["checkpoints"] / "baseline_best.pt"
    latest_path = dirs["checkpoints"] / "baseline.pt"
    checkpoint_path = best_path if best_path.exists() else latest_path
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Baseline checkpoint not found: {checkpoint_path}")
    return checkpoint_path


def _classifier_state_from_checkpoint(checkpoint: dict[str, Any]) -> dict[str, torch.Tensor]:
    state = checkpoint.get("model", checkpoint)
    direct = {
        "weight": state.get("classifier.weight"),
        "bias": state.get("classifier.bias"),
    }
    if direct["weight"] is not None and direct["bias"] is not None:
        return direct

    if state.get("weight") is not None and state.get("bias") is not None:
        return {"weight": state["weight"], "bias": state["bias"]}

    classifier_items = {key: value for key, value in state.items() if "classifier" in key}
    weight_key = next((key for key in classifier_items if key.endswith("weight")), None)
    bias_key = next((key for key in classifier_items if key.endswith("bias")), None)
    if weight_key and bias_key:
        print(f"warning: using classifier-like keys: {weight_key}, {bias_key}")
        return {"weight": classifier_items[weight_key], "bias": classifier_items[bias_key]}

    keys = ", ".join(list(state.keys())[:40])
    raise RuntimeError(f"Could not find classifier.weight/classifier.bias in checkpoint. First keys: {keys}")


def load_classifier_from_checkpoint(checkpoint_path: str | Path, device: torch.device) -> torch.nn.Module:
    checkpoint = torch_load(checkpoint_path, map_location=device)
    state = _classifier_state_from_checkpoint(checkpoint)
    weight = state["weight"]
    if weight.ndim != 2:
        raise RuntimeError(f"classifier weight must be [C, D], got {tuple(weight.shape)}")
    classifier = ClassSpecificLinear(num_classes=weight.shape[0], feature_dim=weight.shape[1]).to(device)
    classifier.load_state_dict(state, strict=True)
    classifier.eval()
    return classifier


def _load_cached_split(cfg: dict[str, Any], split: str) -> dict[str, Any]:
    dirs = feature_source_dirs(cfg)
    path = dirs["features"] / f"features_{split}.pt"
    if not path.exists():
        raise FileNotFoundError("Cached features not found. Run cache_features first.")
    return torch_load(path, map_location="cpu")


@torch.no_grad()
def run(config: str | dict[str, Any], split: str = "test") -> dict[str, Any]:
    cfg = load_config(config)
    save_dirs = output_dirs(cfg)
    feature_dirs = feature_source_dirs(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() and str(cfg.get("device", "auto")) != "cpu" else "cpu")
    checkpoint_path = select_baseline_checkpoint(cfg)
    classifier = load_classifier_from_checkpoint(checkpoint_path, device)
    data = _load_cached_split(cfg, split)
    z = data["Z"].float()
    labels = data["labels"].float()
    loader = DataLoader(TensorDataset(z, labels), batch_size=int(get_section(cfg, "cache").get("batch_size", 256)))
    logits_all = []
    labels_all = []
    for batch_z, batch_labels in loader:
        logits_all.append(classifier(batch_z.to(device).float()).cpu())
        labels_all.append(batch_labels.cpu())

    dependency = None
    dep_path = feature_dirs["features"] / "dependency_A.pt"
    if dep_path.exists():
        dependency = torch_load(dep_path, map_location="cpu")["A"]
    train_path = feature_dirs["features"] / "features_train.pt"
    class_split = None
    if train_path.exists():
        class_split = torch_load(train_path, map_location="cpu").get("class_split")

    eval_cfg = get_section(cfg, "eval")
    dep_cfg = get_section(cfg, "dependency")
    metrics = evaluate_multilabel(
        torch.cat(logits_all, dim=0),
        torch.cat(labels_all, dim=0),
        threshold=float(eval_cfg.get("threshold", 0.5)),
        counts=labels.sum(dim=0),
        dependency=dependency,
        topk=int(dep_cfg.get("topk", 2)),
        pred_topk=eval_cfg.get("topk"),
        class_split=class_split,
    )
    metrics["split"] = split
    metrics["checkpoint"] = str(checkpoint_path)

    baseline_metrics_path = feature_dirs["logs"] / "baseline_metrics.json"
    if baseline_metrics_path.exists():
        import json

        baseline_metrics = json.load(open(baseline_metrics_path, encoding="utf-8"))
        baseline_best = baseline_metrics.get("best_mAP", baseline_metrics.get("mAP"))
        metrics["baseline_best_mAP"] = baseline_best
        metrics["mAP_diff_from_baseline_best"] = None if baseline_best is None else metrics["mAP"] - float(baseline_best)

    save_json(metrics, save_dirs["logs"] / "cached_baseline_metrics.json")
    print(f"cached_baseline mAP: {metrics.get('mAP')}")
    print(f"CP/CR/CF1: {metrics.get('CP')} {metrics.get('CR')} {metrics.get('CF1')}")
    print(f"OP/OR/OF1: {metrics.get('OP')} {metrics.get('OR')} {metrics.get('OF1')}")
    print(f"head_AP/mid_AP/tail_AP: {metrics.get('head_AP')} {metrics.get('medium_AP')} {metrics.get('tail_AP')}")
    if "mAP_diff_from_baseline_best" in metrics:
        print(f"difference from baseline_best_mAP: {metrics['mAP_diff_from_baseline_best']}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/voc_4gb_stable_debug.yaml")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.config, split=args.split)


if __name__ == "__main__":
    main()
