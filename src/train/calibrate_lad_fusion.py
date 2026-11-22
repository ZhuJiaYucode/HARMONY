from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.train.common import output_dirs
from src.train.train_lad_head import load_lad_head_from_checkpoint, load_lad_split
from src.utils.config import load_config
from src.utils.io import save_json
from src.utils.memory import get_device
from src.utils.metrics import average_precision_binary, evaluate_multilabel


@torch.no_grad()
def collect_branch_logits(
    config: dict[str, Any],
    split: str,
    device: torch.device,
) -> dict[str, Any]:
    head = load_lad_head_from_checkpoint(config, device=device)
    visual, diffusion, baseline_logits, labels, meta = load_lad_split(config, split)
    batch_size = int(config.get("lad_head", {}).get("batch_size", 256))
    loader = DataLoader(
        TensorDataset(visual, diffusion, baseline_logits, labels),
        batch_size=batch_size,
        shuffle=False,
    )
    fused_all = []
    diffusion_all = []
    visual_all = []
    base_all = []
    labels_all = []
    for batch_visual, batch_diffusion, batch_baseline, batch_labels in loader:
        out = head(
            batch_visual.to(device).float(),
            batch_diffusion.to(device).float(),
            baseline_logits=batch_baseline.to(device).float(),
        )
        fused_all.append(out["logits"].detach().cpu())
        diffusion_all.append(out["diffusion_logits"].detach().cpu())
        visual_all.append(out["visual_logits"].detach().cpu())
        base_all.append(batch_baseline.detach().cpu().float())
        labels_all.append(batch_labels.detach().cpu().float())
    return {
        "base": torch.cat(base_all, dim=0),
        "fused": torch.cat(fused_all, dim=0),
        "diff": torch.cat(diffusion_all, dim=0),
        "visual": torch.cat(visual_all, dim=0),
        "labels": torch.cat(labels_all, dim=0),
        "class_split": meta.get("class_split"),
    }


def build_weight_grid(step: float = 0.05) -> list[tuple[float, float, float]]:
    steps = int(round(1.0 / step))
    values = [round(i * step, 6) for i in range(steps + 1)]
    grid = []
    for base_weight in values:
        for fused_weight in values:
            diff_weight = round(1.0 - base_weight - fused_weight, 6)
            if diff_weight < -1e-9 or diff_weight > 1.0 + 1e-9:
                continue
            grid.append((base_weight, fused_weight, max(0.0, min(1.0, diff_weight))))
    return grid


def calibrate_per_class(
    val_outputs: dict[str, Any],
    test_outputs: dict[str, Any],
    counts: torch.Tensor,
    threshold: float,
    step: float = 0.05,
) -> tuple[dict[str, Any], torch.Tensor]:
    val_base = val_outputs["base"].numpy()
    val_fused = val_outputs["fused"].numpy()
    val_diff = val_outputs["diff"].numpy()
    val_labels = val_outputs["labels"].numpy().astype(bool)
    test_base = test_outputs["base"].numpy()
    test_fused = test_outputs["fused"].numpy()
    test_diff = test_outputs["diff"].numpy()

    grid = build_weight_grid(step=step)
    num_classes = val_labels.shape[1]
    calibrated_test = torch.zeros_like(test_outputs["base"])
    chosen_weights: list[dict[str, float | int]] = []
    for cls in range(num_classes):
        best: tuple[float, float, float, float] | None = None
        labels_cls = val_labels[:, cls]
        for base_weight, fused_weight, diff_weight in grid:
            scores = (
                base_weight * val_base[:, cls]
                + fused_weight * val_fused[:, cls]
                + diff_weight * val_diff[:, cls]
            )
            ap = average_precision_binary(labels_cls, scores)
            if best is None or ap > best[0]:
                best = (ap, base_weight, fused_weight, diff_weight)
        assert best is not None
        chosen_weights.append(
            {
                "class_index": cls,
                "val_ap": float(best[0]),
                "base_weight": float(best[1]),
                "fused_weight": float(best[2]),
                "diff_weight": float(best[3]),
            }
        )
        calibrated_test[:, cls] = (
            best[1] * test_outputs["base"][:, cls]
            + best[2] * test_outputs["fused"][:, cls]
            + best[3] * test_outputs["diff"][:, cls]
        )
    metrics = evaluate_multilabel(
        calibrated_test,
        test_outputs["labels"],
        threshold=threshold,
        counts=counts,
        class_split=test_outputs.get("class_split"),
    )
    metrics["calibration"] = {
        "mode": "per_class",
        "step": step,
        "weights": chosen_weights,
    }
    return metrics, calibrated_test


def run(config: str | dict[str, Any], split: str = "test", step: float = 0.05) -> dict[str, Any]:
    cfg = load_config(config)
    device = get_device(str(cfg.get("device", "auto")))
    train_visual, train_diffusion, train_baseline_logits, train_labels, train_meta = load_lad_split(cfg, "train")
    del train_visual, train_diffusion, train_baseline_logits
    counts = train_labels.sum(dim=0)
    val_outputs = collect_branch_logits(cfg, "val", device=device)
    eval_outputs = collect_branch_logits(cfg, split, device=device)
    metrics, _ = calibrate_per_class(
        val_outputs,
        eval_outputs,
        counts,
        threshold=float(cfg.get("eval", {}).get("threshold", 0.5)),
        step=step,
    )
    metrics["class_split"] = train_meta.get("class_split")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/voc_4gb.yaml")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    metrics = run(cfg, split=args.split, step=float(args.step))
    dirs = output_dirs(cfg)
    output_path = Path(args.output) if args.output else dirs["logs"] / "eval_metrics_calibrated_per_class.json"
    save_json(metrics, output_path)
    print(f"saved calibrated metrics to {output_path}")


if __name__ == "__main__":
    main()
