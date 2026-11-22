from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.train.train_lad_head import (
    load_diffusion_score_split,
    load_raw_diffusion_score_split,
    load_lad_head_from_checkpoint,
    load_lad_split,
)
from src.utils.config import get_section, load_config
from src.utils.io import save_json
from src.utils.memory import get_device
from src.utils.metrics import average_precision_binary, evaluate_multilabel


@torch.no_grad()
def collect_lad_logits(
    config_path: str,
    name: str,
    split: str,
    device: torch.device,
) -> dict[str, Any]:
    cfg = load_config(config_path)
    head = load_lad_head_from_checkpoint(cfg, device=device)
    visual, diffusion, baseline_logits, labels, meta = load_lad_split(cfg, split)
    diffusion_scores = load_diffusion_score_split(cfg, split, labels, image_ids=meta.get("image_ids"))
    raw_diffusion_scores = load_raw_diffusion_score_split(cfg, split, labels, image_ids=meta.get("image_ids"))
    tensors = [visual, diffusion, baseline_logits, labels]
    if diffusion_scores is not None:
        tensors.append(diffusion_scores)
    if raw_diffusion_scores is not None:
        tensors.append(raw_diffusion_scores)
    loader = DataLoader(
        TensorDataset(*tensors),
        batch_size=int(get_section(cfg, "lad_head").get("batch_size", 256)),
        shuffle=False,
    )

    outputs: dict[str, list[torch.Tensor]] = {
        "final": [],
        "visual": [],
        "diffusion": [],
        "score": [],
        "baseline": [],
        "labels": [],
    }
    for batch in loader:
        batch_visual, batch_diffusion, batch_baseline, batch_labels = batch[:4]
        cursor = 4
        batch_scores = None
        if diffusion_scores is not None:
            batch_scores = batch[cursor]
            cursor += 1
        batch_raw_scores = batch[cursor] if raw_diffusion_scores is not None else None
        out = head(
            batch_visual.to(device).float(),
            batch_diffusion.to(device).float(),
            baseline_logits=batch_baseline.to(device).float(),
            diffusion_scores=batch_scores.to(device).float() if batch_scores is not None else None,
            raw_score_logits=batch_raw_scores.to(device).float() if batch_raw_scores is not None else None,
        )
        outputs["final"].append(out["logits"].detach().cpu())
        outputs["visual"].append(out["visual_logits"].detach().cpu())
        outputs["diffusion"].append(out["diffusion_logits"].detach().cpu())
        outputs["score"].append(out["score_logits"].detach().cpu())
        outputs["baseline"].append(batch_baseline.detach().cpu().float())
        outputs["labels"].append(batch_labels.detach().cpu().float())

    return {
        "name": name,
        "config": config_path,
        "final": torch.cat(outputs["final"], dim=0),
        "visual": torch.cat(outputs["visual"], dim=0),
        "diffusion": torch.cat(outputs["diffusion"], dim=0),
        "score": torch.cat(outputs["score"], dim=0),
        "baseline": torch.cat(outputs["baseline"], dim=0),
        "labels": torch.cat(outputs["labels"], dim=0),
        "image_ids": list(meta.get("image_ids", [])),
        "class_split": meta.get("class_split"),
        "class_counts": meta.get("class_counts"),
    }


def _candidate_dict(outputs: list[dict[str, Any]], include_branches: bool = True) -> dict[str, torch.Tensor]:
    candidates: dict[str, torch.Tensor] = {"baseline": outputs[0]["baseline"]}
    for item in outputs:
        name = str(item["name"])
        candidates[f"{name}_final"] = item["final"]
        if include_branches:
            candidates[f"{name}_visual"] = item["visual"]
            candidates[f"{name}_diffusion"] = item["diffusion"]
            candidates[f"{name}_score"] = item["score"]
    return candidates


def _assert_aligned(outputs: list[dict[str, Any]]) -> None:
    labels = outputs[0]["labels"]
    image_ids = outputs[0]["image_ids"]
    for item in outputs[1:]:
        if not torch.equal(labels, item["labels"]):
            raise ValueError(f"Labels differ for candidate {item['name']}")
        if image_ids and item["image_ids"] and image_ids != item["image_ids"]:
            raise ValueError(f"Image ids differ for candidate {item['name']}")


def _metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    counts: torch.Tensor,
    class_split: dict[str, list[int]] | None,
    threshold: float,
) -> dict[str, Any]:
    return evaluate_multilabel(
        logits,
        labels,
        threshold=threshold,
        counts=counts,
        class_split=class_split,
    )


def _subset_candidates(candidates: dict[str, torch.Tensor], keep: list[str]) -> dict[str, torch.Tensor]:
    return {name: candidates[name] for name in keep if name in candidates}


def pairwise_calibrate_per_class(
    val_candidates: dict[str, torch.Tensor],
    test_candidates: dict[str, torch.Tensor],
    val_labels: torch.Tensor,
    step: float,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    names = list(val_candidates)
    values = [round(i * float(step), 8) for i in range(int(round(1.0 / float(step))) + 1)]
    calibrated = torch.zeros_like(next(iter(test_candidates.values())))
    choices: list[dict[str, Any]] = []
    val_np = {name: tensor.detach().cpu().numpy() for name, tensor in val_candidates.items()}
    test_np = {name: tensor.detach().cpu().numpy() for name, tensor in test_candidates.items()}
    labels_np = val_labels.detach().cpu().numpy().astype(bool)

    for cls in range(val_labels.shape[1]):
        best: tuple[float, str, str, float] | None = None
        for left_idx, left in enumerate(names):
            for right in names[left_idx:]:
                weights = [1.0] if left == right else values
                for weight in weights:
                    scores = weight * val_np[left][:, cls] + (1.0 - weight) * val_np[right][:, cls]
                    ap = average_precision_binary(labels_np[:, cls], scores)
                    if best is None or ap > best[0]:
                        best = (float(ap), left, right, float(weight))
        assert best is not None
        _, left, right, weight = best
        calibrated[:, cls] = torch.from_numpy(
            weight * test_np[left][:, cls] + (1.0 - weight) * test_np[right][:, cls]
        )
        choices.append(
            {
                "class_index": int(cls),
                "val_ap": float(best[0]),
                "left": left,
                "right": right,
                "left_weight": float(weight),
                "right_weight": float(1.0 - weight),
            }
        )
    return calibrated, choices


def _simplex_integer_weights(parts: int, total: int) -> list[tuple[int, ...]]:
    if parts <= 0:
        raise ValueError("parts must be positive")
    if parts == 1:
        return [(total,)]
    weights: list[tuple[int, ...]] = []
    for value in range(total + 1):
        for rest in _simplex_integer_weights(parts - 1, total - value):
            weights.append((value, *rest))
    return weights


def simplex_calibrate_per_class(
    val_candidates: dict[str, torch.Tensor],
    test_candidates: dict[str, torch.Tensor],
    val_labels: torch.Tensor,
    step: float,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    names = list(val_candidates)
    if not names:
        raise ValueError("At least one candidate is required")

    scale = int(round(1.0 / float(step)))
    if scale <= 0 or abs((1.0 / scale) - float(step)) > 1e-8:
        raise ValueError("--step must evenly divide 1.0 for simplex calibration")
    weight_grid = [
        tuple(float(value) / float(scale) for value in values)
        for values in _simplex_integer_weights(len(names), scale)
    ]

    calibrated = torch.zeros_like(next(iter(test_candidates.values())))
    choices: list[dict[str, Any]] = []
    val_np = {name: tensor.detach().cpu().numpy() for name, tensor in val_candidates.items()}
    test_np = {name: tensor.detach().cpu().numpy() for name, tensor in test_candidates.items()}
    labels_np = val_labels.detach().cpu().numpy().astype(bool)

    for cls in range(val_labels.shape[1]):
        best_ap = -1.0
        best_weights = weight_grid[0]
        for weights in weight_grid:
            scores = np.zeros(val_labels.shape[0], dtype=np.float32)
            for name, weight in zip(names, weights):
                if weight:
                    scores += float(weight) * val_np[name][:, cls]
            ap = average_precision_binary(labels_np[:, cls], scores)
            if ap > best_ap:
                best_ap = float(ap)
                best_weights = weights

        test_scores = np.zeros(next(iter(test_candidates.values())).shape[0], dtype=np.float32)
        for name, weight in zip(names, best_weights):
            if weight:
                test_scores += float(weight) * test_np[name][:, cls]
        calibrated[:, cls] = torch.from_numpy(test_scores)
        choices.append(
            {
                "class_index": int(cls),
                "val_ap": float(best_ap),
                "weights": {
                    name: float(weight)
                    for name, weight in zip(names, best_weights)
                    if float(weight) > 0.0
                },
            }
        )
    return calibrated, choices


def run(
    config_paths: list[str],
    names: list[str],
    output_dir: str | Path,
    split: str = "test",
    step: float = 0.05,
    include_branches: bool = True,
    calibrator: str = "pairwise",
) -> dict[str, Any]:
    if len(config_paths) != len(names):
        raise ValueError("--configs and --names must have the same length")
    if not config_paths:
        raise ValueError("At least one config is required")

    ref_cfg = load_config(config_paths[0])
    device = get_device(str(ref_cfg.get("device", "auto")))
    train_visual, _, _, train_labels, train_meta = load_lad_split(ref_cfg, "train")
    del train_visual
    counts = train_labels.sum(dim=0)
    if train_meta.get("class_counts") is not None:
        counts = torch.tensor(train_meta["class_counts"], dtype=torch.float32)
    class_split = train_meta.get("class_split")
    threshold = float(get_section(ref_cfg, "eval").get("threshold", 0.5))

    val_outputs = [collect_lad_logits(path, name, "val", device) for path, name in zip(config_paths, names)]
    test_outputs = [collect_lad_logits(path, name, split, device) for path, name in zip(config_paths, names)]
    _assert_aligned(val_outputs)
    _assert_aligned(test_outputs)

    val_candidates = _candidate_dict(val_outputs, include_branches=include_branches)
    test_candidates = _candidate_dict(test_outputs, include_branches=include_branches)
    labels = test_outputs[0]["labels"]

    single_metrics = {
        name: _metrics(logits, labels, counts, class_split, threshold)
        for name, logits in test_candidates.items()
    }

    candidate_names = list(test_candidates)
    subsets = {
        "all": candidate_names,
        "no_dde": [name for name in candidate_names if "dde" not in name.lower()],
        "no_des": [name for name in candidate_names if "des" not in name.lower()],
        "final_only": ["baseline", *[f"{name}_final" for name in names]],
        "diffusion_only": [name for name in candidate_names if name != "baseline" and "visual" not in name.lower()],
    }

    calibrator = calibrator.lower()
    if calibrator not in {"pairwise", "simplex", "both"}:
        raise ValueError("--calibrator must be one of: pairwise, simplex, both")

    calibrated: dict[str, Any] = {}
    calibrators = []
    if calibrator in {"pairwise", "both"}:
        calibrators.append(("pairwise", pairwise_calibrate_per_class))
    if calibrator in {"simplex", "both"}:
        calibrators.append(("simplex", simplex_calibrate_per_class))

    calibration_cache: dict[tuple[str, tuple[str, ...]], dict[str, Any]] = {}
    for subset_name, keep_names in subsets.items():
        keep_names = [name for name in keep_names if name in val_candidates]
        if not keep_names:
            continue
        for calibrator_name, calibrate in calibrators:
            cache_key = (calibrator_name, tuple(keep_names))
            if cache_key in calibration_cache:
                metrics = dict(calibration_cache[cache_key])
                metrics["candidates"] = keep_names
            else:
                logits, choices = calibrate(
                    _subset_candidates(val_candidates, keep_names),
                    _subset_candidates(test_candidates, keep_names),
                    val_outputs[0]["labels"],
                    step=step,
                )
                metrics = _metrics(logits, labels, counts, class_split, threshold)
                metrics["choices"] = choices
                metrics["candidates"] = keep_names
                calibration_cache[cache_key] = dict(metrics)
            result_name = subset_name if calibrator != "both" else f"{calibrator_name}_{subset_name}"
            calibrated[result_name] = metrics

    result = {
        "split": split,
        "step": float(step),
        "calibrator": calibrator,
        "configs": config_paths,
        "names": names,
        "class_split": class_split,
        "single_metrics": single_metrics,
        "calibrated": calibrated,
    }
    out_dir = Path(output_dir)
    save_json(result, out_dir / "logs" / f"logit_fusion_{split}.json")
    summary = {
        "single_mAP": {name: metrics.get("mAP") for name, metrics in single_metrics.items()},
        "calibrated_mAP": {name: metrics.get("mAP") for name, metrics in calibrated.items()},
        "calibrated_tail_AP": {name: metrics.get("tail_AP") for name, metrics in calibrated.items()},
    }
    save_json(summary, out_dir / "logs" / f"logit_fusion_{split}_summary.json")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", required=True)
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--calibrator", default="pairwise", choices=["pairwise", "simplex", "both"])
    parser.add_argument("--no-branches", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run(
        args.configs,
        args.names,
        args.output_dir,
        split=args.split,
        step=float(args.step),
        include_branches=not args.no_branches,
        calibrator=str(args.calibrator),
    )
    summary = {
        name: metrics.get("mAP")
        for name, metrics in result["calibrated"].items()
    }
    print(f"logit fusion calibrated mAP: {summary}")


if __name__ == "__main__":
    main()
