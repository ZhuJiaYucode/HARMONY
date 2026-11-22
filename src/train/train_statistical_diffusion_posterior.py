from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from src.utils.config import get_section, load_config
from src.utils.io import save_json, stage_dirs, torch_load, torch_save
from src.utils.metrics import evaluate_multilabel
from src.utils.seed import set_seed


def _feature_path(run: str | Path, filename: str) -> Path:
    root = Path(run)
    feature_dir = root if root.name == "features" else root / "features"
    return feature_dir / filename


def _load_visual(run: str | Path, split: str) -> dict[str, Any]:
    path = _feature_path(run, f"features_{split}.pt")
    payload = torch_load(path, map_location="cpu")
    if "baseline_logits" not in payload or "labels" not in payload:
        raise ValueError(f"visual payload misses baseline_logits/labels: {path}")
    return payload


def _load_evidence(run: str | Path, split: str) -> dict[str, Any]:
    path = _feature_path(run, f"diffusion_scores_{split}.pt")
    payload = torch_load(path, map_location="cpu")
    if payload.get("evidence_bank") is None and payload.get("raw_evidence_bank") is None:
        raise ValueError(f"diffusion payload misses evidence bank: {path}")
    return payload


def _assert_alignment(
    reference: dict[str, Any],
    candidate: dict[str, Any],
    source: str,
) -> None:
    reference_ids = [str(value) for value in reference.get("image_ids", [])]
    candidate_ids = [str(value) for value in candidate.get("image_ids", [])]
    if reference_ids and candidate_ids and reference_ids != candidate_ids:
        raise ValueError(f"image ids differ for {source}")
    if not torch.equal(
        torch.as_tensor(reference["labels"]).bool(),
        torch.as_tensor(candidate["labels"]).bool(),
    ):
        raise ValueError(f"labels differ for {source}")


def _select_classes(
    bank: torch.Tensor,
    scored_class_indices: list[int],
    class_indices: list[int],
) -> torch.Tensor:
    scored = [int(value) for value in scored_class_indices]
    active = [int(value) for value in class_indices]
    if bank.shape[1] == len(scored):
        positions = {class_index: position for position, class_index in enumerate(scored)}
        missing = [class_index for class_index in active if class_index not in positions]
        if missing:
            raise ValueError(f"compact evidence misses classes {missing}")
        indices = [positions[class_index] for class_index in active]
    else:
        if any(class_index < 0 or class_index >= bank.shape[1] for class_index in active):
            raise ValueError("dense evidence class axis is smaller than requested classes")
        indices = active
    return bank.index_select(1, torch.as_tensor(indices, dtype=torch.long))


def _mean_evidence_features(
    payload: dict[str, Any],
    class_indices: list[int],
) -> dict[str, torch.Tensor]:
    bank = payload.get("evidence_bank")
    if bank is None:
        bank = payload["raw_evidence_bank"]
    bank = _select_classes(
        torch.as_tensor(bank).float(),
        list(payload.get("scored_class_indices", range(torch.as_tensor(bank).shape[1]))),
        class_indices,
    )
    names = [str(value) for value in payload.get("evidence_types", [])]
    if len(names) != bank.shape[-1]:
        raise ValueError("evidence type names do not align with the bank")
    reduce_dims = tuple(range(2, bank.ndim - 1))
    return {
        name: bank[..., index].mean(dim=reduce_dims)
        for index, name in enumerate(names)
    }


def _fit_candidate(
    train_feature: torch.Tensor,
    train_labels: torch.Tensor,
) -> dict[str, torch.Tensor]:
    labels = train_labels.bool()
    positives = labels.float().sum(dim=0).clamp_min(1.0)
    negatives = (~labels).float().sum(dim=0).clamp_min(1.0)
    positive_mean = (train_feature * labels.float()).sum(dim=0) / positives
    negative_mean = (train_feature * (~labels).float()).sum(dim=0) / negatives
    mean = train_feature.mean(dim=0)
    std = train_feature.std(dim=0, unbiased=False).clamp_min(1e-6)
    direction = torch.where(positive_mean >= negative_mean, 1.0, -1.0)
    separation = (positive_mean - negative_mean).abs() / std
    return {
        "mean": mean,
        "std": std,
        "direction": direction,
        "separation": separation,
    }


def _apply_candidate(feature: torch.Tensor, fitted: dict[str, torch.Tensor]) -> torch.Tensor:
    return fitted["direction"] * (feature - fitted["mean"]) / fitted["std"]


def _aggregate_topk(
    residuals: torch.Tensor,
    separations: torch.Tensor,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Use train-only class-wise reliability to marginalize evidence sources."""

    if residuals.ndim != 3 or separations.ndim != 2:
        raise ValueError("residuals must be [S,N,C] and separations [S,C]")
    k = min(max(1, int(top_k)), residuals.shape[0])
    values, indices = torch.topk(separations, k=k, dim=0)
    weights = values / values.sum(dim=0, keepdim=True).clamp_min(1e-6)
    sample_indices = indices[:, None, :].expand(-1, residuals.shape[1], -1)
    selected = torch.gather(residuals, 0, sample_indices)
    aggregate = (weights[:, None, :] * selected).sum(dim=0)
    return aggregate, indices, weights


def _tail_ap_grid(
    labels: torch.Tensor,
    scores: torch.Tensor,
) -> torch.Tensor:
    if scores.ndim == 2:
        scores = scores.unsqueeze(0)
    labels = labels.bool().to(scores.device)
    expanded = labels.unsqueeze(0).expand(scores.shape[0], -1, -1)
    order = torch.argsort(-scores, dim=1)
    sorted_true = torch.gather(expanded, 1, order).float()
    true_positives = sorted_true.cumsum(dim=1)
    ranks = torch.arange(
        1,
        scores.shape[1] + 1,
        device=scores.device,
        dtype=torch.float32,
    ).view(1, -1, 1)
    precision = true_positives / ranks
    positives = labels.float().sum(dim=0).clamp_min(1.0)
    return ((precision * sorted_true).sum(dim=1) / positives[None, :]).mean(dim=1)


def run(config: str | Path | dict[str, Any]) -> dict[str, Any]:
    cfg = load_config(config)
    section = get_section(cfg, "statistical_diffusion_posterior")
    if not section:
        raise ValueError("statistical_diffusion_posterior section is required")
    set_seed(int(cfg.get("seed", 42)))
    dirs = stage_dirs(cfg["output_dir"])

    visual_run = section["visual_run"]
    visual = {split: _load_visual(visual_run, split) for split in ("train", "val")}
    class_split = visual["train"].get("class_split") or visual["val"].get("class_split")
    if not class_split or not class_split.get("tail"):
        raise ValueError("a train-defined tail class split is required")
    tail_classes = [int(value) for value in class_split["tail"]]
    train_labels = torch.as_tensor(visual["train"]["labels"]).float()[:, tail_classes]
    val_labels = torch.as_tensor(visual["val"]["labels"]).float()[:, tail_classes]

    candidate_names: list[str] = []
    train_residuals: list[torch.Tensor] = []
    val_residuals: list[torch.Tensor] = []
    separations: list[torch.Tensor] = []
    directions: list[torch.Tensor] = []
    for source in section.get("sources", []):
        name = str(source["name"])
        train_payload = _load_evidence(source["train_run"], "train")
        val_payload = _load_evidence(source.get("val_run", source["train_run"]), "val")
        _assert_alignment(visual["train"], train_payload, f"{name}/train")
        _assert_alignment(visual["val"], val_payload, f"{name}/val")
        train_features = _mean_evidence_features(train_payload, tail_classes)
        val_features = _mean_evidence_features(val_payload, tail_classes)
        for feature_name in sorted(set(train_features) & set(val_features)):
            fitted = _fit_candidate(train_features[feature_name], train_labels)
            candidate_names.append(f"{name}:{feature_name}")
            train_residuals.append(_apply_candidate(train_features[feature_name], fitted))
            val_residuals.append(_apply_candidate(val_features[feature_name], fitted))
            separations.append(fitted["separation"])
            directions.append(fitted["direction"])

    if not candidate_names:
        raise RuntimeError("no aligned diffusion evidence candidates were found")
    train_stack = torch.stack(train_residuals)
    val_stack = torch.stack(val_residuals)
    separation_stack = torch.stack(separations)
    top_k = int(section.get("top_k", 3))
    _, selected_indices, selected_weights = _aggregate_topk(
        train_stack,
        separation_stack,
        top_k,
    )
    val_residual, _, _ = _aggregate_topk(val_stack, separation_stack, top_k)
    val_residual = torch.tanh(val_residual)

    base_val = torch.as_tensor(visual["val"]["baseline_logits"]).float()
    boundary_source = "weak_visual"
    val_boundary_path = section.get("val_boundary_path")
    if val_boundary_path:
        boundary_payload = torch_load(Path(val_boundary_path), map_location="cpu")
        boundary_key = str(section.get("val_boundary_key", "fused_logits"))
        if boundary_key not in boundary_payload:
            raise KeyError(f"validation boundary misses {boundary_key}: {val_boundary_path}")
        boundary = torch.as_tensor(boundary_payload[boundary_key]).float()
        if boundary.shape != base_val.shape:
            raise ValueError("validation boundary shape differs from weak visual logits")
        boundary_ids = [str(value) for value in boundary_payload.get("image_ids", [])]
        visual_ids = [str(value) for value in visual["val"].get("image_ids", [])]
        if boundary_ids and visual_ids and boundary_ids != visual_ids:
            raise ValueError("validation boundary image ids differ from visual payload")
        if boundary_payload.get("labels") is not None and not torch.equal(
            torch.as_tensor(boundary_payload["labels"]).bool(),
            torch.as_tensor(visual["val"]["labels"]).bool(),
        ):
            raise ValueError("validation boundary labels differ from visual payload")
        base_val = boundary
        boundary_source = str(section.get("boundary_source_name", val_boundary_path))
    base_tail = base_val[:, tail_classes]
    gate = torch.sigmoid(-base_tail)
    gate_source = "sigmoid_negative_boundary"
    val_gate_path = section.get("val_gate_path")
    if val_gate_path:
        gate_payload = torch_load(Path(val_gate_path), map_location="cpu")
        gate_key = str(section.get("val_gate_key", "gate"))
        if gate_key not in gate_payload:
            raise KeyError(f"validation gate misses {gate_key}: {val_gate_path}")
        candidate_gate = torch.as_tensor(gate_payload[gate_key]).float()
        if candidate_gate.shape == base_val.shape:
            candidate_gate = candidate_gate[:, tail_classes]
        if candidate_gate.shape != base_tail.shape:
            raise ValueError("validation gate shape differs from the tail boundary")
        gate = candidate_gate.clamp(0.0, 1.0)
        gate_source = str(section.get("gate_source_name", val_gate_path))
    alpha_values = torch.as_tensor(
        section.get("alpha_grid", [value / 20.0 for value in range(0, 121)]),
        dtype=torch.float32,
    )
    score_grid = base_tail.unsqueeze(0) + alpha_values[:, None, None] * (
        gate * val_residual
    ).unsqueeze(0)
    ap_grid = _tail_ap_grid(val_labels, score_grid)
    best_index = int(ap_grid.argmax())
    selected_alpha = float(alpha_values[best_index])
    fused = base_val.clone()
    fused[:, tail_classes] = score_grid[best_index]
    residual_only = torch.zeros_like(base_val)
    residual_only[:, tail_classes] = val_residual

    baseline_metrics = evaluate_multilabel(
        base_val,
        visual["val"]["labels"],
        class_split=class_split,
    )
    fused_metrics = evaluate_multilabel(
        fused,
        visual["val"]["labels"],
        class_split=class_split,
    )
    residual_metrics = evaluate_multilabel(
        residual_only,
        visual["val"]["labels"],
        class_split=class_split,
    )
    selected_by_class = {}
    class_names = list(visual["train"].get("class_names", []))
    for position, class_index in enumerate(tail_classes):
        label = class_names[class_index] if len(class_names) > class_index else str(class_index)
        selected_by_class[label] = [
            {
                "source_feature": candidate_names[int(selected_indices[rank, position])],
                "weight": float(selected_weights[rank, position]),
                "train_separation": float(
                    separation_stack[int(selected_indices[rank, position]), position]
                ),
                "direction": float(
                    directions[int(selected_indices[rank, position])][position]
                ),
            }
            for rank in range(selected_indices.shape[0])
        ]

    summary = {
        "method": str(section.get("method_name", "HARMONY-TrainStat-SourcePosterior")),
        "split": "val",
        "candidate_count": len(candidate_names),
        "source_count": len(section.get("sources", [])),
        "top_k": top_k,
        "selected_global_alpha": selected_alpha,
        "baseline": baseline_metrics,
        "diffusion_only": residual_metrics,
        "fused": fused_metrics,
        "tail_gain_over_baseline": fused_metrics["tail_AP"] - baseline_metrics["tail_AP"],
        "selected_by_class": selected_by_class,
        "protocol": {
            "splits_read": ["train", "val"],
            "test_read": False,
            "source_selection": "per-class train positive-negative standardized separation",
            "fusion_selection": "one aggregate validation alpha",
            "manual_class_selection": False,
            "class_specific_validation_parameters": False,
            "uses_strong_base": False,
            "boundary_source": boundary_source,
            "gate_source": gate_source,
        },
    }
    torch_save(
        {
            "fused_logits": fused,
            "diffusion_logits": residual_only,
            "baseline_logits": base_val,
            "labels": torch.as_tensor(visual["val"]["labels"]).bool(),
            "image_ids": visual["val"].get("image_ids", []),
            "tail_classes": tail_classes,
            "selected_global_alpha": selected_alpha,
        },
        dirs["features"] / "statistical_diffusion_posterior_val.pt",
    )
    save_json(summary, dirs["logs"] / "statistical_diffusion_posterior_val_summary.json")
    print(
        {
            "val_mAP": fused_metrics["mAP"],
            "val_tail_AP": fused_metrics["tail_AP"],
            "diffusion_tail_AP": residual_metrics["tail_AP"],
            "baseline_tail_AP": baseline_metrics["tail_AP"],
            "selected_global_alpha": selected_alpha,
        },
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
