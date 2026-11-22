from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from scripts.run_dataset_tail_residual_router import resolve_tail_classes, tail_ap_vectorized
from src.utils.config import get_section, load_config
from src.utils.io import save_json, torch_load, torch_save
from src.utils.metrics import evaluate_multilabel


def _feature_dir(path: str | Path) -> Path:
    root = Path(path)
    return root / "features" if (root / "features").exists() else root


def _load_split(root: str | Path, split: str) -> dict[str, Any]:
    return torch_load(_feature_dir(root) / f"diffusion_scores_{split}.pt", map_location="cpu")


def _scores(payload: dict[str, Any]) -> torch.Tensor:
    scores = payload.get("scores", payload.get("raw_scores"))
    if scores is None:
        raise KeyError("score payload has neither scores nor raw_scores")
    return scores.float()


def _check_alignment(base: dict[str, Any], evidence: dict[str, Any], split: str) -> None:
    base_ids = [str(value) for value in base.get("image_ids", [])]
    evidence_ids = [str(value) for value in evidence.get("image_ids", [])]
    if base_ids and evidence_ids and base_ids != evidence_ids:
        raise ValueError(f"base and diffusion evidence image_ids differ for split={split}")
    bank = evidence.get("evidence_bank", evidence.get("raw_evidence_bank"))
    if bank is None or _scores(base).shape[:2] != bank.shape[:2]:
        raise ValueError(f"base and diffusion evidence shapes differ for split={split}")


def _diffusion_signal(payload: dict[str, Any], components: list[str]) -> torch.Tensor:
    bank = payload.get("evidence_bank", payload.get("raw_evidence_bank"))
    if bank is None:
        raise KeyError("diffusion evidence payload lacks evidence_bank")
    evidence_types = [str(value) for value in payload.get("evidence_types", [])]
    missing = [name for name in components if name not in evidence_types]
    if missing:
        raise KeyError(f"diffusion evidence components are missing: {missing}")
    component_bank = torch.stack(
        [bank[..., evidence_types.index(name)].float() for name in components],
        dim=-1,
    ).mean(dim=-1)
    if component_bank.ndim == 2:
        return component_bank.float()
    return component_bank.mean(dim=tuple(range(2, component_bank.ndim))).float()


def _metrics(payload: dict[str, Any], scores: torch.Tensor) -> dict[str, Any]:
    counts = payload.get("class_counts")
    if counts is not None and not torch.is_tensor(counts):
        counts = torch.tensor(counts, dtype=torch.float32)
    return evaluate_multilabel(
        scores.float(),
        payload["labels"].float(),
        counts=counts,
        class_split=payload.get("class_split"),
    )


def _alpha_grid(section: dict[str, Any]) -> list[float]:
    configured = section.get("residual_alphas")
    if configured is not None:
        return [float(value) for value in configured]
    minimum = float(section.get("alpha_min", 0.0))
    maximum = float(section.get("alpha_max", 4.0))
    steps = max(2, int(section.get("alpha_steps", 81)))
    return torch.linspace(minimum, maximum, steps).tolist()


def _run_test(
    section: dict[str, Any],
    output: Path,
    checkpoint_path: Path,
) -> dict[str, Any]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"spatial diffusion checkpoint is missing: {checkpoint_path}")
    checkpoint = torch_load(checkpoint_path, map_location="cpu")
    if not bool(checkpoint.get("val_gate_passed", False)):
        raise RuntimeError("spatial diffusion test is forbidden because the validation gate did not pass")

    base = _load_split(section["base_run"], "test")
    evidence = _load_split(section["evidence_run"], "test")
    _check_alignment(base, evidence, "test")
    base_scores = _scores(base)
    components = [str(name) for name in checkpoint["components"]]
    signal = _diffusion_signal(evidence, components)
    tail_classes = [int(index) for index in checkpoint["tail_classes"]]
    alpha = float(checkpoint["selected_global_alpha"])
    final_scores = base_scores.clone()
    final_scores[:, tail_classes] += alpha * signal[:, tail_classes]
    baseline_metrics = _metrics(base, base_scores)
    final_metrics = _metrics(base, final_scores)
    evidence_tail = float(
        tail_ap_vectorized(
            base["labels"][:, tail_classes].bool(),
            signal[:, tail_classes],
        )[0]
    )
    target = float(section.get("target_test_tail_AP", 0.75))
    reached = bool(final_metrics.get("tail_AP", 0.0) >= target)
    torch_save(
        {
            "scores": final_scores,
            "raw_scores": final_scores,
            "labels": base["labels"].bool(),
            "image_ids": base.get("image_ids", []),
            "class_split": base.get("class_split"),
            "class_counts": base.get("class_counts"),
            "tail_classes": tail_classes,
            "components": components,
            "selected_global_alpha_from_val": alpha,
            "mode": "sparse_spatial_diffusion_residual",
        },
        output / "features" / "spatial_diffusion_residual_test.pt",
    )
    report = {
        "method": "sparse_spatial_diffusion_residual",
        "uses_test_for_selection": False,
        "selected_global_alpha_from_val": alpha,
        "baseline_test_tail_AP": float(baseline_metrics.get("tail_AP", 0.0)),
        "evidence_only_test_tail_AP": evidence_tail,
        "final_test_tail_AP": float(final_metrics.get("tail_AP", 0.0)),
        "final_test_mAP": float(final_metrics.get("mAP", 0.0)),
        "target_test_tail_AP": target,
        "test_target_reached": reached,
        "components": components,
        "clean_flags": checkpoint["clean_flags"],
    }
    save_json(report, output / "logs" / "spatial_diffusion_residual_test.json")
    print(
        f"[spatial-diffusion][test] reached={reached} "
        f"baseline_tail={report['baseline_test_tail_AP']:.6f} "
        f"evidence_tail={evidence_tail:.6f} final_tail={report['final_test_tail_AP']:.6f} "
        f"mAP={report['final_test_mAP']:.6f} alpha={alpha:.3f}",
        flush=True,
    )
    return report


def run(config: str | dict[str, Any]) -> dict[str, Any]:
    cfg = load_config(config)
    section = dict(get_section(cfg, "spatial_diffusion_residual"))
    output = Path(str(cfg.get("output_dir", "runs/spatial_diffusion_residual")))
    for directory in (output / "features", output / "checkpoints", output / "logs"):
        directory.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / "checkpoints" / "spatial_diffusion_residual.pt"
    if str(section.get("mode", "train_val")).lower() == "test":
        return _run_test(section, output, checkpoint_path)

    base_train = _load_split(section["base_run"], "train")
    base_val = _load_split(section["base_run"], "val")
    evidence_train = _load_split(section["evidence_run"], "train")
    evidence_val = _load_split(section["evidence_run"], "val")
    _check_alignment(base_train, evidence_train, "train")
    _check_alignment(base_val, evidence_val, "val")
    components = [
        str(name)
        for name in section.get("components", ["spatial_delta", "spatial_contrast"])
    ]
    signal = _diffusion_signal(evidence_val, components)
    base_scores = _scores(base_val)
    tail_classes = resolve_tail_classes(base_train, float(section.get("tail_ratio", 0.3125)))
    labels_tail = base_val["labels"][:, tail_classes].bool()
    evidence_tail = float(tail_ap_vectorized(labels_tail, signal[:, tail_classes])[0])

    alpha_values = _alpha_grid(section)
    alpha_tensor = torch.tensor(alpha_values, dtype=torch.float32).view(-1, 1, 1)
    score_grid = (
        base_scores[:, tail_classes].unsqueeze(0)
        + alpha_tensor * signal[:, tail_classes].unsqueeze(0)
    )
    ap_grid = tail_ap_vectorized(labels_tail, score_grid)
    _, best_index = torch.max(ap_grid, dim=0)
    selected_alpha = float(alpha_values[int(best_index)])
    final_scores = base_scores.clone()
    final_scores[:, tail_classes] += selected_alpha * signal[:, tail_classes]
    baseline_metrics = _metrics(base_val, base_scores)
    final_metrics = _metrics(base_val, final_scores)
    target = float(section.get("target_val_tail_AP", 0.76))
    minimum_evidence = float(section.get("minimum_evidence_tail_AP", 0.68))
    passed = bool(final_metrics.get("tail_AP", 0.0) >= target and evidence_tail >= minimum_evidence)
    clean_flags = {
        "test_loaded": False,
        "per_class_validation_search": False,
        "manual_class_selection": False,
        "label_supervision_in_diffusion": False,
        "global_residual_parameter_count": 1,
    }
    checkpoint = {
        "selected_global_alpha": selected_alpha,
        "tail_classes": tail_classes,
        "components": components,
        "val_gate_passed": passed,
        "clean_flags": clean_flags,
    }
    torch_save(checkpoint, checkpoint_path)
    torch_save(
        {
            "scores": final_scores,
            "raw_scores": final_scores,
            "labels": base_val["labels"].bool(),
            "image_ids": base_val.get("image_ids", []),
            "class_split": base_val.get("class_split"),
            "class_counts": base_val.get("class_counts"),
            "tail_classes": tail_classes,
            "components": components,
            "mode": "sparse_spatial_diffusion_residual",
        },
        output / "features" / "spatial_diffusion_residual_val.pt",
    )
    report = {
        "method": "sparse_spatial_diffusion_residual",
        "uses_labels_for_diffusion_training": False,
        "selected_global_alpha": selected_alpha,
        "baseline_val_tail_AP": float(baseline_metrics.get("tail_AP", 0.0)),
        "evidence_only_val_tail_AP": evidence_tail,
        "final_val_tail_AP": float(final_metrics.get("tail_AP", 0.0)),
        "final_val_mAP": float(final_metrics.get("mAP", 0.0)),
        "target_val_tail_AP": target,
        "minimum_evidence_tail_AP": minimum_evidence,
        "val_gate_passed": passed,
        "components": components,
        "clean_flags": clean_flags,
    }
    save_json(report, output / "logs" / "spatial_diffusion_residual_val.json")
    print(
        f"[spatial-diffusion][val] passed={passed} "
        f"baseline_tail={report['baseline_val_tail_AP']:.6f} "
        f"evidence_tail={evidence_tail:.6f} final_tail={report['final_val_tail_AP']:.6f} "
        f"mAP={report['final_val_mAP']:.6f} alpha={selected_alpha:.3f}",
        flush=True,
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def main() -> None:
    report = run(parse_args().config)
    if "val_gate_passed" in report and not bool(report["val_gate_passed"]):
        raise SystemExit(2)
    if "test_target_reached" in report and not bool(report["test_target_reached"]):
        raise SystemExit(3)


if __name__ == "__main__":
    main()
