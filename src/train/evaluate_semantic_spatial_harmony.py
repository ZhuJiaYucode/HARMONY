from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from src.models.semantic_spatial_harmony import SpatialSemanticHarmonyPosterior
from src.train.train_semantic_harmony import _class_text_features, _metrics
from src.train.train_semantic_spatial_harmony import _aligned_payload, _predict
from src.utils.config import get_section, load_config
from src.utils.io import save_json, stage_dirs, torch_load, torch_save


def _require_locked_validation_gate(config: dict[str, Any]) -> dict[str, Any]:
    section = get_section(config, "semantic_spatial_evaluation")
    summary_path = Path(section["validation_summary"])
    if not summary_path.exists():
        raise FileNotFoundError(f"validation summary is missing: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    gate = summary.get("test_gate") or {}
    if not bool(gate.get("eligible", False)):
        raise RuntimeError(
            "locked validation gate failed; refusing test evaluation: "
            f"fused={summary.get('fused', {}).get('tail_AP')} "
            f"diffusion={summary.get('diffusion_only', {}).get('tail_AP')} "
            f"requirements={gate}"
        )
    return summary


def _require_locked_stability_gate(config: dict[str, Any]) -> list[dict[str, Any]]:
    section = get_section(config, "semantic_spatial_evaluation")
    requirements = section.get("stability_summaries", [])
    if not requirements:
        return []
    verified = []
    for requirement in requirements:
        path = Path(str(requirement["path"]))
        if not path.exists():
            raise FileNotFoundError(f"stability summary is missing: {path}")
        summary = json.loads(path.read_text(encoding="utf-8"))
        minimum = int(requirement.get("min_seeds", 3))
        if int(summary.get("num_seeds", 0)) < minimum:
            raise RuntimeError(
                f"stability gate requires at least {minimum} seeds: {path}"
            )
        metric_limits = {
            "tail_AP": float(requirement.get("max_tail_ap_sample_std", 0.005)),
            "diffusion_tail_AP": float(
                requirement.get("max_diffusion_tail_ap_sample_std", 0.005)
            ),
        }
        observed = {}
        for metric, maximum in metric_limits.items():
            value = float(summary["metrics"][metric]["sample_std"])
            observed[metric] = value
            if value > maximum:
                raise RuntimeError(
                    f"stability gate failed for {metric}: {value} > {maximum} ({path})"
                )
        verified.append(
            {
                "path": str(path),
                "num_seeds": int(summary["num_seeds"]),
                "sample_std": observed,
                "limits": metric_limits,
            }
        )
    return verified


def run(config: str | Path | dict[str, Any]) -> dict[str, Any]:
    cfg = load_config(config)
    section = get_section(cfg, "semantic_spatial_evaluation")
    if not section:
        raise ValueError("semantic_spatial_evaluation section is required")
    validation_summary = _require_locked_validation_gate(cfg)
    stability_gate = _require_locked_stability_gate(cfg)
    device = torch.device(str(cfg.get("device", "cuda")) if torch.cuda.is_available() else "cpu")
    dirs = stage_dirs(cfg["output_dir"])

    test = _aligned_payload(cfg, "test")
    checkpoint_path = Path(section["checkpoint"])
    checkpoint = torch_load(checkpoint_path, map_location=device)
    expected_checkpoint = str(validation_summary.get("checkpoint", ""))
    if expected_checkpoint and Path(expected_checkpoint) != checkpoint_path:
        raise RuntimeError(
            f"test checkpoint differs from validation-selected checkpoint: "
            f"{checkpoint_path} != {expected_checkpoint}"
        )
    if checkpoint.get("class_names") != test["class_names"]:
        raise ValueError("checkpoint and test class names differ")

    class_text = _class_text_features(
        cfg,
        test["class_names"],
        device,
        dirs["root"],
    )
    model = SpatialSemanticHarmonyPosterior(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    batch_size = int(section.get("batch_size", 64))
    outputs = _predict(model, test, class_text, batch_size, device)
    class_split = test["class_split"]
    fused_metrics = _metrics(outputs["fused_logits"], test["labels"], class_split)
    diffusion_metrics = _metrics(outputs["diffusion_logits"], test["labels"], class_split)
    baseline_metrics = _metrics(test["visual_logits"], test["labels"], class_split)

    torch_save(
        {
            "fused_logits": outputs["fused_logits"].float(),
            "diffusion_logits": outputs["diffusion_logits"].float(),
            "baseline_logits": test["visual_logits"].float(),
            "labels": test["labels"].bool(),
            "image_ids": test["image_ids"],
            "class_names": test["class_names"],
            "class_split": class_split,
            "scored_class_indices": test["scored_class_indices"],
            "gate": outputs["gate"].float(),
            "reliability": outputs["reliability"].float(),
            "time_weights": outputs["time_weights"].float(),
            "timestep_logits": outputs["timestep_logits"].float(),
            "level_weights": outputs["level_weights"].float(),
            "checkpoint": str(checkpoint_path),
            "protocol": "single locked test evaluation; no test-time parameter selection",
        },
        dirs["features"] / "semantic_spatial_test_outputs.pt",
    )
    summary = {
        "method": str(validation_summary.get("method", "HARMONY-Semantic-Spatial-C3")),
        "split": "test",
        "checkpoint": str(checkpoint_path),
        "validation_gate": validation_summary["test_gate"],
        "stability_gate": stability_gate,
        "fused": fused_metrics,
        "diffusion_only": diffusion_metrics,
        "baseline": baseline_metrics,
        "tail_gain_over_baseline": fused_metrics["tail_AP"] - baseline_metrics["tail_AP"],
        "uses_test_labels_for_selection": False,
        "test_parameter_search": False,
        "test_evaluations_for_locked_checkpoint": 1,
    }
    save_json(summary, dirs["logs"] / "semantic_spatial_test_summary.json")
    print(
        json.dumps(
            {
                "test_mAP": fused_metrics["mAP"],
                "test_tail_AP": fused_metrics["tail_AP"],
                "diffusion_tail_AP": diffusion_metrics["tail_AP"],
                "baseline_tail_AP": baseline_metrics["tail_AP"],
            }
        ),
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
