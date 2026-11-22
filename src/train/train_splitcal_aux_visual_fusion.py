from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from src.datasets.positive_label_budget import deterministic_partition_indices
from src.models.shared_visual_fusion import SharedVisualFusion
from src.train.fit_directional_evidence_calibrator import _balanced_multilabel_loss
from src.train.train_semantic_spatial_harmony import _metrics
from src.utils.config import get_section, load_config
from src.utils.io import save_json, stage_dirs, torch_load, torch_save
from src.utils.seed import set_seed


def _load_cached_logits(run: str | Path, split: str) -> dict[str, Any]:
    payload = torch_load(
        Path(run) / "features" / f"features_{split}.pt", map_location="cpu"
    )
    return {
        "logits": payload["baseline_logits"].float(),
        "labels": payload["labels"].float(),
        "image_ids": [str(value) for value in payload["image_ids"]],
        "class_split": payload.get("class_split"),
        "budget_manifest": payload.get("positive_label_budget_manifest"),
    }


def _validate_alignment(
    anchor: dict[str, Any], auxiliary: dict[str, Any], *, split: str
) -> None:
    if anchor["image_ids"] != auxiliary["image_ids"]:
        raise ValueError(f"anchor and auxiliary image ids differ for split={split}")
    if not torch.equal(anchor["labels"], auxiliary["labels"]):
        raise ValueError(f"anchor and auxiliary visible labels differ for split={split}")
    if anchor["logits"].shape != auxiliary["logits"].shape:
        raise ValueError(f"anchor and auxiliary logit shapes differ for split={split}")
    if anchor["class_split"] != auxiliary["class_split"]:
        raise ValueError(f"anchor and auxiliary class splits differ for split={split}")


def _fit_fusion(
    anchor: torch.Tensor,
    auxiliary: torch.Tensor,
    labels: torch.Tensor,
    section: dict[str, Any],
    device: torch.device,
) -> SharedVisualFusion:
    model = SharedVisualFusion(
        anchor_weight=float(section.get("anchor_weight_init", 0.5)),
        auxiliary_weight=float(section.get("auxiliary_weight_init", 0.5)),
        bias=float(section.get("bias_init", 0.0)),
        temperature=float(section.get("temperature_init", 1.0)),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(section.get("lr", 0.03)),
        weight_decay=float(section.get("weight_decay", 0.0)),
    )
    anchor = anchor.to(device)
    auxiliary = auxiliary.to(device)
    labels = labels.to(device)
    steps = int(section.get("steps", 800))
    for step in range(steps):
        logits = model(anchor, auxiliary)
        loss = _balanced_multilabel_loss(logits, labels)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step in {0, steps - 1} or (step + 1) % 200 == 0:
            print(
                json.dumps(
                    {
                        "fit_step": step + 1,
                        "loss": float(loss.detach().cpu()),
                        "parameters": model.parameter_values(),
                    }
                ),
                flush=True,
            )
    return model


@torch.no_grad()
def _predict(
    model: SharedVisualFusion,
    anchor: torch.Tensor,
    auxiliary: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    model.eval()
    return model(anchor.to(device), auxiliary.to(device)).detach().cpu()


def run(config: str | Path | dict[str, Any]) -> dict[str, Any]:
    cfg = load_config(config)
    guardrails = get_section(cfg, "experiment_guardrails")
    if guardrails.get("uses_test") is not False:
        raise ValueError("ST-04 fusion requires uses_test=false")
    if guardrails.get("class_specific_parameters") is not False:
        raise ValueError("ST-04 fusion requires class_specific_parameters=false")
    section = get_section(cfg, "aux_visual_fusion")
    budget = get_section(cfg, "positive_label_budget")
    if not section or not bool(budget.get("enabled", False)):
        raise ValueError("aux_visual_fusion and positive_label_budget are required")

    set_seed(int(cfg.get("seed", 42)))
    device = torch.device(
        str(cfg.get("device", "cuda")) if torch.cuda.is_available() else "cpu"
    )
    dirs = stage_dirs(cfg["output_dir"])
    anchor_train = _load_cached_logits(section["anchor_run"], "train")
    anchor_val = _load_cached_logits(section["anchor_run"], "val")
    auxiliary_train = _load_cached_logits(section["auxiliary_run"], "train")
    auxiliary_val = _load_cached_logits(section["auxiliary_run"], "val")
    _validate_alignment(anchor_train, auxiliary_train, split="train")
    _validate_alignment(anchor_val, auxiliary_val, split="val")
    if torch.any(anchor_val["labels"] < 0):
        raise ValueError("validation labels must remain complete")

    _, calibration_np = deterministic_partition_indices(
        len(anchor_train["labels"]),
        fit_fraction=float(budget["fit_fraction"]),
        split_seed=int(budget["split_seed"]),
    )
    calibration = torch.as_tensor(calibration_np, dtype=torch.long)
    model = _fit_fusion(
        anchor_train["logits"].index_select(0, calibration),
        auxiliary_train["logits"].index_select(0, calibration),
        anchor_train["labels"].index_select(0, calibration),
        section,
        device,
    )
    calibrated = _predict(
        model, anchor_val["logits"], auxiliary_val["logits"], device
    )
    fixed_average = 0.5 * (anchor_val["logits"] + auxiliary_val["logits"])
    class_split = anchor_train["class_split"]
    metrics = {
        "anchor": _metrics(anchor_val["logits"], anchor_val["labels"], class_split),
        "auxiliary": _metrics(
            auxiliary_val["logits"], auxiliary_val["labels"], class_split
        ),
        "fixed_logit_average": _metrics(
            fixed_average, anchor_val["labels"], class_split
        ),
        "shared_calibrated_fusion": _metrics(
            calibrated, anchor_val["labels"], class_split
        ),
    }
    harmony_summary_path = Path(section["harmony_run"]) / "logs" / (
        "splitcal_directional_val_summary.json"
    )
    harmony_summary = json.loads(harmony_summary_path.read_text(encoding="utf-8"))
    metrics["harmony"] = harmony_summary["validation"]["directional_fused"]

    torch_save(
        {
            "model": model.state_dict(),
            "parameters": model.parameter_values(),
            "parameter_count": 4,
            "uses_test": False,
            "class_specific_parameters": False,
        },
        dirs["checkpoints"] / "shared_visual_fusion.pt",
    )
    torch_save(
        {
            "logits": calibrated,
            "fixed_average_logits": fixed_average,
            "anchor_logits": anchor_val["logits"],
            "auxiliary_logits": auxiliary_val["logits"],
            "labels": anchor_val["labels"],
            "image_ids": anchor_val["image_ids"],
            "class_split": class_split,
        },
        dirs["features"] / "aux_visual_fusion_val_outputs.pt",
    )
    summary = {
        "experiment": "ST-04 independent visual auxiliary control",
        "seed": int(cfg.get("seed", 42)),
        "visible_positive_fraction": float(budget["visible_positive_fraction"]),
        "parameters": model.parameter_values(),
        "parameter_count": 4,
        "metrics": metrics,
        "sources": {
            "anchor_run": str(section["anchor_run"]),
            "auxiliary_run": str(section["auxiliary_run"]),
            "harmony_run": str(section["harmony_run"]),
        },
        "protocol": {
            "auxiliary_architecture": "independent ResNet-50 label-wise classifier",
            "same_visible_labels": True,
            "same_fit_calibration_partition": True,
            "same_training_epochs": True,
            "same_pretraining_resource": True,
            "fusion_fit_split": "train calibration partition only",
            "validation_role": "single evaluation after fitting",
            "uses_test": False,
            "uses_test_for_selection": False,
            "class_specific_parameters": False,
            "model_structure_frozen": True,
        },
    }
    save_json(summary, dirs["logs"] / "aux_visual_fusion_val_summary.json")
    print(json.dumps(summary["metrics"]), flush=True)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the ST-04 Aux-R50 control.")
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def main() -> None:
    run(parse_args().config)


if __name__ == "__main__":
    main()
