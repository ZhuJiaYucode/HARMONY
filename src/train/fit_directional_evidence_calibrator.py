from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from src.models.directional_evidence_calibrator import DirectionalEvidenceCalibrator
from src.models.harmony import build_sparse_candidate_mask
from src.models.semantic_spatial_harmony import SpatialSemanticHarmonyPosterior
from src.train.train_semantic_spatial_harmony import _aligned_payload, _metrics, _predict
from src.utils.config import get_section, load_config
from src.utils.io import save_json, stage_dirs, torch_load, torch_save
from src.utils.seed import set_seed


def _balanced_multilabel_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    labels = labels.float()
    positive_mask = labels > 0
    negative_mask = labels == 0
    positive_count = positive_mask.sum(dim=0)
    negative_count = negative_mask.sum(dim=0)
    positive_loss = (
        F.softplus(-logits) * positive_mask.to(dtype=logits.dtype)
    ).sum(dim=0) / positive_count.clamp_min(1)
    negative_loss = (
        F.softplus(logits) * negative_mask.to(dtype=logits.dtype)
    ).sum(dim=0) / negative_count.clamp_min(1)
    terms = []
    if torch.any(positive_count > 0):
        terms.append(positive_loss[positive_count > 0])
    if torch.any(negative_count > 0):
        terms.append(negative_loss[negative_count > 0])
    if not terms:
        raise ValueError("calibrator received no observed labels")
    return torch.cat(terms).mean()


def _new_calibrator(section: dict[str, Any], device: torch.device) -> DirectionalEvidenceCalibrator:
    return DirectionalEvidenceCalibrator(
        alpha=float(section.get("alpha_init", 1.0)),
        beta=float(section.get("beta_init", 1.0)),
        tau=float(section.get("tau_init", 0.0)),
        temperature=float(section.get("temperature_init", 1.0)),
    ).to(device)


def _fit_calibrator(
    visual: torch.Tensor,
    diffusion: torch.Tensor,
    reliability: torch.Tensor,
    labels: torch.Tensor,
    section: dict[str, Any],
    device: torch.device,
) -> DirectionalEvidenceCalibrator:
    model = _new_calibrator(section, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(section.get("calibration_lr", section.get("lr", 0.03))),
        weight_decay=float(section.get("weight_decay", 0.0)),
    )
    visual = visual.to(device)
    diffusion = diffusion.to(device)
    reliability = reliability.to(device)
    labels = labels.to(device)
    steps = int(section.get("steps", 800))
    correction_l2 = float(section.get("correction_l2", 1.0e-4))
    for step in range(steps):
        output = model(visual, diffusion, reliability)
        loss = _balanced_multilabel_loss(output["logits"], labels)
        if correction_l2 > 0.0:
            loss = loss + correction_l2 * output["correction"].square().mean()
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
def _apply(
    model: DirectionalEvidenceCalibrator,
    visual: torch.Tensor,
    diffusion: torch.Tensor,
    reliability: torch.Tensor,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    model.eval()
    return {
        key: value.detach().cpu()
        for key, value in model(
            visual.to(device), diffusion.to(device), reliability.to(device)
        ).items()
    }


def _cross_fit(
    visual: torch.Tensor,
    diffusion: torch.Tensor,
    reliability: torch.Tensor,
    labels: torch.Tensor,
    section: dict[str, Any],
    class_split: dict[str, list[int]],
    device: torch.device,
) -> dict[str, Any]:
    folds = int(section.get("folds", 5))
    if folds < 2:
        raise ValueError("directional calibrator requires at least two train folds")
    samples = int(labels.shape[0])
    if folds > samples:
        raise ValueError("directional calibrator folds exceed train samples")
    generator = torch.Generator().manual_seed(int(section.get("fold_seed", 3407)))
    permutation = torch.randperm(samples, generator=generator)
    fold_ids = torch.empty(samples, dtype=torch.long)
    fold_ids[permutation] = torch.arange(samples) % folds
    oof_logits = torch.empty_like(visual.float())
    records = []
    for fold in range(folds):
        held_out = fold_ids == fold
        fitting = ~held_out
        calibrator = _fit_calibrator(
            visual[fitting],
            diffusion[fitting],
            reliability[fitting],
            labels[fitting],
            section,
            device,
        )
        prediction = _apply(
            calibrator,
            visual[held_out],
            diffusion[held_out],
            reliability[held_out],
            device,
        )
        oof_logits[held_out] = prediction["logits"]
        records.append(
            {
                "fold": fold,
                "fit_samples": int(fitting.sum()),
                "held_out_samples": int(held_out.sum()),
                "parameters": calibrator.parameter_values(),
            }
        )
    return {
        "folds": records,
        "metrics": _metrics(oof_logits, labels, class_split),
        "logits": oof_logits,
    }


def _load_posterior(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[SpatialSemanticHarmonyPosterior, dict[str, Any]]:
    checkpoint = torch_load(checkpoint_path, map_location=device)
    model = SpatialSemanticHarmonyPosterior(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, checkpoint


def _full_reliability(
    compact: torch.Tensor,
    payload: dict[str, Any],
) -> torch.Tensor:
    classes = int(payload["visual_logits"].shape[1])
    active = [int(value) for value in payload["scored_class_indices"]]
    if active != list(range(classes)):
        raise RuntimeError(
            "terminal all-class calibration requires equal-budget evidence for every class; "
            f"active={active} classes={classes}"
        )
    if compact.shape != payload["visual_logits"].shape:
        raise RuntimeError("all-class reliability tensor is not dense over the label space")
    return compact.float()


def run(config: str | Path | dict[str, Any]) -> dict[str, Any]:
    cfg = load_config(config)
    section = get_section(cfg, "directional_evidence_calibrator")
    if not section:
        raise ValueError("directional_evidence_calibrator config section is required")
    if any(key.lower().startswith("test") for key in section):
        raise ValueError("directional calibrator configuration must not contain test fields")
    set_seed(int(cfg.get("seed", 42)))
    device = torch.device(str(cfg.get("device", "cuda")) if torch.cuda.is_available() else "cpu")
    dirs = stage_dirs(cfg["output_dir"])

    train = _aligned_payload(cfg, "train")
    val = _aligned_payload(cfg, "val")
    if train["class_names"] != val["class_names"]:
        raise ValueError("train and validation class names differ")
    class_split = train.get("class_split")
    if not class_split:
        raise ValueError("a train-defined class split is required")

    checkpoint_path = Path(str(section["source_checkpoint"]))
    text_path = Path(str(section["source_text_features"]))
    posterior, checkpoint = _load_posterior(checkpoint_path, device)
    text_payload = torch_load(text_path, map_location="cpu")
    if text_payload.get("class_names") != train["class_names"]:
        raise ValueError("source text features do not match the active dataset classes")
    class_text = text_payload["features"].float()
    use_confounder_set = bool(checkpoint["model_config"].get("use_confounder_set", False))
    candidate_mask = None
    if bool(checkpoint["model_config"].get("pairwise_enabled", False)):
        candidate_mask = build_sparse_candidate_mask(
            train["model_labels"],
            top_k=int(section.get("pairwise_top_k", 3)),
            min_cooccurrence=int(section.get("pairwise_min_cooccurrence", 2)),
        ).to(device)

    batch_size = int(section.get("posterior_batch_size", 256))
    print("[directional] posterior inference: train", flush=True)
    train_outputs = _predict(
        posterior,
        train,
        class_text,
        batch_size,
        device,
        candidate_mask=candidate_mask,
        use_confounder_set=use_confounder_set,
    )
    print("[directional] posterior inference: val", flush=True)
    val_outputs = _predict(
        posterior,
        val,
        class_text,
        batch_size,
        device,
        candidate_mask=candidate_mask,
        use_confounder_set=use_confounder_set,
    )
    train_reliability = _full_reliability(train_outputs["reliability"], train)
    val_reliability = _full_reliability(val_outputs["reliability"], val)

    print("[directional] train-only cross-fitting", flush=True)
    cross_fit = _cross_fit(
        train["visual_logits"].float(),
        train_outputs["diffusion_logits"].float(),
        train_reliability,
        train["labels"].float(),
        section,
        class_split,
        device,
    )
    print("[directional] final train-only fit", flush=True)
    calibrator = _fit_calibrator(
        train["visual_logits"].float(),
        train_outputs["diffusion_logits"].float(),
        train_reliability,
        train["labels"].float(),
        section,
        device,
    )
    val_calibrated = _apply(
        calibrator,
        val["visual_logits"].float(),
        val_outputs["diffusion_logits"].float(),
        val_reliability,
        device,
    )

    baseline_metrics = _metrics(val["visual_logits"], val["labels"], class_split)
    source_fused_metrics = _metrics(
        val_outputs["fused_logits"], val["labels"], class_split
    )
    diffusion_metrics = _metrics(
        val_outputs["diffusion_logits"], val["labels"], class_split
    )
    directional_metrics = _metrics(
        val_calibrated["logits"], val["labels"], class_split
    )
    parameters = calibrator.parameter_values()
    torch_save(
        {
            "model": calibrator.state_dict(),
            "parameters": parameters,
            "formula": "z_final=z_visual+alpha*q*g*tanh(r/beta); g=sigmoid((tau-z_visual*tanh(r/beta))/T)",
            "source_checkpoint": str(checkpoint_path),
            "uses_test": False,
            "class_specific_parameters": False,
        },
        dirs["checkpoints"] / "directional_evidence_calibrator.pt",
    )
    torch_save(
        {
            "logits": val_calibrated["logits"],
            "correction": val_calibrated["correction"],
            "applicability": val_calibrated["applicability"],
            "bounded_evidence": val_calibrated["bounded_evidence"],
            "baseline_logits": val["visual_logits"].float(),
            "diffusion_logits": val_outputs["diffusion_logits"].float(),
            "reliability": val_reliability,
            "labels": val["labels"].bool(),
            "image_ids": val["image_ids"],
            "class_names": val["class_names"],
            "class_split": class_split,
        },
        dirs["features"] / "directional_val_outputs.pt",
    )
    summary = {
        "method": "HARMONY-Directional-AllClass-Terminal",
        "split": "val",
        "parameters": parameters,
        "parameter_count": 4,
        "query_routing": {
            "eligible_classes": "all",
            "budget": "equal K=3 evidence already cached for every class",
            "pre_diffusion_selection": "none in this full-budget reference run",
        },
        "fusion_routing": "sample-class directional conflict with matched-chain reliability",
        "formula": "z_final=z_visual+alpha*q*g*tanh(r/beta); g=sigmoid((tau-z_visual*tanh(r/beta))/T)",
        "cross_fit": {
            "scope": "calibrator_only_on_frozen_full_train_posterior_outputs",
            "end_to_end_posterior_out_of_fold": False,
            "fold_count": int(section.get("folds", 5)),
            "fold_seed": int(section.get("fold_seed", 3407)),
            "metrics": cross_fit["metrics"],
            "folds": cross_fit["folds"],
        },
        "validation": {
            "baseline": baseline_metrics,
            "source_posterior_fused": source_fused_metrics,
            "diffusion_only": diffusion_metrics,
            "directional_fused": directional_metrics,
        },
        "protocol": {
            "calibrator_fit_split": "train_only",
            "source_posterior_scope": "frozen model previously trained on the full train split",
            "validation_role": "single diagnostic evaluation after fitting",
            "uses_test": False,
            "uses_test_for_selection": False,
            "test_parameter_search": False,
            "manual_class_selection": False,
            "class_specific_parameters": False,
            "all_classes_eligible": True,
            "model_structure_frozen": True,
        },
    }
    save_json(summary, dirs["logs"] / "directional_evidence_calibrator_val_summary.json")
    print(
        json.dumps(
            {
                "val_mAP": directional_metrics["mAP"],
                "val_head_AP": directional_metrics.get("head_AP"),
                "val_medium_AP": directional_metrics.get("medium_AP"),
                "val_tail_AP": directional_metrics.get("tail_AP"),
                "diffusion_only_tail_AP": diffusion_metrics.get("tail_AP"),
                "baseline_tail_AP": baseline_metrics.get("tail_AP"),
                "parameters": parameters,
            }
        ),
        flush=True,
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit the train-only all-class HARMONY directional calibrator."
    )
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
