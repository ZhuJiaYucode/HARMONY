from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from src.datasets.positive_label_budget import deterministic_partition_indices
from src.train.fit_directional_evidence_calibrator import _apply, _fit_calibrator
from src.train.train_crossfit_directional_harmony import (
    _cpu_state_dict,
    _dense_reliability,
    _subset_payload,
    _train_posterior,
)
from src.train.train_semantic_spatial_harmony import (
    _load_spatial_split,
    _metrics,
    _predict,
)
from src.utils.config import get_section, load_config
from src.utils.io import save_json, stage_dirs, torch_load, torch_save
from src.utils.metric_protocol import AP_PROTOCOL


def _load_budget_payload(
    config: dict[str, Any],
    split: str,
) -> dict[str, Any]:
    section = get_section(config, "splitcal_harmony")
    spatial_run = section[f"{split}_spatial_run"]
    visual_run = Path(str(section["visual_run"])) / "features"
    spatial = _load_spatial_split(spatial_run, split)
    visual = torch_load(visual_run / f"features_{split}.pt", map_location="cpu")
    visual_ids = [str(value) for value in visual.get("image_ids", [])]
    if spatial["image_ids"] != visual_ids:
        raise ValueError(f"spatial and budget visual image ids differ for split={split}")
    labels = visual["labels"].float()
    if not torch.equal(spatial["labels"].bool(), labels.bool()):
        raise ValueError(f"spatial and budget visual labels differ for split={split}")
    active = [int(value) for value in spatial["scored_class_indices"]]
    classes = int(labels.shape[1])
    if active != list(range(classes)):
        raise ValueError("split-calibration H2 requires all-class spatial evidence")
    tokens = spatial["tokens"].float()
    trajectory = tokens.mean(dim=(3, 4))
    visual_logits = visual["baseline_logits"].float()
    return {
        "trajectory": trajectory,
        "visual_logits": visual_logits,
        "labels": labels,
        "image_ids": visual_ids,
        "class_names": spatial["class_names"],
        "class_split": spatial["class_split"],
        "class_counts": spatial["class_counts"],
        "model_trajectory": trajectory,
        "model_visual_logits": visual_logits[:, active],
        "model_labels": labels[:, active],
        "model_visual_attention": None,
        "model_confounder_tokens": None,
        "spatial_tokens": tokens,
        "spatial_manifest": spatial["manifest"],
        "scored_class_indices": active,
    }


def _model_config(
    payload: dict[str, Any],
    class_text: torch.Tensor,
    section: dict[str, Any],
) -> dict[str, Any]:
    return {
        "scalar_dim": int(payload["model_trajectory"].shape[-1]),
        "spatial_dim": int(payload["spatial_tokens"].shape[-1]),
        "text_dim": int(class_text.shape[-1]),
        "num_levels": int(payload["spatial_tokens"].shape[3]),
        "hidden_dim": int(section.get("hidden_dim", 128)),
        "dropout": float(section.get("dropout", 0.1)),
        "underactivation_temperature": float(
            section.get("underactivation_temperature", 1.0)
        ),
        "max_residual": float(section.get("max_residual", 6.0)),
        "reliability_mode": str(section.get("reliability_mode", "learned")),
        "use_energy_prior": False,
        "use_visual_attention_prior": False,
        "use_diffusion_contrast_prior": False,
        "pairwise_enabled": False,
        "use_confounder_set": False,
        "source_router_enabled": False,
        "fusion_mode": "underactivation_residual",
        "spatial_state_enabled": True,
    }


_EVIDENCE_KEYS = (
    "model_trajectory",
    "spatial_tokens",
    "model_confounder_tokens",
)


def _derangement(size: int, generator: torch.Generator) -> torch.Tensor:
    if size < 2:
        return torch.arange(size)
    permutation = torch.randperm(size, generator=generator)
    fixed = torch.nonzero(permutation == torch.arange(size), as_tuple=False).flatten()
    if len(fixed) == 1:
        index = int(fixed.item())
        swap = (index + 1) % size
        permutation[index], permutation[swap] = permutation[swap], permutation[index]
    elif len(fixed) > 1:
        permutation[fixed] = permutation[fixed].roll(1)
    return permutation


def _class_permutation(
    value: torch.Tensor,
    generator: torch.Generator,
) -> torch.Tensor:
    samples, classes = value.shape[:2]
    permutations = torch.stack(
        [_derangement(classes, generator) for _ in range(samples)], dim=0
    )
    view = permutations.reshape(samples, classes, *([1] * (value.ndim - 2)))
    return value.gather(1, view.expand_as(value))


def _apply_splitcal_evidence_control(
    fit: dict[str, Any],
    calibration: dict[str, Any],
    validation: dict[str, Any],
    *,
    mode: str,
    seed: int,
) -> dict[str, Any]:
    """Apply ST-03 controls separately within fit, calibration, and validation."""

    mode = str(mode).lower()
    allowed = {
        "none",
        "class_permuted_evidence",
        "cross_image_evidence",
        "random_frozen_evidence",
        "zero_evidence",
        "visual_logit_evidence",
    }
    if mode not in allowed:
        raise ValueError(f"unsupported split-calibration evidence control: {mode}")
    payloads = (fit, calibration, validation)
    if mode == "none":
        return {
            "mode": mode,
            "seed": int(seed),
            "uses_labels": False,
            "preserves_posterior_capacity": True,
        }

    if mode == "class_permuted_evidence":
        for offset, payload in enumerate(payloads):
            generator = torch.Generator().manual_seed(int(seed) + 1009 * offset)
            for key in _EVIDENCE_KEYS:
                value = payload.get(key)
                if torch.is_tensor(value):
                    payload[key] = _class_permutation(value, generator)
        description = "independent per-image class derangements; image evidence remains in-split"
    elif mode == "cross_image_evidence":
        for offset, payload in enumerate(payloads):
            samples = int(payload["model_trajectory"].shape[0])
            generator = torch.Generator().manual_seed(int(seed) + 1009 * offset)
            permutation = _derangement(samples, generator)
            for key in _EVIDENCE_KEYS:
                value = payload.get(key)
                if torch.is_tensor(value):
                    payload[key] = value.index_select(0, permutation)
        description = "within-split image derangements; class alignment preserved"
    elif mode == "random_frozen_evidence":
        statistics: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for key in _EVIDENCE_KEYS:
            value = fit.get(key)
            if torch.is_tensor(value):
                statistics[key] = (
                    value.float().mean(),
                    value.float().std(unbiased=False).clamp_min(1.0e-5),
                )
        for offset, payload in enumerate(payloads):
            for key_offset, key in enumerate(_EVIDENCE_KEYS):
                value = payload.get(key)
                if not torch.is_tensor(value):
                    continue
                generator = torch.Generator().manual_seed(
                    int(seed) + 1009 * offset + 9176 * key_offset
                )
                noise = torch.randn(value.shape, generator=generator, dtype=torch.float32)
                mean, scale = statistics[key]
                payload[key] = (noise * scale + mean).to(dtype=value.dtype)
        description = "fit-statistic matched Gaussian tensors, generated independently per split"
    elif mode == "zero_evidence":
        for payload in payloads:
            for key in _EVIDENCE_KEYS:
                value = payload.get(key)
                if torch.is_tensor(value):
                    payload[key] = torch.zeros_like(value)
        description = "all image-conditioned evidence set to zero"
    else:
        fit_logits = fit["visual_logits"].float()
        mean = fit_logits.mean(dim=0)
        scale = fit_logits.std(dim=0, unbiased=False).clamp_min(1.0e-5)
        for payload in payloads:
            indices = torch.as_tensor(payload["scored_class_indices"], dtype=torch.long)
            normalized = (
                payload["model_visual_logits"].float()
                - mean.index_select(0, indices).unsqueeze(0)
            ) / scale.index_select(0, indices).unsqueeze(0)
            for key in _EVIDENCE_KEYS:
                value = payload.get(key)
                if torch.is_tensor(value):
                    view = normalized.reshape(
                        normalized.shape + (1,) * (value.ndim - 2)
                    )
                    payload[key] = view.expand_as(value).clone()
        description = "normalized visual logits expanded to the same evidence shapes"

    return {
        "mode": mode,
        "seed": int(seed),
        "uses_labels": False,
        "preserves_posterior_capacity": True,
        "description": description,
    }


def run(config: str | Path | dict[str, Any]) -> dict[str, Any]:
    cfg = load_config(config)
    if get_section(cfg, "experiment_guardrails").get("uses_test") is not False:
        raise ValueError("H2 split-calibration training requires uses_test=false")
    section = get_section(cfg, "splitcal_harmony")
    budget = get_section(cfg, "positive_label_budget")
    if not section or not bool(budget.get("enabled", False)):
        raise ValueError("splitcal_harmony and positive_label_budget are required")
    if float(section.get("ranking_loss_weight", 0.0)) != 0.0:
        raise ValueError("H2 unknown-label training requires ranking_loss_weight=0")

    device = torch.device(
        str(cfg.get("device", "cuda")) if torch.cuda.is_available() else "cpu"
    )
    dirs = stage_dirs(cfg["output_dir"])
    train = _load_budget_payload(cfg, "train")
    validation = _load_budget_payload(cfg, "val")
    if train["class_names"] != validation["class_names"]:
        raise ValueError("train and validation class names differ")
    if torch.any(validation["labels"] < 0):
        raise ValueError("validation labels must remain complete")
    if not torch.any(train["labels"] < 0) and float(
        budget["visible_positive_fraction"]
    ) < 1.0:
        raise ValueError("reduced positive budget contains no hidden positives")

    fit_np, calibration_np = deterministic_partition_indices(
        int(train["labels"].shape[0]),
        fit_fraction=float(budget.get("fit_fraction", 0.8)),
        split_seed=int(budget.get("split_seed", 20260905)),
    )
    fit_indices = torch.as_tensor(fit_np, dtype=torch.long)
    calibration_indices = torch.as_tensor(calibration_np, dtype=torch.long)
    fit = _subset_payload(train, fit_indices)
    calibration = _subset_payload(train, calibration_indices)
    control = _apply_splitcal_evidence_control(
        fit,
        calibration,
        validation,
        mode=str(section.get("evidence_input_control", "none")),
        seed=int(section.get("evidence_input_control_seed", cfg.get("seed", 42))),
    )

    text_payload = torch_load(Path(str(section["class_text_features"])), map_location="cpu")
    if text_payload.get("class_names") != train["class_names"]:
        raise ValueError("class text features do not match the active dataset")
    class_text = text_payload["features"].float()
    model_config = _model_config(train, class_text, section)
    posterior = _train_posterior(
        fit,
        class_text,
        model_config,
        section,
        {"posterior_epochs": int(section.get("posterior_epochs", 15))},
        seed=int(cfg.get("seed", 42)),
        device=device,
    )

    batch_size = int(section.get("posterior_batch_size", 256))
    calibration_output = _predict(
        posterior, calibration, class_text, batch_size, device
    )
    validation_output = _predict(
        posterior, validation, class_text, batch_size, device
    )
    calibration_reliability = _dense_reliability(
        calibration_output["reliability"], calibration
    )
    validation_reliability = _dense_reliability(
        validation_output["reliability"], validation
    )
    calibrator = _fit_calibrator(
        calibration["visual_logits"].float(),
        calibration_output["diffusion_logits"].float(),
        calibration_reliability,
        calibration["labels"].float(),
        section,
        device,
    )
    calibrated = _apply(
        calibrator,
        validation["visual_logits"].float(),
        validation_output["diffusion_logits"].float(),
        validation_reliability,
        device,
    )

    class_split = train["class_split"]
    baseline_metrics = _metrics(
        validation["visual_logits"], validation["labels"], class_split
    )
    diffusion_metrics = _metrics(
        validation_output["diffusion_logits"], validation["labels"], class_split
    )
    posterior_metrics = _metrics(
        validation_output["fused_logits"], validation["labels"], class_split
    )
    directional_metrics = _metrics(
        calibrated["logits"], validation["labels"], class_split
    )

    posterior_epochs = int(section.get("posterior_epochs", 15))
    torch_save(
        {
            "model": _cpu_state_dict(posterior),
            "model_config": model_config,
            "fixed_epochs": posterior_epochs,
            "seed": int(cfg.get("seed", 42)),
            "selection_split": "none",
            "training_partition": "fit_only",
        },
        dirs["checkpoints"] / "splitcal_posterior.pt",
    )
    torch_save(
        {
            "model": calibrator.state_dict(),
            "parameters": calibrator.parameter_values(),
            "fit_partition": "calibration_only",
            "uses_test": False,
        },
        dirs["checkpoints"] / "splitcal_directional_calibrator.pt",
    )
    torch_save(
        {
            "logits": calibrated["logits"],
            "diffusion_logits": validation_output["diffusion_logits"],
            "posterior_native_logits": validation_output["fused_logits"],
            "baseline_logits": validation["visual_logits"],
            "labels": validation["labels"].bool(),
            "image_ids": validation["image_ids"],
            "class_names": validation["class_names"],
            "class_split": class_split,
        },
        dirs["features"] / "splitcal_val_outputs.pt",
    )

    observed = train["labels"]
    summary = {
        "method": "HARMONY-ST02-GlobalSpatial-K1-SplitCalibration",
        "split": "val",
        "budget": {
            "visible_positive_fraction": float(budget["visible_positive_fraction"]),
            "mask_seed": int(budget["mask_seed"]),
            "source_positive_total": int((observed != 0).sum()),
            "visible_positive_total": int((observed > 0).sum()),
            "hidden_positive_total": int((observed < 0).sum()),
            "zero_visible_positive_classes_fit": [
                int(index)
                for index, count in enumerate((fit["labels"] > 0).sum(dim=0).tolist())
                if int(count) == 0
            ],
        },
        "partitions": {
            "fit_samples": int(len(fit_indices)),
            "calibration_samples": int(len(calibration_indices)),
            "split_seed": int(budget.get("split_seed", 20260905)),
        },
        "validation": {
            "baseline": baseline_metrics,
            "posterior_native_fused": posterior_metrics,
            "diffusion_only": diffusion_metrics,
            "directional_fused": directional_metrics,
        },
        "parameters": calibrator.parameter_values(),
        "protocol": {
            "ap_protocol": AP_PROTOCOL,
            "evidence_variant": "label_independent_global_spatial_k1",
            "evidence_input_control": control,
            "guided_crop": False,
            "hidden_positives_are_unknown": True,
            "known_negatives_remain_visible": True,
            "posterior_training": "fixed epochs on fit partition only",
            "calibrator_training": "calibration partition only",
            "validation_role": "single final evaluation",
            "uses_test": False,
            "uses_test_for_selection": False,
            "validation_checkpoint_selection": False,
            "manual_class_selection": False,
            "class_specific_parameters": False,
        },
    }
    save_json(summary, dirs["logs"] / "splitcal_directional_val_summary.json")
    print(
        json.dumps(
            {
                "val_mAP": directional_metrics["mAP"],
                "val_tail_AP": directional_metrics.get("tail_AP"),
                "diffusion_only_tail_AP": diffusion_metrics.get("tail_AP"),
                "baseline_tail_AP": baseline_metrics.get("tail_AP"),
            }
        ),
        flush=True,
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-dir")
    parser.add_argument("--evidence-input-control")
    parser.add_argument("--evidence-input-control-seed", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = int(args.seed)
    if args.output_dir is not None:
        config["output_dir"] = str(args.output_dir)
    if args.evidence_input_control is not None:
        section = dict(get_section(config, "splitcal_harmony"))
        section["evidence_input_control"] = str(args.evidence_input_control)
        if args.evidence_input_control_seed is not None:
            section["evidence_input_control_seed"] = int(
                args.evidence_input_control_seed
            )
        config["splitcal_harmony"] = section
    run(config)


if __name__ == "__main__":
    main()
