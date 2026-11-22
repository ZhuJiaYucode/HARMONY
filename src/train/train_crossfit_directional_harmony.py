from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.models.semantic_spatial_harmony import SpatialSemanticHarmonyPosterior
from src.train.fit_directional_evidence_calibrator import (
    _apply,
    _fit_calibrator,
)
from src.train.train_semantic_harmony import _positive_weights
from src.train.train_semantic_spatial_harmony import _aligned_payload, _metrics, _predict
from src.utils.config import get_section, load_config
from src.utils.io import save_json, stage_dirs, torch_load, torch_save
from src.utils.losses import multilabel_loss_with_logits
from src.utils.metric_protocol import AP_PROTOCOL
from src.utils.seed import set_seed


TERMINAL_SOURCE_ABLATIONS = {"full", "scalar_only", "spatial_only", "k3_only"}
FOUNDATION_PRIOR_CONTROLS = {
    "full_dynamic",
    "visual_text_only",
    "static_early",
    "static_middle",
    "static_late",
    "temporal_mean",
}


def _apply_terminal_source_ablation(
    payload: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    mode = str(mode).lower()
    if mode not in TERMINAL_SOURCE_ABLATIONS:
        raise ValueError(
            f"terminal_source_ablation must be one of {sorted(TERMINAL_SOURCE_ABLATIONS)}"
        )
    result = dict(payload)
    result["terminal_source_ablation"] = mode
    if mode == "full":
        return result

    components = list(payload.get("scalar_components", []))
    dimensions = [int(value) for value in payload.get("scalar_component_dims", [])]
    if components != ["primary", "auxiliary"] or len(dimensions) != 2:
        raise ValueError(
            "terminal source ablations require primary and auxiliary scalar components"
        )
    if sum(dimensions) != int(payload["model_trajectory"].shape[-1]):
        raise ValueError("scalar component dimensions do not match model trajectory")

    trajectory = torch.zeros_like(payload["model_trajectory"])
    spatial = torch.zeros_like(payload["spatial_tokens"])
    primary_dim, auxiliary_dim = dimensions
    if mode == "scalar_only":
        trajectory[..., :primary_dim] = payload["model_trajectory"][..., :primary_dim]
    elif mode == "spatial_only":
        spatial = payload["spatial_tokens"]
    elif mode == "k3_only":
        start = primary_dim
        stop = start + auxiliary_dim
        trajectory[..., start:stop] = payload["model_trajectory"][..., start:stop]
    result["model_trajectory"] = trajectory
    result["spatial_tokens"] = spatial
    return result


def _apply_foundation_prior_control(
    payload: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    """Remove trajectory dynamics while preserving tensor shape and capacity."""

    mode = str(mode).lower()
    if mode not in FOUNDATION_PRIOR_CONTROLS:
        raise ValueError(
            f"terminal_foundation_control must be one of {sorted(FOUNDATION_PRIOR_CONTROLS)}"
        )
    result = dict(payload)
    result["terminal_foundation_control"] = mode
    if mode == "full_dynamic":
        return result

    trajectory = payload["model_trajectory"]
    spatial = payload["spatial_tokens"]
    if trajectory.ndim < 3 or spatial.ndim < 3:
        raise ValueError("foundation controls require an explicit trajectory-state dimension")
    if int(trajectory.shape[2]) != int(spatial.shape[2]):
        raise ValueError("scalar and spatial evidence have different state counts")
    states = int(trajectory.shape[2])
    if states < 2:
        raise ValueError("foundation controls require at least two trajectory states")

    if mode == "visual_text_only":
        result["model_trajectory"] = torch.zeros_like(trajectory)
        result["spatial_tokens"] = torch.zeros_like(spatial)
        return result
    if mode == "temporal_mean":
        result["model_trajectory"] = trajectory.mean(dim=2, keepdim=True).expand_as(trajectory).clone()
        result["spatial_tokens"] = spatial.mean(dim=2, keepdim=True).expand_as(spatial).clone()
        return result

    state_index = {
        "static_early": 0,
        "static_middle": states // 2,
        "static_late": states - 1,
    }[mode]
    static_trajectory = torch.zeros_like(trajectory)
    static_spatial = torch.zeros_like(spatial)
    static_trajectory[:, :, state_index] = trajectory[:, :, state_index]
    static_spatial[:, :, state_index] = spatial[:, :, state_index]
    result["model_trajectory"] = static_trajectory
    result["spatial_tokens"] = static_spatial
    result["static_state_index"] = state_index
    return result


def _subset_payload(payload: dict[str, Any], indices: torch.Tensor) -> dict[str, Any]:
    samples = int(payload["labels"].shape[0])
    selected = indices.tolist()
    result: dict[str, Any] = {}
    for key, value in payload.items():
        if torch.is_tensor(value) and value.ndim > 0 and int(value.shape[0]) == samples:
            result[key] = value.index_select(0, indices)
        elif key == "image_ids":
            result[key] = [value[index] for index in selected]
        else:
            result[key] = value
    return result


def _dense_reliability(
    compact: torch.Tensor,
    payload: dict[str, Any],
) -> torch.Tensor:
    """Project posterior reliability onto the full class axis without class tuning."""

    visual = payload["visual_logits"].float()
    active = torch.as_tensor(payload["scored_class_indices"], dtype=torch.long)
    if compact.shape == visual.shape:
        return compact.float()
    if (
        compact.ndim != 2
        or compact.shape[0] != visual.shape[0]
        or compact.shape[1] != len(active)
    ):
        raise ValueError("compact reliability does not match the scored class subset")
    dense = torch.zeros_like(visual)
    dense[:, active] = compact.float()
    return dense


def _build_posterior(
    model_config: dict[str, Any],
    device: torch.device,
) -> SpatialSemanticHarmonyPosterior:
    if bool(model_config.get("pairwise_enabled", False)):
        raise ValueError("terminal cross-fit currently requires the frozen pairwise-free C25")
    if bool(model_config.get("use_confounder_set", False)):
        raise ValueError("terminal cross-fit currently requires the frozen confounder-free C25")
    return SpatialSemanticHarmonyPosterior(**model_config).to(device)


def _train_posterior(
    payload: dict[str, Any],
    class_text: torch.Tensor,
    model_config: dict[str, Any],
    harmony_section: dict[str, Any],
    crossfit_section: dict[str, Any],
    *,
    seed: int,
    device: torch.device,
    distillation: dict[str, Any] | None = None,
) -> SpatialSemanticHarmonyPosterior:
    set_seed(seed)
    model = _build_posterior(model_config, device)
    ema_decay = float(harmony_section.get("ema_harmonic_decay", 0.0))
    harmonic_weight = float(harmony_section.get("harmonic_loss_weight", 0.05))
    teacher = None
    if ema_decay > 0.0 and harmonic_weight > 0.0:
        teacher = copy.deepcopy(model).eval()
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(harmony_section.get("lr", 5.0e-4)),
        weight_decay=float(harmony_section.get("weight_decay", 1.0e-4)),
        betas=(
            float(harmony_section.get("optimizer_beta1", 0.9)),
            float(harmony_section.get("optimizer_beta2", 0.999)),
        ),
        eps=float(harmony_section.get("optimizer_eps", 1.0e-8)),
        amsgrad=bool(harmony_section.get("optimizer_amsgrad", False)),
    )
    labels = payload["model_labels"].float()
    positive_weight = _positive_weights(
        labels,
        float(harmony_section.get("positive_weight_cap", 12.0)),
        float(harmony_section.get("positive_weight_power", 0.5)),
    ).to(device)
    loss_type = str(harmony_section.get("loss", "bce"))
    loss_options = {
        "gamma_pos": float(harmony_section.get("gamma_pos", 0.0)),
        "gamma_neg": float(harmony_section.get("gamma_neg", 4.0)),
        "clip": float(harmony_section.get("loss_clip", 0.05)),
        "focal_gamma": float(harmony_section.get("focal_gamma", 2.0)),
        "db_neg_scale": float(harmony_section.get("db_neg_scale", 2.0)),
        "db_neg_margin": float(harmony_section.get("db_neg_margin", 0.05)),
    }
    loader_generator = torch.Generator().manual_seed(seed)
    dataset_tensors = [
        payload["model_trajectory"],
        payload["spatial_tokens"],
        payload["model_visual_logits"],
        labels,
    ]
    if distillation is not None:
        for key in ("diffusion_logits", "reliability", "corrected_logits"):
            target = distillation[key]
            if target.shape != labels.shape:
                raise ValueError(f"distillation {key} does not match posterior labels")
            dataset_tensors.append(target.float())
    loader = DataLoader(
        TensorDataset(*dataset_tensors),
        batch_size=int(harmony_section.get("batch_size", 128)),
        shuffle=True,
        generator=loader_generator,
        drop_last=False,
    )
    text = class_text[payload["scored_class_indices"]].to(device)
    diffusion_weight = float(harmony_section.get("diffusion_loss_weight", 0.75))
    ranking_weight = float(harmony_section.get("ranking_loss_weight", 0.25))
    epochs = int(crossfit_section.get("posterior_epochs", 15))
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        count = 0
        for batch in loader:
            scalar, spatial, visual, target = batch[:4]
            scalar = scalar.to(device)
            spatial = spatial.to(device)
            visual = visual.to(device)
            target = target.to(device)
            output = model(scalar, spatial, visual, text)
            fused_loss = multilabel_loss_with_logits(
                output["fused_logits"],
                target,
                loss_type=loss_type,
                positive_weight=positive_weight,
                **loss_options,
            )
            diffusion_loss = multilabel_loss_with_logits(
                output["diffusion_logits"],
                target,
                loss_type=loss_type,
                positive_weight=positive_weight,
                **loss_options,
            )
            if teacher is not None and epoch >= int(
                harmony_section.get("ema_harmonic_start_epoch", 1)
            ):
                with torch.no_grad():
                    teacher_output = teacher(scalar, spatial, visual, text)
                harmonic = F.mse_loss(
                    torch.sigmoid(output["timestep_logits"][..., 1:]),
                    torch.sigmoid(teacher_output["timestep_logits"][..., :-1]),
                )
            else:
                harmonic = model.harmonic_loss(output["timestep_logits"])
            if ranking_weight > 0.0:
                if torch.any(target < 0):
                    raise ValueError(
                        "ranking loss is not defined for unknown labels; set "
                        "ranking_loss_weight=0 for positive-label-budget runs"
                    )
                ranking = 0.5 * (
                    model.ranking_loss(output["diffusion_logits"], target)
                    + model.ranking_loss(output["fused_logits"], target)
                )
            else:
                ranking = output["fused_logits"].new_zeros(())
            loss = (
                fused_loss
                + diffusion_weight * diffusion_loss
                + harmonic_weight * harmonic
                + ranking_weight * ranking
            )
            if distillation is not None:
                teacher_diffusion = batch[4].to(device)
                teacher_reliability = batch[5].to(device)
                teacher_corrected = batch[6].to(device)
                temperature = float(distillation.get("temperature", 1.0))
                diffusion_distill = F.mse_loss(
                    torch.sigmoid(output["diffusion_logits"] / temperature),
                    torch.sigmoid(teacher_diffusion / temperature),
                )
                reliability_distill = F.mse_loss(
                    output["reliability"], teacher_reliability
                )
                calibrator = distillation["calibrator"]
                student_corrected = calibrator(
                    visual,
                    output["diffusion_logits"],
                    output["reliability"],
                )["logits"]
                correction_distill = F.mse_loss(
                    torch.sigmoid(student_corrected / temperature),
                    torch.sigmoid(teacher_corrected / temperature),
                )
                loss = (
                    loss
                    + float(distillation.get("diffusion_weight", 0.0))
                    * diffusion_distill
                    + float(distillation.get("reliability_weight", 0.0))
                    * reliability_distill
                    + float(distillation.get("correction_weight", 0.0))
                    * correction_distill
                )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(harmony_section.get("grad_clip", 5.0))
            )
            optimizer.step()
            if teacher is not None:
                with torch.no_grad():
                    for teacher_parameter, student_parameter in zip(
                        teacher.parameters(), model.parameters()
                    ):
                        teacher_parameter.mul_(ema_decay).add_(
                            student_parameter.detach(), alpha=1.0 - ema_decay
                        )
            total += float(loss.detach().cpu()) * int(target.shape[0])
            count += int(target.shape[0])
        print(
            json.dumps(
                {
                    "posterior_seed": seed,
                    "epoch": epoch,
                    "train_loss": total / max(count, 1),
                }
            ),
            flush=True,
        )
    deploy_ema_teacher = bool(crossfit_section.get("deploy_ema_teacher", False))
    if deploy_ema_teacher:
        if teacher is None:
            raise RuntimeError(
                "deploy_ema_teacher requires an active EMA harmonic teacher"
            )
        teacher.eval()
        return teacher
    return model


def _cpu_state_dict(model: SpatialSemanticHarmonyPosterior) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def _predict_state_ensemble(
    states: list[dict[str, torch.Tensor]],
    payload: dict[str, Any],
    class_text: torch.Tensor,
    model_config: dict[str, Any],
    batch_size: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    if not states:
        raise ValueError("posterior ensemble must contain at least one model")
    totals: dict[str, torch.Tensor] = {}
    for state in states:
        model = _build_posterior(model_config, device)
        model.load_state_dict(state)
        model.eval()
        output = _predict(model, payload, class_text, batch_size, device)
        for key in ("diffusion_logits", "fused_logits", "reliability"):
            value = output[key].float()
            totals[key] = totals.get(key, torch.zeros_like(value)) + value
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return {key: value / len(states) for key, value in totals.items()}


def run(config: str | Path | dict[str, Any]) -> dict[str, Any]:
    cfg = load_config(config)
    calibrator_section = get_section(cfg, "directional_evidence_calibrator")
    crossfit_section = get_section(cfg, "posterior_cross_fit")
    harmony_section = get_section(cfg, "semantic_spatial_harmony")
    guardrails = dict(cfg.get("experiment_guardrails", {}))
    report_split = str(guardrails.get("report_split", "val"))
    evaluation_role = str(
        guardrails.get(
            "evaluation_role",
            "single diagnostic validation after all fitting",
        )
    )
    uses_test = bool(guardrails.get("uses_test", False))
    uses_test_for_selection = bool(
        guardrails.get("uses_test_for_selection", False)
    )
    if uses_test_for_selection:
        raise ValueError("terminal cross-fit evaluation must not be used for selection")
    metrics_key = "validation" if report_split == "val" else "evaluation"
    if not calibrator_section or not crossfit_section:
        raise ValueError("directional calibrator and posterior_cross_fit sections are required")
    if any(
        key.lower().startswith("test")
        for section in (calibrator_section, crossfit_section)
        for key in section
    ):
        raise ValueError("terminal cross-fit configuration must not contain test fields")
    device = torch.device(str(cfg.get("device", "cuda")) if torch.cuda.is_available() else "cpu")
    dirs = stage_dirs(cfg["output_dir"])
    source_ablation = str(cfg.get("terminal_source_ablation", "full")).lower()
    foundation_control = str(
        cfg.get("terminal_foundation_control", "full_dynamic")
    ).lower()
    train = _apply_foundation_prior_control(
        _apply_terminal_source_ablation(
            _aligned_payload(cfg, "train"), source_ablation
        ),
        foundation_control,
    )
    val = _apply_foundation_prior_control(
        _apply_terminal_source_ablation(
            _aligned_payload(cfg, "val"), source_ablation
        ),
        foundation_control,
    )
    class_split = train.get("class_split")
    if not class_split:
        raise ValueError("a train-defined class split is required")
    classes = int(train["labels"].shape[1])
    expected = list(range(classes))
    active = [int(value) for value in train["scored_class_indices"]]
    if active != [int(value) for value in val["scored_class_indices"]]:
        raise RuntimeError("train and validation scored classes differ")
    require_all_classes = bool(crossfit_section.get("require_all_classes", True))
    scored_class_group = str(crossfit_section.get("scored_class_group", "all")).lower()
    if require_all_classes:
        if active != expected:
            raise RuntimeError(
                "end-to-end terminal cross-fit requires all-class equal-budget evidence"
            )
    else:
        expected_group = [int(value) for value in class_split.get(scored_class_group, [])]
        if not expected_group or active != expected_group:
            raise RuntimeError(
                "compact terminal cross-fit must use one train-defined class group; "
                f"group={scored_class_group} expected={expected_group} active={active}"
            )

    template = torch_load(
        Path(str(crossfit_section["architecture_checkpoint"])), map_location="cpu"
    )
    model_config = dict(template["model_config"])
    source_epoch = int(template.get("best_epoch", -1))
    posterior_epochs = int(crossfit_section.get("posterior_epochs", 15))
    if bool(crossfit_section.get("require_source_epoch_match", True)) and (
        source_epoch != posterior_epochs
    ):
        raise RuntimeError(
            f"fixed posterior_epochs={posterior_epochs} differs from frozen source epoch={source_epoch}"
        )
    text_payload = torch_load(
        Path(str(calibrator_section["source_text_features"])), map_location="cpu"
    )
    class_text = text_payload["features"].float()
    if text_payload.get("class_names") != train["class_names"]:
        raise ValueError("source text features do not match the active dataset classes")

    samples = int(train["labels"].shape[0])
    folds = int(crossfit_section.get("folds", 5))
    fold_seed = int(crossfit_section.get("fold_seed", 3407))
    deploy_crossfit_ensemble = bool(
        crossfit_section.get("deploy_crossfit_ensemble", False)
    )
    fold_repeats = int(crossfit_section.get("fold_repeats", 1))
    shared_fold_partition = bool(
        crossfit_section.get("shared_fold_partition_across_repeats", False)
    )
    deploy_ema_teacher = bool(crossfit_section.get("deploy_ema_teacher", False))
    if fold_repeats < 1:
        raise ValueError("posterior fold_repeats must be positive")
    if fold_repeats > 1 and not deploy_crossfit_ensemble:
        raise ValueError("repeated cross-fit requires cross-fit ensemble deployment")
    oof_diffusion = torch.zeros_like(train["visual_logits"].float())
    oof_reliability = torch.zeros_like(train["visual_logits"].float())
    ensemble_states: list[dict[str, torch.Tensor]] = []
    fold_records = []
    for repeat in range(fold_repeats):
        repeat_fold_seed = fold_seed if shared_fold_partition else fold_seed + 7919 * repeat
        generator = torch.Generator().manual_seed(repeat_fold_seed)
        permutation = torch.randperm(samples, generator=generator)
        fold_ids = torch.empty(samples, dtype=torch.long)
        fold_ids[permutation] = torch.arange(samples) % folds
        for fold in range(folds):
            held_out = torch.nonzero(fold_ids == fold, as_tuple=False).flatten()
            fitting = torch.nonzero(fold_ids != fold, as_tuple=False).flatten()
            seed = int(cfg.get("seed", 42)) + 104729 * repeat + 1009 * fold
            print(
                f"[directional-e2e] repeat={repeat + 1}/{fold_repeats} "
                f"fold={fold + 1}/{folds} fit={len(fitting)} held_out={len(held_out)}",
                flush=True,
            )
            posterior = _train_posterior(
                _subset_payload(train, fitting),
                class_text,
                model_config,
                harmony_section,
                crossfit_section,
                seed=seed,
                device=device,
            )
            held_payload = _subset_payload(train, held_out)
            output = _predict(
                posterior,
                held_payload,
                class_text,
                int(calibrator_section.get("posterior_batch_size", 256)),
                device,
            )
            oof_diffusion[held_out] += output["diffusion_logits"] / fold_repeats
            oof_reliability[held_out] += _dense_reliability(
                output["reliability"], held_payload
            ) / fold_repeats
            if deploy_crossfit_ensemble:
                ensemble_states.append(_cpu_state_dict(posterior))
            fold_records.append(
                {
                    "repeat": repeat,
                    "fold": fold,
                    "fold_seed": repeat_fold_seed,
                    "posterior_seed": seed,
                    "fit_samples": len(fitting),
                    "held_out_samples": len(held_out),
                }
            )
            del posterior
            if device.type == "cuda":
                torch.cuda.empty_cache()

    print("[directional-e2e] fitting calibrator on OOF posterior evidence", flush=True)
    calibrator = _fit_calibrator(
        train["visual_logits"].float(),
        oof_diffusion,
        oof_reliability,
        train["labels"].float(),
        calibrator_section,
        device,
    )
    oof_directional = _apply(
        calibrator,
        train["visual_logits"].float(),
        oof_diffusion,
        oof_reliability,
        device,
    )

    final_seed = int(cfg.get("seed", 42))
    if deploy_crossfit_ensemble:
        print(
            f"[directional-e2e] deploying {len(ensemble_states)} cross-fit models",
            flush=True,
        )
        val_output = _predict_state_ensemble(
            ensemble_states,
            val,
            class_text,
            model_config,
            int(calibrator_section.get("posterior_batch_size", 256)),
            device,
        )
    else:
        print("[directional-e2e] training final full-train posterior", flush=True)
        final_posterior = _train_posterior(
            train,
            class_text,
            model_config,
            harmony_section,
            crossfit_section,
            seed=final_seed,
            device=device,
        )
        val_output = _predict(
            final_posterior,
            val,
            class_text,
            int(calibrator_section.get("posterior_batch_size", 256)),
            device,
        )
    val_reliability = _dense_reliability(val_output["reliability"], val)
    val_directional = _apply(
        calibrator,
        val["visual_logits"].float(),
        val_output["diffusion_logits"].float(),
        val_reliability,
        device,
    )

    oof_diffusion_metrics = _metrics(oof_diffusion, train["labels"], class_split)
    oof_directional_metrics = _metrics(
        oof_directional["logits"], train["labels"], class_split
    )
    baseline_metrics = _metrics(val["visual_logits"], val["labels"], class_split)
    posterior_metrics = _metrics(val_output["fused_logits"], val["labels"], class_split)
    diffusion_metrics = _metrics(val_output["diffusion_logits"], val["labels"], class_split)
    directional_metrics = _metrics(
        val_directional["logits"], val["labels"], class_split
    )
    parameters = calibrator.parameter_values()
    posterior_checkpoint = {
        "model_config": model_config,
        "fixed_epochs": posterior_epochs,
        "seed": final_seed,
        "selection_split": "none",
        "deployment": (
            "repeated_crossfit_equal_ensemble"
            if deploy_crossfit_ensemble
            else "full_train_single_model"
        ),
        "fold_repeats": fold_repeats,
        "fold_count": folds,
        "fold_partition_mode": (
            "shared_across_repeats"
            if shared_fold_partition
            else "independent_per_repeat"
        ),
        "posterior_weight_source": (
            "ema_harmonic_teacher" if deploy_ema_teacher else "terminal_student"
        ),
        "architecture_source": str(crossfit_section["architecture_checkpoint"]),
        "architecture_source_role": "model_config_and_fixed_epoch_only",
        "architecture_weights_loaded": False,
        "harmonic_loss_weight": float(harmony_section.get("harmonic_loss_weight", 0.05)),
        "ema_harmonic_decay": float(harmony_section.get("ema_harmonic_decay", 0.0)),
        "harmonic_teacher_active": bool(
            float(harmony_section.get("harmonic_loss_weight", 0.05)) > 0.0
            and float(harmony_section.get("ema_harmonic_decay", 0.0)) > 0.0
        ),
    }
    if deploy_crossfit_ensemble:
        posterior_checkpoint["models"] = ensemble_states
        posterior_checkpoint["members"] = fold_records
    else:
        posterior_checkpoint["model"] = _cpu_state_dict(final_posterior)
    torch_save(posterior_checkpoint, dirs["checkpoints"] / "terminal_posterior.pt")
    output_stem = "val" if report_split == "val" else report_split
    torch_save(
        {
            "model": calibrator.state_dict(),
            "parameters": parameters,
            "fit_evidence": "end-to-end out-of-fold train posterior predictions",
            "uses_test": False,
        },
        dirs["checkpoints"] / "directional_evidence_calibrator.pt",
    )
    # Keep the frozen class-text input with the terminal candidate so protocol
    # manifests and locked evaluation never depend on an earlier run directory.
    torch_save(text_payload, dirs["features"] / "class_text_features.pt")
    torch_save(
        {
            "logits": val_directional["logits"],
            "correction": val_directional["correction"],
            "applicability": val_directional["applicability"],
            "diffusion_logits": val_output["diffusion_logits"],
            "posterior_native_logits": val_output["fused_logits"],
            "reliability": val_reliability,
            "baseline_logits": val["visual_logits"].float(),
            "labels": val["labels"].bool(),
            "image_ids": val["image_ids"],
            "class_names": val["class_names"],
            "class_split": class_split,
        },
        dirs["features"] / f"directional_{output_stem}_outputs.pt",
    )
    evaluation_metrics = {
        "baseline": baseline_metrics,
        "posterior_native_fused": posterior_metrics,
        "diffusion_only": diffusion_metrics,
        "directional_fused": directional_metrics,
    }
    summary = {
        "method": "HARMONY-Directional-Terminal-E2E-CrossFit",
        "split": report_split,
        "terminal_source_ablation": source_ablation,
        "terminal_foundation_control": foundation_control,
        "parameters": parameters,
        "parameter_count": 4,
        "posterior": {
            "fixed_epochs": posterior_epochs,
            "architecture_source": str(crossfit_section["architecture_checkpoint"]),
            "weights_retrained": True,
            "architecture_source_role": "model_config_and_fixed_epoch_only",
            "architecture_weights_loaded": False,
            "harmonic_loss_weight": posterior_checkpoint["harmonic_loss_weight"],
            "ema_harmonic_decay": posterior_checkpoint["ema_harmonic_decay"],
            "harmonic_teacher_active": posterior_checkpoint["harmonic_teacher_active"],
            "validation_checkpoint_selection": False,
            "deployment": posterior_checkpoint["deployment"],
            "ensemble_size": len(ensemble_states) if deploy_crossfit_ensemble else 1,
            "weight_source": posterior_checkpoint["posterior_weight_source"],
        },
        "evidence_scope": {
            "scored_class_group": scored_class_group,
            "scored_class_indices": active,
            "all_classes_eligible": active == expected,
            "selection_source": "train-defined class-frequency split",
        },
        "train_oof": {
            "fold_count": folds,
            "fold_repeats": fold_repeats,
            "fold_seed": fold_seed,
            "fold_partition_mode": posterior_checkpoint["fold_partition_mode"],
            "folds": fold_records,
            "diffusion_only": oof_diffusion_metrics,
            "directional_fused": oof_directional_metrics,
        },
        "protocol": {
            "ap_protocol": AP_PROTOCOL,
            "ap_tie_handling": "equal_scores_share_one_threshold",
            "posterior_training": "fixed epoch, train only",
            "calibrator_fit_evidence": "end-to-end out-of-fold train predictions",
            "posterior_deployment": posterior_checkpoint["deployment"],
            "evaluation_role": evaluation_role,
            "uses_test": uses_test,
            "uses_test_for_selection": uses_test_for_selection,
            "test_parameter_search": False,
            "manual_class_selection": False,
            "class_specific_parameters": False,
            "all_classes_eligible": active == expected,
            "scored_class_group": scored_class_group,
            "foundation_control": foundation_control,
        },
    }
    summary[metrics_key] = evaluation_metrics
    save_json(summary, dirs["logs"] / "terminal_directional_e2e_val_summary.json")
    print(
        json.dumps(
            {
                "split": report_split,
                "mAP": directional_metrics["mAP"],
                "head_AP": directional_metrics.get("head_AP"),
                "medium_AP": directional_metrics.get("medium_AP"),
                "tail_AP": directional_metrics.get("tail_AP"),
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
        description="Train end-to-end OOF HARMONY evidence and the four-scalar directional calibrator."
    )
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def main() -> None:
    run(parse_args().config)


if __name__ == "__main__":
    main()
