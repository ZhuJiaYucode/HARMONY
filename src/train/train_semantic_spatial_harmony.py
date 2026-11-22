from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.models.semantic_spatial_harmony import SpatialSemanticHarmonyPosterior
from src.models.harmony import build_sparse_candidate_mask
from src.train.train_semantic_harmony import (
    _class_text_features,
    _load_aligned_split,
    _metrics,
    _positive_weights,
)
from src.utils.config import get_section, load_config
from src.utils.io import save_json, stage_dirs, torch_load, torch_save
from src.utils.losses import multilabel_loss_with_logits
from src.utils.seed import set_seed


def _cosine_lr_factor(
    epoch_index: int,
    epochs: int,
    warmup_epochs: int,
    min_lr_ratio: float,
) -> float:
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if not 0 <= warmup_epochs < epochs:
        raise ValueError("warmup_epochs must be in [0, epochs)")
    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("min_lr_ratio must be in [0, 1]")
    if warmup_epochs and epoch_index < warmup_epochs:
        return float(epoch_index + 1) / float(warmup_epochs)
    decay_steps = max(1, epochs - warmup_epochs - 1)
    progress = min(
        1.0,
        max(0.0, float(epoch_index - warmup_epochs) / float(decay_steps)),
    )
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def _feature_dir(path: str | Path) -> Path:
    path = Path(path)
    return path if path.name == "features" else path / "features"


def _load_spatial_split(run_dir: str | Path, split: str) -> dict[str, Any]:
    features = _feature_dir(run_dir)
    manifest_path = features / f"semantic_spatial_{split}_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"semantic spatial manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not manifest.get("complete"):
        raise RuntimeError(f"semantic spatial manifest is incomplete: {manifest_path}")
    tokens = []
    visual_attention = []
    visual_logits = []
    labels = []
    image_ids: list[str] = []
    attention_presence: list[bool] = []
    logit_presence: list[bool] = []
    for item in manifest.get("shards", []):
        path = Path(item["path"])
        if not path.is_absolute() and not path.exists():
            path = features.parent.parent / path
        payload = torch_load(path, map_location="cpu")
        tokens.append(payload["tokens"])
        attention_presence.append("visual_attention" in payload)
        logit_presence.append("visual_logits" in payload)
        if "visual_attention" in payload:
            visual_attention.append(payload["visual_attention"])
        if "visual_logits" in payload:
            visual_logits.append(payload["visual_logits"])
        labels.append(payload["labels"].bool())
        image_ids.extend([str(value) for value in payload.get("image_ids", [])])
    if not tokens:
        raise RuntimeError(f"semantic spatial cache has no shards: {manifest_path}")
    if any(attention_presence) and not all(attention_presence):
        raise RuntimeError(f"visual attention is missing from some shards: {manifest_path}")
    if any(logit_presence) and not all(logit_presence):
        raise RuntimeError(f"visual logits are missing from some shards: {manifest_path}")
    return {
        "tokens": torch.cat(tokens, dim=0).float(),
        "visual_attention": (
            torch.cat(visual_attention, dim=0).float() if visual_attention else None
        ),
        "visual_logits": torch.cat(visual_logits, dim=0).float() if visual_logits else None,
        "labels": torch.cat(labels, dim=0).float(),
        "image_ids": image_ids,
        "manifest": manifest,
        "class_names": list(manifest.get("class_names", [])),
        "class_split": manifest.get("class_split"),
        "class_counts": manifest.get("class_counts"),
        "scored_class_indices": list(manifest.get("scored_class_indices", [])),
    }


def _select_scored_classes(
    trajectory: torch.Tensor,
    scored_class_indices: list[int],
    active_class_indices: list[int],
    *,
    source: str,
) -> torch.Tensor:
    """Select global class ids from either dense or compact evidence axes."""

    scored = [int(value) for value in scored_class_indices]
    active = [int(value) for value in active_class_indices]
    if trajectory.ndim < 2:
        raise ValueError(f"{source} trajectory has no class axis")

    if int(trajectory.shape[1]) == len(scored):
        positions = {class_index: position for position, class_index in enumerate(scored)}
        missing = [class_index for class_index in active if class_index not in positions]
        if missing:
            raise ValueError(f"{source} evidence misses active classes {missing}")
        index = torch.as_tensor(
            [positions[class_index] for class_index in active],
            dtype=torch.long,
            device=trajectory.device,
        )
    else:
        missing = [
            class_index
            for class_index in active
            if class_index < 0 or class_index >= int(trajectory.shape[1])
        ]
        if missing:
            raise ValueError(
                f"{source} dense evidence axis has size {trajectory.shape[1]} "
                f"and misses active classes {missing}"
            )
        index = torch.as_tensor(active, dtype=torch.long, device=trajectory.device)
    return trajectory.index_select(1, index)


def _posterior_train_positions(
    scored_class_indices: list[int],
    requested_class_indices: list[int] | None,
) -> tuple[list[int], list[int]]:
    """Resolve a global-class training subset onto the compact evidence axis."""

    scored = [int(value) for value in scored_class_indices]
    if requested_class_indices is None:
        return scored, list(range(len(scored)))
    requested = [int(value) for value in requested_class_indices]
    if not requested:
        raise ValueError("posterior_train_class_indices must not be empty")
    if len(set(requested)) != len(requested):
        raise ValueError("posterior_train_class_indices contains duplicates")
    positions = {class_index: position for position, class_index in enumerate(scored)}
    missing = [class_index for class_index in requested if class_index not in positions]
    if missing:
        raise ValueError(
            "posterior_train_class_indices must be a subset of scored classes; "
            f"missing={missing} scored={scored}"
        )
    return requested, [positions[class_index] for class_index in requested]


def _require_external_gate(section: dict[str, Any]) -> dict[str, Any] | None:
    gate = section.get("required_external_gate")
    if gate is None:
        return None
    if not isinstance(gate, dict):
        raise ValueError("required_external_gate must be a mapping")
    path = Path(str(gate.get("path", "")))
    keys = gate.get("keys", [])
    if not path.is_file():
        raise RuntimeError(f"required external gate is missing: {path}")
    if not isinstance(keys, list) or not keys:
        raise ValueError("required_external_gate.keys must be a non-empty list")
    value: Any = json.loads(path.read_text(encoding="utf-8"))
    for key in keys:
        if not isinstance(value, dict) or str(key) not in value:
            raise RuntimeError(
                f"required external gate key path is missing: {keys}"
            )
        value = value[str(key)]
    expected = gate.get("expected", True)
    if value != expected:
        raise RuntimeError(
            f"required external gate did not pass: keys={keys} "
            f"expected={expected!r} actual={value!r}"
        )
    return {
        "path": str(path),
        "keys": [str(key) for key in keys],
        "expected": expected,
        "actual": value,
    }


def _apply_evidence_input_control(
    train: dict[str, Any],
    val: dict[str, Any],
    *,
    mode: str,
    seed: int,
) -> dict[str, Any]:
    """Apply a label-free, same-capacity posterior-input control in place."""

    mode = str(mode).lower()
    allowed = {
        "none",
        "permuted_evidence",
        "random_frozen_evidence",
        "zero_evidence",
        "visual_logit_evidence",
    }
    if mode not in allowed:
        raise ValueError(f"evidence_input_control must be one of {sorted(allowed)}")

    evidence_keys = (
        "model_trajectory",
        "spatial_tokens",
        "model_confounder_tokens",
    )

    def set_uniform_attention(payload: dict[str, Any]) -> None:
        attention = payload.get("model_visual_attention")
        if torch.is_tensor(attention):
            payload["model_visual_attention"] = torch.full_like(
                attention,
                1.0 / max(int(attention.shape[-1]), 1),
            )

    if mode == "none":
        return {
            "mode": mode,
            "seed": int(seed),
            "uses_labels": False,
            "preserves_posterior_capacity": True,
        }

    if mode == "permuted_evidence":
        for split_offset, payload in enumerate((train, val)):
            samples = int(payload["model_trajectory"].shape[0])
            generator = torch.Generator().manual_seed(int(seed) + 1009 * split_offset)
            permutation = torch.randperm(samples, generator=generator)
            if samples > 1 and torch.equal(permutation, torch.arange(samples)):
                permutation = permutation.roll(1)
            for key in evidence_keys:
                value = payload.get(key)
                if torch.is_tensor(value):
                    payload[key] = value.index_select(0, permutation)
            attention = payload.get("model_visual_attention")
            if torch.is_tensor(attention):
                payload["model_visual_attention"] = attention.index_select(
                    0, permutation
                )
        description = "image-label alignment removed; evidence marginals preserved"
    elif mode == "random_frozen_evidence":
        train_statistics: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        for key in evidence_keys:
            value = train.get(key)
            if torch.is_tensor(value):
                source = value.float()
                train_statistics[key] = (
                    source.mean(),
                    source.std(unbiased=False).clamp_min(1e-5),
                )
        for split_offset, payload in enumerate((train, val)):
            for key_offset, key in enumerate(evidence_keys):
                value = payload.get(key)
                if not torch.is_tensor(value):
                    continue
                generator = torch.Generator(device=value.device).manual_seed(
                    int(seed) + 1009 * split_offset + 9176 * key_offset
                )
                noise = torch.randn(
                    value.shape,
                    generator=generator,
                    dtype=torch.float32,
                    device=value.device,
                )
                mean, scale = train_statistics[key]
                payload[key] = (noise * scale + mean).to(dtype=value.dtype)
            set_uniform_attention(payload)
        description = (
            "fixed label-free Gaussian evidence matched to each train tensor's "
            "global mean and scale"
        )
    elif mode == "zero_evidence":
        for payload in (train, val):
            for key in evidence_keys:
                value = payload.get(key)
                if torch.is_tensor(value):
                    payload[key] = torch.zeros_like(value)
            set_uniform_attention(payload)
        description = "class text and train priors remain; image-conditioned evidence removed"
    else:
        train_logits = train["visual_logits"].float()
        mean = train_logits.mean(dim=0)
        scale = train_logits.std(dim=0, unbiased=False).clamp_min(1e-5)
        for payload in (train, val):
            indices = torch.as_tensor(
                payload["scored_class_indices"],
                dtype=torch.long,
            )
            logits = payload["model_visual_logits"].float()
            normalized = (
                logits - mean.index_select(0, indices).unsqueeze(0)
            ) / scale.index_select(0, indices).unsqueeze(0)
            for key in evidence_keys:
                value = payload.get(key)
                if torch.is_tensor(value):
                    view = normalized.reshape(
                        normalized.shape + (1,) * (value.ndim - 2)
                    )
                    payload[key] = view.expand_as(value).clone()
            set_uniform_attention(payload)
        description = "diffusion evidence replaced by normalized weak-visual logits"

    return {
        "mode": mode,
        "seed": int(seed),
        "uses_labels": False,
        "preserves_posterior_capacity": True,
        "description": description,
    }


def _aligned_payload(
    config: dict[str, Any],
    split: str,
) -> dict[str, Any]:
    section = get_section(config, "semantic_spatial_harmony")
    spatial_run = section.get(f"{split}_spatial_run", section["spatial_run"])
    spatial = _load_spatial_split(spatial_run, split)
    active_indices = spatial["scored_class_indices"]
    if not active_indices:
        raise ValueError(f"spatial cache has no active classes for split={split}")
    if spatial["tokens"].shape[1] != len(active_indices):
        raise ValueError("spatial token class axis does not match scored_class_indices")

    scalar_source = str(section.get("scalar_source", "cached")).lower()
    visual_source = str(
        section.get(
            "visual_source",
            "spatial_cache" if scalar_source == "spatial_mean" else "cached",
        )
    ).lower()
    if scalar_source not in {"cached", "spatial_mean"}:
        raise ValueError("scalar_source must be cached or spatial_mean")
    if visual_source not in {"cached", "spatial_cache"}:
        raise ValueError("visual_source must be cached or spatial_cache")
    include_primary_scalar = bool(section.get("include_primary_scalar", True))
    include_auxiliary_scalar_config = section.get("include_auxiliary_scalar")

    scalar = None
    if scalar_source == "cached" or visual_source == "cached":
        scalar = _load_aligned_split(config, split)
        if scalar["image_ids"] != spatial["image_ids"]:
            raise ValueError(f"scalar and spatial image ids differ for split={split}")
        if not torch.equal(scalar["labels"].bool(), spatial["labels"].bool()):
            raise ValueError(f"scalar and spatial labels differ for split={split}")

    if scalar_source == "cached":
        assert scalar is not None
        if scalar["trajectory"].shape[0] != spatial["tokens"].shape[0] or (
            scalar["trajectory"].shape[2] != spatial["tokens"].shape[2]
        ):
            raise ValueError(
                f"scalar/spatial trajectory shape mismatch for split={split}: "
                f"{tuple(scalar['trajectory'].shape)} vs {tuple(spatial['tokens'].shape)}"
            )
        primary_trajectory = _select_scored_classes(
            scalar["trajectory"],
            scalar["scored_class_indices"],
            active_indices,
            source=f"scalar {split}",
        )
    else:
        primary_trajectory = spatial["tokens"].mean(dim=(3, 4))

    aux_evidence_run = section.get(
        f"{split}_aux_evidence_run",
        section.get("aux_evidence_run"),
    )
    include_auxiliary_scalar = (
        bool(aux_evidence_run)
        if include_auxiliary_scalar_config is None
        else bool(include_auxiliary_scalar_config)
    )
    confounder_tokens = None
    aux_evidence_shape = None
    aux_condition_noise_mode = None
    aux_trajectory_mode = None
    auxiliary_trajectory = None
    if aux_evidence_run:
        aux_config = copy.deepcopy(config)
        aux_semantic = dict(get_section(aux_config, "semantic_harmony"))
        aux_semantic["evidence_run"] = aux_evidence_run
        aux_semantic[f"{split}_evidence_run"] = aux_evidence_run
        if "aux_matched_noise_decomposition" in section:
            aux_semantic["matched_noise_decomposition"] = {
                "enabled": bool(section["aux_matched_noise_decomposition"]),
                "axes": ["semantic_view", "matched_noise_chain"],
            }
        aux_config["semantic_harmony"] = aux_semantic
        auxiliary = _load_aligned_split(aux_config, split)
        auxiliary_bank = auxiliary.get("evidence_bank")
        if torch.is_tensor(auxiliary_bank):
            aux_evidence_shape = list(auxiliary_bank.shape)
        aux_condition_noise_mode = auxiliary.get("condition_noise_mode")
        aux_trajectory_mode = auxiliary.get("trajectory_mode")
        if auxiliary["image_ids"] != spatial["image_ids"]:
            raise ValueError(f"auxiliary and spatial image ids differ for split={split}")
        if not torch.equal(auxiliary["labels"].bool(), spatial["labels"].bool()):
            raise ValueError(f"auxiliary and spatial labels differ for split={split}")
        if not set(active_indices).issubset(auxiliary["scored_class_indices"]):
            raise ValueError(f"auxiliary evidence does not cover active classes for split={split}")
        auxiliary_trajectory = _select_scored_classes(
            auxiliary["trajectory"],
            auxiliary["scored_class_indices"],
            active_indices,
            source=f"auxiliary {split}",
        )
        if auxiliary.get("evidence_bank") is not None:
            auxiliary_bank = _select_scored_classes(
                auxiliary["evidence_bank"],
                auxiliary["scored_class_indices"],
                active_indices,
                source=f"auxiliary confounder set {split}",
            )
            confounder_tokens = auxiliary_bank.permute(
                0, 1, 3, 2, 4, 5
            ).contiguous()
        if primary_trajectory.shape[:3] != auxiliary_trajectory.shape[:3]:
            raise ValueError(
                f"global/local trajectory mismatch for split={split}: "
                f"{tuple(primary_trajectory.shape)} vs {tuple(auxiliary_trajectory.shape)}"
            )

    trajectory_parts = []
    scalar_components = []
    if include_primary_scalar:
        trajectory_parts.append(primary_trajectory)
        scalar_components.append("primary")
    if include_auxiliary_scalar:
        if auxiliary_trajectory is None:
            raise ValueError(
                "include_auxiliary_scalar=true requires semantic_spatial_harmony.aux_evidence_run"
            )
        trajectory_parts.append(auxiliary_trajectory)
        scalar_components.append("auxiliary")
    if not trajectory_parts:
        raise ValueError("at least one scalar evidence component must be enabled")
    trajectory = (
        trajectory_parts[0]
        if len(trajectory_parts) == 1
        else torch.cat(trajectory_parts, dim=-1)
    )

    if visual_source == "cached":
        assert scalar is not None
        full_visual_logits = scalar["visual_logits"]
    else:
        full_visual_logits = spatial["visual_logits"]
        if full_visual_logits is None:
            raise ValueError(
                f"visual_source=spatial_cache but aligned logits are absent for split={split}"
            )

    labels = spatial["labels"]
    class_names = spatial["class_names"]
    class_split = spatial["class_split"]
    class_counts = spatial["class_counts"]
    if scalar is not None:
        class_names = class_names or scalar["class_names"]
        class_split = class_split or scalar["class_split"]
        class_counts = class_counts or scalar["class_counts"]
    return {
        "trajectory": trajectory,
        "visual_logits": full_visual_logits,
        "labels": labels,
        "image_ids": spatial["image_ids"],
        "class_names": class_names,
        "class_split": class_split,
        "class_counts": class_counts,
        "model_trajectory": trajectory,
        "model_visual_logits": full_visual_logits[:, active_indices],
        "model_labels": labels[:, active_indices],
        "model_visual_attention": spatial["visual_attention"],
        "model_confounder_tokens": confounder_tokens,
        "spatial_tokens": spatial["tokens"],
        "spatial_manifest": spatial["manifest"],
        "scored_class_indices": active_indices,
        "scalar_source": scalar_source,
        "visual_source": visual_source,
        "aux_evidence_run": str(aux_evidence_run) if aux_evidence_run else None,
        "aux_evidence_shape": aux_evidence_shape,
        "aux_condition_noise_mode": aux_condition_noise_mode,
        "aux_trajectory_mode": aux_trajectory_mode,
        "scalar_components": scalar_components,
        "scalar_component_dims": [
            int(part.shape[-1]) for part in trajectory_parts
        ],
    }


@torch.no_grad()
def _predict(
    model: SpatialSemanticHarmonyPosterior,
    payload: dict[str, Any],
    class_text: torch.Tensor,
    batch_size: int,
    device: torch.device,
    candidate_mask: torch.Tensor | None = None,
    use_confounder_set: bool = False,
) -> dict[str, torch.Tensor]:
    model.eval()
    tensors = [
        payload["model_trajectory"],
        payload["spatial_tokens"],
        payload["model_visual_logits"],
    ]
    if use_confounder_set:
        confounder_tokens = payload.get("model_confounder_tokens")
        if confounder_tokens is None:
            raise ValueError("confounder-set inference requested without cached tokens")
        tensors.append(confounder_tokens)
    has_visual_attention = payload.get("model_visual_attention") is not None
    if has_visual_attention:
        tensors.append(payload["model_visual_attention"])
    loader = DataLoader(
        TensorDataset(*tensors),
        batch_size=batch_size,
        shuffle=False,
    )
    active_indices = payload["scored_class_indices"]
    text = class_text[active_indices].to(device)
    collected: dict[str, list[torch.Tensor]] = {}
    for batch in loader:
        scalar, spatial, visual_logits = batch[:3]
        offset = 3
        confounder_tokens = None
        if use_confounder_set:
            confounder_tokens = batch[offset].to(device)
            offset += 1
        visual_attention = batch[offset].to(device) if has_visual_attention else None
        output = model(
            scalar.to(device),
            spatial.to(device),
            visual_logits.to(device),
            text,
            visual_attention=visual_attention,
            candidate_mask=candidate_mask,
            confounder_tokens=confounder_tokens,
        )
        for key in (
            "diffusion_logits",
            "fused_logits",
            "timestep_logits",
            "gate",
            "reliability",
            "time_weights",
            "level_weights",
        ):
            collected.setdefault(key, []).append(output[key].detach().cpu())
        if output.get("source_weights") is not None:
            collected.setdefault("source_weights", []).append(
                output["source_weights"].detach().cpu()
            )
        if output.get("confounder_weights") is not None:
            collected.setdefault("confounder_weights", []).append(
                output["confounder_weights"].detach().cpu()
            )
    compact = {key: torch.cat(values, dim=0) for key, values in collected.items()}
    full_fused = payload["visual_logits"].float().clone()
    full_fused[:, active_indices] = compact["fused_logits"]
    full_diffusion = torch.zeros_like(payload["visual_logits"].float())
    full_diffusion[:, active_indices] = compact["diffusion_logits"]
    compact["fused_logits"] = full_fused
    compact["diffusion_logits"] = full_diffusion
    return compact


def _harmonic_diagnostics(
    timestep_logits: torch.Tensor,
    labels: torch.Tensor,
) -> dict[str, Any]:
    """Describe final-posterior consistency without claiming Bayes calibration."""

    if timestep_logits.ndim != 3:
        raise ValueError("timestep logits must be [N,C,T]")
    if labels.shape != timestep_logits.shape[:2]:
        raise ValueError("harmonic labels must align with timestep logits on N,C")
    probabilities = torch.sigmoid(timestep_logits.float())
    targets = labels.float().unsqueeze(-1)
    brier_by_timestep = ((probabilities - targets) ** 2).mean(dim=(0, 1))
    positive = labels.bool()
    negative = ~positive

    def conditional_mean(mask: torch.Tensor) -> list[float]:
        selected = probabilities[mask]
        if selected.numel() == 0:
            return [float("nan")] * int(probabilities.shape[-1])
        return [float(value) for value in selected.mean(dim=0)]

    if probabilities.shape[-1] < 2:
        adjacent_mse: list[float] = []
        mean_adjacent_mse = 0.0
    else:
        squared_delta = (probabilities[..., 1:] - probabilities[..., :-1]) ** 2
        adjacent_mse = [float(value) for value in squared_delta.mean(dim=(0, 1))]
        mean_adjacent_mse = float(squared_delta.mean())
    return {
        "adjacent_probability_mse": mean_adjacent_mse,
        "adjacent_probability_mse_by_transition": adjacent_mse,
        "brier_by_timestep": [float(value) for value in brier_by_timestep],
        "positive_probability_by_timestep": conditional_mean(positive),
        "negative_probability_by_timestep": conditional_mean(negative),
        "num_timesteps": int(probabilities.shape[-1]),
        "interpretation": (
            "final-posterior adjacent consistency and label calibration diagnostic; "
            "not a proof that logits equal Bayes posteriors"
        ),
    }


def _best_shared_global_alpha_tail(
    baseline_logits: torch.Tensor,
    diffusion_logits: torch.Tensor,
    labels: torch.Tensor,
    tail_indices: list[int],
    alphas: list[float],
) -> tuple[float, float]:
    if not tail_indices or not alphas:
        raise ValueError("tail_indices and shared global alphas must be non-empty")
    index = torch.as_tensor(tail_indices, dtype=torch.long)
    base = baseline_logits.float().index_select(1, index)
    residual = diffusion_logits.float().index_select(1, index)
    truth = labels.bool().index_select(1, index)
    alpha = torch.as_tensor(alphas, dtype=base.dtype).view(-1, 1, 1)
    scores = base.unsqueeze(0) + alpha * residual.unsqueeze(0)
    truth_batch = truth.unsqueeze(0).expand(scores.shape[0], -1, -1)
    order = torch.argsort(-scores, dim=1)
    sorted_true = torch.gather(truth_batch, 1, order).float()
    true_positives = sorted_true.cumsum(dim=1)
    ranks = torch.arange(
        1,
        scores.shape[1] + 1,
        dtype=torch.float32,
    ).view(1, -1, 1)
    precision = true_positives / ranks
    positives = truth.float().sum(dim=0).clamp_min(1.0)
    mean_ap = (
        (precision * sorted_true).sum(dim=1) / positives.view(1, -1)
    ).mean(dim=1)
    best = int(torch.argmax(mean_ap).item())
    return float(mean_ap[best].item()), float(alphas[best])


def _best_shared_nonlinear_alpha_tail(
    baseline_logits: torch.Tensor,
    diffusion_logits: torch.Tensor,
    fused_logits: torch.Tensor,
    labels: torch.Tensor,
    tail_indices: list[int],
    alphas: list[float],
    *,
    base_clip: float,
    learned_beta: float,
    negative_scale: float,
    underactivation_tau: float,
    underactivation_temperature: float,
) -> tuple[float, float]:
    if base_clip <= 0.0:
        raise ValueError("shared nonlinear base_clip must be positive")
    if learned_beta < 0.0:
        raise ValueError("shared nonlinear learned_beta must be non-negative")
    if negative_scale < 0.0:
        raise ValueError("shared nonlinear negative_scale must be non-negative")
    if underactivation_temperature <= 0.0:
        raise ValueError(
            "shared nonlinear underactivation_temperature must be positive"
        )
    index = torch.as_tensor(tail_indices, dtype=torch.long)
    raw_base = baseline_logits.float().index_select(1, index)
    diffusion = diffusion_logits.float().index_select(1, index)
    learned_residual = (
        fused_logits.float() - baseline_logits.float()
    ).index_select(1, index)
    signal = (diffusion + learned_beta * learned_residual) / (1.0 + learned_beta)
    signal = signal.clamp_min(0.0) + negative_scale * signal.clamp_max(0.0)
    gate = torch.sigmoid(
        (underactivation_tau - raw_base) / underactivation_temperature
    )
    correction = signal * gate
    return _best_shared_global_alpha_tail(
        raw_base.clamp(-base_clip, base_clip),
        correction,
        labels.index_select(1, index),
        list(range(len(tail_indices))),
        alphas,
    )


def _best_shared_v66_alpha_tail(
    baseline_logits: torch.Tensor,
    diffusion_logits: torch.Tensor,
    fused_logits: torch.Tensor,
    reliability: torch.Tensor,
    cached_gate: torch.Tensor,
    timestep_logits: torch.Tensor,
    labels: torch.Tensor,
    tail_indices: list[int],
    alphas: list[float],
    *,
    base_clip: float,
    base_clip_mix: float,
    learned_mix: float,
    negative_scale: float,
    signal_power: float,
    signal_clip: float,
    gate_tau: float,
    gate_temperature: float,
    gate_power: float,
    reliability_power: float,
    time_mix: list[float],
    cached_gate_power: float,
) -> tuple[float, float]:
    """Select one shared alpha with the frozen V66 calibration equation."""
    if len(time_mix) != int(timestep_logits.shape[-1]):
        raise ValueError("checkpoint V66 time_mix must match timestep logits")
    index = torch.as_tensor(tail_indices, dtype=torch.long)
    base = baseline_logits.float().index_select(1, index)
    diffusion = diffusion_logits.float().index_select(1, index)
    learned = (
        fused_logits.float() - baseline_logits.float()
    ).index_select(1, index)
    calibrated_base = (
        (1.0 - base_clip_mix) * base
        + base_clip_mix * base.clamp(-base_clip, base_clip)
    )
    primary = (diffusion + learned_mix * learned) / (1.0 + learned_mix)
    weights = torch.as_tensor(
        time_mix,
        dtype=timestep_logits.dtype,
        device=timestep_logits.device,
    )
    auxiliary = torch.einsum("t,nct->nc", weights, timestep_logits.float())
    signal = (primary + auxiliary) / (1.0 + weights.abs().sum())
    signal = signal.clamp_min(0.0) + negative_scale * signal.clamp_max(0.0)
    signal = signal.sign() * signal.abs().clamp_min(1.0e-8).pow(signal_power)
    signal = signal_clip * torch.tanh(signal / signal_clip)
    underactivation = torch.sigmoid(
        (gate_tau - base) / max(gate_temperature, 1.0e-4)
    ).pow(gate_power)
    reliability_gate = reliability.float().clamp_min(1.0e-6).pow(
        reliability_power
    )
    cached_reliability = cached_gate.float().clamp_min(1.0e-6).pow(
        cached_gate_power
    )
    correction = (
        underactivation * reliability_gate * cached_reliability * signal
    )
    return _best_shared_global_alpha_tail(
        calibrated_base,
        correction,
        labels.index_select(1, index),
        list(range(len(tail_indices))),
        alphas,
    )


def run(config: str | Path | dict[str, Any]) -> dict[str, Any]:
    cfg = load_config(config)
    section = get_section(cfg, "semantic_spatial_harmony")
    semantic_section = get_section(cfg, "semantic_harmony")
    prompt_reliability = semantic_section.get("prompt_reliability", {})
    if not isinstance(prompt_reliability, dict):
        prompt_reliability = {}
    if not section:
        raise ValueError("semantic_spatial_harmony config section is required")
    external_gate = _require_external_gate(section)
    set_seed(int(cfg.get("seed", 42)))
    device = torch.device(str(cfg.get("device", "cuda")) if torch.cuda.is_available() else "cpu")
    dirs = stage_dirs(cfg["output_dir"])

    train = _aligned_payload(cfg, "train")
    val = _aligned_payload(cfg, "val")
    if train["class_names"] != val["class_names"]:
        raise ValueError("train and validation class names differ")
    class_split = train["class_split"]
    if not class_split:
        raise ValueError("dataset-provided class_split is required")
    input_control = _apply_evidence_input_control(
        train,
        val,
        mode=str(section.get("evidence_input_control", "none")),
        seed=int(section.get("evidence_input_control_seed", 1729)),
    )
    class_text = _class_text_features(cfg, train["class_names"], device, dirs["root"])
    use_confounder_set = bool(section.get("use_confounder_set", False))
    train_confounder_tokens = train.get("model_confounder_tokens")
    val_confounder_tokens = val.get("model_confounder_tokens")
    if use_confounder_set and (
        train_confounder_tokens is None or val_confounder_tokens is None
    ):
        raise ValueError("confounder-set inference requires train and validation auxiliary evidence")
    confounder_dim = (
        int(train_confounder_tokens.shape[-1])
        if use_confounder_set and train_confounder_tokens is not None
        else 0
    )
    if (
        use_confounder_set
        and val_confounder_tokens is not None
        and int(val_confounder_tokens.shape[-1]) != confounder_dim
    ):
        raise ValueError("train and validation confounder evidence dimensions differ")

    model = SpatialSemanticHarmonyPosterior(
        scalar_dim=int(train["model_trajectory"].shape[-1]),
        spatial_dim=int(train["spatial_tokens"].shape[-1]),
        text_dim=int(class_text.shape[-1]),
        num_levels=int(train["spatial_tokens"].shape[3]),
        hidden_dim=int(section.get("hidden_dim", 128)),
        dropout=float(section.get("dropout", 0.1)),
        underactivation_temperature=float(
            section.get("underactivation_temperature", 1.0)
        ),
        max_residual=float(section.get("max_residual", 6.0)),
        reliability_mode=str(section.get("reliability_mode", "learned")),
        consistency_scale=float(section.get("consistency_scale", 6.0)),
        use_energy_prior=bool(section.get("use_energy_prior", False)),
        energy_feature_start=int(section.get("energy_feature_start", 8)),
        energy_feature_end=int(section.get("energy_feature_end", 16)),
        energy_prior_init=float(section.get("energy_prior_init", 1.0)),
        use_visual_attention_prior=bool(
            section.get("use_visual_attention_prior", False)
        ),
        visual_prior_init=float(section.get("visual_prior_init", 1.0)),
        use_diffusion_contrast_prior=bool(
            section.get("use_diffusion_contrast_prior", False)
        ),
        diffusion_contrast_feature_index=int(
            section.get("diffusion_contrast_feature_index", 32)
        ),
        diffusion_contrast_prior_init=float(
            section.get("diffusion_contrast_prior_init", 1.0)
        ),
        pairwise_enabled=bool(section.get("pairwise_enabled", False)),
        pair_dim=int(section.get("pair_dim", 32)),
        mean_field_iterations=int(section.get("mean_field_iterations", 3)),
        use_confounder_set=use_confounder_set,
        confounder_dim=confounder_dim,
        source_router_enabled=bool(section.get("source_router_enabled", False)),
        scalar_source_dims=section.get("scalar_source_dims"),
        source_router_temperature=float(
            section.get("source_router_temperature", 1.0)
        ),
        source_router_summary=str(section.get("source_router_summary", "semantic")),
        fusion_mode=str(section.get("fusion_mode", "underactivation_residual")),
        spatial_state_enabled=bool(section.get("spatial_state_enabled", True)),
    ).to(device)
    ema_decay = float(section.get("ema_harmonic_decay", 0.0))
    if not 0.0 <= ema_decay < 1.0:
        raise ValueError("ema_harmonic_decay must be in [0,1)")
    harmonic_teacher = None
    if ema_decay > 0.0 and float(section.get("harmonic_loss_weight", 0.05)) > 0.0:
        harmonic_teacher = copy.deepcopy(model).eval()
        for parameter in harmonic_teacher.parameters():
            parameter.requires_grad_(False)
    learning_rate = float(section.get("lr", 5e-4))
    optimizer_beta1 = float(section.get("optimizer_beta1", 0.9))
    optimizer_beta2 = float(section.get("optimizer_beta2", 0.999))
    optimizer_eps = float(section.get("optimizer_eps", 1e-8))
    if not 0.0 <= optimizer_beta1 < 1.0:
        raise ValueError("optimizer_beta1 must be in [0,1)")
    if not 0.0 <= optimizer_beta2 < 1.0:
        raise ValueError("optimizer_beta2 must be in [0,1)")
    if optimizer_eps <= 0.0:
        raise ValueError("optimizer_eps must be positive")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=float(section.get("weight_decay", 1e-4)),
        betas=(optimizer_beta1, optimizer_beta2),
        eps=optimizer_eps,
        amsgrad=bool(section.get("optimizer_amsgrad", False)),
    )
    epochs = int(section.get("epochs", 300))
    lr_scheduler_name = str(section.get("lr_scheduler", "constant")).lower()
    if lr_scheduler_name not in {"constant", "none", "cosine"}:
        raise ValueError("lr_scheduler must be constant, none, or cosine")
    lr_warmup_epochs = int(section.get("lr_warmup_epochs", 0))
    min_lr_ratio = float(section.get("min_lr_ratio", 0.05))
    lr_scheduler = None
    if lr_scheduler_name == "cosine":
        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda index: _cosine_lr_factor(
                index,
                epochs,
                lr_warmup_epochs,
                min_lr_ratio,
            ),
        )
    batch_size = int(section.get("batch_size", 16))
    eval_every = max(1, int(section.get("eval_every", 5)))
    patience = int(section.get("patience", 80))
    diffusion_weight = float(section.get("diffusion_loss_weight", 0.75))
    harmonic_weight = float(section.get("harmonic_loss_weight", 0.05))
    ranking_weight = float(section.get("ranking_loss_weight", 0.25))
    sparsity_weight = float(section.get("sparsity_loss_weight", 0.0))
    positive_weight = _positive_weights(
        train["model_labels"],
        float(section.get("positive_weight_cap", 12.0)),
        float(section.get("positive_weight_power", 0.5)),
    ).to(device)
    loss_type = str(section.get("loss", "bce"))
    loss_options = {
        "gamma_pos": float(section.get("gamma_pos", 0.0)),
        "gamma_neg": float(section.get("gamma_neg", 4.0)),
        "clip": float(section.get("loss_clip", 0.05)),
        "focal_gamma": float(section.get("focal_gamma", 2.0)),
        "db_neg_scale": float(section.get("db_neg_scale", 2.0)),
        "db_neg_margin": float(section.get("db_neg_margin", 0.05)),
    }
    train_tensors = [
        train["model_trajectory"],
        train["spatial_tokens"],
        train["model_visual_logits"],
        train["model_labels"],
    ]
    if use_confounder_set:
        assert train_confounder_tokens is not None
        train_tensors.append(train_confounder_tokens)
    has_train_visual_attention = train.get("model_visual_attention") is not None
    if has_train_visual_attention:
        train_tensors.append(train["model_visual_attention"])
    train_loader = DataLoader(
        TensorDataset(*train_tensors),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    train_class_indices, train_class_positions = _posterior_train_positions(
        train["scored_class_indices"],
        section.get("posterior_train_class_indices"),
    )
    train_position_index = torch.as_tensor(
        train_class_positions,
        dtype=torch.long,
        device=device,
    )
    text = class_text[train_class_indices].to(device)
    def active_candidate_mask(indices: list[int]) -> torch.Tensor:
        index = torch.as_tensor(indices, dtype=torch.long)
        active_train_labels = train["labels"].index_select(1, index)
        return build_sparse_candidate_mask(
            active_train_labels,
            top_k=int(section.get("pairwise_top_k", 3)),
            min_cooccurrence=int(section.get("pairwise_min_cooccurrence", 2)),
        ).to(device)

    train_candidate_mask = active_candidate_mask(train_class_indices)
    val_candidate_mask = active_candidate_mask(val["scored_class_indices"])
    checkpoint_selection = str(
        section.get("checkpoint_selection", "aggregate_val_tail")
    ).lower()
    if checkpoint_selection not in {
        "aggregate_val_tail",
        "aggregate_val_diffusion_tail",
        "aggregate_val_global_alpha_tail",
        "aggregate_val_shared_nonlinear_tail",
        "aggregate_val_shared_v66_tail",
        "fixed_epoch",
    }:
        raise ValueError(
            "checkpoint_selection must be aggregate_val_tail, "
            "aggregate_val_diffusion_tail, aggregate_val_global_alpha_tail, "
            "aggregate_val_shared_nonlinear_tail, "
            "aggregate_val_shared_v66_tail, or fixed_epoch"
        )
    fixed_checkpoint_epoch = int(
        section.get("fixed_checkpoint_epoch", epochs)
    )
    if checkpoint_selection == "fixed_epoch" and not (
        1 <= fixed_checkpoint_epoch <= epochs
    ):
        raise ValueError("fixed_checkpoint_epoch must be within [1, epochs]")
    best_tail = -1.0
    best_selection_score = -1.0
    best_epoch = 0
    evaluations_without_improvement = 0
    history: list[dict[str, Any]] = []
    checkpoint_path = dirs["checkpoints"] / "semantic_spatial_harmony_best.pt"
    checkpoint_global_alphas = [
        float(value)
        for value in section.get(
            "checkpoint_global_alphas",
            [index * 0.01 for index in range(81)],
        )
    ]
    checkpoint_shared_nonlinear = {
        "base_clip": float(section.get("checkpoint_shared_base_clip", 1.0)),
        "learned_beta": float(section.get("checkpoint_shared_learned_beta", 0.25)),
        "negative_scale": float(
            section.get("checkpoint_shared_negative_scale", 1.5)
        ),
        "underactivation_tau": float(
            section.get("checkpoint_shared_underactivation_tau", 1.0)
        ),
        "underactivation_temperature": float(
            section.get("checkpoint_shared_underactivation_temperature", 0.5)
        ),
    }
    checkpoint_shared_v66 = {
        "base_clip": float(section.get("checkpoint_v66_base_clip", 0.8625)),
        "base_clip_mix": float(section.get("checkpoint_v66_base_clip_mix", 0.65)),
        "learned_mix": float(section.get("checkpoint_v66_learned_mix", 0.58)),
        "negative_scale": float(section.get("checkpoint_v66_negative_scale", 1.833333)),
        "signal_power": float(section.get("checkpoint_v66_signal_power", 0.8875)),
        "signal_clip": float(section.get("checkpoint_v66_signal_clip", 20.0)),
        "gate_tau": float(section.get("checkpoint_v66_gate_tau", -0.09)),
        "gate_temperature": float(section.get("checkpoint_v66_gate_temperature", 0.0125)),
        "gate_power": float(section.get("checkpoint_v66_gate_power", 0.06)),
        "reliability_power": float(section.get("checkpoint_v66_reliability_power", 0.16)),
        "time_mix": [
            float(value)
            for value in section.get("checkpoint_v66_time_mix", [0.05, 0.20, 0.155])
        ],
        "cached_gate_power": float(section.get("checkpoint_v66_cached_gate_power", 0.0)),
    }
    screening_prune_min_epoch = int(section.get("screening_prune_min_epoch", 0))
    screening_prune_below_raw = section.get("screening_prune_below")
    screening_prune_below = (
        None
        if screening_prune_below_raw is None
        else float(screening_prune_below_raw)
    )

    for epoch in range(1, epochs + 1):
        epoch_lr = float(optimizer.param_groups[0]["lr"])
        model.train()
        total_loss = 0.0
        samples = 0
        for batch in train_loader:
            scalar, spatial, visual_logits, labels = batch[:4]
            offset = 4
            confounder_tokens = None
            if use_confounder_set:
                confounder_tokens = batch[offset].to(device)
                offset += 1
            visual_attention = batch[offset].to(device) if has_train_visual_attention else None
            scalar = scalar.to(device)
            spatial = spatial.to(device)
            visual_logits = visual_logits.to(device)
            labels = labels.to(device)
            scalar = scalar.index_select(1, train_position_index)
            spatial = spatial.index_select(1, train_position_index)
            visual_logits = visual_logits.index_select(1, train_position_index)
            labels = labels.index_select(1, train_position_index)
            if confounder_tokens is not None:
                confounder_tokens = confounder_tokens.index_select(
                    1, train_position_index
                )
            if visual_attention is not None:
                visual_attention = visual_attention.index_select(
                    1, train_position_index
                )
            output = model(
                scalar,
                spatial,
                visual_logits,
                text,
                visual_attention=visual_attention,
                candidate_mask=train_candidate_mask,
                confounder_tokens=confounder_tokens,
            )
            fused_loss = multilabel_loss_with_logits(
                output["fused_logits"],
                labels,
                loss_type=loss_type,
                positive_weight=positive_weight.index_select(
                    0, train_position_index
                ),
                **loss_options,
            )
            diffusion_loss = multilabel_loss_with_logits(
                output["diffusion_logits"],
                labels,
                loss_type=loss_type,
                positive_weight=positive_weight.index_select(
                    0, train_position_index
                ),
                **loss_options,
            )
            if harmonic_teacher is not None and epoch >= int(
                section.get("ema_harmonic_start_epoch", 1)
            ):
                with torch.no_grad():
                    teacher_output = harmonic_teacher(
                        scalar,
                        spatial,
                        visual_logits,
                        text,
                        visual_attention=visual_attention,
                        candidate_mask=train_candidate_mask,
                        confounder_tokens=confounder_tokens,
                    )
                if output["timestep_logits"].shape[-1] < 2:
                    harmonic = output["timestep_logits"].new_tensor(0.0)
                else:
                    harmonic = F.mse_loss(
                        torch.sigmoid(output["timestep_logits"][..., 1:]),
                        torch.sigmoid(
                            teacher_output["timestep_logits"][..., :-1]
                        ),
                    )
            else:
                harmonic = model.harmonic_loss(output["timestep_logits"])
            ranking = 0.5 * (
                model.ranking_loss(output["diffusion_logits"], labels)
                + model.ranking_loss(output["fused_logits"], labels)
            )
            sparsity = model.sparsity_loss(text, train_candidate_mask)
            loss = (
                fused_loss
                + diffusion_weight * diffusion_loss
                + harmonic_weight * harmonic
                + ranking_weight * ranking
                + sparsity_weight * sparsity
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(section.get("grad_clip", 5.0))
            )
            optimizer.step()
            if harmonic_teacher is not None:
                with torch.no_grad():
                    for teacher_parameter, student_parameter in zip(
                        harmonic_teacher.parameters(),
                        model.parameters(),
                    ):
                        teacher_parameter.mul_(ema_decay).add_(
                            student_parameter.detach(),
                            alpha=1.0 - ema_decay,
                        )
            total_loss += float(loss.item()) * int(labels.shape[0])
            samples += int(labels.shape[0])

        if lr_scheduler is not None:
            lr_scheduler.step()

        if epoch % eval_every != 0 and epoch != epochs:
            continue
        outputs = _predict(
            model,
            val,
            class_text,
            batch_size * 2,
            device,
            candidate_mask=val_candidate_mask,
            use_confounder_set=use_confounder_set,
        )
        fused = _metrics(outputs["fused_logits"], val["labels"], class_split)
        diffusion = _metrics(outputs["diffusion_logits"], val["labels"], class_split)
        calibrated_tail, calibrated_alpha = _best_shared_global_alpha_tail(
            val["visual_logits"],
            outputs["diffusion_logits"],
            val["labels"],
            [int(value) for value in class_split.get("tail", [])],
            checkpoint_global_alphas,
        )
        nonlinear_tail, nonlinear_alpha = _best_shared_nonlinear_alpha_tail(
            val["visual_logits"],
            outputs["diffusion_logits"],
            outputs["fused_logits"],
            val["labels"],
            [int(value) for value in class_split.get("tail", [])],
            checkpoint_global_alphas,
            **checkpoint_shared_nonlinear,
        )
        if checkpoint_selection == "aggregate_val_shared_v66_tail":
            v66_tail, v66_alpha = _best_shared_v66_alpha_tail(
                val["visual_logits"],
                outputs["diffusion_logits"],
                outputs["fused_logits"],
                outputs["reliability"],
                outputs["gate"],
                outputs["timestep_logits"],
                val["labels"],
                [int(value) for value in class_split.get("tail", [])],
                checkpoint_global_alphas,
                **checkpoint_shared_v66,
            )
        else:
            v66_tail, v66_alpha = -1.0, 0.0
        record = {
            "epoch": epoch,
            "lr": epoch_lr,
            "loss": total_loss / max(samples, 1),
            "fused_mAP": fused["mAP"],
            "fused_tail_AP": fused["tail_AP"],
            "diffusion_mAP": diffusion["mAP"],
            "diffusion_tail_AP": diffusion["tail_AP"],
            "global_alpha_tail_AP": calibrated_tail,
            "global_alpha": calibrated_alpha,
            "shared_nonlinear_tail_AP": nonlinear_tail,
            "shared_nonlinear_alpha": nonlinear_alpha,
            "shared_v66_tail_AP": v66_tail,
            "shared_v66_alpha": v66_alpha,
            "mean_gate": float(outputs["gate"].mean()),
            "mean_reliability": float(outputs["reliability"].mean()),
            "visual_prior_strength": (
                float(torch.nn.functional.softplus(model.log_visual_prior).detach().cpu())
                if model.log_visual_prior is not None
                else 0.0
            ),
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        if checkpoint_selection == "aggregate_val_diffusion_tail":
            selection_score = float(diffusion["tail_AP"])
        elif checkpoint_selection == "aggregate_val_global_alpha_tail":
            selection_score = calibrated_tail
        elif checkpoint_selection == "aggregate_val_shared_nonlinear_tail":
            selection_score = nonlinear_tail
        elif checkpoint_selection == "aggregate_val_shared_v66_tail":
            selection_score = v66_tail
        else:
            selection_score = float(fused["tail_AP"])
        should_save = (
            epoch == fixed_checkpoint_epoch
            if checkpoint_selection == "fixed_epoch"
            else selection_score > best_selection_score
        )
        if should_save:
            best_tail = float(fused["tail_AP"])
            best_selection_score = selection_score
            best_epoch = epoch
            evaluations_without_improvement = 0
            torch_save(
                {
                    "model": model.state_dict(),
                    "model_config": {
                        "scalar_dim": model.scalar_dim,
                        "spatial_dim": model.spatial_dim,
                        "text_dim": model.text_dim,
                        "num_levels": model.num_levels,
                        "hidden_dim": model.hidden_dim,
                        "dropout": float(section.get("dropout", 0.1)),
                        "underactivation_temperature": model.underactivation_temperature,
                        "max_residual": model.max_residual,
                        "reliability_mode": model.reliability_mode,
                        "consistency_scale": model.consistency_scale,
                        "use_energy_prior": model.use_energy_prior,
                        "energy_feature_start": model.energy_feature_start,
                        "energy_feature_end": model.energy_feature_end,
                        "energy_prior_init": float(section.get("energy_prior_init", 1.0)),
                        "use_visual_attention_prior": model.use_visual_attention_prior,
                        "visual_prior_init": float(section.get("visual_prior_init", 1.0)),
                        "use_diffusion_contrast_prior": model.use_diffusion_contrast_prior,
                        "diffusion_contrast_feature_index": model.diffusion_contrast_feature_index,
                        "diffusion_contrast_prior_init": float(
                            section.get("diffusion_contrast_prior_init", 1.0)
                        ),
                        "pairwise_enabled": model.pairwise_enabled,
                        "pair_dim": model.pair_dim,
                        "mean_field_iterations": model.mean_field_iterations,
                        "use_confounder_set": model.use_confounder_set,
                        "confounder_dim": model.confounder_dim,
                        "source_router_enabled": model.source_router_enabled,
                        "scalar_source_dims": model.scalar_source_dims,
                        "source_router_temperature": model.source_router_temperature,
                        "source_router_summary": model.source_router_summary,
                        "fusion_mode": model.fusion_mode,
                        "spatial_state_enabled": model.spatial_state_enabled,
                    },
                    "class_names": train["class_names"],
                    "class_split": class_split,
                    "best_epoch": best_epoch,
                    "validation_tail_AP": best_tail,
                    "validation_selection_score": best_selection_score,
                    "validation_shared_global_alpha": calibrated_alpha,
                    "validation_shared_nonlinear_alpha": nonlinear_alpha,
                    "shared_nonlinear_parameters": checkpoint_shared_nonlinear,
                    "shared_v66_parameters": checkpoint_shared_v66,
                    "posterior_train_class_indices": train_class_indices,
                    "checkpoint_selection": checkpoint_selection,
                    "protocol": (
                        (
                            "train labels only; fixed pre-registered epoch; validation "
                            "is diagnostic only; no class-specific validation parameters"
                            if checkpoint_selection == "fixed_epoch"
                            else (
                                "train labels only; aggregate validation diffusion-only "
                                "tail_AP selects epoch; no class-specific validation parameters"
                                if checkpoint_selection
                                == "aggregate_val_diffusion_tail"
                                else (
                                    "train labels only; one shared global alpha and aggregate "
                                    "validation tail_AP select epoch; no class-specific "
                                    "validation parameters"
                                    if checkpoint_selection
                                    == "aggregate_val_global_alpha_tail"
                                    else (
                                        "train labels only; one shared nonlinear calibration and "
                                        "aggregate validation tail_AP select epoch; no "
                                        "class-specific validation parameters"
                                        if checkpoint_selection
                                        == "aggregate_val_shared_nonlinear_tail"
                                        else (
                                            "train labels only; the frozen V66 shared global "
                                            "calibration and aggregate validation tail_AP "
                                            "select epoch; no class-specific validation parameters"
                                            if checkpoint_selection
                                            == "aggregate_val_shared_v66_tail"
                                            else "train labels only; aggregate validation tail_AP "
                                            "selects epoch; no class-specific validation parameters"
                                        )
                                    )
                                )
                            )
                        )
                    ),
                },
                checkpoint_path,
            )
        elif checkpoint_selection.startswith("aggregate_val_"):
            evaluations_without_improvement += 1
        if (
            checkpoint_selection.startswith("aggregate_val_")
            and patience > 0
            and evaluations_without_improvement >= patience
        ):
            print(f"[semantic_spatial_harmony] early_stop epoch={epoch}", flush=True)
            break
        if (
            checkpoint_selection.startswith("aggregate_val_")
            and screening_prune_below is not None
            and epoch >= screening_prune_min_epoch
            and best_selection_score < screening_prune_below
        ):
            print(
                "[semantic_spatial_harmony] screening_prune "
                f"epoch={epoch} best={best_selection_score:.10f} "
                f"threshold={screening_prune_below:.10f}",
                flush=True,
            )
            break

    checkpoint = torch_load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    outputs = _predict(
        model,
        val,
        class_text,
        batch_size * 2,
        device,
        candidate_mask=val_candidate_mask,
        use_confounder_set=use_confounder_set,
    )
    fused_metrics = _metrics(outputs["fused_logits"], val["labels"], class_split)
    diffusion_metrics = _metrics(outputs["diffusion_logits"], val["labels"], class_split)
    baseline_metrics = _metrics(val["visual_logits"], val["labels"], class_split)
    harmonic_diagnostics = _harmonic_diagnostics(
        outputs["timestep_logits"],
        val["model_labels"],
    )
    required_fused_tail = float(section.get("required_fused_val_tail_AP", 0.94))
    required_diffusion_tail = float(section.get("required_diffusion_val_tail_AP", 0.70))
    test_eligible = (
        float(fused_metrics["tail_AP"]) >= required_fused_tail
        and float(diffusion_metrics["tail_AP"]) >= required_diffusion_tail
    )
    validation_outputs = {
            "fused_logits": outputs["fused_logits"].float(),
            "diffusion_logits": outputs["diffusion_logits"].float(),
            "baseline_logits": val["visual_logits"].float(),
            "labels": val["labels"].bool(),
            "image_ids": val["image_ids"],
            "class_names": val["class_names"],
            "class_split": class_split,
            "scored_class_indices": val["scored_class_indices"],
            "gate": outputs["gate"].float(),
            "reliability": outputs["reliability"].float(),
            "time_weights": outputs["time_weights"].float(),
            "timestep_logits": outputs["timestep_logits"].float(),
            "level_weights": outputs["level_weights"].float(),
            "checkpoint": str(checkpoint_path),
            "protocol": "validation diagnostics only; no test selection",
        }
    if outputs.get("confounder_weights") is not None:
        validation_outputs["confounder_weights"] = outputs[
            "confounder_weights"
        ].float()
    if outputs.get("source_weights") is not None:
        validation_outputs["source_weights"] = outputs["source_weights"].float()
    torch_save(
        validation_outputs,
        dirs["features"] / "semantic_spatial_val_outputs.pt",
    )
    summary = {
        "method": str(section.get("method_name", "HARMONY-Semantic-Spatial-C3")),
        "posterior_seed": int(cfg.get("seed", 42)),
        "evidence_group_id": str(cfg.get("evidence_group_id", "default")),
        "split": "val",
        "best_epoch": best_epoch,
        "class_names": train["class_names"],
        "class_split": class_split,
        "scored_class_indices": val["scored_class_indices"],
        "posterior_train_class_indices": train_class_indices,
        "checkpoint_selection": checkpoint_selection,
        "fixed_checkpoint_epoch": (
            fixed_checkpoint_epoch if checkpoint_selection == "fixed_epoch" else None
        ),
        "fused": fused_metrics,
        "diffusion_only": diffusion_metrics,
        "baseline": baseline_metrics,
        "tail_gain_over_baseline": fused_metrics["tail_AP"] - baseline_metrics["tail_AP"],
        "mAP_gain_over_baseline": fused_metrics["mAP"] - baseline_metrics["mAP"],
        "uses_strong_base": False,
        "uses_test_labels": False,
        "manual_class_selection": False,
        "class_specific_validation_parameters": False,
        "visual_role": (
            "weak baseline boundary and spatial proposal only"
            if model.use_visual_attention_prior
            else "weak baseline boundary only"
        ),
        "diffusion_role": "sole learned correction evidence",
        "evidence_input_control": input_control,
        "required_external_gate": external_gate,
        "fusion_mode": model.fusion_mode,
        "prompt_marginalization": {
            "config": prompt_reliability,
            "sample_adaptive": bool(prompt_reliability.get("enabled", False)),
            "uses_labels": False,
            "uses_validation_selection": False,
        },
        "matched_noise_uncertainty": {
            "enabled_for_auxiliary_evidence": bool(
                section.get("aux_matched_noise_decomposition", False)
            ),
            "decomposition": ["semantic_view_std", "matched_noise_chain_std"],
            "aggregation": "class-shared permutation-invariant moments",
            "uses_labels": False,
            "uses_validation_selection": False,
        },
        "confounder_set_inference": {
            "enabled": model.use_confounder_set,
            "aggregation": (
                "class-shared permutation-invariant sample-conditioned attention"
                if model.use_confounder_set
                else "fixed symmetric moments"
            ),
            "confounder_dim": model.confounder_dim,
            "uses_validation_selection": False,
        },
        "source_posterior": {
            "enabled": model.source_router_enabled,
            "scalar_source_dims": model.scalar_source_dims,
            "source_count": (
                len(model.scalar_source_dims) + 1
                if model.source_router_enabled
                else 0
            ),
            "aggregation": (
                "class-shared semantic sample-conditioned posterior with "
                f"{model.source_router_summary} sufficient statistics"
                if model.source_router_enabled
                else "fixed joint encoding"
            ),
            "uses_validation_selection": False,
        },
        "structured_posterior": {
            "pairwise_enabled": model.pairwise_enabled,
            "candidate_rule": (
                "symmetric train-only normalized co-occurrence top-k in the "
                "active label space"
            ),
            "pairwise_top_k": int(section.get("pairwise_top_k", 3)),
            "pairwise_min_cooccurrence": int(
                section.get("pairwise_min_cooccurrence", 2)
            ),
            "mean_field_iterations": model.mean_field_iterations,
            "shared_semantic_edge_gate": True,
        },
        "harmonic_protocol": {
            "trajectory_mode": train["spatial_manifest"].get(
                "trajectory_mode", "unspecified"
            ),
            "ema_teacher": harmonic_teacher is not None,
            "ema_decay": ema_decay,
            "direction": "higher-noise student regresses to lower-noise EMA teacher",
        },
        "harmonic_diagnostics": harmonic_diagnostics,
        "diffusion_contrast_prior_strength": (
            float(
                torch.nn.functional.softplus(
                    model.log_diffusion_contrast_prior
                ).detach().cpu()
            )
            if model.log_diffusion_contrast_prior is not None
            else 0.0
        ),
        "scalar_source": train["scalar_source"],
        "scalar_components": train.get(
            "scalar_components",
            ["primary"] + (["auxiliary"] if train.get("aux_evidence_run") else []),
        ),
        "spatial_state_enabled": model.spatial_state_enabled,
        "visual_source": train["visual_source"],
        "aux_evidence_run": train["aux_evidence_run"],
        "aux_evidence_shape": train.get("aux_evidence_shape"),
        "aux_condition_noise_mode": train.get("aux_condition_noise_mode"),
        "aux_trajectory_mode": train.get("aux_trajectory_mode"),
        "visual_prior_strength": (
            float(torch.nn.functional.softplus(model.log_visual_prior).detach().cpu())
            if model.log_visual_prior is not None
            else 0.0
        ),
        "parameter_selection": (
            "one aggregate validation diffusion-only tail_AP selects epoch only"
            if checkpoint_selection == "aggregate_val_diffusion_tail"
            else (
                "one shared global alpha and aggregate validation tail_AP select epoch"
                if checkpoint_selection == "aggregate_val_global_alpha_tail"
                else (
                    "one fixed shared nonlinear calibration and aggregate validation "
                    "tail_AP select epoch"
                    if checkpoint_selection == "aggregate_val_shared_nonlinear_tail"
                    else (
                        "fixed pre-registered epoch; validation diagnostic only"
                        if checkpoint_selection == "fixed_epoch"
                        else "one aggregate validation tail_AP selects epoch only"
                    )
                )
            )
        ),
        "test_gate": {
            "required_fused_val_tail_AP": required_fused_tail,
            "required_diffusion_val_tail_AP": required_diffusion_tail,
            "eligible": test_eligible,
        },
        "checkpoint": str(checkpoint_path),
        "history": history,
    }
    save_json(summary, dirs["logs"] / "semantic_spatial_harmony_val_summary.json")
    print(
        json.dumps(
            {
                "best_epoch": best_epoch,
                "val_mAP": fused_metrics["mAP"],
                "val_tail_AP": fused_metrics["tail_AP"],
                "diffusion_tail_AP": diffusion_metrics["tail_AP"],
                "baseline_tail_AP": baseline_metrics["tail_AP"],
                "test_eligible": test_eligible,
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
