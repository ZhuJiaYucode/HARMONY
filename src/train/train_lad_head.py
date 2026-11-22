from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.models import LADMLCHead, tail_gate_regularization
from src.train.common import feature_source_dirs, output_dirs
from src.utils.config import get_section, load_config
from src.utils.io import save_json, torch_load, torch_save
from src.utils.losses import class_balanced_weights, multilabel_loss_with_logits
from src.utils.memory import autocast_context, get_device
from src.utils.metrics import evaluate_multilabel
from src.utils.seed import set_seed
from src.utils.signals import InterruptState


def lad_diffusion_source_dirs(config: dict[str, Any]) -> dict[str, Path]:
    source_output_dir = get_section(config, "diffusion_features").get("source_output_dir")
    if not source_output_dir:
        return output_dirs(config)
    root = Path(source_output_dir)
    features = root / "features"
    if not features.exists():
        raise FileNotFoundError(f"LAD diffusion feature source not found: {features}")
    return {
        "root": root,
        "checkpoints": root / "checkpoints",
        "features": features,
        "logs": root / "logs",
    }


def lad_score_source_dirs(config: dict[str, Any]) -> dict[str, Path]:
    source_output_dir = get_section(config, "diffusion_score").get("source_output_dir")
    if not source_output_dir:
        return output_dirs(config)
    root = Path(source_output_dir)
    features = root / "features"
    if not features.exists():
        raise FileNotFoundError(f"Diffusion score source not found: {features}")
    return {
        "root": root,
        "checkpoints": root / "checkpoints",
        "features": features,
        "logs": root / "logs",
    }


def raw_lad_score_source_dirs(config: dict[str, Any]) -> dict[str, Path]:
    raw_source_output_dir = get_section(config, "diffusion_score").get("raw_source_output_dir")
    if not raw_source_output_dir:
        return lad_score_source_dirs(config)
    root = Path(raw_source_output_dir)
    features = root / "features"
    if not features.exists():
        raise FileNotFoundError(f"Raw diffusion score source not found: {features}")
    return {
        "root": root,
        "checkpoints": root / "checkpoints",
        "features": features,
        "logs": root / "logs",
    }


def _load_feature_payloads(config: dict[str, Any], split: str) -> tuple[dict[str, Any], dict[str, Any]]:
    visual_dirs = feature_source_dirs(config)
    diffusion_dirs = lad_diffusion_source_dirs(config)
    visual = torch_load(visual_dirs["features"] / f"features_{split}.pt", map_location="cpu")
    diffusion = torch_load(diffusion_dirs["features"] / f"lad_diffusion_features_{split}.pt", map_location="cpu")
    visual_ids = list(visual.get("image_ids", []))
    diffusion_ids = list(diffusion.get("image_ids", []))
    if visual_ids and diffusion_ids and visual_ids != diffusion_ids:
        raise ValueError(f"Visual and LAD diffusion feature image_ids differ for split={split}")
    return visual, diffusion


def load_diffusion_score_split(
    config: dict[str, Any],
    split: str,
    labels: torch.Tensor,
    image_ids: list[str] | None = None,
) -> torch.Tensor | None:
    score_cfg = get_section(config, "diffusion_score")
    if not bool(score_cfg.get("enabled", False)):
        return None
    score_dirs = lad_score_source_dirs(config)
    payload = torch_load(score_dirs["features"] / f"diffusion_scores_{split}.pt", map_location="cpu")
    head_cfg = get_section(config, "lad_head")
    if bool(head_cfg.get("use_evidence_ranker", False)) and payload.get("evidence_bank") is not None:
        scores = payload["evidence_bank"]
    else:
        scores = payload.get("scores", payload.get("raw_scores"))
    if scores is None:
        raise KeyError(f"diffusion_scores_{split}.pt must contain 'evidence_bank', 'scores', or 'raw_scores'")
    score_labels = payload.get("labels")
    if score_labels is not None:
        score_labels = score_labels.float()
        if labels.shape != score_labels.shape or not torch.equal(labels.bool(), score_labels.bool()):
            raise ValueError(f"Diffusion score labels differ for split={split}")
    score_ids = list(payload.get("image_ids", []))
    if image_ids and score_ids and list(image_ids) != score_ids:
        raise ValueError(f"Diffusion score image_ids differ for split={split}")
    head_cfg = get_section(config, "lad_head")
    return _normalise_diffusion_evidence_for_head(scores.float(), str(head_cfg.get("evidence_class_normalize", "none")))


def load_raw_diffusion_score_split(
    config: dict[str, Any],
    split: str,
    labels: torch.Tensor,
    image_ids: list[str] | None = None,
) -> torch.Tensor | None:
    score_cfg = get_section(config, "diffusion_score")
    head_cfg = get_section(config, "lad_head")
    if not bool(score_cfg.get("enabled", False)) or not bool(head_cfg.get("use_raw_score_mixer_branch", False)):
        return None
    score_dirs = raw_lad_score_source_dirs(config)
    payload = torch_load(score_dirs["features"] / f"diffusion_scores_{split}.pt", map_location="cpu")
    scores = payload.get("raw_scores", payload.get("scores"))
    if scores is None:
        return None
    score_labels = payload.get("labels")
    if score_labels is not None:
        score_labels = score_labels.float()
        if labels.shape != score_labels.shape or not torch.equal(labels.bool(), score_labels.bool()):
            raise ValueError(f"Raw diffusion score labels differ for split={split}")
    score_ids = list(payload.get("image_ids", []))
    if image_ids and score_ids and list(image_ids) != score_ids:
        raise ValueError(f"Raw diffusion score image_ids differ for split={split}")
    return scores.float()


def _normalise_diffusion_evidence_for_head(scores: torch.Tensor, mode: str = "none") -> torch.Tensor:
    """Remove per-image prompt response bias from class-conditioned evidence."""
    mode = str(mode or "none").lower()
    if mode in {"none", "false", "off", "0"}:
        return scores
    if scores.ndim < 2:
        raise ValueError(f"diffusion evidence must include a class dimension, got {tuple(scores.shape)}")
    centered = scores - scores.mean(dim=1, keepdim=True)
    if mode in {"class_center", "center", "image_center"}:
        return centered
    if mode in {"class_z", "z", "image_z"}:
        return centered / scores.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)
    if mode in {"class_margin", "top_margin"}:
        reduced = scores
        while reduced.ndim > 2:
            reduced = reduced.mean(dim=-1)
        kth = min(3, reduced.shape[1])
        margin = reduced.topk(kth, dim=1).values[:, -1]
        view_shape = [scores.shape[0], 1] + [1] * (scores.ndim - 2)
        return scores - margin.view(*view_shape)
    raise ValueError(f"Unknown lad_head.evidence_class_normalize mode: {mode}")


def _select_baseline_checkpoint(config: dict[str, Any]) -> Path:
    source_dirs = feature_source_dirs(config)
    best = source_dirs["checkpoints"] / "baseline_best.pt"
    latest = source_dirs["checkpoints"] / "baseline.pt"
    if best.exists():
        return best
    if latest.exists():
        return latest
    raise FileNotFoundError(f"Baseline checkpoint not found under {source_dirs['checkpoints']}")


def _compute_baseline_logits_from_cached_features(config: dict[str, Any], features: torch.Tensor) -> tuple[torch.Tensor, str]:
    checkpoint_path = _select_baseline_checkpoint(config)
    checkpoint = torch_load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint["model"]
    weight = state_dict["classifier.weight"].float()
    bias = state_dict["classifier.bias"].float()
    logits = (features.float() * weight.unsqueeze(0)).sum(dim=-1) + bias.unsqueeze(0)
    return logits, str(checkpoint_path)


def load_lad_split(
    config: dict[str, Any],
    split: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
    visual, diffusion = _load_feature_payloads(config, split)
    labels = visual["labels"].float()
    diffusion_labels = diffusion["labels"].float()
    if labels.shape != diffusion_labels.shape or not torch.equal(labels.bool(), diffusion_labels.bool()):
        raise ValueError(f"Visual and LAD diffusion labels differ for split={split}")
    baseline_logits = visual.get("baseline_logits")
    baseline_source = "feature_cache"
    if baseline_logits is None:
        baseline_logits, baseline_source = _compute_baseline_logits_from_cached_features(config, visual["Z"])
    else:
        baseline_logits = baseline_logits.float()
    metadata = {
        "class_split": visual.get("class_split", diffusion.get("class_split")),
        "class_counts": visual.get("class_counts", diffusion.get("class_counts")),
        "image_ids": visual.get("image_ids", diffusion.get("image_ids")),
        "baseline_logits_source": baseline_source,
    }
    return visual["Z"].float(), diffusion["Fdiff"].float(), baseline_logits.float(), labels, metadata


def resolve_tail_classes(
    labels: torch.Tensor,
    class_split: dict[str, list[int]] | None = None,
    tail_ratio: float = 1 / 3,
) -> list[int]:
    if class_split:
        tail = class_split.get("tail")
        if tail is not None:
            return [int(idx) for idx in tail]
    counts = labels.float().sum(dim=0)
    group = max(1, int(round(labels.shape[1] * float(tail_ratio))))
    return [int(idx) for idx in torch.argsort(counts, descending=False)[:group].tolist()]


def _parse_class_indices(value: Any) -> list[int]:
    if value is None:
        return []
    if isinstance(value, str):
        return [int(item.strip()) for item in value.split(",") if item.strip()]
    if isinstance(value, (list, tuple)):
        return [int(item) for item in value]
    return [int(value)]


def positive_alignment_loss(
    visual_features: torch.Tensor,
    diffusion_features: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    if visual_features.shape != diffusion_features.shape:
        raise ValueError("visual and diffusion features must share the same shape for alignment")
    mask = labels > 0
    if not torch.any(mask):
        return visual_features.new_tensor(0.0)
    visual_norm = F.normalize(visual_features, dim=-1)
    diffusion_norm = F.normalize(diffusion_features, dim=-1)
    cosine = (visual_norm * diffusion_norm).sum(dim=-1)
    return (1.0 - cosine[mask]).mean()


def instance_dependency_contrastive_loss(
    class_features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.2,
) -> torch.Tensor:
    """
    Non-GCN instance-level multi-label dependency loss.

    Pull positive-label class features together within an image and push
    positive-label features away from negative-label features.
    """
    if class_features.ndim != 3:
        raise ValueError(f"class_features must be [B, C, D], got {tuple(class_features.shape)}")

    labels = labels.to(device=class_features.device).float()
    features = F.normalize(class_features.float(), dim=-1)

    temperature = max(float(temperature), 1e-6)
    losses: list[torch.Tensor] = []

    for sample_features, sample_labels in zip(features, labels):
        pos_idx = torch.nonzero(sample_labels > 0, as_tuple=False).flatten()
        neg_idx = torch.nonzero(sample_labels <= 0, as_tuple=False).flatten()

        if pos_idx.numel() < 2 or neg_idx.numel() == 0:
            continue

        sim = sample_features @ sample_features.t()
        sim = sim / temperature

        for anchor in pos_idx:
            other_pos = pos_idx[pos_idx != anchor]
            if other_pos.numel() == 0:
                continue

            pos_scores = sim[anchor, other_pos]
            neg_scores = sim[anchor, neg_idx]

            numerator = torch.logsumexp(pos_scores, dim=0)
            denominator = torch.logsumexp(
                torch.cat([pos_scores, neg_scores], dim=0),
                dim=0,
            )

            losses.append(-(numerator - denominator))

    if not losses:
        return class_features.new_tensor(0.0)

    return torch.stack(losses).mean()


def multilabel_pairwise_ranking_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    class_weights: torch.Tensor | None = None,
    margin: float = 0.2,
    max_negatives: int = 0,
) -> torch.Tensor:
    labels = labels.to(device=logits.device).float()
    logits = logits.float()
    losses: list[torch.Tensor] = []
    for class_idx in range(logits.shape[1]):
        pos = logits[labels[:, class_idx] > 0, class_idx]
        neg = logits[labels[:, class_idx] <= 0, class_idx]
        if pos.numel() == 0 or neg.numel() == 0:
            continue
        if int(max_negatives) > 0 and neg.numel() > int(max_negatives):
            neg = neg.topk(int(max_negatives)).values
        loss = F.relu(float(margin) - pos.unsqueeze(1) + neg.unsqueeze(0)).mean()
        if class_weights is not None:
            loss = loss * class_weights[class_idx].to(device=logits.device, dtype=loss.dtype)
        losses.append(loss)
    if not losses:
        return logits.new_tensor(0.0)
    return torch.stack(losses).mean()


def tail_hard_negative_ranking_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    tail_indices: torch.Tensor | None,
    margin: float = 0.2,
    max_negatives: int = 0,
) -> torch.Tensor:
    """Make frozen-diffusion evidence rank tail positives above hard negatives."""

    if tail_indices is None or tail_indices.numel() == 0:
        return logits.new_tensor(0.0)
    return multilabel_pairwise_ranking_loss(
        logits.index_select(1, tail_indices),
        labels.index_select(1, tail_indices),
        margin=margin,
        max_negatives=max_negatives,
    )


def tail_teacher_guided_ranking_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    teacher_scores: torch.Tensor | None,
    tail_indices: torch.Tensor | None,
    margin: float = 0.2,
    max_negatives: int = 64,
    positive_quantile: float = 0.0,
    teacher_margin: float = 0.0,
) -> torch.Tensor:
    """Use denoised evidence scores as a conservative tail ranking teacher."""

    if teacher_scores is None or tail_indices is None or tail_indices.numel() == 0:
        return logits.new_tensor(0.0)
    labels = labels.to(device=logits.device).float()
    teacher_scores = teacher_scores.to(device=logits.device).float()
    losses: list[torch.Tensor] = []
    for class_idx in tail_indices.tolist():
        class_idx = int(class_idx)
        pos_mask = labels[:, class_idx] > 0
        neg_mask = ~pos_mask
        if not torch.any(pos_mask) or not torch.any(neg_mask):
            continue
        pos_logits = logits[pos_mask, class_idx].float()
        neg_logits = logits[neg_mask, class_idx].float()
        pos_teacher = teacher_scores[pos_mask, class_idx].float()
        neg_teacher = teacher_scores[neg_mask, class_idx].float()

        if float(positive_quantile) > 0 and pos_teacher.numel() > 1:
            threshold = torch.quantile(pos_teacher.detach(), float(positive_quantile))
            keep_pos = pos_teacher >= threshold
            if torch.any(keep_pos):
                pos_logits = pos_logits[keep_pos]
                pos_teacher = pos_teacher[keep_pos]

        if int(max_negatives) > 0 and neg_logits.numel() > int(max_negatives):
            selected = neg_teacher.topk(int(max_negatives)).indices
            neg_logits = neg_logits[selected]
            neg_teacher = neg_teacher[selected]

        teacher_gap = pos_teacher.unsqueeze(1) - neg_teacher.unsqueeze(0)
        valid = teacher_gap > float(teacher_margin)
        if not torch.any(valid):
            continue
        pair_loss = F.relu(float(margin) - pos_logits.unsqueeze(1) + neg_logits.unsqueeze(0))
        pair_weight = torch.sigmoid(teacher_gap.detach()).clamp_min(0.05)
        losses.append((pair_loss[valid] * pair_weight[valid]).sum() / pair_weight[valid].sum().clamp_min(1e-6))
    if not losses:
        return logits.new_tensor(0.0)
    return torch.stack(losses).mean()


def selective_route_supervision_loss(
    route: torch.Tensor | None,
    score_logits: torch.Tensor,
    anchored_logits: torch.Tensor,
    labels: torch.Tensor,
    tail_indices: torch.Tensor | None,
    margin: float = 0.0,
    weight_cap: float = 4.0,
) -> torch.Tensor:
    """Teach the router to trust diffusion only where it beats the visual anchor."""

    if route is None or tail_indices is None or tail_indices.numel() == 0:
        return score_logits.new_tensor(0.0)
    labels = labels.to(device=score_logits.device).float()
    score_loss = F.binary_cross_entropy_with_logits(score_logits.float(), labels, reduction="none")
    anchor_loss = F.binary_cross_entropy_with_logits(anchored_logits.float(), labels, reduction="none")
    score_tail = score_loss.index_select(1, tail_indices)
    anchor_tail = anchor_loss.index_select(1, tail_indices)
    route_tail = route.index_select(1, tail_indices).clamp(1e-4, 1.0 - 1e-4)
    target = (score_tail + float(margin) < anchor_tail).to(dtype=route_tail.dtype)
    weights = (anchor_tail - score_tail).abs().detach()
    if float(weight_cap) > 0:
        weights = weights.clamp_max(float(weight_cap))
    weights = weights.clamp_min(0.05)
    device_type = "cuda" if route_tail.is_cuda else "cpu"
    with torch.amp.autocast(device_type=device_type, enabled=False):
        loss = F.binary_cross_entropy(
            route_tail.float(),
            target.float(),
            weight=weights.float(),
            reduction="sum",
        )
    return loss / weights.sum().clamp_min(1e-6)


def _reduce_diffusion_guidance_scores(diffusion_scores: torch.Tensor) -> torch.Tensor:
    scores = diffusion_scores.float()
    if scores.ndim == 2:
        return scores
    while scores.ndim > 3:
        scores = scores.mean(dim=2)
    if scores.shape[-1] == 1:
        return scores.squeeze(-1)
    return scores[..., 0]


def _rank_normalize_per_class(scores: torch.Tensor) -> torch.Tensor:
    if scores.ndim != 2:
        raise ValueError(f"scores must be [N, C], got {tuple(scores.shape)}")
    n = scores.shape[0]
    if n <= 1:
        return torch.zeros_like(scores)
    order = torch.argsort(scores, dim=0, stable=True)
    ranks = torch.zeros_like(scores, dtype=torch.float32)
    values = torch.linspace(0.0, 1.0, steps=n, dtype=torch.float32).unsqueeze(1).expand_as(scores)
    ranks.scatter_(0, order, values)
    return ranks


def build_diffusion_guidance(
    labels: torch.Tensor,
    diffusion_scores: torch.Tensor,
    tail_classes: list[int],
    head_cfg: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    teacher_scores = _reduce_diffusion_guidance_scores(diffusion_scores)
    if bool(head_cfg.get("guidance_rank_normalize", True)):
        confidence = _rank_normalize_per_class(teacher_scores)
    else:
        temperature = max(float(head_cfg.get("guidance_temperature", 1.0)), 1e-6)
        confidence = torch.sigmoid(teacher_scores / temperature)
    confidence = confidence.clamp(0.0, 1.0)

    targets = labels.float().clone()
    sample_weights = torch.ones_like(targets)
    class_mask = torch.ones(labels.shape[1], dtype=torch.bool)
    if bool(head_cfg.get("guidance_tail_only", True)):
        class_mask.zero_()
        if tail_classes:
            class_mask[torch.tensor(tail_classes, dtype=torch.long)] = True
    class_mask = class_mask.unsqueeze(0).expand_as(targets)

    positives = targets > 0
    negatives = ~positives
    guided = class_mask
    power = float(head_cfg.get("guidance_confidence_power", 2.0))
    confidence_power = confidence.pow(power)

    positive_boost = float(head_cfg.get("guidance_positive_boost", 0.0))
    if positive_boost > 0:
        mask = positives & guided
        sample_weights[mask] = sample_weights[mask] + positive_boost * confidence_power[mask]

    negative_relax = float(head_cfg.get("guidance_negative_relax", 0.0))
    min_negative_weight = float(head_cfg.get("guidance_min_negative_weight", 0.05))
    if negative_relax > 0:
        mask = negatives & guided
        relaxed = 1.0 - negative_relax * confidence_power[mask]
        sample_weights[mask] = sample_weights[mask] * relaxed.clamp_min(min_negative_weight)

    pseudo_threshold = float(head_cfg.get("guidance_pseudo_positive_threshold", 1.01))
    pseudo_value = float(head_cfg.get("guidance_pseudo_positive_value", 0.0))
    pseudo_weight = float(head_cfg.get("guidance_pseudo_positive_weight", 0.25))
    pseudo_mask = negatives & guided & (confidence >= pseudo_threshold)
    if pseudo_value > 0 and torch.any(pseudo_mask):
        targets[pseudo_mask] = torch.maximum(
            targets[pseudo_mask],
            (pseudo_value * confidence[pseudo_mask]).clamp(0.0, 1.0),
        )
        sample_weights[pseudo_mask] = torch.minimum(
            sample_weights[pseudo_mask],
            torch.full_like(sample_weights[pseudo_mask], pseudo_weight),
        )

    stats = {
        "enabled": True,
        "rank_normalize": bool(head_cfg.get("guidance_rank_normalize", True)),
        "tail_only": bool(head_cfg.get("guidance_tail_only", True)),
        "guided_classes": int(class_mask[0].sum().item()),
        "pseudo_positive_count": int(pseudo_mask.sum().item()),
        "target_mean": float(targets.mean().item()),
        "weight_mean": float(sample_weights.mean().item()),
        "tail_weight_mean": float(sample_weights[class_mask].mean().item()) if torch.any(class_mask) else 0.0,
    }
    return targets, sample_weights, stats


def _branch_metric_values(metrics: dict[str, Any], prefix: str) -> dict[str, float]:
    return {
        f"{prefix}{key}": float(value)
        for key, value in metrics.items()
        if isinstance(value, (int, float))
    }


@torch.no_grad()
def evaluate_lad_head(
    head: LADMLCHead,
    visual_features: torch.Tensor,
    diffusion_features: torch.Tensor,
    baseline_logits: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    config: dict[str, Any],
    diffusion_scores: torch.Tensor | None = None,
    raw_diffusion_scores: torch.Tensor | None = None,
    class_split: dict[str, list[int]] | None = None,
    counts: torch.Tensor | None = None,
    tail_classes: list[int] | None = None,
) -> dict[str, Any]:
    head.eval()
    head_cfg = get_section(config, "lad_head")
    tensors = [visual_features, diffusion_features, baseline_logits, labels]
    if diffusion_scores is not None:
        tensors.append(diffusion_scores)
    if raw_diffusion_scores is not None:
        tensors.append(raw_diffusion_scores)
    loader = DataLoader(TensorDataset(*tensors), batch_size=int(head_cfg.get("batch_size", 256)), shuffle=False)
    logits_all = []
    visual_logits_all = []
    diffusion_logits_all = []
    score_logits_all = []
    baseline_logits_all = []
    labels_all = []
    gate_all = []
    attention_all = []
    fused_residual_logits_all = []
    visual_residual_logits_all = []
    diffusion_residual_logits_all = []
    fused_residual_scales = []
    diffusion_fusion_scales = []
    score_route_all = []
    for batch in loader:
        batch_visual, batch_diffusion, batch_baseline_logits, batch_labels = batch[:4]
        cursor = 4
        batch_scores = None
        if diffusion_scores is not None:
            batch_scores = batch[cursor]
            cursor += 1
        batch_raw_scores = batch[cursor] if raw_diffusion_scores is not None else None
        out = head(
            batch_visual.to(device).float(),
            batch_diffusion.to(device).float(),
            baseline_logits=batch_baseline_logits.to(device).float(),
            diffusion_scores=batch_scores.to(device).float() if batch_scores is not None else None,
            raw_score_logits=batch_raw_scores.to(device).float() if batch_raw_scores is not None else None,
        )
        logits_all.append(out["logits"].detach().cpu())
        visual_logits_all.append(out["visual_logits"].detach().cpu())
        diffusion_logits_all.append(out["diffusion_logits"].detach().cpu())
        score_logits_all.append(out["score_logits"].detach().cpu())
        baseline_logits_all.append(batch_baseline_logits.detach().cpu())
        gate_all.append(out["gate"].detach().cpu())
        attention_all.append(out["timestep_attention"].detach().cpu())
        fused_residual_logits_all.append(out["fused_residual_logits"].detach().cpu())
        visual_residual_logits_all.append(out["visual_residual_logits"].detach().cpu())
        diffusion_residual_logits_all.append(out["diffusion_residual_logits"].detach().cpu())
        fused_residual_scales.append(out["fused_residual_scale"].detach().cpu())
        diffusion_fusion_scales.append(out["diffusion_fusion_scale"].detach().cpu())
        if out.get("score_route") is not None:
            score_route_all.append(out["score_route"].detach().cpu())
        labels_all.append(batch_labels.detach().cpu())
    logits = torch.cat(logits_all, dim=0)
    visual_logits = torch.cat(visual_logits_all, dim=0)
    diffusion_logits = torch.cat(diffusion_logits_all, dim=0)
    score_logits = torch.cat(score_logits_all, dim=0)
    baseline_logits_tensor = torch.cat(baseline_logits_all, dim=0)
    label_tensor = torch.cat(labels_all, dim=0)
    eval_cfg = get_section(config, "eval")
    metrics = evaluate_multilabel(
        logits,
        label_tensor,
        threshold=float(eval_cfg.get("threshold", 0.5)),
        counts=counts,
        pred_topk=eval_cfg.get("topk"),
        class_split=class_split,
    )
    baseline_metrics = evaluate_multilabel(
        baseline_logits_tensor,
        label_tensor,
        threshold=float(eval_cfg.get("threshold", 0.5)),
        counts=counts,
        pred_topk=eval_cfg.get("topk"),
        class_split=class_split,
    )
    visual_metrics = evaluate_multilabel(
        visual_logits,
        label_tensor,
        threshold=float(eval_cfg.get("threshold", 0.5)),
        counts=counts,
        pred_topk=eval_cfg.get("topk"),
        class_split=class_split,
    )
    diffusion_metrics = evaluate_multilabel(
        diffusion_logits,
        label_tensor,
        threshold=float(eval_cfg.get("threshold", 0.5)),
        counts=counts,
        pred_topk=eval_cfg.get("topk"),
        class_split=class_split,
    )
    score_metrics = evaluate_multilabel(
        score_logits,
        label_tensor,
        threshold=float(eval_cfg.get("threshold", 0.5)),
        counts=counts,
        pred_topk=eval_cfg.get("topk"),
        class_split=class_split,
    )
    metrics.update(_branch_metric_values(baseline_metrics, "baseline_"))
    metrics.update(_branch_metric_values(visual_metrics, "visual_branch_"))
    metrics.update(_branch_metric_values(diffusion_metrics, "diffusion_branch_"))
    metrics.update(_branch_metric_values(score_metrics, "score_branch_"))
    metrics["gain_over_baseline_mAP"] = float(metrics.get("mAP", 0.0) - baseline_metrics.get("mAP", 0.0))
    if "tail_AP" in metrics and "tail_AP" in baseline_metrics:
        metrics["gain_over_baseline_tail_AP"] = float(metrics["tail_AP"] - baseline_metrics["tail_AP"])
    metrics["score_gain_over_baseline_mAP"] = float(score_metrics.get("mAP", 0.0) - baseline_metrics.get("mAP", 0.0))
    if "tail_AP" in score_metrics and "tail_AP" in baseline_metrics:
        metrics["score_gain_over_baseline_tail_AP"] = float(score_metrics["tail_AP"] - baseline_metrics["tail_AP"])
    metrics["final_gain_over_score_mAP"] = float(metrics.get("mAP", 0.0) - score_metrics.get("mAP", 0.0))
    if "tail_AP" in metrics and "tail_AP" in score_metrics:
        metrics["final_gain_over_score_tail_AP"] = float(metrics["tail_AP"] - score_metrics["tail_AP"])
    metrics["diffusion_gain_mAP"] = float(metrics.get("mAP", 0.0) - visual_metrics.get("mAP", 0.0))
    if "tail_AP" in metrics and "tail_AP" in visual_metrics:
        metrics["diffusion_gain_tail_AP"] = float(metrics["tail_AP"] - visual_metrics["tail_AP"])
    gates = torch.cat(gate_all, dim=0)
    attention = torch.cat(attention_all, dim=0)
    fused_residual_logits = torch.cat(fused_residual_logits_all, dim=0)
    visual_residual_logits = torch.cat(visual_residual_logits_all, dim=0)
    diffusion_residual_logits = torch.cat(diffusion_residual_logits_all, dim=0)
    fused_residual_scale = torch.stack(fused_residual_scales).mean(dim=0)
    diffusion_fusion_scale = torch.stack(diffusion_fusion_scales).float().mean()
    metrics["mean_gate"] = float(gates.mean().item())
    if tail_classes:
        tail_mask = torch.zeros(gates.shape[1], dtype=torch.bool)
        tail_mask[tail_classes] = True

        metrics["tail_gate"] = float(gates[:, tail_mask].mean().item())

        if torch.any(~tail_mask):
            metrics["non_tail_gate"] = float(gates[:, ~tail_mask].mean().item())

        metrics["gate_tail_minus_non_tail"] = float(
            metrics["tail_gate"] - metrics.get("non_tail_gate", metrics["tail_gate"])
        )
        tail_score_weights = head._tail_score_weights()
        if tail_score_weights is not None:
            selected = tail_score_weights.detach().cpu().flatten()[tail_mask]
            metrics["tail_diffusion_logit_weight"] = float(selected.mean().item())
            metrics["tail_diffusion_logit_weight_min"] = float(selected.min().item())
            metrics["tail_visual_logit_weight"] = float((1.0 - selected).mean().item())
        if score_route_all:
            score_route = torch.cat(score_route_all, dim=0)
            tail_route = score_route[:, tail_mask]
            metrics["tail_score_route_mean"] = float(tail_route.mean().item())
            metrics["tail_score_route_active50"] = float((tail_route > 0.5).float().mean().item())
            metrics["tail_score_route_active20"] = float((tail_route > 0.2).float().mean().item())
    metrics["mean_timestep_attention"] = attention.mean(dim=(0, 1)).tolist()
    metrics["fused_residual_scale_mean"] = float(fused_residual_scale.mean().item())
    metrics["fused_residual_scale_min"] = float(fused_residual_scale.min().item())
    metrics["fused_residual_scale_max"] = float(fused_residual_scale.max().item())
    metrics["diffusion_fusion_scale"] = float(diffusion_fusion_scale.item())
    metrics["baseline_logits_mean"] = float(baseline_logits_tensor.float().mean().item())
    metrics["baseline_logits_std"] = float(baseline_logits_tensor.float().std(unbiased=False).item())
    metrics["fused_residual_logits_mean"] = float(fused_residual_logits.float().mean().item())
    metrics["fused_residual_logits_std"] = float(fused_residual_logits.float().std(unbiased=False).item())
    metrics["visual_residual_logits_std"] = float(visual_residual_logits.float().std(unbiased=False).item())
    metrics["diffusion_residual_logits_std"] = float(diffusion_residual_logits.float().std(unbiased=False).item())
    metrics["final_logits_mean"] = float(logits.float().mean().item())
    metrics["final_logits_std"] = float(logits.float().std(unbiased=False).item())
    return metrics


def _checkpoint_path(config: dict[str, Any], checkpoint_path: str | Path | None = None) -> Path:
    if checkpoint_path:
        return Path(checkpoint_path)
    dirs = output_dirs(config)
    best = dirs["checkpoints"] / "lad_head_best.pt"
    latest = dirs["checkpoints"] / "lad_head.pt"
    return best if best.exists() else latest


def load_lad_head_from_checkpoint(
    config: str | dict[str, Any],
    device: torch.device,
    checkpoint_path: str | Path | None = None,
) -> LADMLCHead:
    cfg = load_config(config)
    path = _checkpoint_path(cfg, checkpoint_path)
    checkpoint = torch_load(path, map_location=device)
    kwargs = checkpoint.get("model_kwargs")
    if kwargs is None:
        model_cfg = get_section(cfg, "model")
        head_cfg = get_section(cfg, "lad_head")
        kwargs = {
            "num_classes": int(model_cfg.get("num_classes", 20)),
            "feature_dim": int(model_cfg.get("feature_dim", 256)),
            "diffusion_dim": int(head_cfg.get("diffusion_dim", model_cfg.get("feature_dim", 256))),
            "fusion_dim": int(head_cfg.get("fusion_dim", model_cfg.get("feature_dim", 256))),
            "gate_hidden_dim": int(head_cfg.get("gate_hidden_dim", head_cfg.get("fusion_dim", model_cfg.get("feature_dim", 256)))),
            "diffusion_projector_hidden_dim": int(head_cfg.get("diffusion_projector_hidden_dim", 0)),
            "residual_scale_init": float(head_cfg.get("residual_scale_init", -2.0)),
            "diffusion_fusion_scale_init": float(head_cfg.get("diffusion_fusion_scale_init", -2.0)),
            "gate_bias_init": float(head_cfg.get("gate_bias_init", -2.0)),
            "use_diffusion_score": bool(head_cfg.get("use_diffusion_score", get_section(cfg, "diffusion_score").get("enabled", False))),
            "score_scale_init": float(head_cfg.get("score_scale_init", 1.0)),
            "score_bias_init": float(head_cfg.get("score_bias_init", 0.0)),
            "score_visual_residual_scale_init": float(head_cfg.get("score_visual_residual_scale_init", -2.0)),
            "score_fused_residual_scale_init": float(head_cfg.get("score_fused_residual_scale_init", -2.0)),
            "score_fusion_mode": str(head_cfg.get("score_fusion_mode", "replace")),
            "score_residual_scale_init": float(head_cfg.get("score_residual_scale_init", -4.0)),
            "score_residual_tail_gamma": float(head_cfg.get("score_residual_tail_gamma", 0.0)),
            "score_residual_class_indices": head_cfg.get("score_residual_class_indices"),
            "tail_class_indices": head_cfg.get("tail_class_indices"),
            "tail_score_min_weight": float(head_cfg.get("tail_score_min_weight", 0.0)),
            "tail_score_weight_init": float(head_cfg.get("tail_score_weight_init", 0.0)),
            "tail_selective_min_weight": float(head_cfg.get("tail_selective_min_weight", 0.0)),
            "tail_selective_max_weight": float(head_cfg.get("tail_selective_max_weight", 1.0)),
            "tail_selective_bias_init": float(head_cfg.get("tail_selective_bias_init", -2.0)),
            "tail_selective_hidden_dim": int(head_cfg.get("tail_selective_hidden_dim", 0)),
            "use_evidence_ranker": bool(head_cfg.get("use_evidence_ranker", False)),
            "evidence_dim": int(head_cfg.get("evidence_dim", 0)),
            "evidence_hidden_dim": int(head_cfg.get("evidence_hidden_dim", 128)),
            "evidence_dropout": float(head_cfg.get("evidence_dropout", head_cfg.get("dropout", 0.0))),
            "use_evidence_context": bool(head_cfg.get("use_evidence_context", False)),
            "evidence_score_mode": str(head_cfg.get("evidence_score_mode", "ranker")),
            "evidence_context_scale_init": float(head_cfg.get("evidence_context_scale_init", -2.0)),
            "evidence_context_tail_gamma": float(head_cfg.get("evidence_context_tail_gamma", 0.0)),
            "use_logit_mixer": bool(head_cfg.get("use_logit_mixer", False)),
            "logit_mixer_init": head_cfg.get("logit_mixer_init"),
            "logit_mixer_score_tail_bias": float(head_cfg.get("logit_mixer_score_tail_bias", 0.0)),
            "use_raw_score_mixer_branch": bool(head_cfg.get("use_raw_score_mixer_branch", False)),
            "class_prior": head_cfg.get("class_prior"),
            "tail_residual_gamma": float(head_cfg.get("tail_residual_gamma", 0.0)),
            "timestep_pooling": str(head_cfg.get("timestep_pooling", "attention")),
            "final_logit_source": str(head_cfg.get("final_logit_source", "fused")),
            "dropout": float(head_cfg.get("dropout", 0.0)),
        }
    head = LADMLCHead(**kwargs).to(device)
    head.load_state_dict(checkpoint["model"], strict=False)
    head.eval()
    return head


def run(config: str | dict[str, Any]) -> dict[str, Any]:
    cfg = load_config(config)
    set_seed(int(cfg.get("seed", 42)))
    dirs = output_dirs(cfg)
    device = get_device(str(cfg.get("device", "auto")))
    model_cfg = get_section(cfg, "model")
    head_cfg = get_section(cfg, "lad_head")

    train_visual, train_diffusion, train_baseline_logits, labels, train_meta = load_lad_split(cfg, "train")
    train_scores = load_diffusion_score_split(cfg, "train", labels, image_ids=train_meta.get("image_ids"))
    class_split = train_meta.get("class_split")
    tail_classes = resolve_tail_classes(labels, class_split, tail_ratio=float(head_cfg.get("tail_ratio", 1 / 3)))
    train_tensors = [train_visual, train_diffusion, train_baseline_logits, labels]
    if train_scores is not None:
        train_tensors.append(train_scores)
    guidance_targets = guidance_weights = None
    if bool(head_cfg.get("use_diffusion_guidance", False)):
        if train_scores is None:
            raise ValueError("lad_head.use_diffusion_guidance requires diffusion_score.enabled=true")
        guidance_targets, guidance_weights, guidance_stats = build_diffusion_guidance(
            labels,
            train_scores,
            tail_classes,
            head_cfg,
        )
        train_tensors.extend([guidance_targets, guidance_weights])
        print(
            "[lad_head] diffusion guidance "
            f"classes={guidance_stats['guided_classes']} "
            f"pseudo={guidance_stats['pseudo_positive_count']} "
            f"target_mean={guidance_stats['target_mean']:.6f} "
            f"weight_mean={guidance_stats['weight_mean']:.6f} "
            f"tail_weight_mean={guidance_stats['tail_weight_mean']:.6f}",
            flush=True,
        )
    dataset = TensorDataset(*train_tensors)
    loader = DataLoader(dataset, batch_size=int(head_cfg.get("batch_size", 256)), shuffle=True)

    model_kwargs = {
        "num_classes": int(model_cfg.get("num_classes", train_visual.shape[1])),
        "feature_dim": int(model_cfg.get("feature_dim", train_visual.shape[2])),
        "diffusion_dim": int(head_cfg.get("diffusion_dim", train_diffusion.shape[2])),
        "fusion_dim": int(head_cfg.get("fusion_dim", model_cfg.get("feature_dim", train_visual.shape[2]))),
        "gate_hidden_dim": int(head_cfg.get("gate_hidden_dim", head_cfg.get("fusion_dim", model_cfg.get("feature_dim", train_visual.shape[2])))),
        "diffusion_projector_hidden_dim": int(head_cfg.get("diffusion_projector_hidden_dim", 0)),
        "residual_scale_init": float(head_cfg.get("residual_scale_init", -2.0)),
        "diffusion_fusion_scale_init": float(head_cfg.get("diffusion_fusion_scale_init", -2.0)),
        "gate_bias_init": float(head_cfg.get("gate_bias_init", -2.0)),
        "use_diffusion_score": bool(head_cfg.get("use_diffusion_score", get_section(cfg, "diffusion_score").get("enabled", False))),
        "score_scale_init": float(head_cfg.get("score_scale_init", 1.0)),
        "score_bias_init": float(head_cfg.get("score_bias_init", 0.0)),
        "score_visual_residual_scale_init": float(head_cfg.get("score_visual_residual_scale_init", -2.0)),
        "score_fused_residual_scale_init": float(head_cfg.get("score_fused_residual_scale_init", -2.0)),
        "score_fusion_mode": str(head_cfg.get("score_fusion_mode", "replace")),
        "score_residual_scale_init": float(head_cfg.get("score_residual_scale_init", -4.0)),
        "score_residual_tail_gamma": float(head_cfg.get("score_residual_tail_gamma", 0.0)),
        "score_residual_class_indices": head_cfg.get("score_residual_class_indices"),
        "tail_class_indices": tail_classes,
        "tail_score_min_weight": float(head_cfg.get("tail_score_min_weight", 0.0)),
        "tail_score_weight_init": float(head_cfg.get("tail_score_weight_init", 0.0)),
        "tail_selective_min_weight": float(head_cfg.get("tail_selective_min_weight", 0.0)),
        "tail_selective_max_weight": float(head_cfg.get("tail_selective_max_weight", 1.0)),
        "tail_selective_bias_init": float(head_cfg.get("tail_selective_bias_init", -2.0)),
        "tail_selective_hidden_dim": int(head_cfg.get("tail_selective_hidden_dim", 0)),
        "use_evidence_ranker": bool(head_cfg.get("use_evidence_ranker", False)),
        "evidence_dim": int(head_cfg.get("evidence_dim", train_scores.shape[-1] if train_scores is not None and train_scores.ndim > 2 else 0)),
        "evidence_hidden_dim": int(head_cfg.get("evidence_hidden_dim", 128)),
        "evidence_dropout": float(head_cfg.get("evidence_dropout", head_cfg.get("dropout", 0.0))),
        "use_evidence_context": bool(head_cfg.get("use_evidence_context", False)),
        "evidence_score_mode": str(head_cfg.get("evidence_score_mode", "ranker")),
        "evidence_context_scale_init": float(head_cfg.get("evidence_context_scale_init", -2.0)),
        "evidence_context_tail_gamma": float(head_cfg.get("evidence_context_tail_gamma", 0.0)),
        "use_logit_mixer": bool(head_cfg.get("use_logit_mixer", False)),
        "logit_mixer_init": head_cfg.get("logit_mixer_init"),
        "logit_mixer_score_tail_bias": float(head_cfg.get("logit_mixer_score_tail_bias", 0.0)),
        "use_raw_score_mixer_branch": bool(head_cfg.get("use_raw_score_mixer_branch", False)),
        "class_prior": labels.float().mean(dim=0).clamp_min(1.0 / max(float(labels.shape[0]), 1.0)).tolist(),
        "tail_residual_gamma": float(head_cfg.get("tail_residual_gamma", 0.0)),
        "timestep_pooling": str(head_cfg.get("timestep_pooling", "attention")),
        "final_logit_source": str(head_cfg.get("final_logit_source", "fused")),
        "dropout": float(head_cfg.get("dropout", 0.0)),
    }
    head = LADMLCHead(**model_kwargs).to(device)
    if bool(head_cfg.get("freeze_base_parameters", False)):
        trainable_fragments = tuple(head_cfg.get("trainable_parameter_fragments", ["evidence_", "score_residual_scale"]))
        trainable_count = 0
        total_count = 0
        for name, parameter in head.named_parameters():
            total_count += parameter.numel()
            trainable = any(fragment in name for fragment in trainable_fragments)
            parameter.requires_grad_(trainable)
            if trainable:
                trainable_count += parameter.numel()
        print(
            f"lad head freeze_base_parameters=true trainable={trainable_count} total={total_count} "
            f"fragments={list(trainable_fragments)}",
            flush=True,
        )
    trainable_parameters = [parameter for parameter in head.parameters() if parameter.requires_grad]
    if not trainable_parameters:
        raise ValueError("No trainable LAD head parameters remain after applying freeze_base_parameters")
    optimizer = AdamW(
        trainable_parameters,
        lr=float(head_cfg.get("lr", 1e-3)),
        weight_decay=float(head_cfg.get("weight_decay", 1e-4)),
    )
    amp = bool(head_cfg.get("amp", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    weights = class_balanced_weights(labels, beta=float(head_cfg.get("class_balanced_beta", 0.999))).to(device)
    lambda_lt = float(head_cfg.get("lambda_lt", 1.0))
    weights = 1.0 + lambda_lt * (weights - 1.0)
    focus_indices = _parse_class_indices(head_cfg.get("focus_class_indices"))
    if focus_indices:
        focus_tensor = torch.tensor(
            [idx for idx in focus_indices if 0 <= idx < weights.numel()],
            device=device,
            dtype=torch.long,
        )
        if focus_tensor.numel() > 0:
            focus_weight = float(head_cfg.get("focus_class_weight", 1.0))
            weights[focus_tensor] = weights[focus_tensor] * focus_weight
            print(
                f"[lad_head] focus_class_indices={focus_tensor.tolist()} "
                f"focus_class_weight={focus_weight:.3f}",
                flush=True,
            )
    lambda_gate = float(head_cfg.get("lambda_gate", 0.0))
    lambda_visual_aux = float(head_cfg.get("lambda_visual_aux", 0.0))
    lambda_diffusion_aux = float(head_cfg.get("lambda_diffusion_aux", 0.0))
    lambda_tail_diffusion = float(head_cfg.get("lambda_tail_diffusion", 0.0))
    lambda_score_aux = float(head_cfg.get("lambda_score_aux", 0.0))
    lambda_tail_score = float(head_cfg.get("lambda_tail_score", 0.0))
    lambda_align = float(head_cfg.get("lambda_align", 0.0))
    lambda_dependency = float(head_cfg.get("lambda_dependency", 0.0))
    lambda_rank = float(head_cfg.get("lambda_rank", 0.0))
    lambda_tail_rank = float(head_cfg.get("lambda_tail_rank", 0.0))
    lambda_tail_teacher_rank = float(head_cfg.get("lambda_tail_teacher_rank", 0.0))
    lambda_route_supervision = float(head_cfg.get("lambda_route_supervision", 0.0))
    rank_margin = float(head_cfg.get("rank_margin", 0.2))
    rank_max_negatives = int(head_cfg.get("rank_max_negatives", 0))
    tail_rank_margin = float(head_cfg.get("tail_rank_margin", rank_margin))
    tail_rank_max_negatives = int(head_cfg.get("tail_rank_max_negatives", rank_max_negatives))
    tail_teacher_rank_margin = float(head_cfg.get("tail_teacher_rank_margin", tail_rank_margin))
    tail_teacher_rank_max_negatives = int(head_cfg.get("tail_teacher_rank_max_negatives", tail_rank_max_negatives))
    tail_teacher_positive_quantile = float(head_cfg.get("tail_teacher_positive_quantile", 0.0))
    tail_teacher_margin = float(head_cfg.get("tail_teacher_margin", 0.0))
    route_supervision_margin = float(head_cfg.get("route_supervision_margin", 0.0))
    route_supervision_weight_cap = float(head_cfg.get("route_supervision_weight_cap", 4.0))
    dependency_temperature = float(head_cfg.get("dependency_temperature", 0.2))
    gate_non_tail_sparse_weight = float(head_cfg.get("gate_non_tail_sparse_weight", 0.0))
    gate_negative_sparse_weight = float(head_cfg.get("gate_negative_sparse_weight", 0.0))
    tail_indices = torch.tensor(tail_classes, device=device, dtype=torch.long) if tail_classes else None

    save_best = bool(head_cfg.get("save_best", False))
    patience = int(head_cfg.get("early_stop_patience", 0))
    min_delta = float(head_cfg.get("min_delta", 0.0))
    val_visual = val_diffusion = val_baseline_logits = val_labels = val_scores = None
    train_counts = labels.sum(dim=0)
    if save_best or patience > 0:
        val_visual, val_diffusion, val_baseline_logits, val_labels, val_meta = load_lad_split(cfg, "val")
        val_scores = load_diffusion_score_split(cfg, "val", val_labels, image_ids=val_meta.get("image_ids"))

    history: list[dict[str, Any]] = []
    selection_metric = str(head_cfg.get("selection_metric", "mAP"))
    if selection_metric not in {"mAP", "tail_AP"}:
        raise ValueError("lad_head.selection_metric must be one of: mAP, tail_AP")
    best_metric = -1.0
    best_metrics: dict[str, Any] = {}
    best_path = dirs["checkpoints"] / "lad_head_best.pt"
    no_improve = 0
    epochs = int(head_cfg.get("epochs", 1))
    latest_resume_path = dirs["checkpoints"] / "lad_head_latest.pt"
    start_epoch = 0
    init_checkpoint = head_cfg.get("init_checkpoint")
    if init_checkpoint:
        init_path = Path(init_checkpoint)
        if init_path.exists():
            checkpoint = torch_load(init_path, map_location=device)
            state_dict = checkpoint.get("model", checkpoint)
            if bool(head_cfg.get("ignore_mismatched_init_shapes", False)):
                current_state = head.state_dict()
                filtered_state = {}
                skipped = []
                for key, value in state_dict.items():
                    if key in current_state and tuple(current_state[key].shape) != tuple(value.shape):
                        skipped.append(key)
                        continue
                    filtered_state[key] = value
                state_dict = filtered_state
                if skipped:
                    print(
                        "lad head init skipped mismatched tensors: "
                        + ", ".join(skipped[:12])
                        + (" ..." if len(skipped) > 12 else ""),
                        flush=True,
                    )
            missing, unexpected = head.load_state_dict(state_dict, strict=False)
            print(
                f"lad head initialized from {init_path} "
                f"missing={len(missing)} unexpected={len(unexpected)}",
                flush=True,
            )
            if head_cfg.get("score_residual_scale_after_init") is not None:
                with torch.no_grad():
                    head.score_residual_scale.fill_(float(head_cfg["score_residual_scale_after_init"]))
                print(
                    "lad head score_residual_scale reset after init "
                    f"value={float(head_cfg['score_residual_scale_after_init']):.6f}",
                    flush=True,
                )
            if head_cfg.get("evidence_context_scale_after_init") is not None and hasattr(head, "evidence_context_scale"):
                with torch.no_grad():
                    head.evidence_context_scale.fill_(float(head_cfg["evidence_context_scale_after_init"]))
                print(
                    "lad head evidence_context_scale reset after init "
                    f"value={float(head_cfg['evidence_context_scale_after_init']):.6f}",
                    flush=True,
                )
        else:
            print(f"lad head init_checkpoint not found: {init_path}", flush=True)
    if bool(head_cfg.get("resume_from_latest", True)) and latest_resume_path.exists():
        checkpoint = torch_load(latest_resume_path, map_location=device)
        head.load_state_dict(checkpoint["model"], strict=False)
        if checkpoint.get("optimizer") is not None:
            try:
                optimizer.load_state_dict(checkpoint["optimizer"])
            except ValueError as exc:
                print(f"lad head optimizer state skipped: {exc}", flush=True)
        if checkpoint.get("scaler") is not None:
            scaler.load_state_dict(checkpoint["scaler"])
        history = list(checkpoint.get("history", []))
        start_epoch = len(history)
        best_metric = float(checkpoint.get("best_metric", best_metric))
        best_metrics = dict(checkpoint.get("best_metrics", best_metrics))
        no_improve = int(checkpoint.get("no_improve", 0))
        print(f"lad head resumed from {latest_resume_path} at epoch {start_epoch}", flush=True)

    def save_latest(interrupted: bool = False) -> None:
        torch_save(
            {
                "model": head.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "config": cfg,
                "model_kwargs": model_kwargs,
                "history": history,
                "best_metric": best_metric,
                "best_metrics": best_metrics,
                "no_improve": no_improve,
                "interrupted": bool(interrupted),
            },
            latest_resume_path,
        )

    with InterruptState() as interrupt_state:
        for epoch in range(start_epoch, epochs):
            head.train()
            total_loss = 0.0
            total_seen = 0
            progress = tqdm(loader, desc=f"LAD head epoch {epoch + 1}/{epochs}", leave=False)
            for batch in progress:
                batch_visual, batch_diffusion, batch_baseline_logits, batch_labels = batch[:4]
                cursor = 4
                batch_scores = None
                if train_scores is not None:
                    batch_scores = batch[cursor]
                    cursor += 1
                batch_guidance_targets = None
                batch_guidance_weights = None
                if guidance_targets is not None and guidance_weights is not None:
                    batch_guidance_targets = batch[cursor]
                    batch_guidance_weights = batch[cursor + 1]
                batch_visual = batch_visual.to(device).float()
                batch_diffusion = batch_diffusion.to(device).float()
                batch_baseline_logits = batch_baseline_logits.to(device).float()
                batch_labels = batch_labels.to(device).float()
                batch_scores = batch_scores.to(device).float() if batch_scores is not None else None
                train_targets = (
                    batch_guidance_targets.to(device).float()
                    if batch_guidance_targets is not None
                    else batch_labels
                )
                train_weight_map = (
                    batch_guidance_weights.to(device).float()
                    if batch_guidance_weights is not None
                    else torch.ones_like(batch_labels)
                )
                class_loss_weight = weights.view(1, -1)
                guided_loss_weight = class_loss_weight * train_weight_map
                optimizer.zero_grad(set_to_none=True)
                with autocast_context(device, amp):
                    out = head(
                        batch_visual,
                        batch_diffusion,
                        baseline_logits=batch_baseline_logits,
                        diffusion_scores=batch_scores,
                    )
                    main_loss = multilabel_loss_with_logits(
                        out["logits"],
                        train_targets,
                        loss_type=str(head_cfg.get("loss", head_cfg.get("loss_type", "asl"))),
                        weight=guided_loss_weight,
                        gamma_pos=float(head_cfg.get("asl_gamma_pos", 0.0)),
                        gamma_neg=float(head_cfg.get("asl_gamma_neg", 4.0)),
                        clip=float(head_cfg.get("asl_clip", 0.05)),
                        focal_gamma=float(head_cfg.get("focal_gamma", 2.0)),
                        db_neg_scale=float(head_cfg.get("db_neg_scale", 2.0)),
                        db_neg_margin=float(head_cfg.get("db_neg_margin", 0.05)),
                    )
                    visual_aux_loss = out["logits"].new_tensor(0.0)
                    diffusion_aux_loss = out["logits"].new_tensor(0.0)
                    tail_diffusion_loss = out["logits"].new_tensor(0.0)
                    score_aux_loss = out["logits"].new_tensor(0.0)
                    tail_score_loss = out["logits"].new_tensor(0.0)
                    align_loss = out["logits"].new_tensor(0.0)
                    dependency_loss = out["logits"].new_tensor(0.0)
                    gate_loss = out["logits"].new_tensor(0.0)
                    rank_loss = out["logits"].new_tensor(0.0)
                    tail_rank_loss = out["logits"].new_tensor(0.0)
                    tail_teacher_rank_loss = out["logits"].new_tensor(0.0)
                    route_loss = out["logits"].new_tensor(0.0)
                    loss = main_loss
                    if lambda_visual_aux > 0:
                        visual_targets = train_targets if bool(head_cfg.get("guidance_apply_to_visual_aux", False)) else batch_labels
                        visual_weight = guided_loss_weight if bool(head_cfg.get("guidance_apply_to_visual_aux", False)) else class_loss_weight
                        visual_aux_loss = multilabel_loss_with_logits(
                            out["visual_logits"],
                            visual_targets,
                            loss_type=str(head_cfg.get("loss", head_cfg.get("loss_type", "asl"))),
                            weight=visual_weight,
                            gamma_pos=float(head_cfg.get("asl_gamma_pos", 0.0)),
                            gamma_neg=float(head_cfg.get("asl_gamma_neg", 4.0)),
                            clip=float(head_cfg.get("asl_clip", 0.05)),
                            focal_gamma=float(head_cfg.get("focal_gamma", 2.0)),
                            db_neg_scale=float(head_cfg.get("db_neg_scale", 2.0)),
                            db_neg_margin=float(head_cfg.get("db_neg_margin", 0.05)),
                        )
                        loss = loss + lambda_visual_aux * visual_aux_loss
                    if lambda_diffusion_aux > 0:
                        diffusion_aux_loss = multilabel_loss_with_logits(
                            out["diffusion_logits"],
                            train_targets,
                            loss_type=str(head_cfg.get("loss", head_cfg.get("loss_type", "asl"))),
                            weight=guided_loss_weight,
                            gamma_pos=float(head_cfg.get("asl_gamma_pos", 0.0)),
                            gamma_neg=float(head_cfg.get("asl_gamma_neg", 4.0)),
                            clip=float(head_cfg.get("asl_clip", 0.05)),
                            focal_gamma=float(head_cfg.get("focal_gamma", 2.0)),
                            db_neg_scale=float(head_cfg.get("db_neg_scale", 2.0)),
                            db_neg_margin=float(head_cfg.get("db_neg_margin", 0.05)),
                        )
                        loss = loss + lambda_diffusion_aux * diffusion_aux_loss
                    if lambda_tail_diffusion > 0 and tail_indices is not None and tail_indices.numel() > 0:
                        tail_diffusion_loss = multilabel_loss_with_logits(
                            out["diffusion_logits"].index_select(1, tail_indices),
                            train_targets.index_select(1, tail_indices),
                            loss_type=str(head_cfg.get("loss", head_cfg.get("loss_type", "asl"))),
                            weight=guided_loss_weight.index_select(1, tail_indices),
                            gamma_pos=float(head_cfg.get("asl_gamma_pos", 0.0)),
                            gamma_neg=float(head_cfg.get("asl_gamma_neg", 4.0)),
                            clip=float(head_cfg.get("asl_clip", 0.05)),
                            focal_gamma=float(head_cfg.get("focal_gamma", 2.0)),
                            db_neg_scale=float(head_cfg.get("db_neg_scale", 2.0)),
                            db_neg_margin=float(head_cfg.get("db_neg_margin", 0.05)),
                        )
                        loss = loss + lambda_tail_diffusion * tail_diffusion_loss
                    if lambda_score_aux > 0 and batch_scores is not None:
                        score_aux_loss = multilabel_loss_with_logits(
                            out["score_logits"],
                            train_targets,
                            loss_type=str(head_cfg.get("score_loss", head_cfg.get("loss", head_cfg.get("loss_type", "asl")))),
                            weight=guided_loss_weight,
                            gamma_pos=float(head_cfg.get("asl_gamma_pos", 0.0)),
                            gamma_neg=float(head_cfg.get("asl_gamma_neg", 4.0)),
                            clip=float(head_cfg.get("asl_clip", 0.05)),
                            focal_gamma=float(head_cfg.get("focal_gamma", 2.0)),
                            db_neg_scale=float(head_cfg.get("db_neg_scale", 2.0)),
                            db_neg_margin=float(head_cfg.get("db_neg_margin", 0.05)),
                        )
                        loss = loss + lambda_score_aux * score_aux_loss
                    if lambda_tail_score > 0 and batch_scores is not None and tail_indices is not None and tail_indices.numel() > 0:
                        tail_score_loss = multilabel_loss_with_logits(
                            out["score_logits"].index_select(1, tail_indices),
                            train_targets.index_select(1, tail_indices),
                            loss_type=str(head_cfg.get("score_loss", head_cfg.get("loss", head_cfg.get("loss_type", "asl")))),
                            weight=guided_loss_weight.index_select(1, tail_indices),
                            gamma_pos=float(head_cfg.get("asl_gamma_pos", 0.0)),
                            gamma_neg=float(head_cfg.get("asl_gamma_neg", 4.0)),
                            clip=float(head_cfg.get("asl_clip", 0.05)),
                            focal_gamma=float(head_cfg.get("focal_gamma", 2.0)),
                            db_neg_scale=float(head_cfg.get("db_neg_scale", 2.0)),
                            db_neg_margin=float(head_cfg.get("db_neg_margin", 0.05)),
                        )
                        loss = loss + lambda_tail_score * tail_score_loss
                    if lambda_align > 0:
                        align_loss = positive_alignment_loss(
                            out["visual_features"],
                            out["diffusion_features"],
                            batch_labels,
                        )
                        loss = loss + lambda_align * align_loss
                    if lambda_dependency > 0:
                        dependency_loss = instance_dependency_contrastive_loss(
                            out["diffusion_features"],
                            batch_labels,
                            temperature=dependency_temperature,
                        )
                        loss = loss + lambda_dependency * dependency_loss
                    if lambda_rank > 0:
                        rank_loss = multilabel_pairwise_ranking_loss(
                            out["score_logits"],
                            batch_labels,
                            class_weights=weights,
                            margin=rank_margin,
                            max_negatives=rank_max_negatives,
                        )
                        loss = loss + lambda_rank * rank_loss
                    if lambda_tail_rank > 0:
                        tail_rank_loss = tail_hard_negative_ranking_loss(
                            out["score_logits"],
                            batch_labels,
                            tail_indices,
                            margin=tail_rank_margin,
                            max_negatives=tail_rank_max_negatives,
                        )
                        loss = loss + lambda_tail_rank * tail_rank_loss
                    if lambda_tail_teacher_rank > 0 and batch_scores is not None:
                        teacher_logits = _reduce_diffusion_guidance_scores(batch_scores)
                        tail_teacher_rank_loss = tail_teacher_guided_ranking_loss(
                            out["logits"],
                            batch_labels,
                            teacher_logits,
                            tail_indices,
                            margin=tail_teacher_rank_margin,
                            max_negatives=tail_teacher_rank_max_negatives,
                            positive_quantile=tail_teacher_positive_quantile,
                            teacher_margin=tail_teacher_margin,
                        )
                        loss = loss + lambda_tail_teacher_rank * tail_teacher_rank_loss
                    if lambda_route_supervision > 0 and batch_scores is not None:
                        route_loss = selective_route_supervision_loss(
                            out.get("score_route"),
                            out["score_logits"],
                            out["anchored_logits"],
                            batch_labels,
                            tail_indices,
                            margin=route_supervision_margin,
                            weight_cap=route_supervision_weight_cap,
                        )
                        loss = loss + lambda_route_supervision * route_loss
                    if lambda_gate > 0:
                        gate_loss = tail_gate_regularization(
                            out["gate"],
                            tail_classes,
                            labels=batch_labels,
                            non_tail_sparse_weight=gate_non_tail_sparse_weight,
                            negative_sparse_weight=gate_negative_sparse_weight,
                        )
                        loss = loss + lambda_gate * gate_loss
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total_loss += float(loss.detach().cpu()) * batch_visual.shape[0]
                total_seen += batch_visual.shape[0]
                progress.set_postfix(
                    loss=total_loss / max(total_seen, 1),
                    main=float(main_loss.detach().cpu()),
                    diff=float(diffusion_aux_loss.detach().cpu()),
                    score=float(score_aux_loss.detach().cpu()),
                    rank=float(rank_loss.detach().cpu()),
                    tail_rank=float(tail_rank_loss.detach().cpu()),
                    teacher_rank=float(tail_teacher_rank_loss.detach().cpu()),
                    route=float(route_loss.detach().cpu()),
                    dep=float(dependency_loss.detach().cpu()),
                    gate=float(gate_loss.detach().cpu()),
                )
                if interrupt_state.requested:
                    save_latest(interrupted=True)
                    raise KeyboardInterrupt(f"Interrupted during LAD head epoch {epoch + 1}")

            epoch_metrics: dict[str, Any] = {"epoch": epoch + 1, "loss": total_loss / max(total_seen, 1)}
            if val_visual is not None and val_diffusion is not None and val_baseline_logits is not None and val_labels is not None:
                val_metrics = evaluate_lad_head(
                    head,
                    val_visual,
                    val_diffusion,
                    val_baseline_logits,
                    val_labels,
                    device,
                    cfg,
                    diffusion_scores=val_scores,
                    class_split=class_split,
                    counts=train_counts,
                    tail_classes=tail_classes,
                )
                epoch_metrics.update({f"val_{key}": value for key, value in val_metrics.items() if isinstance(value, (int, float))})
                current_metric = float(val_metrics.get(selection_metric, 0.0))
                if save_best and current_metric > best_metric + min_delta:
                    best_metric = current_metric
                    best_metrics = val_metrics.copy()
                    no_improve = 0
                    torch_save(
                        {
                            "model": head.state_dict(),
                            "config": cfg,
                            "model_kwargs": model_kwargs,
                            "history": history + [epoch_metrics],
                            "best_metric": best_metric,
                            "best_metrics": best_metrics,
                        },
                        best_path,
                    )
                elif save_best:
                    no_improve += 1
                print(
                    f"[lad_head][epoch {epoch + 1}] "
                    f"train_loss={epoch_metrics['loss']:.6f} "
                    f"val_mAP={float(val_metrics.get('mAP', 0.0)):.6f} "
                    f"baseline_mAP={float(val_metrics.get('baseline_mAP', 0.0)):.6f} "
                    f"visual_mAP={float(val_metrics.get('visual_branch_mAP', 0.0)):.6f} "
                    f"diffusion_mAP={float(val_metrics.get('diffusion_branch_mAP', 0.0)):.6f} "
                    f"score_mAP={float(val_metrics.get('score_branch_mAP', 0.0)):.6f} "
                    f"score_tail_AP={float(val_metrics.get('score_branch_tail_AP', 0.0)):.6f} "
                    f"tail_AP={float(val_metrics.get('tail_AP', 0.0)):.6f} "
                    f"tail_diff_weight={float(val_metrics.get('tail_diffusion_logit_weight', 0.0)):.6f} "
                    f"route={float(val_metrics.get('tail_score_route_mean', 0.0)):.6f} "
                    f"selection_{selection_metric}={current_metric:.6f} "
                    f"score_vs_base={float(val_metrics.get('score_gain_over_baseline_mAP', 0.0)):.6f} "
                    f"score_tail_vs_base={float(val_metrics.get('score_gain_over_baseline_tail_AP', 0.0)):.6f} "
                    f"final_vs_score={float(val_metrics.get('final_gain_over_score_mAP', 0.0)):.6f} "
                    f"gain={float(val_metrics.get('diffusion_gain_mAP', 0.0)):.6f} "
                    f"vs_base={float(val_metrics.get('gain_over_baseline_mAP', 0.0)):.6f}",
                    flush=True,
                )
            history.append(epoch_metrics)
            save_latest(interrupted=False)
            if save_best and patience > 0 and no_improve >= patience:
                print(f"LAD head early stop: no val mAP improvement for {patience} epochs")
                break

    latest_path = dirs["checkpoints"] / "lad_head.pt"
    torch_save(
        {
            "model": head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "config": cfg,
            "model_kwargs": model_kwargs,
            "history": history,
        },
        latest_path,
    )
    checkpoint_path = best_path if save_best and best_path.exists() else latest_path
    final_metrics = best_metrics if checkpoint_path == best_path else (history[-1] if history else {})
    final_metrics = dict(final_metrics)
    final_metrics["checkpoint"] = str(checkpoint_path)
    final_metrics["tail_classes"] = tail_classes
    save_json(final_metrics, dirs["logs"] / "lad_head_metrics.json")
    return {"checkpoint": checkpoint_path, "metrics": final_metrics}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/voc_4gb.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
