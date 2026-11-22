from __future__ import annotations

from typing import Any

import torch


def aggregate_repeat_predictions(
    diffusion: torch.Tensor,
    reliability: torch.Tensor,
    fused: torch.Tensor | None,
    spec: dict[str, Any],
) -> dict[str, torch.Tensor]:
    """Aggregate repeat-level predictions with one class-shared rule.

    Inputs use shape [repeat, sample, class]. The same rule and scalar strength are
    applied to every sample and class.
    """
    if diffusion.ndim != 3 or reliability.shape != diffusion.shape:
        raise ValueError("diffusion and reliability must have shape [repeat, sample, class]")
    if fused is not None and fused.shape != diffusion.shape:
        raise ValueError("fused predictions must match diffusion predictions")
    if diffusion.shape[0] < 1:
        raise ValueError("at least one repeat is required")

    kind = str(spec.get("kind", "equal_logit"))
    strength = float(spec.get("strength", 1.0))
    mean_diffusion = diffusion.mean(dim=0)
    mean_reliability = reliability.mean(dim=0)
    mean_fused = fused.mean(dim=0) if fused is not None else None

    if kind == "equal_logit":
        result = {
            "diffusion_logits": mean_diffusion,
            "reliability": mean_reliability,
        }
        if mean_fused is not None:
            result["fused_logits"] = mean_fused
        return result

    if kind == "probability_mean":
        eps = torch.finfo(diffusion.dtype).eps

        def probability_average(values: torch.Tensor) -> torch.Tensor:
            probability = torch.sigmoid(values).mean(dim=0).clamp(eps, 1.0 - eps)
            return torch.logit(probability)

        result = {
            "diffusion_logits": probability_average(diffusion),
            "reliability": mean_reliability,
        }
        if fused is not None:
            result["fused_logits"] = probability_average(fused)
        return result

    if kind == "median_logit":
        result = {
            "diffusion_logits": diffusion.median(dim=0).values,
            "reliability": reliability.median(dim=0).values,
        }
        if fused is not None:
            result["fused_logits"] = fused.median(dim=0).values
        return result

    if kind == "robust_blend":
        median_diffusion = diffusion.median(dim=0).values
        median_reliability = reliability.median(dim=0).values
        result = {
            "diffusion_logits": median_diffusion
            + strength * (mean_diffusion - median_diffusion),
            "reliability": median_reliability
            + strength * (mean_reliability - median_reliability),
        }
        if fused is not None and mean_fused is not None:
            median_fused = fused.median(dim=0).values
            result["fused_logits"] = median_fused + strength * (
                mean_fused - median_fused
            )
        return result

    if kind in {"reliability_softmax", "confidence_softmax"}:
        if kind == "reliability_softmax":
            score = reliability
        else:
            score = (torch.sigmoid(diffusion) - 0.5).abs()
        weights = torch.softmax(strength * score, dim=0)
        result = {
            "diffusion_logits": (weights * diffusion).sum(dim=0),
            "reliability": (weights * reliability).sum(dim=0),
        }
        if fused is not None:
            result["fused_logits"] = (weights * fused).sum(dim=0)
        return result

    raise ValueError(f"unknown repeat aggregation kind: {kind}")


def aggregate_crossfit_members(
    outputs: list[dict[str, torch.Tensor]],
    members: list[dict[str, Any]],
    *,
    fold_repeats: int,
    fold_count: int,
    spec: dict[str, Any],
) -> dict[str, torch.Tensor]:
    if len(outputs) != len(members):
        raise ValueError("cross-fit outputs and member metadata differ")
    grouped: dict[int, list[int]] = {}
    for index, member in enumerate(members):
        grouped.setdefault(int(member["repeat"]), []).append(index)
    if len(grouped) != fold_repeats or any(
        len(indices) != fold_count for indices in grouped.values()
    ):
        raise ValueError("cross-fit repeat groups do not match checkpoint metadata")

    repeat_values: dict[str, list[torch.Tensor]] = {
        "diffusion_logits": [],
        "reliability": [],
        "fused_logits": [],
    }
    for repeat in sorted(grouped):
        indices = grouped[repeat]
        for key in repeat_values:
            repeat_values[key].append(
                torch.stack([outputs[index][key].float() for index in indices]).mean(
                    dim=0
                )
            )
    return aggregate_repeat_predictions(
        torch.stack(repeat_values["diffusion_logits"]),
        torch.stack(repeat_values["reliability"]),
        torch.stack(repeat_values["fused_logits"]),
        spec,
    )
