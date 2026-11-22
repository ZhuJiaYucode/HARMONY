from __future__ import annotations

import numpy as np
import torch

from src.utils.metric_protocol import AP_PROTOCOL


def average_precision_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(bool).reshape(-1)
    y_score = np.asarray(y_score).reshape(-1)
    if y_true.shape != y_score.shape:
        raise ValueError(f"y_true and y_score must have the same shape, got {y_true.shape} and {y_score.shape}")
    positives = int(y_true.sum())
    if positives == 0:
        return float("nan")

    # AP is defined over score thresholds. Equal scores therefore form one
    # operating point; processing tied samples individually makes AP depend on
    # their input order and can inflate constant-score controls.
    order = np.argsort(-y_score, kind="mergesort")
    sorted_score = y_score[order]
    sorted_true = y_true[order]
    tp = np.cumsum(sorted_true)
    threshold_ends = np.r_[np.flatnonzero(np.diff(sorted_score)), len(sorted_score) - 1]
    tp_at_threshold = tp[threshold_ends].astype(np.float64)
    predictions_at_threshold = threshold_ends.astype(np.float64) + 1.0
    precision = tp_at_threshold / predictions_at_threshold
    recall_gain = np.diff(np.r_[0.0, tp_at_threshold]) / positives
    return float(np.sum(recall_gain * precision))


def per_class_ap(probs: torch.Tensor, labels: torch.Tensor) -> list[float]:
    probs_np = probs.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()
    return [average_precision_binary(labels_np[:, c], probs_np[:, c]) for c in range(labels_np.shape[1])]


def map_score(probs: torch.Tensor, labels: torch.Tensor) -> float:
    values = np.array(per_class_ap(probs, labels), dtype=np.float64)
    if np.all(np.isnan(values)):
        return 0.0
    return float(np.nanmean(values))


def prediction_mask(probs: torch.Tensor, threshold: float = 0.5, topk: int | None = None) -> torch.Tensor:
    if topk is not None and topk > 0:
        pred = torch.zeros_like(probs, dtype=torch.bool)
        indices = torch.topk(probs, k=min(topk, probs.shape[1]), dim=1).indices
        pred.scatter_(1, indices, True)
        return pred
    return (probs >= threshold).bool()


def f1_scores(
    probs: torch.Tensor,
    labels: torch.Tensor,
    threshold: float = 0.5,
    topk: int | None = None,
) -> dict[str, float]:
    pred = prediction_mask(probs, threshold=threshold, topk=topk)
    target = labels.bool()
    tp = (pred & target).sum(dim=0).float()
    fp = (pred & ~target).sum(dim=0).float()
    fn = (~pred & target).sum(dim=0).float()
    per_precision = tp / (tp + fp).clamp_min(1)
    per_recall = tp / (tp + fn).clamp_min(1)
    cp = per_precision.mean().item()
    cr = per_recall.mean().item()
    cf1 = (2 * cp * cr / max(cp + cr, 1e-12))

    overall_tp = tp.sum()
    overall_fp = fp.sum()
    overall_fn = fn.sum()
    op = (overall_tp / (overall_tp + overall_fp).clamp_min(1)).item()
    or_ = (overall_tp / (overall_tp + overall_fn).clamp_min(1)).item()
    of1 = (2 * op * or_ / max(op + or_, 1e-12))

    per_class = []
    for c in range(labels.shape[1]):
        tp_c = (pred[:, c] & target[:, c]).sum().float()
        fp_c = (pred[:, c] & ~target[:, c]).sum().float()
        fn_c = (~pred[:, c] & target[:, c]).sum().float()
        per_class.append((2 * tp_c / (2 * tp_c + fp_c + fn_c).clamp_min(1)).item())
    return {
        "CP": float(cp),
        "CR": float(cr),
        "CF1": float(cf1),
        "OP": float(op),
        "OR": float(or_),
        "OF1": float(of1),
        "micro_f1": float(of1),
        "macro_f1": float(np.mean(per_class)),
    }


def split_class_groups(counts: torch.Tensor, tail_ratio: float = 1 / 3) -> dict[str, list[int]]:
    counts_np = counts.detach().cpu().numpy()
    order = np.argsort(-counts_np)
    c = len(order)
    group = max(1, int(round(c * tail_ratio)))
    return {
        "head": [int(i) for i in order[:group]],
        "medium": [int(i) for i in order[group : c - group]],
        "tail": [int(i) for i in order[c - group :]],
    }


def head_mid_tail_ap(per_ap: list[float], counts: torch.Tensor) -> dict[str, float]:
    groups = split_class_groups(counts)
    out: dict[str, float] = {}
    arr = np.array(per_ap, dtype=np.float64)
    for name, indices in groups.items():
        values = arr[indices]
        out[f"{name}_AP"] = float(np.nanmean(values)) if not np.all(np.isnan(values)) else 0.0
    out["head_ap"] = out.get("head_AP", 0.0)
    out["mid_ap"] = out.get("medium_AP", 0.0)
    out["tail_ap"] = out.get("tail_AP", 0.0)
    return out


def group_recalls(
    probs: torch.Tensor,
    labels: torch.Tensor,
    groups: dict[str, list[int]],
    threshold: float = 0.5,
    topk: int | None = None,
) -> dict[str, float]:
    pred = prediction_mask(probs, threshold=threshold, topk=topk)
    target = labels.bool()
    tp = (pred & target).sum(dim=0).float()
    fn = (~pred & target).sum(dim=0).float()
    recall = tp / (tp + fn).clamp_min(1)
    out: dict[str, float] = {}
    for name, indices in groups.items():
        if not indices:
            continue
        key = "medium" if name == "middle" else name
        selected = recall[torch.tensor(indices, device=recall.device, dtype=torch.long)]
        out[f"{key}_recall"] = float(selected.mean().item())
    out["tail_recall"] = out.get("tail_recall", 0.0)
    return out


def dependency_fpr(
    probs: torch.Tensor,
    labels: torch.Tensor,
    dependency: torch.Tensor,
    topk: int = 2,
    threshold: float = 0.5,
) -> dict[str, float | list[dict[str, float | int]]]:
    pair_values = []
    pred = probs > threshold
    labels_bool = labels.bool()
    for cls in range(labels.shape[1]):
        scores = dependency[:, cls].clone()
        scores[cls] = -float("inf")
        neighbors = torch.topk(scores, k=min(topk, labels.shape[1] - 1)).indices.tolist()
        for neighbor in neighbors:
            if not torch.isfinite(scores[neighbor]) or scores[neighbor] <= 0:
                continue
            mask = labels_bool[:, neighbor] & ~labels_bool[:, cls]
            denom = int(mask.sum().item())
            if denom == 0:
                continue
            fpr = float((pred[:, cls] & mask).sum().item() / denom)
            mean_score = float(probs[mask, cls].mean().item())
            pair_values.append(
                {
                    "source": int(neighbor),
                    "target": int(cls),
                    "fpr": fpr,
                    "mean_score": mean_score,
                    "n": denom,
                }
            )
    avg = float(np.mean([p["fpr"] for p in pair_values])) if pair_values else 0.0
    avg_score = float(np.mean([p["mean_score"] for p in pair_values])) if pair_values else 0.0
    return {
        "average_dependency_fpr": avg,
        "average_dependency_mean_score": avg_score,
        "dependency_mean_score": avg_score,
        "pair_fpr": pair_values,
        "pair_dependency_mean_score": pair_values,
        "per_pair_dependency_FPR": pair_values,
        "per_pair_dependency_mean_score": pair_values,
    }


def evaluate_multilabel(
    logits: torch.Tensor,
    labels: torch.Tensor,
    threshold: float = 0.5,
    counts: torch.Tensor | None = None,
    dependency: torch.Tensor | None = None,
    topk: int = 2,
    pred_topk: int | None = None,
    class_split: dict[str, list[int]] | None = None,
) -> dict:
    probs = torch.sigmoid(logits.float())
    per_ap = per_class_ap(probs, labels)
    metrics = {
        "mAP": map_score(probs, labels),
        "per_class_AP": [None if np.isnan(v) else float(v) for v in per_ap],
        "per_class_ap": [None if np.isnan(v) else float(v) for v in per_ap],
        "ap_protocol": AP_PROTOCOL,
        "ap_tie_handling": "equal_scores_share_one_threshold",
    }
    metrics.update(f1_scores(probs, labels, threshold=threshold, topk=pred_topk))
    if counts is None:
        counts = labels.sum(dim=0)
    groups_for_recall: dict[str, list[int]]
    if class_split:
        arr = np.array(per_ap, dtype=np.float64)
        for name in ("head", "medium", "middle", "tail"):
            if name in class_split:
                key = "medium" if name == "middle" else name
                values = arr[class_split[name]]
                metrics[f"{key}_AP"] = float(np.nanmean(values)) if not np.all(np.isnan(values)) else 0.0
        metrics["head_ap"] = metrics.get("head_AP", 0.0)
        metrics["mid_ap"] = metrics.get("medium_AP", 0.0)
        metrics["tail_ap"] = metrics.get("tail_AP", 0.0)
        metrics["class_split"] = class_split
        groups_for_recall = {
            ("medium" if name == "middle" else name): [int(idx) for idx in indices]
            for name, indices in class_split.items()
            if name in {"head", "medium", "middle", "tail"}
        }
    else:
        metrics.update(head_mid_tail_ap(per_ap, counts))
        groups_for_recall = split_class_groups(counts)
    metrics.update(group_recalls(probs, labels, groups_for_recall, threshold=threshold, topk=pred_topk))
    metrics["class_counts"] = [float(x) for x in counts.detach().cpu().tolist()]
    if dependency is not None:
        dep = dependency_fpr(probs, labels, dependency, topk=topk, threshold=threshold)
        metrics.update(dep)
        metrics["dependency_FPR"] = dep["average_dependency_fpr"]
    return metrics
