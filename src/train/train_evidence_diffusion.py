from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.models import EvidenceVectorDenoiser
from src.train.train_lad_head import (
    load_diffusion_score_split,
    load_lad_head_from_checkpoint,
    load_lad_split,
    multilabel_pairwise_ranking_loss,
    resolve_tail_classes,
)
from src.utils.config import get_section, load_config
from src.utils.io import save_json, torch_load, torch_save
from src.utils.losses import class_balanced_weights
from src.utils.memory import autocast_context, get_device
from src.utils.metrics import evaluate_multilabel
from src.utils.seed import set_seed
from src.train.common import output_dirs


def _alpha_bars(timesteps: int, beta_start: float, beta_end: float) -> torch.Tensor:
    betas = torch.linspace(float(beta_start), float(beta_end), int(timesteps))
    return torch.cumprod(1.0 - betas, dim=0)


def _label_probs(labels: torch.Tensor, pos: float, neg: float) -> torch.Tensor:
    labels = labels.float()
    return labels * float(pos) + (1.0 - labels) * float(neg)


def _mask_condition(
    condition: torch.Tensor,
    labels: torch.Tensor,
    tail_mask: torch.Tensor,
    cfg: dict[str, Any],
    class_prior: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    base_prob = float(cfg.get("mask_prob", 0.25))
    tail_prob = float(cfg.get("tail_mask_prob", 0.75))
    positive_tail_prob = float(cfg.get("positive_tail_mask_prob", tail_prob))
    random = torch.rand_like(condition)
    prob = torch.full_like(condition, base_prob)
    tail = tail_mask.to(device=condition.device, dtype=torch.bool).view(1, -1)
    prob = torch.where(tail, torch.full_like(prob, tail_prob), prob)
    positive_tail = tail & (labels > 0)
    prob = torch.where(positive_tail, torch.full_like(prob, positive_tail_prob), prob)
    observed = (random >= prob).float()
    if bool(cfg.get("always_condition_non_tail", True)):
        observed = torch.where(tail, observed, torch.ones_like(observed))
    fill = class_prior.to(device=condition.device, dtype=condition.dtype).view(1, -1)
    masked = condition * observed + fill * (1.0 - observed)
    return masked, observed


def _diffuse(x0: torch.Tensor, alpha_bars: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    t = torch.randint(0, alpha_bars.numel(), (x0.shape[0],), device=x0.device)
    noise = torch.randn_like(x0)
    alpha = alpha_bars.to(device=x0.device, dtype=x0.dtype)[t].view(-1, 1)
    x_t = alpha.sqrt() * x0 + (1.0 - alpha).sqrt() * noise
    return x_t, t


def _tail_tensor(num_classes: int, tail_classes: list[int], device: torch.device) -> torch.Tensor:
    mask = torch.zeros(num_classes, dtype=torch.bool, device=device)
    if tail_classes:
        mask[torch.tensor(tail_classes, dtype=torch.long, device=device)] = True
    return mask


@torch.no_grad()
def _collect_lad_source_logits(
    source_config: dict[str, Any],
    split: str,
    device: torch.device,
    checkpoint_path: str | Path | None,
    branch: str,
    batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    visual, diffusion, baseline_logits, labels, meta = load_lad_split(source_config, split)
    branch = str(branch or "logits").lower()
    if branch in {"baseline", "base"}:
        return baseline_logits.float(), labels.float()

    head = load_lad_head_from_checkpoint(source_config, device, checkpoint_path=checkpoint_path)
    diffusion_scores = load_diffusion_score_split(
        source_config,
        split,
        labels,
        image_ids=meta.get("image_ids"),
    )
    tensors = [visual.float(), diffusion.float(), baseline_logits.float(), labels.float()]
    if diffusion_scores is not None:
        tensors.append(diffusion_scores.float())
    loader = DataLoader(TensorDataset(*tensors), batch_size=int(batch_size), shuffle=False)
    chunks: list[torch.Tensor] = []
    for batch in loader:
        batch_visual, batch_diffusion, batch_baseline, _ = batch[:4]
        batch_scores = batch[4] if len(batch) > 4 else None
        out = head(
            batch_visual.to(device).float(),
            batch_diffusion.to(device).float(),
            baseline_logits=batch_baseline.to(device).float(),
            diffusion_scores=batch_scores.to(device).float() if batch_scores is not None else None,
        )
        if branch in {"final", "logits"}:
            selected = out["logits"]
        elif branch in {"diffusion", "diffusion_logits"}:
            selected = out["diffusion_logits"]
        elif branch in {"visual", "visual_logits"}:
            selected = out["visual_logits"]
        elif branch in {"score", "score_logits"}:
            selected = out["score_logits"]
        else:
            raise ValueError(
                "evidence_diffusion.source_branch must be one of: "
                "final, diffusion, visual, score, baseline"
            )
        chunks.append(selected.detach().cpu())
    return torch.cat(chunks, dim=0).float(), labels.float()


def _source_logits_for_split(
    config: dict[str, Any],
    split: str,
    fallback_logits: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    cfg = get_section(config, "evidence_diffusion")
    source = str(cfg.get("source_logit", "baseline")).lower()
    if source in {"baseline", "weak_baseline", "feature_cache", "base"}:
        return fallback_logits.float()
    if source not in {"lad_checkpoint", "lad", "clean_lad"}:
        raise ValueError("evidence_diffusion.source_logit must be baseline or lad_checkpoint")

    source_config_path = cfg.get("source_config")
    source_config = load_config(source_config_path) if source_config_path else config
    source_logits, source_labels = _collect_lad_source_logits(
        source_config,
        split,
        device,
        checkpoint_path=cfg.get("source_checkpoint"),
        branch=str(cfg.get("source_branch", "final")),
        batch_size=int(cfg.get("source_eval_batch_size", cfg.get("eval_batch_size", cfg.get("batch_size", 512)))),
    )
    if source_labels.shape != labels.shape or not torch.equal(source_labels.bool(), labels.bool()):
        raise ValueError(f"source labels differ from training labels for split={split}")
    return source_logits.float()


@torch.no_grad()
def _predict_logits(
    model: EvidenceVectorDenoiser,
    baseline_logits: torch.Tensor,
    class_prior: torch.Tensor,
    tail_mask: torch.Tensor,
    cfg: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval()
    batch_size = int(cfg.get("eval_batch_size", cfg.get("batch_size", 512)))
    restore_t = int(cfg.get("restore_timestep", max(0, int(cfg.get("timesteps", 50)) // 2)))
    tail_weight = float(cfg.get("tail_restore_weight", 0.75))
    tail_floor = float(cfg.get("tail_restore_floor", 0.0))
    non_tail_weight = float(cfg.get("non_tail_restore_weight", 0.0))
    route_temp = float(cfg.get("route_temperature", 2.5))
    route_margin = float(cfg.get("route_margin", 0.0))
    route_mode = str(cfg.get("route_mode", "positive")).lower()
    residual_scale = float(cfg.get("residual_scale", 1.0))
    outputs = []
    final_outputs = []
    route_outputs = []
    loader = DataLoader(TensorDataset(baseline_logits.float()), batch_size=batch_size, shuffle=False)
    for (batch_logits,) in loader:
        batch_logits = batch_logits.to(device).float()
        condition = torch.sigmoid(batch_logits)
        observed = torch.ones_like(condition)
        if bool(cfg.get("mask_tail_at_inference", True)):
            observed = torch.where(tail_mask.view(1, -1), torch.zeros_like(observed), observed)
        masked = condition * observed + class_prior.to(device=device).view(1, -1) * (1.0 - observed)
        t = torch.full((condition.shape[0],), restore_t, device=device, dtype=torch.long)
        residual_logits = model(
            masked,
            t,
            masked,
            observed,
            class_prior.to(device=device),
            tail_mask,
        )
        clean_logits = batch_logits + residual_scale * residual_logits
        delta = clean_logits - batch_logits
        if route_mode in {"abs", "magnitude", "signed_abs"}:
            route_signal = delta.abs()
        elif route_mode in {"constant", "all"}:
            route_signal = torch.full_like(delta, 1.0)
        elif route_mode in {"positive", "pos", "raise"}:
            route_signal = delta
        else:
            raise ValueError("evidence_diffusion.route_mode must be positive, magnitude, or constant")
        route = torch.sigmoid(route_temp * (route_signal - route_margin))
        tail_route = tail_floor + (1.0 - tail_floor) * route
        weights = torch.full_like(route, non_tail_weight)
        weights = torch.where(tail_mask.view(1, -1), torch.full_like(weights, tail_weight) * tail_route, weights)
        final = batch_logits + weights * (clean_logits - batch_logits)
        outputs.append(clean_logits.cpu())
        final_outputs.append(final.cpu())
        route_outputs.append(weights.cpu())
    return torch.cat(final_outputs, dim=0), torch.cat(outputs, dim=0), torch.cat(route_outputs, dim=0)


@torch.no_grad()
def evaluate_evidence_diffusion(
    model: EvidenceVectorDenoiser,
    baseline_logits: torch.Tensor,
    labels: torch.Tensor,
    class_prior: torch.Tensor,
    tail_mask: torch.Tensor,
    device: torch.device,
    config: dict[str, Any],
    class_split: dict[str, list[int]] | None,
    counts: torch.Tensor,
    weak_baseline_logits: torch.Tensor | None = None,
) -> dict[str, Any]:
    cfg = get_section(config, "evidence_diffusion")
    final_logits, clean_logits, route = _predict_logits(model, baseline_logits, class_prior, tail_mask, cfg, device)
    eval_cfg = get_section(config, "eval")
    metrics = evaluate_multilabel(
        final_logits,
        labels,
        threshold=float(eval_cfg.get("threshold", 0.5)),
        counts=counts,
        pred_topk=eval_cfg.get("topk"),
        class_split=class_split,
    )
    report_baseline_logits = weak_baseline_logits if weak_baseline_logits is not None else baseline_logits
    baseline_metrics = evaluate_multilabel(
        report_baseline_logits,
        labels,
        threshold=float(eval_cfg.get("threshold", 0.5)),
        counts=counts,
        pred_topk=eval_cfg.get("topk"),
        class_split=class_split,
    )
    anchor_metrics = evaluate_multilabel(
        baseline_logits,
        labels,
        threshold=float(eval_cfg.get("threshold", 0.5)),
        counts=counts,
        pred_topk=eval_cfg.get("topk"),
        class_split=class_split,
    )
    diffusion_metrics = evaluate_multilabel(
        clean_logits,
        labels,
        threshold=float(eval_cfg.get("threshold", 0.5)),
        counts=counts,
        pred_topk=eval_cfg.get("topk"),
        class_split=class_split,
    )
    for key, value in baseline_metrics.items():
        if isinstance(value, (int, float)):
            metrics[f"baseline_{key}"] = float(value)
    for key, value in anchor_metrics.items():
        if isinstance(value, (int, float)):
            metrics[f"anchor_{key}"] = float(value)
    for key, value in diffusion_metrics.items():
        if isinstance(value, (int, float)):
            metrics[f"diffusion_branch_{key}"] = float(value)
    metrics["gain_over_baseline_mAP"] = float(metrics.get("mAP", 0.0) - baseline_metrics.get("mAP", 0.0))
    if "tail_AP" in metrics and "tail_AP" in baseline_metrics:
        metrics["gain_over_baseline_tail_AP"] = float(metrics["tail_AP"] - baseline_metrics["tail_AP"])
    metrics["gain_over_anchor_mAP"] = float(metrics.get("mAP", 0.0) - anchor_metrics.get("mAP", 0.0))
    if "tail_AP" in metrics and "tail_AP" in anchor_metrics:
        metrics["gain_over_anchor_tail_AP"] = float(metrics["tail_AP"] - anchor_metrics["tail_AP"])
    metrics["diffusion_gain_mAP"] = float(metrics.get("mAP", 0.0) - baseline_metrics.get("mAP", 0.0))
    if "tail_AP" in metrics and "tail_AP" in baseline_metrics:
        metrics["diffusion_gain_tail_AP"] = float(metrics["tail_AP"] - baseline_metrics["tail_AP"])
    tail_route = route[:, tail_mask.cpu()]
    metrics["tail_restore_route_mean"] = float(tail_route.mean().item()) if tail_route.numel() else 0.0
    metrics["tail_restore_route_active20"] = float((tail_route > 0.2).float().mean().item()) if tail_route.numel() else 0.0
    return metrics


def run(config: str | dict[str, Any]) -> dict[str, Any]:
    cfg = load_config(config)
    set_seed(int(cfg.get("seed", 42)))
    dirs = output_dirs(cfg)
    evidence_cfg = get_section(cfg, "evidence_diffusion")
    device = get_device(str(cfg.get("device", "auto")))
    train_visual, _, train_baseline, labels, train_meta = load_lad_split(cfg, "train")
    del train_visual
    labels = labels.float()
    train_source_logits = _source_logits_for_split(cfg, "train", train_baseline, labels, device)
    class_split = train_meta.get("class_split")
    counts = train_meta.get("class_counts")
    if counts is None:
        counts = labels.sum(dim=0)
    else:
        counts = torch.as_tensor(counts).float()
    tail_classes = resolve_tail_classes(labels, class_split, tail_ratio=float(evidence_cfg.get("tail_ratio", 1 / 3)))
    tail_mask = _tail_tensor(labels.shape[1], tail_classes, device)
    class_prior = labels.mean(dim=0).clamp(1e-4, 1.0 - 1e-4)
    alpha_bars = _alpha_bars(
        int(evidence_cfg.get("timesteps", 50)),
        float(evidence_cfg.get("beta_start", 1e-4)),
        float(evidence_cfg.get("beta_end", 0.02)),
    )
    model = EvidenceVectorDenoiser(
        num_classes=labels.shape[1],
        hidden_dim=int(evidence_cfg.get("hidden_dim", 512)),
        layers=int(evidence_cfg.get("layers", 4)),
        time_dim=int(evidence_cfg.get("time_dim", 128)),
        dropout=float(evidence_cfg.get("dropout", 0.1)),
    ).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=float(evidence_cfg.get("lr", 1e-3)),
        weight_decay=float(evidence_cfg.get("weight_decay", 1e-4)),
    )
    amp = bool(evidence_cfg.get("amp", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    weights = class_balanced_weights(labels, beta=float(evidence_cfg.get("class_balanced_beta", 0.9995))).float()
    weights = 1.0 + float(evidence_cfg.get("lambda_lt", 1.0)) * (weights - 1.0)
    weights = weights.clamp_min(float(evidence_cfg.get("min_class_weight", 0.05)))
    tail_indices = torch.tensor(tail_classes, dtype=torch.long, device=device)
    train_dataset = TensorDataset(train_source_logits.float(), labels.float())
    loader = DataLoader(
        train_dataset,
        batch_size=int(evidence_cfg.get("batch_size", 512)),
        shuffle=True,
        drop_last=False,
    )
    val_visual = val_baseline = val_source_logits = val_labels = None
    if bool(evidence_cfg.get("save_best", True)):
        val_visual, _, val_baseline, val_labels, _ = load_lad_split(cfg, "val")
        del val_visual
        val_source_logits = _source_logits_for_split(cfg, "val", val_baseline, val_labels.float(), device)
    best_metric = -1.0
    best_metrics: dict[str, Any] = {}
    history: list[dict[str, Any]] = []
    best_path = dirs["checkpoints"] / "evidence_diffusion_best.pt"
    latest_path = dirs["checkpoints"] / "evidence_diffusion_latest.pt"
    selection_metric = str(evidence_cfg.get("selection_metric", "tail_AP"))
    patience = int(evidence_cfg.get("early_stop_patience", 40))
    min_delta = float(evidence_cfg.get("min_delta", 1e-5))
    no_improve = 0
    epochs = int(evidence_cfg.get("epochs", 160))
    pos_prob = float(evidence_cfg.get("target_pos_prob", 0.985))
    neg_prob = float(evidence_cfg.get("target_neg_prob", 0.015))
    lambda_label = float(evidence_cfg.get("lambda_label", 1.5))
    lambda_self = float(evidence_cfg.get("lambda_self", 0.5))
    lambda_mse = float(evidence_cfg.get("lambda_mse", 0.5))
    lambda_tail_rank = float(evidence_cfg.get("lambda_tail_rank", 0.5))
    rank_margin = float(evidence_cfg.get("tail_rank_margin", 0.4))
    residual_scale = float(evidence_cfg.get("residual_scale", 1.0))

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_seen = 0
        progress = tqdm(loader, desc=f"evidence diffusion epoch {epoch + 1}/{epochs}", leave=False)
        for batch_logits, batch_labels in progress:
            batch_logits = batch_logits.to(device).float()
            batch_labels = batch_labels.to(device).float()
            condition = torch.sigmoid(batch_logits)
            x0_label = _label_probs(batch_labels, pos_prob, neg_prob)
            masked_condition, observed = _mask_condition(condition, batch_labels, tail_mask, evidence_cfg, class_prior)
            x_t, t = _diffuse(x0_label, alpha_bars)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, amp):
                pred_residual = model(
                    x_t,
                    t,
                    masked_condition,
                    observed,
                    class_prior.to(device),
                    tail_mask,
                )
                pred_logits = batch_logits + residual_scale * pred_residual
                label_weight = weights.to(device=device).view(1, -1)
                bce = F.binary_cross_entropy_with_logits(
                    pred_logits,
                    batch_labels,
                    weight=label_weight,
                    reduction="mean",
                )
                mse = F.mse_loss(torch.sigmoid(pred_logits), x0_label)
                self_t = torch.randint(0, alpha_bars.numel(), (condition.shape[0],), device=device)
                self_noise = torch.randn_like(condition)
                self_alpha = alpha_bars.to(device=device, dtype=condition.dtype)[self_t].view(-1, 1)
                self_xt = self_alpha.sqrt() * condition + (1.0 - self_alpha).sqrt() * self_noise
                self_residual = model(
                    self_xt,
                    self_t,
                    masked_condition,
                    observed,
                    class_prior.to(device),
                    tail_mask,
                )
                self_pred_logits = batch_logits + residual_scale * self_residual
                self_loss = F.mse_loss(torch.sigmoid(self_pred_logits), condition)
                rank_loss = multilabel_pairwise_ranking_loss(
                    pred_logits.index_select(1, tail_indices),
                    batch_labels.index_select(1, tail_indices),
                    margin=rank_margin,
                    max_negatives=int(evidence_cfg.get("tail_rank_max_negatives", 384)),
                )
                loss = lambda_label * bce + lambda_mse * mse + lambda_self * self_loss + lambda_tail_rank * rank_loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach().cpu()) * batch_logits.shape[0]
            total_seen += batch_logits.shape[0]
            progress.set_postfix(loss=total_loss / max(total_seen, 1), bce=float(bce.detach().cpu()))

        epoch_metrics: dict[str, Any] = {"epoch": epoch + 1, "loss": total_loss / max(total_seen, 1)}
        if val_baseline is not None and val_labels is not None:
            val_metrics = evaluate_evidence_diffusion(
                model,
                val_source_logits,
                val_labels,
                class_prior,
                tail_mask,
                device,
                cfg,
                class_split,
                counts,
                weak_baseline_logits=val_baseline,
            )
            epoch_metrics.update({f"val_{k}": v for k, v in val_metrics.items() if isinstance(v, (int, float))})
            current_metric = float(val_metrics.get(selection_metric, 0.0))
            if current_metric > best_metric + min_delta:
                best_metric = current_metric
                best_metrics = val_metrics.copy()
                no_improve = 0
                torch_save(
                    {
                        "model": model.state_dict(),
                        "config": cfg,
                        "tail_classes": tail_classes,
                        "class_prior": class_prior,
                        "history": history + [epoch_metrics],
                        "best_metric": best_metric,
                    },
                    best_path,
                )
            else:
                no_improve += 1
            print(
                f"[evidence_diffusion][epoch {epoch + 1}] "
                f"train_loss={epoch_metrics['loss']:.6f} "
                f"val_mAP={float(val_metrics.get('mAP', 0.0)):.6f} "
                f"tail_AP={float(val_metrics.get('tail_AP', 0.0)):.6f} "
                f"baseline_mAP={float(val_metrics.get('baseline_mAP', 0.0)):.6f} "
                f"baseline_tail={float(val_metrics.get('baseline_tail_AP', 0.0)):.6f} "
                f"anchor_mAP={float(val_metrics.get('anchor_mAP', 0.0)):.6f} "
                f"anchor_tail={float(val_metrics.get('anchor_tail_AP', 0.0)):.6f} "
                f"diff_branch_mAP={float(val_metrics.get('diffusion_branch_mAP', 0.0)):.6f} "
                f"diff_branch_tail={float(val_metrics.get('diffusion_branch_tail_AP', 0.0)):.6f} "
                f"gain={float(val_metrics.get('gain_over_baseline_mAP', 0.0)):.6f} "
                f"tail_gain={float(val_metrics.get('gain_over_baseline_tail_AP', 0.0)):.6f} "
                f"anchor_gain={float(val_metrics.get('gain_over_anchor_mAP', 0.0)):.6f} "
                f"anchor_tail_gain={float(val_metrics.get('gain_over_anchor_tail_AP', 0.0)):.6f} "
                f"route={float(val_metrics.get('tail_restore_route_mean', 0.0)):.6f} "
                f"selection_{selection_metric}={current_metric:.6f}",
                flush=True,
            )
        history.append(epoch_metrics)
        torch_save(
            {
                "model": model.state_dict(),
                "config": cfg,
                "tail_classes": tail_classes,
                "class_prior": class_prior,
                "history": history,
                "best_metric": best_metric,
            },
            latest_path,
        )
        if patience > 0 and no_improve >= patience:
            print(f"Evidence diffusion early stop: no {selection_metric} improvement for {patience} epochs", flush=True)
            break

    checkpoint_path = best_path if best_path.exists() else latest_path
    checkpoint = torch_load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"], strict=False)
    test_visual, _, test_baseline, test_labels, _ = load_lad_split(cfg, "test")
    del test_visual
    test_source_logits = _source_logits_for_split(cfg, "test", test_baseline, test_labels.float(), device)
    test_metrics = evaluate_evidence_diffusion(
        model,
        test_source_logits,
        test_labels,
        class_prior,
        tail_mask,
        device,
        cfg,
        class_split,
        counts,
        weak_baseline_logits=test_baseline,
    )
    test_metrics["checkpoint"] = str(checkpoint_path)
    test_metrics["tail_classes"] = tail_classes
    test_metrics["source_logit"] = str(evidence_cfg.get("source_logit", "baseline"))
    test_metrics["source_branch"] = str(evidence_cfg.get("source_branch", "baseline"))
    test_metrics["source_checkpoint"] = str(evidence_cfg.get("source_checkpoint", ""))
    test_metrics["best_val_metrics"] = best_metrics
    save_json(test_metrics, dirs["logs"] / "evidence_diffusion_metrics.json")
    save_json({"history": history}, dirs["logs"] / "evidence_diffusion_history.json")
    print(
        "[evidence_diffusion][test] "
        f"mAP={float(test_metrics.get('mAP', 0.0)):.6f} "
        f"tail_AP={float(test_metrics.get('tail_AP', 0.0)):.6f} "
        f"baseline_mAP={float(test_metrics.get('baseline_mAP', 0.0)):.6f} "
        f"baseline_tail={float(test_metrics.get('baseline_tail_AP', 0.0)):.6f} "
        f"anchor_mAP={float(test_metrics.get('anchor_mAP', 0.0)):.6f} "
        f"anchor_tail={float(test_metrics.get('anchor_tail_AP', 0.0)):.6f} "
        f"gain={float(test_metrics.get('gain_over_baseline_mAP', 0.0)):.6f} "
        f"tail_gain={float(test_metrics.get('gain_over_baseline_tail_AP', 0.0)):.6f} "
        f"anchor_gain={float(test_metrics.get('gain_over_anchor_mAP', 0.0)):.6f} "
        f"anchor_tail_gain={float(test_metrics.get('gain_over_anchor_tail_AP', 0.0)):.6f}",
        flush=True,
    )
    return {"checkpoint": checkpoint_path, "metrics": test_metrics}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
