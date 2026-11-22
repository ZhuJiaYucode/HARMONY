from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any, Iterator

import torch
from torch.nn import functional as F
from torch.optim import AdamW
from torch.utils.data import Subset

from src.models import HarmonyCore, build_sparse_candidate_mask
from src.train.cache_harmony_tokens import harmony_manifest_path
from src.train.common import build_dataset, output_dirs
from src.train.train_semantic_harmony import _class_text_features
from src.utils.config import get_section, load_config
from src.utils.io import save_json, torch_load, torch_save
from src.utils.losses import class_balanced_weights, multilabel_loss_with_logits
from src.utils.memory import autocast_context, get_device, print_gpu_memory
from src.utils.metrics import evaluate_multilabel
from src.utils.seed import set_seed


def _load_manifest(config: dict[str, Any], split: str) -> dict[str, Any]:
    cache_section = get_section(config, "harmony_cache")
    source_output = cache_section.get("token_source_output_dir")
    if source_output:
        path = Path(source_output) / "features" / f"harmony_tokens_{split}_manifest.json"
    else:
        path = harmony_manifest_path(config, split)
    if not path.exists():
        raise FileNotFoundError(f"HARMONY token manifest not found: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not manifest.get("complete"):
        raise RuntimeError(f"HARMONY token manifest is incomplete: {path}")
    return manifest


def _load_shard(item: dict[str, Any]) -> dict[str, Any]:
    path = Path(item["path"])
    if not path.exists():
        raise FileNotFoundError(f"HARMONY token shard not found: {path}")
    return torch_load(path, map_location="cpu")


def _all_train_labels(manifest: dict[str, Any]) -> torch.Tensor:
    return torch.cat([_load_shard(item)["labels"].float() for item in manifest["shards"]], dim=0)


def _inherit_dataset_metadata(
    train_manifest: dict[str, Any],
    evaluation_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Use the train-defined long-tail partition for every evaluation split."""

    result = dict(evaluation_manifest)
    for key in ("class_split", "class_counts"):
        if result.get(key) is None:
            result[key] = train_manifest.get(key)
    if result.get("class_split") is None:
        raise ValueError("HARMONY requires a train-defined class_split for evaluation")
    return result


def _iter_minibatches(
    manifest: dict[str, Any],
    batch_size: int,
    epoch_seed: int,
) -> Iterator[dict[str, Any]]:
    shard_items = list(manifest["shards"])
    random.Random(int(epoch_seed)).shuffle(shard_items)
    generator = torch.Generator(device="cpu").manual_seed(int(epoch_seed))
    for item in shard_items:
        shard = _load_shard(item)
        size = int(shard["tokens"].shape[0])
        order = torch.randperm(size, generator=generator)
        for start in range(0, size, int(batch_size)):
            indices = order[start : start + int(batch_size)]
            yield {
                "tokens": shard["tokens"][indices],
                "timesteps": shard["timesteps"][indices],
                "labels": shard["labels"][indices],
                "visual_logits": shard["visual_logits"][indices],
            }


def _build_model(
    config: dict[str, Any],
    train_manifest: dict[str, Any],
    train_labels: torch.Tensor,
    class_semantics: torch.Tensor | None = None,
) -> tuple[HarmonyCore, dict[str, Any], torch.Tensor]:
    section = get_section(config, "harmony")
    num_classes = int(train_labels.shape[1])
    pairwise_enabled = bool(section.get("pairwise_enabled", False))
    if pairwise_enabled:
        candidate_mask = build_sparse_candidate_mask(
            train_labels,
            top_k=int(section.get("pairwise_top_k", 5)),
            min_cooccurrence=int(section.get("pairwise_min_cooccurrence", 2)),
        )
    else:
        candidate_mask = torch.zeros(num_classes, num_classes, dtype=torch.bool)
    model_kwargs = {
        "num_classes": num_classes,
        "token_dim": int(train_manifest["token_dim"]),
        "num_levels": int(train_manifest["num_levels"]),
        "rank": int(section.get("rank", 32)),
        "query_dim": int(section.get("query_dim", 64)),
        "pair_dim": int(section.get("pair_dim", 32)),
        "mean_field_iterations": int(section.get("mean_field_iterations", 3)),
        "low_rank_shared": bool(section.get("low_rank_shared", True)),
        "pairwise_enabled": pairwise_enabled,
        "dropout": float(section.get("dropout", 0.0)),
        "max_timestep": int(section.get("max_timestep", 1000)),
        "class_semantics": class_semantics,
    }
    model = HarmonyCore(candidate_mask=candidate_mask, **model_kwargs)
    return model, model_kwargs, candidate_mask


def _dataset_class_names(config: dict[str, Any]) -> list[str]:
    dataset = build_dataset(config, "train")
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    names = getattr(dataset, "classes", None)
    if names is None:
        raise ValueError("HARMONY semantic codes require dataset.classes")
    return [str(name) for name in names]


@torch.no_grad()
def _update_ema(teacher: torch.nn.Module, student: torch.nn.Module, decay: float) -> None:
    teacher_state = teacher.state_dict()
    student_state = student.state_dict()
    for key, teacher_value in teacher_state.items():
        student_value = student_state[key].detach()
        if teacher_value.is_floating_point():
            teacher_value.mul_(float(decay)).add_(student_value, alpha=1.0 - float(decay))
        else:
            teacher_value.copy_(student_value)


def _loss_from_config(
    logits: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    section: dict[str, Any],
) -> torch.Tensor:
    weight_mode = str(section.get("class_weight_mode", "all")).lower()
    if weight_mode not in {"all", "positive", "none"}:
        raise ValueError("harmony.class_weight_mode must be all, positive, or none")
    return multilabel_loss_with_logits(
        logits,
        labels,
        loss_type=str(section.get("loss", "asl")),
        weight=weights if weight_mode == "all" else None,
        positive_weight=weights if weight_mode == "positive" else None,
        gamma_pos=float(section.get("asl_gamma_pos", 0.0)),
        gamma_neg=float(section.get("asl_gamma_neg", 4.0)),
        clip=float(section.get("asl_clip", 0.05)),
        focal_gamma=float(section.get("focal_gamma", 2.0)),
        db_neg_scale=float(section.get("db_neg_scale", 2.0)),
        db_neg_margin=float(section.get("db_neg_margin", 0.05)),
    )


@torch.no_grad()
def _evaluate(
    model: HarmonyCore,
    manifest: dict[str, Any],
    device: torch.device,
    batch_size: int,
    counts: torch.Tensor,
    fusion_weights: list[float],
    selection_metric: str,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    model.eval()
    diffusion_logits: list[torch.Tensor] = []
    visual_logits: list[torch.Tensor] = []
    labels_all: list[torch.Tensor] = []
    fused_by_weight: dict[float, list[torch.Tensor]] = {float(value): [] for value in fusion_weights}
    for item in manifest["shards"]:
        shard = _load_shard(item)
        size = int(shard["tokens"].shape[0])
        for start in range(0, size, int(batch_size)):
            end = min(start + int(batch_size), size)
            tokens = shard["tokens"][start:end, 0].to(device)
            timesteps = shard["timesteps"][start:end, 0].to(device)
            visual = shard["visual_logits"][start:end].to(device).float()
            output = model(tokens, timesteps)
            logits = output["logits"]
            unary = output["unary"]
            pairwise = output["pairwise"]
            assert isinstance(logits, torch.Tensor)
            assert isinstance(unary, torch.Tensor)
            diffusion_logits.append(logits.detach().cpu())
            visual_logits.append(visual.detach().cpu())
            labels_all.append(shard["labels"][start:end].float())
            for weight in fused_by_weight:
                fused, _ = model.fuse_with_visual(visual, unary, pairwise, weight)
                fused_by_weight[weight].append(fused.detach().cpu())

    labels = torch.cat(labels_all, dim=0)
    diffusion = torch.cat(diffusion_logits, dim=0)
    visual = torch.cat(visual_logits, dim=0)
    class_split = manifest.get("class_split")
    diffusion_metrics = evaluate_multilabel(diffusion, labels, counts=counts, class_split=class_split)
    visual_metrics = evaluate_multilabel(visual, labels, counts=counts, class_split=class_split)
    candidates = []
    fused_tensors: dict[float, torch.Tensor] = {}
    for weight, parts in fused_by_weight.items():
        fused = torch.cat(parts, dim=0)
        fused_tensors[weight] = fused
        metrics = evaluate_multilabel(fused, labels, counts=counts, class_split=class_split)
        candidates.append({"weight": weight, "metrics": metrics})
    best = max(candidates, key=lambda item: float(item["metrics"].get(selection_metric, 0.0)))
    result = {
        "visual": visual_metrics,
        "diffusion_only": diffusion_metrics,
        "fusion_candidates": candidates,
        "selected_global_weight": float(best["weight"]),
        "fused": best["metrics"],
        "selection_metric": selection_metric,
    }
    tensors = {
        "labels": labels,
        "visual_logits": visual,
        "diffusion_logits": diffusion,
        "fused_logits": fused_tensors[float(best["weight"])],
    }
    return result, tensors


def run(config: str | dict[str, Any]) -> dict[str, Any]:
    cfg = load_config(config)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)
    dirs = output_dirs(cfg)
    section = get_section(cfg, "harmony")
    device = get_device(str(cfg.get("device", "auto")))
    train_manifest = _load_manifest(cfg, "train")
    val_manifest = _inherit_dataset_metadata(
        train_manifest,
        _load_manifest(cfg, "val"),
    )
    train_labels = _all_train_labels(train_manifest)
    counts = train_labels.sum(dim=0)
    class_semantics = None
    if bool(section.get("semantic_conditioned", False)):
        class_names = _dataset_class_names(cfg)
        if len(class_names) != int(train_labels.shape[1]):
            raise ValueError("dataset class names do not align with HARMONY labels")
        semantic_cfg = copy.deepcopy(cfg)
        semantic_section = dict(get_section(semantic_cfg, "semantic_harmony"))
        semantic_section.setdefault(
            "text_model_id",
            get_section(cfg, "harmony_cache").get("model_id", "runwayml/stable-diffusion-v1-5"),
        )
        semantic_section.setdefault(
            "text_template",
            str(section.get("semantic_text_template", "a natural photograph of a {}")),
        )
        semantic_cfg["semantic_harmony"] = semantic_section
        class_semantics = _class_text_features(
            semantic_cfg,
            class_names,
            device,
            dirs["root"],
        ).detach().cpu()
    model, model_kwargs, candidate_mask = _build_model(
        cfg,
        train_manifest,
        train_labels,
        class_semantics=class_semantics,
    )
    model = model.to(device)

    harmonic_weight = float(section.get("harmonic_weight", 0.0))
    if harmonic_weight > 0 and int(train_manifest.get("state_count", 0)) < 3:
        raise ValueError("harmonic_weight > 0 requires train cache states [boundary, lower, higher]")
    teacher = copy.deepcopy(model).to(device).eval() if harmonic_weight > 0 else None
    if teacher is not None:
        for parameter in teacher.parameters():
            parameter.requires_grad_(False)

    optimizer = AdamW(
        model.parameters(),
        lr=float(section.get("lr", 5e-4)),
        weight_decay=float(section.get("weight_decay", 1e-4)),
    )
    amp = bool(section.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    weights = class_balanced_weights(train_labels, beta=float(section.get("class_balanced_beta", 0.9995)))
    weights = weights.to(device)
    batch_size = int(section.get("batch_size", 128))
    eval_batch_size = int(section.get("eval_batch_size", batch_size))
    epochs = int(section.get("epochs", 40))
    boundary_weight = float(section.get("boundary_weight", 0.05))
    sparse_weight = float(section.get("sparse_weight", 0.0))
    noisy_supervision_weight = float(section.get("noisy_supervision_weight", 0.0))
    ema_decay = float(section.get("ema_decay", 0.995))
    gradient_clip = float(section.get("gradient_clip", 5.0))
    fusion_weights = [float(value) for value in section.get("fusion_weights", [0.0, 0.25, 0.5, 0.75, 1.0])]
    selection_metric = str(section.get("selection_metric", "tail_AP"))
    if selection_metric not in {"mAP", "tail_AP"}:
        raise ValueError("harmony.selection_metric must be mAP or tail_AP")
    checkpoint_metric = str(section.get("checkpoint_metric", f"fused_{selection_metric}"))
    checkpoint_sources = {
        "fused_mAP": ("fused", "mAP"),
        "fused_tail_AP": ("fused", "tail_AP"),
        "diffusion_mAP": ("diffusion_only", "mAP"),
        "diffusion_tail_AP": ("diffusion_only", "tail_AP"),
    }
    if checkpoint_metric not in checkpoint_sources:
        raise ValueError(
            "harmony.checkpoint_metric must be fused_mAP, fused_tail_AP, "
            "diffusion_mAP, or diffusion_tail_AP"
        )

    latest_path = dirs["checkpoints"] / "harmony_latest.pt"
    best_path = dirs["checkpoints"] / "harmony_best.pt"
    start_epoch = 0
    history: list[dict[str, Any]] = []
    best_value = -float("inf")
    no_improve = 0
    if bool(section.get("resume", True)) and latest_path.exists():
        checkpoint = torch_load(latest_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        history = list(checkpoint.get("history", []))
        start_epoch = int(checkpoint.get("epoch", 0))
        best_value = float(checkpoint.get("best_value", -float("inf")))
        no_improve = int(checkpoint.get("no_improve", 0))
        if teacher is not None and checkpoint.get("teacher") is not None:
            teacher.load_state_dict(checkpoint["teacher"])
        print(f"[harmony] resumed epoch={start_epoch} checkpoint={latest_path}", flush=True)

    patience = int(section.get("early_stop_patience", 8))
    min_delta = float(section.get("min_delta", 0.0002))
    for epoch in range(start_epoch, epochs):
        model.train()
        totals = {"loss": 0.0, "sup": 0.0, "boundary": 0.0, "harmonic": 0.0, "sparse": 0.0}
        seen = 0
        for batch in _iter_minibatches(train_manifest, batch_size, seed + epoch):
            tokens = batch["tokens"].to(device)
            timesteps = batch["timesteps"].to(device)
            labels = batch["labels"].to(device).float()
            visual_logits = batch["visual_logits"].to(device).float()
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, amp):
                boundary_output = model(tokens[:, 0], timesteps[:, 0])
                boundary_logits = boundary_output["logits"]
                boundary_probabilities = boundary_output["probabilities"]
                assert isinstance(boundary_logits, torch.Tensor)
                assert isinstance(boundary_probabilities, torch.Tensor)
                supervised = _loss_from_config(boundary_logits, labels, weights, section)
                boundary = F.mse_loss(boundary_probabilities.float(), torch.sigmoid(visual_logits).float())
                harmonic = boundary_logits.new_tensor(0.0)
                if teacher is not None:
                    higher_output = model(tokens[:, 2], timesteps[:, 2])
                    higher_probabilities = higher_output["probabilities"]
                    assert isinstance(higher_probabilities, torch.Tensor)
                    with torch.no_grad():
                        lower_output = teacher(tokens[:, 1], timesteps[:, 1])
                        lower_probabilities = lower_output["probabilities"]
                        assert isinstance(lower_probabilities, torch.Tensor)
                    harmonic = F.mse_loss(higher_probabilities.float(), lower_probabilities.float())
                    if noisy_supervision_weight > 0:
                        higher_logits = higher_output["logits"]
                        assert isinstance(higher_logits, torch.Tensor)
                        supervised = supervised + noisy_supervision_weight * _loss_from_config(
                            higher_logits, labels, weights, section
                        )
                sparse = model.sparsity_loss()
                loss = (
                    supervised
                    + boundary_weight * boundary
                    + harmonic_weight * harmonic
                    + sparse_weight * sparse
                )
            scaler.scale(loss).backward()
            if gradient_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            scaler.step(optimizer)
            scaler.update()
            if teacher is not None:
                _update_ema(teacher, model, ema_decay)
            batch_seen = int(labels.shape[0])
            seen += batch_seen
            totals["loss"] += float(loss.detach().cpu()) * batch_seen
            totals["sup"] += float(supervised.detach().cpu()) * batch_seen
            totals["boundary"] += float(boundary.detach().cpu()) * batch_seen
            totals["harmonic"] += float(harmonic.detach().cpu()) * batch_seen
            totals["sparse"] += float(sparse.detach().cpu()) * batch_seen

        eval_model = teacher if teacher is not None and bool(section.get("eval_use_ema", True)) else model
        validation, tensors = _evaluate(
            eval_model,
            val_manifest,
            device,
            eval_batch_size,
            counts,
            fusion_weights,
            selection_metric,
        )
        row = {
            "epoch": epoch + 1,
            "loss": totals["loss"] / max(seen, 1),
            "supervised_loss": totals["sup"] / max(seen, 1),
            "boundary_loss": totals["boundary"] / max(seen, 1),
            "harmonic_loss": totals["harmonic"] / max(seen, 1),
            "sparse_loss": totals["sparse"] / max(seen, 1),
            "val_visual_mAP": float(validation["visual"].get("mAP", 0.0)),
            "val_visual_tail_AP": float(validation["visual"].get("tail_AP", 0.0)),
            "val_diffusion_mAP": float(validation["diffusion_only"].get("mAP", 0.0)),
            "val_diffusion_tail_AP": float(validation["diffusion_only"].get("tail_AP", 0.0)),
            "val_fused_mAP": float(validation["fused"].get("mAP", 0.0)),
            "val_fused_tail_AP": float(validation["fused"].get("tail_AP", 0.0)),
            "selected_global_weight": float(validation["selected_global_weight"]),
        }
        history.append(row)
        print(
            f"[harmony][epoch {epoch + 1}] loss={row['loss']:.6f} "
            f"diff_mAP={row['val_diffusion_mAP']:.6f} diff_tail={row['val_diffusion_tail_AP']:.6f} "
            f"fused_mAP={row['val_fused_mAP']:.6f} fused_tail={row['val_fused_tail_AP']:.6f} "
            f"global_weight={row['selected_global_weight']:.3f}",
            flush=True,
        )
        checkpoint_source, checkpoint_key = checkpoint_sources[checkpoint_metric]
        current_value = float(validation[checkpoint_source].get(checkpoint_key, 0.0))
        payload = {
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "teacher": teacher.state_dict() if teacher is not None else None,
            "optimizer": optimizer.state_dict(),
            "model_kwargs": model_kwargs,
            "candidate_mask": candidate_mask,
            "history": history,
            "validation": validation,
            "selected_global_weight": validation["selected_global_weight"],
            "checkpoint_metric": checkpoint_metric,
            "best_value": max(best_value, current_value),
            "no_improve": no_improve,
            "config": cfg,
        }
        torch_save(payload, latest_path)
        save_json({"history": history, "latest_validation": validation}, dirs["logs"] / "harmony_history.json")
        if current_value > best_value + min_delta:
            best_value = current_value
            no_improve = 0
            payload["best_value"] = best_value
            payload["no_improve"] = 0
            payload["evaluation_state"] = "teacher" if teacher is not None and bool(section.get("eval_use_ema", True)) else "model"
            torch_save(payload, best_path)
            torch_save(tensors, dirs["features"] / "harmony_val_predictions.pt")
        else:
            no_improve += 1
        if patience > 0 and no_improve >= patience:
            print(f"[harmony] early stop epoch={epoch + 1} patience={patience}", flush=True)
            break

    if not best_path.exists():
        raise RuntimeError("HARMONY training did not produce a best checkpoint")
    best = torch_load(best_path, map_location="cpu")
    summary = {
        "best_epoch": int(best["epoch"]),
        "best_value": float(best["best_value"]),
        "selected_global_weight": float(best["selected_global_weight"]),
        "validation": best["validation"],
        "checkpoint": str(best_path),
        "semantic_conditioned": bool(model.semantic_conditioned),
        "gpu_memory": print_gpu_memory("harmony"),
    }
    save_json(summary, dirs["logs"] / "harmony_val_metrics.json")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
