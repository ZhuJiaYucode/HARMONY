from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import Subset
from tqdm import tqdm

from src.train.common import (
    build_baseline_model,
    build_dataset,
    collect_logits,
    load_baseline_state_compatible,
    make_loader,
    move_batch,
    output_dirs,
)
from src.utils.config import get_section, load_config
from src.utils.distribution_balanced_loss import DistributionBalancedLoss
from src.utils.io import save_json, torch_load, torch_save
from src.utils.losses import multilabel_loss_with_logits
from src.utils.memory import autocast_context, get_device, print_gpu_memory
from src.utils.metrics import evaluate_multilabel
from src.utils.seed import set_seed


def run(config: str | dict[str, Any], synthetic: bool = False) -> dict[str, Any]:
    cfg = load_config(config)
    set_seed(int(cfg.get("seed", 42)))
    dirs = output_dirs(cfg)
    device = get_device(str(cfg.get("device", "auto")))
    train_cfg = get_section(cfg, "train_baseline")
    model_cfg = get_section(cfg, "model")

    train_ds = build_dataset(cfg, "train", synthetic=synthetic)
    val_ds = build_dataset(cfg, "val", synthetic=synthetic)
    train_loader = make_loader(
        train_ds,
        batch_size=int(train_cfg.get("batch_size", 8)),
        shuffle=True,
        num_workers=int(train_cfg.get("num_workers", 0)),
    )
    val_loader = make_loader(
        val_ds,
        batch_size=int(train_cfg.get("batch_size", 8)),
        shuffle=False,
        num_workers=int(train_cfg.get("num_workers", 0)),
    )
    train_base = train_ds
    while isinstance(train_base, Subset):
        train_base = train_base.dataset
    class_split = getattr(train_base, "class_split", None)
    train_class_counts = getattr(train_base, "class_counts", None)
    counts = (
        torch.as_tensor(train_class_counts, dtype=torch.float32)
        if train_class_counts is not None and len(train_class_counts) > 0
        else None
    )
    label_budget_manifest = getattr(train_base, "label_budget_manifest", None)
    if label_budget_manifest is not None:
        save_json(label_budget_manifest, dirs["logs"] / "positive_label_budget_manifest.json")

    loss_name = str(train_cfg.get("loss", "bce")).lower()
    official_db_names = {
        "official_db",
        "official_db_loss",
        "distribution_balanced_official",
    }
    official_db_loss: DistributionBalancedLoss | None = None
    if loss_name in official_db_names:
        if label_budget_manifest is not None:
            raise ValueError("official DB-Loss is not supported with unknown labels")
        if counts is None:
            raise ValueError("official DB-Loss requires dataset class_counts")
        db_preset = str(train_cfg.get("official_db_preset", "coco")).lower()
        default_map_gamma = 0.3 if db_preset == "voc" else 0.2
        default_negative_scale = 5.0 if db_preset == "voc" else 2.0
        official_db_loss = DistributionBalancedLoss(
            counts,
            train_size=len(train_ds),
            map_alpha=float(train_cfg.get("official_db_map_alpha", 0.1)),
            map_beta=float(train_cfg.get("official_db_map_beta", 10.0)),
            map_gamma=float(train_cfg.get("official_db_map_gamma", default_map_gamma)),
            init_bias=float(train_cfg.get("official_db_init_bias", 0.05)),
            negative_scale=float(
                train_cfg.get("official_db_negative_scale", default_negative_scale)
            ),
            focal_gamma=float(train_cfg.get("official_db_focal_gamma", 2.0)),
            focal_balance=float(train_cfg.get("official_db_focal_balance", 2.0)),
        ).to(device)

    model = build_baseline_model(cfg).to(device)
    init_checkpoint = train_cfg.get("init_checkpoint")
    resume_from_latest = bool(train_cfg.get("resume_from_latest", False))
    start_epoch = 0
    history = []
    latest_resume_path = dirs["checkpoints"] / "baseline_latest.pt"
    if resume_from_latest and latest_resume_path.exists():
        checkpoint = torch_load(latest_resume_path, map_location=device)
        skipped = load_baseline_state_compatible(model, checkpoint["model"])
        if skipped:
            print(f"baseline resume checkpoint loaded with compatible shape adaptation; skipped={skipped[:8]}")
        history = list(checkpoint.get("history", []))
        start_epoch = len(history)
        print(f"baseline resumed from {latest_resume_path} at epoch {start_epoch}")
    elif init_checkpoint:
        if not Path(init_checkpoint).exists():
            print(f"warning: baseline init_checkpoint not found, starting from scratch: {init_checkpoint}")
        else:
            checkpoint = torch_load(init_checkpoint, map_location=device)
            skipped = load_baseline_state_compatible(model, checkpoint["model"])
            if skipped:
                print(f"baseline checkpoint loaded with compatible shape adaptation; skipped={skipped[:8]}")
            if bool(train_cfg.get("carry_history", True)):
                history = list(checkpoint.get("history", []))
                start_epoch = len(history)
    optimizer = AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    amp = bool(train_cfg.get("amp", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    grad_accum = max(1, int(train_cfg.get("grad_accum_steps", 1)))
    epochs = int(train_cfg.get("epochs", 1))
    save_best = bool(train_cfg.get("save_best", False))
    patience = int(train_cfg.get("early_stop_patience", 0))
    min_delta = float(train_cfg.get("min_delta", 0.0))
    final_validation_only = bool(train_cfg.get("final_validation_only", False))
    if final_validation_only and save_best:
        raise ValueError("final_validation_only requires save_best=false")
    if final_validation_only and patience > 0:
        raise ValueError("final_validation_only requires early_stop_patience=0")
    best_metrics = max(history, key=lambda item: float(item.get("mAP", -1.0))).copy() if history else {}
    best_metric = float(best_metrics.get("mAP", -1.0)) if best_metrics else -1.0
    best_path = dirs["checkpoints"] / "baseline_best.pt"
    no_improve = 0
    if save_best and init_checkpoint and not best_path.exists():
        torch_save(
            {
                "model": model.state_dict(),
                "config": cfg,
                "model_config": model_cfg,
                "history": history,
                "best_metric": best_metric,
            },
            best_path,
        )

    for epoch in range(start_epoch, epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        total_seen = 0
        epoch_number = epoch + 1
        progress = tqdm(train_loader, desc=f"baseline epoch {epoch_number}", leave=False)
        for step, batch in enumerate(progress):
            images, labels, _ = move_batch(batch, device)
            with autocast_context(device, amp):
                logits = model(images)["logits"]
                if official_db_loss is not None:
                    loss = official_db_loss(logits, labels) / grad_accum
                else:
                    loss = multilabel_loss_with_logits(
                        logits,
                        labels,
                        loss_type=loss_name,
                        gamma_pos=float(train_cfg.get("asl_gamma_pos", 0.0)),
                        gamma_neg=float(train_cfg.get("asl_gamma_neg", 4.0)),
                        clip=float(train_cfg.get("asl_clip", 0.05)),
                        focal_gamma=float(train_cfg.get("focal_gamma", 2.0)),
                        db_neg_scale=float(train_cfg.get("db_neg_scale", 2.0)),
                        db_neg_margin=float(train_cfg.get("db_neg_margin", 0.05)),
                    ) / grad_accum
            scaler.scale(loss).backward()
            if (step + 1) % grad_accum == 0 or (step + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            total_loss += float(loss.detach().cpu()) * grad_accum * images.shape[0]
            total_seen += images.shape[0]
            progress.set_postfix(loss=total_loss / max(total_seen, 1))

        should_validate = not final_validation_only or epoch_number == epochs
        if should_validate:
            val_logits, val_labels = collect_logits(model, val_loader, device)
            metrics = evaluate_multilabel(
                val_logits,
                val_labels,
                threshold=float(get_section(cfg, "eval").get("threshold", 0.5)),
                counts=counts,
                class_split=class_split,
            )
        else:
            metrics = {"validation_skipped": True}
        metrics["epoch"] = epoch_number
        metrics["train_loss"] = total_loss / max(total_seen, 1)
        history.append(metrics)
        message = (
            f"[baseline][epoch {epoch_number}] "
            f"train_loss={metrics['train_loss']:.6f}"
        )
        if should_validate:
            message += (
                f" val_mAP={float(metrics.get('mAP', 0.0)):.6f}"
                f" macro_f1={float(metrics.get('macro_f1', 0.0)):.6f}"
                f" tail_AP={float(metrics.get('tail_AP', 0.0)):.6f}"
            )
        print(message, flush=True)
        latest_payload = {
            "model": model.state_dict(),
            "config": cfg,
            "model_config": model_cfg,
            "history": history,
            "latest_metric": metrics.get("mAP", 0.0),
        }
        latest_path = dirs["checkpoints"] / "baseline_latest.pt"
        torch_save(latest_payload, latest_path)
        torch_save(latest_payload, dirs["checkpoints"] / "baseline.pt")
        current_metric = float(metrics.get("mAP", 0.0))
        if should_validate and save_best and current_metric > best_metric + min_delta:
            best_metric = current_metric
            best_metrics = metrics.copy()
            no_improve = 0
            torch_save(
                {
                    "model": model.state_dict(),
                    "config": cfg,
                    "model_config": model_cfg,
                    "history": history,
                    "best_metric": best_metric,
                },
                best_path,
            )
        elif should_validate and save_best:
            no_improve += 1
        if save_best and patience > 0 and no_improve >= patience:
            print(f"baseline early stop: no val mAP improvement for {patience} epochs")
            break

    checkpoint_path = dirs["checkpoints"] / "baseline.pt"
    torch_save(
        {
            "model": model.state_dict(),
            "config": cfg,
            "model_config": model_cfg,
            "history": history,
        },
        checkpoint_path,
    )
    final_metrics = history[-1] if history else {}
    if save_best and best_path.exists():
        checkpoint_path = best_path
        final_metrics = best_metrics or final_metrics
    final_metrics["checkpoint"] = str(checkpoint_path)
    if save_best:
        final_metrics["best_mAP"] = best_metric
        final_metrics["best_epoch"] = best_metrics.get("epoch")
    final_metrics["gpu_memory"] = print_gpu_memory("baseline")
    save_json(final_metrics, dirs["logs"] / "baseline_metrics.json")
    return {"checkpoint": checkpoint_path, "metrics": final_metrics}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/voc_4gb.yaml")
    parser.add_argument("--synthetic", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.config, synthetic=args.synthetic)


if __name__ == "__main__":
    main()
