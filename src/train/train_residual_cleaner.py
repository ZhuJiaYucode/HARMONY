from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.models import ClassSpecificLinear, DependencyAdversary, ResidualSanitizer, adversarial_loss
from src.train.common import feature_source_dirs, output_dirs
from src.train.train_fdcd_head import _make_decomposer, class_balanced_weights
from src.utils.config import get_section, load_config
from src.utils.io import save_json, torch_load, torch_save
from src.utils.losses import multilabel_loss_with_logits
from src.utils.memory import autocast_context, get_device
from src.utils.metrics import evaluate_multilabel
from src.utils.seed import set_seed


def _load_decomposed_split(cfg: dict[str, Any], split: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str], dict[str, Any]]:
    dirs = feature_source_dirs(cfg)
    data = torch_load(dirs["features"] / f"features_{split}.pt", map_location="cpu")
    decomposer, _ = _make_decomposer(cfg)
    z_res0, z_cooc = decomposer(data["Z"].float())
    return z_res0, z_cooc, data["labels"].float(), list(data.get("image_ids", [])), data


def _orth_loss(clean_res: torch.Tensor, z_cooc: torch.Tensor) -> torch.Tensor:
    cos = F.cosine_similarity(clean_res.float(), z_cooc.float(), dim=-1, eps=1e-8)
    valid = z_cooc.norm(dim=-1) > 1e-8
    if not valid.any():
        return clean_res.sum() * 0.0
    return cos[valid].pow(2).mean()


@torch.no_grad()
def _cache_clean_split(
    cfg: dict[str, Any],
    split: str,
    sanitizer: ResidualSanitizer,
    device: torch.device,
    batch_size: int,
) -> Path:
    dirs = output_dirs(cfg)
    z_res0, z_cooc, labels, image_ids, raw = _load_decomposed_split(cfg, split)
    loader = DataLoader(TensorDataset(z_res0, z_cooc, labels), batch_size=batch_size, shuffle=False)
    sanitizer.eval()
    clean_chunks = []
    for batch_res, _, _ in loader:
        clean_chunks.append(sanitizer(batch_res.to(device).float()).detach().cpu())
    cleaner_cfg = get_section(cfg, "cleaner")
    fp16 = bool(cleaner_cfg.get("cache_fp16", True))
    clean_res = torch.cat(clean_chunks, dim=0)
    if fp16:
        clean_res = clean_res.half()
        z_res0 = z_res0.half()
        z_cooc = z_cooc.half()
    payload: dict[str, Any] = {
        "clean_res": clean_res,
        "z_res0": z_res0,
        "z_cooc": z_cooc,
        "labels": labels.bool(),
        "image_ids": image_ids,
    }
    for key in ("class_split", "class_counts", "split_source"):
        if key in raw:
            payload[key] = raw[key]
    path = dirs["features"] / f"clean_res_{split}.pt"
    torch_save(payload, path)
    return path


def run(config: str | dict[str, Any], synthetic: bool = False) -> dict[str, Any]:
    if synthetic:
        raise ValueError("train_residual_cleaner uses cached features and does not support synthetic=True")
    cfg = load_config(config)
    cleaner_cfg = get_section(cfg, "cleaner")
    if not bool(cleaner_cfg.get("enabled", False)):
        return {"skipped": True}
    set_seed(int(cfg.get("seed", 42)))
    dirs = output_dirs(cfg)
    device = get_device(str(cfg.get("device", "auto")))
    model_cfg = get_section(cfg, "model")
    dep_cfg = get_section(cfg, "dependency")
    head_cfg = get_section(cfg, "fdcd_head")
    z_res0, z_cooc, labels, _, _ = _load_decomposed_split(cfg, "train")
    _, dependency = _make_decomposer(cfg)
    num_classes = int(model_cfg.get("num_classes", z_res0.shape[1]))
    feature_dim = int(model_cfg.get("feature_dim", z_res0.shape[2]))

    sanitizer = ResidualSanitizer(feature_dim=feature_dim, scale=float(cleaner_cfg.get("sanitizer_scale", 0.05))).to(device)
    classifier = ClassSpecificLinear(num_classes=num_classes, feature_dim=feature_dim).to(device)
    adversary = DependencyAdversary(
        num_classes=num_classes,
        feature_dim=feature_dim,
        hidden_dim=int(cleaner_cfg.get("adv_hidden_dim", head_cfg.get("adv_hidden_dim", 128))),
        topk=int(cleaner_cfg.get("adv_topk", dep_cfg.get("topk", 2))),
        lambda_adv=float(cleaner_cfg.get("lambda_adv", 0.001)),
    ).to(device)

    params = list(sanitizer.parameters()) + list(classifier.parameters()) + list(adversary.parameters())
    optimizer = AdamW(params, lr=float(cleaner_cfg.get("lr", 1e-3)), weight_decay=float(cleaner_cfg.get("weight_decay", 1e-4)))
    weights = class_balanced_weights(labels, beta=float(cleaner_cfg.get("class_balanced_beta", 0.999))).to(device)
    amp = bool(cleaner_cfg.get("amp", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loader = DataLoader(
        TensorDataset(z_res0, z_cooc, labels),
        batch_size=int(cleaner_cfg.get("batch_size", 512)),
        shuffle=True,
    )
    history = []
    dependency_device = dependency.to(device)
    epochs = int(cleaner_cfg.get("epochs", 30))
    for epoch in range(epochs):
        sanitizer.train()
        classifier.train()
        adversary.train()
        total_loss = 0.0
        total_seen = 0
        progress = tqdm(loader, desc=f"cleaner epoch {epoch + 1}/{epochs}", leave=False)
        for batch_res, batch_cooc, batch_labels in progress:
            batch_res = batch_res.to(device).float()
            batch_cooc = batch_cooc.to(device).float()
            batch_labels = batch_labels.to(device).float()
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, amp):
                clean_res = sanitizer(batch_res)
                logits = classifier(clean_res)
                loss_cls = multilabel_loss_with_logits(
                    logits,
                    batch_labels,
                    loss_type=str(cleaner_cfg.get("loss", "bce")),
                    weight=weights.view(1, -1),
                    gamma_pos=float(cleaner_cfg.get("asl_gamma_pos", 0.0)),
                    gamma_neg=float(cleaner_cfg.get("asl_gamma_neg", 4.0)),
                    clip=float(cleaner_cfg.get("asl_clip", 0.05)),
                    focal_gamma=float(cleaner_cfg.get("focal_gamma", 2.0)),
                    db_neg_scale=float(cleaner_cfg.get("db_neg_scale", 2.0)),
                    db_neg_margin=float(cleaner_cfg.get("db_neg_margin", 0.05)),
                )
                loss_adv = adversarial_loss(
                    adversary,
                    clean_res,
                    batch_labels,
                    dependency_device,
                    topk=int(cleaner_cfg.get("adv_topk", dep_cfg.get("topk", 2))),
                    grl_lambda=float(cleaner_cfg.get("grl_lambda", 0.5)),
                )
                loss_orth = _orth_loss(clean_res, batch_cooc)
                pos_mask = batch_labels > 0
                if pos_mask.any():
                    loss_target = F.relu(float(cleaner_cfg.get("margin", 0.5)) - logits[pos_mask]).mean()
                else:
                    loss_target = logits.sum() * 0.0
                loss = (
                    loss_cls
                    + float(cleaner_cfg.get("lambda_adv", 0.001)) * loss_adv
                    + float(cleaner_cfg.get("lambda_orth", 0.01)) * loss_orth
                    + float(cleaner_cfg.get("lambda_target", 0.1)) * loss_target
                )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach().cpu()) * batch_res.shape[0]
            total_seen += batch_res.shape[0]
            progress.set_postfix(loss=total_loss / max(total_seen, 1))
        history.append({"epoch": epoch + 1, "loss": total_loss / max(total_seen, 1)})

    ckpt_path = dirs["checkpoints"] / "residual_sanitizer.pt"
    torch_save(
        {
            "sanitizer": sanitizer.state_dict(),
            "classifier": classifier.state_dict(),
            "adversary": adversary.state_dict(),
            "config": cfg,
            "history": history,
        },
        ckpt_path,
    )
    paths = {}
    batch_size = int(cleaner_cfg.get("batch_size", 512))
    for split in ("train", "val", "test"):
        feature_path = feature_source_dirs(cfg)["features"] / f"features_{split}.pt"
        if feature_path.exists():
            paths[split] = _cache_clean_split(cfg, split, sanitizer, device, batch_size)

    with torch.no_grad():
        clean_train = torch_load(paths["train"], map_location="cpu")
        logits = classifier(clean_train["clean_res"].to(device).float()).detach().cpu()
        metrics = evaluate_multilabel(logits, clean_train["labels"].float(), counts=labels.sum(dim=0))
    metrics["checkpoint"] = str(ckpt_path)
    metrics["outputs"] = {k: str(v) for k, v in paths.items()}
    save_json(metrics, dirs["logs"] / "residual_cleaner_metrics.json")
    return {"checkpoint": ckpt_path, "outputs": paths, "metrics": metrics}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/fdcd_main_cleanres_voclt_res50.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
