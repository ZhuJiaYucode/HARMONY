from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.models import (
    DependencyAdversary,
    FeatureDecomposer,
    FeatureDiffusion,
    GatedClassifier,
    ResidualSanitizer,
    adversarial_loss,
)
from src.train.common import feature_source_dirs, output_dirs
from src.utils.config import get_section, load_config
from src.utils.io import save_json, torch_load, torch_save
from src.utils.losses import multilabel_loss_with_logits
from src.utils.memory import autocast_context, get_device
from src.utils.metrics import evaluate_multilabel
from src.utils.seed import set_seed


def _make_decomposer(cfg: dict[str, Any]) -> tuple[FeatureDecomposer, torch.Tensor]:
    dirs = feature_source_dirs(cfg)
    model_cfg = get_section(cfg, "model")
    decomp_cfg = get_section(cfg, "decomposition")
    prototypes = torch_load(dirs["features"] / "prototypes.pt", map_location="cpu")["P"]
    dependency = torch_load(dirs["features"] / "dependency_A.pt", map_location="cpu")["A"]
    decomposer = FeatureDecomposer(
        num_classes=int(model_cfg.get("num_classes", prototypes.shape[0])),
        feature_dim=int(model_cfg.get("feature_dim", prototypes.shape[1])),
        topk=int(decomp_cfg.get("topk", 2)),
        normalize_proto=bool(decomp_cfg.get("normalize_proto", True)),
        projection_method=str(decomp_cfg.get("projection_method", "qr")),
        remove_strength=float(decomp_cfg.get("remove_strength", 1.0)),
    )
    decomposer.set_state(prototypes, dependency)
    return decomposer, dependency


def load_decomposed_split(cfg: dict[str, Any], split: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    head_cfg = get_section(cfg, "fdcd_head")
    if bool(head_cfg.get("use_clean_res", False)):
        dirs = output_dirs(cfg)
        clean_path = dirs["features"] / f"clean_res_{split}.pt"
        if clean_path.exists():
            clean_data = torch_load(clean_path, map_location="cpu")
            return clean_data["clean_res"].float(), clean_data["z_cooc"].float(), clean_data["labels"].float()
    dirs = feature_source_dirs(cfg)
    data = torch_load(dirs["features"] / f"features_{split}.pt", map_location="cpu")
    decomposer, _ = _make_decomposer(cfg)
    z_res, z_cooc = decomposer(data["Z"].float())
    return z_res, z_cooc, data["labels"].float()


def class_balanced_weights(labels: torch.Tensor, beta: float = 0.999) -> torch.Tensor:
    counts = labels.float().sum(dim=0).clamp_min(1.0)
    weights = (1.0 - beta) / (1.0 - torch.pow(torch.full_like(counts, beta), counts))
    return weights / weights.mean().clamp_min(1e-8)


def _next_or_reset(iterator, loader):
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


@torch.no_grad()
def evaluate_head(
    head: GatedClassifier,
    z_res: torch.Tensor,
    z_cooc: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    cfg: dict[str, Any],
    dependency: torch.Tensor | None = None,
    class_split: dict[str, list[int]] | None = None,
    sanitizer: ResidualSanitizer | None = None,
    adversary: DependencyAdversary | None = None,
    cooc_diffusion: FeatureDiffusion | None = None,
) -> dict:
    head.eval()
    if sanitizer is not None:
        sanitizer.eval()
    if adversary is not None:
        adversary.eval()
    if cooc_diffusion is not None:
        cooc_diffusion.eval()
    head_cfg = get_section(cfg, "fdcd_head")
    dep_cfg = get_section(cfg, "dependency")
    loader = DataLoader(TensorDataset(z_res, z_cooc, labels), batch_size=int(get_section(cfg, "fdcd_head").get("batch_size", 512)))
    logits_all = []
    labels_all = []
    sanitizer_deltas = []
    adv_losses = []
    adv_correct = 0
    adv_total = 0
    cf_pos_losses = []
    cf_neg_losses = []
    cooc_cf_norms = []
    cooc_real_norms = []
    dependency_device = dependency.to(device) if dependency is not None else None
    use_cooc_diag = bool(head_cfg.get("use_cooc_diffusion_perturb", False))
    for batch_res, batch_cooc, batch_labels in loader:
        batch_res = batch_res.to(device).float()
        batch_cooc = batch_cooc.to(device).float()
        batch_labels = batch_labels.to(device).float()
        if sanitizer is not None:
            clean_res = sanitizer(batch_res)
            delta = (clean_res - batch_res).norm(dim=-1) / batch_res.norm(dim=-1).clamp_min(1e-8)
            sanitizer_deltas.append(delta.mean().detach().cpu())
        else:
            clean_res = batch_res
        out = head(clean_res, batch_cooc)
        logits_all.append(out["logits"].cpu())
        labels_all.append(batch_labels.cpu())

        if adversary is not None and dependency_device is not None:
            adv_logits, adv_targets = adversary(
                clean_res,
                batch_labels,
                dependency_device,
                topk=int(head_cfg.get("adv_topk", dep_cfg.get("topk", 2))),
                grl_lambda=0.0,
            )
            if adv_logits.numel() > 0:
                adv_losses.append(F.binary_cross_entropy_with_logits(adv_logits, adv_targets).detach().cpu())
                adv_pred = torch.sigmoid(adv_logits) > 0.5
                adv_correct += int((adv_pred == adv_targets.bool()).sum().item())
                adv_total += int(adv_targets.numel())

        if use_cooc_diag:
            pos_mask = batch_labels > 0
            neg_mask = None
            if dependency_device is not None:
                neg_mask = _dependency_negative_mask(batch_labels, dependency_device, int(dep_cfg.get("topk", 2)))
            cf_samples = max(1, int(head_cfg.get("cf_samples", 1)))
            cooc_real_norms.append(batch_cooc.norm(dim=-1).mean().detach().cpu())
            for _ in range(cf_samples):
                if cooc_diffusion is not None:
                    class_ids = torch.arange(batch_cooc.shape[1], device=device).view(1, -1).expand(batch_cooc.shape[0], -1)
                    cf_cooc = cooc_diffusion.sample_like(
                        class_ids,
                        steps=int(head_cfg.get("cf_sampling_steps", get_section(cfg, "diffusion").get("cooc_sampling_steps", 3))),
                    )
                else:
                    cf_cooc = batch_cooc + torch.randn_like(batch_cooc) * 0.05
                cooc_cf_norms.append(cf_cooc.norm(dim=-1).mean().detach().cpu())
                cf_logits = head(clean_res, cf_cooc)["logits"]
                if pos_mask.any():
                    cf_pos_losses.append(
                        F.binary_cross_entropy_with_logits(cf_logits[pos_mask], torch.ones_like(cf_logits[pos_mask])).detach().cpu()
                    )
                if neg_mask is not None and neg_mask.any():
                    cf_neg_losses.append(
                        F.binary_cross_entropy_with_logits(cf_logits[neg_mask], torch.zeros_like(cf_logits[neg_mask])).detach().cpu()
                    )
    eval_cfg = get_section(cfg, "eval")
    metrics = evaluate_multilabel(
        torch.cat(logits_all, dim=0),
        torch.cat(labels_all, dim=0),
        threshold=float(eval_cfg.get("threshold", 0.5)),
        counts=labels.sum(dim=0),
        dependency=dependency,
        topk=int(dep_cfg.get("topk", 2)),
        pred_topk=eval_cfg.get("topk"),
        class_split=class_split,
    )
    if sanitizer_deltas:
        metrics["sanitizer_delta_norm"] = float(torch.stack(sanitizer_deltas).mean().item())
    if adv_losses:
        metrics["adv_loss_eval"] = float(torch.stack(adv_losses).mean().item())
    if adv_total > 0:
        metrics["adv_pair_accuracy"] = float(adv_correct / adv_total)
    if cf_pos_losses:
        metrics["cf_pos_loss_eval"] = float(torch.stack(cf_pos_losses).mean().item())
    if cf_neg_losses:
        metrics["cf_neg_dep_loss_eval"] = float(torch.stack(cf_neg_losses).mean().item())
    if cooc_cf_norms:
        metrics["cooc_cf_norm"] = float(torch.stack(cooc_cf_norms).mean().item())
    if cooc_real_norms:
        metrics["cooc_real_norm"] = float(torch.stack(cooc_real_norms).mean().item())
    return metrics


def _load_cooc_diffusion(cfg: dict[str, Any], device: torch.device) -> FeatureDiffusion | None:
    dirs = output_dirs(cfg)
    path = dirs["checkpoints"] / "cooc_feature_diffusion.pt"
    if not path.exists():
        return None
    model_cfg = get_section(cfg, "model")
    diff_cfg = get_section(cfg, "diffusion")
    model = FeatureDiffusion(
        feature_dim=int(diff_cfg.get("feature_dim", model_cfg.get("feature_dim", 256))),
        num_classes=int(model_cfg.get("num_classes", 20)),
        timesteps=int(diff_cfg.get("timesteps", 50)),
        hidden_dim=int(diff_cfg.get("hidden_dim", 512)),
        layers=int(diff_cfg.get("layers", 3)),
        time_dim=int(diff_cfg.get("time_dim", 128)),
        class_dim=int(diff_cfg.get("class_dim", 64)),
    ).to(device)
    checkpoint = torch_load(path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def build_sanitizer_from_config(
    cfg: dict[str, Any],
    feature_dim: int,
    device: torch.device,
) -> ResidualSanitizer | None:
    head_cfg = get_section(cfg, "fdcd_head")
    if not bool(head_cfg.get("use_sanitizer", True)):
        return None
    return ResidualSanitizer(
        feature_dim=feature_dim,
        scale=float(head_cfg.get("sanitizer_scale", 0.1)),
    ).to(device)


def build_adversary_from_config(
    cfg: dict[str, Any],
    feature_dim: int,
    device: torch.device,
) -> DependencyAdversary | None:
    head_cfg = get_section(cfg, "fdcd_head")
    if not bool(head_cfg.get("use_adversarial", False)):
        return None
    model_cfg = get_section(cfg, "model")
    dep_cfg = get_section(cfg, "dependency")
    return DependencyAdversary(
        num_classes=int(model_cfg.get("num_classes", 20)),
        feature_dim=feature_dim,
        hidden_dim=int(head_cfg.get("adv_hidden_dim", 128)),
        topk=int(head_cfg.get("adv_topk", dep_cfg.get("topk", 2))),
        lambda_adv=float(head_cfg.get("lambda_adv", 0.05)),
    ).to(device)


def init_head_from_baseline_classifier(
    cfg: dict[str, Any],
    head: GatedClassifier,
    device: torch.device,
) -> bool:
    """Initialize the FDCD visual branch from the trained baseline classifier."""

    dirs = feature_source_dirs(cfg)
    checkpoint_path = dirs["checkpoints"] / "baseline_best.pt"
    if not checkpoint_path.exists():
        checkpoint_path = dirs["checkpoints"] / "baseline.pt"
    if not checkpoint_path.exists():
        print("warning: baseline classifier init requested but no baseline checkpoint was found")
        return False

    checkpoint = torch_load(checkpoint_path, map_location=device)
    state = checkpoint.get("model", checkpoint)
    weight = state.get("classifier.weight")
    bias = state.get("classifier.bias")
    if weight is None or bias is None:
        print("warning: baseline classifier init requested but classifier weights were not found")
        return False

    if weight.ndim == 2 and weight.shape[0] == 1 and head.w_vis.shape[0] > 1:
        weight = weight.repeat(head.w_vis.shape[0], 1)
    if bias.ndim == 1 and bias.numel() == 1 and head.bias.numel() > 1:
        bias = bias.repeat(head.bias.numel())

    if tuple(weight.shape) != tuple(head.w_vis.shape) or tuple(bias.shape) != tuple(head.bias.shape):
        print(
            "warning: baseline classifier init skipped due shape mismatch: "
            f"weight {tuple(weight.shape)} vs {tuple(head.w_vis.shape)}, "
            f"bias {tuple(bias.shape)} vs {tuple(head.bias.shape)}"
        )
        return False

    with torch.no_grad():
        head.w_vis.copy_(weight.to(device=device, dtype=head.w_vis.dtype))
        head.bias.copy_(bias.to(device=device, dtype=head.bias.dtype))
    print(f"fdcd visual branch initialized from baseline classifier: {checkpoint_path}")
    return True


def _dependency_negative_mask(labels: torch.Tensor, dependency: torch.Tensor, topk: int) -> torch.Tensor:
    mask = torch.zeros_like(labels, dtype=torch.bool)
    labels_bool = labels.bool()
    for cls in range(labels.shape[1]):
        scores = dependency[:, cls].clone()
        scores[cls] = -float("inf")
        neighbors = torch.topk(scores, k=min(topk, labels.shape[1] - 1)).indices.tolist()
        for neighbor in neighbors:
            if torch.isfinite(scores[neighbor]) and scores[neighbor] > 0:
                mask[:, cls] |= labels_bool[:, neighbor] & ~labels_bool[:, cls]
    return mask


def run(config: str | dict[str, Any]) -> dict[str, Any]:
    cfg = load_config(config)
    set_seed(int(cfg.get("seed", 42)))
    dirs = output_dirs(cfg)
    device = get_device(str(cfg.get("device", "auto")))
    model_cfg = get_section(cfg, "model")
    head_cfg = get_section(cfg, "fdcd_head")
    diff_cfg = get_section(cfg, "diffusion")
    dep_cfg = get_section(cfg, "dependency")
    decomposer, dependency = _make_decomposer(cfg)

    feature_dirs = feature_source_dirs(cfg)
    train_data = torch_load(feature_dirs["features"] / "features_train.pt", map_location="cpu")
    clean_train_path = dirs["features"] / "clean_res_train.pt"
    if bool(head_cfg.get("use_clean_res", False)) and clean_train_path.exists():
        clean_train = torch_load(clean_train_path, map_location="cpu")
        z_res = clean_train["clean_res"].float()
        z_cooc = clean_train["z_cooc"].float()
    else:
        z_res, z_cooc = decomposer(train_data["Z"].float())
    labels = train_data["labels"].float()
    class_split = train_data.get("class_split")
    dataset = TensorDataset(z_res, z_cooc, labels)
    loader = DataLoader(dataset, batch_size=int(head_cfg.get("batch_size", 512)), shuffle=True)

    gen_loader = None
    generated_path = dirs["features"] / "generated_tail_features.pt"
    if bool(diff_cfg.get("enabled", True)) and generated_path.exists():
        gen_data = torch_load(generated_path, map_location="cpu")
        gen_z_res = gen_data["gen_Z_res"].float()
        gen_labels = gen_data["gen_labels"].float()
        targets = gen_data.get("target_classes", gen_labels.argmax(dim=1)).long()
        if gen_z_res.shape[0] > 0:
            gen_loader = DataLoader(
                TensorDataset(gen_z_res, gen_labels, targets),
                batch_size=int(head_cfg.get("batch_size", 512)),
                shuffle=True,
            )

    head = GatedClassifier(
        num_classes=int(model_cfg.get("num_classes", z_res.shape[1])),
        feature_dim=int(model_cfg.get("feature_dim", z_res.shape[2])),
        gate_eps=float(head_cfg.get("gate_eps", 0.2)),
        gate_k=float(head_cfg.get("gate_k", 5.0)),
    ).to(device)
    if bool(head_cfg.get("init_from_baseline_classifier", False)):
        init_head_from_baseline_classifier(cfg, head, device)
    sanitizer = build_sanitizer_from_config(
        cfg,
        feature_dim=int(model_cfg.get("feature_dim", z_res.shape[2])),
        device=device,
    )
    adversary = build_adversary_from_config(
        cfg,
        feature_dim=int(model_cfg.get("feature_dim", z_res.shape[2])),
        device=device,
    )

    params = list(head.parameters())
    if sanitizer is not None:
        params += list(sanitizer.parameters())
    if adversary is not None:
        params += list(adversary.parameters())
    optimizer = AdamW(
        params,
        lr=float(head_cfg.get("lr", 1e-3)),
        weight_decay=float(head_cfg.get("weight_decay", 1e-4)),
    )
    amp = bool(head_cfg.get("amp", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    weights = class_balanced_weights(labels, beta=float(head_cfg.get("class_balanced_beta", 0.999))).to(device)
    lambda_lt = float(head_cfg.get("lambda_lt", 1.0))
    weights = 1.0 + lambda_lt * (weights - 1.0)
    gen_iter = iter(gen_loader) if gen_loader is not None else None
    history = []
    save_best = bool(head_cfg.get("save_best", False))
    patience = int(head_cfg.get("early_stop_patience", 0))
    min_delta = float(head_cfg.get("min_delta", 0.0))
    best_metric = -1.0
    best_metrics: dict[str, Any] = {}
    best_path = dirs["checkpoints"] / "fdcd_head_best.pt"
    no_improve = 0
    val_res = val_cooc = val_labels = None
    if save_best or patience > 0:
        val_res, val_cooc, val_labels = load_decomposed_split(cfg, "val")
    cooc_diffusion = _load_cooc_diffusion(cfg, device) if bool(head_cfg.get("use_cooc_diffusion_perturb", False)) else None
    warned_missing_cooc = False

    epochs = int(head_cfg.get("epochs", 1))
    for epoch in range(epochs):
        head.train()
        if sanitizer is not None:
            sanitizer.train()
        if adversary is not None:
            adversary.train()
        total_loss = 0.0
        total_seen = 0
        progress = tqdm(loader, desc=f"fdcd head epoch {epoch + 1}/{epochs}", leave=False)
        for batch_res, batch_cooc, batch_labels in progress:
            batch_res = batch_res.to(device).float()
            batch_cooc = batch_cooc.to(device).float()
            batch_labels = batch_labels.to(device).float()
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, amp):
                clean_res = sanitizer(batch_res) if sanitizer is not None else batch_res
                out = head(clean_res, batch_cooc)
                loss = multilabel_loss_with_logits(
                    out["logits"],
                    batch_labels,
                    loss_type=str(head_cfg.get("loss", head_cfg.get("loss_type", "bce"))),
                    weight=weights.view(1, -1),
                    gamma_pos=float(head_cfg.get("asl_gamma_pos", 0.0)),
                    gamma_neg=float(head_cfg.get("asl_gamma_neg", 4.0)),
                    clip=float(head_cfg.get("asl_clip", 0.05)),
                    focal_gamma=float(head_cfg.get("focal_gamma", 2.0)),
                    db_neg_scale=float(head_cfg.get("db_neg_scale", 2.0)),
                    db_neg_margin=float(head_cfg.get("db_neg_margin", 0.05)),
                )
                pos_mask = batch_labels > 0
                if pos_mask.any():
                    margin = float(head_cfg.get("margin", 0.5))
                    target_loss = F.relu(margin - out["vis_logits"][pos_mask]).mean()
                    loss = loss + float(head_cfg.get("lambda_target", 0.1)) * target_loss
                if float(head_cfg.get("lambda_inv", 0.0)) > 0:
                    cf_samples = max(1, int(head_cfg.get("cf_samples", 1)))
                    inv_losses = []
                    neg_losses = []
                    lambda_neg = float(head_cfg.get("lambda_neg_dep", 0.0))
                    neg_mask = None
                    if lambda_neg > 0:
                        neg_mask = _dependency_negative_mask(batch_labels, dependency.to(device), int(dep_cfg.get("topk", 2)))
                    for _ in range(cf_samples):
                        if cooc_diffusion is not None:
                            with torch.no_grad():
                                class_ids = torch.arange(batch_cooc.shape[1], device=device).view(1, -1).expand(batch_cooc.shape[0], -1)
                                cf_cooc = cooc_diffusion.sample_like(
                                    class_ids,
                                    steps=int(head_cfg.get("cf_sampling_steps", get_section(cfg, "diffusion").get("cooc_sampling_steps", 3))),
                                )
                        else:
                            if bool(head_cfg.get("use_cooc_diffusion_perturb", False)) and not warned_missing_cooc:
                                print("warning: cooc diffusion checkpoint missing; using gaussian cooc perturbation")
                                warned_missing_cooc = True
                            cf_cooc = batch_cooc + torch.randn_like(batch_cooc) * 0.05
                        inv_logits = head(clean_res, cf_cooc)["logits"]
                        if pos_mask.any():
                            inv_losses.append(
                                F.binary_cross_entropy_with_logits(inv_logits[pos_mask], torch.ones_like(inv_logits[pos_mask]))
                            )
                        if neg_mask is not None and neg_mask.any():
                            neg_losses.append(
                                F.binary_cross_entropy_with_logits(inv_logits[neg_mask], torch.zeros_like(inv_logits[neg_mask]))
                            )
                    if inv_losses:
                        loss = loss + float(head_cfg.get("lambda_inv", 0.0)) * torch.stack(inv_losses).mean()
                    if neg_losses:
                        loss = loss + lambda_neg * torch.stack(neg_losses).mean()
                if adversary is not None and float(head_cfg.get("lambda_adv", 0.0)) > 0:
                    adv = adversarial_loss(
                        adversary,
                        clean_res,
                        batch_labels,
                        dependency.to(device),
                        topk=int(head_cfg.get("adv_topk", dep_cfg.get("topk", 2))),
                        grl_lambda=float(head_cfg.get("grl_lambda", 1.0)),
                    )
                    loss = loss + float(head_cfg.get("lambda_adv", 0.05)) * adv
                if gen_loader is not None and gen_iter is not None:
                    (gen_res, _, targets), gen_iter = _next_or_reset(gen_iter, gen_loader)
                    gen_res = gen_res.to(device).float()
                    targets = targets.to(device).long()
                    gen_cooc = torch.zeros_like(gen_res)
                    gen_clean_res = sanitizer(gen_res) if sanitizer is not None else gen_res
                    gen_logits = head(gen_clean_res, gen_cooc)["logits"].gather(1, targets.view(-1, 1)).squeeze(1)
                    gen_loss = F.binary_cross_entropy_with_logits(gen_logits, torch.ones_like(gen_logits))
                    loss = loss + float(head_cfg.get("lambda_gen", 1.0)) * gen_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach().cpu()) * batch_res.shape[0]
            total_seen += batch_res.shape[0]
            progress.set_postfix(loss=total_loss / max(total_seen, 1))
        epoch_metrics = {"epoch": epoch + 1, "loss": total_loss / max(total_seen, 1)}
        if val_res is not None and val_cooc is not None and val_labels is not None:
            val_metrics = evaluate_head(
                head,
                val_res,
                val_cooc,
                val_labels,
                device,
                cfg,
                dependency=dependency,
                class_split=class_split,
                sanitizer=sanitizer,
                adversary=adversary,
                cooc_diffusion=cooc_diffusion,
            )
            epoch_metrics["val_mAP"] = val_metrics["mAP"]
            current_metric = float(val_metrics["mAP"])
            if current_metric > best_metric + min_delta:
                best_metric = current_metric
                best_metrics = val_metrics
                no_improve = 0
                torch_save(
                    {
                        "model": head.state_dict(),
                        "sanitizer": sanitizer.state_dict() if sanitizer is not None else None,
                        "adversary": adversary.state_dict() if adversary is not None else None,
                        "config": cfg,
                        "history": history + [epoch_metrics],
                        "best_metric": best_metric,
                    },
                    best_path,
                )
            else:
                no_improve += 1
            if patience > 0 and no_improve >= patience:
                history.append(epoch_metrics)
                print(f"fdcd head early stop: no val mAP improvement for {patience} epochs")
                break
        history.append(epoch_metrics)

    ckpt_path = dirs["checkpoints"] / "fdcd_head.pt"
    if save_best and best_path.exists():
        best_checkpoint = torch_load(best_path, map_location=device)
        head.load_state_dict(best_checkpoint["model"])
        if sanitizer is not None and best_checkpoint.get("sanitizer") is not None:
            sanitizer.load_state_dict(best_checkpoint["sanitizer"])
    torch_save(
        {
            "model": head.state_dict(),
            "sanitizer": sanitizer.state_dict() if sanitizer is not None else None,
            "adversary": adversary.state_dict() if adversary is not None else None,
            "config": cfg,
            "history": history,
            "best_metric": best_metric if best_metric >= 0 else None,
        },
        ckpt_path,
    )

    if val_res is None or val_cooc is None or val_labels is None:
        val_res, val_cooc, val_labels = load_decomposed_split(cfg, "val")
    test_res, test_cooc, test_labels = load_decomposed_split(cfg, "test")
    metrics = {
        "checkpoint": str(ckpt_path),
        "best_checkpoint": str(best_path) if save_best and best_path.exists() else None,
        "best_val_mAP": best_metric if best_metric >= 0 else None,
        "history": history,
        "val": best_metrics
        if best_metrics
        else evaluate_head(
            head,
            val_res,
            val_cooc,
            val_labels,
            device,
            cfg,
            dependency=dependency,
            class_split=class_split,
            sanitizer=sanitizer,
            adversary=adversary,
            cooc_diffusion=cooc_diffusion,
        ),
        "test": evaluate_head(
            head,
            test_res,
            test_cooc,
            test_labels,
            device,
            cfg,
            dependency=dependency,
            class_split=class_split,
            sanitizer=sanitizer,
            adversary=adversary,
            cooc_diffusion=cooc_diffusion,
        ),
    }
    save_json(metrics, dirs["logs"] / "fdcd_metrics.json")
    return {"checkpoint": ckpt_path, "metrics": metrics}


def load_head_from_checkpoint(cfg: dict[str, Any], checkpoint_path: str | Path | None = None, device: torch.device | None = None) -> GatedClassifier:
    dirs = output_dirs(cfg)
    device = device or get_device(str(cfg.get("device", "auto")))
    model_cfg = get_section(cfg, "model")
    head_cfg = get_section(cfg, "fdcd_head")
    head = GatedClassifier(
        num_classes=int(model_cfg.get("num_classes", 20)),
        feature_dim=int(model_cfg.get("feature_dim", 256)),
        gate_eps=float(head_cfg.get("gate_eps", 0.2)),
        gate_k=float(head_cfg.get("gate_k", 5.0)),
    ).to(device)
    checkpoint = torch_load(checkpoint_path or dirs["checkpoints"] / "fdcd_head.pt", map_location=device)
    head.load_state_dict(checkpoint["model"])
    head.eval()
    return head


def load_sanitizer_from_checkpoint(
    cfg: dict[str, Any],
    checkpoint_path: str | Path | None = None,
    device: torch.device | None = None,
) -> ResidualSanitizer | None:
    dirs = output_dirs(cfg)
    device = device or get_device(str(cfg.get("device", "auto")))
    model_cfg = get_section(cfg, "model")
    feature_dim = int(model_cfg.get("feature_dim", 256))
    sanitizer = build_sanitizer_from_config(cfg, feature_dim, device)
    if sanitizer is None:
        return None

    ckpt_path = Path(checkpoint_path) if checkpoint_path else dirs["checkpoints"] / "fdcd_head.pt"
    checkpoint = torch_load(ckpt_path, map_location=device)
    state = checkpoint.get("sanitizer")
    if state is None:
        print("warning: sanitizer state missing in checkpoint; using initialized sanitizer")
    else:
        sanitizer.load_state_dict(state)
    sanitizer.eval()
    return sanitizer


def load_adversary_from_checkpoint(
    cfg: dict[str, Any],
    checkpoint_path: str | Path | None = None,
    device: torch.device | None = None,
) -> DependencyAdversary | None:
    dirs = output_dirs(cfg)
    device = device or get_device(str(cfg.get("device", "auto")))
    model_cfg = get_section(cfg, "model")
    feature_dim = int(model_cfg.get("feature_dim", 256))
    adversary = build_adversary_from_config(cfg, feature_dim, device)
    if adversary is None:
        return None

    ckpt_path = Path(checkpoint_path) if checkpoint_path else dirs["checkpoints"] / "fdcd_head.pt"
    checkpoint = torch_load(ckpt_path, map_location=device)
    state = checkpoint.get("adversary")
    if state is None:
        print("warning: adversary state missing in checkpoint; adversarial diagnostics will use initialized adversary")
    else:
        adversary.load_state_dict(state)
    adversary.eval()
    return adversary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/voc_4gb.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
