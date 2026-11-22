from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.models import FeatureDecomposer, FeatureDiffusion
from src.utils.config import get_section, load_config
from src.utils.io import torch_load, torch_save
from src.utils.memory import autocast_context, get_device
from src.utils.seed import set_seed
from src.train.common import feature_source_dirs, output_dirs


def _load_decomposed_train(cfg: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dirs = feature_source_dirs(cfg)
    data = torch_load(dirs["features"] / "features_train.pt", map_location="cpu")
    prototypes = torch_load(dirs["features"] / "prototypes.pt", map_location="cpu")["P"]
    dependency = torch_load(dirs["features"] / "dependency_A.pt", map_location="cpu")["A"]
    z = data["Z"].float()
    labels = data["labels"].bool()
    model_cfg = get_section(cfg, "model")
    decomp_cfg = get_section(cfg, "decomposition")
    decomposer = FeatureDecomposer(
        num_classes=int(model_cfg.get("num_classes", z.shape[1])),
        feature_dim=int(model_cfg.get("feature_dim", z.shape[2])),
        topk=int(decomp_cfg.get("topk", 2)),
        normalize_proto=bool(decomp_cfg.get("normalize_proto", True)),
        projection_method=str(decomp_cfg.get("projection_method", "qr")),
        remove_strength=float(decomp_cfg.get("remove_strength", 1.0)),
    )
    decomposer.set_state(prototypes, dependency)
    z_res, z_cooc = decomposer(z)
    return z_res, z_cooc, labels, dependency


def _load_source_train(cfg: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    diff_cfg = get_section(cfg, "diffusion")
    feature_source = str(diff_cfg.get("feature_source", "residual")).lower()
    if feature_source == "clean_res":
        dirs = output_dirs(cfg)
        path = dirs["features"] / "clean_res_train.pt"
        if not path.exists():
            raise FileNotFoundError(f"diffusion.feature_source=clean_res but missing {path}")
        data = torch_load(path, map_location="cpu")
        dependency = torch_load(feature_source_dirs(cfg)["features"] / "dependency_A.pt", map_location="cpu")["A"]
        return data["clean_res"].float(), data["z_cooc"].float(), data["labels"].bool(), dependency.float()
    if feature_source in {"raw", "raw_z", "z"}:
        dirs = feature_source_dirs(cfg)
        data = torch_load(dirs["features"] / "features_train.pt", map_location="cpu")
        dependency = torch_load(dirs["features"] / "dependency_A.pt", map_location="cpu")["A"]
        return data["Z"].float(), torch.zeros_like(data["Z"].float()), data["labels"].bool(), dependency.float()
    return _load_decomposed_train(cfg)


def _tail_classes(labels: torch.Tensor, tail_ratio: float) -> torch.Tensor:
    counts = labels.float().sum(dim=0)
    num_tail = max(1, int(round(labels.shape[1] * tail_ratio)))
    return torch.argsort(counts)[:num_tail]


def _tail_feature_dataset(z_res: torch.Tensor, labels: torch.Tensor, tail_classes: torch.Tensor) -> TensorDataset:
    feats = []
    class_ids = []
    for cls in tail_classes.tolist():
        mask = labels[:, cls]
        if mask.any():
            feats.append(z_res[mask, cls])
            class_ids.append(torch.full((int(mask.sum()),), int(cls), dtype=torch.long))
    if not feats:
        positives = labels.nonzero(as_tuple=False)
        feats = [z_res[positives[:, 0], positives[:, 1]]]
        class_ids = [positives[:, 1].long()]
    return TensorDataset(torch.cat(feats, dim=0), torch.cat(class_ids, dim=0))


def _class_norm_stats(features: torch.Tensor, labels: torch.Tensor, classes: torch.Tensor) -> dict[str, torch.Tensor]:
    num_classes, feature_dim = features.shape[1], features.shape[2]
    mu = torch.zeros(num_classes, feature_dim)
    std = torch.ones(num_classes, feature_dim)
    proto = torch.zeros(num_classes, feature_dim)
    norm_low = torch.zeros(num_classes)
    norm_high = torch.full((num_classes,), float("inf"))
    dist_high = torch.full((num_classes,), float("inf"))
    for cls in classes.tolist():
        mask = labels[:, int(cls)]
        values = features[mask, int(cls)].float()
        if values.numel() == 0:
            continue
        mu[int(cls)] = values.mean(dim=0)
        std[int(cls)] = values.std(dim=0, unbiased=False).clamp_min(1e-4)
        proto[int(cls)] = mu[int(cls)]
        norms = values.norm(dim=-1)
        dists = (values - proto[int(cls)].view(1, -1)).norm(dim=-1)
        norm_low[int(cls)] = torch.quantile(norms, 0.05)
        norm_high[int(cls)] = torch.quantile(norms, 0.95)
        dist_high[int(cls)] = torch.quantile(dists, 0.95)
    return {
        "mu": mu,
        "std": std,
        "prototype": proto,
        "norm_low": norm_low,
        "norm_high": norm_high,
        "dist_high": dist_high,
    }


def _tail_feature_dataset_with_norm(
    features: torch.Tensor,
    labels: torch.Tensor,
    tail_classes: torch.Tensor,
    norm_stats: dict[str, torch.Tensor] | None,
) -> TensorDataset:
    feats = []
    class_ids = []
    for cls in tail_classes.tolist():
        cls = int(cls)
        mask = labels[:, cls]
        if not mask.any():
            continue
        values = features[mask, cls].float()
        if norm_stats is not None:
            values = (values - norm_stats["mu"][cls].view(1, -1)) / norm_stats["std"][cls].view(1, -1).clamp_min(1e-4)
        feats.append(values)
        class_ids.append(torch.full((values.shape[0],), cls, dtype=torch.long))
    if not feats:
        return _tail_feature_dataset(features, labels, tail_classes)
    return TensorDataset(torch.cat(feats, dim=0), torch.cat(class_ids, dim=0))


def _filter_generated(
    sampled: torch.Tensor,
    cls: int,
    stats: dict[str, torch.Tensor] | None,
    enabled: bool,
) -> torch.Tensor:
    if not enabled or stats is None or sampled.numel() == 0:
        return sampled
    proto = stats["prototype"][cls].to(sampled.device).view(1, -1)
    norms = sampled.norm(dim=-1)
    dists = (sampled - proto).norm(dim=-1)
    keep = (
        (norms >= stats["norm_low"][cls].to(sampled.device))
        & (norms <= stats["norm_high"][cls].to(sampled.device))
        & (dists <= stats["dist_high"][cls].to(sampled.device))
    )
    return sampled[keep]


def _positive_feature_dataset(features: torch.Tensor, labels: torch.Tensor) -> TensorDataset:
    positives = labels.nonzero(as_tuple=False)
    if positives.numel() == 0:
        z = features.reshape(-1, features.shape[-1])
        class_ids = torch.arange(features.shape[1]).repeat(features.shape[0])
        return TensorDataset(z, class_ids)
    return TensorDataset(features[positives[:, 0], positives[:, 1]], positives[:, 1].long())


def _train_diffusion_model(
    diffusion: FeatureDiffusion,
    dataset: TensorDataset,
    cfg: dict[str, Any],
    epochs: int,
    device: torch.device,
) -> list[dict[str, float | int]]:
    diff_cfg = get_section(cfg, "diffusion")
    loader = DataLoader(dataset, batch_size=int(diff_cfg.get("batch_size", 256)), shuffle=True)
    optimizer = AdamW(diffusion.parameters(), lr=float(diff_cfg.get("lr", 1e-3)))
    amp = bool(diff_cfg.get("amp", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history = []
    for epoch in range(epochs):
        diffusion.train()
        total_loss = 0.0
        total_seen = 0
        progress = tqdm(loader, desc=f"diffusion epoch {epoch + 1}/{epochs}", leave=False)
        for z0, class_id in progress:
            z0 = z0.to(device).float()
            class_id = class_id.to(device)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, amp):
                loss = diffusion.loss(z0, class_id)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach().cpu()) * z0.shape[0]
            total_seen += z0.shape[0]
            progress.set_postfix(loss=total_loss / max(total_seen, 1))
        history.append({"epoch": epoch + 1, "loss": total_loss / max(total_seen, 1)})
    return history


def run(config: str | dict[str, Any], mode: str | None = None) -> dict[str, Path | list[int]]:
    cfg = load_config(config)
    diff_cfg = get_section(cfg, "diffusion")
    dirs = output_dirs(cfg)
    if not bool(diff_cfg.get("enabled", True)):
        return {}

    set_seed(int(cfg.get("seed", 42)))
    device = get_device(str(cfg.get("device", "auto")))
    model_cfg = get_section(cfg, "model")
    z_res, z_cooc, labels, _ = _load_source_train(cfg)
    tail_classes = _tail_classes(labels, float(diff_cfg.get("tail_ratio", 0.33)))
    results: dict[str, Path | list[int]] = {"tail_classes": [int(x) for x in tail_classes.tolist()]}
    train_residual = bool(diff_cfg.get("train_residual", True))
    train_cooc = bool(diff_cfg.get("train_cooc", False))
    if mode is not None:
        mode = mode.lower()
        if mode == "residual":
            train_residual, train_cooc = True, False
        elif mode == "cooc":
            train_residual, train_cooc = False, True
        elif mode == "both":
            train_residual, train_cooc = True, True
        else:
            raise ValueError(f"Unknown diffusion mode: {mode}")

    def make_model() -> FeatureDiffusion:
        return FeatureDiffusion(
            feature_dim=int(diff_cfg.get("feature_dim", model_cfg.get("feature_dim", z_res.shape[-1]))),
            num_classes=int(model_cfg.get("num_classes", z_res.shape[1])),
            timesteps=int(diff_cfg.get("timesteps", 50)),
            hidden_dim=int(diff_cfg.get("hidden_dim", 512)),
            layers=int(diff_cfg.get("layers", 3)),
            time_dim=int(diff_cfg.get("time_dim", 128)),
            class_dim=int(diff_cfg.get("class_dim", 64)),
        ).to(device)

    if train_residual:
        normalize_features = bool(diff_cfg.get("normalize_features", False))
        filter_generated = bool(diff_cfg.get("filter_generated", False))
        norm_stats = _class_norm_stats(z_res, labels, tail_classes) if normalize_features or filter_generated else None
        if normalize_features and norm_stats is not None:
            torch_save({**norm_stats, "tail_classes": tail_classes, "feature_source": diff_cfg.get("feature_source", "residual")}, dirs["checkpoints"] / "residual_norm_stats.pt")
        dataset = _tail_feature_dataset_with_norm(z_res, labels, tail_classes, norm_stats if normalize_features else None)
        diffusion = make_model()
        epochs = int(diff_cfg.get("residual_epochs", diff_cfg.get("epochs", 1)))
        history = _train_diffusion_model(diffusion, dataset, cfg, epochs, device)
        ckpt_path = dirs["checkpoints"] / "feature_diffusion.pt"
        torch_save({"model": diffusion.state_dict(), "config": cfg, "tail_classes": tail_classes, "history": history, "mode": "residual"}, ckpt_path)
        gen_per = int(diff_cfg.get("gen_per_tail_class", 100))
        gen_strategy = str(diff_cfg.get("gen_strategy", "fixed"))
        target_tail_count = diff_cfg.get("target_tail_count")
        if target_tail_count is None and gen_strategy == "balance_to":
            target_tail_count = int(labels.float().sum(dim=0).max().item())
        target_tail_count = int(target_tail_count or 0)
        sampling_steps = int(diff_cfg.get("sampling_steps", 5))
        all_gen = []
        all_labels = []
        all_targets = []
        filter_stats = []
        diffusion.eval()
        with torch.no_grad():
            for cls in tail_classes.tolist():
                cls = int(cls)
                if gen_strategy == "balance_to":
                    current = int(labels[:, cls].sum().item())
                    num_gen = max(0, target_tail_count - current)
                else:
                    num_gen = gen_per
                if num_gen <= 0:
                    continue
                kept_chunks = []
                before_chunks = []
                trials = 0
                max_trials = max(1, int(diff_cfg.get("max_sampling_trials", 20)))
                while sum(chunk.shape[0] for chunk in kept_chunks) < num_gen and trials < max_trials:
                    trials += 1
                    need = num_gen - sum(chunk.shape[0] for chunk in kept_chunks)
                    sample_count = max(need * 2 if filter_generated else need, need)
                    sampled = diffusion.sample(cls, num_samples=sample_count, steps=sampling_steps, device=device).cpu()
                    if normalize_features and norm_stats is not None:
                        sampled = sampled * norm_stats["std"][cls].view(1, -1) + norm_stats["mu"][cls].view(1, -1)
                    before_chunks.append(sampled)
                    kept = _filter_generated(sampled, cls, norm_stats, filter_generated)
                    if kept.numel() > 0:
                        kept_chunks.append(kept)
                before = torch.cat(before_chunks, dim=0) if before_chunks else torch.zeros(0, z_res.shape[2])
                if kept_chunks:
                    sampled = torch.cat(kept_chunks, dim=0)[:num_gen]
                else:
                    sampled = before[:num_gen]
                if sampled.shape[0] < num_gen:
                    pad = before[: max(0, num_gen - sampled.shape[0])]
                    sampled = torch.cat([sampled, pad], dim=0) if pad.numel() else sampled
                num_out = sampled.shape[0]
                full = torch.zeros(num_out, labels.shape[1], z_res.shape[2])
                full[:, cls, :] = sampled
                one_hot = torch.zeros(num_out, labels.shape[1], dtype=torch.bool)
                one_hot[:, cls] = True
                all_gen.append(full)
                all_labels.append(one_hot)
                all_targets.append(torch.full((num_out,), cls, dtype=torch.long))
                if before.numel() and sampled.numel() and norm_stats is not None:
                    real = z_res[labels[:, cls], cls].float()
                    real_var = real.var(dim=0, unbiased=False).mean().clamp_min(1e-8)
                    real_norm = real.norm(dim=-1).mean()
                    before_var = before.var(dim=0, unbiased=False).mean()
                    after_var = sampled.var(dim=0, unbiased=False).mean()
                    before_norm = before.norm(dim=-1).mean()
                    after_norm = sampled.norm(dim=-1).mean()
                    filter_stats.append(
                        {
                            "class": cls,
                            "gen_norm_mean_before": float(before_norm.item()),
                            "gen_norm_mean_after": float(after_norm.item()),
                            "gen_var_before": float(before_var.item()),
                            "gen_var_after": float(after_var.item()),
                            "kept_ratio": float(sampled.shape[0] / max(before.shape[0], 1)),
                            "norm_gap_before": float(abs(before_norm - real_norm).item()),
                            "norm_gap_after": float(abs(after_norm - real_norm).item()),
                            "var_ratio_before": float((before_var / real_var).item()),
                            "var_ratio_after": float((after_var / real_var).item()),
                        }
                    )
        generated_path = dirs["features"] / "generated_tail_features.pt"
        if all_gen:
            payload = {
                "gen_Z_res": torch.cat(all_gen, dim=0),
                "gen_labels": torch.cat(all_labels, dim=0),
                "target_classes": torch.cat(all_targets, dim=0),
                "filter_stats": filter_stats,
                "feature_source": diff_cfg.get("feature_source", "residual"),
            }
        else:
            payload = {
                "gen_Z_res": torch.zeros(0, labels.shape[1], z_res.shape[2]),
                "gen_labels": torch.zeros(0, labels.shape[1], dtype=torch.bool),
                "target_classes": torch.zeros(0, dtype=torch.long),
                "filter_stats": filter_stats,
                "feature_source": diff_cfg.get("feature_source", "residual"),
            }
        torch_save(payload, generated_path)
        results.update({"checkpoint": ckpt_path, "generated": generated_path})

    if train_cooc:
        cooc_diffusion = make_model()
        cooc_epochs = int(diff_cfg.get("cooc_epochs", max(1, int(diff_cfg.get("epochs", 1)) // 2)))
        history = _train_diffusion_model(cooc_diffusion, _positive_feature_dataset(z_cooc, labels), cfg, cooc_epochs, device)
        cooc_path = dirs["checkpoints"] / "cooc_feature_diffusion.pt"
        torch_save({"model": cooc_diffusion.state_dict(), "config": cfg, "history": history, "mode": "cooc"}, cooc_path)
        results["cooc_checkpoint"] = cooc_path
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/voc_4gb.yaml")
    parser.add_argument("--mode", choices=["residual", "cooc", "both"], default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.config, mode=args.mode)


if __name__ == "__main__":
    main()
