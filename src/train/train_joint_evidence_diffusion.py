from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset

from scripts.run_dataset_tail_residual_router import resolve_tail_classes, tail_ap_vectorized
from src.models import EvidenceVectorDenoiser
from src.utils.config import get_section, load_config
from src.utils.io import save_json, torch_load, torch_save
from src.utils.memory import get_device
from src.utils.metrics import evaluate_multilabel
from src.utils.seed import set_seed


def _feature_dir(path: str | Path) -> Path:
    root = Path(path)
    return root / "features" if (root / "features").exists() else root


def _load_split(root: str | Path, split: str) -> dict[str, Any]:
    return torch_load(_feature_dir(root) / f"diffusion_scores_{split}.pt", map_location="cpu")


def _scores(payload: dict[str, Any]) -> torch.Tensor:
    value = payload.get("scores", payload.get("raw_scores"))
    if value is None:
        raise KeyError("score payload has neither scores nor raw_scores")
    return value.float()


def _check_alignment(base: dict[str, Any], evidence: dict[str, Any], split: str) -> None:
    base_ids = [str(value) for value in base.get("image_ids", [])]
    evidence_ids = [str(value) for value in evidence.get("image_ids", [])]
    if base_ids and evidence_ids and base_ids != evidence_ids:
        raise ValueError(f"base and diffusion evidence image_ids differ for split={split}")
    if _scores(base).shape[:2] != evidence["raw_evidence_bank"].shape[:2]:
        raise ValueError(f"base and diffusion evidence shapes differ for split={split}")


def _semantic_margin_samples(payload: dict[str, Any]) -> torch.Tensor:
    bank = payload.get("evidence_bank", payload.get("raw_evidence_bank"))
    if bank is None:
        raise KeyError("diffusion evidence payload lacks evidence_bank")
    bank = bank.float()
    evidence_types = [str(name) for name in payload.get("evidence_types", [])]
    if "negative_error" in evidence_types and "hardneg_negative_error" in evidence_types:
        positive = bank[..., evidence_types.index("negative_error")]
        negative = bank[..., evidence_types.index("hardneg_negative_error")]
        return positive - negative
    if "denoise_mse" in evidence_types:
        return bank[..., evidence_types.index("denoise_mse")]
    return bank[..., 0]


def _reduce_semantic_margin(payload: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    samples = _semantic_margin_samples(payload)
    if samples.ndim == 2:
        return samples.float(), torch.zeros_like(samples.float())
    reduce_dims = tuple(range(2, samples.ndim))
    return samples.mean(dim=reduce_dims).float(), samples.var(dim=reduce_dims, unbiased=False).float()


def _normalise(
    value: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    return (value.float() - mean.view(1, -1)) / std.view(1, -1)


def _alpha_bars(timesteps: int, beta_start: float, beta_end: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    betas = torch.linspace(float(beta_start), float(beta_end), int(timesteps), dtype=torch.float32)
    alphas = 1.0 - betas
    return betas, alphas, torch.cumprod(alphas, dim=0)


def _noise_loss(
    model: EvidenceVectorDenoiser,
    clean_evidence: torch.Tensor,
    visual_condition: torch.Tensor,
    tail_mask: torch.Tensor,
    alpha_bars: torch.Tensor,
) -> torch.Tensor:
    batch = clean_evidence.shape[0]
    device = clean_evidence.device
    t = torch.randint(0, alpha_bars.numel(), (batch,), device=device)
    noise = torch.randn_like(clean_evidence)
    alpha_bar = alpha_bars.to(device=device)[t].view(-1, 1)
    noisy = alpha_bar.sqrt() * clean_evidence + (1.0 - alpha_bar).sqrt() * noise
    observed = torch.ones_like(clean_evidence)
    prior = torch.zeros(clean_evidence.shape[1], device=device)
    predicted_noise = model(noisy, t, visual_condition, observed, prior, tail_mask)
    mask = tail_mask.to(device=device, dtype=clean_evidence.dtype).view(1, -1)
    return ((predicted_noise - noise).pow(2) * mask).sum() / (mask.sum() * float(batch)).clamp_min(1.0)


@torch.no_grad()
def _validation_noise_loss(
    model: EvidenceVectorDenoiser,
    clean_evidence: torch.Tensor,
    visual_condition: torch.Tensor,
    tail_mask: torch.Tensor,
    alpha_bars: torch.Tensor,
    batch_size: int,
    seed: int,
) -> float:
    model.eval()
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    t_all = torch.randint(0, alpha_bars.numel(), (clean_evidence.shape[0],), generator=generator)
    noise_all = torch.randn(clean_evidence.shape, generator=generator)
    total = 0.0
    count = 0
    device = next(model.parameters()).device
    mask = tail_mask.to(device=device, dtype=torch.float32).view(1, -1)
    loader = DataLoader(
        TensorDataset(clean_evidence, visual_condition, t_all, noise_all),
        batch_size=int(batch_size),
        shuffle=False,
    )
    for clean, condition, t, noise in loader:
        clean = clean.to(device).float()
        condition = condition.to(device).float()
        t = t.to(device)
        noise = noise.to(device).float()
        alpha_bar = alpha_bars.to(device=device)[t].view(-1, 1)
        noisy = alpha_bar.sqrt() * clean + (1.0 - alpha_bar).sqrt() * noise
        predicted = model(
            noisy,
            t,
            condition,
            torch.ones_like(clean),
            torch.zeros(clean.shape[1], device=device),
            tail_mask.to(device),
        )
        total += float(((predicted - noise).pow(2) * mask).sum().item())
        count += int(clean.shape[0])
    return total / max(float(count) * float(mask.sum().item()), 1.0)


@torch.no_grad()
def _sample_conditional_evidence(
    model: EvidenceVectorDenoiser,
    visual_condition: torch.Tensor,
    tail_mask: torch.Tensor,
    betas: torch.Tensor,
    alphas: torch.Tensor,
    alpha_bars: torch.Tensor,
    samples: int,
    batch_size: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    device = next(model.parameters()).device
    num_classes = int(visual_condition.shape[1])
    mask = tail_mask.to(device=device, dtype=torch.float32).view(1, -1)
    outputs = []
    for sample_index in range(int(samples)):
        chunks = []
        generator = torch.Generator(device=device).manual_seed(int(seed) + sample_index * 1009)
        loader = DataLoader(TensorDataset(visual_condition), batch_size=int(batch_size), shuffle=False)
        for (condition_cpu,) in loader:
            condition = condition_cpu.to(device).float()
            x = torch.randn(condition.shape, device=device, generator=generator) * mask
            observed = torch.ones_like(condition)
            prior = torch.zeros(num_classes, device=device)
            for timestep in range(alpha_bars.numel() - 1, -1, -1):
                t = torch.full((condition.shape[0],), timestep, device=device, dtype=torch.long)
                predicted_noise = model(x, t, condition, observed, prior, tail_mask.to(device))
                alpha = alphas[timestep].to(device)
                alpha_bar = alpha_bars[timestep].to(device)
                beta = betas[timestep].to(device)
                mean = (x - beta * predicted_noise / (1.0 - alpha_bar).sqrt()) / alpha.sqrt()
                if timestep > 0:
                    noise = torch.randn(x.shape, device=device, generator=generator)
                    x = mean + beta.sqrt() * noise
                else:
                    x = mean
                x = x.clamp(-8.0, 8.0) * mask
            chunks.append(x.detach().cpu())
        outputs.append(torch.cat(chunks, dim=0))
    stacked = torch.stack(outputs, dim=0)
    return stacked.mean(dim=0), stacked.var(dim=0, unbiased=False)


def _precision_fuse(
    observed: torch.Tensor,
    observed_var: torch.Tensor,
    prior_mean: torch.Tensor,
    prior_var: torch.Tensor,
    variance_floor: float,
) -> torch.Tensor:
    floor = max(float(variance_floor), 1e-6)
    observed_precision = 1.0 / (observed_var.float() + floor)
    prior_precision = 1.0 / (prior_var.float() + floor)
    return (
        observed_precision * observed.float() + prior_precision * prior_mean.float()
    ) / (observed_precision + prior_precision).clamp_min(1e-6)


def _metrics(payload: dict[str, Any], scores: torch.Tensor) -> dict[str, Any]:
    counts = payload.get("class_counts")
    if counts is not None and not torch.is_tensor(counts):
        counts = torch.tensor(counts, dtype=torch.float32)
    return evaluate_multilabel(
        scores.float(),
        payload["labels"].float(),
        counts=counts,
        class_split=payload.get("class_split"),
    )


def _build_model(config: dict[str, Any], num_classes: int, device: torch.device) -> EvidenceVectorDenoiser:
    return EvidenceVectorDenoiser(
        num_classes=num_classes,
        hidden_dim=int(config.get("hidden_dim", 384)),
        layers=int(config.get("layers", 3)),
        time_dim=int(config.get("time_dim", 96)),
        dropout=float(config.get("dropout", 0.1)),
    ).to(device)


def _run_test(
    cfg: dict[str, Any],
    section: dict[str, Any],
    device: torch.device,
    checkpoint_dir: Path,
    feature_dir: Path,
    log_dir: Path,
) -> dict[str, Any]:
    checkpoint_path = checkpoint_dir / "joint_evidence_diffusion_best.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Joint evidence diffusion checkpoint is missing: {checkpoint_path}")
    checkpoint = torch_load(checkpoint_path, map_location=device)
    if not bool(checkpoint.get("val_gate_passed", False)):
        raise RuntimeError("Joint evidence diffusion test is forbidden because the validation gate did not pass")

    base_test = _load_split(section["base_run"], "test")
    evidence_test = _load_split(section["evidence_run"], "test")
    _check_alignment(base_test, evidence_test, "test")
    test_base = _scores(base_test)
    test_dde, test_dde_var = _reduce_semantic_margin(evidence_test)
    base_mean = checkpoint["base_mean"].float().cpu()
    base_std = checkpoint["base_std"].float().cpu()
    dde_mean = checkpoint["dde_mean"].float().cpu()
    dde_std = checkpoint["dde_std"].float().cpu()
    tail_classes = [int(index) for index in checkpoint["tail_classes"]]
    num_classes = int(checkpoint["num_classes"])
    tail_mask = torch.zeros(num_classes, dtype=torch.bool)
    tail_mask[tail_classes] = True
    test_condition = _normalise(test_base, base_mean, base_std)
    test_clean = _normalise(test_dde, dde_mean, dde_std) * tail_mask.float().view(1, -1)
    test_observed_var = test_dde_var / dde_std.pow(2).view(1, -1)

    model_config = dict(checkpoint.get("config", section))
    model = _build_model(model_config, num_classes, device)
    model.load_state_dict(checkpoint["model"])
    betas, alphas, alpha_bars = _alpha_bars(
        int(model_config.get("timesteps", 30)),
        float(model_config.get("beta_start", 1e-4)),
        float(model_config.get("beta_end", 0.02)),
    )
    prior_mean, prior_var = _sample_conditional_evidence(
        model,
        test_condition,
        tail_mask,
        betas,
        alphas,
        alpha_bars,
        samples=int(model_config.get("inference_samples", 4)),
        batch_size=int(model_config.get("eval_batch_size", 512)),
        seed=int(cfg.get("seed", 42)) + 11003,
    )
    fused_evidence = _precision_fuse(
        test_clean,
        test_observed_var,
        prior_mean,
        prior_var,
        variance_floor=float(model_config.get("variance_floor", 0.05)),
    ) * tail_mask.float().view(1, -1)
    residual = torch.sigmoid(-test_condition) * fused_evidence
    selected_alpha = float(checkpoint["selected_alpha"])
    final_scores = test_base.clone()
    final_scores[:, tail_classes] += selected_alpha * residual[:, tail_classes]
    baseline_metrics = _metrics(base_test, test_base)
    final_metrics = _metrics(base_test, final_scores)
    evidence_tail = float(
        tail_ap_vectorized(
            base_test["labels"][:, tail_classes].bool(),
            fused_evidence[:, tail_classes],
        )[0]
    )
    target = float(section.get("target_test_tail_AP", 0.75))
    reached = bool(final_metrics.get("tail_AP", 0.0) >= target)
    torch_save(
        {
            "scores": final_scores,
            "raw_scores": final_scores,
            "labels": base_test["labels"].bool(),
            "image_ids": base_test.get("image_ids", []),
            "class_split": base_test.get("class_split"),
            "class_counts": base_test.get("class_counts"),
            "tail_classes": tail_classes,
            "mode": "unsupervised_conditional_joint_evidence_diffusion",
            "selected_global_alpha": selected_alpha,
        },
        feature_dir / "diffusion_scores_test.pt",
    )
    report = {
        "method": "unsupervised_conditional_joint_evidence_diffusion",
        "uses_labels_for_diffusion_training": False,
        "uses_test_for_selection": False,
        "selected_global_alpha_from_val": selected_alpha,
        "baseline_test_tail_AP": float(baseline_metrics.get("tail_AP", 0.0)),
        "evidence_only_test_tail_AP": evidence_tail,
        "final_test_tail_AP": float(final_metrics.get("tail_AP", 0.0)),
        "final_test_mAP": float(final_metrics.get("mAP", 0.0)),
        "target_test_tail_AP": target,
        "test_target_reached": reached,
        "tail_classes": tail_classes,
        "clean_flags": {
            "test_selection": False,
            "per_class_validation_search": False,
            "manual_class_selection": False,
            "label_supervision_in_diffusion": False,
            "global_residual_parameter_count": 1,
        },
    }
    save_json(report, log_dir / "joint_evidence_diffusion_test.json")
    print(
        f"[joint-evidence-diffusion][test] reached={reached} "
        f"baseline_tail={report['baseline_test_tail_AP']:.6f} "
        f"evidence_tail={evidence_tail:.6f} final_tail={report['final_test_tail_AP']:.6f} "
        f"mAP={report['final_test_mAP']:.6f} alpha={selected_alpha:.3f}",
        flush=True,
    )
    return report


def run(config: str | dict[str, Any]) -> dict[str, Any]:
    cfg = load_config(config)
    section = dict(get_section(cfg, "joint_evidence_diffusion"))
    if not bool(section.get("enabled", True)):
        return {}
    set_seed(int(cfg.get("seed", 42)))
    device = get_device(str(cfg.get("device", "auto")))
    output = Path(str(cfg.get("output_dir", "runs/joint_evidence_diffusion")))
    checkpoint_dir = output / "checkpoints"
    feature_dir = output / "features"
    log_dir = output / "logs"
    for directory in (checkpoint_dir, feature_dir, log_dir):
        directory.mkdir(parents=True, exist_ok=True)

    if str(section.get("mode", "train_val")).lower() == "test":
        return _run_test(cfg, section, device, checkpoint_dir, feature_dir, log_dir)

    base_run = section["base_run"]
    evidence_run = section["evidence_run"]
    base_train = _load_split(base_run, "train")
    base_val = _load_split(base_run, "val")
    evidence_train = _load_split(evidence_run, "train")
    evidence_val = _load_split(evidence_run, "val")
    _check_alignment(base_train, evidence_train, "train")
    _check_alignment(base_val, evidence_val, "val")

    train_base = _scores(base_train)
    val_base = _scores(base_val)
    train_dde, train_dde_var = _reduce_semantic_margin(evidence_train)
    val_dde, val_dde_var = _reduce_semantic_margin(evidence_val)
    tail_classes = resolve_tail_classes(base_train, float(section.get("tail_ratio", 0.3125)))
    num_classes = int(train_base.shape[1])
    tail_mask = torch.zeros(num_classes, dtype=torch.bool)
    tail_mask[tail_classes] = True

    base_mean = train_base.mean(dim=0)
    base_std = train_base.std(dim=0, unbiased=False).clamp_min(1e-4)
    dde_mean = train_dde.mean(dim=0)
    dde_std = train_dde.std(dim=0, unbiased=False).clamp_min(1e-4)
    train_condition = _normalise(train_base, base_mean, base_std)
    val_condition = _normalise(val_base, base_mean, base_std)
    train_clean = _normalise(train_dde, dde_mean, dde_std) * tail_mask.float().view(1, -1)
    val_clean = _normalise(val_dde, dde_mean, dde_std) * tail_mask.float().view(1, -1)

    timesteps = int(section.get("timesteps", 30))
    beta_start = float(section.get("beta_start", 1e-4))
    beta_end = float(section.get("beta_end", 0.02))
    betas, alphas, alpha_bars = _alpha_bars(timesteps, beta_start, beta_end)
    model = _build_model(section, num_classes, device)
    optimizer = AdamW(
        model.parameters(),
        lr=float(section.get("lr", 8e-4)),
        weight_decay=float(section.get("weight_decay", 1e-4)),
    )
    batch_size = int(section.get("batch_size", 256))
    loader = DataLoader(
        TensorDataset(train_clean, train_condition),
        batch_size=batch_size,
        shuffle=True,
    )
    checkpoint_path = checkpoint_dir / "joint_evidence_diffusion_best.pt"
    best_loss = float("inf")
    best_epoch = 0
    patience = int(section.get("early_stop_patience", 20))
    stale = 0
    history = []
    for epoch in range(int(section.get("epochs", 160))):
        model.train()
        total = 0.0
        seen = 0
        for clean, condition in loader:
            clean = clean.to(device).float()
            condition = condition.to(device).float()
            optimizer.zero_grad(set_to_none=True)
            loss = _noise_loss(model, clean, condition, tail_mask.to(device), alpha_bars.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(section.get("grad_clip", 1.0)))
            optimizer.step()
            total += float(loss.item()) * int(clean.shape[0])
            seen += int(clean.shape[0])
        train_loss = total / max(seen, 1)
        val_loss = _validation_noise_loss(
            model,
            val_clean,
            val_condition,
            tail_mask,
            alpha_bars,
            batch_size=int(section.get("eval_batch_size", 512)),
            seed=int(cfg.get("seed", 42)) + 7001,
        )
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})
        print(
            f"[joint-evidence-diffusion][epoch {epoch + 1}] "
            f"train_loss={train_loss:.6f} val_loss={val_loss:.6f}",
            flush=True,
        )
        if val_loss < best_loss - float(section.get("min_delta", 1e-5)):
            best_loss = val_loss
            best_epoch = epoch + 1
            stale = 0
            torch_save(
                {
                    "model": model.state_dict(),
                    "best_epoch": best_epoch,
                    "best_val_noise_loss": best_loss,
                    "base_mean": base_mean,
                    "base_std": base_std,
                    "dde_mean": dde_mean,
                    "dde_std": dde_std,
                    "tail_classes": tail_classes,
                    "num_classes": num_classes,
                    "config": section,
                },
                checkpoint_path,
            )
        else:
            stale += 1
            if stale >= patience:
                break

    checkpoint = torch_load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    prior_mean, prior_var = _sample_conditional_evidence(
        model,
        val_condition,
        tail_mask,
        betas,
        alphas,
        alpha_bars,
        samples=int(section.get("inference_samples", 4)),
        batch_size=int(section.get("eval_batch_size", 512)),
        seed=int(cfg.get("seed", 42)) + 9001,
    )
    val_observed_var = val_dde_var / dde_std.pow(2).view(1, -1)
    fused_evidence = _precision_fuse(
        val_clean,
        val_observed_var,
        prior_mean,
        prior_var,
        variance_floor=float(section.get("variance_floor", 0.05)),
    ) * tail_mask.float().view(1, -1)
    underactivation = torch.sigmoid(-val_condition)
    residual = underactivation * fused_evidence
    alpha_values = [float(value) for value in section.get("residual_alphas", [index * 0.05 for index in range(81)])]
    alpha_tensor = torch.tensor(alpha_values, dtype=torch.float32).view(-1, 1, 1)
    labels_tail = base_val["labels"][:, tail_classes].bool()
    score_grid = val_base[:, tail_classes].unsqueeze(0) + alpha_tensor * residual[:, tail_classes].unsqueeze(0)
    ap_grid = tail_ap_vectorized(labels_tail, score_grid)
    best_ap, best_index = torch.max(ap_grid, dim=0)
    selected_alpha = alpha_values[int(best_index)]
    final_scores = val_base.clone()
    final_scores[:, tail_classes] += selected_alpha * residual[:, tail_classes]
    baseline_metrics = _metrics(base_val, val_base)
    final_metrics = _metrics(base_val, final_scores)
    evidence_tail = float(tail_ap_vectorized(labels_tail, fused_evidence[:, tail_classes])[0])
    target = float(section.get("target_val_tail_AP", 0.76))
    minimum_evidence = float(section.get("minimum_evidence_tail_AP", 0.68))
    passed = bool(final_metrics.get("tail_AP", 0.0) >= target and evidence_tail >= minimum_evidence)
    checkpoint["selected_alpha"] = float(selected_alpha)
    checkpoint["val_tail_AP"] = float(final_metrics.get("tail_AP", 0.0))
    checkpoint["evidence_only_val_tail_AP"] = evidence_tail
    checkpoint["val_gate_passed"] = passed
    torch_save(checkpoint, checkpoint_path)
    torch_save(
        {
            "scores": final_scores,
            "raw_scores": final_scores,
            "labels": base_val["labels"].bool(),
            "image_ids": base_val.get("image_ids", []),
            "class_split": base_val.get("class_split"),
            "class_counts": base_val.get("class_counts"),
            "tail_classes": tail_classes,
            "mode": "unsupervised_conditional_joint_evidence_diffusion",
        },
        feature_dir / "diffusion_scores_val.pt",
    )
    report = {
        "method": "unsupervised_conditional_joint_evidence_diffusion",
        "uses_labels_for_diffusion_training": False,
        "best_epoch": int(best_epoch),
        "best_val_noise_loss": float(best_loss),
        "selected_global_alpha": float(selected_alpha),
        "baseline_val_tail_AP": float(baseline_metrics.get("tail_AP", 0.0)),
        "evidence_only_val_tail_AP": evidence_tail,
        "final_val_tail_AP": float(final_metrics.get("tail_AP", 0.0)),
        "final_val_mAP": float(final_metrics.get("mAP", 0.0)),
        "target_val_tail_AP": target,
        "minimum_evidence_tail_AP": minimum_evidence,
        "val_gate_passed": passed,
        "tail_classes": tail_classes,
        "history": history,
        "clean_flags": {
            "test_loaded": False,
            "per_class_validation_search": False,
            "manual_class_selection": False,
            "label_supervision_in_diffusion": False,
            "global_residual_parameter_count": 1,
        },
    }
    save_json(report, log_dir / "joint_evidence_diffusion_val.json")
    print(
        f"[joint-evidence-diffusion][val] passed={passed} "
        f"baseline_tail={report['baseline_val_tail_AP']:.6f} "
        f"evidence_tail={evidence_tail:.6f} final_tail={report['final_val_tail_AP']:.6f} "
        f"alpha={selected_alpha:.3f}",
        flush=True,
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def main() -> None:
    report = run(parse_args().config)
    if report and not bool(report.get("val_gate_passed", False)):
        if "val_gate_passed" in report:
            raise SystemExit(2)
        if "test_target_reached" in report and not bool(report["test_target_reached"]):
            raise SystemExit(3)


if __name__ == "__main__":
    main()
