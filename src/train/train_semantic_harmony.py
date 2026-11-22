from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.semantic_harmony import SemanticHarmonyPosterior, reduce_diffusion_trajectory
from src.utils.config import get_section, load_config
from src.utils.io import save_json, stage_dirs, torch_load, torch_save
from src.utils.losses import multilabel_loss_with_logits
from src.utils.metrics import evaluate_multilabel
from src.utils.seed import set_seed


def _feature_dir(path: str | Path) -> Path:
    path = Path(path)
    return path if path.name == "features" else path / "features"


def _load_aligned_split(config: dict[str, Any], split: str) -> dict[str, Any]:
    section = get_section(config, "semantic_harmony")
    evidence_source = section.get(f"{split}_evidence_run", section["evidence_run"])
    evidence_dir = _feature_dir(evidence_source)
    visual_dir = _feature_dir(section["visual_run"])
    evidence = torch_load(evidence_dir / f"diffusion_scores_{split}.pt", map_location="cpu")
    visual = torch_load(visual_dir / f"features_{split}.pt", map_location="cpu")
    evidence_ids = [str(value) for value in evidence.get("image_ids", [])]
    visual_ids = [str(value) for value in visual.get("image_ids", [])]
    if evidence_ids != visual_ids:
        raise ValueError(f"evidence and visual image ids differ for split={split}")
    labels = evidence["labels"].float()
    if not torch.equal(labels.bool(), visual["labels"].bool()):
        raise ValueError(f"evidence and visual labels differ for split={split}")
    bank = evidence.get("evidence_bank")
    if bank is None:
        raise KeyError(f"normalized evidence_bank is missing for split={split}")
    prompt_reliability = section.get("prompt_reliability", {})
    if not isinstance(prompt_reliability, dict):
        prompt_reliability = {}
    reliability_index = None
    if bool(prompt_reliability.get("enabled", False)):
        evidence_types = [str(value) for value in evidence.get("evidence_types", [])]
        evidence_name = str(prompt_reliability.get("evidence", "dec_ratio"))
        if evidence_name not in evidence_types:
            raise ValueError(
                f"prompt reliability evidence {evidence_name!r} is missing for split={split}: "
                f"{evidence_types}"
            )
        reliability_index = evidence_types.index(evidence_name)
    decomposition = section.get("matched_noise_decomposition", {})
    if not isinstance(decomposition, dict):
        decomposition = {"enabled": bool(decomposition)}
    return {
        "trajectory": reduce_diffusion_trajectory(
            bank,
            reliability_evidence_index=reliability_index,
            reliability_temperature=float(prompt_reliability.get("temperature", 1.0)),
            reliability_uncertainty_weight=float(
                prompt_reliability.get("uncertainty_weight", 0.5)
            ),
            reliability_group_size=prompt_reliability.get("group_size"),
            decompose_noise_axes=bool(decomposition.get("enabled", False)),
        ),
        "evidence_bank": bank.float(),
        "visual_features": visual["Z"].float(),
        "visual_logits": visual["baseline_logits"].float(),
        "labels": labels,
        "image_ids": evidence_ids,
        "class_names": list(evidence.get("class_names", [])),
        "class_split": evidence.get("class_split") or visual.get("class_split"),
        "class_counts": evidence.get("class_counts") or visual.get("class_counts"),
        "scored_class_indices": list(
            evidence.get("scored_class_indices", range(labels.shape[1]))
        ),
        "condition_noise_mode": str(
            evidence.get("condition_noise_mode", "unspecified")
        ),
        "trajectory_mode": str(evidence.get("trajectory_mode", "unspecified")),
    }


@torch.no_grad()
def _encode_class_text(
    class_names: list[str],
    model_id: str,
    device: torch.device,
    template: str,
) -> torch.Tensor:
    try:
        from transformers import CLIPTextModel, CLIPTokenizer
    except Exception as exc:  # pragma: no cover - optional server dependency.
        raise ImportError("semantic HARMONY requires the frozen SD text encoder") from exc
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder").to(device)
    encoder.eval()
    prompts = [template.format(str(name).replace("_", " ")) for name in class_names]
    tokens = tokenizer(
        prompts,
        padding="max_length",
        truncation=True,
        max_length=tokenizer.model_max_length,
        return_tensors="pt",
    ).to(device)
    output = encoder(**tokens, return_dict=True)
    pooled = getattr(output, "pooler_output", None)
    if pooled is None:
        positions = tokens.attention_mask.sum(dim=1).sub(1).clamp_min(0)
        pooled = output.last_hidden_state[
            torch.arange(len(class_names), device=device), positions
        ]
    result = torch.nn.functional.normalize(pooled.float(), dim=-1).cpu()
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def _class_text_features(
    config: dict[str, Any],
    class_names: list[str],
    device: torch.device,
    output_dir: Path,
) -> torch.Tensor:
    section = get_section(config, "semantic_harmony")
    path = output_dir / "features" / "class_text_features.pt"
    if path.exists():
        payload = torch_load(path, map_location="cpu")
        if payload.get("class_names") == class_names:
            return payload["features"].float()
    model_id = str(section.get("text_model_id", get_section(config, "diffusion_score").get("model_id")))
    template = str(section.get("text_template", "a natural photograph containing a {}"))
    features = _encode_class_text(class_names, model_id, device, template)
    torch_save(
        {"features": features, "class_names": class_names, "template": template, "model_id": model_id},
        path,
    )
    return features


def _normalise_visual(train: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    mean = train.mean(dim=(0, 1), keepdim=True)
    std = train.std(dim=(0, 1), keepdim=True, unbiased=False).clamp_min(1e-5)
    return (value - mean) / std, {"mean": mean, "std": std}


def _apply_visual_normaliser(value: torch.Tensor, normaliser: dict[str, torch.Tensor]) -> torch.Tensor:
    return (value - normaliser["mean"]) / normaliser["std"]


def _positive_weights(
    labels: torch.Tensor,
    cap: float,
    power: float = 0.5,
) -> torch.Tensor:
    positives = (labels > 0).sum(dim=0).float().clamp_min(1.0)
    negatives = (labels == 0).sum(dim=0).float()
    ratio = negatives.clamp_min(1.0) / positives
    return ratio.pow(float(power)).clamp(1.0, float(cap))


@torch.no_grad()
def _predict(
    model: SemanticHarmonyPosterior,
    payload: dict[str, Any],
    class_text: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    model.eval()
    loader = DataLoader(
        TensorDataset(payload["trajectory"], payload["visual_features"], payload["visual_logits"]),
        batch_size=batch_size,
        shuffle=False,
    )
    collected: dict[str, list[torch.Tensor]] = {}
    text = class_text.to(device)
    for trajectory, visual, logits in loader:
        output = model(trajectory.to(device), visual.to(device), logits.to(device), text)
        active = torch.zeros(logits.shape[1], dtype=torch.bool, device=device)
        active[payload["scored_class_indices"]] = True
        output["fused_logits"][:, ~active] = logits.to(device)[:, ~active]
        for key in ("diffusion_logits", "fused_logits", "gate", "reliability", "time_weights"):
            collected.setdefault(key, []).append(output[key].detach().cpu())
    return {key: torch.cat(values, dim=0) for key, values in collected.items()}


def _metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    class_split: dict[str, list[int]],
) -> dict[str, Any]:
    return evaluate_multilabel(logits, labels, class_split=class_split)


def run(config: str | Path | dict[str, Any]) -> dict[str, Any]:
    cfg = load_config(config)
    section = get_section(cfg, "semantic_harmony")
    if not section:
        raise ValueError("semantic_harmony config section is required")
    set_seed(int(cfg.get("seed", 42)))
    device_name = str(cfg.get("device", "cuda"))
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    dirs = stage_dirs(cfg["output_dir"])

    train = _load_aligned_split(cfg, "train")
    val = _load_aligned_split(cfg, "val")
    if train["class_names"] != val["class_names"]:
        raise ValueError("train and validation class names differ")
    class_split = train["class_split"]
    if not class_split:
        raise ValueError("dataset-provided class_split is required")
    class_text = _class_text_features(cfg, train["class_names"], device, dirs["root"])

    train_visual, visual_normaliser = _normalise_visual(train["visual_features"], train["visual_features"])
    train["visual_features"] = train_visual
    val["visual_features"] = _apply_visual_normaliser(val["visual_features"], visual_normaliser)

    model = SemanticHarmonyPosterior(
        evidence_dim=int(train["trajectory"].shape[-1]),
        visual_dim=int(train["visual_features"].shape[-1]),
        text_dim=int(class_text.shape[-1]),
        hidden_dim=int(section.get("hidden_dim", 96)),
        dropout=float(section.get("dropout", 0.1)),
        underactivation_temperature=float(section.get("underactivation_temperature", 1.0)),
        max_residual=float(section.get("max_residual", 6.0)),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(section.get("lr", 8e-4)),
        weight_decay=float(section.get("weight_decay", 1e-4)),
    )
    epochs = int(section.get("epochs", 300))
    batch_size = int(section.get("batch_size", 96))
    eval_every = max(1, int(section.get("eval_every", 5)))
    diff_weight = float(section.get("diffusion_loss_weight", 0.5))
    harmonic_weight = float(section.get("harmonic_loss_weight", 0.05))
    positive_weight = _positive_weights(
        train["labels"],
        float(section.get("positive_weight_cap", 12.0)),
        float(section.get("positive_weight_power", 0.5)),
    ).to(device)
    loss_type = str(section.get("loss", "bce"))
    train_loader = DataLoader(
        TensorDataset(
            train["trajectory"],
            train["visual_features"],
            train["visual_logits"],
            train["labels"],
        ),
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
    )
    text = class_text.to(device)
    best_tail = -1.0
    best_epoch = 0
    history: list[dict[str, Any]] = []
    checkpoint_path = dirs["checkpoints"] / "semantic_harmony_best.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        samples = 0
        for trajectory, visual, visual_logits, labels in train_loader:
            trajectory = trajectory.to(device)
            visual = visual.to(device)
            visual_logits = visual_logits.to(device)
            labels = labels.to(device)
            output = model(trajectory, visual, visual_logits, text)
            fused_loss = multilabel_loss_with_logits(
                output["fused_logits"], labels, loss_type=loss_type, positive_weight=positive_weight
            )
            diffusion_loss = multilabel_loss_with_logits(
                output["diffusion_logits"], labels, loss_type=loss_type, positive_weight=positive_weight
            )
            harmonic = model.harmonic_loss(output["timestep_logits"])
            loss = fused_loss + diff_weight * diffusion_loss + harmonic_weight * harmonic
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(section.get("grad_clip", 5.0)))
            optimizer.step()
            total_loss += float(loss.item()) * int(labels.shape[0])
            samples += int(labels.shape[0])

        if epoch % eval_every != 0 and epoch != epochs:
            continue
        outputs = _predict(model, val, class_text, batch_size * 2, device)
        fused = _metrics(outputs["fused_logits"], val["labels"], class_split)
        diffusion = _metrics(outputs["diffusion_logits"], val["labels"], class_split)
        record = {
            "epoch": epoch,
            "loss": total_loss / max(samples, 1),
            "fused_mAP": fused["mAP"],
            "fused_tail_AP": fused["tail_AP"],
            "diffusion_mAP": diffusion["mAP"],
            "diffusion_tail_AP": diffusion["tail_AP"],
            "mean_gate": float(outputs["gate"].mean()),
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        if float(fused["tail_AP"]) > best_tail:
            best_tail = float(fused["tail_AP"])
            best_epoch = epoch
            torch_save(
                {
                    "model": model.state_dict(),
                    "model_config": {
                        "evidence_dim": model.evidence_dim,
                        "visual_dim": model.visual_dim,
                        "text_dim": model.text_dim,
                        "hidden_dim": model.hidden_dim,
                        "dropout": float(section.get("dropout", 0.1)),
                        "underactivation_temperature": model.underactivation_temperature,
                        "max_residual": model.max_residual,
                    },
                    "visual_normaliser": visual_normaliser,
                    "class_names": train["class_names"],
                    "class_split": class_split,
                    "best_epoch": best_epoch,
                    "validation_tail_AP": best_tail,
                    "protocol": "train labels only; aggregate validation tail_AP selects epoch",
                },
                checkpoint_path,
            )

    checkpoint = torch_load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    outputs = _predict(model, val, class_text, batch_size * 2, device)
    fused_metrics = _metrics(outputs["fused_logits"], val["labels"], class_split)
    diffusion_metrics = _metrics(outputs["diffusion_logits"], val["labels"], class_split)
    baseline_metrics = _metrics(val["visual_logits"], val["labels"], class_split)
    summary = {
        "method": "HARMONY-Semantic-C1",
        "split": "val",
        "best_epoch": best_epoch,
        "fused": fused_metrics,
        "diffusion_only": diffusion_metrics,
        "baseline": baseline_metrics,
        "tail_gain_over_baseline": fused_metrics["tail_AP"] - baseline_metrics["tail_AP"],
        "mAP_gain_over_baseline": fused_metrics["mAP"] - baseline_metrics["mAP"],
        "uses_strong_base": False,
        "uses_test_labels": False,
        "manual_class_selection": False,
        "class_specific_validation_parameters": False,
        "parameter_selection": "one aggregate validation metric for epoch only",
        "checkpoint": str(checkpoint_path),
        "history": history,
    }
    save_json(summary, dirs["logs"] / "semantic_harmony_val_summary.json")
    print(json.dumps({
        "best_epoch": best_epoch,
        "val_mAP": fused_metrics["mAP"],
        "val_tail_AP": fused_metrics["tail_AP"],
        "diffusion_tail_AP": diffusion_metrics["tail_AP"],
        "baseline_tail_AP": baseline_metrics["tail_AP"],
    }), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the shared HARMONY semantic posterior")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
