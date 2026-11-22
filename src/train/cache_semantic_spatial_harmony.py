from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Subset
from tqdm import tqdm

from src.train.cache_diffusion_scores import DiffusionEvidenceScorer
from src.train.common import build_dataset, make_loader, move_batch, output_dirs
from src.utils.config import get_section, load_config
from src.utils.io import save_json, torch_save
from src.utils.memory import get_device
from src.utils.seed import set_seed


def _unwrap_feature_map(output: Any) -> torch.Tensor:
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)):
        for item in output:
            try:
                return _unwrap_feature_map(item)
            except (TypeError, ValueError):
                continue
    sample = getattr(output, "sample", None)
    if torch.is_tensor(sample):
        return sample
    raise TypeError(f"could not find feature map in output type {type(output)!r}")


def _base_dataset(dataset):
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    return dataset


def _signature(config: dict[str, Any], class_names: list[str], split: str) -> str:
    payload = {
        "split": split,
        "dataset": get_section(config, "dataset"),
        "semantic_spatial_cache": get_section(config, "semantic_spatial_cache"),
        "class_names": class_names,
        "seed": int(config.get("seed", 42)),
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


class SemanticSpatialScorer(DiffusionEvidenceScorer):
    """Frozen SD target-vs-confounder spatial trajectory extractor."""

    def __init__(
        self,
        config: dict[str, Any],
        class_names: list[str],
        device: torch.device,
        full_config: dict[str, Any],
    ) -> None:
        score_config = dict(config)
        score_config["use_hard_negatives"] = True
        score_config.setdefault("evidence_types", ["dec_margin"])
        super().__init__(score_config, class_names, device, full_config=full_config)
        if self.selected_hard_negative_prompt_embeds is None:
            raise ValueError("semantic spatial evidence requires automatic hard negatives")
        self.spatial_layer_names = list(
            config.get("spatial_layers", ["mid_block", "up_blocks.2"])
        )
        self.spatial_modules = [self._resolve_module(name) for name in self.spatial_layer_names]
        self.grid_size = int(config.get("grid_size", 8))
        self.channel_groups = int(config.get("channel_groups", 8))
        if self.grid_size <= 0 or self.channel_groups <= 0:
            raise ValueError("grid_size and channel_groups must be positive")
        self.spatial_token_dim = 4 * self.channel_groups + 3
        self.cache_visual_attention = bool(config.get("cache_visual_attention", False))
        if self.cache_visual_attention and self.guided_crop_model is None:
            raise ValueError(
                "cache_visual_attention requires guided_crop.enabled and its weak baseline checkpoint"
            )
        print(
            "[semantic_spatial_cache] "
            f"layers={self.spatial_layer_names} grid={self.grid_size} "
            f"groups={self.channel_groups} token_dim={self.spatial_token_dim}",
            flush=True,
        )

    def _resolve_module(self, name: str) -> nn.Module:
        normalized = str(name).strip().lower()
        if normalized == "mid_block":
            return self.unet.mid_block
        if normalized.startswith("up_blocks."):
            return self.unet.up_blocks[int(normalized.rsplit(".", 1)[1])]
        if normalized.startswith("down_blocks."):
            return self.unet.down_blocks[int(normalized.rsplit(".", 1)[1])]
        raise ValueError(f"unsupported spatial layer: {name}")

    def _forward_capture(
        self,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        prompt_embeddings: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        captured: list[torch.Tensor | None] = [None] * len(self.spatial_modules)
        handles = []
        for level, module in enumerate(self.spatial_modules):
            def hook(
                _module: nn.Module,
                _inputs: tuple[Any, ...],
                output: Any,
                index: int = level,
            ) -> None:
                captured[index] = _unwrap_feature_map(output)

            handles.append(module.register_forward_hook(hook))
        try:
            prediction = self._run_unet(
                latents,
                timesteps,
                prompt_embeddings,
            )
        finally:
            for handle in handles:
                handle.remove()
        if any(value is None for value in captured):
            raise RuntimeError("failed to capture one or more configured U-Net spatial layers")
        return prediction, [value for value in captured if value is not None]

    def _resize_and_normalize(self, feature: torch.Tensor) -> torch.Tensor:
        feature = F.adaptive_avg_pool2d(feature.float(), (self.grid_size, self.grid_size))
        feature = feature.permute(0, 2, 3, 1)
        feature = F.layer_norm(feature, (feature.shape[-1],))
        return feature.permute(0, 3, 1, 2)

    def _group_stats(self, feature: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, channels, height, width = feature.shape
        group_width = int(math.ceil(float(channels) / float(self.channel_groups)))
        padded_channels = group_width * self.channel_groups
        if padded_channels != channels:
            feature = F.pad(feature, (0, 0, 0, 0, 0, padded_channels - channels))
        grouped = feature.view(batch, self.channel_groups, group_width, height, width)
        return grouped.mean(dim=2), grouped.square().mean(dim=2).clamp_min(1e-8).sqrt()

    def _contrast_tokens(
        self,
        target: torch.Tensor,
        negative: torch.Tensor,
        empty: torch.Tensor,
        error_contrast: torch.Tensor,
    ) -> torch.Tensor:
        target = self._resize_and_normalize(target)
        negative = self._resize_and_normalize(negative)
        empty = self._resize_and_normalize(empty)
        target_negative = target - negative
        target_empty = target - empty
        tn_mean, tn_rms = self._group_stats(target_negative)
        te_mean, te_rms = self._group_stats(target_empty)

        error = F.adaptive_avg_pool2d(
            error_contrast[:, None].float(),
            (self.grid_size, self.grid_size),
        )
        error_mean = error.mean(dim=(2, 3), keepdim=True)
        error_std = error.std(dim=(2, 3), keepdim=True, unbiased=False).clamp_min(1e-6)
        error_z = (error - error_mean) / error_std
        error_mean_map = error_mean.expand_as(error)
        error_std_map = error_std.expand_as(error)
        token_map = torch.cat(
            (tn_mean, tn_rms, te_mean, te_rms, error_z, error_mean_map, error_std_map),
            dim=1,
        )
        return token_map.permute(0, 2, 3, 1).flatten(1, 2)

    @torch.no_grad()
    def _score_tokens(self, images: torch.Tensor) -> torch.Tensor:
        pixels = self._prepare_pixels(images)
        self.vae_encoded_images += int(images.shape[0])
        latents = self.vae.encode(pixels).latent_dist.mode()
        latents = latents * float(getattr(self.vae.config, "scaling_factor", 0.18215))
        batch_size = int(images.shape[0])
        scored_positions = {
            int(class_index): position
            for position, class_index in enumerate(self.scored_class_indices)
        }
        output = torch.zeros(
            batch_size,
            len(self.scored_class_indices),
            len(self.timesteps),
            len(self.spatial_modules),
            self.grid_size * self.grid_size,
            self.spatial_token_dim,
            device=self.device,
            dtype=torch.float32,
        )
        counts = torch.zeros(
            len(self.scored_class_indices),
            len(self.timesteps),
            device=self.device,
            dtype=torch.float32,
        )

        for _noise_index in range(self.noise_samples):
            for timestep_index, (target_state, confounder_state) in enumerate(
                self._condition_trajectory_pairs(latents)
            ):
                timestep, noisy, noise = target_state
                confounder_timestep, confounder_noisy, confounder_noise = (
                    confounder_state
                )
                if confounder_timestep != timestep:
                    raise RuntimeError("condition trajectories must share timesteps")
                timestep_batch = torch.full(
                    (batch_size,), timestep, device=self.device, dtype=torch.long
                )
                empty_embed = self.empty_embed.repeat(batch_size, 1, 1)
                empty_prediction, empty_maps = self._forward_capture(
                    noisy,
                    timestep_batch,
                    empty_embed,
                )

                prompt_splits = self.selected_prompt_embeds.split(
                    self.prompt_chunk_size,
                    dim=0,
                )
                negative_splits = self.selected_hard_negative_prompt_embeds.split(
                    self.prompt_chunk_size,
                    dim=0,
                )
                class_offset = 0
                for prompt_embeddings, negative_embeddings in zip(
                    prompt_splits,
                    negative_splits,
                ):
                    chunk = int(prompt_embeddings.shape[0])
                    effective = batch_size * chunk
                    noisy_chunk = noisy.repeat_interleave(chunk, dim=0)
                    noise_chunk = noise.repeat_interleave(chunk, dim=0)
                    confounder_noisy_chunk = confounder_noisy.repeat_interleave(
                        chunk,
                        dim=0,
                    )
                    confounder_noise_chunk = confounder_noise.repeat_interleave(
                        chunk,
                        dim=0,
                    )
                    time_chunk = torch.full(
                        (effective,), timestep, device=self.device, dtype=torch.long
                    )
                    target_prediction, target_maps = self._forward_capture(
                        noisy_chunk,
                        time_chunk,
                        prompt_embeddings.repeat(batch_size, 1, 1),
                    )
                    negative_prediction, negative_maps = self._forward_capture(
                        confounder_noisy_chunk,
                        time_chunk,
                        negative_embeddings.repeat(batch_size, 1, 1),
                    )
                    target_error = (target_prediction.float() - noise_chunk.float()).square().mean(dim=1)
                    negative_error = (
                        negative_prediction.float() - confounder_noise_chunk.float()
                    ).square().mean(dim=1)
                    error_contrast = negative_error - target_error

                    level_tokens = []
                    for target_map, negative_map, empty_map in zip(
                        target_maps,
                        negative_maps,
                        empty_maps,
                    ):
                        empty_chunk = empty_map.repeat_interleave(chunk, dim=0)
                        level_tokens.append(
                            self._contrast_tokens(
                                target_map,
                                negative_map,
                                empty_chunk,
                                error_contrast,
                            )
                        )
                    chunk_tokens = torch.stack(level_tokens, dim=1)
                    chunk_tokens = chunk_tokens.view(
                        batch_size,
                        chunk,
                        len(self.spatial_modules),
                        self.grid_size * self.grid_size,
                        self.spatial_token_dim,
                    )
                    prompt_classes = self.selected_prompt_classes[
                        class_offset : class_offset + chunk
                    ]
                    for local_index, class_index_tensor in enumerate(prompt_classes):
                        class_index = int(class_index_tensor.item())
                        output_index = scored_positions[class_index]
                        output[:, output_index, timestep_index] += chunk_tokens[:, local_index]
                        counts[output_index, timestep_index] += 1.0
                    class_offset += chunk

        divisor = counts.clamp_min(1.0)[None, :, :, None, None, None]
        output = output / divisor
        return output

    @torch.no_grad()
    def score_batch_payload(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        visual_attention = None
        visual_logits = None
        if self.cache_visual_attention:
            assert self.guided_crop_model is not None
            feature_map = self.guided_crop_model.backbone(images)
            class_features, attention = self.guided_crop_model.label_wise(
                feature_map,
                return_attention=True,
            )
            visual_logits = self.guided_crop_model.classifier(class_features)
            attention = attention[:, self.scored_class_indices]
            attention = F.interpolate(
                attention.float(),
                size=(self.grid_size, self.grid_size),
                mode="bilinear",
                align_corners=False,
            ).flatten(2)
            visual_attention = attention / attention.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return {
            "tokens": self._score_tokens(images),
            "visual_attention": visual_attention,
            "visual_logits": visual_logits.detach().float() if visual_logits is not None else None,
        }

    @torch.no_grad()
    def score_batch(self, images: torch.Tensor) -> torch.Tensor:
        return self.score_batch_payload(images)["tokens"]


def _flush_shard(
    directory: Path,
    split: str,
    shard_index: int,
    tokens: torch.Tensor,
    labels: torch.Tensor,
    image_ids: list[str],
    visual_attention: torch.Tensor | None = None,
    visual_logits: torch.Tensor | None = None,
) -> dict[str, Any]:
    path = directory / f"semantic_spatial_{split}_{shard_index:05d}.pt"
    payload = {"tokens": tokens, "labels": labels.bool(), "image_ids": image_ids}
    if visual_attention is not None:
        payload["visual_attention"] = visual_attention
    if visual_logits is not None:
        payload["visual_logits"] = visual_logits
    torch_save(payload, path)
    return {"path": str(path), "samples": int(tokens.shape[0])}


@torch.no_grad()
def _cache_split(
    config: dict[str, Any],
    split: str,
    scorer: SemanticSpatialScorer,
    device: torch.device,
) -> Path:
    section = get_section(config, "semantic_spatial_cache")
    dirs = output_dirs(config)
    manifest_path = dirs["features"] / f"semantic_spatial_{split}_manifest.json"
    signature = _signature(config, scorer.class_names, split)
    if bool(section.get("reuse_completed_splits", True)) and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("complete")
            and manifest.get("signature") == signature
            and all(Path(item["path"]).exists() for item in manifest.get("shards", []))
        ):
            print(f"[semantic_spatial_cache] split={split} reused", flush=True)
            return manifest_path

    counter_start = scorer.efficiency_counters()
    wall_start = time.perf_counter()
    previous_efficiency: dict[str, Any] = {}
    telemetry_covers_all_samples = True
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def efficiency_progress() -> dict[str, Any]:
        current = scorer.efficiency_counters()
        progress: dict[str, Any] = {}
        for key, value in current.items():
            progress[key] = int(previous_efficiency.get(key, 0)) + int(
                value - counter_start[key]
            )
        progress["elapsed_seconds"] = float(
            previous_efficiency.get("elapsed_seconds", 0.0)
        ) + float(time.perf_counter() - wall_start)
        current_peak = (
            int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda"
            else 0
        )
        progress["peak_memory_bytes"] = max(
            int(previous_efficiency.get("peak_memory_bytes", 0)),
            current_peak,
        )
        progress["telemetry_covers_all_samples"] = bool(
            telemetry_covers_all_samples
        )
        return progress

    dataset = build_dataset(config, split)
    shard_dir = dirs["features"] / f"semantic_spatial_{split}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    progress_path = shard_dir / "progress.json"
    shards: list[dict[str, Any]] = []
    completed = 0
    if bool(section.get("resume", True)) and progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress.get("signature") == signature:
            shards = list(progress.get("shards", []))
            completed = int(progress.get("samples", 0))
            previous_efficiency = dict(progress.get("efficiency_progress", {}))
            if completed > 0 and not previous_efficiency:
                telemetry_covers_all_samples = False
    if completed:
        dataset = Subset(dataset, list(range(completed, len(dataset))))
        print(f"[semantic_spatial_cache] split={split} resume={completed}", flush=True)

    loader = make_loader(
        dataset,
        batch_size=int(section.get("batch_size", 1)),
        shuffle=False,
        num_workers=int(section.get("num_workers", 0)),
    )
    shard_size = max(1, int(section.get("shard_size", 32)))
    cache_fp16 = bool(section.get("cache_fp16", True))
    token_buffer: list[torch.Tensor] = []
    attention_buffer: list[torch.Tensor] = []
    visual_logit_buffer: list[torch.Tensor] = []
    label_buffer: list[torch.Tensor] = []
    id_buffer: list[str] = []
    shard_index = len(shards)
    buffered = 0

    def score_with_fallback(images: torch.Tensor) -> dict[str, torch.Tensor | None]:
        try:
            payload = scorer.score_batch_payload(images)
            return {
                key: (value.detach().cpu() if value is not None else None)
                for key, value in payload.items()
            }
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or images.shape[0] <= 1:
                raise
            torch.cuda.empty_cache()
            middle = int(images.shape[0]) // 2
            left = score_with_fallback(images[:middle])
            right = score_with_fallback(images[middle:])
            return {
                key: (
                    torch.cat((left[key], right[key]), dim=0)
                    if left[key] is not None and right[key] is not None
                    else None
                )
                for key in left
            }

    def flush(force: bool = False) -> None:
        nonlocal token_buffer, attention_buffer, visual_logit_buffer, label_buffer, id_buffer
        nonlocal shard_index, buffered, completed, shards
        if buffered == 0 or (buffered < shard_size and not force):
            return
        tokens = torch.cat(token_buffer, dim=0)
        labels = torch.cat(label_buffer, dim=0)
        visual_attention = torch.cat(attention_buffer, dim=0) if attention_buffer else None
        visual_logits = torch.cat(visual_logit_buffer, dim=0) if visual_logit_buffer else None
        ids = list(id_buffer)
        while tokens.shape[0] >= shard_size or (force and tokens.shape[0]):
            take = min(shard_size, int(tokens.shape[0]))
            shards.append(
                _flush_shard(
                    shard_dir,
                    split,
                    shard_index,
                    tokens[:take],
                    labels[:take],
                    ids[:take],
                    visual_attention[:take] if visual_attention is not None else None,
                    visual_logits[:take] if visual_logits is not None else None,
                )
            )
            shard_index += 1
            completed += take
            tokens = tokens[take:]
            labels = labels[take:]
            if visual_attention is not None:
                visual_attention = visual_attention[take:]
            if visual_logits is not None:
                visual_logits = visual_logits[take:]
            ids = ids[take:]
            save_json(
                {
                    "signature": signature,
                    "samples": completed,
                    "shards": shards,
                    "efficiency_progress": efficiency_progress(),
                },
                progress_path,
            )
        token_buffer = [tokens] if tokens.shape[0] else []
        label_buffer = [labels] if labels.shape[0] else []
        attention_buffer = (
            [visual_attention]
            if visual_attention is not None and visual_attention.shape[0]
            else []
        )
        visual_logit_buffer = (
            [visual_logits]
            if visual_logits is not None and visual_logits.shape[0]
            else []
        )
        id_buffer = ids
        buffered = int(tokens.shape[0])

    for images, labels, image_ids in tqdm(loader, desc=f"semantic spatial {split}", leave=False):
        images = images.to(device, non_blocking=True)
        scored = score_with_fallback(images)
        tokens = scored["tokens"]
        visual_attention = scored["visual_attention"]
        visual_logits = scored["visual_logits"]
        assert tokens is not None
        if cache_fp16:
            tokens = tokens.half()
            if visual_attention is not None:
                visual_attention = visual_attention.half()
            if visual_logits is not None:
                visual_logits = visual_logits.half()
        token_buffer.append(tokens)
        if visual_attention is not None:
            attention_buffer.append(visual_attention)
        if visual_logits is not None:
            visual_logit_buffer.append(visual_logits)
        label_buffer.append(labels.detach().cpu().bool())
        id_buffer.extend([str(value) for value in image_ids])
        buffered += int(tokens.shape[0])
        flush(force=False)
    flush(force=True)

    base = _base_dataset(dataset)
    efficiency = efficiency_progress()
    efficiency.update(
        {
            "split": split,
            "samples": completed,
            "classes": len(scorer.class_names),
            "scored_classes": len(scorer.scored_class_indices),
            "trajectory_mode": scorer.trajectory_mode,
            "condition_noise_mode": scorer.condition_noise_mode,
            "unet_latent_evaluations_per_sample": (
                float(efficiency["unet_latent_evaluations"])
                / max(completed, 1)
            ),
        }
    )
    manifest = {
        "complete": True,
        "signature": signature,
        "split": split,
        "samples": completed,
        "shards": shards,
        "class_names": scorer.class_names,
        "class_split": getattr(base, "class_split", None),
        "class_counts": getattr(base, "class_counts", None),
        "scored_class_indices": scorer.scored_class_indices,
        "timesteps": scorer.timesteps,
        "trajectory_mode": scorer.trajectory_mode,
        "condition_noise_mode": scorer.condition_noise_mode,
        "spatial_layers": scorer.spatial_layer_names,
        "grid_size": scorer.grid_size,
        "token_dim": scorer.spatial_token_dim,
        "visual_attention_prior": scorer.cache_visual_attention,
        "aligned_visual_logits": scorer.cache_visual_attention,
        "hard_negative_prompts": scorer.hard_negative_prompts,
        "protocol": (
            "matched-noise target-vs-automatic-semantic-confounder frozen-SD "
            f"spatial traces; trajectory_mode={scorer.trajectory_mode}"
        ),
        "efficiency": efficiency,
    }
    save_json(manifest, manifest_path)
    efficiency_path = dirs["logs"] / f"diffusion_efficiency_{split}.json"
    save_json(efficiency, efficiency_path)
    print(
        f"[semantic_spatial_cache] split={split} samples={completed} "
        f"shards={len(shards)} manifest={manifest_path} "
        f"elapsed_seconds={efficiency['elapsed_seconds']:.3f} "
        f"unet_forward_calls={efficiency['unet_forward_calls']} "
        f"unet_latent_evaluations={efficiency['unet_latent_evaluations']} "
        f"peak_memory_bytes={efficiency['peak_memory_bytes']}",
        flush=True,
    )
    return manifest_path


def run(config: str | Path | dict[str, Any]) -> dict[str, Path]:
    cfg = load_config(config)
    set_seed(int(cfg.get("seed", 42)))
    section = dict(get_section(cfg, "semantic_spatial_cache"))
    if not bool(section.get("enabled", True)):
        return {}
    device = get_device(str(cfg.get("device", "cuda")))
    train_dataset = build_dataset(cfg, "train")
    base = _base_dataset(train_dataset)
    dataset_classes = getattr(base, "classes", None)
    if not dataset_classes:
        raise ValueError(
            "semantic-spatial extraction requires dataset-provided class names"
        )
    class_names = [str(value) for value in dataset_classes]
    group = str(section.get("score_class_group", "all")).lower()
    if section.get("score_class_indices") is None:
        class_split = getattr(base, "class_split", None)
        if group in {"all", "full"}:
            indices = list(range(len(class_names)))
        elif group in {"tail", "tails"} and class_split:
            indices = list(class_split.get("tail", []))
        else:
            raise ValueError(f"unsupported score_class_group={group!r}")
        section["score_class_indices"] = indices
    section.setdefault("seed", int(cfg.get("seed", 42)))
    section.setdefault(
        "model_id",
        get_section(cfg, "diffusion_features").get(
            "model_id", "runwayml/stable-diffusion-v1-5"
        ),
    )
    section.setdefault(
        "single_file_path",
        get_section(cfg, "diffusion_features").get("single_file_path"),
    )
    scorer = SemanticSpatialScorer(section, class_names, device, full_config=cfg)
    splits = section.get("splits", ["train", "val"])
    if isinstance(splits, str):
        splits = [value.strip() for value in splits.split(",") if value.strip()]
    return {split: _cache_split(cfg, str(split), scorer, device) for split in splits}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
