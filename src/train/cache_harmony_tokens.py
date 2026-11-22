from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset, Subset
from tqdm import tqdm

from src.models import build_harmony_token_extractor
from src.train.common import build_dataset, make_loader, move_batch, output_dirs
from src.utils.config import get_section, load_config
from src.utils.io import save_json, torch_load, torch_save
from src.utils.memory import get_device
from src.utils.seed import set_seed


def harmony_manifest_path(config: dict[str, Any], split: str) -> Path:
    return output_dirs(config)["features"] / f"harmony_tokens_{split}_manifest.json"


def _config_signature(config: dict[str, Any], split: str) -> str:
    payload = {
        "split": split,
        "dataset": get_section(config, "dataset"),
        "harmony_cache": get_section(config, "harmony_cache"),
        "seed": int(config.get("seed", 42)),
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


def _base_dataset(dataset: Dataset) -> Dataset:
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    return dataset


def _dataset_labels(dataset: Dataset) -> torch.Tensor:
    if isinstance(dataset, Subset):
        base_labels = _dataset_labels(dataset.dataset)
        return base_labels[torch.as_tensor(dataset.indices, dtype=torch.long)]
    labels = getattr(dataset, "labels", None)
    if labels is not None:
        return torch.as_tensor(labels).float()
    return torch.stack([torch.as_tensor(dataset[index][1]).float() for index in range(len(dataset))])


def _tail_coverage_subset(dataset: Dataset, limit: int, seed: int) -> Dataset:
    if limit <= 0 or limit >= len(dataset):
        return dataset
    labels = _dataset_labels(dataset)
    counts = labels.sum(dim=0).clamp_min(1.0)
    weights = (labels / counts.sqrt().unsqueeze(0)).sum(dim=1).clamp_min(1e-6)
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    selected = torch.multinomial(weights, num_samples=int(limit), replacement=False, generator=generator)
    selected = selected.sort().values.tolist()
    return Subset(dataset, selected)


def _visual_payload(config: dict[str, Any], split: str) -> dict[str, Any]:
    cache_cfg = get_section(config, "harmony_cache")
    root = Path(cache_cfg.get("visual_source_output_dir", config.get("output_dir", "runs/default")))
    path = root / "features" / f"features_{split}.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"HARMONY needs the frozen visual logits at {path}. "
            "Run the baseline feature cache or set harmony_cache.visual_source_output_dir."
        )
    payload = torch_load(path, map_location="cpu")
    if "baseline_logits" not in payload or "image_ids" not in payload:
        raise ValueError(f"visual cache is missing baseline_logits/image_ids: {path}")
    return payload


def _flush_shard(
    shard_dir: Path,
    split: str,
    shard_index: int,
    tokens: torch.Tensor,
    timesteps: torch.Tensor,
    labels: torch.Tensor,
    visual_logits: torch.Tensor,
    image_ids: list[str],
) -> dict[str, Any]:
    name = f"harmony_tokens_{split}_{shard_index:05d}.pt"
    path = shard_dir / name
    torch_save(
        {
            "tokens": tokens,
            "timesteps": timesteps,
            "labels": labels.bool(),
            "visual_logits": visual_logits,
            "image_ids": image_ids,
        },
        path,
    )
    return {
        "path": str(path),
        "samples": int(tokens.shape[0]),
        "first_image_id": image_ids[0] if image_ids else None,
        "last_image_id": image_ids[-1] if image_ids else None,
    }


@torch.no_grad()
def _cache_split(
    config: dict[str, Any],
    split: str,
    extractor: torch.nn.Module,
    device: torch.device,
) -> Path:
    cache_cfg = get_section(config, "harmony_cache")
    dirs = output_dirs(config)
    manifest_path = harmony_manifest_path(config, split)
    signature = _config_signature(config, split)
    reuse = bool(cache_cfg.get("reuse_completed_splits", True))
    if reuse and manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        shards_exist = all(Path(item["path"]).exists() for item in existing.get("shards", []))
        if existing.get("complete") and existing.get("signature") == signature and shards_exist:
            print(f"[harmony_cache] split={split} reused manifest={manifest_path}", flush=True)
            return manifest_path

    dataset = build_dataset(config, split)
    limit = int(cache_cfg.get(f"limit_{split}", 0))
    if limit > 0:
        sampling = str(cache_cfg.get("pilot_sampling", "tail_coverage"))
        if sampling == "tail_coverage":
            dataset = _tail_coverage_subset(dataset, limit, int(config.get("seed", 42)))
        else:
            dataset = Subset(dataset, list(range(min(limit, len(dataset)))))

    visual = _visual_payload(config, split)
    visual_ids = [str(value) for value in visual["image_ids"]]
    visual_lookup = {image_id: index for index, image_id in enumerate(visual_ids)}
    visual_logits_all = visual["baseline_logits"].float()
    visual_labels_all = visual.get("labels")

    shard_dir = dirs["features"] / f"harmony_tokens_{split}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    progress_path = shard_dir / "progress.json"
    progress: dict[str, Any] = {}
    if bool(cache_cfg.get("resume", True)) and progress_path.exists():
        candidate = json.loads(progress_path.read_text(encoding="utf-8"))
        if candidate.get("signature") == signature:
            progress = candidate
    completed_samples = int(progress.get("samples", 0))
    shards: list[dict[str, Any]] = list(progress.get("shards", []))
    if completed_samples > len(dataset):
        completed_samples = 0
        shards = []
    if completed_samples:
        dataset = Subset(dataset, list(range(completed_samples, len(dataset))))
        print(f"[harmony_cache] split={split} resume_samples={completed_samples}", flush=True)

    loader = make_loader(
        dataset,
        batch_size=int(cache_cfg.get("batch_size", 2)),
        shuffle=False,
        num_workers=int(cache_cfg.get("num_workers", 0)),
    )
    include_trajectory = split in set(cache_cfg.get("trajectory_splits", ["train"]))
    fp16_cache = bool(cache_cfg.get("cache_fp16", True))
    shard_size = max(1, int(cache_cfg.get("shard_size", 256)))
    token_buffer: list[torch.Tensor] = []
    timestep_buffer: list[torch.Tensor] = []
    label_buffer: list[torch.Tensor] = []
    visual_buffer: list[torch.Tensor] = []
    id_buffer: list[str] = []
    buffered = 0
    total_samples = completed_samples
    shard_index = len(shards)
    feature_shape: list[int] | None = None
    state_count = 0

    def save_available(force: bool = False) -> None:
        nonlocal token_buffer, timestep_buffer, label_buffer, visual_buffer, id_buffer
        nonlocal buffered, total_samples, shard_index, feature_shape, state_count, shards
        if buffered == 0 or (buffered < shard_size and not force):
            return
        tokens_all = torch.cat(token_buffer, dim=0)
        timesteps_all = torch.cat(timestep_buffer, dim=0)
        labels_all = torch.cat(label_buffer, dim=0)
        visuals_all = torch.cat(visual_buffer, dim=0)
        ids_all = list(id_buffer)
        take = buffered if force else shard_size
        while take > 0 and tokens_all.shape[0] > 0:
            current = min(take, tokens_all.shape[0])
            item = _flush_shard(
                shard_dir,
                split,
                shard_index,
                tokens_all[:current],
                timesteps_all[:current],
                labels_all[:current],
                visuals_all[:current],
                ids_all[:current],
            )
            shards.append(item)
            total_samples += current
            shard_index += 1
            feature_shape = list(tokens_all.shape[2:])
            state_count = int(tokens_all.shape[1])
            tokens_all = tokens_all[current:]
            timesteps_all = timesteps_all[current:]
            labels_all = labels_all[current:]
            visuals_all = visuals_all[current:]
            ids_all = ids_all[current:]
            take = tokens_all.shape[0] if force else (shard_size if tokens_all.shape[0] >= shard_size else 0)
            save_json(
                {"signature": signature, "samples": total_samples, "shards": shards},
                progress_path,
            )
        token_buffer = [tokens_all] if tokens_all.shape[0] else []
        timestep_buffer = [timesteps_all] if timesteps_all.shape[0] else []
        label_buffer = [labels_all] if labels_all.shape[0] else []
        visual_buffer = [visuals_all] if visuals_all.shape[0] else []
        id_buffer = ids_all
        buffered = int(tokens_all.shape[0])

    extractor.eval()
    consumed = completed_samples
    progress_bar = tqdm(loader, desc=f"cache HARMONY {split}", leave=False)
    for batch in progress_bar:
        images, labels, image_ids = move_batch(batch, device)
        image_ids = [str(value) for value in image_ids]
        missing = [image_id for image_id in image_ids if image_id not in visual_lookup]
        if missing:
            raise ValueError(f"visual cache is missing HARMONY image ids: {missing[:5]}")
        visual_indices = torch.tensor([visual_lookup[value] for value in image_ids], dtype=torch.long)
        visual_logits = visual_logits_all[visual_indices]
        if visual_labels_all is not None:
            expected = torch.as_tensor(visual_labels_all)[visual_indices].bool()
            if not torch.equal(labels.detach().cpu().bool(), expected):
                raise ValueError(f"visual and HARMONY labels differ for split={split}")

        result = extractor.extract_trajectory(
            images,
            include_trajectory=include_trajectory,
            sample_seed=int(config.get("seed", 42)) + consumed,
        )
        tokens = result["tokens"].detach().cpu()
        if fp16_cache:
            tokens = tokens.half()
            visual_logits = visual_logits.half()
        token_buffer.append(tokens)
        timestep_buffer.append(result["timesteps"].detach().cpu().long())
        label_buffer.append(labels.detach().cpu().bool())
        visual_buffer.append(visual_logits.detach().cpu())
        id_buffer.extend(image_ids)
        buffered += int(tokens.shape[0])
        consumed += int(tokens.shape[0])
        save_available(force=False)
        progress_bar.set_postfix(samples=completed_samples + consumed)
    save_available(force=True)

    base = _base_dataset(dataset)
    class_split = getattr(base, "class_split", visual.get("class_split"))
    class_counts = getattr(base, "class_counts", visual.get("class_counts"))
    manifest = {
        "complete": True,
        "signature": signature,
        "split": split,
        "samples": total_samples,
        "shards": shards,
        "state_count": state_count,
        "state_roles": ["boundary", "lower", "higher"] if include_trajectory else ["boundary"],
        "feature_shape": feature_shape,
        "token_dim": int(cache_cfg.get("token_dim", 16)),
        "num_levels": int(cache_cfg.get("num_levels", len(cache_cfg.get("spatial_layers", [0, 1])))),
        "grid_size": int(cache_cfg.get("grid_size", 4)),
        "source_backend": str(cache_cfg.get("backend", "stable_diffusion")),
        "class_split": class_split,
        "class_counts": class_counts,
        "selection": {
            "limit": limit,
            "strategy": str(cache_cfg.get("pilot_sampling", "tail_coverage")) if limit else "full",
        },
    }
    save_json(manifest, manifest_path)
    print(
        f"[harmony_cache] split={split} samples={total_samples} states={state_count} "
        f"shards={len(shards)} manifest={manifest_path}",
        flush=True,
    )
    return manifest_path


def run(config: str | dict[str, Any]) -> dict[str, Path]:
    cfg = load_config(config)
    set_seed(int(cfg.get("seed", 42)))
    cache_cfg = dict(get_section(cfg, "harmony_cache"))
    cache_cfg.setdefault("seed", int(cfg.get("seed", 42)))
    device = get_device(str(cfg.get("device", "auto")))
    extractor = build_harmony_token_extractor(cache_cfg, device)
    splits = list(cache_cfg.get("splits", ["train", "val", "test"]))
    return {split: _cache_split(cfg, split, extractor, device) for split in splits}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
