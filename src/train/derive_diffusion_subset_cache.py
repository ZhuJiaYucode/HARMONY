from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch

from src.train.cache_diffusion_scores import _evidence_cache_signature
from src.train.common import output_dirs
from src.utils.config import get_section, load_config
from src.utils.io import torch_load, torch_save


def _feature_path(run_or_file: str | Path, split: str) -> Path:
    path = Path(run_or_file)
    if path.suffix == ".pt":
        return path
    features = path if path.name == "features" else path / "features"
    return features / f"diffusion_scores_{split}.pt"


def _selected_indices(score_config: dict[str, Any], source: dict[str, Any]) -> list[int]:
    configured = score_config.get("score_class_indices")
    if configured is not None:
        return [int(value) for value in configured]
    group = str(score_config.get("score_class_group", "all")).lower()
    class_split = source.get("class_split") or {}
    if group in {"all", "full"}:
        return list(range(len(source["class_names"])))
    if group in {"tail", "tails"}:
        return [int(value) for value in class_split.get("tail", [])]
    if group in {"tail+medium", "medium+tail", "mid+tail", "tail+mid"}:
        return [
            int(value)
            for value in list(class_split.get("medium", []))
            + list(class_split.get("tail", []))
        ]
    raise ValueError(f"unsupported score_class_group={group!r}")


def derive_subset_payload(
    source: dict[str, Any],
    score_config: dict[str, Any],
    dataset_config: dict[str, Any],
) -> dict[str, Any]:
    raw = source.get("raw_evidence_bank")
    if raw is None:
        raise KeyError("source cache lacks raw_evidence_bank")
    class_names = list(source.get("class_names", []))
    if raw.ndim != 6 or raw.shape[1] != len(class_names):
        raise ValueError("source evidence shape does not align with class_names")
    selected = _selected_indices(score_config, source)
    if not selected:
        raise ValueError("derived class subset is empty")
    if min(selected) < 0 or max(selected) >= len(class_names):
        raise ValueError("derived class subset contains an invalid index")

    effective_score_config = dict(score_config)
    effective_score_config["score_class_indices"] = selected
    subset_raw = raw.clone()
    active = torch.zeros(len(class_names), dtype=torch.bool)
    active[selected] = True
    subset_raw[:, ~active] = 0

    payload = dict(source)
    payload["raw_evidence_bank"] = subset_raw
    payload["scored_class_indices"] = selected
    payload["cache_signature"] = _evidence_cache_signature(
        effective_score_config,
        dataset_config,
        class_names,
    )
    payload["derived_from_all_class_train_cache"] = True
    payload["derivation_protocol"] = (
        "train-only class-axis subset; no score transformation and no validation data"
    )
    for key in ("evidence_bank", "scores", "normalization"):
        payload.pop(key, None)
    return payload


def run(
    source_run: str | Path,
    target_config: str | Path,
    split: str = "train",
) -> Path:
    config = load_config(target_config)
    source_path = _feature_path(source_run, split)
    source = torch_load(source_path, map_location="cpu")
    score_config = dict(get_section(config, "diffusion_score"))
    diffusion_features = get_section(config, "diffusion_features")
    score_config.setdefault("seed", int(config.get("seed", 42)))
    score_config.setdefault(
        "model_id",
        diffusion_features.get("model_id", "runwayml/stable-diffusion-v1-5"),
    )
    score_config.setdefault("single_file_path", diffusion_features.get("single_file_path"))
    score_config.setdefault("fp16", diffusion_features.get("fp16", True))
    score_config.setdefault("image_size", diffusion_features.get("image_size", 512))
    payload = derive_subset_payload(
        source,
        score_config,
        dict(get_section(config, "dataset")),
    )
    target = output_dirs(config)["features"] / f"diffusion_scores_{split}.pt"
    torch_save(payload, target)
    print(
        f"[diffusion_subset_cache] source={source_path} target={target} "
        f"samples={payload['raw_evidence_bank'].shape[0]} "
        f"classes={payload['scored_class_indices']}",
        flush=True,
    )
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--target-config", required=True)
    parser.add_argument("--split", default="train")
    args = parser.parse_args()
    run(args.source_run, args.target_config, args.split)


if __name__ == "__main__":
    main()
